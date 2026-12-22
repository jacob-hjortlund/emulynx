"""Tests for PSFProfile, RadialPSFModel, Gaussian, Moffat, UsePSF, and psf_to_fourier."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError
from emulynx.images import (
    Gaussian,
    Kolmogorov,
    Moffat,
    PSFProfile,
    RadialPSF,
    RadialPSFModel,
    UsePSF,
    psf_native_half_width,
    psf_to_fourier,
    render_native_psf_stamp,
    rotate_psf_kernel,
)
from emulynx.sampler import compute_psf_sigma
from emulynx.workspace import GaussianPSFModel, PSFGridSpec

from .conftest import DipolePSFModel, EllipticalPSFModel, eval_gaussian, make_survey_from_obstable


def _full_grid_gl_reference(
    eval_fn: Callable[[np.ndarray], np.ndarray],
    scale: float,
    grid_spec: PSFGridSpec,
) -> np.ndarray:
    """Compute an independent unit-sum full-grid 2D Gauss-Legendre pixel-convolved reference."""
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(20)
    nodes = 0.5 * raw_nodes
    weights = 0.5 * raw_weights
    ny, nx = grid_spec.shape
    pix_scale = grid_spec.pixel_scale
    step = pix_scale / grid_spec.oversampling
    dx, dy = grid_spec.center_offset
    x = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step - dx
    y = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step - dy
    yy, xx = np.broadcast_arrays(y[:, None], x[None, :])
    y_flat = yy.ravel()
    x_flat = xx.ravel()
    y_nodes_sq = (y_flat[:, None] + (nodes * pix_scale)[None, :]) ** 2
    acc = np.zeros(x_flat.shape[0], dtype=np.float64)
    for x_node, wx in zip(nodes, weights, strict=True):
        dx_c = x_flat + float(x_node) * pix_scale
        u_blk = np.sqrt(y_nodes_sq + (dx_c * dx_c)[:, None]) / scale
        acc += float(wx) * (eval_fn(u_blk) @ weights)
    img = acc.reshape((ny, nx))
    return np.asarray(img / float(img.sum()), dtype=np.float64)


@pytest.mark.parametrize("convolve_pixel", [False, True])
def test_gaussian_profile_delegates_to_gaussian_psf_model(
    simple_obstable: ObsTable, convolve_pixel: bool
) -> None:
    """Gaussian().bind(obstable) returns GaussianPSFModel with identical outputs."""
    profile = Gaussian()
    assert isinstance(profile, PSFProfile)
    model = profile.bind(simple_obstable)
    ref = GaussianPSFModel(simple_obstable)
    assert isinstance(model, GaussianPSFModel)

    assert model.effective_area(0) == ref.effective_area(0)
    assert model.fwhm(0) == ref.fwhm(0)
    assert model.adaptive_moments(0) == ref.adaptive_moments(0)

    grid_spec = PSFGridSpec(
        shape=(24, 24),
        pixel_scale=0.2,
        oversampling=2,
        convolve_pixel=convolve_pixel,
        center_offset=(0.03, -0.05),
    )
    np.testing.assert_array_equal(model.render(0, grid_spec), ref.render(0, grid_spec))


@pytest.mark.parametrize("obs_idx", [0, 2])
def test_moffat_effective_area_fwhm_and_adaptive_moments(
    simple_obstable: ObsTable, seeing_only_obstable: ObsTable, obs_idx: int
) -> None:
    """Moffat(beta=2.5) matches effective area, FWHM ratio, and adaptive-moment trace ratio."""
    profile = Moffat(beta=2.5)

    model_fp = profile.bind(simple_obstable)
    assert isinstance(model_fp, RadialPSFModel)
    sigma_eq_fp = float(compute_psf_sigma(simple_obstable, [obs_idx])[0])
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=[obs_idx])[0])
    assert model_fp.effective_area(obs_idx) == pytest.approx(expected_area, rel=1e-12, abs=0.0)
    gauss_fwhm_fp = GaussianPSFModel(simple_obstable).fwhm(obs_idx)
    assert model_fp.fwhm(obs_idx) / gauss_fwhm_fp == pytest.approx(0.720120, abs=1e-5)
    ixx, iyy, ixy = model_fp.adaptive_moments(obs_idx)
    assert ixx == iyy and ixy == 0.0
    assert (2.0 * ixx) / (2.0 * sigma_eq_fp**2) == pytest.approx(0.70104, abs=1e-4)

    model_s = profile.bind(seeing_only_obstable)
    sigma_eq_s = float(compute_psf_sigma(seeing_only_obstable, [obs_idx])[0])
    gauss_fwhm_s = GaussianPSFModel(seeing_only_obstable).fwhm(obs_idx)
    assert model_s.fwhm(obs_idx) / gauss_fwhm_s == pytest.approx(0.720120, abs=1e-5)
    ixx_s, iyy_s, ixy_s = model_s.adaptive_moments(obs_idx)
    assert ixx_s == iyy_s and ixy_s == 0.0
    assert (2.0 * ixx_s) / (2.0 * sigma_eq_s**2) == pytest.approx(0.70104, abs=1e-4)


@pytest.mark.parametrize("bad_beta", [1.0, float("nan"), float("inf"), True])
def test_moffat_rejects_invalid_beta(bad_beta: Any) -> None:
    """Moffat rejects beta <= 1.0, non-finite values, and booleans."""
    with pytest.raises(ValueError):
        Moffat(beta=bad_beta)


@pytest.mark.parametrize(
    ("seeing", "convolve_pixel", "oversampling", "tol", "expect_wings"),
    [
        (0.8, False, 2, 1e-14, False),
        (0.8, True, 2, 1e-10, False),  # well-sampled (q=5)
        (0.25, True, 1, 1e-9, True),  # undersampled (q=9), spans core and ~core
        (0.25, True, 2, 1e-9, True),  # undersampled (q=9), spans core and ~core
    ],
)
def test_exact_gaussian_radial_model_matches_erf_oracle(
    make_seeing_obstable: Callable[..., ObsTable],
    seeing: float,
    convolve_pixel: bool,
    oversampling: int,
    tol: float,
    expect_wings: bool,
) -> None:
    """Exact Gaussian RadialPSFModel matches GaussianPSFModel erf oracle across q=5, q=9, and wings."""
    obstable = make_seeing_obstable(seeing, pixel_scale=0.2)
    radial = RadialPSFModel(
        obstable,
        eval_fn=eval_gaussian,
        c_a=4.0 * math.pi,
        u_hm=math.sqrt(2.0 * math.log(2.0)),
        c_m=1.0,
    )
    grid_spec = PSFGridSpec(
        shape=(32, 32),
        pixel_scale=0.2,
        oversampling=oversampling,
        convolve_pixel=convolve_pixel,
        center_offset=(0.04, -0.07),
    )
    if expect_wings:
        s = radial._scale(0)
        core_radius = max(4.0 * s, 3.0 * radial.fwhm(0)) + grid_spec.pixel_scale
        step = grid_spec.pixel_scale / oversampling
        max_r = math.hypot(15.5 * step + 0.04, 15.5 * step + 0.07)
        assert max_r > core_radius

    radial_img = radial.render(0, grid_spec)
    gauss_img = GaussianPSFModel(obstable).render(0, grid_spec)
    assert radial_img.dtype == np.float64
    assert radial_img.shape == grid_spec.shape
    assert abs(float(radial_img.sum()) - 1.0) < 1e-12
    assert float(np.max(np.abs(radial_img - gauss_img))) < tol


def test_moffat_large_beta_approaches_gaussian(make_seeing_obstable: Callable[..., ObsTable]) -> None:
    """Gaussian-limit sanity check: Moffat(beta=1e4) approaches GaussianPSFModel."""
    obstable = make_seeing_obstable(0.8, pixel_scale=0.2)
    grid_spec = PSFGridSpec(
        shape=(32, 32), pixel_scale=0.2, oversampling=2, convolve_pixel=True, center_offset=(0.04, -0.07)
    )
    moffat_img = Moffat(beta=1e4).bind(obstable).render(0, grid_spec)
    gauss_img = GaussianPSFModel(obstable).render(0, grid_spec)
    assert float(np.max(np.abs(moffat_img - gauss_img))) < 1e-3 * float(gauss_img.max())


@pytest.mark.parametrize(
    ("seeing", "oversampling", "shape"),
    [
        (0.6, 1, (51, 51)),
        (0.8, 2, (47, 47)),
        (0.25, 2, (33, 33)),
        (0.23, 1, (33, 33)),
    ],
)
def test_moffat_render_matches_high_order_gl_oracle(
    make_seeing_obstable: Callable[..., ObsTable],
    seeing: float,
    oversampling: int,
    shape: tuple[int, int],
) -> None:
    """Moffat(beta=2.5) matches an independent full-grid q=20 Gauss-Legendre oracle to <1e-8."""
    obstable = make_seeing_obstable(seeing, pixel_scale=0.2)
    model = Moffat(beta=2.5).bind(obstable)
    grid_spec = PSFGridSpec(shape=shape, pixel_scale=0.2, oversampling=oversampling, convolve_pixel=True)

    s = model._scale(0)
    core_radius = max(4.0 * s, 3.0 * model.fwhm(0)) + grid_spec.pixel_scale
    step = grid_spec.pixel_scale / oversampling
    corner_r = math.hypot(0.5 * (shape[0] - 1) * step, 0.5 * (shape[1] - 1) * step)
    assert corner_r > core_radius

    img = model.render(0, grid_spec)
    ref = _full_grid_gl_reference(lambda u: np.exp(-2.5 * np.log1p(u * u)), s, grid_spec)
    assert abs(float(img.sum()) - 1.0) < 1e-12
    assert float(np.max(np.abs(img - ref))) < 1e-8


def test_radial_psf_model_rejects_negative_weights(simple_obstable: ObsTable) -> None:
    """RadialPSFModel.render raises ValueError if the evaluator returns negative values."""
    bad = RadialPSFModel(
        simple_obstable,
        eval_fn=lambda u: np.where(u > 1.0, -1e-3, 1.0),
        c_a=4.0 * math.pi,
        u_hm=1.0,
        c_m=1.0,
    )
    with pytest.raises(ValueError):
        bad.render(0, PSFGridSpec(shape=(15, 15), pixel_scale=0.2, oversampling=1, convolve_pixel=False))


def test_use_psf_stage_workspace_and_compatibility(
    simple_survey_info: SurveyInfo,
    seeing_only_obstable: ObsTable,
    make_workspace: Any,
    run_stage_in_workspace: Any,
) -> None:
    """UsePSF updates work['psf'] and validates profile type and survey compatibility."""
    stage = UsePSF(Moffat(beta=2.5))
    assert stage.scope == "scene"
    assert stage.writes == ("psf",)
    assert stage.on_demand is False

    with pytest.raises(TypeError):
        UsePSF("not_a_profile")  # type: ignore[arg-type]

    stage.check_compatibility(make_survey_from_obstable(seeing_only_obstable))

    bad_table = pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]})
    bad_info = make_survey_from_obstable(ObsTable(bad_table, survey_name="missing_psf"))
    with pytest.raises(CompatibilityError):
        stage.check_compatibility(bad_info)

    work = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work, stage)
    assert isinstance(work._get_internal("psf"), RadialPSFModel)


@pytest.mark.parametrize(
    "profile_factory",
    [
        pytest.param(lambda: Moffat(beta=2.5), id="moffat"),
        pytest.param(Kolmogorov, id="kolmogorov"),
        pytest.param(lambda: RadialPSF(eval_gaussian, r_max=15.0), id="radial"),
    ],
)
def test_use_psf_stage_and_model_pickle_roundtrip(
    simple_survey_info: SurveyInfo,
    make_workspace: Any,
    run_stage_in_workspace: Any,
    profile_factory: Callable[[], PSFProfile],
) -> None:
    """UsePSF stage and bound RadialPSFModel round-trip identically via stdlib pickle."""
    stage = UsePSF(profile_factory())
    work_orig = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work_orig, stage)
    psf_model = work_orig._get_internal("psf")
    assert isinstance(psf_model, RadialPSFModel)

    restored_stage = pickle.loads(pickle.dumps(stage))
    work_restored = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work_restored, restored_stage)
    restored_model = work_restored._get_internal("psf")
    restored_direct = pickle.loads(pickle.dumps(psf_model))

    grid_spec = PSFGridSpec(shape=(21, 21), pixel_scale=0.2, oversampling=2, convolve_pixel=True)
    expected_render = psf_model.render(1, grid_spec)
    np.testing.assert_array_equal(restored_model.render(1, grid_spec), expected_render)
    np.testing.assert_array_equal(restored_direct.render(1, grid_spec), expected_render)


@pytest.mark.parametrize(
    ("profile_factory", "ny", "nx", "convolve_pixel", "impulses"),
    [
        pytest.param(Gaussian, 128, 128, True, ((64, 64), (41, 83)), id="gaussian-square-conv"),
        pytest.param(Gaussian, 128, 128, False, ((64, 64), (41, 83)), id="gaussian-square-point"),
        pytest.param(lambda: Moffat(beta=2.5), 128, 128, True, ((64, 64), (41, 83)), id="moffat-square-conv"),
        pytest.param(Kolmogorov, 32, 64, True, ((16, 32), (11, 45)), id="kolmogorov-rect-conv"),
        pytest.param(
            lambda: RadialPSF(eval_gaussian, r_max=15.0),
            32,
            64,
            False,
            ((16, 32), (11, 45)),
            id="radial-rect-point",
        ),
    ],
)
def test_psf_to_fourier_zero_centroid_shift_and_dc_gain(
    make_seeing_obstable: Callable[..., ObsTable],
    make_scene_grid: Callable[..., Any],
    assert_zero_shift_fft: Callable[..., None],
    profile_factory: Callable[[], PSFProfile],
    ny: int,
    nx: int,
    convolve_pixel: bool,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """psf_to_fourier preserves unit DC gain and <1e-12 px shift on square and non-square grids."""
    psf = profile_factory().bind(make_seeing_obstable(0.8))
    grid = make_scene_grid(ny, nx)
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=convolve_pixel)
    assert_zero_shift_fft(psf_fft, grid, impulses)


@pytest.mark.parametrize(
    "profile_factory",
    [
        pytest.param(Gaussian, id="gaussian"),
        pytest.param(lambda: Moffat(beta=2.5), id="moffat"),
    ],
)
def test_psf_to_fourier_clamps_support_on_compact_grid(
    make_seeing_obstable: Callable[..., ObsTable],
    make_scene_grid: Callable[..., Any],
    assert_zero_shift_fft: Callable[..., None],
    profile_factory: Callable[[], PSFProfile],
) -> None:
    """Compact even grid clamps odd PSF stamp to <= min(ny, nx) - 1 for auto and explicit sizes."""
    psf = profile_factory().bind(make_seeing_obstable(1.2))
    grid = make_scene_grid(32, 32)
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=True)
    assert_zero_shift_fft(psf_fft, grid, ((16, 16), (11, 21)))
    np.testing.assert_array_equal(
        psf_fft, psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=15)
    )
    np.testing.assert_array_equal(
        psf_fft, psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=40)
    )


@pytest.mark.parametrize(("bad_half", "exc_type"), [(0, ValueError), (True, TypeError)])
def test_psf_to_fourier_rejects_invalid_stamp_half_px(
    make_seeing_obstable: Callable[..., ObsTable],
    make_scene_grid: Callable[..., Any],
    bad_half: Any,
    exc_type: type[Exception],
) -> None:
    """psf_to_fourier rejects non-positive and boolean stamp_half_px."""
    psf = Gaussian().bind(make_seeing_obstable(0.8))
    grid = make_scene_grid(32, 32)
    with pytest.raises(exc_type):
        psf_to_fourier(psf, 0, grid, stamp_half_px=bad_half)


def _make_rotated_obstable(rotation_deg: float, *, pixel_scale: float = 0.2) -> ObsTable:
    """Build a single-visit ObsTable with explicit East-of-North rotation."""
    table = pd.DataFrame(
        {
            "ra": [180.0],
            "dec": [0.0],
            "time": [60000.0],
            "filter": ["r"],
            "seeing": [0.8],
            "rotation": [rotation_deg],
        }
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="psf_test_survey")


@pytest.mark.parametrize(
    "profile_factory",
    [
        pytest.param(lambda: Moffat(beta=2.5), id="moffat"),
        pytest.param(Kolmogorov, id="kolmogorov"),
    ],
)
def test_radial_psf_model_is_isotropic_and_default_hooks(
    make_seeing_obstable: Callable[..., ObsTable],
    profile_factory: Callable[[], PSFProfile],
) -> None:
    """RadialPSFModel reports is_isotropic=True, estimated=self, and unbounded support."""
    model = profile_factory().bind(make_seeing_obstable(0.8))
    assert model.is_isotropic is True
    assert model.estimated is model
    assert model.native_stamp_half_width(0) is None
    assert model.max_native_support_half_width() is None


def test_synthetic_anisotropic_psf_fixtures_rotation_convention() -> None:
    """EllipticalPSFModel and DipolePSFModel obey r_det = R(theta_v - theta_grid)(r_grid - delta)."""
    obs_30 = _make_rotated_obstable(30.0)
    ell = EllipticalPSFModel(obs_30, fixed_half_width=12)
    assert ell.is_isotropic is False
    assert ell.native_stamp_half_width(0) == 12
    assert ell.max_native_support_half_width() == 12

    spec_sky = PSFGridSpec(
        shape=(41, 41), pixel_scale=0.2, oversampling=1, convolve_pixel=False, rotation=0.0
    )
    img_sky = ell.render(0, spec_sky)
    coords = (np.arange(41, dtype=np.float64) - 20.0) * 0.2
    ixx_m = float(np.sum(img_sky * (coords[None, :] ** 2)))
    iyy_m = float(np.sum(img_sky * (coords[:, None] ** 2)))
    ixy_m = float(np.sum(img_sky * coords[:, None] * coords[None, :]))
    ixx_e, iyy_e, ixy_e = ell.adaptive_moments(0)
    assert ixy_e > 0.0
    np.testing.assert_allclose((ixx_m, iyy_m, ixy_m), (ixx_e, iyy_e, ixy_e), rtol=1e-4, atol=1e-5)

    spec_det = PSFGridSpec(
        shape=(41, 41), pixel_scale=0.2, oversampling=1, convolve_pixel=False, rotation=30.0
    )
    img_det = ell.render(0, spec_det)
    ixx_d = float(np.sum(img_det * (coords[None, :] ** 2)))
    iyy_d = float(np.sum(img_det * (coords[:, None] ** 2)))
    ixy_d = float(np.sum(img_det * coords[:, None] * coords[None, :]))
    np.testing.assert_allclose((ixx_d, iyy_d, ixy_d), (0.25**2, 0.50**2, 0.0), rtol=1e-4, atol=1e-5)

    obs_90 = _make_rotated_obstable(90.0)
    dip = DipolePSFModel(obs_90)
    assert dip.is_isotropic is False
    c25 = (np.arange(25, dtype=np.float64) - 12.0) * 0.2
    stamp_sky = dip.render(0, PSFGridSpec(shape=(25, 25), pixel_scale=0.2, convolve_pixel=True, rotation=0.0))
    stamp_det = dip.render(
        0, PSFGridSpec(shape=(25, 25), pixel_scale=0.2, convolve_pixel=True, rotation=90.0)
    )
    assert float(stamp_sky.min()) < 0.0
    assert float(stamp_sky.sum()) == pytest.approx(1.0, abs=1e-14)
    assert float(np.sum(stamp_sky * c25[None, :])) > 0.05
    assert abs(float(np.sum(stamp_sky * c25[:, None]))) < 1e-12
    assert abs(float(np.sum(stamp_det * c25[None, :]))) < 1e-12
    assert float(np.sum(stamp_det * c25[:, None])) > 0.05


def test_psf_to_fourier_honors_native_stamp_half_width(
    make_seeing_obstable: Callable[..., ObsTable],
    make_scene_grid: Callable[..., Any],
) -> None:
    """psf_to_fourier sizes auto stamps from native_stamp_half_width(obs_idx, rotation=0.0) and clamps."""
    obstable = make_seeing_obstable(0.8, pixel_scale=0.2)
    recorded_specs: list[PSFGridSpec] = []
    recorded_queries: list[tuple[int, float]] = []

    class RecordingEllipticalPSF(EllipticalPSFModel):
        def native_stamp_half_width(self, obs_idx: int, *, rotation: float = 0.0) -> int | None:
            recorded_queries.append((obs_idx, rotation))
            return super().native_stamp_half_width(obs_idx, rotation=rotation)

        def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
            recorded_specs.append(grid_spec)
            return super().render(obs_idx, grid_spec)

    psf = RecordingEllipticalPSF(obstable, fixed_half_width=10)
    grid = make_scene_grid(64, 64, oversampling=2)
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=True)
    assert recorded_queries == [(0, 0.0)]
    assert recorded_specs[-1].shape == (2 * 10 * 2 + 1, 2 * 10 * 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)

    grid_small = make_scene_grid(32, 32, oversampling=2)
    psf_to_fourier(psf, 0, grid_small, convolve_pixel=True)
    assert recorded_specs[-1].shape == (31, 31)

    recorded_queries.clear()
    psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=5)
    assert recorded_queries == []
    assert recorded_specs[-1].shape == (11, 11)


@pytest.mark.parametrize(
    "profile_factory",
    [
        pytest.param(Gaussian, id="gaussian"),
        pytest.param(lambda: Moffat(beta=2.5), id="moffat"),
        pytest.param(Kolmogorov, id="kolmogorov"),
    ],
)
def test_psf_native_half_width_analytic_and_fixed(
    make_seeing_obstable: Callable[..., ObsTable],
    profile_factory: Callable[[], PSFProfile],
) -> None:
    """psf_native_half_width honors fixed support or falls back to ceil(6 * sigma_px) + 1."""
    obstable = make_seeing_obstable(0.8, pixel_scale=0.2)
    psf = profile_factory().bind(obstable)
    expected = max(1, math.ceil(6.0 * math.sqrt(psf.effective_area(0) / (4.0 * math.pi))) + 1)
    assert psf_native_half_width(psf, 0) == expected

    ell = EllipticalPSFModel(obstable, fixed_half_width=10)
    assert psf_native_half_width(ell, 0, rotation=37.0) == 10


def test_render_native_psf_stamp_forwards_rotation_offset_and_preserves_negative_wings(
    make_seeing_obstable: Callable[..., ObsTable],
) -> None:
    """render_native_psf_stamp forwards rotation/center_offset, freezes output, and keeps negative wings."""
    obstable = make_seeing_obstable(0.8, pixel_scale=0.2)
    recorded_specs: list[PSFGridSpec] = []

    class RecordingDipolePSF(DipolePSFModel):
        def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
            recorded_specs.append(grid_spec)
            return super().render(obs_idx, grid_spec)

    psf = RecordingDipolePSF(obstable, fixed_half_width=12)
    stamp = render_native_psf_stamp(psf, 0, 0.2, rotation=30.0, center_offset=(0.05, -0.03))
    assert recorded_specs[-1] == PSFGridSpec(
        shape=(25, 25),
        pixel_scale=0.2,
        oversampling=1,
        convolve_pixel=True,
        center_offset=(0.05, -0.03),
        rotation=30.0,
    )
    assert stamp.shape == (25, 25)
    assert stamp.dtype == np.float64
    assert not stamp.flags.writeable
    assert float(stamp.min()) < 0.0
    assert float(stamp.sum()) == pytest.approx(1.0, abs=1e-14)

    smaller = render_native_psf_stamp(psf, 0, 0.2, half_width=8, rotation=15.0)
    assert smaller.shape == (17, 17)
    assert recorded_specs[-1].rotation == 15.0

    class ZeroDipolePSF(DipolePSFModel):
        def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
            _ = obs_idx
            return np.zeros(grid_spec.shape, dtype=np.float64)

    with pytest.raises(ValueError, match="total weight"):
        render_native_psf_stamp(ZeroDipolePSF(obstable), 0, 0.2)


@pytest.mark.parametrize(
    ("rotation_deg", "k_rot90"),
    [
        (0.0, 0),
        (360.0, 0),
        (-360.0, 0),
        (90.0, -1),
        (180.0, 2),
        (270.0, 1),
        (-90.0, 1),
    ],
)
def test_rotate_psf_kernel_exact_90_fast_paths(rotation_deg: float, k_rot90: int) -> None:
    """Exact 90-degree multiples return distinct read-only bit-identical rotated copies."""
    dip = DipolePSFModel(_make_rotated_obstable(0.0))
    sky_stamp = dip.render(0, PSFGridSpec(shape=(25, 25), pixel_scale=0.2, convolve_pixel=True, rotation=0.0))
    out = rotate_psf_kernel(sky_stamp, rotation_deg)
    expected = sky_stamp if k_rot90 == 0 else np.rot90(sky_stamp, k=k_rot90)

    assert out.dtype == np.float64
    assert out.shape == sky_stamp.shape
    assert not out.flags.writeable
    assert sky_stamp.flags.writeable
    assert not np.shares_memory(out, sky_stamp)
    np.testing.assert_array_equal(out, expected)
    assert float(out.min()) < 0.0
    assert float(out.sum()) == pytest.approx(1.0, abs=1e-14)

    if rotation_deg == 90.0:
        c25 = (np.arange(25, dtype=np.float64) - 12.0) * 0.2
        assert float(np.sum(sky_stamp * c25[:, None])) > 0.05
        assert abs(float(np.sum(sky_stamp * c25[None, :]))) < 1e-12
        # rotate_tangent_to_frame(0, +1, +90 deg) = (-1, 0): +y_north rotates to -x_sci.
        assert float(np.sum(out * c25[None, :])) < -0.05
        assert abs(float(np.sum(out * c25[:, None]))) < 1e-12

    unit_in = np.array([[1.0]], dtype=np.float64)
    unit_out = rotate_psf_kernel(unit_in, rotation_deg)
    assert unit_in.flags.writeable
    assert not unit_out.flags.writeable
    assert not np.shares_memory(unit_out, unit_in)
    np.testing.assert_array_equal(unit_out, unit_in)


@pytest.mark.parametrize("theta_v", [0.0, 30.0, 45.0, 90.0, 180.0, 270.0, -30.0])
def test_rotate_psf_kernel_matches_dipole_frame_render(theta_v: float) -> None:
    """Rotating a sky-frame DipolePSFModel stamp by +theta_v matches direct detector-frame render."""
    dip = DipolePSFModel(_make_rotated_obstable(theta_v))
    sky_stamp = dip.render(0, PSFGridSpec(shape=(25, 25), pixel_scale=0.2, convolve_pixel=True, rotation=0.0))
    rotated = rotate_psf_kernel(sky_stamp, theta_v)
    det_stamp = dip.render(
        0, PSFGridSpec(shape=rotated.shape, pixel_scale=0.2, convolve_pixel=True, rotation=theta_v)
    )

    assert not rotated.flags.writeable
    assert float(rotated.min()) < 0.0
    assert float(rotated.sum()) == pytest.approx(1.0, abs=1e-12)

    half = rotated.shape[0] // 2
    coords = (np.arange(rotated.shape[0], dtype=np.float64) - half) * 0.2
    cx_rot = float(np.sum(rotated * coords[None, :]))
    cy_rot = float(np.sum(rotated * coords[:, None]))
    cx_det = float(np.sum(det_stamp * coords[None, :]))
    cy_det = float(np.sum(det_stamp * coords[:, None]))

    if theta_v % 90.0 == 0.0:
        assert rotated.shape == (25, 25)
        np.testing.assert_allclose(rotated, det_stamp, rtol=0.0, atol=1e-14)
    else:
        assert abs(cx_rot - cx_det) < 1e-3
        assert abs(cy_rot - cy_det) < 1e-3
        assert float(np.max(np.abs(rotated - det_stamp))) < 2e-3


def test_rotate_psf_kernel_expands_odd_bbox_at_45_deg_and_retains_corners() -> None:
    """45-degree rotation expands a 25x25 kernel to 41x41, keeping corner flux and signed wings."""
    kernel = np.zeros((25, 25), dtype=np.float64)
    kernel[12, 12] = 0.6
    kernel[0, 24] = 0.4  # Offset (u=+12, v=-12) rotates by +45 deg to (u=+12*sqrt(2), v=0).

    out = rotate_psf_kernel(kernel, 45.0)
    expected_half = math.ceil(12.0 * math.sqrt(2.0)) + 3
    assert expected_half == 20
    assert out.shape == (41, 41)
    assert not out.flags.writeable
    assert float(out.min()) < 0.0
    assert float(out.sum()) == pytest.approx(1.0, abs=1e-12)

    corner_region = out[17:24, 34:41]
    assert float(corner_region.sum()) == pytest.approx(0.4, abs=1e-2)
    coords = np.arange(-expected_half, expected_half + 1, dtype=np.float64)
    u_peak = float(np.sum(out[:, 34:41] * coords[None, 34:41]) / np.sum(out[:, 34:41]))
    assert u_peak == pytest.approx(12.0 * math.sqrt(2.0), abs=0.05)


@pytest.mark.parametrize(
    "bad_kernel",
    [
        pytest.param(np.ones((5,), dtype=np.float64), id="1d"),
        pytest.param(np.ones((1, 5, 5), dtype=np.float64), id="3d"),
        pytest.param(np.ones((5, 7), dtype=np.float64), id="non-square"),
        pytest.param(np.ones((4, 4), dtype=np.float64), id="even"),
        pytest.param(np.array([[0.0, 0.0, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 0.0]]), id="nan"),
        pytest.param(np.array([[0.0, 0.0, 0.0], [0.0, np.inf, 0.0], [0.0, 0.0, 0.0]]), id="inf"),
    ],
)
def test_rotate_psf_kernel_rejects_invalid_kernel(bad_kernel: np.ndarray) -> None:
    """rotate_psf_kernel rejects non-2D, non-square, even-sized, and non-finite kernels."""
    with pytest.raises(ValueError):
        rotate_psf_kernel(bad_kernel, 30.0)


@pytest.mark.parametrize(
    "bad_angle", [float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)]
)
def test_rotate_psf_kernel_rejects_invalid_rotation_deg(bad_angle: Any) -> None:
    """rotate_psf_kernel rejects non-finite and boolean rotation_deg."""
    kernel = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        rotate_psf_kernel(kernel, bad_angle)


def test_rotate_psf_kernel_rejects_nonpositive_total_weight() -> None:
    """rotate_psf_kernel raises ValueError when the rotated kernel has non-positive total weight."""
    zeros = np.zeros((5, 5), dtype=np.float64)
    with pytest.raises(ValueError, match="total weight"):
        rotate_psf_kernel(zeros, 30.0)
