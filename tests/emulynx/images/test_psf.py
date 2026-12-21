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
from emulynx.images import Gaussian, Moffat, PSFProfile, RadialPSFModel, SceneGrid, UsePSF, psf_to_fourier
from emulynx.sampler import compute_psf_sigma
from emulynx.workspace import GaussianPSFModel, PSFGridSpec


def _make_seeing_obstable(seeing: float, *, pixel_scale: float = 0.2) -> ObsTable:
    """Build a single-visit ObsTable with the requested seeing and pixel scale."""
    table = pd.DataFrame(
        {"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [seeing]}
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="psf_test_survey")


def _make_scene_grid(
    ny: int, nx: int, *, oversampling: int = 2, native_pixel_scale: float = 0.2
) -> SceneGrid:
    """Build a centered even-sized SceneGrid for FFT PSF tests."""
    return SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_pixel_scale,
        oversampling=oversampling,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=0,
    )


def _eval_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless unit-variance Gaussian radial profile ``exp(-0.5 * u^2)``."""
    return np.asarray(np.exp(-0.5 * u * u), dtype=np.float64)


def _full_grid_gl_reference(
    eval_fn: Callable[[np.ndarray], np.ndarray],
    scale: float,
    grid_spec: PSFGridSpec,
    *,
    order: int = 20,
) -> np.ndarray:
    """Compute an independent unit-sum full-grid 2D Gauss-Legendre pixel-convolved reference."""
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(order)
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
    seeing: float, convolve_pixel: bool, oversampling: int, tol: float, expect_wings: bool
) -> None:
    """Exact Gaussian RadialPSFModel matches GaussianPSFModel erf oracle across q=5, q=9, and wings."""
    obstable = _make_seeing_obstable(seeing, pixel_scale=0.2)
    radial = RadialPSFModel(
        obstable,
        eval_fn=_eval_gaussian,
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


def test_moffat_large_beta_approaches_gaussian() -> None:
    """Gaussian-limit sanity check: Moffat(beta=1e4) approaches GaussianPSFModel."""
    obstable = _make_seeing_obstable(0.8, pixel_scale=0.2)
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
    seeing: float, oversampling: int, shape: tuple[int, int]
) -> None:
    """Moffat(beta=2.5) matches an independent full-grid q=20 Gauss-Legendre oracle to <1e-8."""
    obstable = _make_seeing_obstable(seeing, pixel_scale=0.2)
    model = Moffat(beta=2.5).bind(obstable)
    grid_spec = PSFGridSpec(shape=shape, pixel_scale=0.2, oversampling=oversampling, convolve_pixel=True)

    s = model._scale(0)
    core_radius = max(4.0 * s, 3.0 * model.fwhm(0)) + grid_spec.pixel_scale
    step = grid_spec.pixel_scale / oversampling
    corner_r = math.hypot(0.5 * (shape[0] - 1) * step, 0.5 * (shape[1] - 1) * step)
    assert corner_r > core_radius

    img = model.render(0, grid_spec)
    ref = _full_grid_gl_reference(lambda u: np.exp(-2.5 * np.log1p(u * u)), s, grid_spec, order=20)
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


def test_use_psf_stage_workspace_compatibility_and_pickle(
    simple_survey_info: SurveyInfo,
    seeing_only_obstable: ObsTable,
    make_workspace: Any,
    run_stage_in_workspace: Any,
) -> None:
    """UsePSF updates work['psf'], validates profile/compatibility, and round-trips via stdlib pickle."""
    stage = UsePSF(Moffat(beta=2.5))
    assert stage.scope == "scene"
    assert stage.writes == ("psf",)
    assert stage.on_demand is False

    with pytest.raises(TypeError):
        UsePSF("not_a_profile")  # type: ignore[arg-type]

    seeing_info = SurveyInfo(
        seeing_only_obstable, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    stage.check_compatibility(seeing_info)

    bad_table = pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]})
    bad_info = SurveyInfo(
        ObsTable(bad_table, survey_name="missing_psf"),
        passbands=None,
        noise_model=None,
        survey_name="none",
        validate=False,
    )
    with pytest.raises(CompatibilityError):
        stage.check_compatibility(bad_info)

    work = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work, stage)
    psf_model = work._get_internal("psf")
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


def _assert_zero_shift_fft(
    psf_fft: np.ndarray,
    grid: SceneGrid,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """Assert read-only complex128 unit-DC zero-shift FFT across impulse positions."""
    assert psf_fft.dtype == np.complex128
    assert psf_fft.shape == (grid.ny, grid.nx // 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert float(np.max(np.abs(psf_fft.imag))) < 1e-12
    for j0, i0 in impulses:
        delta = np.zeros(grid.shape, dtype=np.float64)
        delta[j0, i0] = 1.0
        conv = np.fft.irfft2(np.fft.rfft2(delta) * psf_fft, s=grid.shape)
        assert np.unravel_index(int(np.argmax(conv)), conv.shape) == (j0, i0)
        assert float(conv.sum()) == pytest.approx(1.0, abs=1e-12)
        dj = (np.arange(grid.ny, dtype=np.float64) - j0 + grid.ny // 2) % grid.ny - grid.ny // 2
        di = (np.arange(grid.nx, dtype=np.float64) - i0 + grid.nx // 2) % grid.nx - grid.nx // 2
        assert abs(float(np.sum(conv * dj[:, None]))) < 1e-12
        assert abs(float(np.sum(conv * di[None, :]))) < 1e-12


@pytest.mark.parametrize("profile", [Gaussian(), Moffat(beta=2.5)])
@pytest.mark.parametrize(
    ("ny", "nx", "convolve_pixel", "impulses"),
    [
        (128, 128, True, ((64, 64), (41, 83))),
        (128, 128, False, ((64, 64), (41, 83))),
        (32, 64, True, ((16, 32), (11, 45))),
    ],
)
def test_psf_to_fourier_zero_centroid_shift_and_dc_gain(
    profile: PSFProfile,
    ny: int,
    nx: int,
    convolve_pixel: bool,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """psf_to_fourier preserves unit DC gain and <1e-12 px shift on square and non-square grids."""
    psf = profile.bind(_make_seeing_obstable(0.8))
    grid = _make_scene_grid(ny, nx)
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=convolve_pixel)
    _assert_zero_shift_fft(psf_fft, grid, impulses)


@pytest.mark.parametrize("profile", [Gaussian(), Moffat(beta=2.5)])
def test_psf_to_fourier_clamps_support_on_compact_grid(profile: PSFProfile) -> None:
    """Compact even grid clamps odd PSF stamp to <= min(ny, nx) - 1 for auto and explicit sizes."""
    psf = profile.bind(_make_seeing_obstable(1.2))
    grid = _make_scene_grid(32, 32)
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=True)
    _assert_zero_shift_fft(psf_fft, grid, ((16, 16), (11, 21)))
    np.testing.assert_array_equal(
        psf_fft, psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=15)
    )
    np.testing.assert_array_equal(
        psf_fft, psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=40)
    )


@pytest.mark.parametrize(("bad_half", "exc_type"), [(0, ValueError), (True, TypeError)])
def test_psf_to_fourier_rejects_invalid_stamp_half_px(bad_half: Any, exc_type: type[Exception]) -> None:
    """psf_to_fourier rejects non-positive and boolean stamp_half_px."""
    psf = Gaussian().bind(_make_seeing_obstable(0.8))
    grid = _make_scene_grid(32, 32)
    with pytest.raises(exc_type):
        psf_to_fourier(psf, 0, grid, stamp_half_px=bad_half)
