"""Unit and decimation tests for template containers and native PSF helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from scipy.special import erf

from emulynx import (
    CompatibilityError,
    PipelineEmulator,
    SceneStage,
    Stage,
    StaticLightStage,
    Workspace,
    emulate_products,
)
from emulynx.images import (
    Gaussian,
    ImagePlane,
    Moffat,
    PerfectTemplates,
    SceneGrid,
    Template,
    TemplatePSF,
    UsePSF,
    psf_native_half_width,
    render_native_psf_stamp,
    scene_grid_for,
)
from emulynx.images import templates as templates_mod
from emulynx.images.grid import _UNIFORM_SCALE_RTOL, PSF_SUPPORT_SIGMA_MULTIPLIER
from emulynx.images.templates import (
    _center_pad_kernel,
    _convolve_static_light_native,
    _native_grid_layout,
)

from .conftest import (
    DipolePSFModel,
    EllipticalPSFModel,
    FakeStaticLightPlane,
    NoisyEstimatedPSFModel,
    make_survey_from_obstable,
    make_visit_context,
)


def _make_unit_kernel(size: int = 5) -> np.ndarray:
    """Return a mutable unit-sum odd square kernel peaked at its center."""
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    k = np.exp(-0.5 * (x * x + y * y) / 1.2)
    return np.asarray(k / k.sum(), dtype=np.float64)


def _make_plane(
    *,
    pixel_scale: float = 0.2,
    rotation: float = 0.0,
    with_variance: bool = True,
    ny: int = 9,
    nx: int = 9,
) -> ImagePlane:
    """Return a small north-up or rotated ImagePlane for Template validation tests."""
    data = np.zeros((ny, nx), dtype=np.float64)
    variance = np.ones((ny, nx), dtype=np.float64) if with_variance else None
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=180.0,
        dec0=0.0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
    )


def test_template_psf_and_template_validation_and_immutability() -> None:
    """Validate TemplatePSF read-only copy isolation and Template scientific invariants."""
    raw = _make_unit_kernel(5)
    raw_copy = raw.copy()
    tpsf = TemplatePSF(kernel=raw, pixel_scale=0.2)
    assert tpsf.kernel.dtype == np.float64
    assert not tpsf.kernel.flags.writeable
    raw[2, 2] += 10.0
    np.testing.assert_array_equal(tpsf.kernel, raw_copy)
    assert tpsf.half_width == 2
    assert tpsf.effective_area == pytest.approx(1.0 / float(np.sum(tpsf.kernel**2)), rel=1e-14)

    bad_kernels: list[tuple[object, float]] = [
        (np.ones(5, dtype=np.float64) / 5.0, 0.2),
        (np.ones((5, 3), dtype=np.float64) / 15.0, 0.2),
        (np.ones((4, 4), dtype=np.float64) / 16.0, 0.2),
        (np.array([[0.5, 0.5, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 0.0]]), 0.2),
        (np.array([[0.5, 0.5, 0.0], [0.0, np.inf, 0.0], [0.0, 0.0, 0.0]]), 0.2),
        (0.5 * _make_unit_kernel(3), 0.2),
        (np.array([[False, True, False], [False, False, False], [False, False, False]]), 0.2),
        (_make_unit_kernel(3), 0.0),
        (_make_unit_kernel(3), -0.2),
        (_make_unit_kernel(3), np.nan),
        (_make_unit_kernel(3), True),  # type: ignore[arg-type]
    ]
    for bad_k, bad_scale in bad_kernels:
        with pytest.raises(ValueError):
            TemplatePSF(kernel=bad_k, pixel_scale=bad_scale)  # type: ignore[arg-type]

    plane = _make_plane(pixel_scale=0.2, rotation=0.0, with_variance=True)
    tmpl = Template(
        image=plane,
        psf=tpsf,
        mean_variance=0.0,
        err_tmpl=(0.01, -0.02),
        obs_indices=(3, 7),
        weights=(0.25, 0.75),
    )
    assert tmpl.astrometric_error is None
    assert tmpl.cell_size_px is None
    assert tmpl.obs_indices == (3, 7)
    assert tmpl.weights == (0.25, 0.75)

    tmpl_meta = Template(
        image=plane,
        psf=tpsf,
        mean_variance=1.5,
        err_tmpl=(0.0, 0.0),
        obs_indices=(0,),
        weights=(1.0,),
        astrometric_error=0.01,
        cell_size_px=4000,
    )
    assert tmpl_meta.astrometric_error == 0.01
    assert tmpl_meta.cell_size_px == 4000

    bad_template_kwargs: list[dict[str, object]] = [
        {"image": _make_plane(rotation=15.0)},
        {"image": _make_plane(with_variance=False)},
        {"image": _make_plane(pixel_scale=0.1)},
        {"mean_variance": -1e-6},
        {"mean_variance": np.nan},
        {"mean_variance": np.inf},
        {"err_tmpl": (0.0,)},
        {"err_tmpl": (0.0, np.nan)},
        {"err_tmpl": (np.inf, 0.0)},
        {"obs_indices": (), "weights": ()},
        {"obs_indices": (-1,), "weights": (1.0,)},
        {"obs_indices": (0, 1), "weights": (1.0,)},
        {"obs_indices": (0, 1), "weights": (0.5, 0.6)},
        {"obs_indices": (0, 1), "weights": (0.0, 1.0)},
        {"obs_indices": (0, 1), "weights": (-0.2, 1.2)},
        {"obs_indices": (0,), "weights": (np.nan,)},
        {"astrometric_error": -0.01},
        {"astrometric_error": np.nan},
        {"cell_size_px": 0},
        {"cell_size_px": -10},
        {"cell_size_px": 4000.0},
    ]
    for overrides in bad_template_kwargs:
        kwargs: dict[str, object] = {
            "image": plane,
            "psf": tpsf,
            "mean_variance": 0.5,
            "err_tmpl": (0.0, 0.0),
            "obs_indices": (0,),
            "weights": (1.0,),
        }
        kwargs.update(overrides)
        with pytest.raises((TypeError, ValueError)):
            Template(**kwargs)  # type: ignore[arg-type]


def test_center_pad_kernel_preserves_center_and_sum() -> None:
    """Padding embeds a smaller kernel centered on the new peak without renormalizing or flipping."""
    kernel = _make_unit_kernel(7)
    kernel[3, 3] += 0.1
    kernel[2, 5] += 0.05
    kernel /= kernel.sum()

    padded = _center_pad_kernel(kernel, target_half=6)
    assert padded.shape == (13, 13)
    assert np.unravel_index(int(np.argmax(padded)), padded.shape) == (6, 6)
    assert float(padded.sum()) == pytest.approx(1.0, rel=1e-15, abs=1e-15)
    np.testing.assert_array_equal(padded[3:10, 3:10], kernel)
    assert float(padded[:3, :].sum() + padded[10:, :].sum() + padded[:, :3].sum() + padded[:, 10:].sum()) == (
        0.0
    )

    assert _center_pad_kernel(kernel, target_half=3) is kernel


def test_render_native_psf_stamp_and_half_width(make_seeing_obstable) -> None:
    """Native PSF stamp uses canonical support width, unit sum, and honors center_offset."""
    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    psf = Gaussian().bind(obs)
    expected_half = max(
        1, math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * math.sqrt(psf.effective_area(0) / (4.0 * math.pi))) + 1
    )
    half = psf_native_half_width(psf, 0)
    assert half == expected_half

    stamp = render_native_psf_stamp(psf, 0, 0.2, center_offset=(0.06, -0.04))
    assert stamp.shape == (2 * half + 1, 2 * half + 1)
    assert float(stamp.sum()) == pytest.approx(1.0, abs=1e-14)
    coords = (np.arange(2 * half + 1, dtype=np.float64) - half) * 0.2
    assert float(np.sum(stamp * coords[None, :])) == pytest.approx(0.06, abs=1e-4)
    assert float(np.sum(stamp * coords[:, None])) == pytest.approx(-0.04, abs=1e-4)

    sigma = 0.8 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)
    x = coords - 0.06
    y = coords + 0.04
    gx = 0.5 * (erf((x + 0.1) * inv_sqrt2_sigma) - erf((x - 0.1) * inv_sqrt2_sigma))
    gy = 0.5 * (erf((y + 0.1) * inv_sqrt2_sigma) - erf((y - 0.1) * inv_sqrt2_sigma))
    expected = np.outer(gy, gx)
    expected /= expected.sum()
    np.testing.assert_allclose(stamp, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    ("origin_i", "origin_j"),
    [(-32, -32), (-31, -30)],
    ids=["even_origin", "odd_origin"],
)
@pytest.mark.parametrize(
    ("profile", "flux_tol"),
    [(Gaussian(), 1e-5), (Moffat(beta=2.5), 1e-3)],
    ids=["gaussian", "moffat_2p5"],
)
@pytest.mark.parametrize("phase", [(0, 0), (1, 0), (0, 1), (1, 1)], ids=["00", "10", "01", "11"])
def test_native_decimation_all_four_phases_and_odd_origin(
    make_seeing_obstable,
    origin_i: int,
    origin_j: int,
    profile: object,
    flux_tol: float,
    phase: tuple[int, int],
) -> None:
    """Decimation aligns tangent (0, 0) to integer native pixel and preserves flux and centroid."""
    native_scale = 0.2
    obs = make_seeing_obstable(0.8, pixel_scale=native_scale)
    psf = profile.bind(obs)  # type: ignore[attr-defined]
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_scale,
        oversampling=2,
        nx=64,
        ny=64,
        origin_i=origin_i,
        origin_j=origin_j,
        pad_native_px=0,
    )
    layout = _native_grid_layout(grid)
    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = layout

    native_plane = ImagePlane(
        data=np.zeros((ny_nat, nx_nat), dtype=np.float64),
        variance=None,
        ra0=grid.ra0,
        dec0=grid.dec0,
        rotation=0.0,
        pixel_scale=native_scale,
        origin_i=origin_i_nat,
        origin_j=origin_j_nat,
    )

    di, dj = phase
    imp_i = -origin_i + di
    imp_j = -origin_j + dj
    x_true, y_true = grid.pixel_to_plane(float(imp_i), float(imp_j))

    delta = np.zeros(grid.shape, dtype=np.float64)
    delta[imp_j, imp_i] = 1.0
    static_fft = np.fft.rfft2(delta)
    native_img = _convolve_static_light_native(static_fft, psf, 0, grid, layout)

    assert native_img.shape == (ny_nat, nx_nat)
    total_flux = float(native_img.sum())
    assert abs(total_flux - 1.0) < flux_tol

    ii, jj = np.meshgrid(
        np.arange(nx_nat, dtype=np.float64),
        np.arange(ny_nat, dtype=np.float64),
    )
    i_cent = float(np.sum(native_img * ii) / total_flux)
    j_cent = float(np.sum(native_img * jj) / total_flux)
    x_cent, y_cent = native_plane.pixel_to_plane(i_cent, j_cent)
    assert abs(float(x_cent) - float(x_true)) / native_scale < 1e-3
    assert abs(float(y_cent) - float(y_true)) / native_scale < 1e-3


def test_convolve_static_light_native_short_circuits_empty(
    make_seeing_obstable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """None or all-zero static_fft returns exact zeros without invoking psf_to_fourier or irfft2."""
    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    psf = Gaussian().bind(obs)
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=16,
        ny=16,
        origin_i=-7,
        origin_j=-9,
        pad_native_px=0,
    )
    layout = _native_grid_layout(grid)
    ny_nat, nx_nat = layout[0], layout[1]

    def _fail(*args: object, **kwargs: object) -> object:
        raise AssertionError("FFT/PSF helper should not be called for empty static_fft.")

    monkeypatch.setattr(templates_mod, "psf_to_fourier", _fail)
    monkeypatch.setattr(np.fft, "irfft2", _fail)

    for static_fft in (None, np.zeros((grid.ny, grid.nx // 2 + 1), dtype=np.complex128)):
        out = _convolve_static_light_native(static_fft, psf, 0, grid, layout)
        assert out.shape == (ny_nat, nx_nat)
        assert out.dtype == np.float64
        np.testing.assert_array_equal(out, np.zeros((ny_nat, nx_nat), dtype=np.float64))


@pytest.mark.parametrize(
    ("profile", "flux_tol"),
    [(Gaussian(), 1e-5), (Moffat(beta=2.5), 1e-3)],
    ids=["gaussian", "moffat_2p5"],
)
def test_perfect_templates_with_duck_typed_static_light(
    make_seeing_obstable: Callable[..., ObsTable],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    profile: Any,
    flux_tol: float,
) -> None:
    """PerfectTemplates produces noise-free native Template conserving flux and centroid."""
    native_scale = 0.2
    obs = make_seeing_obstable(0.8, pixel_scale=native_scale)
    survey = make_survey_from_obstable(obs)
    visit = make_visit_context(0, 60000.0, "r", pixel_scale=native_scale)
    work = make_workspace(survey_info=survey, visit=visit)
    run_stage_in_workspace(work, UsePSF(profile), stage_idx=0)

    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_scale,
        oversampling=2,
        nx=64,
        ny=64,
        origin_i=-31,
        origin_j=-29,
        pad_native_px=0,
    )
    imp_i, imp_j = -grid.origin_i + 3, -grid.origin_j - 5
    x_true, y_true = grid.pixel_to_plane(float(imp_i), float(imp_j))
    total_flux_true = 250.0
    oversampled = np.zeros(grid.shape, dtype=np.float64)
    oversampled[imp_j, imp_i] = total_flux_true
    fake_static = FakeStaticLightPlane(grid, {visit.filter: oversampled})

    with work._stage_scope(
        1, Stage(), reads=frozenset(), writes=frozenset({"static_light"}), nested_specs={}
    ):
        work["static_light"] = fake_static

    stage = PerfectTemplates()

    run_stage_in_workspace(work, stage, stage_idx=2)
    with work._stage_scope(
        3, Stage(), reads=frozenset({"template", "psf"}), writes=frozenset(), nested_specs={}
    ):
        tmpl = work["template"]
        psf = work["psf"]

    assert isinstance(tmpl, Template)
    layout = _native_grid_layout(grid)
    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = layout
    assert tmpl.image.shape == (ny_nat, nx_nat)
    assert tmpl.image.origin_i == origin_i_nat
    assert tmpl.image.origin_j == origin_j_nat
    assert tmpl.image.pixel_scale == native_scale
    assert tmpl.image.rotation == 0.0
    assert not tmpl.image.data.flags.writeable
    assert tmpl.image.variance is not None
    assert not tmpl.image.variance.flags.writeable
    np.testing.assert_array_equal(tmpl.image.variance, 0.0)
    assert tmpl.mean_variance == 0.0
    assert tmpl.err_tmpl == (0.0, 0.0)
    assert tmpl.obs_indices == (visit.obs_idx,)
    assert tmpl.weights == (1.0,)
    assert tmpl.astrometric_error is None
    assert tmpl.cell_size_px is None

    assert tmpl.psf.pixel_scale == native_scale
    assert not tmpl.psf.kernel.flags.writeable
    expected_psf = render_native_psf_stamp(psf, visit.obs_idx, native_scale)
    np.testing.assert_allclose(tmpl.psf.kernel, expected_psf, rtol=1e-14, atol=1e-14)

    flux_meas = float(tmpl.image.data.sum())
    assert abs(flux_meas - total_flux_true) / total_flux_true < flux_tol
    ii, jj = np.meshgrid(np.arange(nx_nat, dtype=np.float64), np.arange(ny_nat, dtype=np.float64))
    i_cent = float(np.sum(tmpl.image.data * ii) / flux_meas)
    j_cent = float(np.sum(tmpl.image.data * jj) / flux_meas)
    x_cent, y_cent = tmpl.image.pixel_to_plane(i_cent, j_cent)
    assert abs(float(x_cent) - float(x_true)) / native_scale < 1e-3
    assert abs(float(y_cent) - float(y_true)) / native_scale < 1e-3


def test_perfect_templates_static_light_none_point_source_pipeline(
    make_seeing_obstable: Callable[..., ObsTable],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """With StaticLightStage() writing None, PerfectTemplates builds a zero-flux native Template."""
    native_scale = 0.2
    obs = make_seeing_obstable(0.8, pixel_scale=native_scale)
    survey = make_survey_from_obstable(obs)
    visit = make_visit_context(0, 60000.0, "r", pixel_scale=native_scale)
    work = make_workspace(survey_info=survey, visit=visit)

    run_stage_in_workspace(work, UsePSF(Gaussian()), stage_idx=0)
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
    run_stage_in_workspace(work, PerfectTemplates(), stage_idx=2)

    with work._stage_scope(
        3,
        Stage(),
        reads=frozenset({"components", "psf", "static_light", "template"}),
        writes=frozenset(),
        nested_specs={},
    ):
        assert work["static_light"] is None
        psf = work["psf"]
        tmpl = work["template"]
        expected_grid = scene_grid_for(work)

    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = _native_grid_layout(expected_grid)
    assert isinstance(tmpl, Template)
    assert tmpl.image.shape == (ny_nat, nx_nat)
    assert tmpl.image.origin_i == origin_i_nat
    assert tmpl.image.origin_j == origin_j_nat
    assert tmpl.image.pixel_scale == expected_grid.native_pixel_scale
    assert tmpl.image.rotation == 0.0
    np.testing.assert_array_equal(tmpl.image.data, 0.0)
    assert tmpl.image.variance is not None
    np.testing.assert_array_equal(tmpl.image.variance, 0.0)
    assert tmpl.mean_variance == 0.0
    assert tmpl.err_tmpl == (0.0, 0.0)
    assert tmpl.obs_indices == (visit.obs_idx,)
    assert tmpl.weights == (1.0,)
    assert tmpl.astrometric_error is None
    assert tmpl.cell_size_px is None
    expected_psf = render_native_psf_stamp(psf, visit.obs_idx, expected_grid.native_pixel_scale)
    np.testing.assert_allclose(tmpl.psf.kernel, expected_psf, rtol=1e-14, atol=1e-14)


def test_perfect_templates_check_compatibility_rejects_non_uniform_pixel_scale() -> None:
    """check_compatibility raises CompatibilityError when ObsTable pixel_scale varies by row."""
    table = pd.DataFrame(
        {
            "ra": [180.0, 180.01],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "filter": ["r", "r"],
            "seeing": [0.8, 0.9],
            "pixel_scale": [0.2, 0.25],
        }
    )
    survey = make_survey_from_obstable(ObsTable(table, survey_name="non_uniform"))
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        PerfectTemplates().check_compatibility(survey)


def test_perfect_templates_on_demand_laziness_in_pipeline_emulator(
    monkeypatch: pytest.MonkeyPatch,
    make_survey_info: Callable[..., Any],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """PerfectTemplates stays idle unless a downstream stage reads 'template', then runs per visit."""
    si = make_survey_info(
        name="none",
        n_visits=3,
        filters=["r", "g", "r"],
        pixel_scale=0.2,
        seeing=[0.7, 0.9, 1.1],
        times=[60000.0, 60001.0, 60002.0],
    )
    nf = make_nested_frame(
        [
            comp_row(
                row_id=0,
                ra=180.0,
                dec=0.0,
                lc=[
                    obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r"),
                    obs_dict(obs_idx=1, mjd=60001.0, flux=120.0, band="g"),
                    obs_dict(obs_idx=2, mjd=60002.0, flux=140.0, band="r"),
                ],
            )
        ]
    )

    calls: list[int] = []
    orig_run = PerfectTemplates.run

    def _spy_run(self: PerfectTemplates, work: Workspace) -> None:
        assert work.visit is not None
        calls.append(work.visit.obs_idx)
        orig_run(self, work)

    monkeypatch.setattr(PerfectTemplates, "run", _spy_run)

    emu_unused = PipelineEmulator(
        [SceneStage(), UsePSF(Gaussian()), StaticLightStage(), PerfectTemplates()],
        stamp_size=31,
    )
    emulate_products({"sn": nf}, si, emulators={"none": emu_unused}, rng=5, progress_bar=False)
    assert calls == []

    seen_templates: list[tuple[int, Template]] = []

    class _TemplateConsumer(Stage):
        scope = "visit"
        on_demand = False
        reads = ("template",)
        writes = ()

        def run(self, work: Workspace) -> None:
            assert work.visit is not None
            seen_templates.append((work.visit.obs_idx, work["template"]))

    emu_used = PipelineEmulator(
        [SceneStage(), UsePSF(Gaussian()), StaticLightStage(), PerfectTemplates(), _TemplateConsumer()],
        stamp_size=31,
    )
    emulate_products({"sn": nf}, si, emulators={"none": emu_used}, rng=5, progress_bar=False)
    assert calls == [0, 1, 2]
    assert [obs_idx for obs_idx, _ in seen_templates] == [0, 1, 2]
    for obs_idx, tmpl in seen_templates:
        assert isinstance(tmpl, Template)
        assert tmpl.obs_indices == (obs_idx,)
        assert tmpl.weights == (1.0,)
        np.testing.assert_array_equal(tmpl.image.data, 0.0)


def test_perfect_templates_expands_grid_for_cutout_size_and_psf_support(
    make_seeing_obstable: Callable[..., ObsTable],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """PerfectTemplates expands its native grid for image_cutout_size=102 and wide PSF support."""
    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    survey = make_survey_from_obstable(obs)
    visit = make_visit_context(0, 60000.0, "r", pixel_scale=0.2)

    base_work = make_workspace(survey_info=survey, visit=visit, stamp_size=51, image_cutout_size=51)
    run_stage_in_workspace(base_work, UsePSF(Gaussian()), stage_idx=0)
    run_stage_in_workspace(base_work, StaticLightStage(), stage_idx=1)
    run_stage_in_workspace(base_work, PerfectTemplates(), stage_idx=2)
    with base_work._stage_scope(
        3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}
    ):
        base_tmpl = base_work["template"]

    work = make_workspace(survey_info=survey, visit=visit, stamp_size=51, image_cutout_size=102)
    with work._stage_scope(0, Stage(), reads=frozenset(), writes=frozenset({"psf"}), nested_specs={}):
        work["psf"] = EllipticalPSFModel(obs, fixed_half_width=32)
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
    run_stage_in_workspace(work, PerfectTemplates(), stage_idx=2)
    with work._stage_scope(
        3,
        Stage(),
        reads=frozenset({"components", "psf", "template"}),
        writes=frozenset(),
        nested_specs={},
    ):
        tmpl = work["template"]
        expected_grid = scene_grid_for(work)

    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = _native_grid_layout(expected_grid)
    assert isinstance(tmpl, Template) and isinstance(base_tmpl, Template)
    assert tmpl.image.shape == (ny_nat, nx_nat)
    assert (tmpl.image.origin_i, tmpl.image.origin_j) == (origin_i_nat, origin_j_nat)
    assert tmpl.image.shape[0] > base_tmpl.image.shape[0]
    assert tmpl.image.shape[1] > base_tmpl.image.shape[1]


def test_template_psf_is_isotropic_and_template_true_psf_validation() -> None:
    """Validate TemplatePSF.is_isotropic strict bool typing and Template.true_psf scale matching."""
    kernel = _make_unit_kernel(5)
    tpsf_default = TemplatePSF(kernel=kernel, pixel_scale=0.2)
    assert tpsf_default.is_isotropic is False

    tpsf_iso = TemplatePSF(kernel=kernel, pixel_scale=0.2, is_isotropic=True)
    assert tpsf_iso.is_isotropic is True

    for bad_iso in (1, np.bool_(True)):
        with pytest.raises(TypeError, match="is_isotropic"):
            TemplatePSF(kernel=kernel, pixel_scale=0.2, is_isotropic=bad_iso)  # type: ignore[arg-type]

    plane = _make_plane(pixel_scale=0.2, rotation=0.0, with_variance=True)
    tmpl_default = Template(
        image=plane,
        psf=tpsf_iso,
        mean_variance=0.0,
        err_tmpl=(0.0, 0.0),
        obs_indices=(0,),
        weights=(1.0,),
    )
    assert tmpl_default.true_psf is None

    close_true_psf = TemplatePSF(
        kernel=kernel, pixel_scale=0.2 * (1.0 + 0.5 * _UNIFORM_SCALE_RTOL), is_isotropic=False
    )
    tmpl_dual = Template(
        image=plane,
        psf=tpsf_iso,
        mean_variance=0.0,
        err_tmpl=(0.0, 0.0),
        obs_indices=(0,),
        weights=(1.0,),
        true_psf=close_true_psf,
    )
    assert tmpl_dual.true_psf is close_true_psf

    for bad_psf in (None, kernel):
        with pytest.raises(TypeError, match=r"Template\.psf"):
            Template(
                image=plane,
                psf=bad_psf,  # type: ignore[arg-type]
                mean_variance=0.0,
                err_tmpl=(0.0, 0.0),
                obs_indices=(0,),
                weights=(1.0,),
            )

    with pytest.raises(TypeError, match="true_psf"):
        Template(
            image=plane,
            psf=tpsf_iso,
            mean_variance=0.0,
            err_tmpl=(0.0, 0.0),
            obs_indices=(0,),
            weights=(1.0,),
            true_psf=kernel,  # type: ignore[arg-type]
        )

    mismatched_true_psf = TemplatePSF(kernel=kernel, pixel_scale=0.2 * (1.0 + 2.0 * _UNIFORM_SCALE_RTOL))
    with pytest.raises(ValueError, match="true_psf"):
        Template(
            image=plane,
            psf=tpsf_iso,
            mean_variance=0.0,
            err_tmpl=(0.0, 0.0),
            obs_indices=(0,),
            weights=(1.0,),
            true_psf=mismatched_true_psf,
        )


@pytest.mark.parametrize("profile", [Gaussian(), Moffat(beta=2.5)], ids=["gaussian", "moffat_2p5"])
def test_perfect_templates_analytic_psf_is_isotropic_no_extra_render(
    make_seeing_obstable: Callable[..., ObsTable],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    profile: Any,
) -> None:
    """Analytic isotropic PSFs set is_isotropic=True, true_psf=None, and render only once."""
    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    survey = make_survey_from_obstable(obs)
    visit = make_visit_context(0, 60000.0, "r", pixel_scale=0.2)
    work = make_workspace(survey_info=survey, visit=visit)
    run_stage_in_workspace(work, UsePSF(profile), stage_idx=0)
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)

    with work._stage_scope(2, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work["psf"]
        assert psf.estimated is psf
        assert psf.is_isotropic is True

    render_calls = 0
    orig_render = psf.render

    def _counting_render(obs_idx: int, grid_spec: Any) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        return orig_render(obs_idx, grid_spec)

    monkeypatch.setattr(psf, "render", _counting_render)
    run_stage_in_workspace(work, PerfectTemplates(), stage_idx=3)

    with work._stage_scope(4, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}):
        tmpl = work["template"]

    assert isinstance(tmpl, Template)
    assert tmpl.psf.is_isotropic is True
    assert tmpl.true_psf is None
    assert render_calls == 1


@pytest.mark.parametrize("est_kind", ["dipole", "gaussian"], ids=["dipole_est", "gaussian_est"])
def test_perfect_templates_dual_psf_separation_and_signed_wings(
    make_seeing_obstable: Callable[..., ObsTable],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    est_kind: str,
) -> None:
    """PerfectTemplates renders pixels and true_psf from true model while storing est model in psf."""
    native_scale = 0.2
    obs = make_seeing_obstable(0.8, pixel_scale=native_scale)
    survey = make_survey_from_obstable(obs)
    visit = make_visit_context(0, 60000.0, "r", pixel_scale=native_scale)
    work = make_workspace(survey_info=survey, visit=visit)

    true_model = DipolePSFModel(
        obs,
        sigma_arcsec=0.45 if est_kind == "dipole" else 0.32,
        lobe_offset_arcsec=0.5,
        lobe_amp=0.3,
        neg_ring_amp=0.05,
        fixed_half_width=14 if est_kind == "dipole" else 11,
    )
    est_model: Any = (
        DipolePSFModel(
            obs,
            sigma_arcsec=0.30,
            lobe_offset_arcsec=0.35,
            lobe_amp=0.15,
            neg_ring_amp=0.06,
            fixed_half_width=10,
        )
        if est_kind == "dipole"
        else Gaussian().bind(obs)
    )
    wrapped = NoisyEstimatedPSFModel(true_model, est_model)
    assert wrapped.estimated is est_model
    assert wrapped.estimated is not wrapped
    assert est_model.estimated is est_model

    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_scale,
        oversampling=2,
        nx=64,
        ny=64,
        origin_i=-32,
        origin_j=-32,
        pad_native_px=0,
    )
    oversampled = np.zeros(grid.shape, dtype=np.float64)
    oversampled[-grid.origin_j, -grid.origin_i] = 100.0
    fake_static = FakeStaticLightPlane(grid, {visit.filter: oversampled})

    with work._stage_scope(0, Stage(), reads=frozenset(), writes=frozenset({"psf"}), nested_specs={}):
        work["psf"] = wrapped
    with work._stage_scope(
        1, Stage(), reads=frozenset(), writes=frozenset({"static_light"}), nested_specs={}
    ):
        work["static_light"] = fake_static

    run_stage_in_workspace(work, PerfectTemplates(), stage_idx=2)
    with work._stage_scope(3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}):
        tmpl = work["template"]

    layout = _native_grid_layout(grid)
    static_fft = fake_static.fourier(visit.filter)
    expected_img = _convolve_static_light_native(static_fft, true_model, visit.obs_idx, grid, layout)
    est_img = _convolve_static_light_native(static_fft, est_model, visit.obs_idx, grid, layout)
    expected_est_kernel = render_native_psf_stamp(est_model, visit.obs_idx, native_scale, rotation=0.0)
    expected_true_kernel = render_native_psf_stamp(true_model, visit.obs_idx, native_scale, rotation=0.0)

    assert isinstance(tmpl, Template)
    np.testing.assert_allclose(tmpl.image.data, expected_img, rtol=1e-14, atol=1e-14)
    assert float(np.max(np.abs(tmpl.image.data - est_img))) > 1e-2

    assert tmpl.psf.is_isotropic is est_model.is_isotropic
    assert not tmpl.psf.kernel.flags.writeable
    np.testing.assert_allclose(tmpl.psf.kernel, expected_est_kernel, rtol=1e-14, atol=1e-14)
    if est_kind == "dipole":
        assert float(tmpl.psf.kernel.min()) < 0.0

    assert tmpl.true_psf is not None
    assert tmpl.true_psf is not tmpl.psf
    assert tmpl.true_psf.is_isotropic is true_model.is_isotropic
    assert not tmpl.true_psf.kernel.flags.writeable
    np.testing.assert_allclose(tmpl.true_psf.kernel, expected_true_kernel, rtol=1e-14, atol=1e-14)
    assert float(tmpl.true_psf.kernel.min()) < 0.0
    assert tmpl.true_psf.kernel.shape != tmpl.psf.kernel.shape


def test_render_native_psf_stamp_and_perfect_templates_reject_wrong_shape(
    make_seeing_obstable: Callable[..., ObsTable],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Custom PSFModel.render returning (size - 1, size - 1) raises ValueError."""

    class _WrongShapePSFModel(DipolePSFModel):
        def render(self, obs_idx: int, grid_spec: Any) -> np.ndarray:
            _ = obs_idx
            size = grid_spec.shape[0] - 1
            return np.full((size, size), 1.0 / (size * size), dtype=np.float64)

    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    bad_psf = _WrongShapePSFModel(obs, fixed_half_width=5)
    with pytest.raises(ValueError, match="PSFModel.render returned shape"):
        render_native_psf_stamp(bad_psf, 0, 0.2, rotation=0.0)

    visit = make_visit_context(0, 60000.0, "r", pixel_scale=0.2)
    work = make_workspace(survey_info=make_survey_from_obstable(obs), visit=visit)
    with work._stage_scope(0, Stage(), reads=frozenset(), writes=frozenset({"psf"}), nested_specs={}):
        work["psf"] = bad_psf
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
    with pytest.raises(ValueError, match="PSFModel.render returned shape"):
        run_stage_in_workspace(work, PerfectTemplates(), stage_idx=2)
