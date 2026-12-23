"""Unit tests for CoaddTemplates scene caching, accumulation, and shared-noise covariance."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx import CompatibilityError, Stage, StaticLightStage, Workspace
from emulynx.components import ComponentTable, build_component_table
from emulynx.images import (
    DEFAULT_DETECTOR_CELL_PX,
    TEMPLATE_NOISE_STREAM,
    CoaddTemplates,
    Gaussian,
    ImagePlane,
    Moffat,
    SceneGrid,
    Template,
    draw_astrometric_error,
    draw_visit_pixel_noise,
    psf_native_half_width,
    render_native_psf_stamp,
    scene_grid_for,
    visit_background_variance,
    visit_pixel_variance,
)
from emulynx.images import templates as _templates_mod
from emulynx.images.templates import (
    _center_pad_kernel,
    _convolve_static_light_native,
    _native_grid_layout,
    _SceneTemplateCache,
)
from emulynx.sampler import sky_to_tangent, tangent_to_sky

from .conftest import (
    DipolePSFModel,
    EllipticalPSFModel,
    FakeStaticLightPlane,
    NoisyEstimatedPSFModel,
    make_survey_from_obstable,
    make_visit_context,
)


def _init_scene_cache(work: Workspace, run_stage: Callable[..., None]) -> _SceneTemplateCache:
    """Populate static_light=None and build _SceneTemplateCache within a declared stage scope."""
    run_stage(work, StaticLightStage(), stage_idx=0)
    with work._stage_scope(
        1,
        Stage(),
        reads=frozenset({"components", "psf", "static_light"}),
        writes=frozenset(),
        nested_specs={},
    ):
        return _SceneTemplateCache.from_workspace(work)


@pytest.mark.parametrize("single_band", [False, True], ids=["series_filter", "scalar_filter"])
def test_scene_cache_single_range_search_and_band_ordering(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    single_band: bool,
) -> None:
    """from_workspace runs range_search once, includes non-component visits, and sorts by (time, obs_idx)."""
    # Visits 2..5 are non-component visits covering (180, 0); visit 6 is outside radius=1.0 deg.
    data: dict[str, Any] = {
        "ra": [180.0, 180.05, 179.95, 180.1, 180.02, 179.98, 220.0],
        "dec": [0.0, 0.02, -0.02, 0.0, 0.01, -0.01, 30.0],
        "time": [60010.0, 60005.0, 60010.0, 60002.0, 60005.0, 60001.0, 60000.0],
        "seeing": [0.8] * 7,
    }
    if single_band:
        obs = ObsTable(pd.DataFrame(data), filter="r", pixel_scale=0.2, radius=1.0, survey_name="s1")
    else:
        df_mb = pd.DataFrame({**data, "filter": ["r", "g", "r", "r", "g", "r", "r"]})
        obs = ObsTable(df_mb, pixel_scale=0.2, radius=1.0, survey_name="s2")
    work = make_workspace(survey_info=make_survey_from_obstable(obs))
    search_calls: list[tuple[float, float]] = []
    orig_search = ObsTable.range_search

    def _spy(self: ObsTable, ra: Any, dec: Any, *a: Any, **k: Any) -> Any:
        search_calls.append((float(ra), float(dec)))
        return orig_search(self, ra, dec, *a, **k)

    monkeypatch.setattr(ObsTable, "range_search", _spy)
    cache = _init_scene_cache(work, run_stage_in_workspace)

    assert search_calls == [(cache.grid.ra0, cache.grid.dec0)]
    ny_nat, nx_nat, oi, oj, _, _ = expected_layout = _native_grid_layout(cache.grid)
    assert cache.layout == expected_layout
    assert cache.rel_i_2d.shape == cache.rel_j_2d.shape == (ny_nat, nx_nat)
    assert cache.rel_i_2d.dtype == cache.rel_j_2d.dtype == np.int64
    assert (int(cache.rel_i_2d[0, 0]), int(cache.rel_j_2d[0, 0])) == (oi, oj)
    assert (int(cache.rel_i_2d[-1, -1]), int(cache.rel_j_2d[-1, -1])) == (oi + nx_nat - 1, oj + ny_nat - 1)
    if single_band:
        exp_bands = {"r": ([5, 3, 1, 4, 0, 2], [60001.0, 60002.0, 60005.0, 60005.0, 60010.0, 60010.0])}
        got_t = [cache.visit_time(b, o, fallback=9.0) for b, o in (("r", 3), ("r", 99), ("z", 3))]
        assert got_t == [60002.0, 9.0, 9.0]
    else:
        exp_bands = {
            "r": ([5, 3, 0, 2], [60001.0, 60002.0, 60010.0, 60010.0]),
            "g": ([1, 4], [60005.0, 60005.0]),
        }
    assert set(cache.covering_by_band) == set(exp_bands)
    for b, (exp_obs, exp_t) in exp_bands.items():
        b_times, b_obs = cache.covering_by_band[b]
        assert not b_obs.flags.writeable
        np.testing.assert_array_equal(b_obs, exp_obs)
        np.testing.assert_array_equal(b_times, exp_t)
        assert cache.obs_order_by_band[b] == {o: i for i, o in enumerate(exp_obs)}


def test_scene_cache_empty_range_search(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Zero covering visits leave band dictionaries empty and candidate_visits returns empty int64."""
    df = pd.DataFrame({"ra": [10.0], "dec": [-30.0], "time": [60000.0], "filter": ["r"], "seeing": [0.8]})
    obs = ObsTable(df, pixel_scale=0.2, radius=1.0, survey_name="cache_empty")
    cache = _init_scene_cache(
        make_workspace(survey_info=make_survey_from_obstable(obs)), run_stage_in_workspace
    )
    assert cache.covering_by_band == {} and cache.obs_order_by_band == {}
    out = cache.candidate_visits("r", 70000.0)
    assert out.dtype == np.int64 and out.size == 0


def test_scene_cache_incremental_history_exclusion_shuffled_and_duplicates(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Incremental history updates exclude shuffled and duplicate detected obs_idx strictly before cutoff."""
    df = pd.DataFrame(
        {
            "ra": [180.0] * 6 + [220.0],
            "dec": [0.0] * 6 + [30.0],
            "time": [60010.0, 60003.0, 60003.0, 60005.0, 60001.0, 60004.0, 60006.0],
            "filter": ["r", "r", "r", "g", "r", "r", "r"],
            "seeing": [0.8] * 7,
        }
    )
    obs = ObsTable(df, pixel_scale=0.2, radius=1.0, survey_name="cache_history")
    work = make_workspace(survey_info=make_survey_from_obstable(obs))
    cache = _init_scene_cache(work, run_stage_in_workspace)
    history = work._history

    # Canonical r-band order: (4 @ 60001), (1 @ 60003), (2 @ 60003), (5 @ 60004), (0 @ 60010); row 6 outside.
    unknown = cache.candidate_visits("z", 70000.0)
    assert unknown.dtype == np.int64 and unknown.size == 0
    assert cache.candidate_visits("r", 60001.0).size == 0
    np.testing.assert_array_equal(cache.candidate_visits("r", 60003.0), [4])
    unexcluded = cache.candidate_visits("r", 60010.0)
    assert not unexcluded.flags.writeable and np.shares_memory(unexcluded, cache.covering_by_band["r"][1])
    np.testing.assert_array_equal(unexcluded, [4, 1, 2, 5])

    # Batch 1: obs_idx=5 with two duplicate detections; prefix before first excluded stays zero-copy.
    history._append_visit(
        make_visit_context(5, 60004.0, "r"), pd.DataFrame({"flux": [100.0, 120.0]}), None, None, scene_id=0
    )
    cache.update_detected_history(history)
    prefix_view = cache.candidate_visits("r", 60004.0)
    assert cache.last_n_detections == 2 and np.shares_memory(prefix_view, cache.covering_by_band["r"][1])
    np.testing.assert_array_equal(prefix_view, [4, 1, 2])
    np.testing.assert_array_equal(cache.candidate_visits("r", 60010.0), [4, 1, 2])

    # Batch 2: non-monotonic obs_idx=1 and real outside-footprint obs_idx=6.
    for oid, mjd, flx in ((1, 60003.0, 80.0), (6, 60006.0, 90.0)):
        history._append_visit(
            make_visit_context(oid, mjd, "r"), pd.DataFrame({"flux": [flx]}), None, None, scene_id=0
        )
    cache.update_detected_history(history)
    assert cache.last_n_detections == 4
    np.testing.assert_array_equal(cache.candidate_visits("r", 60010.0), [4, 2])
    np.testing.assert_array_equal(cache.candidate_visits("r", 70000.0), [4, 2, 0])

    # Idempotent when no new detections were appended.
    cache.update_detected_history(history)
    assert cache.last_n_detections == 4
    np.testing.assert_array_equal(cache.candidate_visits("r", 70000.0), [4, 2, 0])


def _make_fake_static(
    grid: SceneGrid, impulses: tuple[tuple[int, int, float], ...] = ()
) -> FakeStaticLightPlane:
    """Build a duck-typed StaticLightPlane with optional ``(j, i, flux)`` impulses."""
    arr = np.zeros(grid.shape, dtype=np.float64)
    for j, i, flux in impulses:
        arr[j, i] = flux
    return FakeStaticLightPlane(grid, {"r": arr})


def _make_coadd_obstable(
    *,
    seeing: list[float] | None = None,
    sky_bg_e: list[float] | None = None,
    zp: list[float] | None = None,
    times: list[float] | None = None,
    read_noise: list[float] | None = None,
    dark_current: list[float] | None = None,
    radius: float | None = 1.0,
) -> ObsTable:
    """Build a multi-visit ObsTable carrying full pixel-variance, seeing, and rotation metadata."""
    seeing_v = [0.8] if seeing is None else seeing
    n = len(seeing_v)
    table = pd.DataFrame(
        {
            "ra": [180.0 + 0.01 * i for i in range(n)],
            "dec": [0.005 * (i - 1) for i in range(n)],
            "time": [60000.0 + float(i) for i in range(n)] if times is None else times,
            "filter": ["r"] * n,
            "seeing": seeing_v,
            "rotation": [15.0 * i for i in range(n)],
            "zp": [1.0] * n if zp is None else zp,
            "sky_bg_e": [400.0] * n if sky_bg_e is None else sky_bg_e,
            "read_noise": [5.0 + float(i) for i in range(n)] if read_noise is None else read_noise,
            "dark_current": [0.02] * n if dark_current is None else dark_current,
            "exptime": [30.0] * n,
            "nexposure": [1.0 + (i % 2) for i in range(n)],
        }
    )
    kwargs: dict[str, Any] = {"pixel_scale": 0.2, "survey_name": "coadd_test"}
    if radius is not None:
        kwargs["radius"] = radius
    return ObsTable(table, **kwargs)


@pytest.fixture
def make_components(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> Callable[..., ComponentTable]:
    """Return a builder creating a ComponentTable from ``(ra, dec, lc)`` specs."""

    def _build(
        sources: list[tuple[float, float, list[tuple[int, float, float, str]]]],
    ) -> ComponentTable:
        rows = [
            comp_row(
                row_id=idx,
                ra=ra,
                dec=dec,
                lc=[obs_dict(obs_idx=oid, mjd=mjd, flux=flux, band=band) for oid, mjd, flux, band in lc],
            )
            for idx, (ra, dec, lc) in enumerate(sources)
        ]
        return build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)

    return _build


@pytest.fixture
def coadd_harness(
    make_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
    make_components: Callable[..., ComponentTable],
) -> Callable[..., tuple[Workspace, Callable[..., Template | None]]]:
    """Return a builder creating a workspace and a ``run_visit(stage, obs_idx)`` runner."""

    def _build(
        obs: ObsTable,
        *,
        profile: Any = None,
        static_light: Any = None,
        components: ComponentTable | None = None,
    ) -> tuple[Workspace, Callable[..., Template | None]]:
        resolved_components = (
            make_components([(180.0, 0.0, [(0, 60000.0, 0.0, "r")])]) if components is None else components
        )
        return make_template_runner(
            make_survey_from_obstable(obs),
            components=resolved_components,
            profile=profile,
            static_light=static_light,
        )

    return _build


def _assert_templates_equal(actual: Template | None, expected: Template | None) -> None:
    """Assert two Templates are bit-for-bit equal in image, variance, PSF, and metadata."""
    assert isinstance(actual, Template) and isinstance(expected, Template)
    assert actual.obs_indices == expected.obs_indices and actual.weights == expected.weights
    assert actual.mean_variance == expected.mean_variance and actual.err_tmpl == expected.err_tmpl
    assert actual.image.variance is not None and expected.image.variance is not None
    np.testing.assert_array_equal(actual.image.data, expected.image.data)
    np.testing.assert_array_equal(actual.image.variance, expected.image.variance)
    np.testing.assert_array_equal(actual.psf.kernel, expected.psf.kernel)
    assert actual.psf.is_isotropic is expected.psf.is_isotropic
    if expected.true_psf is None:
        assert actual.true_psf is None
    else:
        assert actual.true_psf is not None
        assert actual.true_psf.is_isotropic is expected.true_psf.is_isotropic
        np.testing.assert_array_equal(actual.true_psf.kernel, expected.true_psf.kernel)


def _expected_transient_plane(
    image: ImagePlane,
    psf: Any,
    obs_idx: int,
    sources: list[tuple[float, float, float]],
) -> np.ndarray:
    """Render expected native-scale transient image via independent padded-canvas embedding and crop."""
    ny_nat, nx_nat = image.shape
    native_scale = image.pixel_scale
    half_v = psf_native_half_width(psf, obs_idx)
    margin = 2 * half_v
    canvas = np.zeros((ny_nat + 2 * margin, nx_nat + 2 * margin), dtype=np.float64)
    for ra, dec, flux in sources:
        if flux <= 0.0:
            continue
        x_e, y_n = sky_to_tangent(ra, dec, image.ra0, image.dec0)
        ic = float(x_e) / native_scale - image.origin_i
        jc = float(y_n) / native_scale - image.origin_j
        i0, j0 = int(np.floor(ic + 0.5)), int(np.floor(jc + 0.5))
        if j0 + half_v < 0 or j0 - half_v >= ny_nat or i0 + half_v < 0 or i0 - half_v >= nx_nat:
            continue
        stamp = render_native_psf_stamp(
            psf,
            obs_idx,
            native_scale,
            half_width=half_v,
            center_offset=((ic - i0) * native_scale, (jc - j0) * native_scale),
        )
        cj0, ci0 = j0 + margin - half_v, i0 + margin - half_v
        canvas[cj0 : cj0 + stamp.shape[0], ci0 : ci0 + stamp.shape[1]] += flux * stamp
    return np.asarray(canvas[margin : margin + ny_nat, margin : margin + nx_nat], dtype=np.float64)


def test_coadd_templates_weighted_image_variance_psf_and_astrometry(coadd_harness: Any) -> None:
    """CoaddTemplates matches reference weighted image, variance, PSF, mean_variance, and err_tmpl."""
    obs = _make_coadd_obstable(
        seeing=[0.65, 1.25, 0.80, 1.05, 0.90],
        sky_bg_e=[400.0, 900.0, 250.0, 600.0, 500.0],
        zp=[1.2, 0.9, 1.5, 1.1, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60003.0, 60010.0],
    )
    grid = SceneGrid(180.0, 0.0, 0.2, 2, 64, 64, -31, -30, 0)
    fake_static = _make_fake_static(
        grid,
        ((-grid.origin_j - 2, -grid.origin_i + 1, 2500.0), (-grid.origin_j + 4, -grid.origin_i - 3, 800.0)),
    )
    work, run_visit = coadd_harness(obs, profile=Moffat(beta=2.5), static_light=fake_static)
    tmpl = run_visit(CoaddTemplates(astrometric_error=0.010), 4)
    assert isinstance(tmpl, Template) and tmpl.image.variance is not None
    with work._stage_scope(4, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work["psf"]

    contributing = (0, 1, 2, 3)
    assert tmpl.obs_indices == contributing
    assert (tmpl.astrometric_error, tmpl.cell_size_px) == (0.010, DEFAULT_DETECTOR_CELL_PX)
    assert not any(a.flags.writeable for a in (tmpl.image.data, tmpl.image.variance, tmpl.psf.kernel))

    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in contributing], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    w_sum = float(np.sum(w_raw))
    w_tilde = w_raw / w_sum
    np.testing.assert_allclose(tmpl.weights, w_tilde, rtol=1e-14, atol=0.0)
    assert tmpl.mean_variance == pytest.approx(1.0 / w_sum, rel=1e-14)

    layout, static_fft = _native_grid_layout(grid), fake_static.fourier("r")
    halves = [psf_native_half_width(psf, v) for v in contributing]
    max_half = max(halves)
    exp_img, exp_var = np.zeros(tmpl.image.shape), np.zeros(tmpl.image.shape)
    exp_psf, exp_err_e, exp_err_n = np.zeros((2 * max_half + 1, 2 * max_half + 1)), 0.0, 0.0
    for k, v in enumerate(contributing):
        img_v = _convolve_static_light_native(static_fft, psf, v, grid, layout)
        var_v = visit_pixel_variance(obs, v, img_v)
        z_v = draw_visit_pixel_noise(work.sampler, v, tmpl.image, stream=TEMPLATE_NOISE_STREAM)
        err_e_v, err_n_v = draw_astrometric_error(
            work.sampler, v, grid.ra0, grid.dec0, pixel_scale=0.2, astrometric_error=0.010
        )
        exp_img += w_tilde[k] * (img_v + np.sqrt(var_v) * z_v)
        exp_var += (w_tilde[k] ** 2) * var_v
        exp_psf += w_tilde[k] * _center_pad_kernel(
            render_native_psf_stamp(psf, v, grid.native_pixel_scale, half_width=halves[k]), max_half
        )
        exp_err_e += w_tilde[k] * float(err_e_v)
        exp_err_n += w_tilde[k] * float(err_n_v)

    assert float(tmpl.psf.kernel.sum()) == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    np.testing.assert_allclose(tmpl.psf.kernel, exp_psf, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(tmpl.image.variance, exp_var, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(tmpl.image.data, exp_img, rtol=1e-13, atol=1e-12)
    assert tmpl.err_tmpl == pytest.approx((exp_err_e, exp_err_n), rel=1e-14, abs=1e-15)
    assert tmpl.err_tmpl != (0.0, 0.0)

    # Default CoaddTemplates() uses survey-neutral astrometric_error=0.0 and zero err_tmpl.
    _, run_def = coadd_harness(obs, profile=Moffat(beta=2.5), static_light=fake_static)
    tmpl_def = run_def(CoaddTemplates(), 4)
    assert isinstance(tmpl_def, Template) and tmpl_def.image.variance is not None
    assert (tmpl_def.astrometric_error, tmpl_def.cell_size_px) == (0.0, DEFAULT_DETECTOR_CELL_PX)
    assert tmpl_def.err_tmpl == (0.0, 0.0)
    np.testing.assert_array_equal(tmpl_def.image.data, tmpl.image.data)
    np.testing.assert_array_equal(tmpl_def.image.variance, tmpl.image.variance)
    np.testing.assert_array_equal(tmpl_def.psf.kernel, tmpl.psf.kernel)


def test_coadd_templates_shared_visit_noise_and_cross_covariance_oracle(
    make_scene_grid: Callable[..., SceneGrid],
    coadd_harness: Any,
) -> None:
    """Master Spec §8 Oracle #3: exact residual cancellation and cross-covariance of overlapping coadds."""
    obs = _make_coadd_obstable(
        seeing=[0.75, 0.95, 1.10, 0.85], sky_bg_e=[300.0, 700.0, 450.0, 500.0], zp=[1.0, 1.3, 0.8, 1.1]
    )
    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in (0, 1, 2)], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    sum_w_a, sum_w_b, stage = float(w_raw[:2].sum()), float(w_raw.sum()), CoaddTemplates()

    # Part 1: Algebraic residual identity with static light and immutability of earlier template.
    grid_small = make_scene_grid(48, 48)
    fake_static = _make_fake_static(grid_small, ((24, 24, 1800.0),))
    work, run_visit = coadd_harness(obs, static_light=fake_static)
    tmpl_a = run_visit(stage, 2)
    assert isinstance(tmpl_a, Template) and tmpl_a.obs_indices == (0, 1) and tmpl_a.image.variance is not None
    snap_a = (tmpl_a.image.data.copy(), tmpl_a.image.variance.copy(), tmpl_a.psf.kernel.copy())
    tmpl_b = run_visit(stage, 3)
    assert isinstance(tmpl_b, Template) and tmpl_b.obs_indices == (0, 1, 2)
    for cur, prev_snap in zip(
        (tmpl_a.image.data, tmpl_a.image.variance, tmpl_a.psf.kernel), snap_a, strict=True
    ):
        np.testing.assert_array_equal(cur, prev_snap)

    with work._stage_scope(4, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work["psf"]
    img_2 = _convolve_static_light_native(
        fake_static.fourier("r"), psf, 2, grid_small, _native_grid_layout(grid_small)
    )
    var_2 = visit_pixel_variance(obs, 2, img_2)
    z_2 = draw_visit_pixel_noise(work.sampler, 2, tmpl_b.image, stream=TEMPLATE_NOISE_STREAM)
    residual = sum_w_a * tmpl_a.image.data - sum_w_b * tmpl_b.image.data
    assert float(np.max(np.abs(residual - (-w_raw[2] * (img_2 + np.sqrt(var_2) * z_2))))) < 1e-11

    # Part 2: Large 128x128 native zero-static-light stamp statistical cross-covariance oracle.
    _, run_mc = coadd_harness(obs, static_light=_make_fake_static(make_scene_grid(256, 256)))
    t_a, t_b = run_mc(stage, 2), run_mc(stage, 3)
    assert isinstance(t_a, Template) and isinstance(t_b, Template)
    assert t_a.image.shape == (128, 128) and t_b.image.shape == (128, 128)
    cov_mat = np.cov(t_a.image.data.ravel(), t_b.image.data.ravel(), ddof=1)
    expected_cov = float(np.sum((w_raw[:2] / sum_w_a) * (w_raw[:2] / sum_w_b) * bg_vars[:2]))
    for got, exp in (
        (float(cov_mat[0, 1]), expected_cov),
        (float(cov_mat[0, 0]), t_a.mean_variance),
        (float(cov_mat[1, 1]), t_b.mean_variance),
    ):
        assert abs(got - exp) / exp <= 0.05


def test_coadd_templates_drop_visit_subclass_rebuilds_cleanly(
    make_scene_grid: Callable[..., SceneGrid], coadd_harness: Any
) -> None:
    """Subclass dropping an earlier visit rebuilds bit-for-bit identical to a fresh build."""
    obs = _make_coadd_obstable(
        seeing=[1.40, 0.70, 0.85, 0.75, 0.90, 0.95],
        sky_bg_e=[500.0, 350.0, 600.0, 400.0, 450.0, 450.0],
        zp=[1.0, 1.2, 0.9, 1.1, 1.0, 1.0],
    )
    fake_static = _make_fake_static(make_scene_grid(48, 48), ((24, 24, 1200.0),))

    class _DroppingCoaddTemplates(CoaddTemplates):
        def _select_visits(self, candidate_obs_idx: np.ndarray, work: Workspace) -> np.ndarray:
            assert work.visit is not None
            return (
                candidate_obs_idx[candidate_obs_idx != 0][:3][::-1]
                if work.visit.obs_idx >= 4
                else candidate_obs_idx
            )

    stage = _DroppingCoaddTemplates(astrometric_error=0.015)
    _, run_inc = coadd_harness(obs, static_light=fake_static)
    tmpl_early, tmpl_rebuilt, tmpl_hit = run_inc(stage, 3), run_inc(stage, 4), run_inc(stage, 5)
    assert isinstance(tmpl_early, Template) and isinstance(tmpl_rebuilt, Template)
    assert tmpl_early.obs_indices == (0, 1, 2) and tmpl_rebuilt.obs_indices == (1, 2, 3)
    assert tmpl_rebuilt.psf.half_width < tmpl_early.psf.half_width and tmpl_hit is tmpl_rebuilt

    _, run_fresh = coadd_harness(obs, static_light=fake_static)
    _assert_templates_equal(tmpl_rebuilt, run_fresh(stage, 4))

    class _DupCoaddTemplates(CoaddTemplates):
        def _select_visits(self, candidate_obs_idx: np.ndarray, work: Workspace) -> np.ndarray:
            return np.array([int(candidate_obs_idx[0]), int(candidate_obs_idx[0])], dtype=np.int64)

    assert run_fresh(_DupCoaddTemplates(min_visits=2), 4) is None


def test_coadd_templates_timestamp_precision_drift_and_every_visit_detection(coadd_harness: Any) -> None:
    """Timestamp drift never leaks active visit; detections on every visit emit zero templates."""
    obs_drift = _make_coadd_obstable(
        seeing=[0.8, 0.9], sky_bg_e=[400.0, 500.0], zp=[1.0, 1.1], times=[60000.1234567, 60001.1234567]
    )
    _, run_d = coadd_harness(obs_drift)
    stage = CoaddTemplates()
    assert run_d(stage, 0, mjd=60000.123457) is None
    tmpl_1 = run_d(stage, 1, mjd=60001.123457)
    assert isinstance(tmpl_1, Template) and tmpl_1.obs_indices == (0,)

    n_visits = 20
    work_det, run_det = coadd_harness(_make_coadd_obstable(seeing=[0.8] * n_visits, radius=2.0))
    det_df = pd.DataFrame({"flux": [100.0, 110.0]})
    for v in range(n_visits):
        assert run_det(stage, v) is None
        work_det._history._append_visit(
            make_visit_context(v, 60000.0 + v, "r"), det_df, None, None, scene_id=0
        )
        if v > 0:
            work_det._history._append_visit(
                make_visit_context(v - 1, 60000.0 + v - 1, "r"), det_df.iloc[:1], None, None, scene_id=0
            )


def test_coadd_templates_validation_compat_and_edge_cases(
    coadd_harness: Any,
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Validate constructor args, check_compatibility, min_visits/band None, reuse, and bg_var <= 0."""
    for bad_kwargs in (
        {"min_visits": 0},
        {"min_visits": True},
        {"astrometric_error": -0.01},
        {"astrometric_error": float("nan")},
        {"cell_size_px": 0},
    ):
        with pytest.raises((TypeError, ValueError)):
            CoaddTemplates(**bad_kwargs)  # type: ignore[arg-type]

    valid_obs = _make_coadd_obstable(seeing=[0.8, 0.9], sky_bg_e=[400.0, 500.0])
    CoaddTemplates().check_compatibility(make_survey_from_obstable(valid_obs))
    zero_bg_obs = _make_coadd_obstable(
        seeing=[0.8] * 3,
        sky_bg_e=[400.0, 0.0, 400.0],
        read_noise=[5.0, 0.0, 5.0],
        dark_current=[0.02, 0.0, 0.02],
    )
    obs_nan_time = _make_coadd_obstable()
    obs_nan_time._table.loc[0, "time"] = float("nan")
    for bad_obs in (
        *(_make_coadd_obstable(radius=r) for r in (None, 0.0, -0.5, float("nan"))),
        _make_coadd_obstable(times=[float("inf")]),
        obs_nan_time,
        ObsTable(valid_obs._table.drop(columns=["sky_bg_e"]), pixel_scale=0.2, radius=1.0, survey_name="ns"),
        zero_bg_obs,
    ):
        with pytest.raises(CompatibilityError):
            CoaddTemplates().check_compatibility(make_survey_from_obstable(bad_obs))

    band_df = _make_coadd_obstable(seeing=[0.8, 0.9, 0.85])._table.assign(
        ra=[180.0, 180.01, 10.0], dec=[0.0, 0.0, -30.0], filter=["r", "r", "g"]
    )
    obs_band = ObsTable(band_df, pixel_scale=0.2, radius=1.0, survey_name="coadd_missing_band")
    shared = CoaddTemplates(astrometric_error=0.010)
    work, run_band = coadd_harness(obs_band)
    with pytest.raises(CompatibilityError, match="active visit"):
        run_stage_in_workspace(work, shared, stage_idx=2)
    assert run_band(shared, 2) is None and run_band(CoaddTemplates(min_visits=2), 1) is None
    tmpl_pt = run_band(shared, 1)
    assert (
        isinstance(tmpl_pt, Template) and tmpl_pt.obs_indices == (0,) and tmpl_pt.image.variance is not None
    )
    bg_0 = float(visit_background_variance(obs_band, 0))
    np.testing.assert_allclose(tmpl_pt.image.variance, bg_0, rtol=1e-14, atol=0.0)
    assert tmpl_pt.mean_variance == pytest.approx(bg_0, rel=1e-14)

    obs_2 = _make_coadd_obstable(seeing=[0.7, 1.0, 0.9], sky_bg_e=[250.0, 600.0, 500.0], zp=[1.2, 0.9, 1.0])
    _, run_2 = coadd_harness(obs_2)
    _, run_ref = coadd_harness(obs_2)
    _assert_templates_equal(run_2(shared, 2), run_ref(CoaddTemplates(astrometric_error=0.010), 2))

    # Unselected zero-bg visit does not fail early; selecting it raises without mutating prev.
    _, run_zero = coadd_harness(zero_bg_obs)
    tmpl_ok = run_zero(CoaddTemplates(), 1)
    assert isinstance(tmpl_ok, Template) and tmpl_ok.obs_indices == (0,)
    with pytest.raises(ValueError, match="background variance"):
        run_zero(CoaddTemplates(), 2)
    assert run_zero(CoaddTemplates(), 1) is tmpl_ok


def _spy_calls(monkeypatch: pytest.MonkeyPatch, target: Any, attr: str) -> list[int]:
    """Patch ``target.attr`` to count calls in a single-element list."""
    counter, orig = [0], getattr(target, attr)

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        counter[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(target, attr, _wrapped)
    return counter


@pytest.mark.parametrize("n_visits", [20, 60, 180])
def test_coadd_templates_linear_scaling_operation_count(
    monkeypatch: pytest.MonkeyPatch,
    make_scene_grid: Callable[..., SceneGrid],
    coadd_harness: Any,
    n_visits: int,
) -> None:
    """CoaddTemplates runs V - 1 convolutions, 1 range_search, 1 bg/zp batch, and 0 astrometry calls."""
    obs = _make_coadd_obstable(
        seeing=[0.7 + 0.05 * (i % 5) for i in range(n_visits)],
        sky_bg_e=[400.0 + 10.0 * (i % 7) for i in range(n_visits)],
        radius=3.0,
    )
    _, run_visit = coadd_harness(
        obs, static_light=_make_fake_static(make_scene_grid(32, 32), ((16, 16, 1000.0),))
    )
    c_conv = _spy_calls(monkeypatch, _templates_mod, "_convolve_static_light_native")
    c_search = _spy_calls(monkeypatch, ObsTable, "range_search")
    c_bg = _spy_calls(monkeypatch, _templates_mod, "_visit_bg_variance_and_zp")
    c_astro = _spy_calls(monkeypatch, _templates_mod, "draw_astrometric_error")
    stage, tmpl = CoaddTemplates(), None
    for obs_idx in range(n_visits):
        tmpl = run_visit(stage, obs_idx)
    assert isinstance(tmpl, Template) and tmpl.obs_indices == tuple(range(n_visits - 1))
    assert (c_conv[0], c_search[0], c_bg[0], c_astro[0]) == (n_visits - 1, 1, 1, 0)


def test_coadd_templates_skipped_on_demand_visits_bit_for_bit_parity(
    monkeypatch: pytest.MonkeyPatch, make_scene_grid: Callable[..., SceneGrid], coadd_harness: Any
) -> None:
    """Skipping on_demand visits yields bit-for-bit parity on visits [3, 7, 11] with 1 astrometry batch."""
    obs = _make_coadd_obstable(
        seeing=[0.75 + 0.12 * (i % 4) for i in range(12)],
        sky_bg_e=[300.0 + 60.0 * (i % 5) for i in range(12)],
        zp=[0.9 + 0.1 * (i % 3) for i in range(12)],
    )
    fake_static = _make_fake_static(make_scene_grid(48, 48), ((20, 26, 1500.0),))
    stage, det_df = CoaddTemplates(astrometric_error=0.012), pd.DataFrame({"flux": [100.0, 120.0]})
    c_astro = _spy_calls(monkeypatch, _templates_mod, "draw_astrometric_error")

    def _run_seq(visits: tuple[int, ...], *, skipped_mode: bool) -> dict[int, Template | None]:
        work, run_visit = coadd_harness(obs, static_light=fake_static)
        out: dict[int, Template | None] = {}

        def _det(d: int) -> None:
            work._history._append_visit(
                make_visit_context(d, 60000.0 + d, "r"), det_df, None, None, scene_id=0
            )

        for v in visits:
            if skipped_mode and v == 7:
                _det(4)
                _det(5)
            tmpl = run_visit(stage, v)
            if not skipped_mode and v in (4, 5):
                _det(v)
            if v in (3, 7, 11):
                out[v] = tmpl
        return out

    full, skipped = _run_seq(tuple(range(12)), skipped_mode=False), _run_seq((3, 7, 11), skipped_mode=True)
    assert c_astro[0] == 2 and all(isinstance(full[v], Template) for v in (3, 7, 11))
    assert full[3] is not None and full[7] is not None and full[11] is not None
    assert full[3].obs_indices == (0, 1, 2) and {4, 5}.isdisjoint(full[7].obs_indices)
    assert {4, 5}.isdisjoint(full[11].obs_indices)
    for v in (3, 7, 11):
        _assert_templates_equal(full[v], skipped[v])


def test_coadd_templates_weighted_mean_transient_leakage_and_subpixel_centroid(
    monkeypatch: pytest.MonkeyPatch,
    make_scene_grid: Callable[..., SceneGrid],
    make_components: Callable[..., ComponentTable],
    coadd_harness: Any,
) -> None:
    """Master Spec §8 Oracle #2: weighted-mean leakage, Poisson variance, and sub-pixel centroid."""
    native_scale = 0.2
    obs = _make_coadd_obstable(
        seeing=[0.80, 0.95, 0.85, 0.90],
        sky_bg_e=[400.0, 900.0, 500.0, 450.0],
        zp=[1.0, 1.3, 0.8, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60010.0],
    )
    # Anchor grid tangent point at (180.0, 0.0) so the transient has a genuine fractional pixel offset.
    grid = make_scene_grid(128, 128, native_pixel_scale=native_scale)
    ra_tr_arr, dec_tr_arr = tangent_to_sky(0.35 * native_scale, -0.25 * native_scale, grid.ra0, grid.dec0)
    ra_tr, dec_tr = float(ra_tr_arr), float(dec_tr_arr)
    active_fluxes = [500.0, 1200.0, 0.0]
    comp_active = make_components(
        [(ra_tr, dec_tr, [(v, 60000.0 + v, active_fluxes[v], "r") for v in range(3)])]
    )

    monkeypatch.setattr(
        _templates_mod,
        "_draw_visit_unit_noise_grid",
        lambda *_a, rel_i_2d, **_k: np.zeros(rel_i_2d.shape, dtype=np.float64),
    )
    _, run_nf = coadd_harness(obs, static_light=_make_fake_static(grid), components=comp_active)
    tmpl_nf = run_nf(CoaddTemplates(), 3)
    assert isinstance(tmpl_nf, Template) and tmpl_nf.image.variance is not None

    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in range(3)], dtype=np.float64)
    zps = np.array([1.0, 1.3, 0.8], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    w_tilde = w_raw / float(w_raw.sum())
    flux_arr = np.array(active_fluxes, dtype=np.float64)
    expected_flux = float(np.sum(w_tilde * flux_arr))

    assert float(tmpl_nf.image.data.sum()) == pytest.approx(expected_flux, rel=1e-12)
    assert float((tmpl_nf.image.variance - tmpl_nf.mean_variance).sum()) == pytest.approx(
        float(np.sum((w_tilde**2) * zps * flux_arr)), rel=1e-12
    )

    ic_exp_arr, jc_exp_arr = tmpl_nf.image.sky_to_pixel(ra_tr, dec_tr)
    ic_exp, jc_exp = float(ic_exp_arr), float(jc_exp_arr)
    assert abs(ic_exp - round(ic_exp)) > 0.2 and abs(jc_exp - round(jc_exp)) > 0.2
    yy, xx = np.indices(tmpl_nf.image.shape, dtype=np.float64)
    sig = tmpl_nf.image.data
    i_meas = float(np.sum(xx * sig) / np.sum(sig))
    j_meas = float(np.sum(yy * sig) / np.sum(sig))
    assert abs(i_meas - ic_exp) < 1e-3 and abs(j_meas - jc_exp) < 1e-3


def test_coadd_templates_transient_edge_clipping(
    make_components: Callable[..., ComponentTable],
    make_scene_grid: Callable[..., SceneGrid],
    coadd_harness: Any,
) -> None:
    """Edge transients clip the unit-normalized PSF stamp cleanly; out-of-bounds transients add zero."""
    native_scale = 0.2
    grid = make_scene_grid(64, 64, native_pixel_scale=native_scale)
    ny_nat, _, oi_nat, oj_nat, _, _ = _native_grid_layout(grid)
    obs = _make_coadd_obstable(seeing=[0.85, 0.90], sky_bg_e=[400.0, 450.0], zp=[1.0, 1.0])

    # Place one transient 1 px inside left edge and 1 px below top-y edge, and one strictly outside.
    ic_edge, jc_edge, flux_edge = 1.0, ny_nat - 2.0 + 0.25, 900.0
    ic_out, jc_out, flux_out = -25.0, 10.0, 1500.0
    ra_edge, dec_edge = tangent_to_sky(
        (ic_edge + oi_nat) * native_scale, (jc_edge + oj_nat) * native_scale, grid.ra0, grid.dec0
    )
    ra_out, dec_out = tangent_to_sky(
        (ic_out + oi_nat) * native_scale, (jc_out + oj_nat) * native_scale, grid.ra0, grid.dec0
    )
    comps = make_components(
        [
            (float(ra_edge), float(dec_edge), [(0, 60000.0, flux_edge, "r")]),
            (float(ra_out), float(dec_out), [(0, 60000.0, flux_out, "r")]),
        ]
    )
    work, run_visit = coadd_harness(obs, static_light=_make_fake_static(grid), components=comps)
    tmpl = run_visit(CoaddTemplates(), 1)
    assert isinstance(tmpl, Template) and tmpl.image.variance is not None

    with work._stage_scope(4, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work["psf"]
    exp_img = _expected_transient_plane(tmpl.image, psf, 0, [(float(ra_edge), float(dec_edge), flux_edge)])

    assert 0.0 < float(exp_img.sum()) < flux_edge
    exp_var = visit_pixel_variance(obs, 0, exp_img)
    z_0 = draw_visit_pixel_noise(work.sampler, 0, tmpl.image, stream=TEMPLATE_NOISE_STREAM)
    np.testing.assert_allclose(tmpl.image.variance, exp_var, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(tmpl.image.data, exp_img + np.sqrt(exp_var) * z_0, rtol=1e-13, atol=1e-12)


def test_coadd_templates_blended_two_component_leakage_and_poisson_variance(
    monkeypatch: pytest.MonkeyPatch,
    make_components: Callable[..., ComponentTable],
    coadd_harness: Any,
) -> None:
    """Blended K=2 transients leak combined flux and enter pixel variance pixel-by-pixel."""
    native_scale = 0.2
    obs = _make_coadd_obstable(
        seeing=[0.75, 1.05, 0.85, 0.90],
        sky_bg_e=[400.0, 800.0, 500.0, 450.0],
        zp=[1.0, 1.4, 0.9, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60010.0],
    )
    grid = SceneGrid(180.0, 0.0, native_scale, 2, 128, 128, -63, -62, 0)
    fake_static = _make_fake_static(grid, ((-grid.origin_j, -grid.origin_i, 2000.0),))
    ra_1, dec_1 = tangent_to_sky(-1.25 * native_scale, 0.1 * native_scale, 180.0, 0.0)
    ra_2, dec_2 = tangent_to_sky(1.75 * native_scale, 0.1 * native_scale, 180.0, 0.0)
    pos_1, pos_2 = (float(ra_1), float(dec_1)), (float(ra_2), float(dec_2))
    fluxes_1, fluxes_2 = [600.0, 1100.0, 400.0], [900.0, 300.0, 700.0]
    lc_zero = [(v, 60000.0 + v, 0.0, "r") for v in range(3)]
    comp_zero = make_components([(*pos_1, lc_zero), (*pos_2, lc_zero)])
    comp_active = make_components(
        [
            (*pos_1, [(v, 60000.0 + v, fluxes_1[v], "r") for v in range(3)]),
            (*pos_2, [(v, 60000.0 + v, fluxes_2[v], "r") for v in range(3)]),
        ]
    )
    monkeypatch.setattr(
        _templates_mod,
        "_draw_visit_unit_noise_grid",
        lambda *_a, rel_i_2d, **_k: np.zeros(rel_i_2d.shape, dtype=np.float64),
    )
    profile, stage = Moffat(beta=2.5), CoaddTemplates()
    _, run_zero = coadd_harness(obs, profile=profile, static_light=fake_static, components=comp_zero)
    work_active, run_active = coadd_harness(
        obs, profile=profile, static_light=fake_static, components=comp_active
    )
    tmpl_zero, tmpl_active = run_zero(stage, 3), run_active(stage, 3)
    assert isinstance(tmpl_zero, Template) and isinstance(tmpl_active, Template)
    assert tmpl_zero.image.variance is not None and tmpl_active.image.variance is not None

    with work_active._stage_scope(4, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work_active["psf"]
    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in range(3)], dtype=np.float64)
    zps = np.array([1.0, 1.4, 0.9], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    w_tilde = w_raw / float(w_raw.sum())
    exp_var_inc = np.zeros(tmpl_active.image.shape, dtype=np.float64)
    for k, v in enumerate(range(3)):
        tr_v = _expected_transient_plane(
            tmpl_active.image, psf, v, [(*pos_1, fluxes_1[v]), (*pos_2, fluxes_2[v])]
        )
        assert float(tr_v.sum()) == pytest.approx(fluxes_1[v] + fluxes_2[v], rel=1e-12)
        exp_var_inc += (w_tilde[k] ** 2) * tr_v * zps[k]

    expected_flux = float(np.sum(w_tilde * (np.array(fluxes_1) + np.array(fluxes_2))))
    assert float((tmpl_active.image.data - tmpl_zero.image.data).sum()) == pytest.approx(
        expected_flux, rel=1e-12
    )
    var_diff = tmpl_active.image.variance - tmpl_zero.image.variance
    assert float(np.max(np.abs(var_diff - exp_var_inc))) < 1e-10


def test_coadd_templates_transient_leakage_with_static_light_none(
    make_components: Callable[..., ComponentTable],
    coadd_harness: Any,
) -> None:
    """Point-source scene (static_light is None) leaks flux and Poisson variance with sub-pixel offset."""
    native_scale = 0.2
    obs = _make_coadd_obstable(
        seeing=[0.75, 1.00, 0.85, 0.90],
        sky_bg_e=[400.0, 750.0, 500.0, 450.0],
        zp=[1.0, 1.3, 0.9, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60010.0],
    )
    ra_tr, dec_tr = tangent_to_sky(0.3 * native_scale, -0.4 * native_scale, 180.0, 0.0)
    ra_ref, dec_ref = tangent_to_sky(-0.4 * native_scale, 0.2 * native_scale, 180.0, 0.0)
    pos = (float(ra_tr), float(dec_tr))
    active_fluxes = [450.0, 950.0, 0.0]
    # Asymmetric zero-flux companion prevents compute_scene_reference from landing on the transient.
    comp_active = make_components(
        [
            (*pos, [(v, 60000.0 + v, active_fluxes[v], "r") for v in range(3)]),
            (float(ra_ref), float(dec_ref), [(0, 60000.0, 0.0, "r")]),
        ]
    )
    work_active, run_active = coadd_harness(obs, profile=Moffat(beta=2.5), components=comp_active)
    with work_active._stage_scope(
        4, Stage(), reads=frozenset({"static_light", "psf"}), writes=frozenset(), nested_specs={}
    ):
        assert work_active["static_light"] is None
        psf = work_active["psf"]

    tmpl_active = run_active(CoaddTemplates(), 3)
    assert isinstance(tmpl_active, Template) and tmpl_active.image.variance is not None
    ic_exp_arr, jc_exp_arr = tmpl_active.image.sky_to_pixel(*pos)
    ic_exp, jc_exp = float(ic_exp_arr), float(jc_exp_arr)
    assert abs(ic_exp - round(ic_exp)) > 0.2 and abs(jc_exp - round(jc_exp)) > 0.2

    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in range(3)], dtype=np.float64)
    zps = np.array([1.0, 1.3, 0.9], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    w_tilde = w_raw / float(w_raw.sum())
    exp_img = np.zeros(tmpl_active.image.shape, dtype=np.float64)
    exp_var = np.zeros(tmpl_active.image.shape, dtype=np.float64)
    exp_var_inc = np.zeros(tmpl_active.image.shape, dtype=np.float64)
    for k, v in enumerate(range(3)):
        tr_v = _expected_transient_plane(tmpl_active.image, psf, v, [(*pos, active_fluxes[v])])
        var_v = visit_pixel_variance(obs, v, tr_v)
        z_v = draw_visit_pixel_noise(work_active.sampler, v, tmpl_active.image, stream=TEMPLATE_NOISE_STREAM)
        exp_img += w_tilde[k] * (tr_v + np.sqrt(var_v) * z_v)
        exp_var += (w_tilde[k] ** 2) * var_v
        exp_var_inc += (w_tilde[k] ** 2) * tr_v * zps[k]

    np.testing.assert_allclose(tmpl_active.image.variance, exp_var, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(tmpl_active.image.data, exp_img, rtol=1e-13, atol=1e-12)
    var_diff = tmpl_active.image.variance - tmpl_active.mean_variance
    assert float(np.max(np.abs(var_diff - exp_var_inc))) < 1e-10
    assert float(tmpl_active.image.variance.max()) > tmpl_active.mean_variance


def test_coadd_templates_detected_visit_excluded_from_transient_leakage(
    make_components: Callable[..., ComponentTable],
    coadd_harness: Any,
) -> None:
    """Detecting a bright visit removes its transient flux and variance while keeping faint leakage."""
    native_scale = 0.2
    obs = _make_coadd_obstable(
        seeing=[0.80, 0.95, 0.75, 0.90, 0.85],
        sky_bg_e=[400.0, 600.0, 500.0, 450.0, 550.0],
        zp=[1.0, 1.2, 0.9, 1.1, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60003.0, 60010.0],
    )
    grid = SceneGrid(180.0, 0.0, native_scale, 2, 96, 96, -47, -47, 0)
    fake_static = _make_fake_static(grid, ((-grid.origin_j, -grid.origin_i, 1500.0),))
    ra_tr, dec_tr = tangent_to_sky(0.25 * native_scale, -0.2 * native_scale, 180.0, 0.0)
    pos = (float(ra_tr), float(dec_tr))
    fluxes = [250.0, 8000.0, 400.0, 0.0]
    v_det = 1
    comp_active = make_components([(*pos, [(v, 60000.0 + v, fluxes[v], "r") for v in range(4)])])
    profile, stage = Moffat(beta=2.5), CoaddTemplates()
    work_active, run_active = coadd_harness(
        obs, profile=profile, static_light=fake_static, components=comp_active
    )
    work_fresh, run_fresh = coadd_harness(
        obs, profile=profile, static_light=fake_static, components=comp_active
    )

    tmpl_before = run_active(stage, 3)
    assert isinstance(tmpl_before, Template) and tmpl_before.obs_indices == (0, 1, 2)
    assert tmpl_before.image.variance is not None

    det_ctx = make_visit_context(v_det, float(obs["time"].iloc[v_det]), "r")
    det_df = pd.DataFrame({"flux": [fluxes[v_det]]})
    for work in (work_active, work_fresh):
        work._history._append_visit(det_ctx, det_df, None, None, scene_id=0)

    tmpl_after = run_active(stage, 4)
    tmpl_fresh = run_fresh(stage, 4)
    assert isinstance(tmpl_after, Template) and tmpl_after.obs_indices == (0, 2, 3)
    assert tmpl_after.image.variance is not None
    _assert_templates_equal(tmpl_after, tmpl_fresh)

    with work_active._stage_scope(4, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work_active["psf"]
    contributing = (0, 2, 3)
    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in contributing], dtype=np.float64)
    zps = np.array([float(obs["zp"].iloc[v]) for v in contributing], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    w_tilde = w_raw / float(w_raw.sum())
    layout, static_fft = _native_grid_layout(grid), fake_static.fourier("r")
    exp_img = np.zeros(tmpl_after.image.shape, dtype=np.float64)
    exp_var = np.zeros(tmpl_after.image.shape, dtype=np.float64)
    exp_var_inc = np.zeros(tmpl_after.image.shape, dtype=np.float64)
    for k, v in enumerate(contributing):
        static_v = _convolve_static_light_native(static_fft, psf, v, grid, layout)
        tr_v = _expected_transient_plane(tmpl_after.image, psf, v, [(*pos, fluxes[v])])
        var_v = visit_pixel_variance(obs, v, static_v + tr_v)
        z_v = draw_visit_pixel_noise(work_active.sampler, v, tmpl_after.image, stream=TEMPLATE_NOISE_STREAM)
        exp_img += w_tilde[k] * (static_v + tr_v + np.sqrt(var_v) * z_v)
        exp_var += (w_tilde[k] ** 2) * var_v
        exp_var_inc += (w_tilde[k] ** 2) * tr_v * zps[k]

    np.testing.assert_allclose(tmpl_after.image.variance, exp_var, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(tmpl_after.image.data, exp_img, rtol=1e-13, atol=1e-12)
    assert float(tmpl_before.image.variance.max()) > float(tmpl_after.image.variance.max())
    assert float(exp_var_inc.max()) > 0.0


def test_coadd_templates_expands_grid_for_cutout_size_and_psf_support(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_components: Callable[..., ComponentTable],
) -> None:
    """CoaddTemplates expands its native grid for image_cutout_size=102 and wide PSF support."""
    from emulynx.images.templates import _COADD_CACHE_PRODUCT

    obs = _make_coadd_obstable(seeing=[0.8, 0.9], times=[60000.0, 60001.0])
    survey = make_survey_from_obstable(obs)
    comps = make_components([(180.0, 0.0, [(0, 60000.0, 0.0, "r")])])
    visit = make_visit_context(1, 60001.0, "r", pixel_scale=0.2)

    def _run_coadd(*, cutout_size: int, wide_psf: bool) -> tuple[Template, SceneGrid]:
        work = make_workspace(
            survey_info=survey,
            components=comps,
            visit=visit,
            extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
            stamp_size=51,
            image_cutout_size=cutout_size,
        )
        if wide_psf:
            with work._stage_scope(0, Stage(), reads=frozenset(), writes=frozenset({"psf"}), nested_specs={}):
                work["psf"] = EllipticalPSFModel(obs, fixed_half_width=32)
        run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
        run_stage_in_workspace(work, CoaddTemplates(), stage_idx=2)
        with work._stage_scope(
            3,
            Stage(),
            reads=frozenset({"components", "psf", "template"}),
            writes=frozenset(),
            nested_specs={},
        ):
            tmpl = work["template"]
            assert isinstance(tmpl, Template)
            return tmpl, scene_grid_for(work)

    base_tmpl, _ = _run_coadd(cutout_size=51, wide_psf=False)
    tmpl, expected_grid = _run_coadd(cutout_size=102, wide_psf=True)
    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = _native_grid_layout(expected_grid)
    assert tmpl.image.shape == (ny_nat, nx_nat)
    assert (tmpl.image.origin_i, tmpl.image.origin_j) == (origin_i_nat, origin_j_nat)
    assert tmpl.image.shape[0] > base_tmpl.image.shape[0]
    assert tmpl.image.shape[1] > base_tmpl.image.shape[1]


class _VaryingHalfWidthDipolePSF(DipolePSFModel):
    """DipolePSFModel with per-visit native stamp half-widths for widening tests."""

    def __init__(self, obs: ObsTable, half_widths: dict[int, int], **kwargs: Any) -> None:
        super().__init__(obs, fixed_half_width=max(half_widths.values()), **kwargs)
        self._half_widths = dict(half_widths)

    def native_stamp_half_width(self, obs_idx: int, *, rotation: float = 0.0) -> int | None:
        _ = rotation
        return self._half_widths[obs_idx]


def _run_coadd_with_psf(
    work: Workspace,
    run_stage: Callable[..., None],
    psf: Any,
    static_light: Any,
    obs_idx: int,
    *,
    stage: CoaddTemplates | None = None,
) -> Template:
    """Inject ``psf`` and ``static_light`` once, then run CoaddTemplates for ``obs_idx``."""
    with work._stage_scope(0, Stage(), reads=frozenset(), writes=frozenset({"psf"}), nested_specs={}):
        work["psf"] = psf
    with work._stage_scope(
        1, Stage(), reads=frozenset(), writes=frozenset({"static_light"}), nested_specs={}
    ):
        work["static_light"] = static_light
    work._set_visit(make_visit_context(obs_idx, 60000.0 + obs_idx, "r", pixel_scale=0.2))
    run_stage(work, CoaddTemplates() if stage is None else stage, stage_idx=2)
    with work._stage_scope(3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}):
        tmpl = work["template"]
    assert isinstance(tmpl, Template)
    return tmpl


@pytest.mark.parametrize("profile", [Gaussian(), Moffat(beta=2.5)], ids=["gaussian", "moffat_2p5"])
def test_coadd_templates_dual_psf_analytic_is_isotropic_no_extra_render(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_components: Callable[..., ComponentTable],
    profile: Any,
) -> None:
    """Analytic isotropic PSFs set is_isotropic=True, true_psf=None, and render once per visit."""
    from emulynx.images.templates import _COADD_CACHE_PRODUCT

    obs = _make_coadd_obstable(
        seeing=[0.7, 1.0, 0.85, 0.9],
        sky_bg_e=[350.0, 600.0, 450.0, 500.0],
        times=[60000.0, 60001.0, 60002.0, 60003.0],
    )
    comps = make_components([(180.0, 0.0, [(0, 60000.0, 500.0, "r")])])
    work = make_workspace(
        survey_info=make_survey_from_obstable(obs),
        components=comps,
        extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
    )
    psf = profile.bind(obs)
    assert psf.estimated is psf and psf.is_isotropic is True
    render_calls = 0
    orig_render = psf.render

    def _counting_render(obs_idx: int, grid_spec: Any) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        return orig_render(obs_idx, grid_spec)

    monkeypatch.setattr(psf, "render", _counting_render)
    tmpl = _run_coadd_with_psf(work, run_stage_in_workspace, psf, None, 3)

    assert tmpl.obs_indices == (0, 1, 2)
    assert tmpl.psf.is_isotropic is True
    assert tmpl.true_psf is None
    assert render_calls == 3


@pytest.mark.parametrize("est_kind", ["dipole", "gaussian"], ids=["dipole_est", "gaussian_est"])
def test_coadd_templates_dual_psf_independent_widening_and_immutability(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_components: Callable[..., ComponentTable],
    est_kind: str,
) -> None:
    """Dual-PSF CoaddTemplates tracks widened true_psf/psf independently with bit-identical snapshots."""
    from emulynx.images.templates import _COADD_CACHE_PRODUCT

    native_scale = 0.2
    obs = _make_coadd_obstable(
        seeing=[0.60, 1.00, 0.70, 0.85],
        sky_bg_e=[350.0, 700.0, 450.0, 500.0],
        zp=[1.0, 1.2, 0.9, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60003.0],
    )
    survey = make_survey_from_obstable(obs)
    grid = SceneGrid(180.0, 0.0, native_scale, 2, 128, 128, -64, -64, 0)
    fake_static = _make_fake_static(grid, ((-grid.origin_j, -grid.origin_i, 1500.0),))
    # Transient placed at integer native pixel (0, 0) verifies true_canon reuse during stamping.
    comps = make_components([(180.0, 0.0, [(0, 60000.0, 600.0, "r")])])

    true_model = _VaryingHalfWidthDipolePSF(
        obs,
        {0: 10, 1: 15, 2: 11, 3: 12},
        sigma_arcsec=0.40,
        lobe_offset_arcsec=0.50,
        lobe_amp=0.30,
        neg_ring_amp=0.05,
    )
    est_model: Any = (
        _VaryingHalfWidthDipolePSF(
            obs,
            {0: 12, 1: 14, 2: 11, 3: 12},
            sigma_arcsec=0.28,
            lobe_offset_arcsec=0.32,
            lobe_amp=0.14,
            neg_ring_amp=0.06,
        )
        if est_kind == "dipole"
        else Gaussian().bind(obs)
    )
    wrapped = NoisyEstimatedPSFModel(true_model, est_model)
    native_true_renders: list[int] = []
    orig_true_render = true_model.render

    def _spy_true_render(obs_idx: int, grid_spec: Any) -> np.ndarray:
        if grid_spec.oversampling == 1:
            native_true_renders.append(obs_idx)
        return orig_true_render(obs_idx, grid_spec)

    monkeypatch.setattr(true_model, "render", _spy_true_render)

    def _make_work() -> Workspace:
        return make_workspace(
            survey_info=survey,
            components=comps,
            extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
        )

    stage = CoaddTemplates()
    work_inc = _make_work()
    tmpls_inc: list[Template] = []
    snaps: list[tuple[np.ndarray, np.ndarray]] = []
    for visit_idx in (1, 2, 3):
        t = _run_coadd_with_psf(
            work_inc, run_stage_in_workspace, wrapped, fake_static, visit_idx, stage=stage
        )
        assert t.true_psf is not None and t.true_psf is not t.psf
        tmpls_inc.append(t)
        snaps.append((t.psf.kernel.copy(), t.true_psf.kernel.copy()))

    # Exactly one native-scale true PSF render per accumulated visit (reused for transient stamping).
    assert native_true_renders == [0, 1, 2]

    # Earlier snapshots remain untouched after subsequent widening prefix extensions.
    for t_snap, (prev_est, prev_true) in zip(tmpls_inc, snaps, strict=True):
        assert t_snap.true_psf is not None
        assert not t_snap.psf.kernel.flags.writeable and not t_snap.true_psf.kernel.flags.writeable
        np.testing.assert_array_equal(t_snap.psf.kernel, prev_est)
        np.testing.assert_array_equal(t_snap.true_psf.kernel, prev_true)

    # Check independent half-width progression for dipole_est (est: 12->14->14, true: 10->15->15).
    if est_kind == "dipole":
        assert [t.psf.half_width for t in tmpls_inc] == [12, 14, 14]
        assert [t.true_psf.half_width for t in tmpls_inc if t.true_psf is not None] == [10, 15, 15]

    tmpl_inc = tmpls_inc[-1]
    assert tmpl_inc.obs_indices == (0, 1, 2)
    assert tmpl_inc.true_psf is not None
    assert tmpl_inc.psf.is_isotropic is est_model.is_isotropic
    assert tmpl_inc.true_psf.is_isotropic is true_model.is_isotropic
    assert float(tmpl_inc.true_psf.kernel.min()) < 0.0
    if est_kind == "dipole":
        assert float(tmpl_inc.psf.kernel.min()) < 0.0

    # Incremental-vs-fresh parity and accumulator buffer isolation.
    work_fresh = _make_work()
    tmpl_fresh = _run_coadd_with_psf(work_fresh, run_stage_in_workspace, wrapped, fake_static, 3)
    _assert_templates_equal(tmpl_inc, tmpl_fresh)
    with work_inc._stage_scope(
        4, Stage(), reads=frozenset({_COADD_CACHE_PRODUCT}), writes=frozenset(), nested_specs={}
    ):
        acc = work_inc[_COADD_CACHE_PRODUCT].accumulators["r"]
        assert not np.shares_memory(tmpl_inc.psf.kernel, acc.state.sum_w_psf)
        assert acc.state.sum_w_true_psf is not None
        assert not np.shares_memory(tmpl_inc.true_psf.kernel, acc.state.sum_w_true_psf)

    # Forward pixels match a single-PSF coadd run with true_model bit-for-bit.
    work_true = _make_work()
    tmpl_true_only = _run_coadd_with_psf(work_true, run_stage_in_workspace, true_model, fake_static, 3)
    assert tmpl_true_only.true_psf is None
    assert tmpl_inc.image.variance is not None and tmpl_true_only.image.variance is not None
    np.testing.assert_array_equal(tmpl_inc.image.data, tmpl_true_only.image.data)
    np.testing.assert_array_equal(tmpl_inc.image.variance, tmpl_true_only.image.variance)
    np.testing.assert_array_equal(tmpl_inc.true_psf.kernel, tmpl_true_only.psf.kernel)

    # Compare both kernels against independent inverse-variance-weighted stamp averages.
    contributing = (0, 1, 2)
    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in contributing], dtype=np.float64)
    w_tilde = (1.0 / bg_vars) / float(np.sum(1.0 / bg_vars))
    for model, actual_tpsf in ((est_model, tmpl_inc.psf), (true_model, tmpl_inc.true_psf)):
        halves = [psf_native_half_width(model, v, rotation=0.0) for v in contributing]
        max_half = max(halves)
        exp_k = np.zeros((2 * max_half + 1, 2 * max_half + 1), dtype=np.float64)
        for k, v in enumerate(contributing):
            exp_k += w_tilde[k] * _center_pad_kernel(
                render_native_psf_stamp(model, v, native_scale, half_width=halves[k], rotation=0.0), max_half
            )
        exp_k /= float(exp_k.sum())
        assert float(actual_tpsf.kernel.sum()) == pytest.approx(1.0, rel=1e-14, abs=1e-14)
        np.testing.assert_allclose(actual_tpsf.kernel, exp_k, rtol=1e-14, atol=1e-14)

    # Non-prefix rebuild while sum_w_true_psf is active matches fresh and leaves (0, 1, 2) untouched.
    snap_012 = (
        tmpl_inc.image.data.copy(),
        tmpl_inc.image.variance.copy(),
        tmpl_inc.psf.kernel.copy(),
        tmpl_inc.true_psf.kernel.copy(),
    )
    det_ctx = make_visit_context(1, float(obs["time"].iloc[1]), "r")
    det_df = pd.DataFrame({"flux": [100.0]})
    work_rebuild = _make_work()
    for work in (work_inc, work_rebuild):
        work._history._append_visit(det_ctx, det_df, None, None, scene_id=0)
    tmpl_rebuilt = _run_coadd_with_psf(work_inc, run_stage_in_workspace, wrapped, fake_static, 3, stage=stage)
    tmpl_rebuild_fresh = _run_coadd_with_psf(
        work_rebuild, run_stage_in_workspace, wrapped, fake_static, 3, stage=stage
    )
    assert tmpl_rebuilt.obs_indices == (0, 2) and tmpl_rebuilt.true_psf is not None
    if est_kind == "dipole":
        assert (tmpl_rebuilt.psf.half_width, tmpl_rebuilt.true_psf.half_width) == (12, 11)
    _assert_templates_equal(tmpl_rebuilt, tmpl_rebuild_fresh)
    for cur, prev_snap in zip(
        (tmpl_inc.image.data, tmpl_inc.image.variance, tmpl_inc.psf.kernel, tmpl_inc.true_psf.kernel),
        snap_012,
        strict=True,
    ):
        np.testing.assert_array_equal(cur, prev_snap)


def test_coadd_templates_failed_psf_render_retry_matches_fresh(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_components: Callable[..., ComponentTable],
) -> None:
    """Mid-extension psf_est.render failure discards mutated buffers so retry matches fresh build."""
    from emulynx.images.templates import _COADD_CACHE_PRODUCT

    obs = _make_coadd_obstable(
        seeing=[0.60, 1.00, 0.70, 0.85],
        sky_bg_e=[350.0, 700.0, 450.0, 500.0],
        zp=[1.0, 1.2, 0.9, 1.0],
        times=[60000.0, 60001.0, 60002.0, 60003.0],
    )
    survey = make_survey_from_obstable(obs)
    grid = SceneGrid(180.0, 0.0, 0.2, 2, 128, 128, -64, -64, 0)
    fake_static = _make_fake_static(grid, ((-grid.origin_j, -grid.origin_i, 1500.0),))
    comps = make_components([(180.0, 0.0, [(0, 60000.0, 600.0, "r")])])
    true_model = _VaryingHalfWidthDipolePSF(obs, {0: 10, 1: 15, 2: 11, 3: 12})
    est_model = _VaryingHalfWidthDipolePSF(obs, {0: 12, 1: 14, 2: 11, 3: 12})
    wrapped = NoisyEstimatedPSFModel(true_model, est_model)

    def _make_work() -> Workspace:
        return make_workspace(
            survey_info=survey,
            components=comps,
            extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
        )

    stage = CoaddTemplates()
    work_inc = _make_work()
    tmpl_0 = _run_coadd_with_psf(work_inc, run_stage_in_workspace, wrapped, fake_static, 1, stage=stage)
    assert tmpl_0.obs_indices == (0,)

    orig_est_render = est_model.render

    def _fail_visit_2(obs_idx: int, grid_spec: Any) -> np.ndarray:
        if obs_idx == 2:
            raise RuntimeError("injected psf_est.render failure")
        return orig_est_render(obs_idx, grid_spec)

    monkeypatch.setattr(est_model, "render", _fail_visit_2)
    with pytest.raises(RuntimeError, match="injected psf_est.render failure"):
        _run_coadd_with_psf(work_inc, run_stage_in_workspace, wrapped, fake_static, 3, stage=stage)
    with work_inc._stage_scope(
        4, Stage(), reads=frozenset({_COADD_CACHE_PRODUCT}), writes=frozenset(), nested_specs={}
    ):
        assert "r" not in work_inc[_COADD_CACHE_PRODUCT].accumulators

    monkeypatch.setattr(est_model, "render", orig_est_render)
    tmpl_retry = _run_coadd_with_psf(work_inc, run_stage_in_workspace, wrapped, fake_static, 3, stage=stage)
    work_fresh = _make_work()
    tmpl_fresh = _run_coadd_with_psf(work_fresh, run_stage_in_workspace, wrapped, fake_static, 3, stage=stage)
    _assert_templates_equal(tmpl_retry, tmpl_fresh)
