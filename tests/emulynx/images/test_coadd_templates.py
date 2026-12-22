"""Unit tests for CoaddTemplates scene caching, accumulation, and shared-noise covariance."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx import CompatibilityError, Stage, StaticLightStage, VisitContext, Workspace
from emulynx.images import (
    DEFAULT_DETECTOR_CELL_PX,
    TEMPLATE_NOISE_STREAM,
    CoaddTemplates,
    Gaussian,
    Moffat,
    SceneGrid,
    Template,
    UsePSF,
    draw_astrometric_error,
    draw_visit_pixel_noise,
    visit_background_variance,
    visit_pixel_variance,
)
from emulynx.images import templates as _templates_mod
from emulynx.images.templates import (
    _COADD_CACHE_PRODUCT,
    _BandAccumulator,
    _center_pad_kernel,
    _convolve_static_light_native,
    _native_grid_layout,
    _psf_native_half_width,
    _render_native_psf_stamp,
    _SceneTemplateCache,
)

from .conftest import make_survey_from_obstable


def _make_visit_context(obs_idx: int, mjd: float, band: str, pixel_scale: float = 0.2) -> VisitContext:
    """Build a minimal VisitContext for archiving synthetic history detections."""
    return VisitContext(
        obs_idx=obs_idx,
        mjd=mjd,
        filter=band,
        pixel_scale=pixel_scale,
        rotation=0.0,
        psf_sigma=None,
        sigma_f=None,
    )


def _init_scene_cache(work: Workspace, run_stage_in_workspace: Callable[..., None]) -> _SceneTemplateCache:
    """Populate static_light=None and build _SceneTemplateCache within a declared stage scope."""
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=0)
    with work._stage_scope(
        1,
        Stage(),
        reads=frozenset({"components", "static_light"}),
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
    assert _COADD_CACHE_PRODUCT == "_coadd_template_cache"
    assert _BandAccumulator.__dataclass_fields__

    # Scene components in make_workspace sit at (ra=180.0, dec=0.0) with obs_idx 0 and 1 only.
    # Visits 2..5 are non-component visits covering the scene; visit 6 is outside radius=1.0 deg.
    data: dict[str, Any] = {
        "ra": [180.0, 180.05, 179.95, 180.1, 180.02, 179.98, 220.0],
        "dec": [0.0, 0.02, -0.02, 0.0, 0.01, -0.01, 30.0],
        "time": [60010.0, 60005.0, 60010.0, 60002.0, 60005.0, 60001.0, 60000.0],
        "seeing": [0.8] * 7,
    }
    if single_band:
        obs = ObsTable(
            pd.DataFrame(data), filter="r", pixel_scale=0.2, radius=1.0, survey_name="cache_scalar"
        )
    else:
        data["filter"] = ["r", "g", "r", "r", "g", "r", "r"]
        obs = ObsTable(pd.DataFrame(data), pixel_scale=0.2, radius=1.0, survey_name="cache_series")

    survey = make_survey_from_obstable(obs)
    work = make_workspace(survey_info=survey)

    search_calls: list[tuple[float, float]] = []
    orig_range_search = ObsTable.range_search

    def _spy_range_search(self: ObsTable, query_ra: Any, query_dec: Any, *args: Any, **kwargs: Any) -> Any:
        search_calls.append((float(query_ra), float(query_dec)))
        return orig_range_search(self, query_ra, query_dec, *args, **kwargs)

    monkeypatch.setattr(ObsTable, "range_search", _spy_range_search)

    cache = _init_scene_cache(work, run_stage_in_workspace)

    assert search_calls == [(cache.grid.ra0, cache.grid.dec0)]
    expected_layout = _native_grid_layout(cache.grid)
    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = expected_layout
    assert cache.layout == expected_layout
    assert cache.rel_i_2d.shape == (ny_nat, nx_nat)
    assert cache.rel_j_2d.shape == (ny_nat, nx_nat)
    assert cache.rel_i_2d.dtype == np.int64
    assert cache.rel_j_2d.dtype == np.int64
    assert int(cache.rel_i_2d[0, 0]) == origin_i_nat
    assert int(cache.rel_j_2d[0, 0]) == origin_j_nat
    assert int(cache.rel_i_2d[-1, -1]) == origin_i_nat + nx_nat - 1
    assert int(cache.rel_j_2d[-1, -1]) == origin_j_nat + ny_nat - 1

    if single_band:
        assert set(cache.covering_by_band) == {"r"}
        r_times, r_obs = cache.covering_by_band["r"]
        np.testing.assert_array_equal(r_obs, np.array([5, 3, 1, 4, 0, 2], dtype=np.int64))
        np.testing.assert_array_equal(
            r_times, np.array([60001.0, 60002.0, 60005.0, 60005.0, 60010.0, 60010.0], dtype=np.float64)
        )
        assert cache.obs_order_by_band["r"] == {5: 0, 3: 1, 1: 2, 4: 3, 0: 4, 2: 5}
    else:
        assert set(cache.covering_by_band) == {"r", "g"}
        r_times, r_obs = cache.covering_by_band["r"]
        g_times, g_obs = cache.covering_by_band["g"]
        np.testing.assert_array_equal(r_obs, np.array([5, 3, 0, 2], dtype=np.int64))
        np.testing.assert_array_equal(
            r_times, np.array([60001.0, 60002.0, 60010.0, 60010.0], dtype=np.float64)
        )
        np.testing.assert_array_equal(g_obs, np.array([1, 4], dtype=np.int64))
        np.testing.assert_array_equal(g_times, np.array([60005.0, 60005.0], dtype=np.float64))
        assert cache.obs_order_by_band["r"] == {5: 0, 3: 1, 0: 2, 2: 3}
        assert cache.obs_order_by_band["g"] == {1: 0, 4: 1}


def test_scene_cache_empty_range_search(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Zero covering visits leave band dictionaries empty and candidate_visits returns empty int64."""
    obs = ObsTable(
        pd.DataFrame(
            {
                "ra": [10.0],
                "dec": [-30.0],
                "time": [60000.0],
                "filter": ["r"],
                "seeing": [0.8],
            }
        ),
        pixel_scale=0.2,
        radius=1.0,
        survey_name="cache_empty",
    )
    survey = make_survey_from_obstable(obs)
    work = make_workspace(survey_info=survey)
    cache = _init_scene_cache(work, run_stage_in_workspace)

    assert cache.covering_by_band == {}
    assert cache.obs_order_by_band == {}
    out = cache.candidate_visits("r", 70000.0)
    assert out.dtype == np.int64
    assert out.size == 0


def test_scene_cache_incremental_history_exclusion_shuffled_and_duplicates(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Incremental history updates exclude shuffled and duplicate detected obs_idx strictly before cutoff."""
    obs = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0] * 6,
                "dec": [0.0] * 6,
                "time": [60010.0, 60003.0, 60003.0, 60005.0, 60001.0, 60004.0],
                "filter": ["r", "r", "r", "g", "r", "r"],
                "seeing": [0.8] * 6,
            }
        ),
        pixel_scale=0.2,
        radius=1.0,
        survey_name="cache_history",
    )
    survey = make_survey_from_obstable(obs)
    work = make_workspace(survey_info=survey)
    cache = _init_scene_cache(work, run_stage_in_workspace)
    history = work._history

    # Canonical r-band order: (4 @ 60001), (1 @ 60003), (2 @ 60003), (5 @ 60004), (0 @ 60010).
    unknown = cache.candidate_visits("z", 70000.0)
    assert unknown.dtype == np.int64 and unknown.size == 0
    assert cache.candidate_visits("r", 60001.0).size == 0
    np.testing.assert_array_equal(cache.candidate_visits("r", 60003.0), np.array([4], dtype=np.int64))
    np.testing.assert_array_equal(
        cache.candidate_visits("r", 60010.0), np.array([4, 1, 2, 5], dtype=np.int64)
    )

    # First batch: larger obs_idx=5 with two duplicate detections in the same visit.
    det_dup = pd.DataFrame({"flux": [100.0, 120.0]})
    history._append_visit(_make_visit_context(5, 60004.0, "r"), det_dup, None, None, scene_id=0)
    cache.update_detected_history(history)
    assert cache.last_n_detections == 2
    np.testing.assert_array_equal(cache.detected_obs_sorted, np.array([5], dtype=np.int64))
    np.testing.assert_array_equal(cache.candidate_visits("r", 60010.0), np.array([4, 1, 2], dtype=np.int64))

    # Second batch: smaller non-monotonic obs_idx=1 and another detection in obs_idx=5.
    history._append_visit(
        _make_visit_context(1, 60003.0, "r"), pd.DataFrame({"flux": [80.0]}), None, None, scene_id=0
    )
    history._append_visit(
        _make_visit_context(5, 60004.0, "r"), pd.DataFrame({"flux": [130.0]}), None, None, scene_id=0
    )
    cache.update_detected_history(history)
    assert cache.last_n_detections == 4
    np.testing.assert_array_equal(cache.detected_obs_sorted, np.array([1, 5], dtype=np.int64))
    np.testing.assert_array_equal(cache.candidate_visits("r", 60010.0), np.array([4, 2], dtype=np.int64))
    np.testing.assert_array_equal(cache.candidate_visits("r", 70000.0), np.array([4, 2, 0], dtype=np.int64))

    # Idempotent when no new detections were appended.
    cache.update_detected_history(history)
    assert cache.last_n_detections == 4
    np.testing.assert_array_equal(cache.detected_obs_sorted, np.array([1, 5], dtype=np.int64))

    # Respects valid_mask when returned by detection_column_arrays.
    class _MaskedHistory:
        n_detections = 3

        def detection_column_arrays(
            self, columns: tuple[str, ...]
        ) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
            assert columns == ("obs_idx",)
            return {
                "obs_idx": (
                    np.array([4, 99, 2], dtype=np.int64),
                    np.array([True, False, True], dtype=np.bool_),
                )
            }

    masked_cache = _init_scene_cache(work, run_stage_in_workspace)
    masked_cache.update_detected_history(_MaskedHistory())  # type: ignore[arg-type]
    assert masked_cache.last_n_detections == 3
    np.testing.assert_array_equal(masked_cache.detected_obs_sorted, np.array([2, 4], dtype=np.int64))
    np.testing.assert_array_equal(
        masked_cache.candidate_visits("r", 60010.0), np.array([1, 5], dtype=np.int64)
    )


class _FakeStaticLightPlane:
    """Minimal duck-typed StaticLightPlane returning fixed oversampled FFTs without [images] deps."""

    def __init__(self, grid: SceneGrid, image_by_band: dict[str, np.ndarray]) -> None:
        self.grid = grid
        self._fft_by_band = {band: np.fft.rfft2(arr) for band, arr in image_by_band.items()}

    def fourier(self, band: str) -> np.ndarray:
        return self._fft_by_band[band]


def _make_fake_static(
    grid: SceneGrid, impulses: tuple[tuple[int, int, float], ...] = (), *, band: str = "r"
) -> _FakeStaticLightPlane:
    """Build a duck-typed StaticLightPlane with optional ``(j, i, flux)`` impulses."""
    arr = np.zeros(grid.shape, dtype=np.float64)
    for j, i, flux in impulses:
        arr[j, i] = flux
    return _FakeStaticLightPlane(grid, {band: arr})


def _make_coadd_obstable(
    *,
    seeing: list[float],
    sky_bg_e: list[float],
    zp: list[float],
    times: list[float] | None = None,
    read_noise: list[float] | None = None,
    dark_current: list[float] | None = None,
    radius: float | None = 1.0,
) -> ObsTable:
    """Build a multi-visit ObsTable carrying full pixel-variance, seeing, and rotation metadata."""
    n = len(seeing)
    table = pd.DataFrame(
        {
            "ra": [180.0 + 0.01 * i for i in range(n)],
            "dec": [0.005 * (i - 1) for i in range(n)],
            "time": [60000.0 + float(i) for i in range(n)] if times is None else times,
            "filter": ["r"] * n,
            "seeing": seeing,
            "rotation": [15.0 * i for i in range(n)],
            "zp": zp,
            "sky_bg_e": sky_bg_e,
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


def _setup_coadd_workspace(
    make_workspace: Callable[..., Workspace],
    run_stage: Callable[..., None],
    obs: ObsTable,
    *,
    profile: Any = None,
    static_light: Any = None,
) -> Workspace:
    """Create a Workspace with PSF, static_light, and scene-lifetime coadd cache registered."""
    work = make_workspace(
        survey_info=make_survey_from_obstable(obs), extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"}
    )
    run_stage(work, UsePSF(Gaussian() if profile is None else profile), stage_idx=0)
    if static_light is None:
        run_stage(work, StaticLightStage(), stage_idx=1)
    else:
        with work._stage_scope(
            1, Stage(), reads=frozenset(), writes=frozenset({"static_light"}), nested_specs={}
        ):
            work["static_light"] = static_light
    return work


def _run_coadd_visit(
    work: Workspace, stage: CoaddTemplates, obs: ObsTable, obs_idx: int, run_stage: Callable[..., None]
) -> Template | None:
    """Set active visit ``obs_idx``, run ``stage``, and return ``work['template']``."""
    work._set_visit(
        _make_visit_context(
            obs_idx,
            float(obs["time"].iloc[obs_idx]),
            str(obs["filter"].iloc[obs_idx]),
            float(obs.get_value_per_row("pixel_scale")[obs_idx]),
        )
    )
    run_stage(work, stage, stage_idx=2)
    with work._stage_scope(3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}):
        return work["template"]  # type: ignore[no-any-return]


def test_coadd_templates_weighted_image_variance_psf_and_astrometry(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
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

    work = _setup_coadd_workspace(
        make_workspace, run_stage_in_workspace, obs, profile=Moffat(beta=2.5), static_light=fake_static
    )
    tmpl = _run_coadd_visit(work, CoaddTemplates(astrometric_error=0.010), obs, 4, run_stage_in_workspace)
    assert isinstance(tmpl, Template) and tmpl.image.variance is not None
    with work._stage_scope(4, Stage(), reads=frozenset({"psf"}), writes=frozenset(), nested_specs={}):
        psf = work["psf"]

    contributing = (0, 1, 2, 3)
    assert tmpl.obs_indices == contributing
    assert (tmpl.astrometric_error, tmpl.cell_size_px) == (0.010, DEFAULT_DETECTOR_CELL_PX)
    assert not (
        tmpl.image.data.flags.writeable
        or tmpl.image.variance.flags.writeable
        or tmpl.psf.kernel.flags.writeable
    )

    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in contributing], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    w_sum = float(np.sum(w_raw))
    w_tilde = w_raw / w_sum
    np.testing.assert_allclose(tmpl.weights, w_tilde, rtol=1e-14, atol=0.0)
    assert tmpl.mean_variance == pytest.approx(1.0 / w_sum, rel=1e-14)

    layout = _native_grid_layout(grid)
    static_fft = fake_static.fourier("r")
    halves = [_psf_native_half_width(psf, v) for v in contributing]
    max_half = max(halves)
    exp_img = np.zeros(tmpl.image.shape, dtype=np.float64)
    exp_var = np.zeros(tmpl.image.shape, dtype=np.float64)
    exp_psf = np.zeros((2 * max_half + 1, 2 * max_half + 1), dtype=np.float64)
    exp_err_e, exp_err_n = 0.0, 0.0
    for k, v in enumerate(contributing):
        img_v = _convolve_static_light_native(static_fft, psf, v, grid, layout)
        var_v = visit_pixel_variance(obs, v, img_v)
        z_v = draw_visit_pixel_noise(work.sampler, v, tmpl.image, stream=TEMPLATE_NOISE_STREAM)
        canon_psf_v = _render_native_psf_stamp(psf, v, grid.native_pixel_scale, half_width=halves[k])
        err_e_v, err_n_v = draw_astrometric_error(
            work.sampler, v, grid.ra0, grid.dec0, pixel_scale=0.2, astrometric_error=0.010
        )
        exp_img += w_tilde[k] * (img_v + np.sqrt(var_v) * z_v)
        exp_var += (w_tilde[k] ** 2) * var_v
        exp_psf += w_tilde[k] * _center_pad_kernel(canon_psf_v, max_half)
        exp_err_e += w_tilde[k] * float(err_e_v)
        exp_err_n += w_tilde[k] * float(err_n_v)

    assert float(tmpl.psf.kernel.sum()) == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    np.testing.assert_allclose(tmpl.psf.kernel, exp_psf, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(tmpl.image.variance, exp_var, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(tmpl.image.data, exp_img, rtol=1e-13, atol=1e-12)
    assert tmpl.err_tmpl == pytest.approx((exp_err_e, exp_err_n), rel=1e-14, abs=1e-15)
    assert tmpl.err_tmpl != (0.0, 0.0)

    # Default CoaddTemplates() uses survey-neutral astrometric_error=0.0 and zero err_tmpl.
    work_def = _setup_coadd_workspace(
        make_workspace, run_stage_in_workspace, obs, profile=Moffat(beta=2.5), static_light=fake_static
    )
    tmpl_def = _run_coadd_visit(work_def, CoaddTemplates(), obs, 4, run_stage_in_workspace)
    assert isinstance(tmpl_def, Template) and tmpl_def.image.variance is not None
    assert (tmpl_def.astrometric_error, tmpl_def.cell_size_px, tmpl_def.err_tmpl) == (
        0.0,
        DEFAULT_DETECTOR_CELL_PX,
        (0.0, 0.0),
    )
    np.testing.assert_array_equal(tmpl_def.image.data, tmpl.image.data)
    np.testing.assert_array_equal(tmpl_def.image.variance, tmpl.image.variance)
    np.testing.assert_array_equal(tmpl_def.psf.kernel, tmpl.psf.kernel)


def test_coadd_templates_shared_visit_noise_and_cross_covariance_oracle(
    make_scene_grid: Callable[..., SceneGrid],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Master Spec §8 Oracle #3: exact residual cancellation and cross-covariance of overlapping coadds."""
    obs = _make_coadd_obstable(
        seeing=[0.75, 0.95, 1.10, 0.85], sky_bg_e=[300.0, 700.0, 450.0, 500.0], zp=[1.0, 1.3, 0.8, 1.1]
    )
    bg_vars = np.array([float(visit_background_variance(obs, v)) for v in (0, 1, 2)], dtype=np.float64)
    w_raw = 1.0 / bg_vars
    sum_w_a, sum_w_b = float(w_raw[:2].sum()), float(w_raw.sum())
    stage = CoaddTemplates()

    # Part 1: Algebraic residual identity with static light and immutability of earlier template.
    grid_small = make_scene_grid(48, 48)
    fake_static = _make_fake_static(grid_small, ((24, 24, 1800.0),))
    work = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs, static_light=fake_static)
    tmpl_a = _run_coadd_visit(work, stage, obs, 2, run_stage_in_workspace)
    assert isinstance(tmpl_a, Template) and tmpl_a.obs_indices == (0, 1) and tmpl_a.image.variance is not None
    snap_a = (tmpl_a.image.data.copy(), tmpl_a.image.variance.copy(), tmpl_a.psf.kernel.copy())

    tmpl_b = _run_coadd_visit(work, stage, obs, 3, run_stage_in_workspace)
    assert isinstance(tmpl_b, Template) and tmpl_b.obs_indices == (0, 1, 2)
    np.testing.assert_array_equal(tmpl_a.image.data, snap_a[0])
    np.testing.assert_array_equal(tmpl_a.image.variance, snap_a[1])
    np.testing.assert_array_equal(tmpl_a.psf.kernel, snap_a[2])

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
    zero_static = _make_fake_static(make_scene_grid(256, 256))
    work_mc = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs, static_light=zero_static)
    t_a = _run_coadd_visit(work_mc, stage, obs, 2, run_stage_in_workspace)
    t_b = _run_coadd_visit(work_mc, stage, obs, 3, run_stage_in_workspace)
    assert isinstance(t_a, Template) and isinstance(t_b, Template)
    assert t_a.image.shape == (128, 128) and t_b.image.shape == (128, 128)

    cov_mat = np.cov(t_a.image.data.ravel(), t_b.image.data.ravel(), ddof=1)
    expected_cov = float(np.sum((w_raw[:2] / sum_w_a) * (w_raw[:2] / sum_w_b) * bg_vars[:2]))
    assert abs(float(cov_mat[0, 1]) - expected_cov) / expected_cov <= 0.05
    assert abs(float(cov_mat[0, 0]) - t_a.mean_variance) / t_a.mean_variance <= 0.05
    assert abs(float(cov_mat[1, 1]) - t_b.mean_variance) / t_b.mean_variance <= 0.05


def test_coadd_templates_drop_visit_subclass_rebuilds_cleanly(
    make_scene_grid: Callable[..., SceneGrid],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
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
            if work.visit.obs_idx >= 4:
                return candidate_obs_idx[candidate_obs_idx != 0][:3][::-1]
            return candidate_obs_idx

    stage = _DroppingCoaddTemplates(astrometric_error=0.015)
    work_inc = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs, static_light=fake_static)
    tmpl_early = _run_coadd_visit(work_inc, stage, obs, 3, run_stage_in_workspace)
    tmpl_rebuilt = _run_coadd_visit(work_inc, stage, obs, 4, run_stage_in_workspace)
    tmpl_hit = _run_coadd_visit(work_inc, stage, obs, 5, run_stage_in_workspace)
    assert isinstance(tmpl_early, Template) and isinstance(tmpl_rebuilt, Template)
    assert tmpl_early.obs_indices == (0, 1, 2) and tmpl_rebuilt.obs_indices == (1, 2, 3)
    assert tmpl_rebuilt.psf.half_width < tmpl_early.psf.half_width
    assert tmpl_hit is tmpl_rebuilt

    work_fresh = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs, static_light=fake_static)
    tmpl_fresh = _run_coadd_visit(work_fresh, stage, obs, 4, run_stage_in_workspace)
    assert isinstance(tmpl_fresh, Template)
    assert (
        tmpl_rebuilt.obs_indices,
        tmpl_rebuilt.weights,
        tmpl_rebuilt.mean_variance,
        tmpl_rebuilt.err_tmpl,
    ) == (
        tmpl_fresh.obs_indices,
        tmpl_fresh.weights,
        tmpl_fresh.mean_variance,
        tmpl_fresh.err_tmpl,
    )
    np.testing.assert_array_equal(tmpl_rebuilt.image.data, tmpl_fresh.image.data)
    assert tmpl_rebuilt.image.variance is not None and tmpl_fresh.image.variance is not None
    np.testing.assert_array_equal(tmpl_rebuilt.image.variance, tmpl_fresh.image.variance)
    np.testing.assert_array_equal(tmpl_rebuilt.psf.kernel, tmpl_fresh.psf.kernel)


def test_coadd_templates_validation_and_edge_cases(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Validate constructor args, check_compatibility errors, min_visits None, and direct bg_var <= 0."""
    bad_inits: tuple[dict[str, Any], ...] = (
        {"min_visits": 0},
        {"min_visits": True},
        {"astrometric_error": -0.01},
        {"astrometric_error": float("nan")},
        {"astrometric_error": float("inf")},
        {"astrometric_error": True},
        {"cell_size_px": 0},
        {"cell_size_px": True},
    )
    for bad_kwargs in bad_inits:
        with pytest.raises((TypeError, ValueError)):
            CoaddTemplates(**bad_kwargs)

    valid_obs = _make_coadd_obstable(seeing=[0.8, 0.9], sky_bg_e=[400.0, 500.0], zp=[1.0, 1.0])
    CoaddTemplates().check_compatibility(make_survey_from_obstable(valid_obs))

    zero_bg_obs = _make_coadd_obstable(
        seeing=[0.8, 0.8], sky_bg_e=[0.0, 0.0], zp=[1.0, 1.0], read_noise=[0.0, 0.0], dark_current=[0.0, 0.0]
    )
    for bad_obs in (
        _make_coadd_obstable(seeing=[0.8], sky_bg_e=[400.0], zp=[1.0], radius=None),
        _make_coadd_obstable(seeing=[0.8], sky_bg_e=[400.0], zp=[1.0], radius=0.0),
        _make_coadd_obstable(seeing=[0.8], sky_bg_e=[400.0], zp=[1.0], radius=float("nan")),
        _make_coadd_obstable(seeing=[0.8], sky_bg_e=[400.0], zp=[1.0], times=[float("inf")]),
        zero_bg_obs,
    ):
        with pytest.raises(CompatibilityError):
            CoaddTemplates().check_compatibility(make_survey_from_obstable(bad_obs))

    work = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, valid_obs)
    with pytest.raises(CompatibilityError, match="active visit"):
        run_stage_in_workspace(work, CoaddTemplates(), stage_idx=2)

    assert _run_coadd_visit(work, CoaddTemplates(min_visits=2), valid_obs, 1, run_stage_in_workspace) is None
    tmpl_pt = _run_coadd_visit(work, CoaddTemplates(), valid_obs, 1, run_stage_in_workspace)
    assert (
        isinstance(tmpl_pt, Template) and tmpl_pt.obs_indices == (0,) and tmpl_pt.image.variance is not None
    )
    bg_0 = float(visit_background_variance(valid_obs, 0))
    np.testing.assert_allclose(tmpl_pt.image.variance, bg_0, rtol=1e-14, atol=0.0)
    assert tmpl_pt.mean_variance == pytest.approx(bg_0, rel=1e-14)

    work_zero = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, zero_bg_obs)
    with pytest.raises(ValueError, match="background variance"):
        _run_coadd_visit(work_zero, CoaddTemplates(), zero_bg_obs, 1, run_stage_in_workspace)


def _assert_templates_equal(actual: Template | None, expected: Template | None) -> None:
    """Assert two Templates are bit-for-bit equal in image, variance, PSF, and metadata."""
    assert isinstance(actual, Template) and isinstance(expected, Template)
    assert actual.obs_indices == expected.obs_indices and actual.weights == expected.weights
    assert actual.mean_variance == expected.mean_variance and actual.err_tmpl == expected.err_tmpl
    assert actual.image.variance is not None and expected.image.variance is not None
    np.testing.assert_array_equal(actual.image.data, expected.image.data)
    np.testing.assert_array_equal(actual.image.variance, expected.image.variance)
    np.testing.assert_array_equal(actual.psf.kernel, expected.psf.kernel)


@pytest.mark.parametrize("n_visits", [20, 60, 180])
def test_coadd_templates_linear_scaling_operation_count(
    monkeypatch: pytest.MonkeyPatch,
    make_scene_grid: Callable[..., SceneGrid],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    n_visits: int,
) -> None:
    """CoaddTemplates runs exactly V - 1 visit convolutions and one range_search per scene."""
    obs = _make_coadd_obstable(
        seeing=[0.7 + 0.05 * (i % 5) for i in range(n_visits)],
        sky_bg_e=[400.0 + 10.0 * (i % 7) for i in range(n_visits)],
        zp=[1.0] * n_visits,
        radius=3.0,
    )
    fake_static = _make_fake_static(make_scene_grid(32, 32), ((16, 16, 1000.0),))
    work = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs, static_light=fake_static)
    counts = {"conv": 0, "search": 0}
    orig_conv, orig_search = _templates_mod._convolve_static_light_native, ObsTable.range_search

    def _spy(key: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            counts[key] += 1
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(_templates_mod, "_convolve_static_light_native", _spy("conv", orig_conv))
    monkeypatch.setattr(ObsTable, "range_search", _spy("search", orig_search))
    stage, tmpl = CoaddTemplates(), None
    for obs_idx in range(n_visits):
        tmpl = _run_coadd_visit(work, stage, obs, obs_idx, run_stage_in_workspace)
    assert isinstance(tmpl, Template) and tmpl.obs_indices == tuple(range(n_visits - 1))
    assert counts == {"conv": n_visits - 1, "search": 1}


def test_coadd_templates_skipped_on_demand_visits_bit_for_bit_parity(
    make_scene_grid: Callable[..., SceneGrid],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Skipping on_demand visits yields bit-for-bit parity on visits [3, 7, 11] with history cuts."""
    obs = _make_coadd_obstable(
        seeing=[0.75 + 0.12 * (i % 4) for i in range(12)],
        sky_bg_e=[300.0 + 60.0 * (i % 5) for i in range(12)],
        zp=[0.9 + 0.1 * (i % 3) for i in range(12)],
    )
    fake_static = _make_fake_static(make_scene_grid(48, 48), ((20, 26, 1500.0),))
    stage, det_df = CoaddTemplates(astrometric_error=0.012), pd.DataFrame({"flux": [100.0, 120.0]})

    def _run_seq(visits: tuple[int, ...]) -> dict[int, Template | None]:
        work = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs, static_light=fake_static)
        out: dict[int, Template | None] = {}
        for v in visits:
            if v == 7:
                for det_obs in (5, 2):
                    ctx = _make_visit_context(det_obs, 60000.0 + det_obs, "r")
                    work._history._append_visit(ctx, det_df, None, None, scene_id=0)
            tmpl = _run_coadd_visit(work, stage, obs, v, run_stage_in_workspace)
            if v in (3, 7, 11):
                out[v] = tmpl
        return out

    full, skipped = _run_seq(tuple(range(12))), _run_seq((3, 7, 11))
    assert isinstance(full[3], Template) and isinstance(full[7], Template)
    assert 2 in full[3].obs_indices and 2 not in full[7].obs_indices and 5 not in full[7].obs_indices
    for v in (3, 7, 11):
        _assert_templates_equal(full[v], skipped[v])


def test_coadd_templates_missing_band_min_visits_static_light_none_and_stateless(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Missing band/min_visits return None; static_light=None, reuse, and compat checks hold."""
    df = _make_coadd_obstable(seeing=[0.8, 0.9, 0.85], sky_bg_e=[400.0, 450.0, 420.0], zp=[1.0] * 3)._table
    df = df.assign(ra=[180.0, 180.01, 10.0], dec=[0.0, 0.0, -30.0], filter=["r", "r", "g"])
    obs_band = ObsTable(df, pixel_scale=0.2, radius=1.0, survey_name="coadd_missing_band")
    shared = CoaddTemplates(astrometric_error=0.010)
    work_1 = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs_band)
    assert _run_coadd_visit(work_1, shared, obs_band, 2, run_stage_in_workspace) is None
    assert _run_coadd_visit(work_1, CoaddTemplates(min_visits=2), obs_band, 1, run_stage_in_workspace) is None
    tmpl_1 = _run_coadd_visit(work_1, shared, obs_band, 1, run_stage_in_workspace)
    assert isinstance(tmpl_1, Template) and tmpl_1.obs_indices == (0,)
    obs_2 = _make_coadd_obstable(seeing=[0.7, 1.0, 0.9], sky_bg_e=[250.0, 600.0, 500.0], zp=[1.2, 0.9, 1.0])
    work_2 = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs_2)
    work_ref = _setup_coadd_workspace(make_workspace, run_stage_in_workspace, obs_2)
    _assert_templates_equal(
        _run_coadd_visit(work_2, shared, obs_2, 2, run_stage_in_workspace),
        _run_coadd_visit(work_ref, CoaddTemplates(astrometric_error=0.010), obs_2, 2, run_stage_in_workspace),
    )
    obs_no_time = ObsTable(df, pixel_scale=0.2, radius=1.0, survey_name="no_time")
    obs_no_time._table = obs_no_time._table.drop(columns=["time"])
    obs_nan_time = ObsTable(df, pixel_scale=0.2, radius=1.0, survey_name="nan_time")
    obs_nan_time._table.loc[0, "time"] = float("nan")
    for bad_obs in (
        _make_coadd_obstable(seeing=[0.8], sky_bg_e=[400.0], zp=[1.0], radius=None),
        _make_coadd_obstable(seeing=[0.8], sky_bg_e=[400.0], zp=[1.0], radius=-0.5),
        obs_no_time,
        obs_nan_time,
        ObsTable(df.drop(columns=["sky_bg_e"]), pixel_scale=0.2, radius=1.0, survey_name="no_sky"),
    ):
        with pytest.raises(CompatibilityError):
            shared.check_compatibility(make_survey_from_obstable(bad_obs))
