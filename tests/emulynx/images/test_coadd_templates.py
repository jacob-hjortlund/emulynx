"""Unit tests for CoaddTemplates scene caching, range_search indexing, and history exclusion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx import Stage, StaticLightStage, VisitContext, Workspace
from emulynx.images.templates import (
    _COADD_CACHE_PRODUCT,
    _BandAccumulator,
    _native_grid_layout,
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
