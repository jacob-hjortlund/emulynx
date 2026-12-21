"""Unit and parity tests for emulynx batched evaluation framework and stateless stages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.batch import BatchContext, BatchWorkspace, _VisitMetaCache
from emulynx.components import ComponentTable, build_component_table
from emulynx.exceptions import CompatibilityError, WorkspaceAccessError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler, _has_duplicate_scene_obs, compute_psf_sigma
from emulynx.stages import (
    AssociationStage,
    BaseVettingStage,
    CandidatesStage,
    DetectionStage,
    ForcedPhotometryStage,
    ForcedSelectionStage,
    MeasurementStage,
    ObjectUpdateStage,
    SceneStage,
    Stage,
)
from emulynx.workspace import (
    _EMPTY_HISTORY_DET_FRAME,
    _EMPTY_HISTORY_FORCED_FRAME,
    SceneHistory,
    Workspace,
)


def _build_chunk_from_specs(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    scene_specs: list[tuple[int, float, float, list[tuple[int, float, float, str]]]],
) -> tuple[ComponentTable, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 1-component chunk ComponentTable (including optional 0-obs scenes) and CSR arrays."""
    rows_with_obs: list[dict[str, Any]] = []
    empty_indices: set[int] = set()
    for idx, (_sid, ra, dec, visits) in enumerate(scene_specs):
        if not visits:
            empty_indices.add(idx)
            rows_with_obs.append(
                comp_row(
                    row_id=idx, ra=ra, dec=dec, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")]
                )
            )
        else:
            rows_with_obs.append(
                comp_row(
                    row_id=idx,
                    ra=ra,
                    dec=dec,
                    lc=[
                        obs_dict(obs_idx=oi, mjd=mjd, flux=flux, band=band) for oi, mjd, flux, band in visits
                    ],
                )
            )
    ct = build_component_table({"SNIa": make_nested_frame(rows_with_obs)}, survey_idx=0)
    if empty_indices:
        drop_tids = set(ct.components["truth_id"].iloc[sorted(empty_indices)].tolist())
        keep_obs = ~ct.observations["truth_id"].isin(drop_tids)
        ct = ComponentTable(
            survey_idx=ct.survey_idx,
            components=ct.components,
            observations=ct.observations.loc[keep_obs].reset_index(drop=True),
            params=ct.params,
        )
    scene_ids = np.array([s[0] for s in scene_specs], dtype=np.int64)
    obs_tids = ct.observations["truth_id"].to_numpy(dtype=np.int64)
    comp_tids = ct.components["truth_id"].to_numpy(dtype=np.int64)
    counts = np.searchsorted(obs_tids, comp_tids, side="right") - np.searchsorted(
        obs_tids, comp_tids, side="left"
    )
    offsets = np.empty(len(scene_specs) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    obs_scene_ids = np.repeat(scene_ids, counts)
    return ct, scene_ids, obs_scene_ids, offsets


def test_batch_context_shuffled_scenes_and_nonmonotonic_obs_idx(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """BatchContext resolves shuffled scene_ids and non-monotonic (mjd, obs_idx) visits accurately."""
    survey_info = make_survey_info(
        name="lsst",
        n_visits=5,
        filters=["g", "r", "i", "z", "r"],
        times=[60002.0, 60000.0, 60000.0, 60005.0, 60006.0],
    )
    sampler = KeyedSampler(seed=11, survey_name="lsst", obstable=survey_info.obstable)

    # Shuffled scene_ids [20, 5, 11] with non-monotonic obs_idx [1, 2, 0] for ascending MJDs.
    ct, scene_ids, obs_scene_ids, offsets = _build_chunk_from_specs(
        make_nested_frame,
        obs_dict,
        comp_row,
        [
            (
                20,
                180.01,
                0.02,
                [(1, 60000.0, 110.0, "r"), (2, 60000.0, 220.0, "i"), (0, 60002.0, 330.0, "g")],
            ),
            (5, 180.03, -0.01, [(0, 60002.0, 440.0, "g"), (3, 60005.0, 550.0, "z")]),
            (11, 180.05, 0.04, []),
        ],
    )

    ctx = BatchContext(
        components=ct,
        scene_ids=scene_ids,
        obs_scene_ids=obs_scene_ids,
        scene_obs_offsets=offsets,
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        region=(0, 0),
    )
    assert ctx.n_scenes == 3 and ctx.n_obs == 5
    np.testing.assert_array_equal(ctx.scene_ids, np.array([20, 5, 11], dtype=np.int64))
    np.testing.assert_array_equal(ctx.scene_obs_offsets, np.array([0, 3, 5, 5], dtype=np.int64))
    assert not ctx.scene_ids.flags.writeable
    assert not ctx.obs_scene_ids.flags.writeable
    assert not ctx.scene_obs_offsets.flags.writeable

    # Verify exact chronological observation positions for non-monotonic obs_idx and shuffled scene_ids.
    q_sids = np.array([20, 20, 20, 5, 5, 20, 11], dtype=np.int64)
    q_obs = np.array([1, 2, 0, 0, 3, 4, 0], dtype=np.int64)
    pos = ctx._obs_positions_for_rows(q_sids, q_obs)
    np.testing.assert_array_equal(pos, np.array([0, 1, 2, 3, 4, -1, -1], dtype=np.int64))

    np.testing.assert_array_equal(
        ctx._obs_mjd_col[
            ctx._require_present_obs_positions(np.array([20, 20, 20, 5]), np.array([1, 2, 0, 3]))
        ],
        np.array([60000.0, 60000.0, 60002.0, 60005.0]),
    )
    np.testing.assert_array_equal(
        ctx.filters_for_rows(np.array([20, 20, 20, 5]), np.array([1, 2, 0, 3])),
        np.array(["r", "i", "g", "z"], dtype=object),
    )

    # component_for_rows via guarded BatchWorkspace returns 0.0 flux for absent visits.
    batch = BatchWorkspace(ctx)
    dummy = Stage()
    with batch._stage_scope(1, dummy, reads=frozenset({"components"}), writes=frozenset()):
        comp_ra, comp_dec, comp_flux = batch.component_for_rows(q_sids, q_obs)
    np.testing.assert_array_equal(comp_ra, np.array([180.01, 180.01, 180.01, 180.03, 180.03, 180.01, 180.05]))
    np.testing.assert_array_equal(comp_dec, np.array([0.02, 0.02, 0.02, -0.01, -0.01, 0.02, 0.04]))
    np.testing.assert_array_equal(comp_flux, np.array([110.0, 220.0, 330.0, 440.0, 550.0, 0.0, 0.0]))

    # Unknown scene_id, absent (scene_id, obs_idx) for filters/mjd, out-of-range obs_idx, duplicate scene_ids.
    with pytest.raises(ValueError, match="Unknown scene_id"):
        ctx._obs_positions_for_rows(np.array([999]), np.array([0]))
    with pytest.raises(ValueError, match="absent"):
        ctx.filters_for_rows(np.array([20]), np.array([4]))
    with pytest.raises(ValueError, match="absent"):
        _ = ctx._obs_mjd_col[ctx._require_present_obs_positions(np.array([11]), np.array([0]))]
    with pytest.raises(ValueError, match=r"\[0, 5\)"):
        _has_duplicate_scene_obs(np.array([0], dtype=np.int64), np.array([5], dtype=np.int64), 5)
    with pytest.raises(ValueError, match="unique"):
        BatchContext(
            components=ct,
            scene_ids=np.array([5, 5, 11], dtype=np.int64),
            obs_scene_ids=np.array([5, 5, 5, 5, 5], dtype=np.int64),
            scene_obs_offsets=offsets,
            survey_info=survey_info,
            sampler=sampler,
            stamp_size=51,
            region=(0, 0),
        )


def test_batch_context_authoritative_filter_and_compact_meta_cache(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_passbands: Callable[..., Any],
) -> None:
    """Component observation filter is authoritative for dict diff_noise_factor with compact cache."""
    # Build a 10-visit ObsTable WITHOUT a "filter" column and with invalid pixel_scale/seeing on rows 5..9.
    n_vis = 10
    seeing = np.concatenate([np.full(5, 0.8), np.full(5, -1.0)])
    ps_col = np.concatenate([np.full(5, 0.2), np.full(5, -0.5)])
    df_no_flt = pd.DataFrame(
        {
            "ra": np.linspace(180.0, 180.9, n_vis),
            "dec": np.zeros(n_vis),
            "time": 60000.0 + np.arange(n_vis, dtype=np.float64),
            "seeing": seeing,
            "pixel_scale": ps_col,
        }
    )
    obstable_no_flt = ObsTable(df_no_flt, survey_name="no_flt")
    info_no_flt = SurveyInfo(
        obstable=obstable_no_flt,
        passbands=make_passbands(("r", "i")),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="no_flt",
        validate=False,
    )
    sampler_no_flt = KeyedSampler(seed=7, survey_name="no_flt", obstable=obstable_no_flt)

    # Two scenes observe obs_idx=1 with different component filters ("r" vs "i") — zero cache leakage.
    ct, scene_ids, obs_scene_ids, offsets = _build_chunk_from_specs(
        make_nested_frame,
        obs_dict,
        comp_row,
        [
            (10, 180.1, 0.0, [(1, 60001.0, 100.0, "r"), (3, 60003.0, 200.0, "i")]),
            (20, 180.1, 0.0, [(1, 60001.0, 100.0, "i")]),
        ],
    )
    meta_cache = _VisitMetaCache(info_no_flt, sampler_no_flt)
    ctx = BatchContext(
        components=ct,
        scene_ids=scene_ids,
        obs_scene_ids=obs_scene_ids,
        scene_obs_offsets=offsets,
        survey_info=info_no_flt,
        sampler=sampler_no_flt,
        stamp_size=51,
        region=(0, 0),
        diff_noise_factor={"r": 1.4, "i": 1.2},
        visit_meta_cache=meta_cache,
    )

    q_sids = np.array([10, 20, 10], dtype=np.int64)
    q_obs = np.array([1, 1, 3], dtype=np.int64)
    flts = ctx.filters_for_rows(q_sids, q_obs)
    np.testing.assert_array_equal(flts, np.array(["r", "i", "i"], dtype=object))

    np.testing.assert_allclose(
        ctx.sigma_0(q_obs, filters=flts), np.array([14.0, 12.0, 12.0]), rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(
        ctx.sigma_f(np.array([100.0, 100.0, 200.0]), q_obs, filters=flts),
        np.array([14.0, 12.0, 12.0]),
        rtol=0.0,
        atol=1e-14,
    )

    # Omitting filters when ObsTable lacks "filter" raises CompatibilityError.
    with pytest.raises(CompatibilityError, match="filter"):
        ctx.sigma_0(q_obs)

    # Compact cache touched only queried obs_idx {1, 3} (bad rows 5..9 untouched) and delegates psf.
    ps_out, rot_out, psf_out = ctx.visit_metadata(q_obs)
    assert psf_out is not None
    np.testing.assert_array_equal(ps_out, np.full(3, 0.2))
    np.testing.assert_array_equal(rot_out, np.zeros(3))
    assert meta_cache._obs_idx is not None
    np.testing.assert_array_equal(meta_cache._obs_idx, np.array([1, 3], dtype=np.int64))
    assert sampler_no_flt._sigma_obs_idx is not None
    np.testing.assert_array_equal(sampler_no_flt._sigma_obs_idx, np.array([1, 3], dtype=np.int64))

    # Now test when ObsTable["filter"] DISAGREES with component observations["filter"]: component wins!
    df_disagree = pd.DataFrame(
        {
            "ra": [180.0, 180.1],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "filter": ["g", "g"],
            "seeing": [0.8, 0.8],
            "psf_footprint": GAUSS_EFF_AREA2FWHM_SQ * (np.array([0.8, 0.8]) / 0.2) ** 2,
        }
    )
    info_dis = SurveyInfo(
        obstable=ObsTable(df_disagree, pixel_scale=0.2, survey_name="disagree"),
        passbands=make_passbands(("g", "r", "i")),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="disagree",
        validate=False,
    )
    sampler_dis = KeyedSampler(seed=9, survey_name="disagree", obstable=info_dis.obstable)
    ct_dis, sids_dis, osids_dis, off_dis = _build_chunk_from_specs(
        make_nested_frame,
        obs_dict,
        comp_row,
        [(0, 180.0, 0.0, [(0, 60000.0, 50.0, "r"), (1, 60001.0, 60.0, "i")])],
    )
    ctx_dis = BatchContext(
        components=ct_dis,
        scene_ids=sids_dis,
        obs_scene_ids=osids_dis,
        scene_obs_offsets=off_dis,
        survey_info=info_dis,
        sampler=sampler_dis,
        stamp_size=51,
        region=(0, 0),
        diff_noise_factor={"r": 1.4, "i": 1.2, "g": 9.9},
    )
    flts_dis = ctx_dis.filters_for_rows(np.array([0, 0]), np.array([0, 1]))
    np.testing.assert_allclose(
        ctx_dis.sigma_0(np.array([0, 1]), filters=flts_dis), np.array([14.0, 12.0]), rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(
        ctx_dis.sigma_f(np.array([50.0, 60.0]), np.array([0, 1]), filters=flts_dis),
        np.array([14.0, 12.0]),
        rtol=0.0,
        atol=1e-14,
    )


def test_batch_workspace_access_control_and_component_guard(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """BatchWorkspace enforces declared reads/writes, guards components/history, and isolates copies."""
    survey_info = make_survey_info(name="lsst", n_visits=2)
    sampler = KeyedSampler(seed=3, survey_name="lsst", obstable=survey_info.obstable)
    ct, scene_ids, obs_scene_ids, offsets = _build_chunk_from_specs(
        make_nested_frame,
        obs_dict,
        comp_row,
        [(0, 180.0, 0.0, [(0, 60000.0, 100.0, "r")])],
    )
    ctx = BatchContext(
        components=ct,
        scene_ids=scene_ids,
        obs_scene_ids=obs_scene_ids,
        scene_obs_offsets=offsets,
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        region=(0, 0),
    )
    batch = BatchWorkspace(ctx)
    st = Stage()

    # Access outside a stage scope raises WorkspaceAccessError.
    with pytest.raises(WorkspaceAccessError):
        _ = batch["components"]
    with pytest.raises(WorkspaceAccessError):
        batch["detections"] = pd.DataFrame()
    with pytest.raises(WorkspaceAccessError):
        batch.component_for_rows(np.array([0]), np.array([0]))

    # Undeclared read/write, readonly framework writes, reading history, and component guard.
    with batch._stage_scope(
        1, st, reads=frozenset({"detections", "history"}), writes=frozenset({"detections"})
    ):
        with pytest.raises(WorkspaceAccessError, match="undeclared"):
            _ = batch["candidates"]
        with pytest.raises(WorkspaceAccessError, match="undeclared"):
            batch["candidates"] = pd.DataFrame()
        with pytest.raises(WorkspaceAccessError, match="read-only"):
            batch["components"] = ct
        with pytest.raises(WorkspaceAccessError, match="read-only"):
            batch["history"] = SceneHistory()
        with pytest.raises(WorkspaceAccessError, match="history"):
            _ = batch["history"]
        with pytest.raises(WorkspaceAccessError, match="components"):
            batch.component_for_rows(np.array([0]), np.array([0]))

        # Write product & verify read+write returns live DataFrame (no deep copy).
        det_df = pd.DataFrame({"scene_id": [0], "obs_idx": [0], "flux": [42.0]})
        batch["detections"] = det_df
        live_det = batch["detections"]
        assert live_det is det_df

    # Read-only access returns an isolated deep copy (verified via actual mutation).
    with batch._stage_scope(2, st, reads=frozenset({"detections", "objects"}), writes=frozenset()):
        assert batch["objects"] is None  # unset scene-lifetime product returns None
        ro_det = batch["detections"]
        ro_det.loc[0, "flux"] = -999.0
    assert float(batch._raw_product("detections").loc[0, "flux"]) == 42.0

    # Declared components read permits both batch["components"] and component_for_rows.
    with batch._stage_scope(3, st, reads=frozenset({"components"}), writes=frozenset({"detections"})):
        assert batch["components"] is ct
        ra, dec, flux = batch.component_for_rows(np.array([0]), np.array([0]))
        assert ra[0] == 180.0 and dec[0] == 0.0 and flux[0] == 100.0
        batch["detections"] = pd.DataFrame({"scene_id": [0], "obs_idx": [0], "flux": [50.0]})


def test_stage_can_run_batch_mro_override_safety(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Stage.can_run_batch enforces MRO owner parity across _batch_guarded_methods."""
    survey_info = make_survey_info(name="lsst", n_visits=1)
    sampler = KeyedSampler(seed=1, survey_name="lsst", obstable=survey_info.obstable)
    ct, scene_ids, obs_scene_ids, offsets = _build_chunk_from_specs(
        make_nested_frame, obs_dict, comp_row, [(0, 180.0, 0.0, [(0, 60000.0, 100.0, "r")])]
    )
    ctx = BatchContext(
        components=ct,
        scene_ids=scene_ids,
        obs_scene_ids=obs_scene_ids,
        scene_obs_offsets=offsets,
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        region=(0, 0),
    )

    for minimal in (
        Stage(),
        CandidatesStage(),
        DetectionStage(),
        MeasurementStage(),
        BaseVettingStage(),
        AssociationStage(),
        ObjectUpdateStage(),
        ForcedSelectionStage(),
        ForcedPhotometryStage(),
    ):
        assert minimal.can_run_batch(ctx) is False
        with pytest.raises(NotImplementedError):
            minimal.run_batch(BatchWorkspace(ctx))

    class _BatchedBase(Stage):
        _batch_guarded_methods: ClassVar[tuple[str, ...]] = ("run", "_custom_hook")

        def _custom_hook(self) -> int:
            return 1

        def run(self, work: Workspace) -> None:
            _ = work

        def run_batch(self, batch: BatchWorkspace) -> None:
            _ = batch

    class _OverridesRunOnly(_BatchedBase):
        def run(self, work: Workspace) -> None:
            _ = work

    class _OverridesHookOnly(_BatchedBase):
        def _custom_hook(self) -> int:
            return 2

    class _OverridesBoth(_BatchedBase):
        def run(self, work: Workspace) -> None:
            _ = work

        def _custom_hook(self) -> int:
            return 3

        def run_batch(self, batch: BatchWorkspace) -> None:
            _ = batch

    assert _BatchedBase().can_run_batch(ctx) is True
    assert _OverridesRunOnly().can_run_batch(ctx) is False
    assert _OverridesHookOnly().can_run_batch(ctx) is False
    assert _OverridesBoth().can_run_batch(ctx) is True


def test_scene_history_from_batched_frames_invariants() -> None:
    """SceneHistory._from_batched_frames populates projections, summaries, and canonical empty frames."""
    # Empty / None frames match canonical empty history frames with exact column indexes.
    for det_in, forced_in in (
        (None, None),
        (_EMPTY_HISTORY_DET_FRAME.copy(deep=True), _EMPTY_HISTORY_FORCED_FRAME.copy(deep=True)),
    ):
        empty_hist = SceneHistory._from_batched_frames(det_in, forced_in)
        assert empty_hist.n_detections == 0
        assert empty_hist.detection_object_summary() == {}
        pd.testing.assert_index_equal(
            empty_hist.detections.columns, _EMPTY_HISTORY_DET_FRAME.columns, exact=True
        )
        pd.testing.assert_index_equal(
            empty_hist.forced.columns, _EMPTY_HISTORY_FORCED_FRAME.columns, exact=True
        )
        assert len(empty_hist.detections) == 0 and len(empty_hist.forced) == 0

    # Populated detections + forced frames with nullable Int64 local_object_id and MJD windows.
    det_df = pd.DataFrame(
        {
            "scene_id": np.array([7, 7, 7], dtype=np.int64),
            "obs_idx": np.array([0, 1, 2], dtype=np.int64),
            "ra": np.array([180.0, 180.001, 180.002], dtype=np.float64),
            "dec": np.array([0.0, 0.001, 0.002], dtype=np.float64),
            "flux": np.array([100.0, 150.0, 200.0], dtype=np.float64),
            "local_object_id": pd.array([0, pd.NA, 0], dtype=pd.Int64Dtype()),
            "mjd": np.array([60000.0, 60002.0, 60005.0], dtype=np.float64),
            "filter": pd.Series(["r", "g", "i"], dtype=pd.StringDtype()),
            "obj_ra": np.array([180.0, np.nan, 180.001], dtype=np.float64),
            "obj_dec": np.array([0.0, np.nan, 0.001], dtype=np.float64),
        }
    )
    forced_df = pd.DataFrame(
        {
            "scene_id": np.array([7, 7], dtype=np.int64),
            "obs_idx": np.array([1, 2], dtype=np.int64),
            "local_object_id": np.array([0, 0], dtype=np.int64),
            "obj_ra": np.array([180.0, 180.001], dtype=np.float64),
            "obj_dec": np.array([0.0, 0.001], dtype=np.float64),
            "forced_flux": np.array([145.0, 198.0], dtype=np.float64),
            "forced_fluxerr": np.array([10.0, 10.0], dtype=np.float64),
            "mjd": np.array([60002.0, 60005.0], dtype=np.float64),
            "filter": pd.Series(["g", "i"], dtype=pd.StringDtype()),
        }
    )

    hist = SceneHistory._from_batched_frames(det_df, forced_df)
    assert hist.n_detections == 3
    assert hist.detection_object_summary() == {0: (2, 60000.0, 60005.0)}
    pd.testing.assert_frame_equal(hist.detections, det_df, check_exact=True, check_dtype=True)
    pd.testing.assert_frame_equal(hist.forced, forced_df, check_exact=True, check_dtype=True)

    # Projection with min_mjd / max_mjd across both detection_columns and detection_column_arrays.
    cols = hist.detection_columns(["flux", "local_object_id", "filter"], min_mjd=60001.0, max_mjd=60005.0)
    np.testing.assert_array_equal(cols["flux"].to_numpy(), np.array([150.0, 200.0]))
    assert pd.isna(cols["local_object_id"].iloc[0]) and int(cols["local_object_id"].iloc[1]) == 0
    assert cols["filter"].tolist() == ["g", "i"]

    arrs = hist.detection_column_arrays(["flux", "local_object_id"], min_mjd=60001.0, max_mjd=60005.0)
    flux_vals, flux_valid = arrs["flux"]
    oid_vals, oid_valid = arrs["local_object_id"]
    assert flux_valid is None and not flux_vals.flags.writeable
    np.testing.assert_array_equal(flux_vals, np.array([150.0, 200.0]))
    assert oid_valid is not None and not oid_vals.flags.writeable and not oid_valid.flags.writeable
    np.testing.assert_array_equal(oid_valid, np.array([False, True]))
    assert int(oid_vals[1]) == 0

    # Unsorted MJDs and multiple local_object_ids (0, 1, and pd.NA).
    det_multi = pd.DataFrame(
        {
            "scene_id": np.array([9, 9, 9, 9, 9], dtype=np.int64),
            "obs_idx": np.array([3, 0, 2, 1, 4], dtype=np.int64),
            "ra": np.linspace(180.0, 180.004, 5),
            "dec": np.zeros(5, dtype=np.float64),
            "flux": np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64),
            "local_object_id": pd.array([1, 0, pd.NA, 1, 0], dtype=pd.Int64Dtype()),
            "mjd": np.array([60005.0, 60001.0, 60003.0, 60000.0, 60004.0], dtype=np.float64),
            "filter": pd.Series(["r", "g", "i", "r", "z"], dtype=pd.StringDtype()),
        }
    )
    hist_multi = SceneHistory._from_batched_frames(det_multi, None)
    assert hist_multi._det_mjd_sorted is False
    assert hist_multi.n_detections == 5
    assert hist_multi.detection_object_summary() == {0: (2, 60001.0, 60004.0), 1: (2, 60000.0, 60005.0)}
    sub_cols = hist_multi.detection_columns(["flux", "mjd"], min_mjd=60001.0, max_mjd=60004.0)
    np.testing.assert_array_equal(sub_cols["flux"].to_numpy(), np.array([20.0, 30.0, 50.0]))
    sub_arrs = hist_multi.detection_column_arrays(["flux"], min_mjd=60001.0, max_mjd=60004.0)
    np.testing.assert_array_equal(sub_arrs["flux"][0], np.array([20.0, 30.0, 50.0]))


def test_r2_obstable_none_sampler_visit_metadata_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """KeyedSampler(obstable=None) succeeds across run_scene and _VisitMetaCache."""
    survey_info = make_survey_info(name="lsst", n_visits=3, seeing=[0.7, 0.85, 0.95], noise_err=10.0)
    sampler = KeyedSampler(seed=7, survey_name="lsst", obstable=None)
    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.01 * s,
            dec=0.0,
            lc=[obs_dict(obs_idx=v, mjd=60000.0 + v, flux=100.0 + 10.0 * v, band="r") for v in range(3)],
        )
        for s in range(2)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(0, (0,)), (1, (1,))]
    emu = PipelineEmulator([SceneStage(), CandidatesStage()], stamp_size=51)

    res_single = [
        emu.run_scene(ct.select([tid]), scene_id=sid, region=(0, 0), survey_info=survey_info, sampler=sampler)
        for sid, (tid,) in entries
    ]
    assert len(res_single) == 2

    cache = _VisitMetaCache(survey_info, sampler)
    _, _, psf_sigma = cache.visit_metadata(np.array([0, 1, 2], dtype=np.int64))
    assert psf_sigma is not None
    np.testing.assert_array_equal(psf_sigma, compute_psf_sigma(survey_info.obstable, [0, 1, 2]))
