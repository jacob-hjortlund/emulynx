"""Unit and parity tests for emulynx batched evaluation framework and stateless stages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.batch import BatchContext, BatchWorkspace, _VisitMetaCache
from emulynx.components import ComponentTable, build_component_table
from emulynx.exceptions import CompatibilityError, WorkspaceAccessError
from emulynx.pipeline_emulator import PipelineEmulator, SceneExecutionResult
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
from emulynx.surveys.lsst import Extendedness, ReliabilityStep
from emulynx.tabular import GaussianCandidates, GaussianDetection
from emulynx.vetting import ConstantVettingModel, DetectionDraws, VettingModel, VettingStage, VettingStep
from emulynx.workspace import (
    _EMPTY_HISTORY_DET_FRAME,
    _EMPTY_HISTORY_FORCED_FRAME,
    ColumnSpec,
    ProductSpec,
    SceneHistory,
    Workspace,
    empty_candidates_frame,
    empty_detections_frame,
    empty_objects_frame,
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


def _assert_frames_equal(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    exact: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    """Assert two DataFrames match exactly or within tight float tolerances preserving discrete/null cols."""
    if exact:
        pd.testing.assert_frame_equal(actual, expected, check_exact=True, check_dtype=True)
        pd.testing.assert_index_equal(actual.index, expected.index, exact=True)
        return
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    pd.testing.assert_index_equal(actual.index, expected.index, exact=True)
    for col in expected.columns:
        s_a, s_e = actual[col], expected[col]
        assert s_a.dtype == s_e.dtype, f"dtype mismatch on {col!r}: {s_a.dtype} vs {s_e.dtype}"
        if pd.api.types.is_float_dtype(s_e.dtype):
            arr_a = s_a.to_numpy(dtype=np.float64, na_value=np.nan)
            arr_e = s_e.to_numpy(dtype=np.float64, na_value=np.nan)
            np.testing.assert_array_equal(np.isnan(arr_a), np.isnan(arr_e), err_msg=f"NaN mask {col!r}")
            ok = ~np.isnan(arr_e)
            if bool(np.any(ok)):
                np.testing.assert_allclose(
                    arr_a[ok], arr_e[ok], rtol=rtol, atol=atol, err_msg=f"Float mismatch on {col!r}"
                )
        else:
            pd.testing.assert_series_equal(s_a, s_e, check_exact=True, check_dtype=True)


def _assert_optional_frame_equal(
    actual: pd.DataFrame | None,
    expected: pd.DataFrame | None,
    *,
    exact: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    """Assert two optional DataFrames are both ``None`` or match under ``_assert_frames_equal``."""
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        _assert_frames_equal(actual, expected, exact=exact, rtol=rtol, atol=atol)


def _assert_scene_results_equal(
    actual: list[SceneExecutionResult],
    expected: list[SceneExecutionResult],
    *,
    exact: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    """Assert two lists of SceneExecutionResult match across every field (components, history, payloads)."""
    assert len(actual) == len(expected)
    for res_a, res_e in zip(actual, expected, strict=True):
        assert res_a.scene_id == res_e.scene_id
        _assert_frames_equal(res_a.components.components, res_e.components.components, exact=True)
        _assert_frames_equal(res_a.components.observations, res_e.components.observations, exact=True)
        assert set(res_a.components.params.keys()) == set(res_e.components.params.keys())
        for cls_k, exp_p in res_e.components.params.items():
            _assert_frames_equal(res_a.components.params[cls_k], exp_p, exact=True)
        _assert_optional_frame_equal(res_a.objects, res_e.objects, exact=exact, rtol=rtol, atol=atol)
        _assert_optional_frame_equal(
            res_a.detection_links, res_e.detection_links, exact=exact, rtol=rtol, atol=atol
        )
        assert res_a.history.n_detections == res_e.history.n_detections
        _assert_frames_equal(
            res_a.history.detections, res_e.history.detections, exact=exact, rtol=rtol, atol=atol
        )
        _assert_frames_equal(res_a.history.forced, res_e.history.forced, exact=exact, rtol=rtol, atol=atol)
        assert set(res_a.nested_rows.keys()) == set(res_e.nested_rows.keys())
        for tname, exp_list in res_e.nested_rows.items():
            act_list = res_a.nested_rows[tname]
            assert len(act_list) == len(exp_list)
            for df_a, df_e in zip(act_list, exp_list, strict=True):
                _assert_frames_equal(df_a, df_e, exact=exact, rtol=rtol, atol=atol)
        assert res_a.deferred_payloads == res_e.deferred_payloads


class _ToyBatchedCandidates(CandidatesStage):
    """Test-only batchable CandidatesStage emitting one candidate per visit with flux > min_flux."""

    def __init__(self, *, min_flux: float = 0.0, log: list[str] | None = None) -> None:
        self._min_flux = min_flux
        self._log = log

    def run(self, work: Workspace) -> None:
        if self._log is not None:
            self._log.append(f"cand_run:{work.scene.scene_id}:{work.visit.obs_idx}")  # type: ignore[union-attr]
        visit = work.visit
        assert visit is not None
        obs = work["components"].observations
        sub = obs.loc[(obs["obs_idx"] == visit.obs_idx) & (obs["flux_perfect"] > self._min_flux)]
        if len(sub) == 0:
            work["candidates"] = empty_candidates_frame()
            return
        n = len(sub)
        work["candidates"] = pd.DataFrame(
            {
                "scene_id": np.full(n, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n, visit.obs_idx, dtype=np.int64),
                "ra": sub["ra"].to_numpy(dtype=np.float64),
                "dec": sub["dec"].to_numpy(dtype=np.float64),
                "snr_perfect": sub["flux_perfect"].to_numpy(dtype=np.float64) / 10.0,
                "_draw_cell_i": np.zeros(n, dtype=np.int64),
                "_draw_cell_j": np.zeros(n, dtype=np.int64),
                "_draw_slot": np.arange(n, dtype=np.int64),
            }
        )

    def run_batch(self, batch: BatchWorkspace) -> None:
        if self._log is not None:
            self._log.append(f"cand_batch:{batch.context.scene_ids.tolist()}")
        obs = batch["components"].observations
        keep = obs["flux_perfect"].to_numpy(dtype=np.float64) > self._min_flux
        if not bool(np.any(keep)):
            batch["candidates"] = empty_candidates_frame()
            return
        sub = obs.loc[keep]
        n = len(sub)
        batch["candidates"] = pd.DataFrame(
            {
                "scene_id": batch.context.obs_scene_ids[keep],
                "obs_idx": sub["obs_idx"].to_numpy(dtype=np.int64),
                "ra": sub["ra"].to_numpy(dtype=np.float64),
                "dec": sub["dec"].to_numpy(dtype=np.float64),
                "snr_perfect": sub["flux_perfect"].to_numpy(dtype=np.float64) / 10.0,
                "_draw_cell_i": np.zeros(n, dtype=np.int64),
                "_draw_cell_j": np.zeros(n, dtype=np.int64),
                "_draw_slot": np.zeros(n, dtype=np.int64),
            }
        )


class _ToyBatchedDetection(DetectionStage):
    """Test-only batchable DetectionStage promoting candidates with snr_perfect >= min_snr."""

    def __init__(self, *, min_snr: float = 5.0, log: list[str] | None = None) -> None:
        self._min_snr = min_snr
        self._log = log

    def _convert(self, cands: pd.DataFrame | None) -> pd.DataFrame:
        if cands is None or len(cands) == 0:
            return empty_detections_frame()
        keep = cands["snr_perfect"].to_numpy(dtype=np.float64) >= self._min_snr
        if not bool(np.any(keep)):
            return empty_detections_frame()
        sub = cands.loc[keep].reset_index(drop=True)
        n = len(sub)
        nan = np.full(n, np.nan, dtype=np.float64)
        return pd.DataFrame(
            {
                "scene_id": sub["scene_id"].to_numpy(dtype=np.int64),
                "obs_idx": sub["obs_idx"].to_numpy(dtype=np.int64),
                "ra": sub["ra"].to_numpy(dtype=np.float64),
                "dec": sub["dec"].to_numpy(dtype=np.float64),
                "ra_err": nan.copy(),
                "dec_err": nan.copy(),
                "flux": sub["snr_perfect"].to_numpy(dtype=np.float64) * 10.0,
                "fluxerr": np.full(n, 10.0, dtype=np.float64),
                "snr": sub["snr_perfect"].to_numpy(dtype=np.float64),
                "ap_flux": nan.copy(),
                "ap_fluxerr": nan.copy(),
                "ixx": nan.copy(),
                "iyy": nan.copy(),
                "ixy": nan.copy(),
                "ixx_psf": nan.copy(),
                "iyy_psf": nan.copy(),
                "ixy_psf": nan.copy(),
                "local_object_id": pd.array([pd.NA] * n, dtype=pd.Int64Dtype()),
            }
        )

    def run(self, work: Workspace) -> None:
        if self._log is not None:
            self._log.append(f"det_run:{work.scene.scene_id}")
        work["detections"] = self._convert(work["candidates"])

    def run_batch(self, batch: BatchWorkspace) -> None:
        if self._log is not None:
            self._log.append(f"det_batch:{batch.context.scene_ids.tolist()}")
        batch["detections"] = self._convert(batch["candidates"])


def test_run_scenes_validates_args_and_preserves_input_order(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """run_scenes validates args, batches 1-comp scenes, loops 2-comp scenes, and preserves input order."""
    survey_info = make_survey_info(
        name="lsst",
        n_visits=4,
        filters=["g", "r", "i", "z"],
        times=[60002.0, 60000.0, 60000.0, 60005.0],
    )
    sampler = KeyedSampler(seed=5, survey_name="lsst", obstable=survey_info.obstable)

    # Components 0..4: scenes with mixed 1-comp, 2-comp, 0-obs, and non-monotonic (mjd, obs_idx).
    rows = [
        comp_row(
            row_id=0,
            ra=180.01,
            dec=0.01,
            lc=[
                obs_dict(obs_idx=1, mjd=60000.0, flux=80.0, band="r"),
                obs_dict(obs_idx=2, mjd=60000.0, flux=30.0, band="i"),
                obs_dict(obs_idx=0, mjd=60002.0, flux=120.0, band="g"),
            ],
        ),
        comp_row(
            row_id=1,
            ra=180.02,
            dec=0.02,
            lc=[obs_dict(obs_idx=1, mjd=60000.0, flux=90.0, band="r")],
        ),
        comp_row(
            row_id=2,
            ra=180.021,
            dec=0.021,
            lc=[obs_dict(obs_idx=0, mjd=60002.0, flux=70.0, band="g")],
        ),
        comp_row(
            row_id=3,
            ra=180.05,
            dec=-0.02,
            lc=[obs_dict(obs_idx=0, mjd=60002.0, flux=10.0, band="g")],
        ),
        comp_row(
            row_id=4,
            ra=180.07,
            dec=0.03,
            lc=[
                obs_dict(obs_idx=2, mjd=60000.0, flux=150.0, band="i"),
                obs_dict(obs_idx=3, mjd=60005.0, flux=60.0, band="z"),
            ],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    # Remove observations for truth_id=3 so scene 77 is a 0-observation 1-component scene.
    ct = ComponentTable(
        survey_idx=ct.survey_idx,
        components=ct.components,
        observations=ct.observations.loc[ct.observations["truth_id"] != 3].reset_index(drop=True),
        params=ct.params,
    )

    log: list[str] = []
    emu = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(log=log),
            _ToyBatchedDetection(min_snr=5.0, log=log),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    scene_entries: list[tuple[int, tuple[int, ...]]] = [
        (30, (4,)),
        (10, (1, 2)),
        (77, (3,)),
        (20, (0,)),
    ]

    with pytest.raises(TypeError, match="batched"):
        emu.run_scenes(ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_max_obs"):
        emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batch_max_obs=0
        )
    with pytest.raises(TypeError, match="batch_max_obs"):
        emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batch_max_obs=True
        )

    res_batched = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert [r.scene_id for r in res_batched] == [30, 10, 77, 20]
    assert any(entry.startswith("cand_batch:") for entry in log)
    assert any(entry.startswith("det_batch:") for entry in log)
    assert any(entry.startswith("cand_run:10:") for entry in log)
    assert not any(entry.startswith("cand_run:30:") or entry.startswith("cand_run:20:") for entry in log)

    res_loop = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_batched, res_loop, exact=True)


def test_run_scenes_chunking_exact_invariance(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Chunking across batch_max_obs (including scenes with n_obs > batch_max_obs) is bit-identical."""
    survey_info = make_survey_info(name="lsst", n_visits=6)
    sampler = KeyedSampler(seed=13, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.01 * s,
            dec=0.0,
            lc=[
                obs_dict(
                    obs_idx=v,
                    mjd=60000.0 + v,
                    flux=30.0 + 20.0 * ((s + v) % 4),
                    band="r" if v % 2 == 0 else "g",
                )
                for v in range(1 + (s % 6))
            ],
        )
        for s in range(12)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(100 - s, (s,)) for s in range(12)]
    emu = PipelineEmulator(
        [SceneStage(), _ToyBatchedCandidates(), _ToyBatchedDetection(min_snr=5.0), AssociationStage()],
        stamp_size=51,
    )
    ref = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    for max_obs in (1, 3, 17, 65_536):
        got = emu.run_scenes(
            ct,
            scene_entries,
            region=(0, 0),
            survey_info=survey_info,
            sampler=sampler,
            batched=True,
            batch_max_obs=max_obs,
        )
        _assert_scene_results_equal(got, ref, exact=True)


def test_run_scenes_prefix_to_loop_handoff_on_demand_and_multiblock(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Handoff seeds on_demand reads, empty schemas, None writes, and 3-block DRP history."""
    survey_info = make_survey_info(name="lsst", n_visits=3)
    sampler = KeyedSampler(seed=19, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=0,
            ra=180.01,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=0.0, band="g"),  # 0-row candidates visit
                obs_dict(obs_idx=2, mjd=60002.0, flux=90.0, band="r"),
            ],
        ),
        comp_row(
            row_id=1,
            ra=180.02,
            dec=0.0,
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(0, (0,)), (1, (1,))]

    # (a) & (b): Stateless batch prefix writing candidates + None product for on_demand + loop stages.
    observed_cand_cols: list[tuple[str, ...]] = []
    observed_null_prod: list[Any] = []

    class _BatchNullWriter(Stage):
        scope = "visit"
        reads = ("candidates",)
        writes = (ProductSpec("aux_opt", "visit"),)

        def run(self, work: Workspace) -> None:
            _ = work["candidates"]
            work["aux_opt"] = None

        def run_batch(self, batch: BatchWorkspace) -> None:
            _ = batch["candidates"]
            batch["aux_opt"] = None

    class _OnDemandCandReader(Stage):
        scope = "visit"
        on_demand = True
        reads = ("candidates", "aux_opt")
        writes = (ProductSpec("cand_summary", "visit"),)

        def run(self, work: Workspace) -> None:
            cands = work["candidates"]
            observed_cand_cols.append(tuple(cands.columns))
            observed_null_prod.append(work["aux_opt"])
            work["cand_summary"] = len(cands)

    class _LoopConsumer(DetectionStage):
        reads = ("candidates", "cand_summary")
        writes = ("detections",)
        columns = (ColumnSpec("cand_count", "detection", np.int64),)

        def run(self, work: Workspace) -> None:
            cnt = work["cand_summary"]
            cands = work["candidates"]
            if len(cands) == 0:
                df = empty_detections_frame()
                df["cand_count"] = pd.Series([], dtype=pd.Int64Dtype())
                work["detections"] = df
                return
            det = _ToyBatchedDetection(min_snr=0.0)._convert(cands)
            det["cand_count"] = pd.array([cnt] * len(det), dtype=pd.Int64Dtype())
            work["detections"] = det

    emu_od = PipelineEmulator(
        [SceneStage(), _ToyBatchedCandidates(), _BatchNullWriter(), _OnDemandCandReader(), _LoopConsumer()],
        stamp_size=51,
    )
    res_b = emu_od.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert len(observed_cand_cols) == 4
    assert all(cols == tuple(empty_candidates_frame().columns) for cols in observed_cand_cols)
    assert observed_null_prod == [None, None, None, None]

    res_l = emu_od.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_b, res_l, exact=True)

    # (c) 3-block DRP [visit_0, scene_1, visit_2] where visit_0 is fully batched and populates work._history.
    seen_hist_counts: dict[int, int] = {}

    class _SceneCatalogFromHistory(Stage):
        scope = "scene"
        reads = ("history",)
        writes = ("objects",)

        def run(self, work: Workspace) -> None:
            hist_det = work["history"].detections
            seen_hist_counts[work.scene.scene_id] = len(hist_det)
            if len(hist_det) == 0:
                work["objects"] = empty_objects_frame()
                return
            work["objects"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "local_object_id": np.array([0], dtype=np.int64),
                    "ra": np.array([float(hist_det["ra"].iloc[0])], dtype=np.float64),
                    "dec": np.array([float(hist_det["dec"].iloc[0])], dtype=np.float64),
                    "ra_err": np.array([0.05], dtype=np.float64),
                    "dec_err": np.array([0.05], dtype=np.float64),
                    "n_detections": np.array([len(hist_det)], dtype=np.int64),
                    "first_mjd": np.array([float(hist_det["mjd"].min())], dtype=np.float64),
                    "last_mjd": np.array([float(hist_det["mjd"].max())], dtype=np.float64),
                }
            )

    class _Visit2ForcedStub(ForcedPhotometryStage):
        reads = ("objects",)
        writes = ("forced",)

        def run(self, work: Workspace) -> None:
            objs = work["objects"]
            visit = work.visit
            assert visit is not None
            if objs is None or len(objs) == 0:
                work["forced"] = None
                return
            work["forced"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "obs_idx": np.array([visit.obs_idx], dtype=np.int64),
                    "local_object_id": np.array([0], dtype=np.int64),
                    "obj_ra": objs["ra"].to_numpy(dtype=np.float64),
                    "obj_dec": objs["dec"].to_numpy(dtype=np.float64),
                    "forced_flux": np.array([42.0], dtype=np.float64),
                    "forced_fluxerr": np.array([5.0], dtype=np.float64),
                }
            )

    emu_drp = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(),
            _ToyBatchedDetection(min_snr=5.0),
            _SceneCatalogFromHistory(),
            _Visit2ForcedStub(),
        ],
        stamp_size=51,
    )
    res_drp_b = emu_drp.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert seen_hist_counts == {0: 2, 1: 0}
    res_drp_l = emu_drp.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_drp_b, res_drp_l, exact=True)


def test_run_scenes_stateless_direct_materialization_and_extras(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Single-block stateless batched pipeline materializes history extras and empty scenes directly."""
    survey_info = make_survey_info(
        name="lsst",
        n_visits=3,
        filters=["g", "r", "i"],
        times=[60002.0, 60000.0, 60005.0],
    )
    sampler = KeyedSampler(seed=23, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=0,
            ra=180.01,
            dec=0.01,
            lc=[
                obs_dict(obs_idx=1, mjd=60000.0, flux=120.0, band="r"),
                obs_dict(obs_idx=0, mjd=60002.0, flux=90.0, band="g"),
            ],
        ),
        comp_row(
            row_id=1,
            ra=180.02,
            dec=0.02,
            lc=[obs_dict(obs_idx=2, mjd=60005.0, flux=10.0, band="i")],  # below min_snr -> 0 detections
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(10, (0,)), (20, (1,))]
    emu = PipelineEmulator(
        [SceneStage(), _ToyBatchedCandidates(), _ToyBatchedDetection(min_snr=5.0)],
        stamp_size=51,
    )

    res_b = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_b, res_l, exact=True)

    det0 = res_b[0].history.detections
    assert det0["filter"].dtype == pd.StringDtype()
    assert det0["filter"].tolist() == ["r", "g"]
    np.testing.assert_array_equal(det0["mjd"].to_numpy(), np.array([60000.0, 60002.0]))
    assert bool(det0["obj_ra"].isna().all()) and bool(det0["obj_dec"].isna().all())
    assert res_b[0].objects is None and res_b[1].objects is None

    # 0-detection scene matches canonical empty history schema exactly.
    pd.testing.assert_index_equal(
        res_b[1].history.detections.columns, _EMPTY_HISTORY_DET_FRAME.columns, exact=True
    )
    pd.testing.assert_index_equal(
        res_b[1].history.forced.columns, _EMPTY_HISTORY_FORCED_FRAME.columns, exact=True
    )


def test_r1_chronological_history_order_and_non_df_type_error(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Direct materialization restores chronological visit order and rejects empty non-DataFrame returns."""
    survey_info = make_survey_info(
        name="lsst",
        n_visits=3,
        seeing=[0.8, 0.8, 0.8],
        filters=["g", "r", "i"],
        times=[60002.0, 60000.0, 60001.0],
        pixel_scale=0.2,
        noise_err=10.0,
    )
    sampler = KeyedSampler(seed=41, survey_name="lsst", obstable=survey_info.obstable)
    sigma = float(sampler._get_visit_sigma(0))
    ra_a, dec_a = sampler.tangent_to_sky(0.0, 0.0, 0)
    ra_b, dec_b = sampler.tangent_to_sky(0.6 * sigma, 0.0, 0)

    # Scene 0 has non-monotonic chronological visits [1, 2, 0]; scene 1 has 2 candidates in one visit.
    rows = [
        comp_row(
            row_id=0,
            ra=float(ra_a),
            dec=float(dec_a),
            lc=[
                obs_dict(obs_idx=1, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=2, mjd=60001.0, flux=350.0, band="i"),
                obs_dict(obs_idx=0, mjd=60002.0, flux=400.0, band="g"),
            ],
        ),
        comp_row(
            row_id=1,
            ra=float(ra_a),
            dec=float(dec_a),
            lc=[obs_dict(obs_idx=1, mjd=60000.0, flux=500.0, band="r")],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(0, (0,)), (1, (1,))]

    class _ObsIdxSortedWithDupSibling(CandidatesStage):
        def _visit_rows(self, sid: int, oi: int) -> pd.DataFrame:
            if sid == 1 and oi == 1:
                ras = np.array([float(ra_a), float(ra_b)], dtype=np.float64)
                decs = np.array([float(dec_a), float(dec_b)], dtype=np.float64)
                snrs = np.array([50.0, 40.0], dtype=np.float64)
            else:
                ras = np.array([float(ra_a)], dtype=np.float64)
                decs = np.array([float(dec_a)], dtype=np.float64)
                snrs = np.array([30.0], dtype=np.float64)
            ci, cj = sampler.sky_to_cell(ras, decs, oi)
            tx, ty = sampler.sky_to_tangent(ras, decs, oi)
            from emulynx.sampler import assign_draw_slots

            sl = assign_draw_slots(ci, cj, tx, ty)
            return pd.DataFrame(
                {
                    "scene_id": np.full(ras.size, sid, dtype=np.int64),
                    "obs_idx": np.full(ras.size, oi, dtype=np.int64),
                    "ra": ras,
                    "dec": decs,
                    "snr_perfect": snrs,
                    "_draw_cell_i": ci,
                    "_draw_cell_j": cj,
                    "_draw_slot": sl,
                }
            )

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            work["candidates"] = self._visit_rows(work.scene.scene_id, visit.obs_idx)

        def run_batch(self, batch: BatchWorkspace) -> None:
            obs = batch["components"].observations
            parts = [
                self._visit_rows(int(s), int(o))
                for s, o in zip(
                    batch.context.obs_scene_ids.tolist(),
                    obs["obs_idx"].to_numpy(dtype=np.int64).tolist(),
                    strict=True,
                )
            ]
            df = pd.concat(parts, ignore_index=True)
            # Emit rows sorted by (scene_id, obs_idx), intentionally violating chronological visit order.
            batch["candidates"] = df.sort_values(["scene_id", "obs_idx"], kind="mergesort").reset_index(
                drop=True
            )

    emu = PipelineEmulator(
        [SceneStage(), _ObsIdxSortedWithDupSibling(), _ToyBatchedDetection(min_snr=5.0)],
        stamp_size=51,
    )
    ref = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert ref[0].history.detections["obs_idx"].tolist() == [1, 2, 0]
    for max_obs in (1, 100):
        got = emu.run_scenes(
            ct,
            scene_entries,
            region=(0, 0),
            survey_info=survey_info,
            sampler=sampler,
            batched=True,
            batch_max_obs=max_obs,
        )
        assert got[0].history.detections["obs_idx"].tolist() == [1, 2, 0]
        _assert_scene_results_equal(got, ref, exact=False, rtol=1e-12, atol=1e-12)

    # Codex M1: empty non-DataFrame (e.g. []) written to detections must raise TypeError, not be ignored.
    class _BadEmptyListDet(DetectionStage):
        reads = ()

        def run(self, work: Workspace) -> None:
            work["detections"] = []

        def run_batch(self, batch: BatchWorkspace) -> None:
            batch["detections"] = []

    emu_bad = PipelineEmulator([SceneStage(), _BadEmptyListDet()], stamp_size=51)
    with pytest.raises(TypeError, match="DataFrame"):
        emu_bad.run_scenes(
            ct, [(0, (0,))], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
        )


def test_r1_shuffled_chunk_component_table_select_and_input_order(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Shuffled chunk truth_ids maintain ascending ComponentTable.select() contract and input result order."""
    survey_info = make_survey_info(name="lsst", n_visits=2, noise_err=10.0)
    sampler = KeyedSampler(seed=42, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=tid,
            ra=180.0 + 0.01 * tid,
            dec=0.0,
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=100.0 + 50.0 * tid, band="r")],
        )
        for tid in range(3)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    # Shuffled truth_id order [2, 1, 0] with distinct scene_ids [20, 10, 30].
    scene_entries = [(20, (2,)), (10, (1,)), (30, (0,))]
    selected_tids: list[list[int]] = []

    class _SelectCheckingCand(CandidatesStage):
        def run(self, work: Workspace) -> None:
            work["candidates"] = empty_candidates_frame()

        def run_batch(self, batch: BatchWorkspace) -> None:
            comp_tbl = batch["components"]
            sel0 = comp_tbl.select([0])
            sel02 = comp_tbl.select([0, 2])
            selected_tids.append(sel0.components["truth_id"].tolist())
            selected_tids.append(sel02.components["truth_id"].tolist())
            batch["candidates"] = empty_candidates_frame()

    emu = PipelineEmulator([SceneStage(), _SelectCheckingCand()], stamp_size=51)
    res_b = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert selected_tids == [[0], [0, 2]]
    assert [r.scene_id for r in res_b] == [20, 10, 30]
    assert [int(r.components.components["truth_id"].iloc[0]) for r in res_b] == [2, 1, 0]
    _assert_scene_results_equal(res_b, res_l, exact=True)


def test_r1_missing_per_band_diff_noise_factor_on_zero_flux_visit(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_passbands: Callable[..., Any],
) -> None:
    """Missing dict diff_noise_factor entry on a zero-flux visit raises CompatibilityError in both modes."""
    df_no_flt = pd.DataFrame(
        {
            "ra": [180.0, 180.01],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "seeing": [0.8, 0.8],
            "pixel_scale": [0.2, 0.2],
        }
    )
    obstable = ObsTable(df_no_flt, survey_name="no_flt_z")
    survey_info = SurveyInfo(
        obstable=obstable,
        passbands=make_passbands(("g", "r", "z")),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="no_flt_z",
        validate=False,
    )
    sampler = KeyedSampler(seed=43, survey_name="no_flt_z", obstable=obstable)
    rows = [
        comp_row(
            row_id=0,
            ra=180.0,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=200.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=0.0, band="z"),
            ],
        )
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    emu = PipelineEmulator(
        [SceneStage(), GaussianCandidates(), GaussianDetection()],
        stamp_size=51,
        diff_noise_factor={"r": 1.0, "g": 1.1},
    )
    for batched in (False, True):
        with pytest.raises(CompatibilityError, match="'z'"):
            emu.run_scenes(
                ct, [(0, (0,))], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=batched
            )


def test_r1_handoff_preserves_unwritten_product_vs_explicit_none(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Unwritten batched visit product remains unset on handoff and raises WorkspaceAccessError."""
    survey_info = make_survey_info(name="lsst", n_visits=2, noise_err=10.0)
    sampler = KeyedSampler(seed=44, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r")])
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)

    class _SilentProducer(Stage):
        scope = "visit"
        writes = (ProductSpec("aux", "visit"),)

        def run(self, work: Workspace) -> None:
            _ = work

        def run_batch(self, batch: BatchWorkspace) -> None:
            _ = batch

    class _LoopReader(Stage):
        scope = "visit"
        reads = ("aux",)

        def run(self, work: Workspace) -> None:
            _ = work["aux"]

    emu = PipelineEmulator([SceneStage(), _SilentProducer(), _LoopReader()], stamp_size=51)
    for batched in (False, True):
        with pytest.raises(WorkspaceAccessError, match="aux"):
            emu.run_scenes(
                ct, [(0, (0,))], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=batched
            )


def test_r1_duplicate_scene_id_rejected_independent_of_chunk_boundaries(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Duplicate scene_ids raise ValueError identically under batched=False and any batch_max_obs."""
    survey_info = make_survey_info(name="lsst", n_visits=2, noise_err=10.0)
    sampler = KeyedSampler(seed=45, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=i,
            ra=180.0 + 0.01 * i,
            dec=0.0,
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r")],
        )
        for i in range(3)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    dup_entries = [(7, (0,)), (8, (1,)), (7, (2,))]
    emu = PipelineEmulator([SceneStage(), _ToyBatchedCandidates()], stamp_size=51)

    for batched, max_obs in ((False, 65_536), (True, 1), (True, 65_536)):
        with pytest.raises(ValueError, match="unique"):
            emu.run_scenes(
                ct,
                dup_entries,
                region=(0, 0),
                survey_info=survey_info,
                sampler=sampler,
                batched=batched,
                batch_max_obs=max_obs,
            )


def _arrow_total_buffer_bytes(ser: pd.Series) -> int:
    """Return total Arrow buffer bytes retained by ``ser`` including dictionary value buffers."""
    pa_arr = ser.array._pa_array  # type: ignore[union-attr]
    chunks = pa_arr.chunks if isinstance(pa_arr, pa.ChunkedArray) else [pa_arr]
    total = 0
    for chunk in chunks:
        for buf in chunk.buffers():
            if buf is not None:
                total += buf.size
        if isinstance(chunk, pa.DictionaryArray):
            for buf in chunk.dictionary.buffers():
                if buf is not None:
                    total += buf.size
    return total


def test_r1_owned_slice_detaches_arrow_buffers(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Materialized, handoff, and empty-template slices detach string and dictionary Arrow buffers."""
    n_det_scenes = 1000
    n_scenes = n_det_scenes + 1  # Last scene emits 0 detections to exercise empty handoff template.
    dict_dtype = pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))
    str_dtype = pd.ArrowDtype(pa.string())
    survey_info = make_survey_info(name="lsst", n_visits=1, noise_err=10.0)
    sampler = KeyedSampler(seed=46, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=i,
            ra=180.0 + 0.001 * i,
            dec=0.0,
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r")],
        )
        for i in range(n_scenes)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(i, (i,)) for i in range(n_scenes)]
    parent_dict_bytes: list[int] = []
    empty_handoff_snapshots: list[pd.DataFrame] = []

    class _ArrowDetStage(DetectionStage):
        reads = ("components",)
        columns = (
            ColumnSpec("arrow_tag", "detection", str_dtype),
            ColumnSpec("arrow_dict", "detection", dict_dtype),
        )

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            if work.scene.scene_id >= n_det_scenes:
                work["detections"] = pd.DataFrame(
                    {
                        "scene_id": np.empty(0, dtype=np.int64),
                        "obs_idx": np.empty(0, dtype=np.int64),
                        "ra": np.empty(0, dtype=np.float64),
                        "dec": np.empty(0, dtype=np.float64),
                        "snr": np.empty(0, dtype=np.float64),
                        "arrow_tag": pd.Series(pa.array([], type=pa.string()), dtype=str_dtype),
                        "arrow_dict": pd.Series(
                            pa.DictionaryArray.from_arrays(
                                pa.array([], type=pa.int32()), pa.array([], type=pa.string())
                            ),
                            dtype=dict_dtype,
                        ),
                    }
                )
                return
            tag = f"tag_{work.scene.scene_id:04d}_" + "x" * 64
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "obs_idx": np.array([visit.obs_idx], dtype=np.int64),
                    "ra": np.array([180.0], dtype=np.float64),
                    "dec": np.array([0.0], dtype=np.float64),
                    "snr": np.array([20.0], dtype=np.float64),
                    "arrow_tag": pd.Series(pa.array([tag], type=pa.string()), dtype=str_dtype),
                    "arrow_dict": pd.Series(
                        pc.cast(
                            pa.array([tag], type=pa.string()).dictionary_encode(),
                            dict_dtype.pyarrow_dtype,
                        ),
                        dtype=dict_dtype,
                    ),
                }
            )

        def run_batch(self, batch: BatchWorkspace) -> None:
            sids = batch.context.obs_scene_ids
            obs_idx = batch["components"].observations["obs_idx"].to_numpy(dtype=np.int64)
            keep = sids < n_det_scenes
            sids_k = sids[keep]
            obs_k = obs_idx[keep]
            tags = [f"tag_{s:04d}_" + "x" * 64 for s in sids_k.tolist()]
            dict_arr = pc.cast(pa.array(tags, type=pa.string()).dictionary_encode(), dict_dtype.pyarrow_dtype)
            det_df = pd.DataFrame(
                {
                    "scene_id": sids_k,
                    "obs_idx": obs_k,
                    "ra": np.full(sids_k.size, 180.0, dtype=np.float64),
                    "dec": np.zeros(sids_k.size, dtype=np.float64),
                    "snr": np.full(sids_k.size, 20.0, dtype=np.float64),
                    "arrow_tag": pd.Series(pa.array(tags, type=pa.string()), dtype=str_dtype),
                    "arrow_dict": pd.Series(dict_arr, dtype=dict_dtype),
                }
            )
            parent_dict_bytes.append(_arrow_total_buffer_bytes(det_df["arrow_dict"]))
            batch["detections"] = det_df

    class _InspectHandoffStage(Stage):
        scope = "visit"
        reads = ("detections",)

        def run(self, work: Workspace) -> None:
            if work.scene.scene_id == n_det_scenes:
                empty_handoff_snapshots.append(work["detections"])

    # Direct materialization and handoff both detach 1-row slices and empty templates from parent buffers.
    for stages_list in (
        [SceneStage(), _ArrowDetStage()],
        [SceneStage(), _ArrowDetStage(), _InspectHandoffStage(), AssociationStage()],
    ):
        emu = PipelineEmulator(stages_list, stamp_size=51)
        res = emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
        )
        assert parent_dict_bytes[-1] > 50_000
        det0 = res[0].history.detections
        assert det0["arrow_tag"].dtype == str_dtype
        assert det0["arrow_dict"].dtype == dict_dtype
        assert det0["arrow_dict"].iloc[0] == "tag_0000_" + "x" * 64
        str_bytes = _arrow_total_buffer_bytes(det0["arrow_tag"])
        dict_bytes = _arrow_total_buffer_bytes(det0["arrow_dict"])
        assert str_bytes < 512, f"Parent string Arrow buffer retained: {str_bytes} bytes"
        assert dict_bytes < 4096, f"Parent dictionary Arrow buffer retained: {dict_bytes} bytes"

    assert len(empty_handoff_snapshots) == 1
    empty_det = empty_handoff_snapshots[0]
    assert len(empty_det) == 0
    assert empty_det["arrow_tag"].dtype == str_dtype
    assert empty_det["arrow_dict"].dtype == dict_dtype
    empty_dict_bytes = _arrow_total_buffer_bytes(empty_det["arrow_dict"])
    assert empty_dict_bytes < 4096, (
        f"Empty handoff template retained dictionary buffer: {empty_dict_bytes} bytes"
    )


def test_r2_obstable_none_sampler_visit_metadata_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """KeyedSampler(obstable=None) succeeds identically across run_scene and run_scenes."""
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
    res_loop = emu.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    res_batch = emu.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    _assert_scene_results_equal(res_loop, res_single, exact=True)
    _assert_scene_results_equal(res_batch, res_single, exact=True)

    cache = _VisitMetaCache(survey_info, sampler)
    _, _, psf_sigma = cache.visit_metadata(np.array([0, 1, 2], dtype=np.int64))
    assert psf_sigma is not None
    np.testing.assert_array_equal(psf_sigma, compute_psf_sigma(survey_info.obstable, [0, 1, 2]))


def test_r2_handoff_unsorted_and_nonmonotonic_visits(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Handoff preserves visit alignment on non-monotonic (mjd, obs_idx) and unsorted ComponentTables."""
    # Non-monotonic times vs obs_idx: chronological order is [1, 2, 0].
    times = [60002.0, 60000.0, 60001.0]
    filters = ["g", "r", "i"]
    survey_info = make_survey_info(
        name="lsst",
        n_visits=3,
        seeing=[0.7, 0.8, 0.9],
        filters=filters,
        times=times,
        noise_err=10.0,
    )
    sampler = KeyedSampler(seed=92, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.01 * s,
            dec=0.0,
            lc=[obs_dict(obs_idx=v, mjd=times[v], flux=300.0 + 50.0 * v, band=filters[v]) for v in range(3)],
        )
        for s in range(3)
    ]
    ct_sorted = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(10 + s, (s,)) for s in range(3)]

    # Case A: Canonical non-monotonic (mjd, obs_idx) through batched prefix + AssociationStage handoff.
    emu_tab = PipelineEmulator(
        [SceneStage(), _ToyBatchedCandidates(), _ToyBatchedDetection(min_snr=5.0), AssociationStage()],
        stamp_size=51,
    )
    res_a_batch = emu_tab.run_scenes(
        ct_sorted, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    res_a_loop = emu_tab.run_scenes(
        ct_sorted, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_a_batch, res_a_loop, exact=False, rtol=1e-12, atol=1e-12)

    # Case B: Hand-built ComponentTable whose per-scene observations are NOT sorted by (mjd, obs_idx).
    unsorted_obs = ct_sorted.observations.sort_values(["truth_id", "obs_idx"], kind="mergesort").reset_index(
        drop=True
    )
    ct_unsorted = ComponentTable(
        survey_idx=ct_sorted.survey_idx,
        components=ct_sorted.components,
        observations=unsorted_obs,
        params=ct_sorted.params,
    )

    class _TagPerVisitBatch(Stage):
        scope = "visit"
        reads = ("components",)
        writes = (ProductSpec("visit_tag", "visit"),)

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            work["visit_tag"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "obs_idx": np.array([visit.obs_idx], dtype=np.int64),
                    "tag_obs": np.array([visit.obs_idx], dtype=np.int64),
                }
            )

        def run_batch(self, batch: BatchWorkspace) -> None:
            obs_idx = batch["components"].observations["obs_idx"].to_numpy(dtype=np.int64)
            batch["visit_tag"] = pd.DataFrame(
                {
                    "scene_id": batch.context.obs_scene_ids,
                    "obs_idx": obs_idx,
                    "tag_obs": obs_idx,
                }
            )

    class _VerifyHandoffTag(DetectionStage):
        reads = ("visit_tag",)

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            tag_df = work["visit_tag"]
            assert len(tag_df) == 1
            assert int(tag_df["tag_obs"].iloc[0]) == visit.obs_idx
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "obs_idx": np.array([visit.obs_idx], dtype=np.int64),
                    "ra": np.array([180.0], dtype=np.float64),
                    "dec": np.array([0.0], dtype=np.float64),
                    "snr": np.array([10.0 + float(tag_df["tag_obs"].iloc[0])], dtype=np.float64),
                }
            )

    emu_handoff = PipelineEmulator([SceneStage(), _TagPerVisitBatch(), _VerifyHandoffTag()], stamp_size=51)
    res_b_batch = emu_handoff.run_scenes(
        ct_unsorted, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    res_b_loop = emu_handoff.run_scenes(
        ct_unsorted, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_b_batch, res_b_loop, exact=True)


def test_extendedness_and_vetting_batch_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
) -> None:
    """Extendedness + multi-step VettingStage run_batch match batched=False to rtol=1e-12."""
    survey_info = make_survey_info(
        name="lsst",
        n_visits=6,
        seeing=[0.65, 0.80, 1.05, 0.72, 0.90, 0.78],
        rotation=[0.0, 20.0, -35.0, 90.0, 15.0, -10.0],
        filters=["g", "r", "i", "g", "r", "i"],
        times=[60000.0, 60001.0, 60002.0, 60003.0, 60004.0, 60005.0],
        pixel_scale=0.2,
        noise_err=10.0,
    )
    sampler = KeyedSampler(seed=101, survey_name="lsst", obstable=survey_info.obstable)

    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.01 * s,
            dec=-0.02 + 0.005 * s,
            lc=[
                obs_dict(
                    obs_idx=v,
                    mjd=60000.0 + v,
                    flux=(0.0 if (s == 1 and v % 2 == 0) else 80.0 + 35.0 * s + 15.0 * v),
                    band=["g", "r", "i"][v % 3],
                )
                for v in range(6)
            ],
        )
        for s in range(8)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(s, (s,)) for s in [5, 0, 7, 2, 1, 6, 3, 4]]

    class _BatchedMomentDetections(DetectionStage):
        """Lightweight batchable DetectionStage emitting detections with finite PSF and object moments."""

        reads = ("components",)
        provides_columns = {"detections": ("ixx", "iyy", "ixy", "ixx_psf", "iyy_psf", "ixy_psf")}

        def _make_df(self, sids: np.ndarray, obs_sub: pd.DataFrame) -> pd.DataFrame:
            flux = obs_sub["flux_perfect"].to_numpy(dtype=np.float64)
            keep = flux > 0.0
            if not bool(np.any(keep)):
                return empty_detections_frame()
            sids_k = sids[keep]
            sub = obs_sub.loc[keep]
            n = len(sub)
            obs_arr = sub["obs_idx"].to_numpy(dtype=np.int64)
            ra = sub["ra"].to_numpy(dtype=np.float64)
            dec = sub["dec"].to_numpy(dtype=np.float64)
            fl = flux[keep]
            ixx_psf = 0.08 + 0.01 * (obs_arr % 3)
            iyy_psf = 0.09 + 0.01 * (obs_arr % 2)
            scale = 1.0 + 0.25 * (sids_k % 4)
            return pd.DataFrame(
                {
                    "scene_id": sids_k,
                    "obs_idx": obs_arr,
                    "ra": ra,
                    "dec": dec,
                    "ra_err": np.full(n, 0.05, dtype=np.float64),
                    "dec_err": np.full(n, 0.05, dtype=np.float64),
                    "flux": fl,
                    "fluxerr": np.full(n, 10.0, dtype=np.float64),
                    "snr": fl / 10.0,
                    "ap_flux": fl,
                    "ap_fluxerr": np.full(n, 10.0, dtype=np.float64),
                    "ixx": ixx_psf * scale,
                    "iyy": iyy_psf * scale,
                    "ixy": np.zeros(n, dtype=np.float64),
                    "ixx_psf": ixx_psf,
                    "iyy_psf": iyy_psf,
                    "ixy_psf": np.zeros(n, dtype=np.float64),
                    "local_object_id": pd.array([pd.NA] * n, dtype=pd.Int64Dtype()),
                }
            )

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            obs = work["components"].observations
            sub = obs.loc[obs["obs_idx"] == visit.obs_idx]
            work["detections"] = self._make_df(np.full(len(sub), work.scene.scene_id, dtype=np.int64), sub)

        def run_batch(self, batch: BatchWorkspace) -> None:
            work_obs = batch["components"].observations
            batch["detections"] = self._make_df(batch.context.obs_scene_ids, work_obs)

    batch_hits: dict[str, int] = {}
    record_step = VettingStep("audit_score", ConstantVettingModel(0.42), action="record")
    bern_step = VettingStep("bern_gate", ConstantVettingModel(pass_rate=0.5), action="filter")
    post_bern_step = VettingStep("post_bern", ConstantVettingModel(pass_rate=0.7), action="record")

    emu = PipelineEmulator(
        [
            SceneStage(),
            make_counting_stage(_BatchedMomentDetections, batch_hits, "det"),
            make_counting_stage(Extendedness, batch_hits, "ext", exponent=0.5),
            make_counting_stage(
                VettingStage,
                batch_hits,
                "vet",
                [ReliabilityStep(), record_step, bern_step, post_bern_step],
            ),
        ],
        stamp_size=51,
    )
    res_b = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert batch_hits == {"det_batch": 1, "ext_batch": 1, "vet_batch": 1}

    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)
    n_tot = sum(r.history.n_detections for r in res_b)
    assert 0 < n_tot < 48
    for r in res_b:
        det = r.history.detections
        if len(det) > 0:
            assert {"extendedness", "score", "audit_score", "bern_gate", "post_bern"}.issubset(det.columns)
            assert bool(det["bern_gate"].all())


def test_vetting_batch_mro_safety_and_step_view_isolation(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    seed_batch_workspace: Callable[..., None],
) -> None:
    """MRO safety, _StepBatchWorkspaceView guards, full depletion, and keyless duplicate rows."""
    survey_info = make_survey_info(name="lsst", n_visits=2, seeing=0.8, pixel_scale=0.2, noise_err=10.0)
    sampler = KeyedSampler(seed=33, survey_name="lsst", obstable=survey_info.obstable)
    ct, sids, osids, offs = _build_chunk_from_specs(
        make_nested_frame,
        obs_dict,
        comp_row,
        [
            (0, 180.0, 0.0, [(0, 60000.0, 200.0, "r"), (1, 60001.0, 150.0, "g")]),
            (1, 180.02, 0.01, [(0, 60000.0, 300.0, "r")]),
        ],
    )
    ctx = BatchContext(
        components=ct,
        scene_ids=sids,
        obs_scene_ids=osids,
        scene_obs_offsets=offs,
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        region=(0, 0),
    )

    # 1. MRO fallback rules for VettingModel, VettingStep, VettingStage, and Extendedness.
    class _LoopOnlyModel(VettingModel):
        @property
        def output_dtype(self) -> Any:
            return np.dtype(np.float64)

        def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> np.ndarray:
            return np.ones(len(draws), dtype=np.float64)

    class _OverrideConstEval(ConstantVettingModel):
        def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> np.ndarray:
            return np.full(len(draws), 0.9, dtype=np.float64)

    class _OverrideExtractOnly(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            return pd.DataFrame(index=detections.index.copy())

    class _OverrideFilterOnly(VettingStep):
        def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> np.ndarray:
            return np.ones(len(values), dtype=np.bool_)

    class _ExtSubNoBatch(Extendedness):
        def run(self, work: Workspace) -> None:
            super().run(work)

    assert ConstantVettingModel(1.0).can_run_batch() is True
    assert _LoopOnlyModel().can_run_batch() is False
    assert _OverrideConstEval(1.0).can_run_batch() is False
    assert ReliabilityStep().can_run_batch(ctx) is True
    assert VettingStage([ReliabilityStep()]).can_run_batch(ctx) is True
    assert VettingStep("m", _LoopOnlyModel(), min_score=0.5).can_run_batch(ctx) is False
    assert VettingStage([VettingStep("m", _LoopOnlyModel(), min_score=0.5)]).can_run_batch(ctx) is False
    assert _OverrideExtractOnly("e", ConstantVettingModel(1.0), min_score=0.5).can_run_batch(ctx) is False
    assert _OverrideFilterOnly("f", ConstantVettingModel(1.0), min_score=0.5).can_run_batch(ctx) is False
    assert Extendedness().can_run_batch(ctx) is True
    assert _ExtSubNoBatch().can_run_batch(ctx) is False

    # 2. _StepBatchWorkspaceView read-scope enforcement + component_for_rows + det copy isolation.
    class _FluxScoreModel(VettingModel):
        @property
        def output_dtype(self) -> Any:
            return np.dtype(np.float64)

        @property
        def required_features(self) -> tuple[str, ...]:
            return ("comp_flux",)

        def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> np.ndarray:
            return np.asarray(features["comp_flux"].to_numpy(dtype=np.float64) / 250.0, dtype=np.float64)

        def evaluate_batch(self, features: pd.DataFrame, draws: DetectionDraws) -> np.ndarray:
            return self.evaluate(features, draws)

    view_checks: list[bool] = []

    class _CompReadingBatchStep(VettingStep):
        reads = ("components",)

        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            visit = work.visit
            obs = work["components"].observations
            sub = obs.loc[obs["obs_idx"] == visit.obs_idx]
            cf = float(sub["flux_perfect"].iloc[0]) if len(sub) > 0 else 0.0
            return pd.DataFrame(
                {"comp_flux": np.full(len(detections), cf, dtype=np.float64)}, index=detections.index
            )

        def extract_features_batch(self, batch: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = batch["components"]
            with pytest.raises(WorkspaceAccessError):
                _ = batch["candidates"]
            with pytest.raises(WorkspaceAccessError):
                _ = batch["detections"]
            with pytest.raises(WorkspaceAccessError):
                _ = batch["history"]
            with pytest.raises(WorkspaceAccessError):
                batch["detections"] = detections
            # Mutating detections copy must not corrupt real detections.
            detections["snr"] = -999.0
            _, _, comp_flux = batch.component_for_rows(detections["scene_id"], detections["obs_idx"])
            view_checks.append(True)
            return pd.DataFrame({"comp_flux": comp_flux}, index=detections.index)

    class _NoCompReadCheckStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            return pd.DataFrame(index=detections.index.copy())

        def extract_features_batch(self, batch: Any, detections: pd.DataFrame) -> pd.DataFrame:
            with pytest.raises(WorkspaceAccessError):
                batch.component_for_rows(detections["scene_id"], detections["obs_idx"])
            with pytest.raises(WorkspaceAccessError):
                _ = batch["components"]
            return pd.DataFrame(index=detections.index.copy())

    step_comp = _CompReadingBatchStep("comp_score", _FluxScoreModel(), min_score=0.7)
    step_nocomp = _NoCompReadCheckStep("no_comp", ConstantVettingModel(1.0), action="record")
    assert step_comp.can_run_batch(ctx) is True
    assert step_nocomp.can_run_batch(ctx) is True

    vet_hits: dict[str, int] = {}
    emu = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(),
            _ToyBatchedDetection(min_snr=5.0),
            make_counting_stage(VettingStage, vet_hits, "vet", [step_comp, step_nocomp]),
        ],
        stamp_size=51,
    )
    scene_entries = [(0, (0,)), (1, (1,))]
    res_b = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert vet_hits == {"vet_batch": 1} and view_checks == [True]
    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)
    # Confirm mutation of detections copy inside extract_features_batch did not leak to real snr.
    for r in res_b:
        if len(r.history.detections) > 0:
            assert bool((r.history.detections["snr"] > 0.0).all())

    # 3. Full depletion attaches typed empty columns for remaining steps on batch["detections"]
    #    and yields canonical empty SceneHistory matching batched=False end-to-end.
    dep_stage = VettingStage(
        [
            VettingStep("drop_all", ConstantVettingModel(pass_rate=0.0), action="filter"),
            VettingStep("rem_float", ConstantVettingModel(0.5), action="record"),
            VettingStep("rem_bool", ConstantVettingModel(pass_rate=0.5), action="filter"),
        ]
    )
    dep_bw = BatchWorkspace(ctx)
    seed_batch_workspace(
        dep_bw,
        {
            "detections": pd.DataFrame(
                {
                    "scene_id": np.array([0, 1], dtype=np.int64),
                    "obs_idx": np.array([0, 0], dtype=np.int64),
                    "ra": np.array([180.0, 180.02], dtype=np.float64),
                    "dec": np.array([0.0, 0.01], dtype=np.float64),
                    "snr": np.array([20.0, 30.0], dtype=np.float64),
                    "_draw_cell_i": np.array([0, 1], dtype=np.int64),
                    "_draw_cell_j": np.array([0, 0], dtype=np.int64),
                    "_draw_slot": np.array([0, 0], dtype=np.int64),
                }
            )
        },
    )
    with dep_bw._stage_scope(1, dep_stage, reads=frozenset({"detections"}), writes=frozenset({"detections"})):
        dep_stage.run_batch(dep_bw)
    dep_out = dep_bw._raw_product("detections")
    assert isinstance(dep_out, pd.DataFrame) and len(dep_out) == 0
    pd.testing.assert_index_equal(dep_out.index, pd.RangeIndex(0), exact=True)
    assert dep_out["drop_all"].dtype == pd.BooleanDtype()
    assert dep_out["rem_float"].dtype == np.dtype(np.float64)
    assert dep_out["rem_bool"].dtype == pd.BooleanDtype()

    emu_dep = PipelineEmulator(
        [SceneStage(), _ToyBatchedCandidates(), _ToyBatchedDetection(min_snr=5.0), dep_stage],
        stamp_size=51,
    )
    dep_b = emu_dep.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    dep_l = emu_dep.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    for rb, rl in zip(dep_b, dep_l, strict=True):
        assert rb.history.n_detections == 0
        pd.testing.assert_index_equal(rb.history.detections.index, rl.history.detections.index, exact=True)
        pd.testing.assert_frame_equal(rb.history.detections, rl.history.detections, check_exact=True)

    # 4. Keyless duplicate (scene_id, obs_idx) rows + shared coordinates across scenes.
    sigma = float(sampler._get_visit_sigma(0))
    ra_a, dec_a = sampler.tangent_to_sky(0.0, 0.0, 0)
    ra_b, dec_b = sampler.tangent_to_sky(0.05 * sigma, 0.02 * sigma, 0)

    class _KeylessDupDet(DetectionStage):
        reads = ("components",)

        def _make_rows(self, sid: int, oi: int) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "scene_id": np.full(2, sid, dtype=np.int64),
                    "obs_idx": np.full(2, oi, dtype=np.int64),
                    "ra": np.array([float(ra_a), float(ra_b)], dtype=np.float64),
                    "dec": np.array([float(dec_a), float(dec_b)], dtype=np.float64),
                    "snr": np.array([25.0, 18.0], dtype=np.float64),
                }
            )

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            work["detections"] = self._make_rows(work.scene.scene_id, visit.obs_idx)

        def run_batch(self, batch: BatchWorkspace) -> None:
            obs = batch["components"].observations
            parts = [
                self._make_rows(int(s), int(o))
                for s, o in zip(
                    batch.context.obs_scene_ids.tolist(),
                    obs["obs_idx"].to_numpy(dtype=np.int64).tolist(),
                    strict=True,
                )
            ]
            batch["detections"] = pd.concat(parts, ignore_index=True)

    vet_kl_hits: dict[str, int] = {}
    emu_kl = PipelineEmulator(
        [
            SceneStage(),
            _KeylessDupDet(),
            make_counting_stage(
                VettingStage,
                vet_kl_hits,
                "vet",
                [VettingStep("bern_kl", ConstantVettingModel(pass_rate=0.5), action="record")],
            ),
        ],
        stamp_size=51,
    )
    kl_b = emu_kl.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert vet_kl_hits == {"vet_batch": 1}
    kl_l = emu_kl.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    _assert_scene_results_equal(kl_b, kl_l, exact=True)
    # Both scenes on obs_idx=0 have identical sky coordinates -> identical slots [0, 1] independently.
    for r in kl_b:
        det0 = r.history.detections.loc[r.history.detections["obs_idx"] == 0]
        assert sorted(det0["_draw_slot"].tolist()) == [0, 1]
