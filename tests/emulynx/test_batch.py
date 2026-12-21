"""Unit and parity tests for emulynx batched evaluation framework and stateless stages."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel, PoissonFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.batch import BatchContext, BatchWorkspace, _VisitMetaCache
from emulynx.components import ComponentTable, build_component_table
from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError, WorkspaceAccessError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler, _has_duplicate_scene_obs, compute_psf_sigma
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import (
    AssociationStage,
    BaseVettingStage,
    CandidatesStage,
    DetectionStage,
    ForcedPhotometryStage,
    ForcedSelectionStage,
    MeasurementStage,
    ObjectUpdateStage,
    PSFStage,
    SceneStage,
    Stage,
)
from emulynx.surveys.lsst import BipartiteAssociation, Extendedness, ForcedSelection, ReliabilityStep
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianForced, GaussianMeasurement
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
    assert_scene_results_equal: Callable[..., None],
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
    assert_scene_results_equal(res_batched, res_loop, exact=True)


def test_run_scenes_chunking_exact_invariance(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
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
        assert_scene_results_equal(got, ref, exact=True)


def test_run_scenes_prefix_to_loop_handoff_on_demand_and_multiblock(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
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
    assert_scene_results_equal(res_b, res_l, exact=True)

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
    assert_scene_results_equal(res_drp_b, res_drp_l, exact=True)


def test_run_scenes_stateless_direct_materialization_and_extras(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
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
    assert_scene_results_equal(res_b, res_l, exact=True)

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


def test_tabular_stateless_prefix_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_passbands: Callable[..., Any],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """Batched GaussianCandidates/Detection/Measurement match loop with Poisson noise & missing filter."""
    # ObsTable omits "filter", varies seeing/rotation, and has non-monotonic (time, obs_idx).
    n_vis = 6
    seeing = np.array([0.75, 0.95, 0.65, 1.15, 0.85, 0.7], dtype=np.float64)
    pixel_scale = 0.2
    df_obs = pd.DataFrame(
        {
            "ra": np.array([180.0, 180.02, 179.98, 180.01, 180.03, 179.99], dtype=np.float64),
            "dec": np.array([0.0, 0.01, -0.01, 0.02, -0.02, 0.0], dtype=np.float64),
            "time": np.array([60004.0, 60000.0, 60000.0, 60002.0, 60006.0, 60008.0], dtype=np.float64),
            "seeing": seeing,
            "psf_footprint": GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2,
            "rotation": np.array([0.0, 17.5, -35.0, 90.0, 42.0, -10.0], dtype=np.float64),
            "exptime": np.full(n_vis, 30.0, dtype=np.float64),
            "sky_bg_e": np.array([450.0, 520.0, 400.0, 600.0, 500.0, 480.0], dtype=np.float64),
            "zp": np.full(n_vis, 0.1, dtype=np.float64),
            "read_noise": np.full(n_vis, 5.0, dtype=np.float64),
            "dark_current": np.full(n_vis, 0.01, dtype=np.float64),
            "five_sigma_depth": np.full(n_vis, 24.5, dtype=np.float64),
        }
    )
    obstable = ObsTable(df_obs, pixel_scale=pixel_scale, survey_name="tab_no_flt")
    survey_info = SurveyInfo(
        obstable=obstable,
        passbands=make_passbands(("g", "r", "i")),
        noise_model=PoissonFluxNoiseModel(),
        survey_name="tab_no_flt",
        validate=False,
    )
    sampler = KeyedSampler(seed=314, survey_name="tab_no_flt", obstable=obstable)

    # Diverse scenes: bright high-S/N, faint noise-lifted near threshold, zero-flux visits, shuffled IDs.
    flux_profiles = [
        [2000.0, 3500.0, 0.0, 1200.0, 800.0, 5000.0],
        [45.0, 55.0, 65.0, 35.0, 75.0, 0.0],
        [150.0, 180.0, 220.0, 0.0, 260.0, 300.0],
        [0.0, 0.0, 0.0, 10.0, 20.0, 0.0],
        [500.0, 90.0, 110.0, 130.0, 10000.0, 40.0],
        [80.0, 85.0, 90.0, 95.0, 100.0, 105.0],
    ]
    bands = ["r", "g", "i", "r", "g", "i"]
    times = df_obs["time"].to_numpy(dtype=np.float64)
    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.004 * (s - 2.5),
            dec=0.003 * ((s % 3) - 1),
            lc=[
                obs_dict(obs_idx=v, mjd=float(times[v]), flux=flux_profiles[s][v], band=bands[(s + v) % 3])
                for v in range(n_vis)
            ],
        )
        for s in range(len(flux_profiles))
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(50, (3,)), (10, (0,)), (40, (5,)), (20, (1,)), (60, (4,)), (30, (2,))]

    counts: dict[str, int] = {}
    emu = PipelineEmulator(
        [
            SceneStage(),
            make_counting_stage(GaussianCandidates, counts, "cand", min_snr=0.5),
            make_counting_stage(GaussianDetection, counts, "det", threshold=5.0),
            make_counting_stage(GaussianMeasurement, counts, "meas"),
        ],
        stamp_size=51,
        diff_noise_factor={"g": 1.3, "r": 1.4, "i": 1.2},
    )

    res_b = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert counts == {"cand_batch": 1, "det_batch": 1, "meas_batch": 1}
    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )

    assert sum(r.history.n_detections for r in res_b) > 10
    assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)


def test_tabular_detection_zero_shift_and_zero_flux_component(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """GaussianDetection.run_batch matches loop with max_centroid_shift=0 and zero-flux/absent visits."""
    survey_info = make_survey_info(name="lsst", n_visits=3, noise_err=10.0)
    sampler = KeyedSampler(seed=99, survey_name="lsst", obstable=survey_info.obstable)

    # Custom batched CandidatesStage emitting a candidate even on zero-flux visits (triggers noise-only det).
    class _AlwaysCandidate(CandidatesStage):
        def _build(self, sids: np.ndarray, obs: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> pd.DataFrame:
            ci, cj = sampler.sky_to_cell(ra, dec, obs)
            return pd.DataFrame(
                {
                    "scene_id": sids,
                    "obs_idx": obs,
                    "ra": ra,
                    "dec": dec,
                    "snr_perfect": np.full(sids.size, 6.0, dtype=np.float64),
                    "_draw_cell_i": ci,
                    "_draw_cell_j": cj,
                    "_draw_slot": np.zeros(sids.size, dtype=np.int64),
                }
            )

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            ra = work["components"].components["ra"].to_numpy(dtype=np.float64)
            dec = work["components"].components["dec"].to_numpy(dtype=np.float64)
            work["candidates"] = self._build(
                np.array([work.scene.scene_id], dtype=np.int64),
                np.array([visit.obs_idx], dtype=np.int64),
                ra,
                dec,
            )

        def run_batch(self, batch: BatchWorkspace) -> None:
            obs = batch["components"].observations
            batch["candidates"] = self._build(
                batch.context.obs_scene_ids,
                obs["obs_idx"].to_numpy(dtype=np.int64),
                obs["ra"].to_numpy(dtype=np.float64),
                obs["dec"].to_numpy(dtype=np.float64),
            )

    rows = [
        comp_row(
            row_id=0,
            ra=180.0,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=120.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=0.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=0.0, band="r"),
            ],
        ),
        comp_row(
            row_id=1,
            ra=180.01,
            dec=0.01,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=200.0, band="g"),
            ],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(0, (0,)), (1, (1,))]

    # Low threshold=0.01 ensures zero-flux noise-only candidate survives on at least one visit too.
    for max_shift in (0.0, 5.0):
        hits: dict[str, int] = {}
        emu = PipelineEmulator(
            [
                SceneStage(),
                _AlwaysCandidate(),
                make_counting_stage(
                    GaussianDetection, hits, "det", threshold=0.01, max_centroid_shift=max_shift
                ),
            ],
            stamp_size=51,
        )
        res_b = emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
        )
        assert hits == {"det_batch": 1}
        res_l = emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
        )
        assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)


def test_tabular_measurement_large_shift_adaptive_moments_and_keyless(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """GaussianMeasurement.run_batch matches loop on dist==0, dist>4.99*sigma, keyless, and shared keys."""
    survey_info = make_survey_info(name="lsst", n_visits=2, seeing=0.8, pixel_scale=0.2, noise_err=10.0)
    sampler = KeyedSampler(seed=77, survey_name="lsst", obstable=survey_info.obstable)
    sigma = float(sampler._get_visit_sigma(0))

    # Build 4 scenes: 0 has dist==0; 1 has dist=5.05*sigma (>5*sigma -> NaN moments);
    # 2 has dist=4.995*sigma (scalar fallback boundary); 0 & 3 share (obs_idx, cell_i, cell_j, slot).
    ra_base, dec_base = 180.0, 0.0
    ra_far, dec_far = sampler.tangent_to_sky(5.05 * sigma, 0.0, 0)
    ra_edge, dec_edge = sampler.tangent_to_sky(4.995 * sigma, 0.0, 0)
    offsets_by_scene = {
        0: (ra_base, dec_base),
        1: (float(ra_far), float(dec_far)),
        2: (float(ra_edge), float(dec_edge)),
        3: (ra_base, dec_base),
    }

    class _KeylessFixedDet(DetectionStage):
        reads = ("components",)

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            ra_d, dec_d = offsets_by_scene[work.scene.scene_id]
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "obs_idx": np.array([visit.obs_idx], dtype=np.int64),
                    "ra": np.array([ra_d], dtype=np.float64),
                    "dec": np.array([dec_d], dtype=np.float64),
                    "snr": np.array([30.0], dtype=np.float64),
                }
            )

        def run_batch(self, batch: BatchWorkspace) -> None:
            obs = batch["components"].observations
            sids = batch.context.obs_scene_ids
            obs_idx = obs["obs_idx"].to_numpy(dtype=np.int64)
            ras = np.array([offsets_by_scene[int(s)][0] for s in sids.tolist()], dtype=np.float64)
            decs = np.array([offsets_by_scene[int(s)][1] for s in sids.tolist()], dtype=np.float64)
            batch["detections"] = pd.DataFrame(
                {
                    "scene_id": sids,
                    "obs_idx": obs_idx,
                    "ra": ras,
                    "dec": decs,
                    "snr": np.full(sids.size, 30.0, dtype=np.float64),
                }
            )

    rows = [
        comp_row(
            row_id=s,
            ra=ra_base,
            dec=dec_base,
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=500.0, band="r")],
        )
        for s in range(4)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(s, (s,)) for s in range(4)]

    hits: dict[str, int] = {}
    emu = PipelineEmulator(
        [SceneStage(), _KeylessFixedDet(), make_counting_stage(GaussianMeasurement, hits, "meas")],
        stamp_size=51,
    )
    res_b = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert hits == {"meas_batch": 1}
    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)
    # Verify scene 1 (> 5*sigma walk) produced NaN moments and scene 0 & 3 both succeeded with shared keys.
    assert bool(res_b[1].history.detections["ixx"].isna().all())
    assert bool(res_b[0].history.detections["ixx"].notna().all())
    assert bool(res_b[3].history.detections["ixx"].notna().all())


def test_tabular_custom_multi_row_candidates_and_validation_order(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_passbands: Callable[..., Any],
    make_counting_stage: Callable[..., Stage],
    seed_batch_workspace: Callable[..., None],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """Duplicate (scene_id, obs_idx) candidates delegate cleanly; errors fire before empty early returns."""
    survey_info = make_survey_info(name="lsst", n_visits=2, seeing=0.8, pixel_scale=0.2, noise_err=10.0)
    sampler = KeyedSampler(seed=17, survey_name="lsst", obstable=survey_info.obstable)
    sigma = float(sampler._get_visit_sigma(0))
    ra_a, dec_a = sampler.tangent_to_sky(0.0, 0.0, 0)
    ra_b, dec_b = sampler.tangent_to_sky(0.5 * sigma, 0.0, 0)

    class _TwoCandPerVisit(CandidatesStage):
        def _rows_for(self, sid: int, oi: int) -> pd.DataFrame:
            ras = np.array([float(ra_a), float(ra_b)], dtype=np.float64)
            decs = np.array([float(dec_a), float(dec_b)], dtype=np.float64)
            ci, cj = sampler.sky_to_cell(ras, decs, oi)
            tx, ty = sampler.sky_to_tangent(ras, decs, oi)
            from emulynx.sampler import assign_draw_slots

            sl = assign_draw_slots(ci, cj, tx, ty)
            return pd.DataFrame(
                {
                    "scene_id": np.full(2, sid, dtype=np.int64),
                    "obs_idx": np.full(2, oi, dtype=np.int64),
                    "ra": ras,
                    "dec": decs,
                    "snr_perfect": np.array([30.0, 25.0], dtype=np.float64),
                    "_draw_cell_i": ci,
                    "_draw_cell_j": cj,
                    "_draw_slot": sl,
                }
            )

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            work["candidates"] = self._rows_for(work.scene.scene_id, visit.obs_idx)

        def run_batch(self, batch: BatchWorkspace) -> None:
            obs = batch["components"].observations
            parts = [
                self._rows_for(int(sid), int(oi))
                for sid, oi in zip(
                    batch.context.obs_scene_ids.tolist(),
                    obs["obs_idx"].to_numpy(dtype=np.int64).tolist(),
                    strict=True,
                )
            ]
            batch["candidates"] = pd.concat(parts, ignore_index=True)

    rows = [
        comp_row(
            row_id=0,
            ra=float(ra_a),
            dec=float(dec_a),
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r")],
        ),
        comp_row(
            row_id=1,
            ra=float(ra_a),
            dec=float(dec_a),
            lc=[obs_dict(obs_idx=1, mjd=60001.0, flux=250.0, band="g")],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    scene_entries = [(0, (0,)), (1, (1,))]

    for deblend in (False, True):
        batch_hits: dict[str, int] = {}
        emu = PipelineEmulator(
            [
                SceneStage(),
                _TwoCandPerVisit(),
                make_counting_stage(GaussianDetection, batch_hits, "det", threshold=5.0, deblend=deblend),
                make_counting_stage(GaussianMeasurement, batch_hits, "meas"),
            ],
            stamp_size=51,
        )
        res_b = emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
        )
        assert batch_hits == {"det_batch": 1, "meas_batch": 1}
        res_l = emu.run_scenes(
            ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
        )
        assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)

    # Missing noise_model or psf_sigma raises CompatibilityError even on 0-candidate/0-detection chunks.
    no_noise_info = make_survey_info(name="lsst", n_visits=1, noise_err=None)
    no_psf_tbl = ObsTable(
        pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        survey_name="no_psf",
    )
    no_psf_info = SurveyInfo(
        obstable=no_psf_tbl,
        passbands=make_passbands(("r",)),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="no_psf",
        validate=False,
    )
    ct_zero, sids_z, osids_z, off_z = _build_chunk_from_specs(
        make_nested_frame, obs_dict, comp_row, [(0, 180.0, 0.0, [(0, 60000.0, 0.0, "r")])]
    )
    for bad_info in (no_noise_info, no_psf_info):
        bad_sampler = KeyedSampler(seed=1, survey_name=bad_info.survey_name, obstable=bad_info.obstable)
        bad_ctx = BatchContext(
            components=ct_zero,
            scene_ids=sids_z,
            obs_scene_ids=osids_z,
            scene_obs_offsets=off_z,
            survey_info=bad_info,
            sampler=bad_sampler,
            stamp_size=51,
            region=(0, 0),
        )
        for stage, seed_prod in (
            (GaussianCandidates(), None),
            (GaussianDetection(), ("candidates", empty_candidates_frame())),
            (GaussianMeasurement(), ("detections", empty_detections_frame())),
            (GaussianForced(), ("forced_targets", None)),
        ):
            bw = BatchWorkspace(bad_ctx)
            if seed_prod is not None:
                seed_batch_workspace(bw, {seed_prod[0]: seed_prod[1]})
            reads = frozenset(p if isinstance(p, str) else p.name for p in stage.reads)
            writes = frozenset(p if isinstance(p, str) else p.name for p in stage.writes)
            with pytest.raises(CompatibilityError):
                with bw._stage_scope(1, stage, reads=reads, writes=writes):
                    stage.run_batch(bw)


def test_extendedness_and_vetting_batch_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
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

    batch_hits: dict[str, int] = {}
    record_step = VettingStep("audit_score", ConstantVettingModel(0.42), action="record")
    bern_step = VettingStep("bern_gate", ConstantVettingModel(pass_rate=0.5), action="filter")
    post_bern_step = VettingStep("post_bern", ConstantVettingModel(pass_rate=0.7), action="record")

    emu = PipelineEmulator(
        [
            SceneStage(),
            make_counting_stage(GaussianCandidates, batch_hits, "cand", min_snr=2.0),
            make_counting_stage(GaussianDetection, batch_hits, "det", threshold=5.0),
            make_counting_stage(GaussianMeasurement, batch_hits, "meas"),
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
    assert batch_hits == {"cand_batch": 1, "det_batch": 1, "meas_batch": 1, "ext_batch": 1, "vet_batch": 1}

    res_l = emu.run_scenes(
        ct, scene_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)
    # Confirm non-trivial surviving detections and Bernoulli filtering occurred.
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
    assert_scene_results_equal: Callable[..., None],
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
            GaussianCandidates(),
            GaussianDetection(threshold=5.0),
            GaussianMeasurement(),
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
    assert_scene_results_equal(res_b, res_l, exact=False, rtol=1e-12, atol=1e-12)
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
        [SceneStage(), GaussianCandidates(), GaussianDetection(threshold=5.0), dep_stage],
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
    assert_scene_results_equal(kl_b, kl_l, exact=True)
    # Both scenes on obs_idx=0 have identical sky coordinates -> identical slots [0, 1] independently.
    for r in kl_b:
        det0 = r.history.detections.loc[r.history.detections["obs_idx"] == 0]
        assert sorted(det0["_draw_slot"].tolist()) == [0, 1]


def test_subpr10a_lsst_prefix_handoff_invariance_and_io(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    spawn_pool: ProcessPoolExecutor,
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_catalog_blinded: Callable[[NestedFrame], None],
    spy_stage_counts: Callable[..., tuple[dict[str, int], dict[str, int]]],
    assert_scene_results_equal: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stateless prefix handoff (non-batchable ObjectUpdateStage) matches batched=False and invariants."""
    survey_info = make_survey_info(
        name="lsst",
        n_visits=6,
        seeing=[0.70, 0.85, 0.92, 0.76, 0.88, 0.72],
        rotation=[0.0, 15.0, -25.0, 45.0, -60.0, 30.0],
        filters=["g", "r", "i", "g", "r", "i"],
        times=[60000.0 + float(i) for i in range(6)],
        pixel_scale=0.2,
        noise_err=10.0,
    )
    sampler = KeyedSampler(seed=2026, survey_name="lsst", obstable=survey_info.obstable)

    # 10 isolated 1-component scenes + 2 blended 2-component pairs spread across >1 HATS region.
    rows: list[dict[str, Any]] = []
    rid = 0
    for i in range(10):
        ra = 180.0 + 0.12 * (i % 5)
        dec = -0.15 + 0.20 * (i // 5)
        lc = [
            obs_dict(
                obs_idx=v,
                mjd=60000.0 + float(v),
                flux=0.0 if (i % 4 == 0 and v < 2) else (120.0 + 22.0 * i + 25.0 * (v % 3)),
                band=["g", "r", "i", "g", "r", "i"][v],
            )
            for v in range(6)
        ]
        rows.append(comp_row(row_id=rid, ra=ra, dec=dec, lc=lc))
        rid += 1

    # 2 blended pairs separated by 1.5 arcsec (< interaction_radius=10 arcsec).
    for j in range(2):
        base_ra = 180.70 + 0.15 * j
        base_dec = 0.25 + 0.15 * j
        for member, dra_arcsec in enumerate((0.0, 1.5)):
            lc = [
                obs_dict(
                    obs_idx=v,
                    mjd=60000.0 + float(v),
                    flux=160.0 + 40.0 * member + 20.0 * (v % 3),
                    band=["g", "r", "i", "g", "r", "i"][v],
                )
                for v in range(6)
            ]
            rows.append(comp_row(row_id=rid, ra=base_ra + dra_arcsec / 3600.0, dec=base_dec, lc=lc))
            rid += 1

    nf = make_nested_frame(rows)
    ct = build_component_table({"SNIa": nf}, survey_idx=0)

    def _build_prefix_only_emu(max_rows: int) -> PipelineEmulator:
        return PipelineEmulator(
            [
                FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=max_rows),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                Extendedness(),
                VettingStage([ReliabilityStep()]),
                BipartiteAssociation(),
                ObjectUpdateStage(),
                ForcedSelection(),
                GaussianForced(),
            ],
            stamp_size=51,
        )

    emu = _build_prefix_only_emu(1000)

    # Verify via execution counters that GaussianCandidates..VettingStage run_batch on the 10
    # isolated scenes (looping only on the 2 blended pairs), while Association..GaussianForced
    # stop at p_stateless because ObjectUpdateStage is non-batchable (looping all 12 scenes).
    scene_entries: list[tuple[int, tuple[int, ...]]] = [(i, (i,)) for i in range(10)] + [
        (10 + j, (10 + 2 * j, 10 + 2 * j + 1)) for j in range(2)
    ]
    shuffled_entries = [scene_entries[i] for i in [11, 3, 8, 0, 10, 6, 1, 9, 4, 7, 2, 5]]

    batch_calls, loop_calls = spy_stage_counts(monkeypatch, emu)

    # 1. Parity vs batched=False on mixed 1-component + blended sky with prefix-only handoff.
    res_batched = emu.run_scenes(
        ct, shuffled_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    prefix_names = [
        "GaussianCandidates",
        "GaussianDetection",
        "GaussianMeasurement",
        "Extendedness",
        "VettingStage",
    ]
    suffix_names = [
        "BipartiteAssociation",
        "ObjectUpdateStage",
        "ForcedSelection",
        "GaussianForced",
    ]
    assert {n: batch_calls.get(n, 0) for n in prefix_names} == dict.fromkeys(prefix_names, 1)
    assert {n: loop_calls.get(n, 0) for n in prefix_names} == dict.fromkeys(prefix_names, 12)
    assert {n: batch_calls.get(n, 0) for n in suffix_names} == dict.fromkeys(suffix_names, 0)
    assert {n: loop_calls.get(n, 0) for n in suffix_names} == dict.fromkeys(suffix_names, 72)

    res_loop = emu.run_scenes(
        ct, shuffled_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert_scene_results_equal(res_batched, res_loop, exact=False, rtol=1e-12, atol=1e-12)
    assert sum(r.history.n_detections for r in res_batched) > 0
    assert sum(len(r.history.forced) for r in res_batched) > 0
    assert sum(0 if r.objects is None else len(r.objects) for r in res_batched) > 0

    # 2. Bit-identical batch-composition invariance (target subset alone vs embedded in shuffled batch).
    target_ids = [0, 4, 9]
    target_entries = [(sid, (sid,)) for sid in target_ids]
    res_alone = emu.run_scenes(
        ct, target_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    by_sid = {r.scene_id: r for r in res_batched}
    res_embedded = [by_sid[sid] for sid in target_ids]
    assert_scene_results_equal(res_alone, res_embedded, exact=True)

    # 3. Bit-identical batch_max_obs invariance across (1, 17, 65_536).
    for max_obs in (1, 17, 65_536):
        res_chunk = emu.run_scenes(
            ct,
            shuffled_entries,
            region=(0, 0),
            survey_info=survey_info,
            sampler=sampler,
            batched=True,
            batch_max_obs=max_obs,
        )
        assert_scene_results_equal(res_chunk, res_batched, exact=True)

    # 4. Two max_rows_per_region values produce bit-identical non-ID columns; serial vs spawn_pool.
    emu_small = _build_prefix_only_emu(7)
    emu_large = _build_prefix_only_emu(1000)

    cat_small = emulate_products(
        {"SNIa": nf},
        survey_info,
        emulators={"lsst": emu_small},
        rng=2026,
        progress_bar=False,
    )["lsst"]
    cat_large = emulate_products(
        {"SNIa": nf},
        survey_info,
        emulators={"lsst": emu_large},
        rng=2026,
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(cat_small, cat_large, ignore_object_id_and_order=True)
    assert_catalog_blinded(cat_small)

    cat_pool = emulate_products(
        {"SNIa": nf},
        survey_info,
        emulators={"lsst": emu_small},
        rng=2026,
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(cat_pool, cat_small)


def test_r1_chronological_history_order_and_non_df_type_error(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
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
        [SceneStage(), _ObsIdxSortedWithDupSibling(), GaussianDetection(threshold=5.0)],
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
        assert_scene_results_equal(got, ref, exact=False, rtol=1e-12, atol=1e-12)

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
    assert_scene_results_equal: Callable[..., None],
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
    assert_scene_results_equal(res_b, res_l, exact=True)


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


def test_200_scene_shuffled_composition_and_chunk_invariance(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """200-scene shuffled sky with non-monotonic (mjd, obs_idx) and sparse detections is bit-exact."""
    n_scenes = 200
    n_vis = 6
    # Non-monotonic times vs obs_idx: chronological order is [2, 5, 0, 4, 1, 3].
    times = [60002.0, 60004.0, 60000.0, 60005.0, 60003.0, 60001.0]
    filters = ["g", "r", "i", "g", "r", "i"]
    survey_info = make_survey_info(
        name="lsst",
        n_visits=n_vis,
        seeing=[0.72, 0.88, 0.65, 0.95, 0.80, 0.76],
        rotation=[0.0, 15.0, -30.0, 45.0, -10.0, 60.0],
        filters=filters,
        times=times,
        pixel_scale=0.2,
        noise_err=10.0,
    )
    sampler = KeyedSampler(seed=200, survey_name="lsst", obstable=survey_info.obstable)

    rng = np.random.default_rng(2026)
    rows: list[dict[str, Any]] = []
    for s in range(n_scenes):
        ra = 180.0 + 0.002 * (s % 25)
        dec = -0.05 + 0.01 * (s // 25)
        # Sparse fluxes: ~40% zero, ~30% faint/threshold, ~30% bright.
        lc = []
        for v in range(n_vis):
            u = float(rng.random())
            flux = 0.0 if u < 0.4 else (35.0 + 40.0 * u if u < 0.7 else 150.0 + 400.0 * u)
            lc.append(obs_dict(obs_idx=v, mjd=times[v], flux=flux, band=filters[v]))
        rows.append(comp_row(row_id=s, ra=ra, dec=dec, lc=lc))

    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    perm = rng.permutation(n_scenes).tolist()
    shuffled_entries = [(1000 + int(tid), (int(tid),)) for tid in perm]

    emu = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(min_snr=1.5),
            GaussianDetection(threshold=5.0),
            GaussianMeasurement(),
            Extendedness(exponent=0.5),
            VettingStage([ReliabilityStep(), VettingStep("bern", ConstantVettingModel(pass_rate=0.6))]),
        ],
        stamp_size=51,
        diff_noise_factor={"g": 1.15, "r": 1.0, "i": 1.25},
    )

    ref_full = emu.run_scenes(
        ct, shuffled_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    assert [r.scene_id for r in ref_full] == [sid for sid, _ in shuffled_entries]
    total_dets = sum(r.history.n_detections for r in ref_full)
    assert 50 < total_dets < n_scenes * n_vis
    # Verify non-empty scenes are strictly chronologically ordered in mjd.
    for r in ref_full:
        if r.history.n_detections > 1:
            mjds = r.history.detections["mjd"].to_numpy(dtype=np.float64)
            assert bool(np.all(mjds[1:] >= mjds[:-1]))

    # Bit-exact chunk-size invariance across small/medium/full batch_max_obs.
    for max_obs in (17, 257):
        res_chunk = emu.run_scenes(
            ct,
            shuffled_entries,
            region=(0, 0),
            survey_info=survey_info,
            sampler=sampler,
            batched=True,
            batch_max_obs=max_obs,
        )
        assert_scene_results_equal(res_chunk, ref_full, exact=True)

    # Bit-exact batch-composition invariance: 20 scenes run alone in reversed order match embedded results.
    subset_entries = list(reversed(shuffled_entries[:20]))
    res_sub = emu.run_scenes(
        ct, subset_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    by_sid = {r.scene_id: r for r in ref_full}
    assert_scene_results_equal(res_sub, [by_sid[sid] for sid, _ in subset_entries], exact=True)

    # Tight numerical parity against batched=False on the 20-scene subset.
    res_loop = emu.run_scenes(
        ct, subset_entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert_scene_results_equal(res_sub, res_loop, exact=False, rtol=1e-12, atol=1e-12)


def test_newton_climb_batch_blocked_bit_identical(
    make_survey_info: Callable[..., SurveyInfo],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded-memory Newton blocking in _climb_noisy_peak_batch is bit-identical to unblocked."""
    import emulynx.tabular._common as tab_common
    import emulynx.tabular.detection as det_mod

    survey_info = make_survey_info(name="lsst", n_visits=5, seeing=[0.7, 0.8, 0.9, 1.0, 0.75])
    sampler = KeyedSampler(seed=91, survey_name="lsst", obstable=survey_info.obstable)
    n = 17
    obs_idx = np.arange(n, dtype=np.int64) % 5
    ps = np.full(n, 0.2, dtype=np.float64)
    sigma = sampler._lookup_visit_sigma(obs_idx)
    comp_x = np.linspace(-0.4, 0.4, n, dtype=np.float64)
    comp_y = np.linspace(0.3, -0.3, n, dtype=np.float64)
    # Offset (x0, y0) by 0.25*sigma..1.45*sigma to exercise backtracking and shrinking active masks.
    offsets_r = np.linspace(0.25, 1.45, n, dtype=np.float64) * sigma
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
    x0 = comp_x + offsets_r * np.cos(angles)
    y0 = comp_y + offsets_r * np.sin(angles)
    comp_flux = np.geomspace(15.0, 800.0, n, dtype=np.float64)
    sigma_hat = np.full(n, 10.0, dtype=np.float64)
    f0_start = tab_common._eval_k1_flux_batch(x0, y0, comp_x, comp_y, comp_flux, sigma)

    cx_ref, cy_ref = det_mod._climb_noisy_peak_batch(
        x0,
        y0,
        f0_start=f0_start,
        sigma_hat=sigma_hat,
        comp_x=comp_x,
        comp_y=comp_y,
        comp_flux=comp_flux,
        sigma=sigma,
        pixel_scale=ps,
        max_centroid_shift=5.0,
        sampler=sampler,
        obs_idx=obs_idx,
    )
    assert bool(np.any(np.hypot(cx_ref - x0, cy_ref - y0) > 1e-2))
    monkeypatch.setattr(det_mod, "_NEWTON_BATCH_BLOCK_SIZE", 4)
    cx_blk, cy_blk = det_mod._climb_noisy_peak_batch(
        x0,
        y0,
        f0_start=f0_start,
        sigma_hat=sigma_hat,
        comp_x=comp_x,
        comp_y=comp_y,
        comp_flux=comp_flux,
        sigma=sigma,
        pixel_scale=ps,
        max_centroid_shift=5.0,
        sampler=sampler,
        obs_idx=obs_idx,
    )
    np.testing.assert_array_equal(cx_blk, cx_ref)
    np.testing.assert_array_equal(cy_blk, cy_ref)


def test_r2_obstable_none_sampler_visit_metadata_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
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
    assert_scene_results_equal(res_loop, res_single, exact=True)
    assert_scene_results_equal(res_batch, res_single, exact=True)

    cache = _VisitMetaCache(survey_info, sampler)
    _, _, psf_sigma = cache.visit_metadata(np.array([0, 1, 2], dtype=np.int64))
    assert psf_sigma is not None
    np.testing.assert_array_equal(psf_sigma, compute_psf_sigma(survey_info.obstable, [0, 1, 2]))


def test_r2_handoff_unsorted_and_nonmonotonic_visits(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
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
        [SceneStage(), GaussianCandidates(), GaussianDetection(), AssociationStage()],
        stamp_size=51,
    )
    res_a_batch = emu_tab.run_scenes(
        ct_sorted, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    res_a_loop = emu_tab.run_scenes(
        ct_sorted, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert_scene_results_equal(res_a_batch, res_a_loop, exact=False, rtol=1e-12, atol=1e-12)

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
    assert_scene_results_equal(res_b_batch, res_b_loop, exact=True)


def test_batch_workspace_mark_fallback_prunes_products_and_releases_buffers(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """mark_fallback updates active/fallback sets, prunes tabular products, and preserves empty dtypes."""
    survey_info = make_survey_info(name="lsst", n_visits=3)
    sampler = KeyedSampler(seed=13, survey_name="lsst", obstable=survey_info.obstable)
    ct, scene_ids, obs_scene_ids, offsets = _build_chunk_from_specs(
        make_nested_frame,
        obs_dict,
        comp_row,
        [
            (30, 180.01, 0.01, [(0, 60000.0, 100.0, "r"), (1, 60001.0, 120.0, "g")]),
            (10, 180.02, 0.02, [(0, 60000.0, 150.0, "r")]),
            (20, 180.03, 0.03, [(2, 60002.0, 180.0, "r")]),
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
    batch = BatchWorkspace(ctx)
    st = Stage()
    assert batch.fallback_scene_ids == frozenset()
    np.testing.assert_array_equal(batch.active_scene_ids, np.array([30, 10, 20], dtype=np.int64))

    det_df = pd.DataFrame(
        {
            "scene_id": np.array([30, 30, 10, 20], dtype=np.int64),
            "obs_idx": np.array([0, 1, 0, 2], dtype=np.int64),
            "ra": np.array([180.01, 180.01, 180.02, 180.03], dtype=np.float64),
            "tag": pd.Series(
                pa.array(["a", "b", "c", "d"], type=pa.string()), dtype=pd.ArrowDtype(pa.string())
            ),
        }
    )
    obj_df = pd.DataFrame(
        {
            "scene_id": np.array([30, 10, 20], dtype=np.int64),
            "local_object_id": np.array([0, 0, 0], dtype=np.int64),
            "ra": np.array([180.01, 180.02, 180.03], dtype=np.float64),
        }
    )
    with batch._stage_scope(
        1, st, reads=frozenset(), writes=frozenset({"detections", "objects", "candidates"})
    ):
        batch["detections"] = det_df
        batch["objects"] = obj_df
        batch["candidates"] = pd.DataFrame({"x": np.array([1.0, 2.0])})  # no scene_id column -> untouched

    # Empty mark_fallback is a no-op; unknown scene_id raises ValueError.
    batch.mark_fallback(np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="Unknown scene_id"):
        batch.mark_fallback([999])

    # Mark scene 10 fallback: shrinks active_scene_ids in chunk order, prunes rows, preserves stage metadata.
    batch.mark_fallback([10])
    assert batch.fallback_scene_ids == frozenset({10})
    np.testing.assert_array_equal(batch.active_scene_ids, np.array([30, 20], dtype=np.int64))
    assert not batch.active_scene_ids.flags.writeable
    assert batch.last_modified_stage("detections") == 1
    assert batch.last_modified_stage("objects") == 1

    det_after = batch._raw_product("detections")
    obj_after = batch._raw_product("objects")
    np.testing.assert_array_equal(det_after["scene_id"].to_numpy(), np.array([30, 30, 20], dtype=np.int64))
    assert det_after["tag"].tolist() == ["a", "b", "d"]
    assert det_after.index.equals(pd.RangeIndex(3))
    np.testing.assert_array_equal(obj_after["scene_id"].to_numpy(), np.array([30, 20], dtype=np.int64))
    assert len(batch._raw_product("candidates")) == 2

    # Idempotent repeat mark does not alter state.
    batch.mark_fallback([10])
    assert batch.fallback_scene_ids == frozenset({10})

    # Full depletion releases buffers via empty frame while preserving exact columns & dtypes.
    batch.mark_fallback([20, 30])
    assert batch.fallback_scene_ids == frozenset({10, 20, 30})
    assert batch.active_scene_ids.size == 0
    assert not batch.active_scene_ids.flags.writeable
    det_empty = batch._raw_product("detections")
    obj_empty = batch._raw_product("objects")
    assert len(det_empty) == 0 and det_empty.index.equals(pd.RangeIndex(0))
    assert list(det_empty.columns) == list(det_df.columns)
    assert det_empty.dtypes.equals(det_df.dtypes)
    assert len(obj_empty) == 0 and obj_empty.index.equals(pd.RangeIndex(0))
    assert obj_empty.dtypes.equals(obj_df.dtypes)


def test_stateful_suffix_all_or_nothing_and_scene_self_reads(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """All-or-nothing suffix handles scene self-reads, gates partial/multi-block, and materializes tables."""
    survey_info = make_survey_info(name="lsst", n_visits=3, filters=["r", "g", "i"])
    sampler = KeyedSampler(seed=17, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        # Scene 0 (tid 0): 2 bright detections -> creates object 0 with custom coords + links.
        comp_row(
            row_id=0,
            ra=180.01,
            dec=0.01,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=120.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=150.0, band="g"),
            ],
        ),
        # Scene 1 (tid 1): visits present, all below min_snr -> D = 0 scene (empty objects preserved).
        comp_row(
            row_id=1,
            ra=180.02,
            dec=0.02,
            lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=10.0, band="r")],
        ),
        # Scene 2 (tid 2): 1 bright detection -> obj_ra already set, obj_dec NaN (filled from objects).
        comp_row(
            row_id=2,
            ra=180.03,
            dec=-0.03,
            lc=[obs_dict(obs_idx=2, mjd=60002.0, flux=200.0, band="i")],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(100, (0,)), (101, (1,)), (102, (2,))]

    class _BatchedStatefulAssoc(AssociationStage):
        """Toy stateful suffix stage with scene-lifetime self-read on objects + detection_links write."""

        reads: tuple[str, ...] = ("detections", "objects", "detection_links")
        writes: tuple[str | ProductSpec, ...] = ("detections", "objects", "detection_links")

        def __init__(self, log: list[str] | None = None, *, preset_partial_obj_ra: bool = False) -> None:
            self._log = log
            self._preset_partial_obj_ra = preset_partial_obj_ra

        def run(self, work: Workspace) -> None:
            if self._log is not None:
                self._log.append(f"assoc_run:{work.scene.scene_id}")
            objs = work["objects"]
            if objs is None:
                objs = empty_objects_frame()
            det = work["detections"]
            if det is None or len(det) == 0:
                work["objects"] = objs
                if work["detection_links"] is None:
                    work["detection_links"] = pd.DataFrame(
                        {
                            "scene_id": pd.Series([], dtype=np.int64),
                            "history_det_idx": pd.Series([], dtype=np.int64),
                            "local_object_id": pd.Series([], dtype=np.int64),
                        }
                    )
                return
            det_out = det.copy(deep=True)
            det_out["local_object_id"] = pd.Series([0] * len(det_out), dtype=pd.Int64Dtype())
            if self._preset_partial_obj_ra:
                # Preserve non-null obj_ra for scene 102 while leaving obj_dec NaN to test mixed fill.
                det_out["obj_ra"] = np.full(
                    len(det_out), 181.5 if work.scene.scene_id == 102 else np.nan, dtype=np.float64
                )
                det_out["obj_dec"] = np.full(len(det_out), np.nan, dtype=np.float64)
            if len(objs) == 0:
                mjd_v = float(work.visit.mjd) if work.visit is not None else float("nan")
                objs = pd.DataFrame(
                    {
                        "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                        "local_object_id": np.array([0], dtype=np.int64),
                        "ra": np.array([float(det_out["ra"].iloc[0]) + 0.001], dtype=np.float64),
                        "dec": np.array([float(det_out["dec"].iloc[0]) - 0.001], dtype=np.float64),
                        "ra_err": np.array([0.05], dtype=np.float64),
                        "dec_err": np.array([0.05], dtype=np.float64),
                        "n_detections": np.array([1], dtype=np.int64),
                        "first_mjd": np.array([mjd_v], dtype=np.float64),
                        "last_mjd": np.array([mjd_v], dtype=np.float64),
                    }
                )
            else:
                objs = objs.copy(deep=True)
                objs["n_detections"] = objs["n_detections"] + len(det_out)
                if work.visit is not None:
                    objs["last_mjd"] = float(work.visit.mjd)
            work["detections"] = det_out
            work["objects"] = objs
            work["detection_links"] = pd.DataFrame(
                {
                    "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                    "history_det_idx": np.array([0], dtype=np.int64),
                    "local_object_id": np.array([0], dtype=np.int64),
                }
            )

        def run_batch(self, batch: BatchWorkspace) -> None:
            if self._log is not None:
                self._log.append(f"assoc_batch:{batch.active_scene_ids.tolist()}")
            det = batch["detections"]
            assert det is not None
            if len(det) == 0:
                batch["objects"] = empty_objects_frame()
                batch["detection_links"] = pd.DataFrame(
                    {
                        "scene_id": pd.Series([], dtype=np.int64),
                        "history_det_idx": pd.Series([], dtype=np.int64),
                        "local_object_id": pd.Series([], dtype=np.int64),
                    }
                )
                return
            sids = det["scene_id"].to_numpy(dtype=np.int64)
            ctx = batch.context
            mjds = ctx._obs_mjd_col[
                ctx._require_present_obs_positions(sids, det["obs_idx"].to_numpy(dtype=np.int64))
            ]
            det_out = det.copy(deep=True)
            det_out["local_object_id"] = pd.Series(
                np.zeros(len(det_out), dtype=np.int64), dtype=pd.Int64Dtype()
            )
            if self._preset_partial_obj_ra:
                det_out["obj_ra"] = np.where(sids == 102, 181.5, np.nan)
                det_out["obj_dec"] = np.full(len(det_out), np.nan, dtype=np.float64)
            uniq_sids, first_pos, counts = np.unique(sids, return_index=True, return_counts=True)
            # Keep chunk encounter order for objects.
            order_enc = np.argsort(first_pos)
            uniq_sids, first_pos, counts = uniq_sids[order_enc], first_pos[order_enc], counts[order_enc]
            last_pos = first_pos + counts - 1
            objs = pd.DataFrame(
                {
                    "scene_id": uniq_sids,
                    "local_object_id": np.zeros(uniq_sids.size, dtype=np.int64),
                    "ra": det_out["ra"].to_numpy(dtype=np.float64)[first_pos] + 0.001,
                    "dec": det_out["dec"].to_numpy(dtype=np.float64)[first_pos] - 0.001,
                    "ra_err": np.full(uniq_sids.size, 0.05, dtype=np.float64),
                    "dec_err": np.full(uniq_sids.size, 0.05, dtype=np.float64),
                    "n_detections": counts.astype(np.int64),
                    "first_mjd": mjds[first_pos],
                    "last_mjd": mjds[last_pos],
                }
            )
            links = pd.DataFrame(
                {
                    "scene_id": uniq_sids,
                    "history_det_idx": np.zeros(uniq_sids.size, dtype=np.int64),
                    "local_object_id": np.zeros(uniq_sids.size, dtype=np.int64),
                }
            )
            batch["detections"] = det_out
            batch["objects"] = objs
            batch["detection_links"] = links

    # (a) & (d): Single-block pipeline with scene self-reads batches fully and materializes objects/links.
    log_a: list[str] = []
    emu_a = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(log=log_a),
            _ToyBatchedDetection(log=log_a),
            _BatchedStatefulAssoc(log=log_a, preset_partial_obj_ra=True),
        ],
        stamp_size=51,
    )
    res_a_batch = emu_a.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    log_a_batch = list(log_a)
    res_a_loop = emu_a.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert any(ev.startswith("assoc_batch:") for ev in log_a_batch)
    assert not any(ev.startswith("assoc_run:") for ev in log_a_batch)
    assert_scene_results_equal(res_a_batch, res_a_loop, exact=True)
    # Scene 100: obj_ra/obj_dec filled from objects.(ra, dec).
    np.testing.assert_allclose(res_a_batch[0].history.detections["obj_ra"].to_numpy(), 180.011)
    np.testing.assert_allclose(res_a_batch[0].history.detections["obj_dec"].to_numpy(), 0.009)
    # Scene 101 (D=0 with >=1 visit): empty objects frame preserved (not None).
    assert res_a_batch[1].objects is not None and len(res_a_batch[1].objects) == 0
    # Scene 102: pre-existing non-null obj_ra=181.5 preserved while NaN obj_dec filled from objects.dec.
    assert float(res_a_batch[2].history.detections["obj_ra"].iloc[0]) == 181.5
    np.testing.assert_allclose(float(res_a_batch[2].history.detections["obj_dec"].iloc[0]), -0.031)
    # detection_links materialized for detected scenes.
    assert res_a_batch[0].detection_links is not None and len(res_a_batch[0].detection_links) == 1

    # (b) Adding a loop-only trailing stage (base ObjectUpdateStage) forces p_batch_end = p_stateless.
    log_b: list[str] = []
    emu_b = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(log=log_b),
            _ToyBatchedDetection(log=log_b),
            _BatchedStatefulAssoc(log=log_b),
            ObjectUpdateStage(),
        ],
        stamp_size=51,
    )
    res_b_batch = emu_b.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    log_b_batch = list(log_b)
    res_b_loop = emu_b.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert any(ev.startswith("cand_batch:") for ev in log_b_batch)
    assert not any(ev.startswith("assoc_batch:") for ev in log_b_batch)
    assert any(ev.startswith("assoc_run:") for ev in log_b_batch)
    assert_scene_results_equal(res_b_batch, res_b_loop, exact=True)

    # (c) Multi-block pipeline (scene stage after visit block) never runs stateful suffix.
    log_c: list[str] = []
    emu_c = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(log=log_c),
            _ToyBatchedDetection(log=log_c),
            _BatchedStatefulAssoc(log=log_c),
            PSFStage(),
        ],
        stamp_size=51,
    )
    res_c_batch = emu_c.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    log_c_batch = list(log_c)
    res_c_loop = emu_c.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert any(ev.startswith("cand_batch:") for ev in log_c_batch)
    assert not any(ev.startswith("assoc_batch:") for ev in log_c_batch)
    assert any(ev.startswith("assoc_run:") for ev in log_c_batch)
    assert_scene_results_equal(res_c_batch, res_c_loop, exact=True)


@pytest.mark.parametrize("cow", [False, "warn", True])
@pytest.mark.parametrize("fallback_phase", ["run_batch", "validate_batch"])
def test_stateful_suffix_validate_batch_readonly_scope_and_cow0_snapshot_isolation(
    cow: bool | str,
    fallback_phase: str,
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """In-place mutation under CoW=0/warn/1 keeps fallback snapshot safe; validate_batch is read-only."""
    survey_info = make_survey_info(name="lsst", n_visits=2, filters=["r", "g"])
    sampler = KeyedSampler(seed=23, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=0,
            ra=180.01,
            dec=0.01,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=120.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=140.0, band="g"),
            ],
        ),
        comp_row(
            row_id=1,
            ra=180.02,
            dec=-0.02,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=160.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=180.0, band="g"),
            ],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(10, (0,)), (20, (1,))]
    log: list[str] = []
    scope_checks: list[str] = []

    class _MutatingStatefulStage(AssociationStage):
        reads: tuple[str, ...] = ("detections", "objects")
        writes: tuple[str | ProductSpec, ...] = ("detections", "objects")

        def run(self, work: Workspace) -> None:
            log.append(f"stateful_run:{work.scene.scene_id}")
            det = work["detections"]
            objs = work["objects"]
            if objs is None:
                objs = empty_objects_frame()
            if det is None or len(det) == 0:
                work["objects"] = objs
                return
            det_out = det.copy(deep=True)
            det_out["local_object_id"] = pd.Series(
                np.zeros(len(det_out), dtype=np.int64), dtype=pd.Int64Dtype()
            )
            if len(objs) == 0:
                objs = pd.DataFrame(
                    {
                        "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                        "local_object_id": np.array([0], dtype=np.int64),
                        "ra": np.array([float(det_out["ra"].iloc[0])], dtype=np.float64),
                        "dec": np.array([float(det_out["dec"].iloc[0])], dtype=np.float64),
                        "ra_err": np.array([np.nan], dtype=np.float64),
                        "dec_err": np.array([np.nan], dtype=np.float64),
                        "n_detections": np.array([1], dtype=np.int64),
                        "first_mjd": np.array([float(work.visit.mjd)], dtype=np.float64),  # type: ignore[union-attr]
                        "last_mjd": np.array([float(work.visit.mjd)], dtype=np.float64),  # type: ignore[union-attr]
                    }
                )
            else:
                objs = objs.copy(deep=True)
                objs["n_detections"] = objs["n_detections"] + len(det_out)
                objs["last_mjd"] = float(work.visit.mjd)  # type: ignore[union-attr]
            work["detections"] = det_out
            work["objects"] = objs

        def run_batch(self, batch: BatchWorkspace) -> None:
            log.append(f"stateful_batch:{batch.active_scene_ids.tolist()}")
            det = batch["detections"]
            assert det is not None
            # Deliberately mutate live detections DataFrame in place (Review Focus #3 under CoW=0)!
            orig_ra = det["ra"].to_numpy(dtype=np.float64).copy()
            det.loc[det["scene_id"] == 20, "ra"] = -999.0
            det_out = det.copy(deep=True)
            det_out["local_object_id"] = pd.Series(
                np.zeros(len(det_out), dtype=np.int64), dtype=pd.Int64Dtype()
            )
            # Keep scene 10 ra intact while scene 20 stays corrupted in batch to test snapshot isolation.
            sids = det_out["scene_id"].to_numpy(dtype=np.int64)
            ctx = batch.context
            mjds = ctx._obs_mjd_col[
                ctx._require_present_obs_positions(sids, det_out["obs_idx"].to_numpy(dtype=np.int64))
            ]
            uniq_sids, first_pos, counts = np.unique(sids, return_index=True, return_counts=True)
            objs = pd.DataFrame(
                {
                    "scene_id": uniq_sids,
                    "local_object_id": np.zeros(uniq_sids.size, dtype=np.int64),
                    "ra": orig_ra[first_pos],
                    "dec": det_out["dec"].to_numpy(dtype=np.float64)[first_pos],
                    "ra_err": np.full(uniq_sids.size, np.nan, dtype=np.float64),
                    "dec_err": np.full(uniq_sids.size, np.nan, dtype=np.float64),
                    "n_detections": counts.astype(np.int64),
                    "first_mjd": mjds[first_pos],
                    "last_mjd": mjds[first_pos + counts - 1],
                }
            )
            batch["detections"] = det_out
            batch["objects"] = objs
            if fallback_phase == "run_batch":
                batch.mark_fallback([20])

        def validate_batch(self, batch: BatchWorkspace) -> None:
            log.append(f"validate_batch:{batch.active_scene_ids.tolist()}")
            # Verify read-only scope: undeclared read and any write must raise WorkspaceAccessError.
            with pytest.raises(WorkspaceAccessError):
                _ = batch["candidates"]
            with pytest.raises(WorkspaceAccessError):
                batch["objects"] = empty_objects_frame()
            scope_checks.append("checked")
            if fallback_phase == "validate_batch":
                batch.mark_fallback([20])

    emu = PipelineEmulator(
        [
            SceneStage(),
            _ToyBatchedCandidates(log=log),
            _ToyBatchedDetection(log=log),
            _MutatingStatefulStage(),
        ],
        stamp_size=51,
    )
    with pd.option_context("mode.copy_on_write", cow):
        res_batch = emu.run_scenes(
            ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
        )
        log_batch = list(log)
        res_loop = emu.run_scenes(
            ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
        )

    assert scope_checks == ["checked"]
    # Upstream stateless stages ran ONLY in batch, NEVER re-executed for fallback scene 20.
    assert any(ev.startswith("cand_batch:") for ev in log_batch)
    assert not any(ev.startswith("cand_run:") for ev in log_batch)
    assert not any(ev.startswith("det_run:") for ev in log_batch)
    # Stateful loop ran ONLY for fallback scene 20 (NOT for fast-path scene 10).
    assert "stateful_run:20" in log_batch
    assert "stateful_run:10" not in log_batch
    # Scene 20 resumed from uncorrupted post-stateless snapshot (ra == 180.02, NOT -999.0)!
    np.testing.assert_allclose(res_batch[1].history.detections["ra"].to_numpy(), 180.02)
    assert_scene_results_equal(res_batch, res_loop, exact=True)
