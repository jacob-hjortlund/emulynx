"""Batched-vs-loop parity, fallback, accuracy, and invariance tests for LSST stateful stages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.batch import BatchContext, BatchWorkspace
from emulynx.components import build_component_table
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler
from emulynx.stages import AssociationStage, DetectionStage, ObjectUpdateStage, SceneStage, Stage
from emulynx.surveys.lsst import (
    BipartiteAssociation,
    NearestNeighbourAssociation,
    ReliabilityStep,
)
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianMeasurement
from emulynx.vetting import DetectionDraws, VettingModel, VettingStage
from emulynx.workspace import Workspace, empty_detections_frame


def _det_row(
    sid: int,
    obs: int,
    ra: float,
    dec: float,
    *,
    ra_err: float = 0.05,
    dec_err: float = 0.05,
    flux: float = 300.0,
    fluxerr: float = 10.0,
) -> dict[str, Any]:
    """Build one synthetic canonical detection row dict for LSST batch fallback tests."""
    return {
        "scene_id": sid,
        "obs_idx": obs,
        "ra": ra,
        "dec": dec,
        "ra_err": ra_err,
        "dec_err": dec_err,
        "flux": flux,
        "fluxerr": fluxerr,
        "snr": 30.0,
        "ap_flux": flux,
        "ap_fluxerr": fluxerr,
        "ixx": 0.1,
        "iyy": 0.1,
        "ixy": 0.0,
        "ixx_psf": 0.1,
        "iyy_psf": 0.1,
        "ixy_psf": 0.0,
        "local_object_id": pd.NA,
    }


class _ObsIdxScoreModel(VettingModel):
    """Test-only batchable VettingModel assigning deterministic scores by ``obs_idx`` or ``flux``."""

    output_dtype = np.float64

    def __init__(self, scores_by_obs: dict[int, float]) -> None:
        self._scores = dict(scores_by_obs)

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> np.ndarray:
        obs = draws._obs_idx
        if isinstance(obs, int):
            return np.full(len(features), self._scores.get(obs, 1.0), dtype=np.float64)
        return np.array([self._scores.get(int(o), 1.0) for o in obs.tolist()], dtype=np.float64)

    def evaluate_batch(self, features: pd.DataFrame, draws: DetectionDraws) -> np.ndarray:
        return self.evaluate(features, draws)


class _SyntheticDetectionsStage(DetectionStage):
    """Test-only batchable DetectionStage emitting caller-supplied per-(scene_id, obs_idx) rows."""

    reads: tuple[str, ...] = ("components",)

    def __init__(self, rows_df: pd.DataFrame) -> None:
        self._rows_df = rows_df.reset_index(drop=True)

    def run(self, work: Workspace) -> None:
        visit = work.visit
        assert visit is not None
        sub = self._rows_df.loc[
            (self._rows_df["scene_id"] == work.scene.scene_id) & (self._rows_df["obs_idx"] == visit.obs_idx)
        ].reset_index(drop=True)
        work["detections"] = sub if len(sub) > 0 else empty_detections_frame()

    def run_batch(self, batch: BatchWorkspace) -> None:
        sids = set(batch.active_scene_ids.tolist())
        sub = self._rows_df.loc[self._rows_df["scene_id"].isin(sids)].reset_index(drop=True)
        batch["detections"] = sub if len(sub) > 0 else empty_detections_frame()


@pytest.mark.parametrize("assoc_cls", [NearestNeighbourAssociation, BipartiteAssociation])
def test_association_batch_leading_score_trim_and_stationary_parity(
    assoc_cls: type[NearestNeighbourAssociation | BipartiteAssociation],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """Association run_batch trims leading low-score rows, handles D=0/1/N, and matches batched=False."""
    survey_info = make_survey_info(name="lsst", n_visits=4, filters=["r", "g", "i", "z"], noise_err=10.0)
    sampler = KeyedSampler(seed=31, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        # Scene 0: leading low-score visit 0 (0.2 < 0.5), visit 1 passes (0.8), visit 2 low (0.2) matches!
        comp_row(
            row_id=0,
            ra=180.01,
            dec=0.01,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=320.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=340.0, band="i"),
            ],
        ),
        # Scene 1: all visits fail new_object_min_score -> D=0 after association (empty objects preserved).
        comp_row(
            row_id=1,
            ra=180.02,
            dec=0.02,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=310.0, band="i"),
            ],
        ),
        # Scene 2: single qualifying detection (D=1).
        comp_row(
            row_id=2,
            ra=180.03,
            dec=-0.02,
            lc=[obs_dict(obs_idx=1, mjd=60001.0, flux=350.0, band="g")],
        ),
        # Scene 3: 3 qualifying detections (D=3, stationary object coords).
        comp_row(
            row_id=3,
            ra=180.04,
            dec=0.03,
            lc=[
                obs_dict(obs_idx=1, mjd=60001.0, flux=400.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=420.0, band="i"),
                obs_dict(obs_idx=3, mjd=60003.0, flux=450.0, band="z"),
            ],
        ),
        # Scene 4: 0 detections (too faint) -> D=0.
        comp_row(
            row_id=4,
            ra=180.05,
            dec=0.04,
            lc=[obs_dict(obs_idx=1, mjd=60001.0, flux=1.0, band="g")],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(10 + i, (i,)) for i in range(len(rows))]

    counts: dict[str, int] = {}
    score_model = _ObsIdxScoreModel({0: 0.2, 1: 0.8, 2: 0.2, 3: 0.9})
    emu = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage([ReliabilityStep(score_model, min_score=0.1)]),
            make_counting_stage(assoc_cls, counts, "assoc", radius=1.0, new_object_min_score=0.5),
        ],
        stamp_size=51,
    )

    res_batch = emu.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    batch_counts = dict(counts)
    res_loop = emu.run_scenes(
        ct, entries, region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )

    assert batch_counts.get("assoc_batch", 0) == 1
    assert batch_counts.get("assoc_run", 0) == 0
    assert_scene_results_equal(res_batch, res_loop, exact=False, rtol=1e-12, atol=1e-12)
    # Scene 0 dropped obs 0 and kept obs 1 (spawn) + obs 2 (matched despite score 0.2).
    assert res_batch[0].history.detections["obs_idx"].tolist() == [1, 2]
    assert res_batch[0].objects is not None and len(res_batch[0].objects) == 1
    # obj_ra / obj_dec filled from initial stationary object coords.
    np.testing.assert_allclose(
        res_batch[0].history.detections["obj_ra"].to_numpy(),
        float(res_batch[0].objects["ra"].iloc[0]),
    )
    # Scenes 1 & 4 (D=0 with >=1 visit) preserve empty objects DataFrame.
    assert res_batch[1].objects is not None and len(res_batch[1].objects) == 0
    assert res_batch[4].objects is not None and len(res_batch[4].objects) == 0


def test_association_fallback_conditions_1_2_4_8(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """Association fallback conditions 1, 2, 4 (radius/knife-edge/non-finite), and 8 match batched=False."""
    survey_info = make_survey_info(name="lsst", n_visits=3, filters=["r", "g", "i"], noise_err=10.0)
    sampler = KeyedSampler(seed=37, survey_name="lsst", obstable=survey_info.obstable)
    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.05 * s,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=320.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=340.0, band="i"),
            ],
        )
        for s in range(5)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(s, (s,)) for s in range(5)]

    # --- Condition 1: single-block pipeline with preceding objects writer (two Association stages) ---
    c1: dict[str, int] = {}
    emu_c1 = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            make_counting_stage(BipartiteAssociation, c1, "a1", radius=1.0),
            make_counting_stage(NearestNeighbourAssociation, c1, "a2", radius=1.0),
        ],
        stamp_size=51,
    )
    res_c1_b = emu_c1.run_scenes(
        ct, entries[:2], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    c1_snap = dict(c1)
    res_c1_l = emu_c1.run_scenes(
        ct, entries[:2], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert c1_snap.get("a2_batch", 0) == 1 and c1_snap.get("a2_run", 0) > 0
    assert_scene_results_equal(res_c1_b, res_c1_l, exact=False, rtol=1e-12, atol=1e-12)

    # --- Condition 2: duplicate detections in one (scene_id, obs_idx) and out-of-order rows ---
    syn_c2 = pd.DataFrame(
        [
            # Scene 0: clean fast-path scene.
            _det_row(0, 0, 180.0, 0.0),
            _det_row(0, 1, 180.0, 0.0),
            # Scene 1: duplicate (scene_id=1, obs_idx=0).
            _det_row(1, 0, 180.05, 0.0),
            _det_row(1, 0, 180.05 + 2.0 / 3600.0, 0.0),
            _det_row(1, 1, 180.05, 0.0),
            # Scene 2: out-of-order obs_idx [1, 0] in batch.
            _det_row(2, 1, 180.10, 0.0),
            _det_row(2, 0, 180.10, 0.0),
        ]
    )
    syn_c2["local_object_id"] = syn_c2["local_object_id"].astype(pd.Int64Dtype())
    c2: dict[str, int] = {}
    emu_c2 = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_c2),
            make_counting_stage(BipartiteAssociation, c2, "a", radius=1.0),
        ],
        stamp_size=51,
    )
    res_c2_b = emu_c2.run_scenes(
        ct, entries[:3], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    c2_snap = dict(c2)
    res_c2_l = emu_c2.run_scenes(
        ct, entries[:3], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert c2_snap.get("a_batch", 0) == 1
    # Only scenes 1 & 2 (3 visits each = 6 calls) fell back; scene 0 stayed on fast path!
    assert c2_snap.get("a_run", 0) == 6
    assert_scene_results_equal(res_c2_b, res_c2_l, exact=True)

    # --- Condition 4: radius jump, knife-edge (radius - 1e-7), and non-finite / |dec| > 90 prior coords ---
    syn_c4 = pd.DataFrame(
        [
            # Scene 0: clean within radius (0.1" < 1.0").
            _det_row(0, 0, 180.0, 0.0),
            _det_row(0, 1, 180.0 + 0.1 / 3600.0, 0.0),
            # Scene 1: jump > radius (2.0" > 1.0") -> creates 2 objects in loop!
            _det_row(1, 0, 180.05, 0.0),
            _det_row(1, 1, 180.05 + 2.0 / 3600.0, 0.0),
            # Scene 2: knife-edge sep = radius - 1e-7 arcsec -> triggers tol fallback!
            _det_row(2, 0, 180.10, 0.0),
            _det_row(2, 1, 180.10 + (1.0 - 1e-7) / 3600.0, 0.0),
            # Scene 3: gets invalid prior obj_dec=95.0 injected in batch -> fallback (NOT ValueError!).
            _det_row(3, 0, 180.15, 0.0),
            _det_row(3, 1, 180.15, 0.0),
        ]
    )
    syn_c4["local_object_id"] = syn_c4["local_object_id"].astype(pd.Int64Dtype())

    class _InjectInvalidObjCoord(ObjectUpdateStage):
        writes = ("detections", "objects")

        def run(self, work: Workspace) -> None:
            work["objects"] = work["objects"]

        def run_batch(self, batch: BatchWorkspace) -> None:
            det = batch["detections"].copy(deep=True)
            objs = batch["objects"].copy(deep=True)
            ra_by_sid = dict(zip(objs["scene_id"].tolist(), objs["ra"].tolist(), strict=True))
            dec_by_sid = dict(zip(objs["scene_id"].tolist(), objs["dec"].tolist(), strict=True))
            det["obj_ra"] = np.array([ra_by_sid[int(s)] for s in det["scene_id"].tolist()], dtype=np.float64)
            det["obj_dec"] = np.array(
                [dec_by_sid[int(s)] for s in det["scene_id"].tolist()], dtype=np.float64
            )
            # Inject |prev_dec| > 90 on scene 3 detection 0 so finite_prev mask runs BEFORE separation.
            det.loc[(det["scene_id"] == 3) & (det["obs_idx"] == 0), "obj_dec"] = 95.0
            batch["detections"] = det
            batch["objects"] = objs

    c4: dict[str, int] = {}
    emu_c4 = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_c4),
            make_counting_stage(BipartiteAssociation, c4, "a", radius=1.0),
            _InjectInvalidObjCoord(),
        ],
        stamp_size=51,
    )
    res_c4_b = emu_c4.run_scenes(
        ct, entries[:4], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    c4_snap = dict(c4)
    res_c4_l = emu_c4.run_scenes(
        ct, entries[:4], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert c4_snap.get("a_batch", 0) == 1
    # Scenes 1, 2, 3 fell back (3 visits each = 9 calls); scene 0 stayed on fast path!
    assert c4_snap.get("a_run", 0) == 9
    assert res_c4_b[1].objects is not None and len(res_c4_b[1].objects) == 2
    assert res_c4_b[2].objects is not None and len(res_c4_b[2].objects) == 1
    assert_scene_results_equal(res_c4_b, res_c4_l, exact=True, check_column_order=False)

    # --- Condition 8: opaque custom ObjectUpdate moving on visit 1 and returning to origin on visit 2 ---
    syn_c8 = pd.DataFrame(
        [
            _det_row(0, 0, 180.0, 0.0),
            _det_row(0, 1, 180.0, 0.0),
            _det_row(0, 2, 180.0, 0.0),
        ]
    )
    syn_c8["local_object_id"] = syn_c8["local_object_id"].astype(pd.Int64Dtype())

    class _OpaqueReturnToOriginUpdate(ObjectUpdateStage):
        """Moves object 5 arcsec away on visit 0 and returns to origin on visit 2 without writing obj_ra."""

        def run(self, work: Workspace) -> None:
            super().run(work)
            objs = work["objects"]
            if objs is None or len(objs) == 0 or work.visit is None:
                return
            objs = objs.copy(deep=True)
            if work.visit.obs_idx == 0:
                objs.loc[0, "ra"] = 180.0 + 5.0 / 3600.0
            elif work.visit.obs_idx == 2:
                objs.loc[0, "ra"] = 180.0
            work["objects"] = objs

        def run_batch(self, batch: BatchWorkspace) -> None:
            # Writes final objects back at origin WITHOUT writing obj_ra/obj_dec on detections.
            batch["objects"] = batch["objects"].copy(deep=True)

    c8: dict[str, int] = {}
    emu_c8 = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_c8),
            make_counting_stage(NearestNeighbourAssociation, c8, "a", radius=1.0),
            _OpaqueReturnToOriginUpdate(),
        ],
        stamp_size=51,
    )
    res_c8_b = emu_c8.run_scenes(
        ct, entries[:1], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    c8_snap = dict(c8)
    res_c8_l = emu_c8.run_scenes(
        ct, entries[:1], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert c8_snap.get("a_batch", 0) == 1 and c8_snap.get("a_run", 0) == 3
    assert res_c8_b[0].objects is not None and len(res_c8_b[0].objects) == 2
    assert_scene_results_equal(res_c8_b, res_c8_l, exact=True)

    # --- Condition 8b: in-place batch["objects"] mutation (without reassigning) ---
    class _InPlaceReturnToOriginUpdate(ObjectUpdateStage):
        """Mutates batch['objects'] in place without reassigning the workspace key."""

        def run(self, work: Workspace) -> None:
            super().run(work)
            objs = work["objects"]
            if objs is None or len(objs) == 0 or work.visit is None:
                return
            objs = objs.copy(deep=True)
            if work.visit.obs_idx == 0:
                objs.loc[0, "ra"] = 180.0 + 5.0 / 3600.0
            elif work.visit.obs_idx == 2:
                objs.loc[0, "ra"] = 180.0
            work["objects"] = objs

        def run_batch(self, batch: BatchWorkspace) -> None:
            objs = batch["objects"]
            assert objs is not None
            objs.loc[:, "ra"] = 180.0

    c8_ip: dict[str, int] = {}
    emu_c8_ip = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_c8),
            make_counting_stage(NearestNeighbourAssociation, c8_ip, "a", radius=1.0),
            _InPlaceReturnToOriginUpdate(),
        ],
        stamp_size=51,
    )
    res_c8ip_b = emu_c8_ip.run_scenes(
        ct, entries[:1], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    c8ip_snap = dict(c8_ip)
    res_c8ip_l = emu_c8_ip.run_scenes(
        ct, entries[:1], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert c8ip_snap.get("a_batch", 0) == 1 and c8ip_snap.get("a_run", 0) == 3
    assert res_c8ip_b[0].objects is not None and len(res_c8ip_b[0].objects) == 2
    assert_scene_results_equal(res_c8ip_b, res_c8ip_l, exact=True)


def test_association_mro_subclass_safety(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Subclasses overriding association hooks without overriding run_batch return can_run_batch == False."""
    survey_info = make_survey_info(name="lsst", n_visits=1)
    sampler = KeyedSampler(seed=41, survey_name="lsst", obstable=survey_info.obstable)
    ct = build_component_table(
        {"SNIa": make_nested_frame([comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0)])])},
        survey_idx=0,
    )
    ctx = BatchContext(
        components=ct,
        scene_ids=np.array([0], dtype=np.int64),
        obs_scene_ids=np.array([0], dtype=np.int64),
        scene_obs_offsets=np.array([0, 1], dtype=np.int64),
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        region=(0, 0),
    )

    assert NearestNeighbourAssociation().can_run_batch(ctx) is True
    assert BipartiteAssociation().can_run_batch(ctx) is True
    assert AssociationStage().can_run_batch(ctx) is False

    class _OverrideMatchPairs(BipartiteAssociation):
        def _match_pairs(self, *args: Any, **kwargs: Any) -> np.ndarray:
            return super()._match_pairs(*args, **kwargs)

    class _OverrideMatchAgainst(BipartiteAssociation):
        def _match_against_objects(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
            return super()._match_against_objects(*args, **kwargs)

    class _OverrideAssign(BipartiteAssociation):
        def _assign_and_filter_outputs(self, *args: Any, **kwargs: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
            return super()._assign_and_filter_outputs(*args, **kwargs)

    class _OverrideRun(NearestNeighbourAssociation):
        def run(self, work: Workspace) -> None:
            super().run(work)

    class _OverrideBoth(BipartiteAssociation):
        def _match_pairs(self, *args: Any, **kwargs: Any) -> np.ndarray:
            return super()._match_pairs(*args, **kwargs)

        def run_batch(self, batch: BatchWorkspace) -> None:
            super().run_batch(batch)

    assert _OverrideMatchPairs().can_run_batch(ctx) is False
    assert _OverrideMatchAgainst().can_run_batch(ctx) is False
    assert _OverrideAssign().can_run_batch(ctx) is False
    assert _OverrideRun().can_run_batch(ctx) is False
    assert _OverrideBoth().can_run_batch(ctx) is True
