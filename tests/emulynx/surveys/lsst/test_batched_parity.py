"""Batched-vs-loop parity, fallback, accuracy, and invariance tests for LSST stateful stages."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedDtype, NestedFrame

from emulynx.batch import BatchContext, BatchWorkspace
from emulynx.components import ComponentTable, build_component_table
from emulynx.emulate import emulate_products
from emulynx.hats_io import angular_separation_arcsec
from emulynx.pipeline_emulator import PipelineEmulator, SceneExecutionResult
from emulynx.sampler import KeyedSampler, tangent_to_sky
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import assemble_region_output
from emulynx.stages import AssociationStage, DetectionStage, ObjectUpdateStage, SceneStage, Stage
from emulynx.surveys.lsst import (
    BipartiteAssociation,
    Extendedness,
    ForcedSelection,
    LSSTAlertEmulator,
    NearestNeighbourAssociation,
    ObjectUpdate,
    ReliabilityStep,
    expand_object_state,
)
from emulynx.surveys.lsst.object_update import _compute_mean_position
from emulynx.surveys.lsst.summaries import BAND_FLUX_METRICS, _compute_band_summary
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianForced, GaussianMeasurement
from emulynx.vetting import ConstantVettingModel, DetectionDraws, VettingModel, VettingStage, VettingStep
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


def _assemble_catalog(
    results: Sequence[SceneExecutionResult], emu: PipelineEmulator, info: SurveyInfo
) -> NestedFrame:
    """Assemble region output for ``results`` using ``emu``'s schema and ``info``'s obstable."""
    catalog, _ = assemble_region_output(
        results,
        region=(0, 0),
        obstable=info.obstable,
        declared_columns=emu.declared_columns,
        stamp_size=emu.stamp_size,
        n_stages=len(emu.stages),
    )
    return catalog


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

    # --- Condition 8b: in-place batch["objects"] mutation (without reassigning) + ForcedSelection ---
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
            make_counting_stage(ForcedSelection, c8_ip, "fs", history_threshold=2),
            GaussianForced(),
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
    assert c8ip_snap.get("fs_run", 0) == 3
    assert res_c8ip_b[0].objects is not None and len(res_c8ip_b[0].objects) == 2
    assert_scene_results_equal(res_c8ip_b, res_c8ip_l, exact=True)

    # --- Condition 8c: post-ObjectUpdate stage mutating objects leaves stale obj_ra/obj_dec ---
    class _PostUpdateObjectShifter(ObjectUpdateStage):
        """Shifts object 5 arcsec after ObjectUpdate on visit 0 and restores on visit 2."""

        def run(self, work: Workspace) -> None:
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

    c8_stale: dict[str, int] = {}
    emu_c8_stale = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_c8),
            make_counting_stage(BipartiteAssociation, c8_stale, "a", radius=1.0),
            ObjectUpdate(),
            _PostUpdateObjectShifter(),
            make_counting_stage(ForcedSelection, c8_stale, "fs", history_threshold=2),
            GaussianForced(),
        ],
        stamp_size=51,
    )
    res_c8st_b = emu_c8_stale.run_scenes(
        ct, entries[:1], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=True
    )
    c8st_snap = dict(c8_stale)
    res_c8st_l = emu_c8_stale.run_scenes(
        ct, entries[:1], region=(0, 0), survey_info=survey_info, sampler=sampler, batched=False
    )
    assert c8st_snap.get("a_batch", 0) == 1 and c8st_snap.get("a_run", 0) == 3
    assert c8st_snap.get("fs_run", 0) == 3
    assert res_c8st_b[0].objects is not None and len(res_c8st_b[0].objects) == 2
    assert_scene_results_equal(res_c8st_b, res_c8st_l, exact=True)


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


def test_bucketed_2d_summaries_and_rotating_frame_astrometry_accuracy(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """Bucketed 2D band summaries and rotating-frame astrometry achieve target precision and bit-identity."""
    from emulynx.surveys.lsst.object_update import _compute_positions_bucketed
    from emulynx.surveys.lsst.summaries import _compute_band_summaries_bucketed

    # --- Part 1: _compute_band_summaries_bucketed accuracy & bit-exact reordering invariance ---
    rng = np.random.default_rng(108)
    bands = ("g", "r", "i")
    # Scene 0: 1,000-visit nearly-constant flux [10.0, 1000.4 + tiny noise, ...] in band "r" + 1 det in "g".
    n_long = 1000
    long_flux = np.empty(n_long, dtype=np.float64)
    long_flux[0] = 10.0
    long_flux[1:] = 1000.4 + rng.normal(0.0, 1e-2, size=n_long - 1)
    long_err = np.full(n_long, 5.0, dtype=np.float64)
    long_mjd = 60000.0 + np.linspace(0.0, 100.0, n_long)
    # Scene 1: equal-MJD visits + mixed multi-band detections.
    s1_flux = np.array([100.0, 140.0, 80.0, 220.0, 180.0], dtype=np.float64)
    s1_err = np.array([10.0, 8.0, 12.0, 6.0, 9.0], dtype=np.float64)
    s1_mjd = np.array([60000.0, 60000.0, 60001.0, 60002.0, 60002.0], dtype=np.float64)
    s1_bidx = np.array([1, 1, 0, 1, 2], dtype=np.int64)
    # Scene 2: single detection (D=1).
    s2_flux = np.array([42.5], dtype=np.float64)
    s2_err = np.array([3.2], dtype=np.float64)
    s2_mjd = np.array([60010.0], dtype=np.float64)
    s2_bidx = np.array([2], dtype=np.int64)

    obj_pos = np.concatenate(
        [
            np.zeros(n_long + 1, dtype=np.int64),
            np.ones(s1_flux.size, dtype=np.int64),
            np.full(1, 2, dtype=np.int64),
        ]
    )
    band_idx = np.concatenate(
        [np.array([0], dtype=np.int64), np.ones(n_long, dtype=np.int64), s1_bidx, s2_bidx]
    )
    flux = np.concatenate([np.array([50.0]), long_flux, s1_flux, s2_flux])
    fluxerr = np.concatenate([np.array([4.0]), long_err, s1_err, s2_err])
    mjd = np.concatenate([np.array([59999.0]), long_mjd, s1_mjd, s2_mjd])

    det_fl, det_nd, obj_fl, obj_nd = _compute_band_summaries_bucketed(
        obj_pos, band_idx, flux, fluxerr, mjd, n_obj=3, n_bands=len(bands)
    )
    # Compare every prefix of scene 1 and final summaries of scene 0/1/2 against scalar oracle.
    for oid_i in range(3):
        for b_i in range(len(bands)):
            mask = (obj_pos == oid_i) & (band_idx == b_i)
            idx_rows = np.flatnonzero(mask)
            ref_fin = _compute_band_summary(flux[idx_rows], fluxerr[idx_rows], mjd[idx_rows])
            assert int(obj_nd[oid_i, b_i]) == ref_fin[2]
            for f_i, s_i in enumerate((0, 1, 3, 4, 5, 6, 7)):
                exp_v = ref_fin[s_i]
                got_v = float(obj_fl[oid_i, b_i, f_i])
                if np.isnan(exp_v):
                    assert np.isnan(got_v), (
                        f"Expected NaN for obj {oid_i} band {b_i} metric {BAND_FLUX_METRICS[s_i]}"
                    )
                else:
                    np.testing.assert_allclose(got_v, exp_v, rtol=1e-8, atol=1e-11)
            if oid_i == 1:
                for k_i in range(idx_rows.size):
                    sub = idx_rows[: k_i + 1]
                    ref_k = _compute_band_summary(flux[sub], fluxerr[sub], mjd[sub])
                    row_k = int(idx_rows[k_i])
                    assert int(det_nd[row_k]) == ref_k[2]
                    for f_i, s_i in enumerate((0, 1, 3, 4, 5, 6, 7)):
                        exp_v = ref_k[s_i]
                        got_v = float(det_fl[f_i][row_k])
                        if np.isnan(exp_v):
                            assert np.isnan(got_v)
                        else:
                            np.testing.assert_allclose(got_v, exp_v, rtol=1e-8, atol=1e-11)

    # Bit-exact invariance under scene reordering and embedding extra sibling scenes.
    perm_objs = np.array([2, 0, 1], dtype=np.int64)
    inv_perm = np.argsort(perm_objs)
    obj_pos_p = inv_perm[obj_pos]
    ord_p = np.argsort(obj_pos_p, kind="mergesort")
    det_fl_p, det_nd_p, obj_fl_p, obj_nd_p = _compute_band_summaries_bucketed(
        obj_pos_p[ord_p],
        band_idx[ord_p],
        flux[ord_p],
        fluxerr[ord_p],
        mjd[ord_p],
        n_obj=3,
        n_bands=len(bands),
    )
    np.testing.assert_array_equal(obj_nd_p[inv_perm], obj_nd)
    np.testing.assert_array_equal(obj_fl_p[inv_perm], obj_fl)
    inv_ord_p = np.argsort(ord_p)
    np.testing.assert_array_equal(det_nd_p[inv_ord_p], det_nd)
    for f_i in range(7):
        np.testing.assert_array_equal(det_fl_p[f_i][inv_ord_p], det_fl[f_i])

    # --- Part 2: Rotating-frame astrometry on Review Focus #4 dec=84 deg counterexample ---
    e_off = np.array([0.0, 0.98, 0.0097029703], dtype=np.float64)
    n_off = np.array([0.0, 0.0, 0.9999895], dtype=np.float64)
    ra_c4, dec_c4 = tangent_to_sky(e_off, n_off, 180.0, 84.0)
    ra_err_c4 = np.array([0.1, 1.0, 0.1], dtype=np.float64)
    dec_err_c4 = np.array([0.1, 0.1, 0.1], dtype=np.float64)

    ra_out, dec_out, rae_out, dece_out, bad_sids = _compute_positions_bucketed(
        det_ra=ra_c4,
        det_dec=dec_c4,
        ra_err=ra_err_c4,
        dec_err=dec_err_c4,
        starts=np.array([0], dtype=np.int64),
        stops=np.array([3], dtype=np.int64),
        scene_ids_per_span=np.array([77], dtype=np.int64),
    )
    assert bad_sids.size == 0
    for k in range(3):
        ref_ra, ref_dec, ref_re, ref_de = _compute_mean_position(
            ra_c4[: k + 1], dec_c4[: k + 1], ra_err_c4[: k + 1], dec_err_c4[: k + 1]
        )
        assert abs(float(ra_out[k]) - ref_ra) < 1e-13
        assert abs(float(dec_out[k]) - ref_dec) < 1e-13
        np.testing.assert_allclose(float(rae_out[k]), ref_re, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(float(dece_out[k]), ref_de, rtol=1e-10, atol=1e-15)
    # Separation at detection 2 against prefix-1 position matches exact loop to < 1e-10 arcsec.
    ref_ra1, ref_dec1, _, _ = _compute_mean_position(ra_c4[:2], dec_c4[:2], ra_err_c4[:2], dec_err_c4[:2])
    sep_batch = float(angular_separation_arcsec(ra_c4[2], dec_c4[2], ra_out[1], dec_out[1]))
    sep_ref = float(angular_separation_arcsec(ra_c4[2], dec_c4[2], ref_ra1, ref_dec1))
    assert abs(sep_batch - sep_ref) < 1e-10
    assert sep_ref > 1.0  # exceeds 1.0" radius -> must split into 2 objects!

    # End-to-end Association + ObjectUpdate triggers exact split fallback (2 objects, matching batched=False).
    info_84 = make_survey_info(
        name="lsst", n_visits=3, dec_center=84.0, filters=["r", "g", "i"], times=[60000.0, 60001.0, 60002.0]
    )
    sampler_84 = KeyedSampler(seed=84, survey_name="lsst", obstable=info_84.obstable)
    ct_84 = build_component_table(
        {
            "SNIa": make_nested_frame(
                [
                    comp_row(
                        row_id=0,
                        ra=180.0,
                        dec=84.0,
                        lc=[
                            obs_dict(obs_idx=k, mjd=60000.0 + k, flux=300.0, band=b)
                            for k, b in enumerate(("r", "g", "i"))
                        ],
                    )
                ]
            )
        },
        survey_idx=0,
    )
    syn_84 = pd.DataFrame(
        {
            "scene_id": np.zeros(3, dtype=np.int64),
            "obs_idx": np.array([0, 1, 2], dtype=np.int64),
            "ra": ra_c4,
            "dec": dec_c4,
            "ra_err": ra_err_c4,
            "dec_err": dec_err_c4,
            "flux": np.full(3, 300.0, dtype=np.float64),
            "fluxerr": np.full(3, 10.0, dtype=np.float64),
            "snr": np.full(3, 30.0, dtype=np.float64),
            "local_object_id": pd.array([pd.NA] * 3, dtype=pd.Int64Dtype()),
        }
    )
    cnt_84: dict[str, int] = {}
    emu_84 = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_84),
            make_counting_stage(BipartiteAssociation, cnt_84, "a", radius=1.0),
            ObjectUpdate(),
        ],
        stamp_size=51,
    )
    res_84_b = emu_84.run_scenes(
        ct_84, [(0, (0,))], region=(0, 0), survey_info=info_84, sampler=sampler_84, batched=True
    )
    snap_84 = dict(cnt_84)
    res_84_l = emu_84.run_scenes(
        ct_84, [(0, (0,))], region=(0, 0), survey_info=info_84, sampler=sampler_84, batched=False
    )
    assert snap_84.get("a_batch", 0) == 1 and snap_84.get("a_run", 0) == 3
    assert res_84_b[0].objects is not None and len(res_84_b[0].objects) == 2
    assert_scene_results_equal(res_84_b, res_84_l, exact=True)


def test_object_update_fallback_conditions_3_5_6_7_and_filter_validation(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    seed_batch_workspace: Callable[..., None],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """ObjectUpdate run_batch enforces Conditions 3/5/6/7, filter validation, and preserves custom columns."""
    # --- 1. Out-of-band filter validation BEFORE empty-detections return (Review Focus #5) ---
    info_bad_flt = make_survey_info(name="lsst", n_visits=2, filters=["r", "J"], times=[60000.0, 60001.0])
    sampler_bad = KeyedSampler(seed=51, survey_name="lsst", obstable=info_bad_flt.obstable)
    ct_bad = build_component_table(
        {
            "SNIa": make_nested_frame(
                [
                    comp_row(
                        row_id=0,
                        ra=180.0,
                        dec=0.0,
                        lc=[
                            obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r"),
                            obs_dict(obs_idx=1, mjd=60001.0, flux=0.0, band="J"),
                        ],
                    )
                ]
            )
        },
        survey_idx=0,
    )
    emu_bad = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            BipartiteAssociation(),
            ObjectUpdate(bands=("u", "g", "r", "i", "z", "y")),
        ],
        stamp_size=51,
    )
    with pytest.raises(ValueError, match="outside configured bands"):
        emu_bad.run_scenes(
            ct_bad, [(0, (0,))], region=(0, 0), survey_info=info_bad_flt, sampler=sampler_bad, batched=True
        )

    # --- 2. Condition 3 (IEEE-754 boundary 0.1 / 360.1 + multi-band aging emitting band_updates) ---
    times_c3 = [0.1, 5.0, 360.1, 400.0]
    filters_c3 = ["g", "r", "r", "i"]
    info_c3 = make_survey_info(name="lsst", n_visits=4, filters=filters_c3, times=times_c3)
    sampler_c3 = KeyedSampler(seed=52, survey_name="lsst", obstable=info_c3.obstable)
    rows_c3 = [
        # Scene 0: IEEE-754 boundary 0.1 and 360.1 with history_window=360.0 (360.1 - 360.0 > 0.1).
        comp_row(
            row_id=0,
            ra=180.0,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=0.1, flux=300.0, band="g"),
                obs_dict(obs_idx=2, mjd=360.1, flux=320.0, band="r"),
            ],
        ),
        # Scene 1: normal multi-band aging (0.1 -> 5.0 -> 400.0) emitting band_updates.
        comp_row(
            row_id=1,
            ra=180.05,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=0.1, flux=300.0, band="g"),
                obs_dict(obs_idx=1, mjd=5.0, flux=310.0, band="r"),
                obs_dict(obs_idx=3, mjd=400.0, flux=330.0, band="i"),
            ],
        ),
        # Scene 2: non-aging fast-path scene (0.1 -> 5.0).
        comp_row(
            row_id=2,
            ra=180.10,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=0.1, flux=300.0, band="g"),
                obs_dict(obs_idx=1, mjd=5.0, flux=310.0, band="r"),
            ],
        ),
    ]
    ct_c3 = build_component_table({"SNIa": make_nested_frame(rows_c3)}, survey_idx=0)
    syn_c3 = pd.DataFrame(
        [
            _det_row(0, 0, 180.0, 0.0, flux=300.0),
            _det_row(0, 2, 180.0, 0.0, flux=320.0),
            _det_row(1, 0, 180.05, 0.0, flux=300.0),
            _det_row(1, 1, 180.05, 0.0, flux=310.0),
            _det_row(1, 3, 180.05, 0.0, flux=330.0),
            _det_row(2, 0, 180.10, 0.0, flux=300.0),
            _det_row(2, 1, 180.10, 0.0, flux=310.0),
        ]
    )
    syn_c3["local_object_id"] = syn_c3["local_object_id"].astype(pd.Int64Dtype())
    cnt_c3: dict[str, int] = {}
    emu_c3 = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_c3),
            BipartiteAssociation(),
            make_counting_stage(ObjectUpdate, cnt_c3, "ou", history_window=360.0),
        ],
        stamp_size=51,
    )
    res_c3_b = emu_c3.run_scenes(
        ct_c3,
        [(0, (0,)), (1, (1,)), (2, (2,))],
        region=(0, 0),
        survey_info=info_c3,
        sampler=sampler_c3,
        batched=True,
    )
    snap_c3 = dict(cnt_c3)
    res_c3_l = emu_c3.run_scenes(
        ct_c3,
        [(0, (0,)), (1, (1,)), (2, (2,))],
        region=(0, 0),
        survey_info=info_c3,
        sampler=sampler_c3,
        batched=False,
    )
    assert snap_c3.get("ou_batch", 0) == 1
    # Scenes 0 (2 visits) and 1 (3 visits) fell back -> 5 loop calls; scene 2 stayed batched!
    assert snap_c3.get("ou_run", 0) == 5
    assert "band_updates" in res_c3_b[0].nested_rows and "band_updates" in res_c3_b[1].nested_rows
    assert_scene_results_equal(res_c3_b, res_c3_l, exact=False, rtol=1e-12, atol=1e-12)

    # --- 3. Conditions 5 (D=1 mixed NaN, D=3 fluxerr<=0), 6 (pole & spread>10"), and 7 (chi2) ---
    info_m = make_survey_info(
        name="lsst", n_visits=3, filters=["r", "g", "i"], times=[60000.0, 60001.0, 60002.0]
    )
    sampler_m = KeyedSampler(seed=53, survey_name="lsst", obstable=info_m.obstable)
    rows_m = [
        # Scene 0: D=1 with (ra_err=NaN, dec_err=0.05) -> MUST fall back and yield (NaN, NaN)!
        comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r")]),
        # Scene 1: D=3 with fluxerr <= 0 on detection 1 -> Condition 5 fallback.
        comp_row(
            row_id=1,
            ra=180.05,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=310.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=320.0, band="i"),
            ],
        ),
        # Scene 2: dec = 89.6 deg (Condition 6 near-pole).
        comp_row(
            row_id=2,
            ra=180.0,
            dec=89.6,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=310.0, band="g"),
            ],
        ),
        # Scene 3: spread > 10.0 arcsec (Condition 6 wide spread, large association radius=20").
        comp_row(
            row_id=3,
            ra=180.15,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=310.0, band="g"),
            ],
        ),
        # Scene 4: extreme chi2 cancellation weights (Condition 7).
        comp_row(
            row_id=4,
            ra=180.20,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=310.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=320.0, band="i"),
            ],
        ),
        # Scene 5: realistic bright rising SN (1000x error drop) -> MUST STAY ON FAST PATH!
        comp_row(
            row_id=5,
            ra=180.25,
            dec=10.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=50.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=50000.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=50000.0, band="i"),
            ],
        ),
    ]
    ct_m = build_component_table({"SNIa": make_nested_frame(rows_m)}, survey_idx=0)
    entries_m = [(s, (s,)) for s in range(6)]
    syn_m = pd.DataFrame(
        [
            # Scene 0: D=1 mixed NaN error
            _det_row(0, 0, 180.0, 0.0, ra_err=np.nan, dec_err=0.05),
            # Scene 1: D=3 with fluxerr <= 0
            _det_row(1, 0, 180.05, 0.0, fluxerr=10.0),
            _det_row(1, 1, 180.05, 0.0, fluxerr=0.0),
            _det_row(1, 2, 180.05, 0.0, fluxerr=10.0),
            # Scene 2: near-pole dec=89.6
            _det_row(2, 0, 180.0, 89.6),
            _det_row(2, 1, 180.01, 89.6),
            # Scene 3: spread = 12 arcsec > 10 arcsec
            _det_row(3, 0, 180.15, 0.0),
            _det_row(3, 1, 180.15 + 12.0 / 3600.0, 0.0),
            # Scene 4: Condition 7 ill-conditioned prefix 1 (huge weight at det 2 shifts mean by 0.5").
            _det_row(4, 0, 180.20, 0.0, ra_err=1e-6, dec_err=1e-6),
            _det_row(4, 1, 180.20 + 1e-9 / 3600.0, 0.0, ra_err=1e-6, dec_err=1e-6),
            _det_row(4, 2, 180.20 + 0.5 / 3600.0, 0.0, ra_err=1e-8, dec_err=1e-8),
            # Scene 5: realistic bright rising SN (1000x error drop: 2.0" -> 0.002")
            _det_row(5, 0, 180.25, 10.0, ra_err=2.0, dec_err=2.0, flux=50.0, fluxerr=10.0),
            _det_row(
                5, 1, 180.25 + 0.1 / 3600.0, 10.0, ra_err=0.002, dec_err=0.002, flux=50000.0, fluxerr=100.0
            ),
            _det_row(
                5,
                2,
                180.25 + 0.1001 / 3600.0,
                10.0,
                ra_err=0.002,
                dec_err=0.002,
                flux=50000.0,
                fluxerr=100.0,
            ),
        ]
    )
    syn_m["local_object_id"] = syn_m["local_object_id"].astype(pd.Int64Dtype())

    cnt_m: dict[str, int] = {}
    emu_m = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_m),
            BipartiteAssociation(radius=20.0),
            make_counting_stage(ObjectUpdate, cnt_m, "ou"),
        ],
        stamp_size=51,
    )
    res_m_b = emu_m.run_scenes(
        ct_m, entries_m, region=(0, 0), survey_info=info_m, sampler=sampler_m, batched=True
    )
    snap_m = dict(cnt_m)
    res_m_l = emu_m.run_scenes(
        ct_m, entries_m, region=(0, 0), survey_info=info_m, sampler=sampler_m, batched=False
    )
    assert snap_m.get("ou_batch", 0) == 1
    # Scenes 0 (1v), 1 (3v), 2 (2v), 3 (2v), 4 (3v) fell back = 11 loop calls; scene 5 (3v) stayed fast-path!
    assert snap_m.get("ou_run", 0) == 11
    # Verify D=1 mixed NaN outputs (NaN, NaN) — NOT (NaN, 0.05)!
    assert res_m_b[0].objects is not None
    assert np.isnan(float(res_m_b[0].objects["ra_err"].iloc[0]))
    assert np.isnan(float(res_m_b[0].objects["dec_err"].iloc[0]))
    assert_scene_results_equal(res_m_b, res_m_l, exact=False, rtol=1e-7, atol=1e-11)

    # --- 4. Measurement-omitted pipeline (no ra_err/dec_err/flux/fluxerr cols) + custom object column ---
    syn_min = syn_m.loc[syn_m["scene_id"] == 5, ["scene_id", "obs_idx", "ra", "dec", "snr"]].reset_index(
        drop=True
    )
    cnt_nm: dict[str, int] = {}
    emu_no_meas = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_min),
            BipartiteAssociation(),
            make_counting_stage(ObjectUpdate, cnt_nm, "ou"),
        ],
        stamp_size=51,
    )
    res_nm_b = emu_no_meas.run_scenes(
        ct_m, [(5, (5,))], region=(0, 0), survey_info=info_m, sampler=sampler_m, batched=True
    )
    snap_nm = dict(cnt_nm)
    res_nm_l = emu_no_meas.run_scenes(
        ct_m, [(5, (5,))], region=(0, 0), survey_info=info_m, sampler=sampler_m, batched=False
    )
    assert snap_nm.get("ou_batch", 0) == 1 and snap_nm.get("ou_run", 0) > 0
    assert_scene_results_equal(res_nm_b, res_nm_l, exact=True)

    # Custom column on objects preserved by ObjectUpdate.run_batch!
    class _AssocWithCustomObjCol(BipartiteAssociation):
        def run(self, work: Workspace) -> None:
            super().run(work)
            objs = work["objects"]
            if objs is not None:
                objs = objs.copy(deep=True)
                objs["custom_tag"] = pd.Series(["keep_me"] * len(objs), dtype=object)
                work["objects"] = objs

        def run_batch(self, batch: BatchWorkspace) -> None:
            super().run_batch(batch)
            objs = batch["objects"]
            if objs is not None:
                objs = objs.copy(deep=True)
                objs["custom_tag"] = pd.Series(["keep_me"] * len(objs), dtype=object)
                batch["objects"] = objs

    syn_cust = syn_m.loc[syn_m["scene_id"] == 5].reset_index(drop=True)
    cnt_cust: dict[str, int] = {}
    emu_cust = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_cust),
            _AssocWithCustomObjCol(),
            make_counting_stage(ObjectUpdate, cnt_cust, "ou"),
        ],
        stamp_size=51,
    )
    res_cu_b = emu_cust.run_scenes(
        ct_m, [(5, (5,))], region=(0, 0), survey_info=info_m, sampler=sampler_m, batched=True
    )
    snap_cu = dict(cnt_cust)
    res_cu_l = emu_cust.run_scenes(
        ct_m, [(5, (5,))], region=(0, 0), survey_info=info_m, sampler=sampler_m, batched=False
    )
    assert snap_cu.get("ou_batch", 0) == 1 and snap_cu.get("ou_run", 0) == 0
    assert res_cu_b[0].objects is not None and res_cu_b[0].objects["custom_tag"].tolist() == ["keep_me"]
    assert_scene_results_equal(res_cu_b, res_cu_l, exact=False, rtol=1e-7, atol=1e-11)

    # Custom objects schema across detected + undetected (D=0 visited) + 0-visit scenes,
    # exercising both __setitem__ reassignment and in-place batch["objects"]["custom_tag"] = ...!
    class _AssocWithInPlaceCustomObjCol(BipartiteAssociation):
        def run(self, work: Workspace) -> None:
            super().run(work)
            objs = work["objects"]
            if objs is not None:
                objs["custom_tag"] = pd.Series(["keep_me"] * len(objs), dtype=object)

        def run_batch(self, batch: BatchWorkspace) -> None:
            super().run_batch(batch)
            objs = batch["objects"]
            if objs is not None:
                objs["custom_tag"] = pd.Series(["keep_me"] * len(objs), dtype=object)

    rows_schema = [
        comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r")]),
        comp_row(row_id=1, ra=180.05, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")]),
        comp_row(row_id=2, ra=180.10, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")]),
    ]
    ct_schema = build_component_table({"SNIa": make_nested_frame(rows_schema)}, survey_idx=0)
    # Remove observations for scene 2 so it is a genuine 0-visit scene.
    ct_schema = ComponentTable(
        survey_idx=ct_schema.survey_idx,
        components=ct_schema.components,
        observations=ct_schema.observations.loc[ct_schema.observations["truth_id"] != 2].reset_index(
            drop=True
        ),
        params=ct_schema.params,
    )
    syn_schema = pd.DataFrame([_det_row(0, 0, 180.0, 0.0)])
    syn_schema["local_object_id"] = syn_schema["local_object_id"].astype(pd.Int64Dtype())
    for assoc_cls in (_AssocWithCustomObjCol, _AssocWithInPlaceCustomObjCol):
        emu_schema = PipelineEmulator(
            [SceneStage(), _SyntheticDetectionsStage(syn_schema), assoc_cls(), ObjectUpdate()],
            stamp_size=51,
        )
        res_sc_b = emu_schema.run_scenes(
            ct_schema,
            [(0, (0,)), (1, (1,)), (2, (2,))],
            region=(0, 0),
            survey_info=info_m,
            sampler=sampler_m,
            batched=True,
        )
        res_sc_l = emu_schema.run_scenes(
            ct_schema,
            [(0, (0,)), (1, (1,)), (2, (2,))],
            region=(0, 0),
            survey_info=info_m,
            sampler=sampler_m,
            batched=False,
        )
        assert res_sc_b[0].objects is not None and "custom_tag" in res_sc_b[0].objects.columns
        assert "r_flux_mean" in res_sc_b[0].objects.columns
        assert res_sc_b[1].objects is not None and len(res_sc_b[1].objects) == 0
        assert "custom_tag" in res_sc_b[1].objects.columns
        assert "r_flux_mean" not in res_sc_b[1].objects.columns
        assert res_sc_b[2].objects is None
        assert_scene_results_equal(res_sc_b, res_sc_l, exact=True, check_column_order=False)

    # --- 5. Condition 6 & 7 tightened astrometry bounds (Codex high-dec spread & sub-mas error cases) ---
    info_ast = make_survey_info(
        name="lsst", n_visits=10, filters=["r"] * 10, times=[60000.0 + float(k) for k in range(10)]
    )
    sampler_ast = KeyedSampler(seed=54, survey_name="lsst", obstable=info_ast.obstable)
    ra_99, dec_99 = tangent_to_sky(np.array([9.9]), np.array([0.0]), 359.999, 84.0)
    ra_sm, dec_sm = tangent_to_sky(np.array([5e-5]), np.array([1e-4]), 180.0, -30.5)
    rows_ast = [
        comp_row(
            row_id=0,
            ra=359.999,
            dec=84.0,
            lc=[obs_dict(obs_idx=k, mjd=60000.0 + float(k), flux=300.0, band="r") for k in range(10)],
        ),
        comp_row(
            row_id=1,
            ra=180.0,
            dec=-30.5,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=310.0, band="r"),
            ],
        ),
    ]
    ct_ast = build_component_table({"SNIa": make_nested_frame(rows_ast)}, survey_idx=0)
    syn_ast_rows = [_det_row(0, k, 359.999, 84.0, ra_err=1.0, dec_err=0.1) for k in range(9)] + [
        _det_row(0, 9, float(ra_99[0]), float(dec_99[0]), ra_err=0.1, dec_err=0.1),
        _det_row(1, 0, 180.0, -30.5, ra_err=5e-5, dec_err=5e-5),
        _det_row(1, 1, float(ra_sm[0]), float(dec_sm[0]), ra_err=5e-5, dec_err=5e-5),
    ]
    syn_ast = pd.DataFrame(syn_ast_rows)
    syn_ast["local_object_id"] = syn_ast["local_object_id"].astype(pd.Int64Dtype())
    cnt_ast: dict[str, int] = {}
    emu_ast = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_ast),
            BipartiteAssociation(radius=20.0),
            make_counting_stage(ObjectUpdate, cnt_ast, "ou"),
        ],
        stamp_size=51,
    )
    res_ast_b = emu_ast.run_scenes(
        ct_ast, [(0, (0,)), (1, (1,))], region=(0, 0), survey_info=info_ast, sampler=sampler_ast, batched=True
    )
    snap_ast = dict(cnt_ast)
    res_ast_l = emu_ast.run_scenes(
        ct_ast,
        [(0, (0,)), (1, (1,))],
        region=(0, 0),
        survey_info=info_ast,
        sampler=sampler_ast,
        batched=False,
    )
    assert snap_ast.get("ou_batch", 0) == 1
    # Both scene 0 (10 visits, high-dec spread 9.9") and scene 1 (2 visits, sub-mas err 5e-5") MUST fall back!
    assert snap_ast.get("ou_run", 0) == 12
    assert_scene_results_equal(res_ast_b, res_ast_l, exact=True)

    # --- 6. Native #4: ObjectUpdate.run_batch marks undetected objects rows fallback ---
    bw_u = BatchWorkspace(
        BatchContext(
            components=ct_m.select([0, 1]),
            scene_ids=np.array([0, 1], dtype=np.int64),
            obs_scene_ids=np.array([0, 1, 1, 1], dtype=np.int64),
            scene_obs_offsets=np.array([0, 1, 4], dtype=np.int64),
            survey_info=info_m,
            sampler=sampler_m,
            stamp_size=51,
            region=(0, 0),
        )
    )
    # Scene 0 has an existing object row with NO detections; scene 1 has 1 detection.
    det_u = pd.DataFrame([_det_row(1, 0, 180.05, 0.0)])
    det_u["local_object_id"] = pd.Series([0], dtype=pd.Int64Dtype())
    objs_u = pd.DataFrame(
        {
            "scene_id": np.array([0, 1], dtype=np.int64),
            "local_object_id": np.array([0, 0], dtype=np.int64),
            "ra": np.array([180.0, 180.05], dtype=np.float64),
            "dec": np.array([0.0, 0.0], dtype=np.float64),
            "ra_err": np.array([0.05, 0.05], dtype=np.float64),
            "dec_err": np.array([0.05, 0.05], dtype=np.float64),
            "n_detections": np.array([1, 1], dtype=np.int64),
            "first_mjd": np.array([60000.0, 60000.0], dtype=np.float64),
            "last_mjd": np.array([60000.0, 60000.0], dtype=np.float64),
            "r_flux_mean": np.array([123.0, np.nan], dtype=np.float64),
            "r_flux_ndata": pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),
        }
    )
    seed_batch_workspace(bw_u, {"detections": det_u, "objects": objs_u})
    ou_u = ObjectUpdate(bands=("r", "g", "i"))
    ou_writes = frozenset(w if isinstance(w, str) else w.name for w in ou_u.writes)
    with bw_u._stage_scope(1, ou_u, reads=frozenset(ou_u.reads), writes=ou_writes):
        ou_u.run_batch(bw_u)
    assert bw_u.fallback_scene_ids == frozenset({0})
    assert bw_u.active_scene_ids.tolist() == [1]

    # Out-of-order [2, 0, 1] per-scene detections must also be caught by _screen_single_object_batch.
    bw_ooo = BatchWorkspace(bw_u.context)
    det_ooo = pd.DataFrame(
        [_det_row(1, 2, 180.05, 0.0), _det_row(1, 0, 180.05, 0.0), _det_row(1, 1, 180.05, 0.0)]
    )
    det_ooo["local_object_id"] = pd.Series([0, 0, 0], dtype=pd.Int64Dtype())
    seed_batch_workspace(
        bw_ooo, {"detections": det_ooo, "objects": objs_u.loc[objs_u["scene_id"] == 1].reset_index(drop=True)}
    )
    with bw_ooo._stage_scope(1, ou_u, reads=frozenset(ou_u.reads), writes=ou_writes):
        ou_u.run_batch(bw_ooo)
    assert bw_ooo.fallback_scene_ids == frozenset({1})


def test_forced_selection_and_gaussian_forced_batch_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """ForcedSelection and GaussianForced batch parity across aging, equal-MJD, D=0, and zero-flux visits."""
    # Visits include equal-MJD pair (1.0, 1.0), IEEE-754 boundary (0.1 vs 360.1), and aging forced tail.
    times = [0.1, 1.0, 1.0, 10.0, 360.1, 400.0]
    filters = ["r", "g", "i", "r", "g", "i"]
    info = make_survey_info(
        name="lsst",
        n_visits=len(times),
        ra_center=25.0,
        dec_center=45.0,
        filters=filters,
        times=times,
        noise_err=10.0,
    )
    sampler = KeyedSampler(seed=91, survey_name="lsst", obstable=info.obstable)

    rows = [
        # Scene 0: standard multi-visit + zero-flux tail at (25 deg, 45 deg) with aging forced baseline!
        # Detections ONLY on visits 0, 1, 2 (span 0.9d <= 360d -> ObjectUpdate stays batched!),
        # while visits 3, 4 (360.1d -> 0.1d ages out!), 5 (400d -> all age out!) have flux=0 (forced noise!).
        comp_row(
            row_id=0,
            ra=25.005,
            dec=45.005,
            lc=[
                obs_dict(obs_idx=0, mjd=0.1, flux=400.0, band="r"),
                obs_dict(obs_idx=1, mjd=1.0, flux=450.0, band="g"),
                obs_dict(obs_idx=2, mjd=1.0, flux=420.0, band="i"),
                obs_dict(obs_idx=3, mjd=10.0, flux=0.0, band="r"),
                obs_dict(obs_idx=4, mjd=360.1, flux=0.0, band="g"),
                obs_dict(obs_idx=5, mjd=400.0, flux=0.0, band="i"),
            ],
        ),
        # Scene 1: D=0 undetected scene (must be skipped cleanly in ForcedSelection/GaussianForced).
        comp_row(
            row_id=1,
            ra=25.02,
            dec=45.01,
            lc=[obs_dict(obs_idx=k, mjd=times[k], flux=0.0, band=filters[k]) for k in range(len(times))],
        ),
        # Scene 2: 2 detections at equal MJD (visits 1 & 2) + positive & zero-flux forced visits.
        comp_row(
            row_id=2,
            ra=25.03,
            dec=45.02,
            lc=[
                obs_dict(obs_idx=0, mjd=0.1, flux=0.0, band="r"),
                obs_dict(obs_idx=1, mjd=1.0, flux=350.0, band="g"),
                obs_dict(obs_idx=2, mjd=1.0, flux=360.0, band="i"),
                obs_dict(obs_idx=3, mjd=10.0, flux=50.0, band="r"),
                obs_dict(obs_idx=4, mjd=360.1, flux=0.0, band="g"),
            ],
        ),
        # Scene 3: exactly 2 detections at 0.1d and 1.0d -> at 360.1d (360.1 - 360.0 > 0.1), obs 0 ages out
        # leaving 1 < history_threshold=2 so visit 4 (360.1d) MUST be excluded!
        comp_row(
            row_id=3,
            ra=25.04,
            dec=45.03,
            lc=[
                obs_dict(obs_idx=0, mjd=0.1, flux=400.0, band="r"),
                obs_dict(obs_idx=1, mjd=1.0, flux=450.0, band="g"),
                obs_dict(obs_idx=2, mjd=1.0, flux=0.0, band="i"),
                obs_dict(obs_idx=3, mjd=10.0, flux=0.0, band="r"),
                obs_dict(obs_idx=4, mjd=360.1, flux=0.0, band="g"),
                obs_dict(obs_idx=5, mjd=400.0, flux=0.0, band="i"),
            ],
        ),
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(10, (0,)), (20, (1,)), (30, (2,)), (40, (3,))]

    cnt: dict[str, int] = {}
    emu = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage([ReliabilityStep()]),
            BipartiteAssociation(),
            make_counting_stage(ObjectUpdate, cnt, "ou", history_window=360.0),
            make_counting_stage(ForcedSelection, cnt, "fs", history_threshold=2, history_window=360.0),
            make_counting_stage(GaussianForced, cnt, "gf"),
        ],
        stamp_size=51,
        diff_noise_factor={"r": 1.0, "g": 1.15, "i": 1.25},
    )
    res_b = emu.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    snap = dict(cnt)
    res_l = emu.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)

    # Aging forced baseline MUST NOT trigger fallback! All 3 scenes stay 100% on batched path.
    assert snap.get("ou_batch", 0) == 1 and snap.get("ou_run", 0) == 0
    assert snap.get("fs_batch", 0) == 1 and snap.get("fs_run", 0) == 0
    assert snap.get("gf_batch", 0) == 1 and snap.get("gf_run", 0) == 0

    # Verify exact IEEE-754 forced window drop-off on scene 0:
    # dets at obs 0 (0.1d), 1 (1.0d), 2 (1.0d) -> forced at obs 1 (2nd det), 2 (3rd det), 3 (10d: 3 in win),
    # obs 4 (360.1d: 0.1d ages out, visits 1 & 2 remain -> 2 >= 2), obs 5 (400d: 0 remain -> dropped).
    assert res_b[0].history.forced["obs_idx"].tolist() == [1, 2, 3, 4]
    assert res_b[1].history.forced.empty
    assert res_b[2].history.forced["obs_idx"].tolist() == [2, 3, 4]
    # Scene 3: IEEE-754 boundary at 360.1d (obs 4) strictly excludes 0.1d -> 1 < 2 -> obs 4 excluded!
    assert res_b[3].history.forced["obs_idx"].tolist() == [1, 2, 3]
    assert 4 not in res_b[3].history.forced["obs_idx"].tolist()

    # Check Review Focus #4 zero-flux forced_flux tolerance and tight forced_fluxerr tolerance.
    for rb, rl in zip(res_b, res_l, strict=True):
        fb, fl = rb.history.forced, rl.history.forced
        assert fb["obs_idx"].tolist() == fl["obs_idx"].tolist()
        assert fb["local_object_id"].tolist() == fl["local_object_id"].tolist()
        if len(fl) > 0:
            ferr_l = fl["forced_fluxerr"].to_numpy(dtype=np.float64)
            ferr_b = fb["forced_fluxerr"].to_numpy(dtype=np.float64)
            np.testing.assert_allclose(ferr_b, ferr_l, rtol=1e-11, atol=1e-11)
            ff_l = fl["forced_flux"].to_numpy(dtype=np.float64)
            ff_b = fb["forced_flux"].to_numpy(dtype=np.float64)
            diff = np.abs(ff_b - ff_l)
            tol = 1e-8 * np.abs(ff_l) + 1e-8 * ferr_l
            assert bool(np.all(diff <= tol)), f"forced_flux diff {diff} exceeded tol {tol}"
            np.testing.assert_allclose(fb["obj_ra"].to_numpy(), fl["obj_ra"].to_numpy(), rtol=0.0, atol=1e-11)
            np.testing.assert_allclose(
                fb["obj_dec"].to_numpy(), fl["obj_dec"].to_numpy(), rtol=0.0, atol=1e-11
            )

    # Empty-detections chunk early return (only D=0 scene 1).
    res_empty_b = emu.run_scenes(
        ct, [entries[1]], region=(0, 0), survey_info=info, sampler=sampler, batched=True
    )
    res_empty_l = emu.run_scenes(
        ct, [entries[1]], region=(0, 0), survey_info=info, sampler=sampler, batched=False
    )
    assert_scene_results_equal(res_empty_b, res_empty_l, exact=True)

    # ObjectUpdate-omitted pipeline: ForcedSelection canonicalizes fallback objects.(ra, dec).
    cnt_no_ou: dict[str, int] = {}
    emu_no_ou = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            BipartiteAssociation(),
            make_counting_stage(ForcedSelection, cnt_no_ou, "fs", history_threshold=2, history_window=360.0),
            make_counting_stage(GaussianForced, cnt_no_ou, "gf"),
        ],
        stamp_size=51,
    )
    res_no_b = emu_no_ou.run_scenes(
        ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True
    )
    snap_no = dict(cnt_no_ou)
    res_no_l = emu_no_ou.run_scenes(
        ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False
    )
    assert snap_no.get("fs_batch", 0) == 1 and snap_no.get("fs_run", 0) == 0
    assert snap_no.get("gf_batch", 0) == 1 and snap_no.get("gf_run", 0) == 0
    assert_scene_results_equal(res_no_b, res_no_l, exact=False, rtol=1e-12, atol=1e-12)


def test_gaussian_forced_batch_zero_flux_and_absent_visit_skip(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    seed_batch_workspace: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GaussianForced.run_batch skips component sky_to_tangent projection on zero-flux and absent visits."""
    gf = GaussianForced()
    info = make_survey_info(name="lsst", n_visits=3, filters=["r", "g", "i"], noise_err=10.0)
    sampler = KeyedSampler(seed=93, survey_name="lsst", obstable=info.obstable)
    # Scene 0 only observed on obs_idx=0 with flux=0.0 (obs_idx=2 is ABSENT from component observations!).
    # Component at ra=0 deg while pointing is 180 deg -> would fail sky_to_tangent if projected!
    ct_far = build_component_table(
        {
            "SNIa": make_nested_frame(
                [comp_row(row_id=0, ra=0.0, dec=0.0, lc=[obs_dict(obs_idx=0, flux=0.0)])]
            )
        },
        survey_idx=0,
    )
    ctx = BatchContext(
        components=ct_far,
        scene_ids=np.array([0], dtype=np.int64),
        obs_scene_ids=np.array([0], dtype=np.int64),
        scene_obs_offsets=np.array([0, 1], dtype=np.int64),
        survey_info=info,
        sampler=sampler,
        stamp_size=51,
        region=(0, 0),
        diff_noise_factor={"r": 1.0, "g": 1.2, "i": 1.3},
    )
    batch = BatchWorkspace(ctx)
    targets = pd.DataFrame(
        {
            "scene_id": np.array([0, 0], dtype=np.int64),
            "obs_idx": np.array([0, 2], dtype=np.int64),
            "local_object_id": np.array([0, 0], dtype=np.int64),
            "obj_ra": np.array([180.0, 180.02], dtype=np.float64),
            "obj_dec": np.array([0.0, 0.0], dtype=np.float64),
        }
    )
    seed_batch_workspace(batch, {"forced_targets": targets})

    proj_calls: list[int] = []
    orig_proj = sampler.sky_to_tangent

    def _spy_proj(ra: Any, dec: Any, obs_idx: Any) -> tuple[np.ndarray, np.ndarray]:
        proj_calls.append(len(np.atleast_1d(obs_idx)))
        return orig_proj(ra, dec, obs_idx)

    monkeypatch.setattr(sampler, "sky_to_tangent", _spy_proj)
    with batch._stage_scope(1, gf, reads=frozenset(gf.reads), writes=frozenset({"forced"})):
        gf.run_batch(batch)
    forced_df = batch._raw_product("forced")
    # sky_to_tangent called ONLY once (for target coords), NEVER for zero-flux/absent components!
    assert proj_calls == [2]
    assert len(forced_df) == 2
    np.testing.assert_allclose(forced_df["forced_fluxerr"].to_numpy(), np.array([10.0, 13.0]))
    assert bool(np.all(np.isfinite(forced_df["forced_flux"].to_numpy())))


def _assert_lsst_nested_catalog_parity(actual: NestedFrame, expected: NestedFrame) -> None:
    """Assert full Section 7 discrete-exact and tight-float parity on LSST catalogs and object_state."""
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)

    act_exp = expand_object_state(actual)
    exp_exp = expand_object_state(expected)

    nested_cols = [c for c in act_exp.columns if isinstance(act_exp[c].dtype, NestedDtype)]
    assert nested_cols == [c for c in exp_exp.columns if isinstance(exp_exp[c].dtype, NestedDtype)]
    outer_cols = [c for c in act_exp.columns if c not in nested_cols]

    def _check_col_tol(
        col: str, s_a: pd.Series, s_e: pd.Series, *, ferr_ref: np.ndarray | None = None
    ) -> None:
        assert s_a.dtype == s_e.dtype, f"dtype mismatch on {col!r}: {s_a.dtype} vs {s_e.dtype}"
        if not pd.api.types.is_float_dtype(s_e.dtype):
            pd.testing.assert_series_equal(
                s_a.reset_index(drop=True), s_e.reset_index(drop=True), check_exact=True
            )
            return
        a = s_a.to_numpy(dtype=np.float64, na_value=np.nan)
        e = s_e.to_numpy(dtype=np.float64, na_value=np.nan)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(e), err_msg=f"NaN mask mismatch on {col!r}")
        ok = ~np.isnan(e)
        if not bool(np.any(ok)):
            return
        av, ev = a[ok], e[ok]
        if col in ("ra", "dec", "obj_ra", "obj_dec"):
            diff = np.abs(av - ev)
            if col in ("ra", "obj_ra"):
                diff = np.minimum(diff, 360.0 - diff)
            assert bool(np.all(diff < 1e-11)), f"{col!r} max coord diff {float(diff.max()):.3e} >= 1e-11 deg"
        elif col in ("ra_err", "dec_err", "obj_ra_err", "obj_dec_err"):
            np.testing.assert_allclose(av, ev, rtol=1e-7, atol=1e-12, err_msg=f"Mismatch on {col!r}")
        elif col == "forced_flux":
            assert ferr_ref is not None
            tol = 1e-8 * np.abs(ev) + 1e-8 * ferr_ref[ok]
            diff = np.abs(av - ev)
            assert bool(np.all(diff <= tol)), f"forced_flux max diff {float(diff.max()):.3e} > tol"
        elif "_flux_" in col or col.startswith("band_flux_"):
            np.testing.assert_allclose(av, ev, rtol=1e-8, atol=1e-11, err_msg=f"Mismatch on {col!r}")
        else:
            np.testing.assert_allclose(av, ev, rtol=1e-11, atol=1e-11, err_msg=f"Mismatch on {col!r}")

    for col in outer_cols:
        _check_col_tol(col, act_exp[col], exp_exp[col])

    for ncol in nested_cols:
        assert act_exp[ncol].dtype == exp_exp[ncol].dtype
        len_a = np.asarray(act_exp[ncol].array.list_lengths, dtype=np.int64)
        len_e = np.asarray(exp_exp[ncol].array.list_lengths, dtype=np.int64)
        np.testing.assert_array_equal(len_a, len_e, err_msg=f"List lengths differ for {ncol!r}")
        if int(len_e.sum()) == 0:
            continue
        flat_a = act_exp[ncol].nest.to_flat()
        flat_e = exp_exp[ncol].nest.to_flat()
        assert list(flat_a.columns) == list(flat_e.columns)
        if ncol in ("truth", "band_updates"):
            arr_a = pa.array(act_exp[ncol].array)
            arr_e = pa.array(exp_exp[ncol].array)
            arr_a = arr_a.combine_chunks() if isinstance(arr_a, pa.ChunkedArray) else arr_a
            arr_e = arr_e.combine_chunks() if isinstance(arr_e, pa.ChunkedArray) else arr_e
            assert arr_a.equals(arr_e), f"Exact Arrow mismatch on {ncol!r}"
            continue
        ferr_ref = (
            flat_e["forced_fluxerr"].to_numpy(dtype=np.float64, na_value=np.nan)
            if "forced_fluxerr" in flat_e.columns
            else None
        )
        for sub_col in flat_e.columns:
            _check_col_tol(sub_col, flat_a[sub_col], flat_e[sub_col], ferr_ref=ferr_ref)


@pytest.fixture(scope="module")
def _mixed_lsst_sky(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_passbands: Callable[..., Any],
) -> tuple[SurveyInfo, NestedFrame, ComponentTable, list[tuple[int, tuple[int, ...]]]]:
    """Build one module-scoped 205-scene mixed LSST sky reused across E2E parity and I/O tests."""
    n_isolated = 195
    n_blends = 10
    rng = np.random.default_rng(2026)
    # 12 visits: equal-MJD pair (visits 2 & 3), varying seeing & rotation, plus 400-day forced tail.
    times = [
        60000.0,
        60002.0,
        60005.0,
        60005.0,
        60010.0,
        60018.0,
        60030.0,
        60050.0,
        60100.0,
        60360.0,
        60370.0,
        60420.0,
    ]
    n_vis = len(times)
    filters = ["u", "g", "r", "i", "z", "y"] * 2
    seeing = 0.65 + 0.03 * np.arange(n_vis, dtype=np.float64)
    pixel_scale = 0.2
    df_obs = pd.DataFrame(
        {
            "ra": 180.0 + 0.01 * np.arange(n_vis, dtype=np.float64),
            "dec": np.zeros(n_vis, dtype=np.float64),
            "time": np.array(times, dtype=np.float64),
            "filter": filters,
            "seeing": seeing,
            "psf_footprint": GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2,
            "rotation": (15.0 * np.arange(n_vis, dtype=np.float64)) % 360.0,
            "exptime": np.full(n_vis, 30.0, dtype=np.float64),
            "sky_bg_e": np.full(n_vis, 450.0, dtype=np.float64),
            "zp": np.full(n_vis, 0.1, dtype=np.float64),
            "read_noise": np.full(n_vis, 5.0, dtype=np.float64),
            "dark_current": np.full(n_vis, 0.01, dtype=np.float64),
        }
    )
    info = SurveyInfo(
        obstable=ObsTable(df_obs, pixel_scale=pixel_scale, survey_name="lsst"),
        passbands=make_passbands(("u", "g", "r", "i", "z", "y")),
        noise_model=PoissonFluxNoiseModel(),
        survey_name="lsst",
        validate=True,
    )

    rows: list[dict[str, Any]] = []
    entries: list[tuple[int, tuple[int, ...]]] = []
    rid = 0
    sid = 0
    for i in range(n_isolated):
        ra = 179.6 + 0.8 * (i / n_isolated)
        dec = -0.35 + 0.7 * ((i * 37) % n_isolated) / n_isolated
        if i % 8 == 0:
            # Undetected D=0 faint scene.
            lc = [obs_dict(obs_idx=v, mjd=times[v], flux=0.0, band=filters[v]) for v in range(n_vis)]
        else:
            peak = float(rng.uniform(120.0, 900.0))
            lc = []
            for v in range(n_vis):
                if v < 8:
                    fl = peak * float(np.exp(-0.5 * ((v - 3.0) / 2.5) ** 2))
                elif v < 10:
                    fl = 0.0  # pure forced-photometry zero-flux tail
                else:
                    # Most scenes have aging forced tails (stay batched); a few have late dets (fallback).
                    fl = 250.0 if (i % 40 == 1 and v == 11) else 0.0
                lc.append(obs_dict(obs_idx=v, mjd=times[v], flux=fl, band=filters[v]))
        rows.append(comp_row(row_id=rid, ra=ra, dec=dec, lc=lc))
        entries.append((sid, (rid,)))
        rid += 1
        sid += 1

    for j in range(n_blends):
        base_ra = 180.5 + 0.03 * j
        base_dec = -0.2 + 0.04 * j
        tids: list[int] = []
        for member, dra_arcsec in enumerate((0.0, 1.4)):
            lc = [
                obs_dict(
                    obs_idx=v,
                    mjd=times[v],
                    flux=(220.0 + 60.0 * member) if v < 7 else 0.0,
                    band=filters[v],
                )
                for v in range(n_vis)
            ]
            rows.append(comp_row(row_id=rid, ra=base_ra + dra_arcsec / 3600.0, dec=base_dec, lc=lc))
            tids.append(rid)
            rid += 1
        entries.append((sid, tuple(tids)))
        sid += 1

    nf = make_nested_frame(rows)
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    return info, nf, ct, entries


def test_lsst_full_e2e_mixed_sky_parity_and_execution_counts(
    _mixed_lsst_sky: tuple[SurveyInfo, NestedFrame, ComponentTable, list[tuple[int, tuple[int, ...]]]],
    spy_stage_counts: Callable[..., tuple[dict[str, int], dict[str, int]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """205 mixed-scene LSSTAlertEmulator runs all 9 batched stages and matches loop across versions."""
    info, _, ct, entries = _mixed_lsst_sky
    sampler = KeyedSampler(seed=101, survey_name="lsst", obstable=info.obstable)
    diff_kappa = {"u": 1.2, "g": 1.1, "r": 1.0, "i": 1.05, "z": 1.15, "y": 1.3}

    # 1. Full 205-scene mixed sky on version="latest" with explicit execution counters on ALL 9 stages.
    emu = LSSTAlertEmulator(version="latest", deblend=False, diff_noise_factor=diff_kappa)
    batch_calls, loop_calls = spy_stage_counts(monkeypatch, emu)

    res_b = emu.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    snap_batch, snap_loop = dict(batch_calls), dict(loop_calls)
    res_l = emu.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)

    expected_9 = [
        "GaussianCandidates",
        "GaussianDetection",
        "GaussianMeasurement",
        "Extendedness",
        "VettingStage",
        "BipartiteAssociation",
        "ObjectUpdate",
        "ForcedSelection",
        "GaussianForced",
    ]
    assert {n: snap_batch.get(n, 0) for n in expected_9} == dict.fromkeys(expected_9, 1)
    # Stateless stages looped ONLY on the 10 blended pairs (120 visit calls), NEVER on 1-comp fallbacks!
    for s_name in expected_9[:5]:
        assert snap_loop.get(s_name, 0) == 10 * 12
    # Stateful stages looped on blends + the ~5 late-detection aging scenes (< 30% of all 205 scenes).
    assert 10 * 12 < snap_loop["ObjectUpdate"] < 25 * 12

    cat_b = _assemble_catalog(res_b, emu, info)
    cat_l = _assemble_catalog(res_l, emu, info)
    assert len(cat_b) > 150
    _assert_lsst_nested_catalog_parity(cat_b, cat_l)

    # 2. Historical versions & deblend=True parity on a 14-scene mixed subset (10 isolated + 4 blends).
    sub_entries = entries[:10] + entries[-4:]
    for cfg in (
        {"version": "latest", "deblend": True},
        {"version": "2026-06-24", "deblend": False},
        {"version": "2026-02-24", "deblend": False},
    ):
        emu_v = LSSTAlertEmulator(diff_noise_factor=diff_kappa, **cfg)  # type: ignore[arg-type]
        v_batch_calls, _ = spy_stage_counts(monkeypatch, emu_v)

        rb = emu_v.run_scenes(ct, sub_entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
        rl = emu_v.run_scenes(
            ct, sub_entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False
        )
        assert len(v_batch_calls) == 9 and all(v >= 1 for v in v_batch_calls.values())
        cb = _assemble_catalog(rb, emu_v, info)
        cl = _assemble_catalog(rl, emu_v, info)
        _assert_lsst_nested_catalog_parity(cb, cl)


def test_lsst_hand_assembled_bernoulli_and_score_gating_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    spy_stage_counts: Callable[..., tuple[dict[str, int], dict[str, int]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hand-assembled LSST pipeline with Bernoulli + numeric score steps matches batched=False across cuts."""
    n_vis = 8
    filters = ["g", "r", "i", "z", "g", "r", "i", "z"]
    times = [60000.0 + 3.0 * k for k in range(n_vis)]
    info = make_survey_info(name="lsst", n_visits=n_vis, filters=filters, times=times, noise_err=10.0)
    sampler = KeyedSampler(seed=102, survey_name="lsst", obstable=info.obstable)

    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.01 * s,
            dec=-0.05 + 0.005 * s,
            lc=[obs_dict(obs_idx=v, mjd=times[v], flux=350.0, band=filters[v]) for v in range(n_vis)],
        )
        for s in range(30)
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(s, (s,)) for s in range(30)]

    # Scores exercise: <0.1 (vetted out), [0.1, 0.3) (fails new_object_min_score),
    # [0.3, 0.5) (spawns/matches object, fails forced_min_score), >=0.5 (counts for forced).
    score_model = _ObsIdxScoreModel({0: 0.05, 1: 0.2, 2: 0.4, 3: 0.45, 4: 0.7, 5: 0.25, 6: 0.85, 7: 0.9})
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(10.0),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            Extendedness(),
            VettingStage(
                [
                    VettingStep("bern_gate", ConstantVettingModel(pass_rate=0.6)),
                    ReliabilityStep(score_model, min_score=0.1),
                ]
            ),
            BipartiteAssociation(radius=1.0, new_object_min_score=0.3),
            ObjectUpdate(),
            ForcedSelection(history_threshold=2, min_score=0.5),
            GaussianForced(),
        ],
        stamp_size=51,
    )
    batch_calls, _ = spy_stage_counts(monkeypatch, emu)

    res_b = emu.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    res_l = emu.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert len(batch_calls) == 9 and all(v == 1 for v in batch_calls.values())

    cat_b = _assemble_catalog(res_b, emu, info)
    cat_l = _assemble_catalog(res_l, emu, info)
    assert len(cat_b) > 0
    _assert_lsst_nested_catalog_parity(cat_b, cat_l)


def test_lsst_bit_identical_batch_composition_and_chunk_invariance(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    spy_stage_counts: Callable[..., tuple[dict[str, int], dict[str, int]]],
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_expand_object_state_equal: Callable[[NestedFrame, NestedFrame], None],
    assert_scene_results_equal: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LSSTAlertEmulator is bit-identical across M=1 vs 200-scene shuffled batch and batch_max_obs."""
    # Chronological visits with equal-MJD ties (visits 2 & 3) plus aging forced tail (visits 10 & 11).
    times = [
        60000.0,
        60002.0,
        60005.0,
        60005.0,
        60008.0,
        60012.0,
        60015.0,
        60025.0,
        60040.0,
        60100.0,
        60370.0,
        60400.0,
    ]
    filters = ["g", "r", "i", "z", "y", "u", "g", "r", "i", "z", "r", "g"]
    info = make_survey_info(
        name="lsst", n_visits=len(times), filters=filters, times=times, seeing=0.8, noise_err=10.0
    )
    sampler = KeyedSampler(seed=103, survey_name="lsst", obstable=info.obstable)

    rng = np.random.default_rng(103)
    n_scenes = 200
    rows = []
    for s in range(n_scenes):
        peak = 0.0 if s % 9 == 0 else float(rng.uniform(140.0, 700.0))
        # Vary per-scene visit lengths (4..12) so batch_max_obs in (1, 17, 65_536) hit distinct chunk splits.
        n_s = 4 + (s % 9)
        lc = [
            obs_dict(
                obs_idx=v,
                mjd=times[v],
                flux=(peak if times[v] <= 60040.0 else 0.0),
                band=filters[v],
            )
            for v in range(n_s)
        ]
        rows.append(comp_row(row_id=s, ra=179.8 + 0.002 * s, dec=-0.2 + 0.002 * (s % 50), lc=lc))
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)

    perm = rng.permutation(n_scenes).tolist()
    shuffled_entries = [(1000 + i, (i,)) for i in perm]
    emu = LSSTAlertEmulator(diff_noise_factor={"u": 1.2, "g": 1.1, "r": 1.0, "i": 1.05, "z": 1.15, "y": 1.25})
    batch_calls, loop_calls = spy_stage_counts(monkeypatch, emu)

    res_full = emu.run_scenes(
        ct,
        shuffled_entries,
        region=(0, 0),
        survey_info=info,
        sampler=sampler,
        batched=True,
        batch_max_obs=65_536,
    )
    # Confirm all 9 stages executed in batch and zero scenes fell back to ObjectUpdate.run.
    assert len(batch_calls) == 9 and all(v == 1 for v in batch_calls.values())
    assert loop_calls.get("ObjectUpdate", 0) == 0
    cat_full = _assemble_catalog(res_full, emu, info)

    # 1. Exact chunk-size invariance across batch_max_obs in (1, 17, 65_536).
    for max_obs in (1, 17):
        res_c = emu.run_scenes(
            ct,
            shuffled_entries,
            region=(0, 0),
            survey_info=info,
            sampler=sampler,
            batched=True,
            batch_max_obs=max_obs,
        )
        assert_scene_results_equal(res_c, res_full, exact=True)
        cat_c = _assemble_catalog(res_c, emu, info)
        assert_emulated_catalogs_equal(cat_c, cat_full)
        assert_expand_object_state_equal(cat_c, cat_full)

    # 2. Exact batch-composition invariance: M=1 target scenes alone vs embedded in 200-scene batch.
    by_sid = {r.scene_id: r for r in res_full}
    target_entries = shuffled_entries[:8]
    alone_results: list[SceneExecutionResult] = []
    for entry in target_entries:
        res_one = emu.run_scenes(ct, [entry], region=(0, 0), survey_info=info, sampler=sampler, batched=True)
        alone_results.append(res_one[0])
    embedded_results = [by_sid[sid] for sid, _ in target_entries]
    assert_scene_results_equal(alone_results, embedded_results, exact=True)
    cat_alone = _assemble_catalog(alone_results, emu, info)
    cat_emb = _assemble_catalog(embedded_results, emu, info)
    assert_emulated_catalogs_equal(cat_alone, cat_emb)
    assert_expand_object_state_equal(cat_alone, cat_emb)

    # 3. Non-monotonic ObsTable (times not sorted by obs_idx): build_component_table sorts by (mjd, obs_idx),
    #    so ALL stateful stages MUST run in batch and match batched=False!
    nc_times = [60005.0, 60000.0, 60002.0, 60002.0, 60010.0, 60008.0]
    nc_filters = ["g", "r", "i", "z", "g", "r"]
    nc_info = make_survey_info(
        name="lsst", n_visits=len(nc_times), filters=nc_filters, times=nc_times, seeing=0.8, noise_err=10.0
    )
    nc_sampler = KeyedSampler(seed=105, survey_name="lsst", obstable=nc_info.obstable)
    nc_rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.01 * s,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=v, mjd=nc_times[v], flux=320.0 + 15.0 * v, band=nc_filters[v])
                for v in range(len(nc_times))
            ],
        )
        for s in range(6)
    ]
    nc_ct = build_component_table({"SNIa": make_nested_frame(nc_rows)}, survey_idx=0)
    nc_entries = [(s, (s,)) for s in range(6)]
    for nc_emu in (
        LSSTAlertEmulator(),
        PipelineEmulator(
            [
                FriendsOfFriendsScenes(10.0),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                BipartiteAssociation(radius=1.0),
                ObjectUpdate(),
            ],
            stamp_size=51,
        ),
    ):
        nc_batch, nc_loop = spy_stage_counts(monkeypatch, nc_emu)
        rb_nc = nc_emu.run_scenes(
            nc_ct, nc_entries, region=(0, 0), survey_info=nc_info, sampler=nc_sampler, batched=True
        )
        expected_eager = [st.__class__.__name__ for st in nc_emu.stages[1:] if not st.on_demand]
        assert {n: nc_batch.get(n, 0) for n in expected_eager} == dict.fromkeys(expected_eager, 1)
        assert nc_loop.get("ObjectUpdate", 0) == 0
        rl_nc = nc_emu.run_scenes(
            nc_ct, nc_entries, region=(0, 0), survey_info=nc_info, sampler=nc_sampler, batched=False
        )
        assert_scene_results_equal(rb_nc, rl_nc, exact=False, rtol=1e-11, atol=1e-13)


def test_lsst_borders_parquet_hats_and_spawn_pool_parity(
    _mixed_lsst_sky: tuple[SurveyInfo, NestedFrame, ComponentTable, list[tuple[int, tuple[int, ...]]]],
    spawn_pool: ProcessPoolExecutor,
    tmp_path: Path,
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_parquet_matches_frame: Callable[..., None],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """Full LSSTAlertEmulator preserves border, spawn_pool, Parquet, HATS, and blinding invariance."""
    info, nf_all, _, _ = _mixed_lsst_sky
    # Reuse 50 isolated + 4 blended pairs (58 component rows) from the shared module-scoped sky.
    nf = pd.concat([nf_all.iloc[:50], nf_all.iloc[-8:]], ignore_index=True)
    emu_small = LSSTAlertEmulator(max_rows_per_region=15)
    emu_large = LSSTAlertEmulator(max_rows_per_region=500)

    cat_small = emulate_products(
        {"SNIa": nf}, info, emulators={"lsst": emu_small}, rng=104, progress_bar=False
    )["lsst"]
    cat_large = emulate_products(
        {"SNIa": nf}, info, emulators={"lsst": emu_large}, rng=104, progress_bar=False
    )["lsst"]
    assert len(cat_small) > 30
    assert_emulated_catalogs_equal(cat_small, cat_large, ignore_object_id_and_order=True)
    assert_catalog_blinded(cat_small)

    # Serial vs spawn_pool bit-identity.
    cat_pool = emulate_products(
        {"SNIa": nf},
        info,
        emulators={"lsst": emu_small},
        rng=104,
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(cat_pool, cat_small)

    # Parquet & HATS roundtrip bit-identity.
    pq_dir = tmp_path / "parquet_out"
    pq_paths = emulate_products(
        {"SNIa": nf},
        info,
        emulators={"lsst": emu_small},
        rng=104,
        output_path=pq_dir,
        output_format="parquet",
        progress_bar=False,
    )["lsst"]
    assert_parquet_matches_frame(pq_paths, cat_small, is_hats=False)

    hats_dir = tmp_path / "hats_out"
    hats_root = emulate_products(
        {"SNIa": nf},
        info,
        emulators={"lsst": emu_small},
        rng=104,
        output_path=hats_dir,
        output_format="hats",
        progress_bar=False,
    )["lsst"]
    hats_parquets = sorted((hats_root / "dataset").rglob("*.parquet"))
    assert len(hats_parquets) >= 1
    assert_parquet_matches_frame(hats_parquets, cat_small, is_hats=True)


def test_per_scene_chronology_fallback_preserves_invariant_4(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    spy_stage_counts: Callable[..., tuple[dict[str, int], dict[str, int]]],
    assert_scene_results_equal: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsorted ComponentTable sibling falls back per scene while chronological siblings stay exact."""
    times = [60000.0, 60002.0, 60005.0]
    filters = ["g", "r", "i"]
    info = make_survey_info(name="lsst", n_visits=3, filters=filters, times=times, seeing=0.8, noise_err=10.0)
    sampler = KeyedSampler(seed=111, survey_name="lsst", obstable=info.obstable)
    rows = [
        comp_row(
            row_id=s,
            ra=180.0 + 0.02 * s,
            dec=0.0,
            lc=[obs_dict(obs_idx=v, mjd=times[v], flux=320.0 + 20.0 * s, band=filters[v]) for v in range(3)],
        )
        for s in range(3)
    ]
    ct_sorted = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    # Reverse ONLY scene 2's observation order in a hand-built ComponentTable!
    obs_df = ct_sorted.observations.copy(deep=True)
    mask_s2 = obs_df["truth_id"] == 2
    obs_mixed = pd.concat([obs_df.loc[~mask_s2], obs_df.loc[mask_s2].iloc[::-1]], ignore_index=True)
    ct_mixed = ComponentTable(
        survey_idx=ct_sorted.survey_idx,
        components=ct_sorted.components,
        observations=obs_mixed,
        params=ct_sorted.params,
    )
    entries = [(0, (0,)), (1, (1,)), (2, (2,))]
    emu = LSSTAlertEmulator()
    batch_calls, loop_calls = spy_stage_counts(monkeypatch, emu)

    res_mixed_b = emu.run_scenes(
        ct_mixed, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True
    )
    snap_b, snap_l = dict(batch_calls), dict(loop_calls)
    res_mixed_l = emu.run_scenes(
        ct_mixed, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False
    )

    # All 9 stages ran run_batch; ONLY unsorted scene 2 (3 visits) fell back to stateful loop!
    assert snap_b.get("BipartiteAssociation", 0) == 1
    assert snap_b.get("ObjectUpdate", 0) == 1
    assert snap_b.get("ForcedSelection", 0) == 1
    assert snap_b.get("GaussianForced", 0) == 1
    assert snap_l.get("BipartiteAssociation", 0) == 3
    assert snap_l.get("ObjectUpdate", 0) == 3
    assert snap_l.get("ForcedSelection", 0) == 3
    assert snap_l.get("GaussianForced", 0) == 3

    # All 3 scenes match batched=False.
    assert_scene_results_equal(res_mixed_b, res_mixed_l, exact=False, rtol=1e-7, atol=1e-11)
    # Chronological siblings (scenes 0 & 1) remain BIT-IDENTICAL to M=1 isolated runs (Invariant 4)!
    for s_idx in (0, 1):
        res_iso = emu.run_scenes(
            ct_sorted, [entries[s_idx]], region=(0, 0), survey_info=info, sampler=sampler, batched=True
        )
        assert_scene_results_equal([res_mixed_b[s_idx]], res_iso, exact=True)


def test_post_stateful_vetting_disables_stateful_suffix_parity(
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_survey_info: Callable[..., SurveyInfo],
    make_counting_stage: Callable[..., Stage],
    assert_scene_results_equal: Callable[..., None],
) -> None:
    """Detection writers placed after stateful stages disable stateful suffix and preserve loop parity."""
    info = make_survey_info(
        name="lsst", n_visits=3, filters=["r", "g", "i"], times=[60000.0, 60001.0, 60002.0], noise_err=10.0
    )
    sampler = KeyedSampler(seed=112, survey_name="lsst", obstable=info.obstable)
    rows = [
        comp_row(
            row_id=0,
            ra=180.0,
            dec=0.0,
            lc=[
                obs_dict(obs_idx=0, mjd=60000.0, flux=300.0, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=310.0, band="g"),
                obs_dict(obs_idx=2, mjd=60002.0, flux=320.0, band="i"),
            ],
        )
    ]
    ct = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    entries = [(0, (0,))]

    # (a) Association -> ObjectUpdate -> VettingStage where visit 0 is filtered and visit 1 survives.
    syn_a = pd.DataFrame([_det_row(0, 0, 180.0, 0.0), _det_row(0, 1, 180.0, 0.0)])
    syn_a["local_object_id"] = syn_a["local_object_id"].astype(pd.Int64Dtype())
    vet_a = VettingStage([ReliabilityStep(_ObsIdxScoreModel({0: 0.1, 1: 0.9}), min_score=0.5)])
    cnt_a: dict[str, int] = {}
    emu_a = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_a),
            make_counting_stage(BipartiteAssociation, cnt_a, "assoc"),
            ObjectUpdate(),
            vet_a,
        ],
        stamp_size=51,
    )
    res_ab = emu_a.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    snap_a = dict(cnt_a)
    res_al = emu_a.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert snap_a.get("assoc_batch", 0) == 0
    assert int(res_ab[0].history.detections["obj_n_detections"].iloc[0]) == 1
    assert_scene_results_equal(res_ab, res_al, exact=True)

    # (b) Same pipeline with a 2" radius jump on visit 1 dropped by post-update VettingStage.
    syn_b = pd.DataFrame(
        [_det_row(0, 0, 180.0, 0.0), _det_row(0, 1, 180.0 + 2.0 / 3600.0, 0.0), _det_row(0, 2, 180.0, 0.0)]
    )
    syn_b["local_object_id"] = syn_b["local_object_id"].astype(pd.Int64Dtype())
    vet_b = VettingStage([ReliabilityStep(_ObsIdxScoreModel({0: 0.9, 1: 0.1, 2: 0.9}), min_score=0.5)])
    emu_b = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_b),
            BipartiteAssociation(radius=1.0),
            ObjectUpdate(),
            vet_b,
        ],
        stamp_size=51,
    )
    res_bb = emu_b.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    res_bl = emu_b.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert res_bb[0].objects is not None and len(res_bb[0].objects) == 2
    assert_scene_results_equal(res_bb, res_bl, exact=True)

    # (c) Stateless VettingStage placed BETWEEN Association and ObjectUpdate.
    cnt_c: dict[str, int] = {}
    emu_c = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_a),
            make_counting_stage(BipartiteAssociation, cnt_c, "assoc"),
            vet_a,
            ObjectUpdate(),
        ],
        stamp_size=51,
    )
    res_cb = emu_c.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    snap_c = dict(cnt_c)
    res_cl = emu_c.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert snap_c.get("assoc_batch", 0) == 0
    assert_scene_results_equal(res_cb, res_cl, exact=True)

    # (d) Batchable VettingStage declaring reads=("objects",) placed BETWEEN Association and ObjectUpdate
    #     must also disable the stateful suffix so a dropped 2" outlier still spawns object 1!
    class _ObjReadingReliabilityStep(ReliabilityStep):
        reads: tuple[str, ...] = ("objects",)

    vet_d = VettingStage(
        [_ObjReadingReliabilityStep(_ObsIdxScoreModel({0: 0.9, 1: 0.1, 2: 0.9}), min_score=0.5)]
    )
    cnt_d: dict[str, int] = {}
    emu_d = PipelineEmulator(
        [
            SceneStage(),
            _SyntheticDetectionsStage(syn_b),
            make_counting_stage(BipartiteAssociation, cnt_d, "assoc", radius=1.0),
            vet_d,
            ObjectUpdate(),
        ],
        stamp_size=51,
    )
    res_db = emu_d.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=True)
    snap_d = dict(cnt_d)
    res_dl = emu_d.run_scenes(ct, entries, region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert snap_d.get("assoc_batch", 0) == 0
    assert res_db[0].objects is not None and len(res_db[0].objects) == 2
    assert res_dl[0].objects is not None and len(res_dl[0].objects) == 2
    assert_scene_results_equal(res_db, res_dl, exact=True)
