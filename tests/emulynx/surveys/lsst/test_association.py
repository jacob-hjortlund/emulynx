"""Unit and acceptance-oracle tests for LSST association stages."""

from __future__ import annotations

import itertools
import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import angular_separation_arcsec
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import FWHM_TO_SIGMA, KeyedSampler, _sky_to_tangent_validated
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import DetectionStage, ObjectUpdateStage, SceneStage, Stage
from emulynx.surveys.lsst import (
    BipartiteAssociation,
    ForcedSelection,
    NearestNeighbourAssociation,
    ObjectUpdate,
)
from emulynx.surveys.lsst._common import _score_pass_mask, _score_pass_mask_array
from emulynx.tabular import GaussianCandidates, GaussianDetection
from emulynx.workspace import VisitContext, Workspace


def test_association_constructor_validation_and_properties(simple_survey_info: SurveyInfo) -> None:
    """Association stages validate constructor params, expose immutable properties, and pickle cleanly."""
    nn = NearestNeighbourAssociation()
    assert nn.radius == 1.0
    assert nn.new_object_min_score == 0.1
    assert nn.required_interaction_radius(simple_survey_info) == 1.0

    bp = BipartiteAssociation()
    assert bp.radius == 1.0
    assert bp.position_sigma_floor == 0.05
    assert bp.position_sigma_fallback == 0.2
    assert bp.new_object_min_score == 0.1
    assert bp.required_interaction_radius(simple_survey_info) == 1.0

    # Upper bound on BipartiteAssociation.radius accepts 89.999 deg and rejects 90 deg.
    bp_max = BipartiteAssociation(radius=89.999 * 3600.0)
    assert bp_max.radius == pytest.approx(89.999 * 3600.0)
    with pytest.raises(ValueError, match="radius"):
        BipartiteAssociation(radius=90.0 * 3600.0)

    # Read-only properties.
    with pytest.raises(AttributeError):
        nn.radius = 2.0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        bp.position_sigma_floor = 0.1  # type: ignore[misc]
    with pytest.raises(AttributeError):
        bp.position_sigma_fallback = 0.3  # type: ignore[misc]
    with pytest.raises(AttributeError):
        bp.new_object_min_score = 0.5  # type: ignore[misc]

    # Invalid parameters rejected cleanly.
    for bad_pos in (0.0, -1.0, float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(ValueError):
            NearestNeighbourAssociation(radius=bad_pos)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BipartiteAssociation(radius=bad_pos)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BipartiteAssociation(position_sigma_floor=bad_pos)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BipartiteAssociation(position_sigma_fallback=bad_pos)  # type: ignore[arg-type]

    for bad_score in (float("nan"), float("inf"), -float("inf"), True, "0.1"):
        with pytest.raises(ValueError):
            NearestNeighbourAssociation(new_object_min_score=bad_score)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BipartiteAssociation(new_object_min_score=bad_score)  # type: ignore[arg-type]

    # Pickling preserves exact configuration.
    nn_p = pickle.loads(pickle.dumps(NearestNeighbourAssociation(radius=2.5, new_object_min_score=0.3)))
    assert nn_p.radius == 2.5 and nn_p.new_object_min_score == 0.3
    bp_p = pickle.loads(
        pickle.dumps(
            BipartiteAssociation(
                radius=1.5,
                position_sigma_floor=0.04,
                position_sigma_fallback=0.25,
                new_object_min_score=-0.2,
            )
        )
    )
    assert bp_p.radius == 1.5
    assert bp_p.position_sigma_floor == 0.04
    assert bp_p.position_sigma_fallback == 0.25
    assert bp_p.new_object_min_score == -0.2


@pytest.mark.parametrize(
    "stage",
    [NearestNeighbourAssociation(), BipartiteAssociation(), ObjectUpdate(), ForcedSelection()],
)
def test_lsst_stages_malformed_workspace_validation(
    stage: Stage,
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """LSST stages reject missing visit, non-finite visit.mjd, and non-DataFrame objects/detections."""
    objs = make_lsst_objects([0], [10.0], [0.0])
    dets = make_lsst_detections([10.0], [0.0], oids=[0])

    work_no_visit = make_workspace(survey_info=simple_survey_info, visit=None)
    work_no_visit._products["objects"] = objs
    work_no_visit._products["detections"] = dets
    with pytest.raises(CompatibilityError, match="visit"):
        run_stage_in_workspace(work_no_visit, stage, 1)

    work_nan_mjd = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit(mjd=float("nan")))
    work_nan_mjd._products["objects"] = objs
    work_nan_mjd._products["detections"] = dets
    with pytest.raises(ValueError, match="mjd"):
        run_stage_in_workspace(work_nan_mjd, stage, 1)

    work_bad_obj = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
    work_bad_obj._products["objects"] = []
    work_bad_obj._products["detections"] = dets
    with pytest.raises(TypeError, match="DataFrame"):
        run_stage_in_workspace(work_bad_obj, stage, 1)

    work_bad_det = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
    work_bad_det._products["objects"] = objs
    work_bad_det._products["detections"] = []
    with pytest.raises(TypeError, match="DataFrame"):
        run_stage_in_workspace(work_bad_det, stage, 1)


@pytest.mark.parametrize("stage_cls", [NearestNeighbourAssociation, BipartiteAssociation])
def test_static_vs_jump_and_exact_boundary(
    stage_cls: type[NearestNeighbourAssociation] | type[BipartiteAssociation],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """Static source links into 1 object, large jump creates a 2nd, and <= radius boundary is exact."""
    stage = stage_cls(radius=1.0)

    # Empty detections initializes empty objects table cleanly.
    _, empty_obj = run_assoc(stage, make_lsst_detections([], []), None, mjd=60000.0)
    assert len(empty_obj) == 0 and "local_object_id" in empty_obj.columns

    # Visit 0: create initial object 0 at (180.0, 0.0).
    det0, obj0 = run_assoc(
        stage,
        make_lsst_detections([180.0], [0.0], ra_err=[0.05], dec_err=[0.05], score=[0.9]),
        None,
        mjd=60000.0,
        obs_idx=0,
    )
    assert det0 is not None and det0["local_object_id"].tolist() == [0]
    assert len(obj0) == 1 and int(obj0.loc[0, "local_object_id"]) == 0
    assert float(obj0.loc[0, "first_mjd"]) == 60000.0 and float(obj0.loc[0, "last_mjd"]) == 60000.0

    # Visit 1: static detection within 0.3" matches existing object 0 without mutating object row.
    det1, obj1 = run_assoc(
        stage,
        make_lsst_detections([180.0 + 0.3 / 3600.0], [0.0], ra_err=[0.05], dec_err=[0.05], score=[0.8]),
        obj0,
        mjd=60005.0,
        obs_idx=1,
    )
    assert det1 is not None and det1["local_object_id"].tolist() == [0]
    assert len(obj1) == 1
    assert float(obj1.loc[0, "ra"]) == 180.0 and float(obj1.loc[0, "last_mjd"]) == 60000.0

    # Visit 2: jump of 2.0" > 1.0" spawns object 1.
    det2, obj2 = run_assoc(
        stage,
        make_lsst_detections([180.0 + 2.0 / 3600.0], [0.0], ra_err=[0.06], dec_err=[0.07], score=[0.9]),
        obj1,
        mjd=60010.0,
        obs_idx=2,
    )
    assert det2 is not None and det2["local_object_id"].tolist() == [1]
    assert obj2["local_object_id"].tolist() == [0, 1]
    assert float(obj2.loc[1, "first_mjd"]) == 60010.0 and float(obj2.loc[1, "ra_err"]) == pytest.approx(0.06)

    # Exact inclusive boundary: radius == computed_sep matches; nextafter(computed_sep, 0.0) does not.
    ra_a, dec_a = 45.0, 20.0
    ra_b, dec_b = 45.00031, 20.00017
    computed_sep = float(angular_separation_arcsec(ra_a, dec_a, ra_b, dec_b))
    objs_bd = make_lsst_objects([7], [ra_a], [dec_a], ra_err=[0.05], dec_err=[0.05])
    dets_bd = make_lsst_detections([ra_b], [dec_b], ra_err=[0.05], dec_err=[0.05], score=[0.9])

    det_eq, obj_eq = run_assoc(stage_cls(radius=computed_sep), dets_bd, objs_bd)
    assert det_eq is not None and det_eq["local_object_id"].tolist() == [7]
    assert len(obj_eq) == 1

    det_below, obj_below = run_assoc(stage_cls(radius=math.nextafter(computed_sep, 0.0)), dets_bd, objs_bd)
    assert det_below is not None and det_below["local_object_id"].tolist() == [8]
    assert obj_below["local_object_id"].tolist() == [7, 8]


def test_nn_vs_bipartite_competing_pairs(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """NN greedily claims o1 for d1 leaving d2 unmatched, whereas Bipartite matches both d1->o1 and d2->o2."""
    # Geometry along equator (dec=0): o1 at 0.0", d1 at -0.1", d2 at +0.2", o2 at +0.7".
    # sep(d1, o1)=0.1", sep(d1, o2)=0.8" (<=1"), sep(d2, o1)=0.2", sep(d2, o2)=0.5".
    # d2's nearest object is o1 (0.2" < 0.5"), so NN offers (d1->o1, 0.1") and (d2->o1, 0.2") -> d2 unmatched.
    o_ra = [10.0, 10.0 + 0.7 / 3600.0]
    d_ra = [10.0 - 0.1 / 3600.0, 10.0 + 0.2 / 3600.0]
    objs = make_lsst_objects([0, 1], o_ra, [0.0, 0.0], ra_err=[0.05, 0.05], dec_err=[0.05, 0.05])
    dets = make_lsst_detections(d_ra, [0.0, 0.0], ra_err=[0.05, 0.05], dec_err=[0.05, 0.05], score=[0.9, 0.9])

    det_nn, obj_nn = run_assoc(NearestNeighbourAssociation(radius=1.0), dets, objs)
    assert det_nn is not None and det_nn["local_object_id"].tolist() == [0, 2]
    assert obj_nn["local_object_id"].tolist() == [0, 1, 2]

    for use_errs in (True, False):
        o_in = objs if use_errs else objs.drop(columns=["ra_err", "dec_err"])
        d_in = dets if use_errs else dets.drop(columns=["ra_err", "dec_err"])
        det_bp, obj_bp = run_assoc(BipartiteAssociation(radius=1.0), d_in, o_in)
        assert det_bp is not None and det_bp["local_object_id"].tolist() == [0, 1]
        assert obj_bp["local_object_id"].tolist() == [0, 1]


def test_bipartite_max_cardinality_all_positive_nll(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """BipartiteAssociation strictly maximizes cardinality even when every NLL edge cost is positive."""
    # With position_sigma_floor=2.0", 2*ln(2.0) = +1.3863 > 0 so every NLL edge cost is strictly positive.
    # Path graph d0 - o0 - d1 - o1: d0 at -0.9", o0 at 0.0", d1 at +0.1", o1 at +1.0" (radius=1.0").
    # Edges: (d0, o0)=0.9", (d1, o0)=0.1", (d1, o1)=0.9". (d0, o1)=1.9" > 1.0" (absent).
    # Unique size-2 matching is (d0->o0, d1->o1) even though both edges cost more than single edge (d1->o0).
    objs = make_lsst_objects(
        [10, 20],
        [50.0, 50.0 + 1.0 / 3600.0],
        [0.0, 0.0],
        ra_err=[0.1, 0.1],
        dec_err=[0.1, 0.1],
    )
    dets = make_lsst_detections(
        [50.0 - 0.9 / 3600.0, 50.0 + 0.1 / 3600.0],
        [0.0, 0.0],
        ra_err=[0.1, 0.1],
        dec_err=[0.1, 0.1],
        score=[0.9, 0.9],
    )
    det_bp, obj_bp = run_assoc(BipartiteAssociation(radius=1.0, position_sigma_floor=2.0), dets, objs)
    assert det_bp is not None and det_bp["local_object_id"].tolist() == [10, 20]
    assert len(obj_bp) == 2


def test_bipartite_partial_matching_and_float64_extreme_floor(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """Zero-big-M solver handles connected partial 3x3 (k*=2) and extreme 5e-10\" floor (Review Focus #1)."""
    # (a) Connected 3x3 cross component with max cardinality k*=2 < 3 (augmented-matrix fallback):
    # o0=(0,0), o1=(+0.91", 0), o2=(-0.84", 0); d0=(0, +0.85"), d1=(0, -0.92"), d2=(0, 0); radius=1.0".
    # Edges: d0-o0 (0.85"), d1-o0 (0.92"), d2-o0 (0.0"), d2-o1 (0.91"), d2-o2 (0.84").
    # Cross dists hypot(0.84, 0.85)=1.195" > 1.0", so {d0, d1} see only o0 & {o1, o2} see only d2 (k*=2).
    # Optimal size-2 matching is d0->o0 (0.85") and d2->o2 (0.84"), leaving d1 unmatched (new object id=3).
    objs_3x3 = make_lsst_objects(
        [0, 1, 2],
        [20.0, 20.0 + 0.91 / 3600.0, 20.0 - 0.84 / 3600.0],
        [0.0, 0.0, 0.0],
        ra_err=[5e-10, 5e-10, 5e-10],
        dec_err=[5e-10, 5e-10, 5e-10],
    )
    dets_3x3 = make_lsst_detections(
        [20.0, 20.0, 20.0],
        [0.85 / 3600.0, -0.92 / 3600.0, 0.0],
        ra_err=[5e-10, 5e-10, 5e-10],
        dec_err=[5e-10, 5e-10, 5e-10],
        score=[0.9, 0.9, 0.9],
    )
    # Test both angular-distance mode and extreme-floor NLL mode (cost ~ 1.4e18!).
    for stage, o_df, d_df in (
        (
            BipartiteAssociation(radius=1.0),
            objs_3x3.drop(columns=["ra_err", "dec_err"]),
            dets_3x3.drop(columns=["ra_err", "dec_err"]),
        ),
        (
            BipartiteAssociation(radius=1.0, position_sigma_floor=5e-10),
            objs_3x3,
            dets_3x3,
        ),
    ):
        det_out, obj_out = run_assoc(stage, d_df, o_df)
        assert det_out is not None
        assert det_out["local_object_id"].tolist() == [0, 3, 2]
        assert obj_out["local_object_id"].tolist() == [0, 1, 2, 3]

    # (b) Codex's 5e-10" floor counterexample (D ~ 1.5e18): must achieve full cardinality 3 ([2, 1, 0]).
    ra_det = [0.0 / 4096.0, 1.0 / 4096.0, 2.0 / 4096.0]
    ra_obj = [3.0 / 4096.0, 2.0 / 4096.0, 1.0 / 4096.0]
    objs_codex = make_lsst_objects(
        [0, 1, 2],
        ra_obj,
        [0.0, 0.0, 0.0],
        ra_err=[5e-10, 5e-10, 5e-10],
        dec_err=[5e-10, 5e-10, 5e-10],
    )
    dets_codex = make_lsst_detections(
        ra_det,
        [0.0, 0.0, 0.0],
        ra_err=[5e-10, 5e-10, 5e-10],
        dec_err=[5e-10, 5e-10, 5e-10],
        score=[0.9, 0.9, 0.9],
    )
    det_c, obj_c = run_assoc(
        BipartiteAssociation(radius=1.0, position_sigma_floor=5e-10), dets_codex, objs_codex
    )
    assert det_c is not None
    assert det_c["local_object_id"].tolist() == [2, 1, 0]
    assert len(obj_c) == 3

    # (c) Rectangular 4x3 partial matching (k*=2 < min(4, 3)): 3 dets on N/S arms only see o0,
    # while center det sees o0, o1, o2 -> optimal size-2 matches closest arm det to o0 & center to o2.
    dets_4x3 = make_lsst_detections(
        [20.0, 20.0, 20.0, 20.0],
        [0.85 / 3600.0, -0.92 / 3600.0, 0.80 / 3600.0, 0.0],
        score=[0.9, 0.9, 0.9, 0.9],
    )
    det_rect, obj_rect = run_assoc(
        BipartiteAssociation(radius=1.0),
        dets_4x3,
        objs_3x3.drop(columns=["ra_err", "dec_err"]),
    )
    assert det_rect is not None
    # d2 (0.80" north) -> o0; d3 (0,0) -> o2 (-0.84"); d1 (-0.92" south) & d0 (+0.85" north) spawn 3, 4.
    assert det_rect["local_object_id"].tolist() == [4, 3, 0, 2]
    assert obj_rect["local_object_id"].tolist() == [0, 1, 2, 3, 4]

    # (d) Mixed-uncertainty partial 3x3 (k*=2) regression (Codex #1): obj0 has 0.2" error while
    # obj1/obj2 & all dets have tiny floor errors (1e-5" and 5e-10"). Rectangular zero-big-M fallback
    # solves instantaneously without stalling and matches (d0->o1, d1->o0), leaving d2 unmatched (id=3).
    for floor in (1e-5, 5e-10):
        objs_mix = make_lsst_objects(
            [0, 1, 2],
            [20.0, 20.0 - 0.84 / 3600.0, 20.0 + 0.91 / 3600.0],
            [0.0, 0.0, 0.0],
            ra_err=[0.2, floor, floor],
            dec_err=[0.2, floor, floor],
        )
        dets_mix = make_lsst_detections(
            [20.0, 20.0 + 0.01 / 3600.0, 20.0 + 0.01 / 3600.0],
            [0.0, -0.85 / 3600.0, 0.92 / 3600.0],
            ra_err=[floor, floor, floor],
            dec_err=[floor, floor, floor],
            score=[0.9, 0.9, 0.9],
        )
        det_m, obj_m = run_assoc(
            BipartiteAssociation(radius=1.0, position_sigma_floor=floor), dets_mix, objs_mix
        )
        assert det_m is not None
        assert det_m["local_object_id"].tolist() == [1, 0, 3]
        assert obj_m["local_object_id"].tolist() == [0, 1, 2, 3]


def test_bipartite_option_b_per_component_nll_vs_distance_and_fallback(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """Per-component Option B keeps clusters independent and handles disjoint valid axes on NLL."""
    # (a) Two clusters 3" apart in one scene (radius=1.0"):
    # Cluster 1 (near ra=30 deg) has NO valid errors (all NaN) -> uses linear distance sum(d),
    # whereas NLL with uniform isotropic errors uses quadratic sum(d^2):
    # o0=(0, 0), o1=(0.5", 0), d0=(0, 0), d1=(-0.4", 0.3") -> d_00=0, d_01=0.5, d_10=0.5, d_11=0.9487".
    # Pairing A (d0->o0, d1->o1): sum d = 0.9487 < 1.0 (distance wins); sum d^2 = 0.90 > 0.50.
    # Pairing B (d0->o1, d1->o0): sum d = 1.0; sum d^2 = 0.50 (NLL wins).
    c1_o_ra = [30.0, 30.0 + 0.5 / 3600.0]
    c1_o_dec = [0.0, 0.0]
    c1_d_ra = [30.0, 30.0 - 0.4 / 3600.0]
    c1_d_dec = [0.0, 0.3 / 3600.0]

    # Cluster 2 (3" East) has identical geometry with valid 0.1" errors -> uses NLL -> Pairing B ([3, 2]).
    shift = 3.0 / 3600.0
    c2_o_ra = [x + shift for x in c1_o_ra]
    c2_d_ra = [x + shift for x in c1_d_ra]

    stage = BipartiteAssociation(radius=1.0, position_sigma_floor=0.05, position_sigma_fallback=0.2)

    # Run Cluster 1 alone -> linear distance picks Pairing A ([0, 1]).
    det_c1_alone, _ = run_assoc(
        stage,
        make_lsst_detections(c1_d_ra, c1_d_dec, ra_err=[np.nan, np.nan], dec_err=[np.nan, np.nan]),
        make_lsst_objects([0, 1], c1_o_ra, c1_o_dec, ra_err=[np.nan, np.nan], dec_err=[np.nan, np.nan]),
    )
    assert det_c1_alone is not None and det_c1_alone["local_object_id"].tolist() == [0, 1]

    # Run Cluster 1 + Cluster 2 together -> Cluster 1 keeps [0, 1] (distance), Cluster 2 picks [3, 2] (NLL).
    det_both, _ = run_assoc(
        stage,
        make_lsst_detections(
            c1_d_ra + c2_d_ra,
            c1_d_dec + c1_d_dec,
            ra_err=[np.nan, np.nan, 0.1, 0.1],
            dec_err=[np.nan, np.nan, 0.1, 0.1],
        ),
        make_lsst_objects(
            [0, 1, 2, 3],
            c1_o_ra + c2_o_ra,
            c1_o_dec + c1_o_dec,
            ra_err=[np.nan, np.nan, 0.1, 0.1],
            dec_err=[np.nan, np.nan, 0.1, 0.1],
        ),
    )
    assert det_both is not None and det_both["local_object_id"].tolist() == [0, 1, 3, 2]

    # If detections have usable errors but objects do NOT, component falls back to linear distance ([0, 1]).
    det_no_obj_err, _ = run_assoc(
        stage,
        make_lsst_detections(c1_d_ra, c1_d_dec, ra_err=[0.1, 0.1], dec_err=[0.1, 0.1]),
        make_lsst_objects([0, 1], c1_o_ra, c1_o_dec, ra_err=[0.0, -0.1], dec_err=[np.nan, 0.0]),
    )
    assert det_no_obj_err is not None and det_no_obj_err["local_object_id"].tolist() == [0, 1]

    # (b) Single connected component with disjoint valid-axis rows + missing-error endpoints:
    # d0 has ra_err=0.01" only (dec_err=NaN); d1 has dec_err=0.01" only; d2 has (0.0, -0.1).
    # o0 has ra_err=0.01" only (dec_err=NaN); o1 has dec_err=0.01" only; o2 has (NaN, NaN).
    # Both sides have >=1 valid ra_err and >=1 valid dec_err, so all edges stay on NLL (fallback=0.2",
    # floor=0.05"). Place all 3 dets and 3 objs within 0.8" of ra=60 deg and check brute-force NLL.
    o_ra_b = [60.0 + x / 3600.0 for x in (0.0, 0.25, 0.45)]
    o_dec_b = [y / 3600.0 for y in (0.0, 0.20, -0.15)]
    d_ra_b = [60.0 + x / 3600.0 for x in (0.18, 0.05, 0.42)]
    d_dec_b = [y / 3600.0 for y in (0.02, 0.22, -0.10)]
    o_re = [0.01, np.nan, np.nan]
    o_de = [np.nan, 0.01, np.nan]
    d_re = [0.01, np.nan, 0.0]
    d_de = [np.nan, 0.01, -0.1]

    def _eff(v: float) -> float:
        return v if (math.isfinite(v) and v > 0.0) else 0.2

    nll_mat = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            dx, dy = _sky_to_tangent_validated(
                np.array([d_ra_b[i]]), np.array([d_dec_b[i]]), np.array([o_ra_b[j]]), np.array([o_dec_b[j]])
            )
            sr = max(math.hypot(_eff(d_re[i]), _eff(o_re[j])), 0.05)
            sd = max(math.hypot(_eff(d_de[i]), _eff(o_de[j])), 0.05)
            nll_mat[i, j] = (
                0.5 * ((float(dx[0]) / sr) ** 2 + (float(dy[0]) / sd) ** 2) + math.log(sr) + math.log(sd)
            )

    best_perm = min(itertools.permutations(range(3)), key=lambda p: sum(nll_mat[i, p[i]] for i in range(3)))
    det_disj, _ = run_assoc(
        stage,
        make_lsst_detections(d_ra_b, d_dec_b, ra_err=d_re, dec_err=d_de),
        make_lsst_objects([0, 1, 2], o_ra_b, o_dec_b, ra_err=o_re, dec_err=o_de),
    )
    assert det_disj is not None and det_disj["local_object_id"].tolist() == list(best_perm)

    # (c) 1-to-2 fast path verifies + ln(sigma_ra) + ln(sigma_dec) log-determinant term:
    # d0 at (0, 0) with err=0.05" sees o0 at (0, 0) with err=0.5" (NLL = 2*ln(0.5025) = -1.38)
    # and o1 at (0.05", 0) with err=0.05" (NLL = 0.25 + 2*ln(0.0707) = -5.05) -> picks o1 despite dx > 0!
    det_1to2, _ = run_assoc(
        stage,
        make_lsst_detections([70.0], [0.0], ra_err=[0.05], dec_err=[0.05]),
        make_lsst_objects(
            [0, 1], [70.0, 70.0 + 0.05 / 3600.0], [0.0, 0.0], ra_err=[0.5, 0.05], dec_err=[0.5, 0.05]
        ),
    )
    assert det_1to2 is not None and det_1to2["local_object_id"].tolist() == [1]


@pytest.mark.parametrize("stage_cls", [NearestNeighbourAssociation, BipartiteAssociation])
def test_dense_vs_ckdtree_candidate_parity_seam_and_poles(
    stage_cls: type[NearestNeighbourAssociation] | type[BipartiteAssociation],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense (<=256) and cKDTree (>256) paths produce bit-identical results across RA seam and poles."""
    import emulynx.surveys.lsst.association as assoc_mod

    rng = np.random.default_rng(2026)
    # Build 20 objects and 20 detections (400 pairs > 256) spanning RA 0/360 seam, near-pole, and exact poles.
    o_ra_seam = (359.9999 + np.linspace(0.0, 0.0003, 8)) % 360.0
    o_dec_seam = np.linspace(-0.0001, 0.0001, 8)
    o_ra_pole = np.linspace(0.0, 315.0, 8)
    o_dec_pole = np.full(8, 89.999)
    o_ra_exact = np.array([0.0, 45.0, 120.0, 180.0])
    o_dec_exact = np.array([90.0, -90.0, 89.9985, -89.9985])

    o_ra = np.concatenate([o_ra_seam, o_ra_pole, o_ra_exact])
    o_dec = np.concatenate([o_dec_seam, o_dec_pole, o_dec_exact])
    d_ra = (o_ra + rng.uniform(-0.35, 0.35, size=20) / 3600.0) % 360.0
    d_dec = np.clip(o_dec + rng.uniform(-0.35, 0.35, size=20) / 3600.0, -90.0, 90.0)
    # Keep exact poles with non-zero RA to verify canonicalization parity.
    d_ra[16], d_dec[16] = 273.0, 90.0
    d_ra[17], d_dec[17] = 15.0, -90.0

    err = np.full(20, 0.08, dtype=np.float64)
    objs = make_lsst_objects(list(range(20)), o_ra.tolist(), o_dec.tolist(), ra_err=err, dec_err=err)
    dets = make_lsst_detections(d_ra.tolist(), d_dec.tolist(), ra_err=err, dec_err=err, score=[0.9] * 20)
    stage = stage_cls(radius=1.0)

    # Default threshold=256 uses cKDTree for 20x20=400 pairs.
    det_tree, obj_tree = run_assoc(stage, dets, objs)
    # Force dense path on the exact same 20x20 input.
    monkeypatch.setattr(assoc_mod, "_DENSE_PAIR_LIMIT", 10_000)
    det_dense, obj_dense = run_assoc(stage, dets, objs)
    assert det_tree is not None and det_dense is not None
    pd.testing.assert_frame_equal(det_tree, det_dense)
    pd.testing.assert_frame_equal(obj_tree, obj_dense)
    # Exact poles matched objects 16 and 17.
    assert int(det_tree.loc[16, "local_object_id"]) == 16
    assert int(det_tree.loc[17, "local_object_id"]) == 17

    # NearestNeighbourAssociation supports radius > 180 deg (matching exact antipodes).
    if stage_cls is NearestNeighbourAssociation:
        det_anti, _ = run_assoc(
            NearestNeighbourAssociation(radius=200.0 * 3600.0),
            make_lsst_detections([190.0], [0.0]),
            make_lsst_objects([42], [10.0], [0.0]),
        )
        assert det_anti is not None and det_anti["local_object_id"].tolist() == [42]


@pytest.mark.parametrize("stage_cls", [NearestNeighbourAssociation, BipartiteAssociation])
def test_canonical_tie_breaking_and_row_permutation_invariance(
    stage_cls: type[NearestNeighbourAssociation] | type[BipartiteAssociation],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """Canonical tie-breaking produces identical matches and new object IDs under all row permutations."""
    stage = stage_cls(radius=1.0)

    # (a) Exact symmetric 2x2 tie square (d0, d1 at (0, +/-0.2"), o0, o1 at (+/-0.2", 0)):
    # All 4 pairwise distances are identical sqrt(2)*0.2". Verify every permutation of detections AND objects
    # produces the exact same detection-tag -> local_object_id mapping!
    base_objs = make_lsst_objects(
        [10, 20],
        [40.0 - 0.2 / 3600.0, 40.0 + 0.2 / 3600.0],
        [0.0, 0.0],
        ra_err=[0.05, 0.05],
        dec_err=[0.05, 0.05],
    )
    base_dets = make_lsst_detections(
        [40.0, 40.0],
        [-0.2 / 3600.0, 0.2 / 3600.0],
        ra_err=[0.05, 0.05],
        dec_err=[0.05, 0.05],
        extra={"tag": ["south", "north"]},
    )
    ref_map: dict[str, int] | None = None
    for d_perm in itertools.permutations(range(2)):
        for o_perm in itertools.permutations(range(2)):
            d_sub = base_dets.iloc[list(d_perm)].set_axis([15, 3])
            o_sub = base_objs.iloc[list(o_perm)].set_axis([9, 2])
            d_out, _ = run_assoc(stage, d_sub, o_sub)
            assert d_out is not None
            # Surviving detections preserve input row order with clean 0-based RangeIndex.
            assert list(d_out.index) == [0, 1]
            assert d_out["tag"].tolist() == [base_dets.loc[i, "tag"] for i in d_perm]
            cur_map = dict(zip(d_out["tag"].tolist(), d_out["local_object_id"].tolist(), strict=True))
            if ref_map is None:
                ref_map = cur_map
            else:
                assert cur_map == ref_map

    # (b) NN equal-distance tie: 1 det equidistant to o0=5 and o1=2 -> picks smaller local_object_id (2).
    if stage_cls is NearestNeighbourAssociation:
        det_eq_obj, _ = run_assoc(
            stage,
            make_lsst_detections([10.0], [0.0]),
            make_lsst_objects([5, 2], [10.0 - 0.3 / 3600.0, 10.0 + 0.3 / 3600.0], [0.0, 0.0]),
        )
        assert det_eq_obj is not None and det_eq_obj["local_object_id"].tolist() == [2]

    # (c) Coincident detections carrying distinct tabular draw keys / snr / score:
    # 1 existing object at (75.0, 0.0) + 3 coincident detections at (75.0, 0.0) -> 1 matches object 0,
    # other 2 spawn new objects 1 and 2 in strict canonical key order under ALL 6 row permutations!
    coinc_dets = make_lsst_detections(
        [75.0, 75.0, 75.0],
        [0.0, 0.0, 0.0],
        snr=[15.0, float("nan"), 20.0],
        score=[0.9, 0.8, 0.7],
        extra={
            "_draw_cell_i": np.array([1, 0, 1], dtype=np.int64),
            "_draw_cell_j": np.array([0, 0, 0], dtype=np.int64),
            "_draw_slot": np.array([1, 0, 0], dtype=np.int64),
            "tag": ["c101", "c000", "c100"],
        },
    )
    coinc_obj = make_lsst_objects([0], [75.0], [0.0])
    # Canonical order by (_draw_cell_i, _draw_cell_j, _draw_slot): c000 -> 0, c100 -> 1, c101 -> 2.
    expected_coinc = {"c000": 0, "c100": 1, "c101": 2}
    for perm in itertools.permutations(range(3)):
        d_out, o_out = run_assoc(stage, coinc_dets.iloc[list(perm)], coinc_obj)
        assert d_out is not None
        got = dict(zip(d_out["tag"].tolist(), d_out["local_object_id"].tolist(), strict=True))
        assert got == expected_coinc
        assert o_out["local_object_id"].tolist() == [0, 1, 2]

    # (d) Coincident keyless detections break ties by (-snr, -score) with NaN sorting after all finite values.
    keyless_dets = make_lsst_detections(
        [75.0, 75.0, 75.0, 75.0],
        [0.0, 0.0, 0.0, 0.0],
        snr=[float("nan"), 10.0, 10.0, 25.0],
        score=[0.9, 0.5, 0.8, 0.4],
        extra={"tag": ["nan_snr", "snr10_s05", "snr10_s08", "snr25"]},
    )
    # Canonical order: snr25 -> 0, snr10_s08 -> 1, snr10_s05 -> 2, nan_snr -> 3.
    expected_keyless = {"snr25": 0, "snr10_s08": 1, "snr10_s05": 2, "nan_snr": 3}
    for k_perm in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]):
        d_out, _ = run_assoc(stage, keyless_dets.iloc[k_perm], None)
        assert d_out is not None
        assert (
            dict(zip(d_out["tag"].tolist(), d_out["local_object_id"].tolist(), strict=True))
            == expected_keyless
        )

    # (e) Coincident detections with image draw keys (_peak_px_i, _peak_px_j) break ties canonically.
    img_dets = make_lsst_detections(
        [75.0, 75.0],
        [0.0, 0.0],
        extra={
            "_peak_px_i": np.array([12, 8], dtype=np.int64),
            "_peak_px_j": np.array([5, 9], dtype=np.int64),
            "tag": ["px12", "px8"],
        },
    )
    for img_perm in ([0, 1], [1, 0]):
        d_out, _ = run_assoc(stage, img_dets.iloc[img_perm], None)
        assert d_out is not None
        assert dict(zip(d_out["tag"].tolist(), d_out["local_object_id"].tolist(), strict=True)) == {
            "px8": 0,
            "px12": 1,
        }


def test_new_object_score_gating_missing_null_bool_and_extra_object_cols(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_assoc: Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]],
) -> None:
    """Score gating handles absent/null/non-finite/bool scores, matched bypass, depletion, and extra cols."""
    # Direct _score_pass_mask_array and _score_pass_mask unit checks.
    np.testing.assert_array_equal(
        _score_pass_mask_array(None, None, min_score=0.5, context="test", n_rows=3),
        np.array([True, True, True]),
    )
    np.testing.assert_array_equal(
        _score_pass_mask_array(None, None, min_score=1.5, context="test", n_rows=2),
        np.array([False, False]),
    )
    np.testing.assert_array_equal(
        _score_pass_mask_array(
            np.array([0.8, 0.9, float("nan"), float("inf"), -float("inf")], dtype=np.float64),
            np.array([True, False, True, True, True], dtype=np.bool_),
            min_score=0.5,
            context="test",
            n_rows=5,
        ),
        np.array([True, False, False, False, False]),
    )
    with pytest.raises(ValueError, match="bool"):
        _score_pass_mask_array(np.array([True, False]), None, min_score=0.5, context="test", n_rows=2)
    with pytest.raises(ValueError, match="bool"):
        _score_pass_mask(
            pd.DataFrame({"score": pd.array([True, pd.NA], dtype=pd.BooleanDtype())}),
            min_score=0.5,
            context="test",
        )
    # Object array with masked-out pd.NA succeeds cleanly.
    np.testing.assert_array_equal(
        _score_pass_mask_array(
            np.array([0.8, pd.NA], dtype=object),
            np.array([True, False], dtype=np.bool_),
            min_score=0.5,
            context="test",
            n_rows=2,
        ),
        np.array([True, False]),
    )

    # Absent "score" column treated as 1.0: passes min_score=0.1, fails min_score=1.5 (full depletion).
    det_no_score = make_lsst_detections([10.0, 10.01], [0.0, 0.0], snr=[12.0, 8.0])
    d_pass, o_pass = run_assoc(BipartiteAssociation(radius=1.0, new_object_min_score=0.1), det_no_score, None)
    assert d_pass is not None and d_pass["local_object_id"].tolist() == [0, 1] and len(o_pass) == 2

    d_depl, o_depl = run_assoc(BipartiteAssociation(radius=1.0, new_object_min_score=1.5), det_no_score, None)
    assert d_depl is not None and len(d_depl) == 0
    assert d_depl["local_object_id"].dtype == pd.Int64Dtype()
    assert "snr" in d_depl.columns and len(o_depl) == 0

    # Matched low-score & NaN-score detections stay kept; unmatched low/null/NaN/inf scores are dropped;
    # unmatched high-score creates new object while preserving extra int64/uint64/BooleanDtype object cols!
    big_i64 = (1 << 60) + 7
    big_u64 = (1 << 63) + 9
    objs_extra = make_lsst_objects(
        [0, 1],
        [10.0, 10.01],
        [0.0, 0.0],
        extra={
            "tag_i64": np.array([big_i64, big_i64 + 1], dtype=np.int64),
            "tag_u64": np.array([big_u64, big_u64 + 1], dtype=np.uint64),
            "flag": pd.array([True, False], dtype=pd.BooleanDtype()),
        },
    )
    orig_objs_snapshot = objs_extra.copy(deep=True)
    dets_mixed = make_lsst_detections(
        [10.0, 10.01, 10.02, 10.03, 10.04, 10.05, 10.06],
        [0.0] * 7,
        score=pd.array([0.01, pd.NA, 0.05, pd.NA, float("inf"), -float("inf"), 0.5], dtype=pd.Float64Dtype()),
        extra={"tag": ["m_low", "m_na", "u_low", "u_na", "u_pinf", "u_ninf", "u_ok"]},
        index=[10, 20, 30, 40, 50, 60, 70],
    )
    orig_dets_snapshot = dets_mixed.copy(deep=True)
    d_mix, o_mix = run_assoc(
        BipartiteAssociation(radius=1.0, new_object_min_score=0.1), dets_mixed, objs_extra
    )
    assert d_mix is not None
    assert d_mix["tag"].tolist() == ["m_low", "m_na", "u_ok"]
    assert d_mix["local_object_id"].tolist() == [0, 1, 2]
    assert d_mix["local_object_id"].dtype == pd.Int64Dtype()
    assert list(d_mix.index) == [0, 1, 2]

    # Extra columns preserved via _safe_concat_frames without precision loss, and inputs unmutated.
    assert o_mix["local_object_id"].tolist() == [0, 1, 2]
    assert int(o_mix.loc[0, "tag_i64"]) == big_i64 and pd.isna(o_mix.loc[2, "tag_i64"])
    assert int(o_mix.loc[0, "tag_u64"]) == big_u64 and pd.isna(o_mix.loc[2, "tag_u64"])
    assert o_mix.loc[0, "flag"] is np.bool_(True) or o_mix.loc[0, "flag"] is True
    assert pd.isna(o_mix.loc[2, "flag"])
    pd.testing.assert_frame_equal(objs_extra, orig_objs_snapshot)
    pd.testing.assert_frame_equal(dets_mixed, orig_dets_snapshot)

    # Boolean "score" column raises ValueError.
    with pytest.raises(ValueError, match="score"):
        run_assoc(
            NearestNeighbourAssociation(),
            make_lsst_detections([10.0], [0.0], score=pd.Series([True], dtype=np.bool_)),
            None,
        )

    # Duplicate objects["local_object_id"] raises ValueError.
    with pytest.raises(ValueError, match="unique"):
        run_assoc(
            BipartiteAssociation(),
            make_lsst_detections([10.0], [0.0]),
            make_lsst_objects([5, 5], [10.0, 10.01], [0.0, 0.0]),
        )


def test_association_cross_stage_interaction_radius_in_pipeline(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """PipelineEmulator enforces FoF interaction_radius >= detection + association radii."""
    info = make_survey_info("lsst_assoc_check", n_visits=2, pixel_scale=0.2, seeing=0.8)

    for assoc_stage in (BipartiteAssociation(radius=1.0), NearestNeighbourAssociation(radius=1.0)):
        # deblend=True -> only association radius (1.0") contributes; stamp_size=2 -> 0.283".
        emu_too_small = PipelineEmulator(
            [
                FriendsOfFriendsScenes(interaction_radius=0.5),
                GaussianCandidates(),
                GaussianDetection(deblend=True),
                assoc_stage,
            ],
            stamp_size=2,
        )
        with pytest.raises(CompatibilityError, match=type(assoc_stage).__name__):
            emu_too_small.check_compatibility(info)

        emu_exact = PipelineEmulator(
            [
                FriendsOfFriendsScenes(interaction_radius=1.0),
                GaussianCandidates(),
                GaussianDetection(deblend=True),
                assoc_stage,
            ],
            stamp_size=2,
        )
        emu_exact.check_compatibility(info)

    # LSST defaults: interaction_radius=10.0", footprint_grow_nsigma=2.4, association_radius=1.0",
    # stamp_size=51, pixel_scale=0.2" -> requires 4.8*max_psf_sigma + 1.0 <= 10.0 (max_psf_sigma <= 1.875").
    lsst_default_emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            GaussianCandidates(),
            GaussianDetection(footprint_grow_nsigma=2.4, deblend=False),
            BipartiteAssociation(radius=1.0),
        ],
        stamp_size=51,
    )
    info_ok = make_survey_info("lsst_ok", n_visits=1, pixel_scale=0.2, seeing=1.874 / FWHM_TO_SIGMA)
    lsst_default_emu.check_compatibility(info_ok)

    info_bad = make_survey_info("lsst_bad", n_visits=1, pixel_scale=0.2, seeing=1.88 / FWHM_TO_SIGMA)
    with pytest.raises(CompatibilityError) as exc_info:
        lsst_default_emu.check_compatibility(info_bad)
    msg = str(exc_info.value)
    assert "GaussianDetection" in msg and "BipartiteAssociation" in msg and "obs_idx=0" in msg


def test_bipartite_multi_visit_pipeline_run_scene_integration(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., Any],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Multi-visit PipelineEmulator.run_scene integrates BipartiteAssociation and ObjectUpdateStage."""

    class _ScriptedDetections(DetectionStage):
        reads = ("components",)
        writes = ("detections",)

        def run(self, work: Workspace) -> None:
            assert work.visit is not None
            if work.visit.obs_idx == 0:
                work["detections"] = make_lsst_detections(
                    [180.0, 180.01],
                    [0.0, 0.0],
                    obs_idx=0,
                    ra_err=[0.05, 0.05],
                    dec_err=[0.05, 0.05],
                    snr=[15.0, 6.0],
                    score=[0.9, 0.05],
                )
            else:
                work["detections"] = make_lsst_detections(
                    [180.0 + 0.2 / 3600.0, 180.02],
                    [0.0, 0.0],
                    obs_idx=1,
                    ra_err=[0.05, 0.05],
                    dec_err=[0.05, 0.05],
                    snr=[12.0, 10.0],
                    score=[0.02, 0.8],
                )

    emu = PipelineEmulator(
        [
            SceneStage(),
            _ScriptedDetections(),
            BipartiteAssociation(radius=1.0, new_object_min_score=0.1),
            ObjectUpdateStage(),
        ],
        stamp_size=51,
    )
    nf = make_nested_frame(
        [
            comp_row(
                row_id=0,
                ra=180.0,
                dec=0.0,
                lc=[
                    obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r"),
                    obs_dict(obs_idx=1, mjd=60005.0, flux=120.0, band="g"),
                ],
            )
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    sampler = KeyedSampler(
        seed=7, survey_name=simple_survey_info.survey_name, obstable=simple_survey_info.obstable
    )
    res = emu.run_scene(ct, scene_id=0, region=(0, 0), survey_info=simple_survey_info, sampler=sampler)

    assert res.objects is not None
    assert res.objects["local_object_id"].tolist() == [0, 1]
    assert res.objects["n_detections"].tolist() == [2, 1]
    assert res.objects["first_mjd"].tolist() == [60000.0, 60005.0]
    assert res.objects["last_mjd"].tolist() == [60005.0, 60005.0]
    hist_det = res.history.detections
    assert len(hist_det) == 3
    assert hist_det["local_object_id"].tolist() == [0, 0, 1]
