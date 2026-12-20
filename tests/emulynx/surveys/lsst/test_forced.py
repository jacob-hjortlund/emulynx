"""Unit and acceptance-oracle tests for LSST ForcedSelection stage."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import PipelineOrderError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.stages import CandidatesStage, DetectionStage, SceneStage, Stage
from emulynx.surveys.lsst import BipartiteAssociation, ForcedSelection, ObjectUpdate
from emulynx.workspace import (
    STANDARD_CORE_COLUMNS,
    ProductSpec,
    VisitContext,
    Workspace,
    empty_detections_frame,
    empty_objects_frame,
)

_EXPECTED_TARGET_COLS = list(STANDARD_CORE_COLUMNS["forced_targets"])


def _assert_forced_targets_schema(df: pd.DataFrame) -> None:
    """Assert canonical forced_targets column names, order, dtypes, and RangeIndex."""
    assert list(df.columns) == _EXPECTED_TARGET_COLS
    assert df["scene_id"].dtype == np.dtype(np.int64)
    assert df["obs_idx"].dtype == np.dtype(np.int64)
    assert df["local_object_id"].dtype == np.dtype(np.int64)
    assert df["obj_ra"].dtype == np.dtype(np.float64)
    assert df["obj_dec"].dtype == np.dtype(np.float64)
    assert isinstance(df.index, pd.RangeIndex)
    assert df.index.start == 0 and df.index.step == 1


def test_forced_selection_constructor_and_rule6_build_check(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_detections: Callable[..., pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ForcedSelection validates params, enforces Rule 6 on detections.local_object_id, and pickles."""
    default = ForcedSelection()
    assert default.history_threshold == 2
    assert default.min_score == 0.5
    assert default.history_window == 360.0

    custom = ForcedSelection(history_threshold=1, min_score=-0.25, history_window=-0.0)
    assert custom.history_threshold == 1
    assert custom.min_score == -0.25
    assert custom.history_window == 0.0

    unbounded = ForcedSelection(history_threshold=3, min_score=0.8, history_window=math.inf)
    assert math.isinf(unbounded.history_window)

    with pytest.raises(AttributeError):
        default.history_threshold = 5  # type: ignore[misc]
    with pytest.raises(AttributeError):
        default.min_score = 0.1  # type: ignore[misc]
    with pytest.raises(AttributeError):
        default.history_window = 10.0  # type: ignore[misc]

    for bad_thr in (0, -1, True, False, np.bool_(True), 1.5, "2", None):
        with pytest.raises(ValueError, match="history_threshold"):
            ForcedSelection(history_threshold=bad_thr)  # type: ignore[arg-type]

    for bad_score in (float("nan"), math.inf, -math.inf, True, False, np.bool_(False), "0.5", None):
        with pytest.raises(ValueError, match="min_score"):
            ForcedSelection(min_score=bad_score)  # type: ignore[arg-type]

    for bad_win in (-1.0, -1e-9, float("nan"), -math.inf, True, False, np.bool_(True), "360", None):
        with pytest.raises(ValueError, match="history_window"):
            ForcedSelection(history_window=bad_win)  # type: ignore[arg-type]

    for stage in (default, custom, unbounded):
        rt = pickle.loads(pickle.dumps(stage))
        assert rt.history_threshold == stage.history_threshold
        assert rt.min_score == stage.min_score
        assert rt.history_window == stage.history_window

    # Rule 2/6: missing upstream objects or detections.local_object_id fails at build time.
    with pytest.raises(PipelineOrderError, match="objects"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), ForcedSelection()],
            stamp_size=51,
        )

    class _ObjectsOnlyStage(Stage):
        reads = ("detections",)
        writes: tuple[str | ProductSpec, ...] = ("objects",)
        provides_columns = {"objects": ("local_object_id", "ra", "dec")}

        def run(self, work: Workspace) -> None:
            work["objects"] = empty_objects_frame()

    with pytest.raises(PipelineOrderError, match="local_object_id"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), _ObjectsOnlyStage(), ForcedSelection()],
            stamp_size=51,
        )

    # Valid pipeline WITHOUT VettingStage compiles cleanly ("score" is optional).
    emu = PipelineEmulator(
        [
            SceneStage(),
            CandidatesStage(),
            DetectionStage(),
            BipartiteAssociation(),
            ObjectUpdate(),
            ForcedSelection(),
        ],
        stamp_size=51,
    )
    assert any(isinstance(st, ForcedSelection) for st in emu.stages)

    # Missing required object column raises ValueError.
    work_missing_col = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
    work_missing_col._products["objects"] = pd.DataFrame({"local_object_id": [0], "ra": [10.0]})
    work_missing_col._products["detections"] = make_lsst_detections(oids=[0], score=[0.9])
    with pytest.raises(ValueError, match="dec"):
        run_stage_in_workspace(work_missing_col, ForcedSelection(), 1)

    # Empty or None objects returns empty_forced_targets_frame() without reading work["detections"].
    orig_getitem = Workspace.__getitem__
    read_keys: list[str] = []

    def _spy_getitem(self: Workspace, key: str) -> Any:
        """Record workspace product key reads before delegating to ``Workspace.__getitem__``."""
        read_keys.append(key)
        return orig_getitem(self, key)

    with monkeypatch.context() as mp:
        mp.setattr(Workspace, "__getitem__", _spy_getitem)
        for empty_obj in (None, empty_objects_frame()):
            read_keys.clear()
            w = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
            w._products["objects"] = empty_obj
            w._products["detections"] = make_lsst_detections(oids=[0], score=[0.9])
            run_stage_in_workspace(w, ForcedSelection(), 1)
            assert read_keys == ["objects"]
            ft = w._get_internal("forced_targets")
            assert len(ft) == 0
            _assert_forced_targets_schema(ft)


def test_forced_selection_visit2_window_expiry_and_invalid_inputs(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """ForcedSelection starts on visit 2, turns off after window expiry, skips nulls, and rejects bad data."""
    # (a) Visit-2 start with post-ObjectUpdate coordinates, visit-3 boundary retention, visit-4/5 expiry.
    work = make_workspace(survey_info=simple_survey_info, seed=11)
    assoc = BipartiteAssociation(radius=1.0)
    updater = ObjectUpdate(history_window=360.0)
    selector = ForcedSelection(history_threshold=2, min_score=0.5, history_window=360.0)

    def _run_visit(obs_idx: int, mjd: float, det_df: pd.DataFrame) -> pd.DataFrame:
        visit = make_lsst_visit(obs_idx=obs_idx, mjd=mjd)
        work._clear_visit_products()
        work._set_visit(visit)
        work._products["detections"] = det_df
        run_stage_in_workspace(work, assoc, 1)
        run_stage_in_workspace(work, updater, 2)
        run_stage_in_workspace(work, selector, 3)
        ft = work._get_internal("forced_targets").copy(deep=True)
        work._append_visit_history(visit)
        return ft

    # Visit 1: 1st qualifying detection -> not yet selected (1 < 2).
    d1 = make_lsst_detections([10.0], [0.0], obs_idx=0, ra_err=[0.05], dec_err=[0.05], score=[0.9])
    ft1 = _run_visit(0, 60000.0, d1)
    _assert_forced_targets_schema(ft1)
    assert len(ft1) == 0

    # Visit 2: 2nd qualifying detection -> selected immediately with post-ObjectUpdate coords!
    d2 = make_lsst_detections(
        [10.0 + 0.2 / 3600.0], [0.1 / 3600.0], obs_idx=1, ra_err=[0.05], dec_err=[0.05], score=[0.8]
    )
    ft2 = _run_visit(1, 60010.0, d2)
    _assert_forced_targets_schema(ft2)
    assert len(ft2) == 1
    obj_after_v2 = work._get_internal("objects")
    assert int(ft2["scene_id"].iloc[0]) == 0
    assert int(ft2["obs_idx"].iloc[0]) == 1
    assert int(ft2["local_object_id"].iloc[0]) == 0
    assert float(ft2["obj_ra"].iloc[0]) == float(obj_after_v2["ra"].iloc[0])
    assert float(ft2["obj_dec"].iloc[0]) == float(obj_after_v2["dec"].iloc[0])
    # Confirm coordinates were updated away from visit-1 position.
    assert float(ft2["obj_ra"].iloc[0]) > 10.0
    assert float(ft2["obj_dec"].iloc[0]) > 0.0

    # Visit 3 (no detection, exact inclusive 360d boundary for visit 1): still selected (2 >= 2).
    ft3 = _run_visit(2, 60360.0, empty_detections_frame())
    _assert_forced_targets_schema(ft3)
    assert len(ft3) == 1
    assert int(ft3["obs_idx"].iloc[0]) == 2
    assert int(ft3["local_object_id"].iloc[0]) == 0

    # Visit 4 (mjd_1 + 361 = 60361.0): visit 1 aged out, only visit 2 in window (1 < 2) -> NOT selected.
    ft4 = _run_visit(3, 60361.0, empty_detections_frame())
    _assert_forced_targets_schema(ft4)
    assert len(ft4) == 0

    # Visit 5 (mjd_2 + 361 = 60371.0): both aged out (0 < 2) -> NOT selected.
    ft5 = _run_visit(4, 60371.0, empty_detections_frame())
    _assert_forced_targets_schema(ft5)
    assert len(ft5) == 0

    # Unbounded history_window=inf still selects at visit 5!
    work._set_visit(make_lsst_visit(obs_idx=4, mjd=60371.0))
    work._products["detections"] = empty_detections_frame()
    run_stage_in_workspace(work, ForcedSelection(history_window=math.inf), 3)
    ft_inf = work._get_internal("forced_targets")
    assert len(ft_inf) == 1
    assert int(ft_inf["local_object_id"].iloc[0]) == 0

    # (b) Null local_object_id skipped cleanly in both detections and history (Int64 pd.NA & all-NaN float64).
    w_null = make_workspace(survey_info=simple_survey_info, seed=13)
    hist = w_null._get_internal("history")
    objs = make_lsst_objects([0, 1], [10.0, 20.0], [0.0, 1.0], default_err=0.05)
    hist._append_visit(
        make_lsst_visit(obs_idx=0, mjd=60000.0),
        make_lsst_detections(oids=[pd.NA, 0, pd.NA], obs_idx=0, score=[0.95, 0.9, 0.95]),
        None,
        objs,
        scene_id=0,
    )
    w_null._set_visit(make_lsst_visit(obs_idx=1, mjd=60005.0))
    w_null._products["objects"] = objs
    w_null._products["detections"] = make_lsst_detections(
        oids=[pd.NA, 0, 1], obs_idx=1, score=[0.99, 0.85, 0.99]
    )
    run_stage_in_workspace(w_null, ForcedSelection(history_threshold=2, min_score=0.5), 1)
    ft_null = w_null._get_internal("forced_targets")
    assert ft_null["local_object_id"].tolist() == [0]

    # All-NaN float64 local_object_id in archived history skipped cleanly.
    w_fnull = make_workspace(survey_info=simple_survey_info, seed=14)
    hist_f = w_fnull._get_internal("history")
    hist_f._append_visit(
        make_lsst_visit(obs_idx=0, mjd=60000.0),
        make_lsst_detections(oids=[np.nan, np.nan], oid_dtype=np.float64, obs_idx=0, score=[0.9, 0.9]),
        None,
        objs,
        scene_id=0,
    )
    w_fnull._set_visit(make_lsst_visit(obs_idx=1, mjd=60005.0))
    w_fnull._products["objects"] = objs
    w_fnull._products["detections"] = make_lsst_detections(oids=[0], obs_idx=1, score=[0.9])
    run_stage_in_workspace(w_fnull, ForcedSelection(history_threshold=2, min_score=0.5), 1)
    assert len(w_fnull._get_internal("forced_targets")) == 0

    # (c) Boolean score rejected in current-visit detections (numpy bool & BooleanDtype) and history.
    for bool_scores in (
        np.array([True], dtype=np.bool_),
        pd.array([True], dtype=pd.BooleanDtype()),
    ):
        w_bool = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
        w_bool._products["objects"] = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)
        w_bool._products["detections"] = make_lsst_detections(oids=[pd.NA], obs_idx=0, score=bool_scores)
        with pytest.raises(ValueError, match="bool"):
            run_stage_in_workspace(w_bool, ForcedSelection(), 1)

    w_hbool = make_workspace(survey_info=simple_survey_info, seed=15)
    w_hbool._get_internal("history")._append_visit(
        make_lsst_visit(obs_idx=0, mjd=60000.0),
        make_lsst_detections(oids=[0], obs_idx=0, score=np.array([True], dtype=np.bool_)),
        None,
        make_lsst_objects([0], [10.0], [0.0], default_err=0.05),
        scene_id=0,
    )
    w_hbool._set_visit(make_lsst_visit(obs_idx=1, mjd=60001.0))
    w_hbool._products["objects"] = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)
    w_hbool._products["detections"] = empty_detections_frame()
    with pytest.raises(ValueError, match="bool"):
        run_stage_in_workspace(w_hbool, ForcedSelection(), 1)

    # (d) Duplicate objects["local_object_id"] raises ValueError.
    w_dup = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
    w_dup._products["objects"] = make_lsst_objects([1, 1], [10.0, 10.1], [0.0, 0.1], default_err=0.05)
    w_dup._products["detections"] = make_lsst_detections(oids=[1], obs_idx=0, score=[0.9])
    with pytest.raises(ValueError, match="unique"):
        run_stage_in_workspace(w_dup, ForcedSelection(), 1)


def test_forced_selection_score_cuts_missing_null_and_threshold1(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """ForcedSelection treats absent score as 1.0, rejects null/low scores, and sorts outputs."""
    objs = make_lsst_objects(
        [5, 2, 9, 1],
        [360.0, 42.0, -0.0, 180.0],
        [0.0, 90.0, -45.0, 10.0],
        default_err=0.05,
        index=[100, 200, 300, 400],
    )
    objs_orig = objs.copy(deep=True)

    # 1. Absent "score" column treated as 1.0: passes min_score=0.5 and 1.0, fails min_score=1.5.
    w_unvetted = make_workspace(survey_info=simple_survey_info, seed=21)
    w_unvetted._get_internal("history")._append_visit(
        make_lsst_visit(obs_idx=0, mjd=60000.0),
        make_lsst_detections(oids=[5, 2, 999], obs_idx=0),
        None,
        objs,
        scene_id=0,
    )
    w_unvetted._set_visit(make_lsst_visit(obs_idx=1, mjd=60001.0))
    w_unvetted._products["objects"] = objs
    w_unvetted._products["detections"] = make_lsst_detections(oids=[5, 2, 1], obs_idx=1, index=[10, 20, 30])

    run_stage_in_workspace(w_unvetted, ForcedSelection(history_threshold=2, min_score=0.5), 1)
    ft = w_unvetted._get_internal("forced_targets")
    _assert_forced_targets_schema(ft)
    # Ascending local_object_id order: [2, 5]; unknown oid 999 ignored; coords canonicalized!
    assert ft["local_object_id"].tolist() == [2, 5]
    assert ft["obj_ra"].tolist() == [0.0, 0.0]
    assert ft["obj_dec"].tolist() == [90.0, 0.0]

    # Exact boundary min_score=1.0 still passes absent score (= 1.0).
    run_stage_in_workspace(w_unvetted, ForcedSelection(history_threshold=2, min_score=1.0), 1)
    assert w_unvetted._get_internal("forced_targets")["local_object_id"].tolist() == [2, 5]

    # min_score=1.5 rejects absent score (= 1.0).
    run_stage_in_workspace(w_unvetted, ForcedSelection(history_threshold=2, min_score=1.5), 1)
    assert len(w_unvetted._get_internal("forced_targets")) == 0

    # Input objects not mutated.
    pd.testing.assert_frame_equal(objs, objs_orig, check_exact=True)

    # 2. Low score (0.3), NaN, +inf, -inf, and nullable Float64 pd.NA fail; exact 0.5 passes.
    w_scores = make_workspace(survey_info=simple_survey_info, seed=22)
    hist_s = w_scores._get_internal("history")
    hist_s._append_visit(
        make_lsst_visit(obs_idx=0, mjd=60000.0),
        make_lsst_detections(
            oids=[1, 2, 5, 9],
            obs_idx=0,
            score=pd.array([0.5, 0.3, pd.NA, np.inf], dtype=pd.Float64Dtype()),
        ),
        None,
        objs,
        scene_id=0,
    )
    w_scores._set_visit(make_lsst_visit(obs_idx=1, mjd=60005.0))
    w_scores._products["objects"] = objs
    w_scores._products["detections"] = make_lsst_detections(
        oids=[1, 2, 5, 9, 9],
        obs_idx=1,
        score=pd.array([0.5, 0.9, 0.9, -np.inf, np.nan], dtype=pd.Float64Dtype()),
    )
    run_stage_in_workspace(w_scores, ForcedSelection(history_threshold=2, min_score=0.5), 1)
    # Only oid=1 has 2 qualifying detections (0.5 and 0.5); oid=2 has 1 (0.3 failed),
    # oid=5 has 1 (pd.NA failed), and oid=9 has 0 (+inf, -inf, NaN all failed).
    assert w_scores._get_internal("forced_targets")["local_object_id"].tolist() == [1]

    # 3. history_threshold=1 selects immediately on visit 1 (1st qualifying detection).
    w_t1 = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
    w_t1._products["objects"] = make_lsst_objects([0], [15.0], [-5.0], default_err=0.05)
    w_t1._products["detections"] = make_lsst_detections(oids=[0], obs_idx=0, score=[0.5])
    run_stage_in_workspace(w_t1, ForcedSelection(history_threshold=1, min_score=0.5), 1)
    ft_t1 = w_t1._get_internal("forced_targets")
    _assert_forced_targets_schema(ft_t1)
    assert ft_t1["local_object_id"].tolist() == [0]
    assert ft_t1["obj_ra"].tolist() == [15.0]
    assert ft_t1["obj_dec"].tolist() == [-5.0]

    # Mutating returned forced_targets must not mutate input objects (CoW=0 and CoW=1 safe).
    ft_t1.loc[0, "local_object_id"] = 999
    assert int(w_t1._get_internal("objects")["local_object_id"].iloc[0]) == 0

    # 4. history_window=0.0 only counts exact visit_mjd detections.
    w_zero = make_workspace(survey_info=simple_survey_info, seed=23)
    w_zero._get_internal("history")._append_visit(
        make_lsst_visit(obs_idx=0, mjd=60000.0),
        make_lsst_detections(oids=[0], obs_idx=0, score=[0.9]),
        None,
        make_lsst_objects([0], [10.0], [0.0], default_err=0.05),
        scene_id=0,
    )
    w_zero._set_visit(make_lsst_visit(obs_idx=1, mjd=60001.0))
    w_zero._products["objects"] = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)
    w_zero._products["detections"] = make_lsst_detections(oids=[0], obs_idx=1, score=[0.9])
    run_stage_in_workspace(w_zero, ForcedSelection(history_threshold=2, history_window=0.0), 1)
    assert len(w_zero._get_internal("forced_targets")) == 0
    run_stage_in_workspace(w_zero, ForcedSelection(history_threshold=1, history_window=0.0), 1)
    assert w_zero._get_internal("forced_targets")["local_object_id"].tolist() == [0]
