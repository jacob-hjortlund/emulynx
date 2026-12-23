"""Unit tests for emulynx.stages base classes and public ObsTable compatibility checks."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError, WorkspaceAccessError
from emulynx.pipeline_emulator import PipelineEmulator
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
    ScienceAndDifferenceStage,
    Stage,
    StaticLightStage,
    TemplatesStage,
    _unique_obstable_filters,
    _validate_obstable_float_col,
)
from emulynx.workspace import ColumnSpec, GaussianPSFModel, VisitContext, Workspace


def test_base_stage_defaults_and_resolve_columns(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
) -> None:
    """Base Stage exposes clean defaults, resolve_columns override hook, and NotImplementedError run()."""
    base = Stage()
    assert base.scope == "visit" and base.on_demand is False
    assert base.reads == () and base.writes == () and base.columns == ()
    assert base.provides_columns == {} and base.reads_columns == {}
    assert base.params == {} and base.group_invariant_params == {}
    assert base.resolve_columns(stamp_size=51) == ()

    base.check_compatibility(
        simple_survey_info, stamp_size=51, output_path=None, group_cols={}, class_labels=()
    )
    base.finalize_region([], stage_dir=None, region=(0, 0))

    work = make_workspace(survey_info=simple_survey_info, seed=11)
    with pytest.raises(NotImplementedError):
        base.run(work)

    class _StampStage(Stage):
        writes = ("detections",)

        def resolve_columns(self, *, stamp_size: int) -> tuple[ColumnSpec, ...]:
            return (ColumnSpec("diff_stamp", "detection", pa.list_(pa.float32(), stamp_size * stamp_size)),)

    resolved = _StampStage().resolve_columns(stamp_size=11)
    assert len(resolved) == 1 and resolved[0].dtype == pd.ArrowDtype(pa.list_(pa.float32(), 121))


def test_scene_stage_validation_grouping_and_run_rejection(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
) -> None:
    """SceneStage validates args, assigns singleton scene labels, and forbids run(work)."""
    ss = SceneStage(max_rows_per_region=50_000, margin=12.5)
    assert ss.scope == "survey" and ss.on_demand is False
    assert ss.max_rows_per_region == 50_000 and ss.margin == 12.5 and ss.max_order == 10

    ss_ord = SceneStage(max_order=4)
    assert ss_ord.max_order == 4
    assert pickle.loads(pickle.dumps(ss_ord)).max_order == 4

    labels = ss.group(np.array([10.0, 20.0, 30.0]), np.array([-5.0, 0.0, 5.0]))
    assert labels.dtype == np.int64
    np.testing.assert_array_equal(labels, np.array([0, 1, 2], dtype=np.int64))
    empty = ss.group(np.array([], dtype=np.float64), np.array([], dtype=np.float64))
    assert empty.shape == (0,) and empty.dtype == np.int64

    with pytest.raises(ValueError):
        ss.group(np.array([[10.0]]), np.array([[0.0]]))
    with pytest.raises(ValueError):
        ss.group(np.array([10.0, 20.0]), np.array([0.0]))

    for bad_max in (0, -10, True, 1.5):
        with pytest.raises(ValueError):
            SceneStage(max_rows_per_region=bad_max)  # type: ignore[arg-type]
    for bad_margin in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            SceneStage(margin=bad_margin)  # type: ignore[arg-type]
    for bad_order in (-1, 11, True, 2.5):
        with pytest.raises(ValueError):
            SceneStage(max_order=bad_order)  # type: ignore[arg-type]

    work = make_workspace(survey_info=simple_survey_info, seed=11)
    with pytest.raises(WorkspaceAccessError):
        ss.run(work)


def test_all_twelve_base_stage_classes_metadata_pickle_and_minimal_run(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """All 13 base stage classes match spec declarations, pickle cleanly, and execute minimally."""
    all_stages: list[Stage] = [
        SceneStage(),
        PSFStage(),
        StaticLightStage(),
        CandidatesStage(),
        DetectionStage(),
        TemplatesStage(),
        ScienceAndDifferenceStage(),
        MeasurementStage(),
        BaseVettingStage(),
        AssociationStage(),
        ObjectUpdateStage(),
        ForcedSelectionStage(),
        ForcedPhotometryStage(),
    ]
    for st in all_stages:
        assert type(pickle.loads(pickle.dumps(st))) is type(st)

    assert PSFStage.scope == "scene" and PSFStage.reads == () and PSFStage.writes == ("psf",)
    assert StaticLightStage.scope == "scene" and StaticLightStage.on_demand is True
    assert TemplatesStage.scope == "visit" and TemplatesStage.on_demand is True
    assert ScienceAndDifferenceStage.scope == "visit" and ScienceAndDifferenceStage.on_demand is True
    assert ScienceAndDifferenceStage.reads == ("template",)
    assert ScienceAndDifferenceStage.writes == (
        "science_image",
        "warped_template",
        "matched_template",
        "difference_image",
    )
    assert ObjectUpdateStage.reads_columns == {
        "detections": ("local_object_id",),
        "objects": ("local_object_id",),
    }
    assert ForcedSelectionStage.reads == ("objects", "history")

    work = make_workspace(survey_info=simple_survey_info, seed=11)
    initial_psf = work._get_internal("psf")
    assert isinstance(initial_psf, GaussianPSFModel)

    run_stage_in_workspace(work, PSFStage(), 1)
    assert work._get_internal("psf") is initial_psf
    run_stage_in_workspace(work, StaticLightStage(), 2)
    assert work._get_internal("static_light") is None

    work._set_visit(VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None))
    run_stage_in_workspace(work, CandidatesStage(), 3)
    assert len(work._get_internal("candidates")) == 0
    run_stage_in_workspace(work, DetectionStage(), 4)
    assert len(work._get_internal("detections")) == 0
    run_stage_in_workspace(work, TemplatesStage(), 5)
    assert work._get_internal("template") is None
    run_stage_in_workspace(work, ScienceAndDifferenceStage(), 6)
    assert (
        work._get_internal("science_image") is None
        and work._get_internal("warped_template") is None
        and work._get_internal("matched_template") is None
        and work._get_internal("difference_image") is None
    )
    run_stage_in_workspace(work, MeasurementStage(), 7)
    run_stage_in_workspace(work, BaseVettingStage(), 8)
    run_stage_in_workspace(work, AssociationStage(), 9)
    assert len(work._get_internal("objects")) == 0
    run_stage_in_workspace(work, ObjectUpdateStage(), 10)
    run_stage_in_workspace(work, ForcedSelectionStage(), 11)
    assert len(work._get_internal("forced_targets")) == 0
    run_stage_in_workspace(work, ForcedPhotometryStage(), 12)
    assert len(work._get_internal("forced")) == 0


def test_association_stage_and_object_update_stage_non_contiguous_indices(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """AssociationStage and ObjectUpdateStage track objects across visits with filtered indices."""
    work = make_workspace(survey_info=simple_survey_info, seed=11)
    assoc, updater = AssociationStage(), ObjectUpdateStage()

    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    work._set_visit(v0)
    work._products["detections"] = pd.DataFrame(
        {
            "scene_id": [0, 0],
            "obs_idx": [0, 0],
            "ra": [180.0, 180.001],
            "dec": [0.0, 0.001],
            "ra_err": [0.02, 0.03],
            "dec_err": [0.02, 0.03],
            "snr": [12.0, 8.0],
        },
        index=[4, 9],
    )
    run_stage_in_workspace(work, assoc, 1)
    assert list(work._get_internal("detections")["local_object_id"]) == [0, 1]
    assert list(work._get_internal("objects")["local_object_id"]) == [0, 1]
    assert list(work._get_internal("objects")["n_detections"]) == [1, 1]
    assert list(work._get_internal("objects")["first_mjd"]) == [60000.0, 60000.0]

    run_stage_in_workspace(work, updater, 2)
    work._append_visit_history(v0)
    work._clear_visit_products()

    # Visit 1: object 0 gets a 2nd detection -> n_detections/last_mjd update, first position kept
    v1 = VisitContext(1, 60005.0, "g", 0.2, 0.0, 0.4, None)
    work._set_visit(v1)
    work._products["detections"] = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [1],
            "ra": [180.0005],
            "dec": [0.0005],
            "ra_err": [0.05],
            "dec_err": [0.05],
            "snr": [15.0],
            "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
        },
        index=[17],
    )
    run_stage_in_workspace(work, updater, 2)

    obj1 = work._get_internal("objects")
    row0 = obj1.loc[obj1["local_object_id"] == 0].iloc[0]
    row1 = obj1.loc[obj1["local_object_id"] == 1].iloc[0]
    assert int(row0["n_detections"]) == 2 and int(row1["n_detections"]) == 1
    assert float(row0["first_mjd"]) == pytest.approx(60000.0)
    assert float(row0["last_mjd"]) == pytest.approx(60005.0)
    assert float(row0["ra"]) == pytest.approx(180.0) and float(row0["dec"]) == pytest.approx(0.0)

    # Visit 2: AssociationStage preserves existing 64-bit uint64 object columns when adding new objects
    big_u64 = (1 << 63) + 1
    objs_u64 = obj1.copy()
    objs_u64["tag_u64"] = pd.Series([big_u64, big_u64 + 1], dtype=np.uint64)
    work._products["objects"] = objs_u64
    work._set_visit(VisitContext(2, 60010.0, "i", 0.2, 0.0, 0.3, None))
    work._products["detections"] = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [2], "ra": [180.002], "dec": [0.002], "snr": [9.0]}, index=[31]
    )
    run_stage_in_workspace(work, assoc, 1)
    objs_v2 = work._get_internal("objects")
    assert list(objs_v2["local_object_id"]) == [0, 1, 2]
    assert int(objs_v2["tag_u64"].iloc[0]) == big_u64 and pd.isna(objs_v2["tag_u64"].iloc[2])

    # ObjectUpdateStage rejects boolean local_object_id instead of casting True -> 1
    work._products["detections"] = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [2], "ra": [180.0], "dec": [0.0], "local_object_id": [True]}
    )
    with pytest.raises(ValueError, match="local_object_id"):
        run_stage_in_workspace(work, updater, 2)


def test_object_update_stage_handles_minimal_and_nullable_objects(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """ObjectUpdateStage initializes missing summary columns and handles nullable Int64 counts."""
    work = make_workspace(survey_info=simple_survey_info, seed=11)
    updater = ObjectUpdateStage()
    work._set_visit(VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None))

    work._products["objects"] = pd.DataFrame(
        {"scene_id": [0, 0], "local_object_id": [0, 1], "ra": [180.0, 180.01], "dec": [0.0, 0.0]},
        index=[4, 9],
    )
    work._products["detections"] = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [0],
            "ra": [180.0],
            "dec": [0.0],
            "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
        },
        index=[7],
    )
    run_stage_in_workspace(work, updater, 2)
    out = work._get_internal("objects")
    assert list(out["n_detections"]) == [1, 0]
    assert float(out["first_mjd"].iloc[0]) == pytest.approx(60000.0) and np.isnan(out["first_mjd"].iloc[1])
    assert "ra_err" in out.columns and "dec_err" in out.columns

    work._products["objects"] = pd.DataFrame(
        {
            "scene_id": [0, 0],
            "local_object_id": [0, 1],
            "ra": [180.0, 180.01],
            "dec": [0.0, 0.0],
            "n_detections": pd.array([pd.NA, pd.NA], dtype=pd.Int64Dtype()),
            "first_mjd": pd.array([pd.NA, pd.NA], dtype=pd.Float64Dtype()),
            "last_mjd": pd.array([pd.NA, pd.NA], dtype=pd.Float64Dtype()),
        }
    )
    run_stage_in_workspace(work, updater, 2)
    assert list(work._get_internal("objects")["n_detections"]) == [1, 0]

    # Untouched objects.n_detections rejects overflowing UInt64, non-int float, and bool
    for bad_ndet in (
        pd.array([1, (1 << 63) + 1], dtype=pd.UInt64Dtype()),
        pd.Series([1.0, 3.7], dtype=np.float64),
        pd.Series([True, False], dtype=bool),
    ):
        work._products["objects"] = pd.DataFrame(
            {
                "scene_id": [0, 0],
                "local_object_id": [0, 1],
                "ra": [180.0, 180.01],
                "dec": [0.0, 0.0],
                "n_detections": bad_ndet,
            }
        )
        with pytest.raises(ValueError, match="n_detections"):
            run_stage_in_workspace(work, updater, 2)


def test_object_update_stage_fast_path_precision_nan_duplicates_and_isolation(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """ObjectUpdateStage pins 1-object fast path, >2**53 Int64, NaN MJD, duplicates, and non-mutation."""
    big_a, big_b = (1 << 60) + 1, (1 << 60) + 3
    updater = ObjectUpdateStage()
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60005.0, "g", 0.2, 0.0, 0.4, None)
    v_nan = VisitContext(2, float("nan"), "i", 0.2, 0.0, 0.4, None)

    # 1-object match + live-input non-mutation + history accumulation
    work = make_workspace(survey_info=simple_survey_info, visit=v0, seed=11)
    live_obj = pd.DataFrame(
        {
            "scene_id": [0],
            "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype()),
            "ra": [180.0],
            "dec": [0.0],
            "n_detections": np.array([0], dtype=np.int64),
            "first_mjd": np.array([np.nan], dtype=np.float64),
            "last_mjd": np.array([np.nan], dtype=np.float64),
        }
    )
    work._products["objects"] = live_obj
    work._products["detections"] = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [0], "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype())}
    )
    run_stage_in_workspace(work, updater, 2)
    assert int(live_obj.loc[0, "n_detections"]) == 0 and "ra_err" not in live_obj.columns
    out0 = work._get_internal("objects")
    assert int(out0.loc[0, "n_detections"]) == 1 and float(out0.loc[0, "first_mjd"]) == 60000.0
    work._append_visit_history(v0)

    # 1-object unmatched ID still initializes missing coords and validates n_detections
    work._set_visit(v1)
    work._products["objects"] = pd.DataFrame(
        {"scene_id": [0], "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype())}
    )
    work._products["detections"] = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [1], "local_object_id": pd.array([big_b], dtype=pd.Int64Dtype())}
    )
    run_stage_in_workspace(work, updater, 2)
    out_unmatched = work._get_internal("objects")
    assert int(out_unmatched.loc[0, "n_detections"]) == 0
    assert {"ra", "dec", "ra_err", "dec_err"}.issubset(out_unmatched.columns)
    work._products["objects"] = pd.DataFrame(
        {
            "scene_id": [0],
            "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype()),
            "n_detections": pd.Series([True], dtype=bool),
        }
    )
    with pytest.raises(ValueError, match="n_detections"):
        run_stage_in_workspace(work, updater, 2)

    # 1-object match with history + NaN MJD propagation (finite history + NaN current)
    work._set_visit(v_nan)
    work._products["objects"] = out0.copy()
    work._products["detections"] = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [2], "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype())}
    )
    run_stage_in_workspace(work, updater, 2)
    out_nan = work._get_internal("objects")
    assert int(out_nan.loc[0, "n_detections"]) == 2
    assert math.isnan(float(out_nan.loc[0, "first_mjd"])) and math.isnan(float(out_nan.loc[0, "last_mjd"]))
    work._append_visit_history(v_nan)

    # Multi-object: NA + valid detection, repeated current IDs, history-only untouched, duplicate last-wins
    work2 = make_workspace(survey_info=simple_survey_info, visit=v0, seed=11)
    work2._products["detections"] = pd.DataFrame(
        {
            "scene_id": [0, 0],
            "obs_idx": [0, 0],
            "local_object_id": pd.array([big_a, big_b], dtype=pd.Int64Dtype()),
        }
    )
    work2._append_visit_history(v0)
    work2._set_visit(v1)
    work2._products["objects"] = pd.DataFrame(
        {
            "scene_id": [0, 0, 0],
            "local_object_id": pd.array([big_a, big_a, big_b], dtype=pd.Int64Dtype()),
            "ra": [1.0, 2.0, 3.0],
            "dec": [0.0, 0.0, 0.0],
            "n_detections": [1, 1, 9],
            "first_mjd": [60000.0, 60000.0, 59999.0],
            "last_mjd": [60000.0, 60000.0, 59999.0],
        }
    )
    work2._products["detections"] = pd.DataFrame(
        {
            "scene_id": [0, 0, 0],
            "obs_idx": [1, 1, 1],
            "local_object_id": pd.array([pd.NA, big_a, big_a], dtype=pd.Int64Dtype()),
            "mjd": [60005.0, 60005.0, 60006.0],
        }
    )
    run_stage_in_workspace(work2, updater, 2)
    out2 = work2._get_internal("objects")
    # Row 0 (earlier duplicate of big_a) & Row 2 (history-only big_b) stay untouched; Row 1 updates
    assert list(out2["n_detections"]) == [1, 3, 9]
    assert float(out2.loc[1, "first_mjd"]) == pytest.approx(60000.0)
    assert float(out2.loc[1, "last_mjd"]) == pytest.approx(60006.0)
    assert float(out2.loc[2, "first_mjd"]) == pytest.approx(59999.0)


def test_obstable_compatibility_hazards_and_precedence() -> None:
    """Public check_compatibility and float-col validator enforce real ObsTable hazards cleanly."""
    emu = PipelineEmulator([SceneStage()], stamp_size=51)
    base_row = pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]})
    empty_df = pd.DataFrame(
        {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=object),
        }
    )

    def _info(obs: ObsTable) -> SurveyInfo:
        return SurveyInfo(obs, passbands=None, noise_model=None, survey_name="none", validate=False)

    # Unused band ignored; column-over-survey_values & psf_footprint-over-seeing precedence
    emu.check_compatibility(_info(ObsTable(base_row, pixel_scale={"r": 0.2, "u": -1.0}, survey_name="test")))
    emu.check_compatibility(
        _info(ObsTable(base_row.assign(pixel_scale=[0.2]), pixel_scale={"r": True}, survey_name="test"))
    )
    emu.check_compatibility(
        _info(
            ObsTable(
                base_row, pixel_scale=0.2, psf_footprint={"r": 25.0}, seeing={"r": True}, survey_name="test"
            )
        )
    )

    # 0-row per-band dict max, empty dict, and populated column max
    obs_empty_dict = ObsTable(empty_df, pixel_scale={"r": 0.2, "g": 0.3}, survey_name="test")
    emu.check_compatibility(_info(obs_empty_dict))
    assert _validate_obstable_float_col(
        obs_empty_dict, "pixel_scale", survey_name="test", min_val=0.0, strict_min=True
    ) == pytest.approx(0.3)
    assert (
        _validate_obstable_float_col(
            ObsTable(empty_df, pixel_scale={}, survey_name="test"),
            "pixel_scale",
            survey_name="test",
            min_val=0.0,
            strict_min=True,
        )
        is None
    )
    pop_col = ObsTable(
        pd.DataFrame(
            {
                "ra": [1.0, 2.0],
                "dec": [-90.0, 90.0],
                "time": [60000.0, 60001.0],
                "filter": ["r", "g"],
                "pixel_scale": [0.2, 0.4],
            }
        ),
        survey_name="test",
    )
    emu.check_compatibility(_info(pop_col))
    assert _validate_obstable_float_col(
        pop_col, "pixel_scale", survey_name="test", min_val=0.0, strict_min=True
    ) == pytest.approx(0.4)

    # Populated per-band mapping without filter column raises CompatibilityError
    class _NoFilterTable:
        def __len__(self) -> int:
            return 1

        def __contains__(self, key: str) -> bool:
            return key == "pixel_scale"

        def __getitem__(self, key: str) -> dict[str, float]:
            assert key == "pixel_scale"
            return {"r": 0.2}

    with pytest.raises(CompatibilityError, match="filter"):
        _validate_obstable_float_col(
            _NoFilterTable(), "pixel_scale", survey_name="test", min_val=0.0, strict_min=True
        )

    # Missing required col, per-band dict bool/missing-band, bad rotation, bad PSF dict, bad column values
    for bad_obs, match in (
        (ObsTable(base_row, survey_name="test"), "pixel_scale"),
        (ObsTable(base_row, pixel_scale={"r": True}, survey_name="test"), "pixel_scale"),
        (ObsTable(base_row, pixel_scale={"g": 0.2}, survey_name="test"), "missing filter"),
        (ObsTable(base_row, pixel_scale=np.float32(0.2), survey_name="test"), "pixel_scale"),
        (ObsTable(base_row.assign(pixel_scale=[0.0]), survey_name="test"), "pixel_scale"),
        (
            ObsTable(
                pd.DataFrame(
                    {
                        "ra": [1.0, 2.0],
                        "dec": [0.0, 0.0],
                        "time": [60000.0, 60001.0],
                        "filter": ["r", "r"],
                        "pixel_scale": pd.Series([0.2, pd.NA], dtype=pd.Float64Dtype()),
                    }
                ),
                survey_name="test",
            ),
            "pixel_scale",
        ),
        (
            ObsTable(base_row.assign(pixel_scale=pd.Series([True], dtype=bool)), survey_name="test"),
            "pixel_scale",
        ),
        (ObsTable(base_row, pixel_scale=0.2, rotation={"r": True}, survey_name="test"), "rotation"),
        (
            ObsTable(
                base_row.assign(rotation=pd.Series([True], dtype=object)), pixel_scale=0.2, survey_name="test"
            ),
            "rotation",
        ),
        (ObsTable(base_row, pixel_scale=0.2, psf_footprint={"r": True}, survey_name="test"), "psf_footprint"),
        (ObsTable(base_row, pixel_scale=0.2, seeing={"r": True}, survey_name="test"), "seeing"),
        (ObsTable(empty_df, pixel_scale=-0.2, survey_name="test"), "pixel_scale"),
    ):
        with pytest.raises(CompatibilityError, match=match):
            emu.check_compatibility(_info(bad_obs))

    # Upfront dec bounds [-90, 90] enforcement via PipelineEmulator.check_compatibility
    oob_dec = ObsTable(base_row, pixel_scale=0.2, survey_name="test")
    oob_dec._table["dec"] = [95.0]
    with pytest.raises(CompatibilityError, match="dec"):
        emu.check_compatibility(_info(oob_dec))


def test_stage_required_interaction_radius_and_scene_stage_check_noop(
    simple_survey_info: SurveyInfo,
) -> None:
    """Base Stage defaults required_interaction_radius to 0.0 and base SceneStage check is a no-op."""
    stage = Stage()
    assert stage.required_interaction_radius(simple_survey_info) == 0.0
    assert stage.required_interaction_radius(simple_survey_info, stamp_size=51) == 0.0

    scene_stage = SceneStage()
    scene_stage.check_interaction_radius(100.0, survey_info=simple_survey_info)
    scene_stage.check_interaction_radius(
        100.0,
        survey_info=simple_survey_info,
        details=(("MockStage (stage 1)", 100.0),),
    )


def test_stage_required_image_cutout_size_default() -> None:
    """Base Stage defaults required_image_cutout_size to 0."""
    assert Stage().required_image_cutout_size(stamp_size=51) == 0


def test_stage_requires_output_path_enforcement(simple_survey_info: SurveyInfo, tmp_path: Path) -> None:
    """Stage.requires_output_path defaults False and rejects output_path=None even without super()."""
    assert Stage().requires_output_path is False

    class _FileWritingStage(Stage):
        requires_output_path = True

    direct = _FileWritingStage()
    with pytest.raises(CompatibilityError, match="output_path"):
        direct.check_compatibility(simple_survey_info, output_path=None)
    direct.check_compatibility(simple_survey_info, output_path=tmp_path)

    emu = PipelineEmulator([SceneStage(), direct], stamp_size=51)
    with pytest.raises(CompatibilityError, match="output_path"):
        emu.check_compatibility(simple_survey_info, output_path=None)
    emu.check_compatibility(simple_survey_info, output_path=tmp_path)

    calls: list[str] = []

    class _OverridingFileWritingStage(Stage):
        requires_output_path = True

        def check_compatibility(
            self,
            survey_info: SurveyInfo,
            *,
            stamp_size: int | None = None,
            output_path: Path | None = None,
            group_cols: object = None,
            class_labels: object = None,
        ) -> None:
            _ = (survey_info, stamp_size, output_path, group_cols, class_labels)
            calls.append("custom")

    emu_override = PipelineEmulator([SceneStage(), _OverridingFileWritingStage()], stamp_size=51)
    with pytest.raises(CompatibilityError, match="output_path"):
        emu_override.check_compatibility(simple_survey_info, output_path=None)
    assert calls == ["custom"]
    emu_override.check_compatibility(simple_survey_info, output_path=tmp_path)
    assert calls == ["custom", "custom"]


def test_unique_obstable_filters_series_scalar_and_hazards(monkeypatch: pytest.MonkeyPatch) -> None:
    """_unique_obstable_filters returns first-seen bands without full-row scans and rejects bad entries."""
    base = pd.DataFrame(
        {"ra": [1.0, 2.0, 3.0, 4.0], "dec": [0.0] * 4, "time": [60000.0 + i for i in range(4)]}
    )

    def _forbid_scan(*args: object, **kwargs: object) -> None:
        pytest.fail("get_value_per_row must not be called by _unique_obstable_filters")

    obs_cat = ObsTable(
        base.assign(filter=pd.Series(pd.Categorical(["r", "g", "r", "i"], categories=["u", "g", "r", "i"]))),
        survey_name="test",
    )
    assert isinstance(obs_cat["filter"].dtype, pd.CategoricalDtype)
    monkeypatch.setattr(obs_cat, "get_value_per_row", _forbid_scan)
    assert _unique_obstable_filters(obs_cat, survey_name="test") == ("r", "g", "i")

    obs_obj = ObsTable(base, survey_name="test")
    obs_obj.add_column("filter", pd.Series(["r", "g", "r", "i"], dtype=object))
    assert obs_obj["filter"].dtype == object
    monkeypatch.setattr(obs_obj, "get_value_per_row", _forbid_scan)
    assert _unique_obstable_filters(obs_obj, survey_name="test") == ("r", "g", "i")

    scalar_obs = ObsTable(base.iloc[:1], filter="r", survey_name="test")
    monkeypatch.setattr(scalar_obs, "get_value_per_row", _forbid_scan)
    assert _unique_obstable_filters(scalar_obs, survey_name="test") == ("r",)

    # Missing 'filter' column, NA, blank string, and non-string entries raise CompatibilityError.
    no_flt = ObsTable(base.iloc[:1], survey_name="test")
    with pytest.raises(CompatibilityError, match="filter"):
        _unique_obstable_filters(no_flt, survey_name="test")

    bad_series: list[pd.Series] = [
        pd.Series(["r", pd.NA], dtype=pd.StringDtype()),
        pd.Series(["r", "  "], dtype=object),
        pd.Series(["r", 123], dtype=object),
    ]
    for bad in bad_series:
        obs_bad = ObsTable(base.iloc[:2], survey_name="test")
        obs_bad.add_column("filter", bad)
        with pytest.raises(CompatibilityError, match="filter"):
            _unique_obstable_filters(obs_bad, survey_name="test")

    for bad_scalar in ("", 123):
        obs_bad_s = ObsTable(base.iloc[:1], filter=bad_scalar, survey_name="test")
        with pytest.raises(CompatibilityError, match="filter"):
            _unique_obstable_filters(obs_bad_s, survey_name="test")
