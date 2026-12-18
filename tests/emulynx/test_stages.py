"""Unit tests for emulynx.stages base classes."""

from __future__ import annotations

import pickle
from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError, WorkspaceAccessError
from emulynx.sampler import KeyedSampler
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
    _validate_obstable_pixel_scale,
    _validate_obstable_pointing,
)
from emulynx.workspace import (
    ColumnSpec,
    GaussianPSFModel,
    SceneContext,
    VisitContext,
    Workspace,
)


def _make_stage_workspace(
    survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> Workspace:
    """Construct a minimal single-component Workspace for testing base stage execution."""
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 120.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    sampler = KeyedSampler(seed=11, survey_name=survey_info.survey_name, obstable=survey_info.obstable)
    return Workspace(
        components=ct,
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        scene=SceneContext(scene_id=0, region=(0, 0)),
    )


def _run_stage_in_workspace(work: Workspace, stage: Stage, stage_idx: int = 1) -> None:
    """Execute ``stage.run(work)`` inside its declared Workspace permission frame."""
    writes = frozenset(w if isinstance(w, str) else w.name for w in stage.writes)
    reads = frozenset(stage.reads)
    nested = {c.name: c for c in stage.resolve_columns(stamp_size=work.stamp_size) if c.row_kind == "nested"}
    with work._stage_scope(stage_idx, stage, reads=reads, writes=writes, nested_specs=nested):
        stage.run(work)


def test_base_stage_defaults_and_resolve_columns(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Base Stage exposes clean defaults, resolve_columns override hook, and NotImplementedError run()."""
    base = Stage()
    assert base.scope == "visit"
    assert base.on_demand is False
    assert base.reads == ()
    assert base.writes == ()
    assert base.provides_columns == {}
    assert base.reads_columns == {}
    assert base.columns == ()
    assert base.params == {}
    assert base.group_invariant_params == {}
    assert base.resolve_columns(stamp_size=51) == ()

    # Default compatibility and finalize_region are no-ops
    base.check_compatibility(
        simple_survey_info, stamp_size=51, output_path=None, group_cols={}, class_labels=()
    )
    base.finalize_region([], stage_dir=None, region=(0, 0))

    work = _make_stage_workspace(simple_survey_info, make_nested_frame)
    with pytest.raises(NotImplementedError):
        base.run(work)

    class _StampStage(Stage):
        writes = ("detections",)

        def resolve_columns(self, *, stamp_size: int) -> tuple[ColumnSpec, ...]:
            return (ColumnSpec("diff_stamp", "detection", pa.list_(pa.float32(), stamp_size * stamp_size)),)

    st = _StampStage()
    resolved = st.resolve_columns(stamp_size=11)
    assert len(resolved) == 1
    assert resolved[0].dtype == pd.ArrowDtype(pa.list_(pa.float32(), 121))


def test_scene_stage_validation_grouping_and_run_rejection(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """SceneStage validates args, assigns singleton scene labels, and forbids run(work)."""
    ss = SceneStage(max_rows_per_region=50_000, margin=12.5)
    assert ss.scope == "survey"
    assert ss.on_demand is False
    assert ss.max_rows_per_region == 50_000
    assert ss.margin == 12.5
    assert ss.max_order == 10

    ss_ord = SceneStage(max_order=4)
    assert ss_ord.max_order == 4
    restored_ss = pickle.loads(pickle.dumps(ss_ord))
    assert restored_ss.max_order == 4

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

    work = _make_stage_workspace(simple_survey_info, make_nested_frame)
    with pytest.raises(WorkspaceAccessError):
        ss.run(work)


def test_all_twelve_base_stage_classes_metadata_pickle_and_minimal_run(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """All 12 base stage classes match spec declarations, pickle cleanly, and execute minimally."""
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
        restored = pickle.loads(pickle.dumps(st))
        assert type(restored) is type(st)

    assert PSFStage.scope == "scene" and PSFStage.reads == () and PSFStage.writes == ("psf",)
    assert StaticLightStage.scope == "scene" and StaticLightStage.on_demand is True
    assert TemplatesStage.scope == "visit" and TemplatesStage.on_demand is True
    assert ScienceAndDifferenceStage.scope == "visit" and ScienceAndDifferenceStage.on_demand is True
    assert ScienceAndDifferenceStage.reads == ("template",)
    assert ObjectUpdateStage.reads_columns == {
        "detections": ("local_object_id",),
        "objects": ("local_object_id",),
    }
    assert ForcedSelectionStage.reads == ("objects", "history")

    work = _make_stage_workspace(simple_survey_info, make_nested_frame)
    initial_psf = work._get_internal("psf")
    assert isinstance(initial_psf, GaussianPSFModel)

    _run_stage_in_workspace(work, PSFStage(), 1)
    assert work._get_internal("psf") is initial_psf

    _run_stage_in_workspace(work, StaticLightStage(), 2)
    assert work._get_internal("static_light") is None

    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    work._set_visit(v0)

    _run_stage_in_workspace(work, CandidatesStage(), 3)
    assert len(work._get_internal("candidates")) == 0

    _run_stage_in_workspace(work, DetectionStage(), 4)
    assert len(work._get_internal("detections")) == 0

    _run_stage_in_workspace(work, TemplatesStage(), 5)
    assert work._get_internal("template") is None

    _run_stage_in_workspace(work, ScienceAndDifferenceStage(), 6)
    assert work._get_internal("science_image") is None
    assert work._get_internal("warped_template") is None
    assert work._get_internal("difference_image") is None

    _run_stage_in_workspace(work, MeasurementStage(), 7)
    _run_stage_in_workspace(work, BaseVettingStage(), 8)
    _run_stage_in_workspace(work, AssociationStage(), 9)
    assert len(work._get_internal("objects")) == 0

    _run_stage_in_workspace(work, ObjectUpdateStage(), 10)
    _run_stage_in_workspace(work, ForcedSelectionStage(), 11)
    assert len(work._get_internal("forced_targets")) == 0

    _run_stage_in_workspace(work, ForcedPhotometryStage(), 12)
    assert len(work._get_internal("forced")) == 0


def test_association_stage_and_object_update_stage_non_contiguous_indices(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """AssociationStage and ObjectUpdateStage track objects across visits with filtered indices."""
    work = _make_stage_workspace(simple_survey_info, make_nested_frame)
    assoc = AssociationStage()
    updater = ObjectUpdateStage()

    # Visit 0: two detections with non-contiguous index [4, 9] (Review Focus #4)
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    work._set_visit(v0)
    det0 = pd.DataFrame(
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
    work._products["detections"] = det0
    _run_stage_in_workspace(work, assoc, 1)

    det0_after = work._get_internal("detections")
    obj0_after = work._get_internal("objects")
    assert list(det0_after["local_object_id"]) == [0, 1]
    assert list(obj0_after["local_object_id"]) == [0, 1]
    assert list(obj0_after["n_detections"]) == [1, 1]
    assert list(obj0_after["first_mjd"]) == [60000.0, 60000.0]

    _run_stage_in_workspace(work, updater, 2)
    work._append_visit_history(v0)
    work._clear_visit_products()

    # Visit 1: simulate an existing object (local_object_id=0) receiving a second detection
    # at a shifted position -> ObjectUpdateStage updates n_detections/last_mjd and keeps first (ra, dec)
    v1 = VisitContext(1, 60005.0, "g", 0.2, 0.0, 0.4, None)
    work._set_visit(v1)
    det1 = pd.DataFrame(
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
    work._products["detections"] = det1
    _run_stage_in_workspace(work, updater, 2)

    obj1_after = work._get_internal("objects")
    row0 = obj1_after.loc[obj1_after["local_object_id"] == 0].iloc[0]
    row1 = obj1_after.loc[obj1_after["local_object_id"] == 1].iloc[0]
    assert int(row0["n_detections"]) == 2
    assert float(row0["first_mjd"]) == pytest.approx(60000.0)
    assert float(row0["last_mjd"]) == pytest.approx(60005.0)
    assert float(row0["ra"]) == pytest.approx(180.0)  # first position preserved
    assert float(row0["dec"]) == pytest.approx(0.0)
    assert int(row1["n_detections"]) == 1

    # Visit 2: AssociationStage preserves existing 64-bit uint64 object columns when adding new objects
    big_u64 = (1 << 63) + 1
    objs_with_u64 = work._get_internal("objects").copy()
    objs_with_u64["tag_u64"] = pd.Series([big_u64, big_u64 + 1], dtype=np.uint64)
    work._products["objects"] = objs_with_u64
    v2 = VisitContext(2, 60010.0, "i", 0.2, 0.0, 0.3, None)
    work._set_visit(v2)
    det2 = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [2],
            "ra": [180.002],
            "dec": [0.002],
            "snr": [9.0],
        },
        index=[31],
    )
    work._products["detections"] = det2
    _run_stage_in_workspace(work, assoc, 1)
    assert list(work._get_internal("detections")["local_object_id"]) == [2]
    objs_v2 = work._get_internal("objects")
    assert list(objs_v2["local_object_id"]) == [0, 1, 2]
    assert int(objs_v2["tag_u64"].iloc[0]) == big_u64
    assert pd.isna(objs_v2["tag_u64"].iloc[2])

    # ObjectUpdateStage rejects boolean local_object_id instead of casting True -> 1
    work._products["detections"] = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [2], "ra": [180.0], "dec": [0.0], "local_object_id": [True]}
    )
    with pytest.raises(ValueError, match="local_object_id"):
        _run_stage_in_workspace(work, updater, 2)


def test_object_update_stage_handles_minimal_and_nullable_objects(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """ObjectUpdateStage initializes missing summary columns and handles nullable Int64 counts."""
    work = _make_stage_workspace(simple_survey_info, make_nested_frame)
    updater = ObjectUpdateStage()
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    work._set_visit(v0)

    # Custom AssociationStage providing ONLY scene_id, local_object_id, ra, dec (omits summary cols)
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
    _run_stage_in_workspace(work, updater, 2)
    out_objs = work._get_internal("objects")
    assert list(out_objs["n_detections"]) == [1, 0]
    assert float(out_objs["first_mjd"].iloc[0]) == pytest.approx(60000.0)
    assert float(out_objs["last_mjd"].iloc[0]) == pytest.approx(60000.0)
    assert np.isnan(out_objs["first_mjd"].iloc[1])
    assert "ra_err" in out_objs.columns and "dec_err" in out_objs.columns

    # Nullable Int64 n_detections with pd.NA also updates cleanly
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
    _run_stage_in_workspace(work, updater, 2)
    out_nullable = work._get_internal("objects")
    assert list(out_nullable["n_detections"]) == [1, 0]


def test_validate_obstable_pixel_scale_all_forms_and_hazards() -> None:
    """Shared pixel_scale validator covers Series, scalar, None, per-band dict, 0-row, and bool/NA hazards."""
    empty_df = pd.DataFrame(
        {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=object),
        }
    )

    # 1. Per-band mapping: only active filters validated & counted in max_pixel_scale
    pop_map = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale={"r": 0.2, "u": 9.9, "z": -1.0},
        survey_name="test",
    )
    assert _validate_obstable_pixel_scale(pop_map, survey_name="test", stage_name="S") == pytest.approx(0.2)

    # Missing active filter or invalid active entry raises CompatibilityError
    missing_band = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["g"]}),
        pixel_scale={"r": 0.2},
        survey_name="test",
    )
    with pytest.raises(CompatibilityError, match="missing filter"):
        _validate_obstable_pixel_scale(missing_band, survey_name="test", stage_name="S")

    bool_band = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale={"r": True},
        survey_name="test",
    )
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        _validate_obstable_pixel_scale(bool_band, survey_name="test", stage_name="S")

    # Populated mapping without filter column raises CompatibilityError
    class _NoFilterTable:
        def __init__(self) -> None:
            self.filters: list[str] = []

        def __len__(self) -> int:
            return 1

        def __contains__(self, key: str) -> bool:
            return key == "pixel_scale"

        def __getitem__(self, key: str) -> dict[str, float]:
            assert key == "pixel_scale"
            return {"r": 0.2}

    with pytest.raises(CompatibilityError, match="filter"):
        _validate_obstable_pixel_scale(_NoFilterTable(), survey_name="test", stage_name="S")

    # 2. 0-row tables: Series/empty dict -> None; non-empty dict -> max; missing or bad scalar -> error
    assert (
        _validate_obstable_pixel_scale(
            ObsTable(empty_df.assign(pixel_scale=pd.Series([], dtype=np.float64)), survey_name="test"),
            survey_name="test",
            stage_name="S",
        )
        is None
    )
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        _validate_obstable_pixel_scale(
            ObsTable(empty_df, pixel_scale=None, survey_name="test"), survey_name="test", stage_name="S"
        )
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        _validate_obstable_pixel_scale(
            ObsTable(empty_df, pixel_scale=np.float32(0.2), survey_name="test"),
            survey_name="test",
            stage_name="S",
        )
    assert (
        _validate_obstable_pixel_scale(
            ObsTable(empty_df, pixel_scale={}, survey_name="test"), survey_name="test", stage_name="S"
        )
        is None
    )
    assert _validate_obstable_pixel_scale(
        ObsTable(empty_df, pixel_scale={"r": 0.2, "g": 0.3}, survey_name="test"),
        survey_name="test",
        stage_name="S",
    ) == pytest.approx(0.3)
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        _validate_obstable_pixel_scale(
            ObsTable(empty_df, pixel_scale=-0.2, survey_name="test"), survey_name="test", stage_name="S"
        )

    # 3. Series column: typed bool, object bool, pd.NA, non-positive rejected; valid returns max
    valid_col = ObsTable(
        pd.DataFrame(
            {
                "ra": [1.0, 2.0],
                "dec": [0.0, 0.0],
                "time": [60000.0, 60001.0],
                "filter": ["r", "g"],
                "pixel_scale": [0.2, 0.4],
            }
        ),
        survey_name="test",
    )
    assert _validate_obstable_pixel_scale(valid_col, survey_name="test", stage_name="S") == pytest.approx(0.4)

    for bad_series in (
        pd.Series([True], dtype=bool),
        pd.Series([0.2, True], dtype=object),
        pd.Series([0.2, pd.NA], dtype=pd.Float64Dtype()),
        pd.Series([0.0], dtype=np.float64),
    ):
        n = len(bad_series)
        bad_obs = ObsTable(
            pd.DataFrame(
                {
                    "ra": [1.0] * n,
                    "dec": [0.0] * n,
                    "time": [60000.0 + i for i in range(n)],
                    "filter": ["r"] * n,
                    "pixel_scale": bad_series,
                }
            ),
            survey_name="test",
        )
        with pytest.raises(CompatibilityError, match="pixel_scale"):
            _validate_obstable_pixel_scale(bad_obs, survey_name="test", stage_name="S")


def test_validate_obstable_pointing_bounds_booleans_and_rotation() -> None:
    """Shared pointing validator checks ra/dec, optional dec bounds, and rejects bool/bad rotation."""
    ok_obs = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [45.0], "time": [60000.0], "filter": ["r"], "rotation": [15.0]}),
        pixel_scale=0.2,
        survey_name="test",
    )
    _validate_obstable_pointing(ok_obs, survey_name="test", check_dec_bounds=True)

    # dec outside [-90, 90] passes when check_dec_bounds=False and fails when True
    oob_dec = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        survey_name="test",
    )
    oob_dec._table["dec"] = [95.0]
    _validate_obstable_pointing(oob_dec, survey_name="test", check_dec_bounds=False)
    with pytest.raises(CompatibilityError, match="dec"):
        _validate_obstable_pointing(oob_dec, survey_name="test", check_dec_bounds=True)

    # Object bool, non-numeric, and per-band bool mapping rotation rejected
    for bad_rot in (pd.Series([True], dtype=object), pd.Series(["bad"], dtype=object)):
        bad_obs = ObsTable(
            pd.DataFrame(
                {"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "rotation": bad_rot}
            ),
            pixel_scale=0.2,
            survey_name="test",
        )
        with pytest.raises(CompatibilityError, match="rotation"):
            _validate_obstable_pointing(bad_obs, survey_name="test")

    bad_rot_map = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        rotation={"r": True},
        survey_name="test",
    )
    with pytest.raises(CompatibilityError, match="rotation"):
        _validate_obstable_pointing(bad_rot_map, survey_name="test")
