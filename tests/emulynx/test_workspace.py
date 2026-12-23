"""Unit tests for emulynx.workspace specs, history, payload refs, PSF model, and Workspace."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import WorkspaceAccessError
from emulynx.sampler import FWHM_TO_SIGMA, compute_psf_sigma
from emulynx.workspace import (
    FORBIDDEN_STAGE_COLUMN_NAMES,
    FRAMEWORK_PROVIDED_PRODUCTS,
    FRAMEWORK_READONLY_PRODUCTS,
    STANDARD_CORE_COLUMNS,
    STANDARD_PRODUCTS,
    ColumnSpec,
    DetectionRowRef,
    GaussianPSFModel,
    ObjectRowRef,
    ProductSpec,
    PSFGridSpec,
    PSFModel,
    ResolvedPayload,
    SceneContext,
    SceneHistory,
    VisitContext,
    Workspace,
    coerce_column_to_dtype,
    empty_candidates_frame,
    empty_detection_links_frame,
    empty_detections_frame,
    empty_forced_frame,
    empty_forced_targets_frame,
    empty_objects_frame,
    normalize_output_dtype,
)


def test_normalize_output_dtype() -> None:
    """Output dtype normalizer maps non-nullable integer/bool/string types and rejects unconstrained types."""
    assert normalize_output_dtype(int) == pd.Int64Dtype()
    assert normalize_output_dtype(np.int64) == pd.Int64Dtype()
    assert normalize_output_dtype("int32") == pd.Int32Dtype()
    assert normalize_output_dtype(np.uint8) == pd.UInt8Dtype()
    assert normalize_output_dtype(pd.Int64Dtype()) == pd.Int64Dtype()

    assert normalize_output_dtype(bool) == pd.BooleanDtype()
    assert normalize_output_dtype(np.bool_) == pd.BooleanDtype()
    assert normalize_output_dtype(pd.BooleanDtype()) == pd.BooleanDtype()

    assert normalize_output_dtype(str) == pd.StringDtype()
    assert normalize_output_dtype("string") == pd.StringDtype()
    assert normalize_output_dtype(pd.StringDtype()) == pd.StringDtype()

    assert normalize_output_dtype(float) == np.dtype(np.float64)
    assert normalize_output_dtype(np.float32) == np.dtype(np.float32)
    assert normalize_output_dtype(pd.Float64Dtype()) == pd.Float64Dtype()

    stamp_type = pa.list_(pa.float32(), 9)
    assert normalize_output_dtype(stamp_type) == pd.ArrowDtype(stamp_type)
    assert normalize_output_dtype(pd.ArrowDtype(stamp_type)) == pd.ArrowDtype(stamp_type)
    assert normalize_output_dtype(pd.CategoricalDtype(["a", "b"])) == pd.CategoricalDtype(["a", "b"])

    for bad in (None, object, "object", "O"):
        with pytest.raises(TypeError):
            normalize_output_dtype(bad)
    with pytest.raises(ValueError, match="categories"):
        normalize_output_dtype(pd.CategoricalDtype())


def test_coerce_column_to_dtype_strict_matrix() -> None:
    """coerce_column_to_dtype enforces strict source/target compatibility, bounds, and 64-bit precision."""
    big_i64 = (1 << 60) + 1
    big_u64 = (1 << 63) + 1

    # Valid typed fast paths (Series, ndarray) and sequences across int/float/bool/Arrow targets
    assert (
        int(coerce_column_to_dtype(np.array([big_i64], dtype=np.int64), pd.Int64Dtype()).iloc[0]) == big_i64
    )
    assert (
        int(coerce_column_to_dtype(np.array([big_u64], dtype=np.uint64), pd.UInt64Dtype()).iloc[0]) == big_u64
    )
    assert (
        int(
            coerce_column_to_dtype(
                pd.Series([big_u64, pd.NA], dtype=pd.UInt64Dtype()), pd.ArrowDtype(pa.uint64())
            ).iloc[0]
        )
        == big_u64
    )
    s_i32 = coerce_column_to_dtype(pd.Series([1, pd.NA, 3], dtype=pd.Int64Dtype()), pd.Int32Dtype())
    assert s_i32.dtype == pd.Int32Dtype() and int(s_i32.iloc[0]) == 1 and pd.isna(s_i32.iloc[1])
    s_f = coerce_column_to_dtype(np.array([1.5, 2.5], dtype=np.float64), np.dtype(np.float64))
    np.testing.assert_array_equal(s_f.to_numpy(), np.array([1.5, 2.5]))
    s_af = coerce_column_to_dtype(pd.Series([1.5, np.nan], dtype=np.float64), pd.ArrowDtype(pa.float32()))
    assert s_af.dtype == pd.ArrowDtype(pa.float32()) and pd.isna(s_af.iloc[1])
    s_b = coerce_column_to_dtype(np.array([True, False], dtype=np.bool_), pd.BooleanDtype())
    assert s_b.dtype == pd.BooleanDtype() and list(s_b) == [True, False]
    s_ab = coerce_column_to_dtype([True, None], pd.ArrowDtype(pa.bool_()))
    assert s_ab.dtype == pd.ArrowDtype(pa.bool_()) and bool(s_ab.iloc[0]) is True and pd.isna(s_ab.iloc[1])

    # All-null float64 Series coerces to nullable int/bool/Arrow targets (non-null/bool still rejected)
    for nullable_dt in (pd.Int64Dtype(), pd.BooleanDtype(), pd.ArrowDtype(pa.int64())):
        s_na = coerce_column_to_dtype(pd.Series([np.nan, np.nan], dtype=np.float64), nullable_dt)
        assert s_na.dtype == nullable_dt and bool(s_na.isna().all())

    # Strict rejections across sequences, typed ndarrays, and typed Series
    for bad_vals, target_dt in (
        # Bool -> int / float (including Arrow float64)
        ([True], pd.ArrowDtype(pa.int64())),
        ([True], pd.ArrowDtype(pa.float64())),
        (np.array([True, False]), pd.ArrowDtype(pa.float64())),
        (pd.Series([True, False], dtype=pd.BooleanDtype()), np.dtype(np.float64)),
        ([True], pd.Int64Dtype()),
        ([True], np.dtype(np.float64)),
        # String -> float
        (["1.5", "2.5"], np.dtype(np.float64)),
        (["1.5", "2.5"], pd.Float64Dtype()),
        (["1.5", "2.5"], pd.ArrowDtype(pa.float64())),
        (pd.Series(["1.5"], dtype=pd.StringDtype()), np.dtype(np.float64)),
        # Non-bool -> bool
        ([1, 0], pd.BooleanDtype()),
        (np.array([1, 0], dtype=np.int64), pd.BooleanDtype()),
        ([1, 0], np.dtype(np.bool_)),
        ([1, 0], pd.ArrowDtype(pa.bool_())),
        (["true"], pd.BooleanDtype()),
        # Float -> int (scalar, typed Series/ndarray, Arrow scalar, Arrow list incl. Series/ndarray cells)
        ([1.9], pd.ArrowDtype(pa.int64())),
        (np.array([1.9], dtype=np.float64), pd.Int64Dtype()),
        (pd.Series([1.9], dtype=np.float64), pd.ArrowDtype(pa.int64())),
        (pd.Series([1.0, np.nan], dtype=np.float64), pd.Int64Dtype()),
        (pd.Series([pd.NA], dtype=pd.BooleanDtype()), pd.Int64Dtype()),
        ([[1.9, 2.1]], pd.ArrowDtype(pa.list_(pa.int64(), 2))),
        ([pd.Series([1.5, 2.5])], pd.ArrowDtype(pa.list_(pa.int64(), 2))),
        ([pd.Series([True, False])], pd.ArrowDtype(pa.list_(pa.int64(), 2))),
        ([np.array([1.5, 2.5])], pd.ArrowDtype(pa.list_(pa.int64(), 2))),
        # Signed / unsigned / narrower integer bounds & wraparound
        ([np.int64(-1)], np.dtype(np.uint64)),
        (np.array([-1], dtype=np.int64), pd.UInt64Dtype()),
        (pd.Series([-1], dtype=pd.Int64Dtype()), pd.ArrowDtype(pa.uint64())),
        ([np.uint64(big_u64)], pd.Int64Dtype()),
        (np.array([big_u64], dtype=np.uint64), pd.Int64Dtype()),
        (pd.Series([big_u64], dtype=pd.UInt64Dtype()), pd.ArrowDtype(pa.int64())),
        (np.array([100_000], dtype=np.int64), pd.Int16Dtype()),
        (pd.Series([1 << 35], dtype=pd.Int64Dtype()), pd.Int32Dtype()),
        # Missing values into non-nullable NumPy targets
        ([1, None], np.dtype(np.int64)),
        (pd.Series([1, pd.NA], dtype=pd.Int64Dtype()), np.dtype(np.int64)),
    ):
        with pytest.raises(ValueError):
            coerce_column_to_dtype(bad_vals, target_dt)


def test_product_spec_and_column_spec_validation_hash_and_pickle() -> None:
    """ProductSpec and ColumnSpec validate names/dtypes, hash cleanly, and round-trip via pickle."""
    ps = ProductSpec("custom_cache", "scene")
    assert hash(ps) == hash(ProductSpec("custom_cache", "scene"))
    assert pickle.loads(pickle.dumps(ps)) == ps

    for bad_name, bad_life in (("", "visit"), ("  ", "scene"), ("custom", "survey")):
        with pytest.raises(ValueError):
            ProductSpec(bad_name, bad_life)  # type: ignore[arg-type]

    det_col = ColumnSpec("score", "detection", np.float64)
    det_int = ColumnSpec("stamp_id", "detection", np.int64)
    det_arr = ColumnSpec("diff_stamp", "detection", pa.list_(pa.float32(), 9))
    nested = ColumnSpec(
        "band_updates",
        "nested",
        subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
    )

    assert det_int.dtype == pd.Int64Dtype()
    assert det_arr.dtype == pd.ArrowDtype(pa.list_(pa.float32(), 9))
    assert nested.dtype is None
    assert nested.subcolumns == (
        ("obs_idx", pd.Int64Dtype()),
        ("filter", pd.StringDtype()),
        ("flux_mean", np.dtype(np.float64)),
    )
    sub_dict = nested.subcolumns_dict()
    assert sub_dict == {
        "obs_idx": pd.Int64Dtype(),
        "filter": pd.StringDtype(),
        "flux_mean": np.dtype(np.float64),
    }
    sub_dict["mutated"] = np.float64
    assert "mutated" not in nested.subcolumns_dict()

    for spec in (det_col, det_int, det_arr, nested):
        assert isinstance(hash(spec), int)
        assert pickle.loads(pickle.dumps(spec)) == spec

    for forbidden in sorted(FORBIDDEN_STAGE_COLUMN_NAMES):
        with pytest.raises(ValueError):
            ColumnSpec(forbidden, "object", float)
        with pytest.raises(ValueError):
            ColumnSpec(forbidden, "detection", float)
        with pytest.raises(ValueError):
            ColumnSpec("my_nested", "nested", subcolumns={forbidden: float})

    for bad_kwargs in (
        {"name": "", "row_kind": "detection", "dtype": float},
        {"name": "_internal", "row_kind": "detection", "dtype": float},
        {"name": "ra", "row_kind": "object", "dtype": float},
        {"name": "flux", "row_kind": "detection", "dtype": float},
        {"name": "forced_flux", "row_kind": "forced", "dtype": float},
        {"name": "ra", "row_kind": "nested", "subcolumns": {"x": float}},
        {"name": "my_nested", "row_kind": "nested", "dtype": float, "subcolumns": {"x": float}},
        {"name": "my_nested", "row_kind": "nested", "subcolumns": {}},
        {"name": "my_nested", "row_kind": "nested", "subcolumns": {"_hidden": float}},
        {"name": "score", "row_kind": "detection", "dtype": float, "subcolumns": {"x": float}},
    ):
        with pytest.raises(ValueError):
            ColumnSpec(**bad_kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ColumnSpec("score", "detection", dtype=None)


def test_standard_registries_and_empty_frame_factories() -> None:
    """Standard product/column registries and empty frame builders match canonical schemas."""
    assert set(FRAMEWORK_PROVIDED_PRODUCTS) == {"components", "psf", "history"}
    assert set(FRAMEWORK_READONLY_PRODUCTS) == {"components", "history"}
    assert STANDARD_PRODUCTS["detection_links"] == ProductSpec("detection_links", "scene")
    assert STANDARD_PRODUCTS["detections"] == ProductSpec("detections", "visit")
    assert STANDARD_PRODUCTS["matched_template"] == ProductSpec("matched_template", "visit")

    assert tuple(empty_candidates_frame().columns) == STANDARD_CORE_COLUMNS["candidates"]
    assert tuple(empty_detections_frame().columns) == STANDARD_CORE_COLUMNS["detections"]
    assert empty_detections_frame()["local_object_id"].dtype == pd.Int64Dtype()
    assert tuple(empty_objects_frame().columns) == STANDARD_CORE_COLUMNS["objects"]
    assert tuple(empty_detection_links_frame().columns) == STANDARD_CORE_COLUMNS["detection_links"]
    assert tuple(empty_forced_targets_frame().columns) == STANDARD_CORE_COLUMNS["forced_targets"]
    assert tuple(empty_forced_frame().columns) == STANDARD_CORE_COLUMNS["forced"]

    # Mutating a returned empty frame never leaks into cached module templates
    for factory in (
        empty_candidates_frame,
        empty_detections_frame,
        empty_objects_frame,
        empty_detection_links_frame,
        empty_forced_targets_frame,
        empty_forced_frame,
    ):
        df = factory()
        df["mutated_col"] = pd.Series([], dtype=np.float64)
        df.loc[0, "mutated_col"] = 1.0
        fresh = factory()
        assert len(fresh) == 0 and "mutated_col" not in fresh.columns


def test_scene_history_indices_snapshots_immutability_and_64bit_concat() -> None:
    """SceneHistory handles filtered indices, object snapshots, immutability, and lossless 64-bit concats."""
    history = SceneHistory()
    assert len(history.detections) == 0 and len(history.forced) == 0
    assert {"mjd", "filter", "obj_ra", "obj_dec"}.issubset(history.detections.columns)
    assert {"mjd", "filter"}.issubset(history.forced.columns)

    v2 = VisitContext(2, 60002.0, "i", 0.2, 15.0, 0.35, None)
    det_df = pd.DataFrame(
        {
            "scene_id": [5, 5],
            "obs_idx": [2, 2],
            "ra": [10.0, 10.1],
            "dec": [0.0, 0.1],
            "flux": [100.0, 200.0],
            "local_object_id": pd.array([10, pd.NA], dtype=pd.Int64Dtype()),
        },
        index=[3, 7],
    )
    objects_df = pd.DataFrame(
        {
            "scene_id": [5],
            "local_object_id": [10],
            "ra": [10.005],
            "dec": [0.002],
            "ra_err": [0.01],
            "dec_err": [0.01],
            "n_detections": [1],
            "first_mjd": [60002.0],
            "last_mjd": [60002.0],
        },
        index=[42],
    )
    forced_df = pd.DataFrame(
        {
            "scene_id": [5],
            "obs_idx": [2],
            "local_object_id": [10],
            "obj_ra": [10.005],
            "obj_dec": [0.002],
            "forced_flux": [99.0],
            "forced_fluxerr": [5.0],
        },
        index=[9],
    )

    assert history._append_visit(v2, det_df, forced_df, objects_df, scene_id=5) == (0, 2)
    det_df.loc[3, "flux"] = -999.0
    forced_df.loc[9, "forced_flux"] = -888.0

    hist_det = history.detections
    assert list(hist_det.index) == [0, 1]
    assert list(hist_det["flux"]) == [100.0, 200.0]
    assert list(hist_det["mjd"]) == [60002.0, 60002.0]
    assert list(hist_det["filter"]) == ["i", "i"]
    assert hist_det.loc[0, "obj_ra"] == pytest.approx(10.005)
    assert hist_det.loc[0, "obj_dec"] == pytest.approx(0.002)
    assert pd.isna(hist_det.loc[1, "obj_ra"])

    hist_det.loc[0, "flux"] = -1234.0
    hist_det["injected"] = 1
    assert history.detections.loc[0, "flux"] == pytest.approx(100.0)
    assert "injected" not in history.detections.columns

    hist_forced = history.forced
    assert list(hist_forced.index) == [0] and hist_forced.loc[0, "forced_flux"] == pytest.approx(99.0)
    hist_forced.loc[0, "forced_flux"] = -777.0
    assert history.forced.loc[0, "forced_flux"] == pytest.approx(99.0)

    # Conflicting obs_idx rejected loudly
    with pytest.raises(ValueError, match="obs_idx"):
        history._append_visit(
            v2,
            pd.DataFrame({"scene_id": [5], "obs_idx": [1], "ra": [10.0], "dec": [0.0]}),
            None,
            None,
            scene_id=5,
        )

    # 64-bit signed & unsigned integer preservation across partial-column & mixed-sign visits
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)
    big_i64, big_u64 = (1 << 60) + 1, (1 << 63) + 1

    h64 = SceneHistory()
    h64._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "big_i64": pd.Series([big_i64], dtype=np.int64),
                "big_u64": pd.Series([big_u64], dtype=np.uint64),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    h64._append_visit(
        v1,
        pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0]}),
        None,
        None,
        scene_id=0,
    )
    snap64 = h64.detections
    assert int(snap64["big_i64"].iloc[0]) == big_i64 and pd.isna(snap64["big_i64"].iloc[1])
    assert int(snap64["big_u64"].iloc[0]) == big_u64

    h_mix = SceneHistory()
    h_mix._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "tag": pd.Series([1], dtype=np.int64),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    h_mix._append_visit(
        v1,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [1],
                "ra": [180.0],
                "dec": [0.0],
                "tag": pd.Series([big_u64], dtype=np.uint64),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    assert [int(v) for v in h_mix.detections["tag"].tolist()] == [1, big_u64]

    # Mixed numeric + bool history columns stay object (never promoting True -> 1.0)
    h_bool_num = SceneHistory()
    h_bool_num._append_visit(
        v0,
        pd.DataFrame({"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0], "x": [0.125]}),
        None,
        None,
        scene_id=0,
    )
    h_bool_num._append_visit(
        v1,
        pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0], "x": [True]}),
        None,
        None,
        scene_id=0,
    )
    mix_vals = h_bool_num.detections["x"].tolist()
    assert mix_vals[0] == pytest.approx(0.125) and mix_vals[1] is True


def test_scene_history_accessors_and_fill_obj_coords_edge_cases() -> None:
    """SceneHistory accessors and _fill_obj_coords preserve 64-bit precision, NaN rules, and isolation."""
    big_a = (1 << 60) + 1
    big_b = (1 << 60) + 3
    big_u64 = (1 << 63) + 1
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60005.0, "g", 0.2, 0.0, 0.4, None)
    v_nan = VisitContext(2, float("nan"), "i", 0.2, 0.0, 0.4, None)

    hist = SceneHistory()
    assert hist.n_detections == 0
    assert hist.detection_object_summary() == {}
    assert hist.detection_columns(()) == {}
    empty_cols = hist.detection_columns(("mjd", "mjd", "absent_col"))
    assert list(empty_cols.keys()) == ["mjd"] and len(empty_cols["mjd"]) == 0
    empty_cols["mjd"].loc[0] = 123.0
    assert len(hist.detection_columns(("mjd",))["mjd"]) == 0
    with pytest.raises(ValueError, match="sequence"):
        hist.detection_columns("mjd")

    # 1-object _fill_obj_coords: nullable Int64 > 2**53, NA, unmatched ID, NaN-only per-column fill
    det0 = pd.DataFrame(
        {
            "scene_id": [0, 0, 0],
            "obs_idx": [0, 0, 0],
            "local_object_id": pd.array([big_a, pd.NA, big_b], dtype=pd.Int64Dtype()),
            "obj_ra": [11.5, np.nan, np.nan],
            "obj_dec": [np.nan, np.nan, np.nan],
            "tag": np.array([1, 2, 3], dtype=np.int64),
            "pa_val": pd.arrays.ArrowExtensionArray(pa.array([10, None, 30], type=pa.int64())),
            "mix_bn": [0.25, 0.5, 0.75],
        },
        index=[5, 8, 12],
    )
    obj1 = pd.DataFrame(
        {"local_object_id": pd.array([big_a], dtype=pd.Int64Dtype()), "ra": [12.0], "dec": [-3.0]}
    )
    hist._append_visit(v0, det0, None, obj1, scene_id=0)
    assert hist.n_detections == 3
    snap0 = hist.detections
    assert snap0.loc[0, "obj_ra"] == pytest.approx(11.5) and snap0.loc[0, "obj_dec"] == pytest.approx(-3.0)
    assert pd.isna(snap0.loc[1, "obj_ra"]) and pd.isna(snap0.loc[2, "obj_ra"])

    # Duplicate objects.local_object_id uses last-wins semantics; caller mutation after append isolated
    det1 = pd.DataFrame(
        {
            "scene_id": [0, 0],
            "obs_idx": [1, 1],
            "local_object_id": pd.array([big_a, big_b], dtype=pd.Int64Dtype()),
            "tag": pd.Series([big_u64, big_u64], dtype=np.uint64),
            "mix_bn": [True, False],
        }
    )
    obj_dup = pd.DataFrame(
        {
            "local_object_id": pd.array([big_a, big_a, big_b], dtype=pd.Int64Dtype()),
            "ra": [1.0, 20.0, 30.0],
            "dec": [2.0, -4.0, 5.0],
        }
    )
    hist._append_visit(v1, det1, None, obj_dup, scene_id=0)
    assert hist.n_detections == 5
    snap1 = hist.detections
    assert snap1.loc[3, "obj_ra"] == pytest.approx(20.0) and snap1.loc[3, "obj_dec"] == pytest.approx(-4.0)
    assert snap1.loc[4, "obj_ra"] == pytest.approx(30.0) and snap1.loc[4, "obj_dec"] == pytest.approx(5.0)

    summary = hist.detection_object_summary()
    assert summary == {big_a: (2, 60000.0, 60005.0), big_b: (2, 60000.0, 60005.0)}
    summary[999] = (1, 0.0, 0.0)
    assert 999 not in hist.detection_object_summary()

    # detection_columns: partial columns, ArrowDtype, mixed-sign Int64+UInt64, mixed bool+numeric, isolation
    proj = hist.detection_columns(("pa_val", "tag", "mix_bn", "absent"))
    assert list(proj.keys()) == ["pa_val", "tag", "mix_bn"]
    assert list(proj["pa_val"].index) == [0, 1, 2, 3, 4]
    assert proj["pa_val"].dtype == pd.ArrowDtype(pa.int64())
    assert int(proj["pa_val"].iloc[0]) == 10 and pd.isna(proj["pa_val"].iloc[3])
    assert [int(v) for v in proj["tag"].tolist()] == [1, 2, 3, big_u64, big_u64]
    assert proj["mix_bn"].iloc[0] == pytest.approx(0.25) and proj["mix_bn"].iloc[3] is True
    proj["mix_bn"].iloc[0] = -999.0
    assert hist.detection_columns(("mix_bn",))["mix_bn"].iloc[0] == pytest.approx(0.25)

    # NaN MJD propagates identically to np.minimum/np.maximum in both orders; caches update on append
    det2 = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [2], "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype())}
    )
    hist._append_visit(v_nan, det2, None, None, scene_id=0)
    s_nan = hist.detection_object_summary()
    assert s_nan[big_a][0] == 3 and math.isnan(s_nan[big_a][1]) and math.isnan(s_nan[big_a][2])
    assert s_nan[big_b] == (2, 60000.0, 60005.0)
    # Querying a not-yet-present column caches an empty projection, then populates once a later visit adds it
    assert hist.detection_columns(("late_col",)) == {}
    v3 = VisitContext(3, 60010.0, "z", 0.2, 0.0, 0.4, None)
    det3 = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [3],
            "local_object_id": pd.array([big_a], dtype=pd.Int64Dtype()),
            "late_col": pd.Series([77], dtype=np.int64),
        }
    )
    hist._append_visit(v3, det3, None, None, scene_id=0)
    s_after = hist.detection_object_summary()
    assert s_after[big_a][0] == 4 and math.isnan(s_after[big_a][1]) and math.isnan(s_after[big_a][2])
    late_proj = hist.detection_columns(("late_col",))
    assert list(late_proj.keys()) == ["late_col"] and len(late_proj["late_col"]) == 7
    assert bool(late_proj["late_col"].iloc[:6].isna().all()) and int(late_proj["late_col"].iloc[6]) == 77
    proj2 = hist.detection_columns(("pa_val", "mjd"))
    assert len(proj2["pa_val"]) == 7 and pd.isna(proj2["pa_val"].iloc[5])
    assert math.isnan(float(proj2["mjd"].iloc[5]))

    # Mixed explicit vs deferred metadata columns consolidate cleanly across detections & detection_columns
    h_mix_meta = SceneHistory()
    h_mix_meta._append_visit(
        v0,
        pd.DataFrame({"scene_id": [0], "obs_idx": [0], "mjd": [60000.0], "filter": ["r"], "obj_ra": [10.0]}),
        None,
        None,
        scene_id=0,
    )
    h_mix_meta._append_visit(v1, pd.DataFrame({"flux": [50.0]}), None, None, scene_id=0)
    mix_df = h_mix_meta.detections
    assert list(mix_df["obs_idx"]) == [0, 1] and list(mix_df["mjd"]) == [60000.0, 60005.0]
    assert list(mix_df["filter"]) == ["r", "g"] and mix_df["obj_ra"].iloc[0] == pytest.approx(10.0)
    assert pd.isna(mix_df["obj_ra"].iloc[1])
    mix_proj = h_mix_meta.detection_columns(("obs_idx", "mjd", "filter", "obj_ra"))
    assert list(mix_proj["filter"]) == ["r", "g"] and list(mix_proj["obs_idx"]) == [0, 1]

    # Invalid non-int local_object_id defers error until detection_object_summary() is called
    h_bad = SceneHistory()
    h_bad._append_visit(
        v0,
        pd.DataFrame({"scene_id": [0], "obs_idx": [0], "local_object_id": [1.5]}),
        None,
        None,
        scene_id=0,
    )
    assert h_bad.n_detections == 1
    with pytest.raises(ValueError, match="local_object_id"):
        h_bad.detection_object_summary()


def test_scene_history_heterogeneous_consolidation_atomicity_and_deferred_id_errors() -> None:
    """SceneHistory preserves exact 64-bit/bool dtypes across reads, stays atomic, and defers bad IDs."""
    big_a = (1 << 60) + 1
    big_b = (1 << 60) + 3
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)
    v2 = VisitContext(2, 60002.0, "i", 0.2, 0.0, 0.4, None)

    # 1. Int64(2**60+1) -> mid-run read -> UInt64(2**60+3) -> float64(1.0) must not round ints
    h_3way = SceneHistory()
    h_3way._append_visit(
        v0,
        pd.DataFrame({"x": pd.array([big_a], dtype=pd.Int64Dtype())}),
        None,
        None,
        scene_id=0,
    )
    _ = h_3way.detections
    _ = h_3way.detection_columns(("x",))
    h_3way._append_visit(
        v1,
        pd.DataFrame({"x": pd.array([big_b], dtype=pd.UInt64Dtype())}),
        None,
        None,
        scene_id=0,
    )
    h_3way._append_visit(
        v2,
        pd.DataFrame({"x": np.array([1.0], dtype=np.float64)}),
        None,
        None,
        scene_id=0,
    )
    det_3way = h_3way.detections
    col_3way = h_3way.detection_columns(("x",))["x"]
    assert det_3way["x"].tolist() == [big_a, big_b, 1.0]
    assert col_3way.tolist() == [big_a, big_b, 1.0]
    assert det_3way["x"].dtype == object and col_3way.dtype == object

    # 2. Visit 0 bool obj_ra + Visit 1 missing obj_ra preserves object [True, nan] (never coerces to float64)
    h_bool_ra = SceneHistory()
    obj_one = pd.DataFrame({"local_object_id": [1], "ra": [12.0], "dec": [-3.0]})
    h_bool_ra._append_visit(
        v0,
        pd.DataFrame({"local_object_id": [1], "obj_ra": [True]}),
        None,
        obj_one,
        scene_id=0,
    )
    h_bool_ra._append_visit(v1, pd.DataFrame({"flux": [10.0]}), None, None, scene_id=0)
    ra_vals = h_bool_ra.detections["obj_ra"]
    assert ra_vals.dtype == object and ra_vals.iloc[0] is True and pd.isna(ra_vals.iloc[1])
    assert h_bool_ra.detections["obj_dec"].iloc[0] == pytest.approx(-3.0)

    # 3. Mid-run read vs end-of-run read yield identical column order & dtypes across mixed metadata
    h_mid, h_end = SceneHistory(), SceneHistory()
    det_explicit = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [0], "mjd": [60000.0], "filter": ["r"], "flux": [1.0]}
    )
    det_deferred = pd.DataFrame({"flux": [2.0]})
    h_mid._append_visit(v0, det_explicit, None, None, scene_id=0)
    _ = h_mid.detections
    _ = h_mid.detection_columns(("filter", "obs_idx", "flux"))
    h_mid._append_visit(v1, det_deferred, None, None, scene_id=0)

    h_end._append_visit(v0, det_explicit, None, None, scene_id=0)
    h_end._append_visit(v1, det_deferred, None, None, scene_id=0)
    assert list(h_mid.detections.columns) == list(h_end.detections.columns)
    assert h_mid.detections.dtypes.equals(h_end.detections.dtypes)
    mid_cols = h_mid.detection_columns(("filter", "obs_idx", "flux"))
    end_cols = h_end.detection_columns(("filter", "obs_idx", "flux"))
    for k in ("filter", "obs_idx", "flux"):
        assert mid_cols[k].dtype == end_cols[k].dtype
        assert mid_cols[k].tolist() == end_cols[k].tolist()

    # 4. Failed forced metadata keeps _append_visit 100% atomic across detections, summary, and forced
    h_atom = SceneHistory()
    h_atom._append_visit(v0, pd.DataFrame({"local_object_id": [7], "flux": [5.0]}), None, None, scene_id=0)
    with pytest.raises(ValueError, match="obs_idx"):
        h_atom._append_visit(
            v1,
            pd.DataFrame({"local_object_id": [8], "flux": [9.0]}),
            pd.DataFrame({"obs_idx": [999], "forced_flux": [1.0]}),
            None,
            scene_id=0,
        )
    assert h_atom.n_detections == 1
    assert len(h_atom.detections) == 1 and int(h_atom.detections["local_object_id"].iloc[0]) == 7
    assert h_atom.detection_object_summary() == {7: (1, 60000.0, 60000.0)}
    assert len(h_atom.forced) == 0

    # 5. All-NA BooleanDtype & invalid local_object_id (True, 1.5, uint64(2**63)) defer consistently
    #    whether objects is supplied or not
    bad_id_series = [
        pd.array([pd.NA], dtype=pd.BooleanDtype()),
        [True],
        [1.5],
        np.array([1 << 63], dtype=np.uint64),
    ]
    for bad_ids in bad_id_series:
        for objs in (None, obj_one):
            h_def = SceneHistory()
            h_def._append_visit(
                v0,
                pd.DataFrame({"local_object_id": bad_ids, "flux": [1.0]}),
                None,
                objs,
                scene_id=0,
            )
            assert h_def.n_detections == 1
            with pytest.raises(ValueError, match="local_object_id"):
                h_def.detection_object_summary()

    # 6. Nullable Float64 and Arrow valid IEEE NaN coords are filled from objects; partial-fill bools raise
    for nan_ra in (
        pd.Series([0.0], dtype=pd.Float64Dtype()) / 0.0,
        pd.Series(pa.array([float("nan")], type=pa.float64()), dtype=pd.ArrowDtype(pa.float64())),
    ):
        h_nan = SceneHistory()
        h_nan._append_visit(
            v0,
            pd.DataFrame({"local_object_id": [1], "obj_ra": nan_ra, "obj_dec": [float("nan")]}),
            None,
            obj_one,
            scene_id=0,
        )
        assert float(h_nan.detections["obj_ra"].iloc[0]) == pytest.approx(12.0)
        assert float(h_nan.detections["obj_dec"].iloc[0]) == pytest.approx(-3.0)

    for bad_partial in (
        pd.Series(pd.array([True, pd.NA], dtype=pd.BooleanDtype())),
        pd.Series([True, None], dtype=object),
    ):
        with pytest.raises(ValueError, match="obj_ra"):
            SceneHistory()._append_visit(
                v0,
                pd.DataFrame({"local_object_id": [1, 1], "obj_ra": bad_partial}),
                None,
                obj_one,
                scene_id=0,
            )


def test_scene_history_windowed_detection_columns_and_arrays() -> None:
    """SceneHistory supports inclusive MJD windows, read-only array views, >2**53 Int64, and Float64 NA."""
    big_a = (1 << 60) + 1
    big_b = (1 << 60) + 3
    empty_hist = SceneHistory()

    assert empty_hist.detection_column_arrays(()) == {}
    empty_arrs = empty_hist.detection_column_arrays(
        ("mjd", "local_object_id", "filter", "score"), min_mjd=60000.0, max_mjd=60010.0
    )
    assert list(empty_arrs.keys()) == ["mjd", "local_object_id", "filter"]
    assert empty_arrs["mjd"][0].dtype == np.float64 and empty_arrs["mjd"][0].size == 0
    assert empty_arrs["local_object_id"][0].dtype == np.int64 and empty_arrs["local_object_id"][0].size == 0
    for vals, valid in empty_arrs.values():
        assert vals.flags.writeable is False
        assert valid is None

    empty_cols = empty_hist.detection_columns(("mjd", "score"), min_mjd=60000.0, max_mjd=60010.0)
    assert list(empty_cols.keys()) == ["mjd"] and len(empty_cols["mjd"]) == 0

    for bad_bound in (True, False, np.bool_(True), float("nan"), "60000"):
        with pytest.raises(ValueError):
            empty_hist.detection_columns(("mjd",), min_mjd=bad_bound)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            empty_hist.detection_column_arrays(("mjd",), max_mjd=bad_bound)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequence"):
        empty_hist.detection_column_arrays("mjd")

    hist = SceneHistory()
    rows = [
        (0, 60000.0, "g", 10.0, big_a, 0.8),
        (1, 60010.0, "r", 10.1, pd.NA, pd.NA),
        (2, 60020.0, "i", 10.2, big_b, 0.4),
        (3, 60030.0, "z", 10.3, big_a, 0.9),
    ]
    for obs_idx, mjd, band, ra, oid, score in rows:
        visit = VisitContext(obs_idx, mjd, band, 0.2, 0.0, 0.3, None)
        det = pd.DataFrame(
            {
                "ra": np.array([ra], dtype=np.float64),
                "local_object_id": pd.array([oid], dtype=pd.Int64Dtype()),
                "score": pd.array([score], dtype=pd.Float64Dtype()),
            }
        )
        hist._append_visit(visit, det, None, None, scene_id=0)

    # Inclusive [min_mjd, max_mjd] window with nullable Int64 (>2**53) and Float64 (pd.NA)
    win_arrs = hist.detection_column_arrays(
        ("mjd", "ra", "local_object_id", "score", "absent"), min_mjd=60010.0, max_mjd=60020.0
    )
    assert list(win_arrs.keys()) == ["mjd", "ra", "local_object_id", "score"]
    np.testing.assert_array_equal(win_arrs["mjd"][0], np.array([60010.0, 60020.0]))
    np.testing.assert_array_equal(win_arrs["ra"][0], np.array([10.1, 10.2]))
    assert win_arrs["mjd"][1] is None and win_arrs["ra"][1] is None

    oid_vals, oid_valid = win_arrs["local_object_id"]
    assert oid_vals.dtype == np.int64 and oid_valid is not None
    assert oid_valid.tolist() == [False, True]
    assert int(oid_vals[1]) == big_b

    score_vals, score_valid = win_arrs["score"]
    assert score_vals.dtype == np.float64 and score_valid is not None
    assert score_valid.tolist() == [False, True]
    assert math.isnan(float(score_vals[0])) and float(score_vals[1]) == pytest.approx(0.4)

    # Read-only immutability on values and valid masks
    with pytest.raises(ValueError, match="read-only"):
        win_arrs["ra"][0][0] = -1.0
    with pytest.raises(ValueError, match="read-only"):
        oid_valid[0] = True

    # Slice with no nulls returns valid_mask=None even though another row outside window is NA
    clean_arrs = hist.detection_column_arrays(("local_object_id", "score"), min_mjd=60020.0, max_mjd=60030.0)
    assert clean_arrs["local_object_id"][1] is None and clean_arrs["score"][1] is None
    assert clean_arrs["local_object_id"][0].tolist() == [big_b, big_a]

    # detection_columns preserves exact pandas nullable dtypes, Series.name, >2**53 Int64, and isolation
    win_cols = hist.detection_columns(
        ("mjd", "ra", "local_object_id", "score", "filter"), min_mjd=60010.0, max_mjd=60020.0
    )
    for col_name, ser in win_cols.items():
        assert ser.name == col_name
    assert list(win_cols["mjd"].index) == [0, 1]
    assert win_cols["local_object_id"].dtype == pd.Int64Dtype()
    assert pd.isna(win_cols["local_object_id"].iloc[0]) and int(win_cols["local_object_id"].iloc[1]) == big_b
    assert win_cols["score"].dtype == pd.Float64Dtype()
    assert pd.isna(win_cols["score"].iloc[0]) and float(win_cols["score"].iloc[1]) == pytest.approx(0.4)
    assert win_cols["filter"].tolist() == ["r", "i"]
    joined = pd.concat(
        hist.detection_columns(("ra", "score"), min_mjd=60010.0, max_mjd=60020.0).values(), axis=1
    )
    assert list(joined.columns) == ["ra", "score"]
    win_cols["score"].iloc[1] = -99.0
    assert float(hist.detection_columns(("score",), min_mjd=60020.0)["score"].iloc[0]) == pytest.approx(0.4)

    # Single-sided, +/-inf, and inverted min_mjd > max_mjd bounds
    assert hist.detection_column_arrays(("mjd",), min_mjd=-math.inf, max_mjd=math.inf)["mjd"][0].size == 4
    assert hist.detection_column_arrays(("mjd",), min_mjd=60020.0)["mjd"][0].tolist() == [60020.0, 60030.0]
    assert hist.detection_column_arrays(("mjd",), max_mjd=60010.0)["mjd"][0].tolist() == [60000.0, 60010.0]
    for lo, hi in ((60025.0, 60005.0), (math.inf, -math.inf), (math.inf, math.inf), (-math.inf, -math.inf)):
        inv_arr = hist.detection_column_arrays(("mjd", "score"), min_mjd=lo, max_mjd=hi)
        assert inv_arr["mjd"][0].size == 0 and inv_arr["mjd"][0].flags.writeable is False
        assert inv_arr["score"][0].size == 0 and inv_arr["score"][1] is None
        inv_col = hist.detection_columns(("mjd", "score"), min_mjd=lo, max_mjd=hi)
        assert len(inv_col["mjd"]) == 0 and inv_col["score"].dtype == pd.Float64Dtype()


def test_scene_history_buffers_extras_nan_mjd_and_retained_views() -> None:
    """SceneHistory handles det_extra polymorphism, NaN MJD atomicity, retained views, and dtype fallbacks."""
    # (a1) det_extra scalar float (1-row visit) <-> 1D ndarray (2-row visit) polymorphism
    h_poly = SceneHistory()
    obj_a = pd.DataFrame({"local_object_id": [0], "ra": [15.0], "dec": [-5.0]})
    obj_b = pd.DataFrame({"local_object_id": [0], "ra": [15.5], "dec": [-5.5]})
    h_poly._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"local_object_id": pd.array([0], dtype=pd.Int64Dtype()), "ra": [15.0]}),
        None,
        obj_a,
        scene_id=0,
    )
    h_poly._append_visit(
        VisitContext(1, 60005.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"local_object_id": pd.array([0, 0], dtype=pd.Int64Dtype()), "ra": [15.4, 15.6]}),
        None,
        obj_b,
        scene_id=0,
    )
    assert h_poly._det_homogeneous is True
    assert isinstance(h_poly._det_extras[0]["obj_ra"], float)
    assert isinstance(h_poly._det_extras[1]["obj_ra"], np.ndarray)
    poly_arr = h_poly.detection_column_arrays(("obj_ra", "obj_dec"))
    np.testing.assert_allclose(poly_arr["obj_ra"][0], [15.0, 15.5, 15.5])
    np.testing.assert_allclose(poly_arr["obj_dec"][0], [-5.0, -5.5, -5.5])

    # (a2) det_extra precedence over partial-NaN obj_ra/obj_dec already present in detections
    h_over = SceneHistory()
    h_over._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "obj_ra": [np.nan],
                "obj_dec": [np.nan],
            }
        ),
        None,
        obj_a,
        scene_id=0,
    )
    h_over._append_visit(
        VisitContext(1, 60005.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "local_object_id": pd.array([0, 0], dtype=pd.Int64Dtype()),
                "obj_ra": [np.nan, 16.0],
                "obj_dec": [np.nan, -6.0],
            }
        ),
        None,
        obj_b,
        scene_id=0,
    )
    assert h_over._det_homogeneous is True
    over_arr = h_over.detection_column_arrays(("obj_ra", "obj_dec"))
    np.testing.assert_allclose(over_arr["obj_ra"][0], [15.0, 15.5, 16.0])
    np.testing.assert_allclose(over_arr["obj_dec"][0], [-5.0, -5.5, -6.0])
    np.testing.assert_allclose(h_over.detection_columns(("obj_ra",))["obj_ra"].to_numpy(), [15.0, 15.5, 16.0])

    # (b) Atomic rollback on failed forced validation vs valid NaN / decreasing MJD fallback
    h_mjd = SceneHistory()
    h_mjd._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"ra": [1.0]}),
        None,
        None,
        scene_id=0,
    )
    h_mjd._append_visit(
        VisitContext(1, 60005.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"ra": [2.0]}),
        None,
        None,
        scene_id=0,
    )
    assert h_mjd._det_mjd_sorted is True
    for bad_mjd, bad_obs in ((float("nan"), 2), (59990.0, 2)):
        with pytest.raises(ValueError, match="obs_idx"):
            h_mjd._append_visit(
                VisitContext(bad_obs, bad_mjd, "r", 0.2, 0.0, 0.3, None),
                pd.DataFrame({"ra": [9.0]}),
                pd.DataFrame({"obs_idx": [999], "forced_flux": [1.0]}),
                None,
                scene_id=0,
            )
    assert h_mjd._det_mjd_sorted is True and h_mjd.n_detections == 2

    h_mjd._append_visit(
        VisitContext(2, float("nan"), "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"ra": [3.0]}),
        None,
        None,
        scene_id=0,
    )
    assert h_mjd._det_mjd_sorted is False
    unbounded = h_mjd.detection_column_arrays(("mjd", "ra"))
    assert unbounded["ra"][0].tolist() == [1.0, 2.0, 3.0] and math.isnan(float(unbounded["mjd"][0][2]))
    bounded_inf = h_mjd.detection_column_arrays(("mjd", "ra"), min_mjd=-math.inf, max_mjd=math.inf)
    assert bounded_inf["ra"][0].tolist() == [1.0, 2.0]
    bounded_cols = h_mjd.detection_columns(("mjd", "ra"), min_mjd=60000.0, max_mjd=60010.0)
    assert bounded_cols["ra"].tolist() == [1.0, 2.0] and list(bounded_cols["ra"].index) == [0, 1]

    # Decreasing MJD with nullable Int64/Float64 exercises mask_readonly & mask_series with _valid != None
    h_dec = SceneHistory()
    for obs_idx, mjd, ra, oid, sc in (
        (0, 60010.0, 10.0, 10, 0.8),
        (1, 60000.0, 20.0, pd.NA, pd.NA),
        (2, 60005.0, 30.0, 20, 0.6),
        (3, 60015.0, 40.0, 30, 0.9),
    ):
        h_dec._append_visit(
            VisitContext(obs_idx, mjd, "r", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "ra": [ra],
                    "local_object_id": pd.array([oid], dtype=pd.Int64Dtype()),
                    "score": pd.array([sc], dtype=pd.Float64Dtype()),
                }
            ),
            None,
            None,
            scene_id=0,
        )
    assert h_dec._det_mjd_sorted is False
    dec_arr = h_dec.detection_column_arrays(
        ("mjd", "ra", "local_object_id", "score"), min_mjd=60000.0, max_mjd=60005.0
    )
    assert dec_arr["ra"][0].tolist() == [20.0, 30.0] and dec_arr["ra"][0].flags.writeable is False
    assert dec_arr["local_object_id"][1] is not None and dec_arr["local_object_id"][1].tolist() == [
        False,
        True,
    ]
    assert (
        dec_arr["local_object_id"][1].flags.writeable is False and int(dec_arr["local_object_id"][0][1]) == 20
    )
    assert dec_arr["score"][1] is not None and dec_arr["score"][1].tolist() == [False, True]
    assert math.isnan(float(dec_arr["score"][0][0])) and float(dec_arr["score"][0][1]) == pytest.approx(0.6)
    dec_cols = h_dec.detection_columns(("local_object_id", "score"), min_mjd=60000.0, max_mjd=60005.0)
    assert dec_cols["local_object_id"].name == "local_object_id" and pd.isna(
        dec_cols["local_object_id"].iloc[0]
    )
    assert dec_cols["score"].name == "score" and dec_cols["score"].dtype == pd.Float64Dtype()
    # Subset with no nulls returns valid_mask=None even when buffer._valid is allocated
    dec_clean = h_dec.detection_column_arrays(("local_object_id", "score"), min_mjd=60005.0, max_mjd=60015.0)
    assert dec_clean["local_object_id"][1] is None and dec_clean["score"][1] is None
    assert dec_clean["local_object_id"][0].tolist() == [10, 20, 30]
    assert h_dec.detection_column_arrays(("ra",), min_mjd=60008.0, max_mjd=60002.0)["ra"][0].size == 0

    # (c) Retained read-only views stay valid across appends, _data/_valid reallocations, and het transition
    h_ret = SceneHistory()
    for i in range(4):
        h_ret._append_visit(
            VisitContext(i, 60000.0 + i, "r", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "ra": [10.0 + i],
                    "local_object_id": pd.array([i], dtype=pd.Int64Dtype()),
                    "score": pd.array([0.5 + 0.01 * i], dtype=pd.Float64Dtype()),
                }
            ),
            None,
            None,
            scene_id=0,
        )
    v_before_na = h_ret.detection_column_arrays(("mjd", "ra", "local_object_id", "score"))
    early_ra, early_oid = v_before_na["ra"][0], v_before_na["local_object_id"][0]
    assert early_ra.flags.writeable is False and v_before_na["local_object_id"][1] is None

    # Introduce pd.NA at row 4 (allocating _valid at cap=16), retain view, then grow past cap=16 and cap=32
    h_ret._append_visit(
        VisitContext(4, 60004.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "ra": [14.0],
                "local_object_id": pd.array([pd.NA], dtype=pd.Int64Dtype()),
                "score": pd.array([pd.NA], dtype=pd.Float64Dtype()),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    v_after_na = h_ret.detection_column_arrays(("local_object_id", "score"))
    after_oid_vals, after_oid_valid = v_after_na["local_object_id"]
    after_sc_vals, after_sc_valid = v_after_na["score"]
    assert after_oid_valid is not None and after_sc_valid is not None
    assert after_oid_valid.tolist() == [True, True, True, True, False]
    assert after_oid_valid.flags.writeable is False and after_sc_valid.flags.writeable is False

    for i in range(5, 40):
        is_na = i % 7 == 0
        h_ret._append_visit(
            VisitContext(i, 60000.0 + i, "r", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "ra": [10.0 + i],
                    "local_object_id": pd.array([pd.NA if is_na else i], dtype=pd.Int64Dtype()),
                    "score": pd.array([pd.NA if is_na else 0.5 + 0.01 * i], dtype=pd.Float64Dtype()),
                }
            ),
            None,
            None,
            scene_id=0,
        )
    v_mid = h_ret.detection_column_arrays(("ra", "local_object_id"), min_mjd=60005.0, max_mjd=60010.0)
    mid_ra = v_mid["ra"][0]
    assert mid_ra.flags.writeable is False
    assert v_mid["local_object_id"][1] is not None and v_mid["local_object_id"][1].tolist() == [
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    full_ret = h_ret.detection_column_arrays(("local_object_id", "score"))
    assert full_ret["local_object_id"][1] is not None
    expected_valid = [not (i == 4 or (i >= 5 and i % 7 == 0)) for i in range(40)]
    assert full_ret["local_object_id"][1].tolist() == expected_valid
    assert full_ret["score"][1] is not None and full_ret["score"][1].tolist() == expected_valid
    np.testing.assert_array_equal(early_ra, np.array([10.0, 11.0, 12.0, 13.0]))
    np.testing.assert_array_equal(early_oid, np.array([0, 1, 2, 3], dtype=np.int64))
    assert after_oid_valid.tolist() == [True, True, True, True, False]
    assert math.isnan(float(after_sc_vals[4]))

    # Heterogeneous chunk clears _col_buffers & _col_cache while all retained views remain intact
    h_ret._append_visit(
        VisitContext(40, 60040.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "ra": [50.0],
                "local_object_id": pd.array([40], dtype=pd.Int64Dtype()),
                "score": pd.array([0.9], dtype=pd.Float64Dtype()),
                "late_col": [99],
            }
        ),
        None,
        None,
        scene_id=0,
    )
    assert h_ret._det_homogeneous is False and not h_ret._col_buffers
    np.testing.assert_array_equal(early_ra, np.array([10.0, 11.0, 12.0, 13.0]))
    np.testing.assert_array_equal(early_oid, np.array([0, 1, 2, 3], dtype=np.int64))
    assert after_oid_valid.tolist() == [True, True, True, True, False]
    assert after_oid_vals[:4].tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(mid_ra, np.arange(15.0, 21.0))
    assert early_ra.flags.writeable is False and mid_ra.flags.writeable is False
    post_het = h_ret.detection_column_arrays(("ra", "late_col"), min_mjd=60039.0, max_mjd=60040.0)
    np.testing.assert_array_equal(post_het["ra"][0], np.array([49.0, 50.0]))
    assert post_het["late_col"][1] is not None and post_het["late_col"][1].tolist() == [False, True]
    assert int(post_het["late_col"][0][1]) == 99

    # (d) Unsupported homogeneous dtypes (StringDtype, ArrowDtype, CategoricalDtype, object, BooleanDtype)
    h_unsup = SceneHistory()
    big_u = (1 << 60) + 7
    for idx, (mjd, tag, pa_i, cat, obj_v, flag) in enumerate(
        (
            (60000.0, "s0", big_u, "a", {"k": 0}, True),
            (60010.0, pd.NA, None, "b", None, pd.NA),
            (60020.0, "s2", 42, "a", {"k": 2}, False),
        )
    ):
        det_u = pd.DataFrame(
            {
                "ra": np.array([float(idx)], dtype=np.float64),
                "str_col": pd.Series([tag], dtype=pd.StringDtype()),
                "arrow_i64": pd.Series(pa.array([pa_i], type=pa.int64()), dtype=pd.ArrowDtype(pa.int64())),
                "cat_col": pd.Series(pd.Categorical([cat], categories=["a", "b"])),
                "obj_col": pd.Series([obj_v], dtype=object),
                "bool_col": pd.Series(pd.array([flag], dtype=pd.BooleanDtype())),
            }
        )
        h_unsup._append_visit(VisitContext(idx, mjd, "r", 0.2, 0.0, 0.3, None), det_u, None, None, scene_id=0)
    assert h_unsup._det_homogeneous is True
    req = ("ra", "str_col", "arrow_i64", "cat_col", "obj_col", "bool_col")
    u_cols = h_unsup.detection_columns(req, min_mjd=60000.0, max_mjd=60010.0)
    assert u_cols["str_col"].dtype == pd.StringDtype() and pd.isna(u_cols["str_col"].iloc[1])
    assert (
        u_cols["arrow_i64"].dtype == pd.ArrowDtype(pa.int64()) and int(u_cols["arrow_i64"].iloc[0]) == big_u
    )
    assert isinstance(u_cols["cat_col"].dtype, pd.CategoricalDtype)
    assert u_cols["bool_col"].dtype == pd.BooleanDtype() and bool(u_cols["bool_col"].iloc[0]) is True
    u_arrs = h_unsup.detection_column_arrays(req, min_mjd=60000.0, max_mjd=60010.0)
    assert u_arrs["arrow_i64"][0].dtype == np.int64 and int(u_arrs["arrow_i64"][0][0]) == big_u
    assert u_arrs["arrow_i64"][1] is not None and u_arrs["arrow_i64"][1].tolist() == [True, False]
    assert u_arrs["bool_col"][0].dtype == np.bool_ and u_arrs["bool_col"][1] is not None
    assert u_arrs["str_col"][1] is not None and u_arrs["str_col"][1].tolist() == [True, False]
    for vals, valid in u_arrs.values():
        assert vals.flags.writeable is False
        if valid is not None:
            assert valid.flags.writeable is False


def test_scene_history_buffer_geometric_reallocation_count() -> None:
    """Appending 512 single-row visits triggers O(log N) geometric buffer reallocations (<= 12)."""
    bands = ("u", "g", "r", "i", "z", "y")
    hist = SceneHistory()
    tracked_cols = ("mjd", "ra", "local_object_id", "filter")
    seen_ptrs: dict[str, set[int]] = {c: set() for c in tracked_cols}
    retained: list[object] = []
    retained_filters: list[tuple[np.ndarray, list[str]]] = []
    for i in range(512):
        mjd = 60000.0 + float(i)
        band = bands[i % len(bands)]
        det = pd.DataFrame(
            {
                "ra": np.array([10.0 + 1e-4 * i], dtype=np.float64),
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
        )
        hist._append_visit(VisitContext(i, mjd, band, 0.2, 0.0, 0.3, None), det, None, None, scene_id=0)
        unb = hist.detection_column_arrays(tracked_cols)
        for col in tracked_cols:
            arr = unb[col][0]
            ptr = arr.__array_interface__["data"][0]
            if ptr not in seen_ptrs[col]:
                seen_ptrs[col].add(ptr)
                retained.append(arr)
                if col == "filter":
                    retained_filters.append((arr, [bands[k % len(bands)] for k in range(i + 1)]))
        win = hist.detection_column_arrays(tracked_cols, min_mjd=mjd - 50.0, max_mjd=mjd)
        expected_len = min(i + 1, 51)
        assert win["mjd"][0].size == expected_len
        assert win["ra"][0].size == expected_len
        assert win["local_object_id"][1] is None
        assert win["filter"][0].dtype == np.dtype(object) and win["filter"][1] is None

    assert "filter" in hist._col_buffers
    for col in tracked_cols:
        assert len(seen_ptrs[col]) <= 12
    assert len(retained) >= 4
    for view, expected in retained_filters:
        assert view.flags.writeable is False and view.tolist() == expected
    last_win = hist.detection_column_arrays(("mjd", "ra", "filter"), min_mjd=60461.0, max_mjd=60511.0)
    np.testing.assert_array_equal(last_win["mjd"][0], np.arange(60461.0, 60512.0))
    assert last_win["filter"][0].tolist() == [bands[k % len(bands)] for k in range(461, 512)]


def test_scene_history_filter_buffer_windowing_fallback_and_reallocations() -> None:
    """SceneHistory buffers extra 'filter' with isolated StringDtype, non-monotonic MJD, and fallback."""
    bands = ("u", "g", "r", "i", "z", "y")
    hist = SceneHistory()
    for i in range(18):
        det = pd.DataFrame({"ra": np.array([10.0 + i], dtype=np.float64)})
        hist._append_visit(
            VisitContext(i, 60000.0 + float(i), bands[i % len(bands)], 0.2, 0.0, 0.3, None),
            det,
            None,
            None,
            scene_id=0,
        )

    # Inclusive window slicing, inverted bounds, and isolated StringDtype Series projection
    win_arr = hist.detection_column_arrays(("filter",), min_mjd=60010.0, max_mjd=60015.0)
    assert "filter" in hist._col_buffers
    assert win_arr["filter"][0].dtype == np.dtype(object)
    assert win_arr["filter"][0].flags.writeable is False and win_arr["filter"][1] is None
    assert win_arr["filter"][0].tolist() == [bands[k % len(bands)] for k in range(10, 16)]

    inv_arr = hist.detection_column_arrays(("filter",), min_mjd=60020.0, max_mjd=60010.0)
    assert inv_arr["filter"][0].dtype == np.dtype(object) and inv_arr["filter"][0].size == 0
    assert inv_arr["filter"][0].flags.writeable is False and inv_arr["filter"][1] is None

    win_ser = hist.detection_columns(("filter",), min_mjd=60010.0, max_mjd=60015.0)["filter"]
    assert win_ser.name == "filter" and win_ser.dtype == pd.StringDtype()
    assert isinstance(win_ser.index, pd.RangeIndex) and list(win_ser.index) == list(range(6))
    assert win_ser.tolist() == [bands[k % len(bands)] for k in range(10, 16)]
    win_ser.iloc[0] = "MUTATED"
    assert (
        hist.detection_columns(("filter",), min_mjd=60010.0, max_mjd=60010.0)["filter"].iloc[0]
        == bands[10 % len(bands)]
    )

    empty_ser = hist.detection_columns(("filter",), min_mjd=60020.0, max_mjd=60010.0)["filter"]
    assert len(empty_ser) == 0 and empty_ser.dtype == pd.StringDtype() and empty_ser.name == "filter"

    # Non-monotonic MJD history with buffered 'filter'
    h_nonmono = SceneHistory()
    for obs_idx, mjd, band in ((0, 60020.0, "i"), (1, 60000.0, "u"), (2, 60010.0, "g"), (3, 60030.0, "r")):
        det_nm = pd.DataFrame({"ra": np.array([10.0], dtype=np.float64)})
        h_nonmono._append_visit(
            VisitContext(obs_idx, mjd, band, 0.2, 0.0, 0.3, None), det_nm, None, None, scene_id=0
        )
    assert h_nonmono._det_mjd_sorted is False
    nm_arr = h_nonmono.detection_column_arrays(("filter",), min_mjd=60000.0, max_mjd=60020.0)
    assert "filter" in h_nonmono._col_buffers and nm_arr["filter"][0].tolist() == ["i", "u", "g"]
    assert nm_arr["filter"][0].flags.writeable is False and nm_arr["filter"][1] is None
    nm_ser = h_nonmono.detection_columns(("filter",), min_mjd=60000.0, max_mjd=60020.0)["filter"]
    assert nm_ser.tolist() == ["i", "u", "g"] and nm_ser.dtype == pd.StringDtype()

    # Custom stage writing 'filter' directly into detections bypasses _ColumnBuffer and preserves dtype
    cat_dtype = pd.CategoricalDtype(categories=["u", "g", "r"])
    h_custom = SceneHistory()
    for obs_idx, mjd, band in ((0, 60000.0, "u"), (1, 60005.0, "g"), (2, 60010.0, "r")):
        det_c = pd.DataFrame(
            {
                "ra": np.array([10.0 + obs_idx], dtype=np.float64),
                "filter": pd.Series([band], dtype=cat_dtype),
            }
        )
        h_custom._append_visit(
            VisitContext(obs_idx, mjd, band, 0.2, 0.0, 0.3, None), det_c, None, None, scene_id=0
        )
    assert h_custom._det_homogeneous is True and "filter" not in h_custom._det_extras[0]
    c_arr = h_custom.detection_column_arrays(("filter",), min_mjd=60000.0, max_mjd=60005.0)
    assert "filter" not in h_custom._col_buffers and c_arr["filter"][0].tolist() == ["u", "g"]
    assert c_arr["filter"][0].flags.writeable is False and c_arr["filter"][1] is None
    c_ser = h_custom.detection_columns(("filter",), min_mjd=60000.0, max_mjd=60005.0)["filter"]
    assert c_ser.dtype == cat_dtype and c_ser.tolist() == ["u", "g"] and c_ser.name == "filter"


def test_payload_refs_and_scene_context() -> None:
    """Payload reference dataclasses validate scalar values and skip_if_detected precondition."""
    sc = SceneContext(scene_id=3, region=(0, 0))
    assert sc.scene_id == 3 and sc.region == (0, 0)

    dref = DetectionRowRef(obs_idx=1, column="stamp_id", value=42)
    assert dref.value == 42
    with pytest.raises(TypeError, match="scalar"):
        DetectionRowRef(obs_idx=1, column="stamp_id", value=[1, 2])

    oref = ObjectRowRef(local_object_id=0, obs_idx=1, skip_if_detected=True)
    assert oref.skip_if_detected is True
    with pytest.raises(ValueError, match="obs_idx"):
        ObjectRowRef(local_object_id=0, obs_idx=None, skip_if_detected=True)

    rp = ResolvedPayload(stage_key="stamps", object_id=10, obs_idx=1, payload={"k": 1})
    assert rp.object_id == 10


def test_gaussian_psf_model(simple_obstable: ObsTable, seeing_only_obstable: ObsTable) -> None:
    """GaussianPSFModel computes fwhm, moments, effective_area, and normalized PSF renders."""
    psf = GaussianPSFModel(simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0], dtype=np.int64))[0])
    assert psf.fwhm(0) == pytest.approx(sigma0 / FWHM_TO_SIGMA, rel=1e-12)
    assert psf.adaptive_moments(0) == pytest.approx((sigma0**2, sigma0**2, 0.0), rel=1e-12)
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=np.array([0]))[0])
    assert psf.effective_area(0) == pytest.approx(expected_area, rel=1e-12)

    with pytest.raises(TypeError):
        psf.fwhm(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        psf.effective_area(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of range"):
        psf.effective_area(99)

    # Seeing-only ObsTable without pixel_scale: fwhm/moments work, effective_area raises clearly
    psf_no_pix = GaussianPSFModel(seeing_only_obstable)
    sig_only = 0.7 * FWHM_TO_SIGMA
    assert psf_no_pix.fwhm(0) == pytest.approx(0.7, rel=1e-12)
    assert psf_no_pix.adaptive_moments(0) == pytest.approx((sig_only**2, sig_only**2, 0.0), rel=1e-12)
    with pytest.raises(ValueError, match="pixel_scale"):
        psf_no_pix.effective_area(0)

    # Seeing + pixel_scale (no psf_footprint) falls back to 4 * pi * (sigma / pixel_scale)**2
    obs_seeing_pix = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.8]}),
        pixel_scale=0.2,
        survey_name="test_s",
    )
    sig_sp = 0.8 * FWHM_TO_SIGMA
    assert GaussianPSFModel(obs_seeing_pix).effective_area(0) == pytest.approx(
        4.0 * math.pi * (sig_sp / 0.2) ** 2, rel=1e-12
    )

    # Non-positive or per-band boolean psf_footprint rejected even when psf_footprint is present
    obs_bad_fp = ObsTable(
        pd.DataFrame(
            {"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "psf_footprint": [-1.0]}
        ),
        pixel_scale=0.2,
        survey_name="bad_fp",
    )
    with pytest.raises(ValueError, match="psf_footprint"):
        GaussianPSFModel(obs_bad_fp).effective_area(0)
    obs_bool_fp = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        psf_footprint={"r": True},
        survey_name="bool_fp",
    )
    with pytest.raises(ValueError, match="psf_footprint"):
        GaussianPSFModel(obs_bool_fp).effective_area(0)
    with pytest.raises(ValueError, match="psf_footprint"):
        GaussianPSFModel(obs_bool_fp).fwhm(0)
    obs_bool_seeing = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        seeing={"r": True},
        survey_name="bool_seeing",
    )
    with pytest.raises(ValueError, match="seeing"):
        GaussianPSFModel(obs_bool_seeing).fwhm(0)
    with pytest.raises(ValueError, match="seeing"):
        GaussianPSFModel(obs_bool_seeing).effective_area(0)

    # Render tests: native, oversampled, pixel-convolved, and shifted center
    img_native = psf.render(0, PSFGridSpec(shape=(31, 31), pixel_scale=0.2))
    assert img_native.shape == (31, 31) and img_native.dtype == np.float64
    assert float(img_native.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(img_native.min()) >= 0.0
    np.testing.assert_allclose(img_native, img_native[::-1, :], atol=1e-15)
    np.testing.assert_allclose(img_native, img_native[:, ::-1], atol=1e-15)

    img_conv = psf.render(0, PSFGridSpec(shape=(31, 31), pixel_scale=0.2, convolve_pixel=True))
    assert float(img_conv.sum()) == pytest.approx(1.0, abs=1e-12)
    coords = (np.arange(31) - 15.0) * 0.2
    x2 = coords[None, :] ** 2
    assert float(np.sum(img_conv * x2)) - float(np.sum(img_native * x2)) == pytest.approx(
        0.2**2 / 12.0, rel=5e-3
    )

    img_over = psf.render(
        0,
        PSFGridSpec(shape=(61, 61), pixel_scale=0.2, oversampling=2, center_offset=(0.15, -0.10)),
    )
    assert float(img_over.sum()) == pytest.approx(1.0, abs=1e-12)
    c_over = (np.arange(61) - 30.0) * 0.1
    assert float(np.sum(img_over * c_over[None, :])) == pytest.approx(0.15, abs=1e-4)
    assert float(np.sum(img_over * c_over[:, None])) == pytest.approx(-0.10, abs=1e-4)

    for bad_spec in (
        {"shape": (0, 11), "pixel_scale": 0.2},
        {"shape": (11, 11), "pixel_scale": -0.2},
        {"shape": (11, 11), "pixel_scale": 0.2, "oversampling": 0},
    ):
        with pytest.raises(ValueError):
            PSFGridSpec(**bad_spec)  # type: ignore[arg-type]


class _DummyStage:
    """Minimal stage-like test double for exercising Workspace contracts directly."""

    def __init__(
        self,
        *,
        scope: str = "visit",
        on_demand: bool = False,
        reads: tuple[str, ...] = (),
        writes: tuple[str, ...] = (),
        fn: Callable[[Workspace], None] | None = None,
    ) -> None:
        self.scope = scope
        self.on_demand = on_demand
        self.reads = reads
        self.writes = writes
        self._fn = fn
        self.calls: int = 0

    def run(self, work: Workspace) -> None:
        self.calls += 1
        if self._fn is not None:
            self._fn(work)


def test_workspace_guard_outside_stage_and_undeclared_access(
    make_workspace: Callable[..., Workspace],
) -> None:
    """Workspace blocks access outside active stage frames, undeclared reads/writes, and read-only writes."""
    work = make_workspace()
    assert work.stamp_size == 51 and work.stage_dir is None and work.visit is None

    with pytest.raises(WorkspaceAccessError):
        _ = work["components"]
    with pytest.raises(WorkspaceAccessError):
        work["detections"] = empty_detections_frame()
    with pytest.raises(WorkspaceAccessError):
        work.defer_payload("k", ObjectRowRef(0), "p")
    with pytest.raises(WorkspaceAccessError):
        work.add_nested_rows("tbl", [{"local_object_id": 0}])

    st = _DummyStage(reads=("components",), writes=("detections",))
    with work._stage_scope(
        1, st, reads=frozenset({"components"}), writes=frozenset({"detections"}), nested_specs={}
    ):
        assert len(work["components"]) == 1
        with pytest.raises(WorkspaceAccessError, match="_DummyStage.*objects"):
            _ = work["objects"]
        with pytest.raises(WorkspaceAccessError, match="_DummyStage.*forced"):
            work["forced"] = empty_forced_frame()
        with pytest.raises(WorkspaceAccessError, match="read-only"):
            work["components"] = None
        with pytest.raises(WorkspaceAccessError, match="read-only"):
            work["history"] = None

    reader = _DummyStage(reads=("objects", "detections"))
    with work._stage_scope(
        2, reader, reads=frozenset({"objects", "detections"}), writes=frozenset(), nested_specs={}
    ):
        assert work["objects"] is None
        with pytest.raises(WorkspaceAccessError, match="detections"):
            _ = work["detections"]


def test_workspace_readonly_dataframe_mutation_isolation(make_workspace: Callable[..., Workspace]) -> None:
    """Read-only DataFrame access returns a deep copy preventing in-place mutation under pandas>=2.2."""
    work = make_workspace()
    det = pd.DataFrame({"scene_id": [0], "obs_idx": [0], "flux": [50.0]})
    with work._stage_scope(
        1,
        _DummyStage(writes=("detections",)),
        reads=frozenset(),
        writes=frozenset({"detections"}),
        nested_specs={},
    ):
        work["detections"] = det

    with work._stage_scope(
        2,
        _DummyStage(reads=("detections",)),
        reads=frozenset({"detections"}),
        writes=frozenset(),
        nested_specs={},
    ):
        view = work["detections"]
        view.loc[0, "flux"] = -999.0

    with work._stage_scope(
        3,
        _DummyStage(reads=("detections",), writes=("detections",)),
        reads=frozenset({"detections"}),
        writes=frozenset({"detections"}),
        nested_specs={},
    ):
        assert work["detections"].loc[0, "flux"] == pytest.approx(50.0)


def test_workspace_nested_on_demand_unset_none_and_unwinding(
    make_workspace: Callable[..., Workspace],
) -> None:
    """Nested 4-deep on_demand preserves visit=None in scene stages, caches None, and unwinds on error."""
    work = make_workspace(extra_lifetimes={"_tmpl_cache": "scene"})
    observed_visits: dict[str, VisitContext | None] = {}

    def run_a(w: Workspace) -> None:
        observed_visits["A"] = w.visit
        w["static_light"] = "static_cache"

    def run_b(w: Workspace) -> None:
        observed_visits["B"] = w.visit
        cache = w["_tmpl_cache"] or {"built": 0}
        assert w["static_light"] == "static_cache"
        cache["built"] += 1
        w["_tmpl_cache"] = cache
        w["template"] = f"tmpl_{cache['built']}"

    def run_c(w: Workspace) -> None:
        observed_visits["C"] = w.visit
        w["difference_image"] = f"diff({w['template']})"

    def run_d(w: Workspace) -> None:
        observed_visits["D"] = w.visit
        assert w["difference_image"] == f"diff(tmpl_{stage_b.calls})"
        assert w["difference_image"] == f"diff(tmpl_{stage_b.calls})"

    stage_a = _DummyStage(scope="scene", on_demand=True, writes=("static_light",), fn=run_a)
    stage_b = _DummyStage(
        scope="visit",
        on_demand=True,
        reads=("static_light", "_tmpl_cache"),
        writes=("template", "_tmpl_cache"),
        fn=run_b,
    )
    stage_c = _DummyStage(
        scope="visit", on_demand=True, reads=("template",), writes=("difference_image",), fn=run_c
    )
    stage_d = _DummyStage(scope="visit", reads=("difference_image",), fn=run_d)

    work._register_on_demand(
        "static_light",
        stage_index=1,
        stage=stage_a,
        reads=frozenset(),
        writes=frozenset({"static_light"}),
        nested_specs={},
        scope="scene",
    )
    for prod in ("template", "_tmpl_cache"):
        work._register_on_demand(
            prod,
            stage_index=2,
            stage=stage_b,
            reads=frozenset({"static_light", "_tmpl_cache"}),
            writes=frozenset({"template", "_tmpl_cache"}),
            nested_specs={},
            scope="visit",
        )
    work._register_on_demand(
        "difference_image",
        stage_index=3,
        stage=stage_c,
        reads=frozenset({"template"}),
        writes=frozenset({"difference_image"}),
        nested_specs={},
        scope="visit",
    )

    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)

    work._set_visit(v0)
    with work._stage_scope(
        4, stage_d, reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
    ):
        stage_d.run(work)
    assert (stage_a.calls, stage_b.calls, stage_c.calls) == (1, 1, 1)
    assert observed_visits == {"A": None, "B": v0, "C": v0, "D": v0}

    # Visit 2: visit products clear, scene products (static_light & _tmpl_cache) persist
    work._clear_visit_products()
    work._set_visit(v1)
    with work._stage_scope(
        4, stage_d, reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
    ):
        stage_d.run(work)
    assert (stage_a.calls, stage_b.calls, stage_c.calls) == (1, 2, 2)
    assert work._get_internal("_tmpl_cache") == {"built": 2}

    # Explicit None does not re-trigger; failing to write raises WorkspaceAccessError
    none_calls = 0

    def write_none(w: Workspace) -> None:
        nonlocal none_calls
        none_calls += 1
        w["science_image"] = None

    work._register_on_demand(
        "science_image",
        stage_index=5,
        stage=_DummyStage(scope="visit", on_demand=True, writes=("science_image",), fn=write_none),
        reads=frozenset(),
        writes=frozenset({"science_image"}),
        nested_specs={},
        scope="visit",
    )
    with work._stage_scope(
        6,
        _DummyStage(reads=("science_image",)),
        reads=frozenset({"science_image"}),
        writes=frozenset(),
        nested_specs={},
    ):
        assert work["science_image"] is None and work["science_image"] is None
    assert none_calls == 1

    work._register_on_demand(
        "warped_template",
        stage_index=7,
        stage=_DummyStage(scope="visit", on_demand=True, writes=("warped_template",), fn=lambda _w: None),
        reads=frozenset(),
        writes=frozenset({"warped_template"}),
        nested_specs={},
        scope="visit",
    )
    with work._stage_scope(
        8,
        _DummyStage(reads=("warped_template",)),
        reads=frozenset({"warped_template"}),
        writes=frozenset(),
        nested_specs={},
    ):
        with pytest.raises(WorkspaceAccessError, match="without writing"):
            _ = work["warped_template"]

    # Exception inside nested scene on_demand producer unwinds stack and restores work.visit
    work_err = make_workspace()
    work_err._set_visit(v0)

    def _boom(_w: Workspace) -> None:
        raise RuntimeError("boom in scene producer")

    work_err._register_on_demand(
        "static_light",
        stage_index=1,
        stage=_DummyStage(scope="scene", on_demand=True, writes=("static_light",), fn=_boom),
        reads=frozenset(),
        writes=frozenset({"static_light"}),
        nested_specs={},
        scope="scene",
    )
    with work_err._stage_scope(
        2,
        _DummyStage(reads=("static_light",)),
        reads=frozenset({"static_light"}),
        writes=frozenset(),
        nested_specs={},
    ):
        with pytest.raises(RuntimeError, match="boom in scene producer"):
            _ = work_err["static_light"]
        assert work_err.visit == v0
    with pytest.raises(WorkspaceAccessError):
        _ = work_err["components"]


def test_workspace_defer_payload_and_add_nested_rows(make_workspace: Callable[..., Workspace]) -> None:
    """Workspace validates add_nested_rows (incl. 64-bit ints/Arrow) and resolves DetectionRowRef payloads."""
    work = make_workspace()
    stamp_type = pa.list_(pa.float32(), 4)
    big_i64, big_u64 = (1 << 60) + 1, (1 << 63) + 1
    nested_spec = ColumnSpec(
        "band_updates",
        "nested",
        subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
    )
    rich_spec = ColumnSpec(
        "rich_tbl",
        "nested",
        subcolumns={
            "big_id": np.int64,
            "big_uid": np.uint64,
            "val_f": np.float64,
            "label_pa": pa.string(),
            "stamp_pa": stamp_type,
        },
    )
    st = _DummyStage(writes=("detections",))

    with work._stage_scope(
        1,
        st,
        reads=frozenset(),
        writes=frozenset({"detections"}),
        nested_specs={"band_updates": nested_spec, "rich_tbl": rich_spec},
    ):
        with pytest.raises(WorkspaceAccessError, match="unknown_tbl"):
            work.add_nested_rows("unknown_tbl", [{"local_object_id": 0}])
        with pytest.raises(WorkspaceAccessError, match="local_object_id"):
            work.add_nested_rows("band_updates", [{"obs_idx": 0}])
        with pytest.raises(WorkspaceAccessError, match="bogus"):
            work.add_nested_rows("band_updates", [{"local_object_id": 0, "bogus": 1.0}])

        rows_df = pd.DataFrame(
            {
                "local_object_id": np.array([0], dtype=np.int64),
                "obs_idx": pd.array([1], dtype=pd.Int64Dtype()),
                "flux_mean": np.array([42.5], dtype=np.float64),
            },
            index=[99],
        )
        work.add_nested_rows("band_updates", rows_df)
        rows_df.loc[99, "local_object_id"] = 77
        rows_df.loc[99, "obs_idx"] = 777
        rows_df.loc[99, "flux_mean"] = -999.0

        # Partial mappings & typed Arrow DataFrame preserve 64-bit ints and handle missing Arrow cells
        work.add_nested_rows(
            "rich_tbl",
            [
                {
                    "local_object_id": 0,
                    "big_id": big_i64,
                    "big_uid": big_u64,
                    "val_f": 1.5,
                    "label_pa": "ok",
                    "stamp_pa": [1.0, 2.0, 3.0, 4.0],
                },
                {"local_object_id": 0},
            ],
        )
        typed_df = pd.DataFrame(
            {
                "local_object_id": pd.array([0, 0], dtype=pd.Int64Dtype()),
                "big_id": pd.array([big_i64, pd.NA], dtype=pd.Int64Dtype()),
                "big_uid": pd.array([big_u64, pd.NA], dtype=pd.UInt64Dtype()),
                "val_f": pd.array([2.5, pd.NA], dtype=pd.Float64Dtype()),
                "label_pa": pd.Series(
                    pa.array(["hi", None], type=pa.string()), dtype=pd.ArrowDtype(pa.string()), index=[4, 9]
                ),
                "stamp_pa": pd.Series(
                    pa.array([[5.0, 6.0, 7.0, 8.0], None], type=stamp_type),
                    dtype=pd.ArrowDtype(stamp_type),
                    index=[4, 9],
                ),
            },
            index=[4, 9],
        )
        work.add_nested_rows("rich_tbl", typed_df)

        work.defer_payload(
            "stamps", DetectionRowRef(obs_idx=0, column="_det_key", value="keep"), "payload_keep"
        )
        work.defer_payload(
            "stamps", DetectionRowRef(obs_idx=0, column="_det_key", value="drop"), "payload_drop"
        )
        work.defer_payload(
            "forced", ObjectRowRef(local_object_id=0, obs_idx=0, skip_if_detected=True), "payload_f"
        )

    snap = work._nested_rows_snapshot()
    chunk = snap["band_updates"][0]
    assert list(chunk.index) == [0] and int(chunk.loc[0, "local_object_id"]) == 0
    assert int(chunk.loc[0, "obs_idx"]) == 1 and pd.isna(chunk.loc[0, "filter"])
    assert float(chunk.loc[0, "flux_mean"]) == pytest.approx(42.5)

    r_chunks = snap["rich_tbl"]
    assert int(r_chunks[0]["big_id"].iloc[0]) == big_i64 and pd.isna(r_chunks[0]["big_id"].iloc[1])
    assert int(r_chunks[0]["big_uid"].iloc[0]) == big_u64 and pd.isna(r_chunks[0]["stamp_pa"].iloc[1])
    assert list(r_chunks[1]["stamp_pa"].iloc[0]) == [5.0, 6.0, 7.0, 8.0]
    assert pd.isna(r_chunks[1]["stamp_pa"].iloc[1]) and math.isnan(float(r_chunks[1]["val_f"].iloc[1]))

    surviving = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0], "_det_key": ["keep"]}, index=[5]
    )
    work._resolve_visit_detection_payloads(obs_idx=0, det_df=surviving, det_start_idx=10)
    finalized = work._finalize_scene_payloads()
    assert [(p.payload, p.resolved_history_det_idx) for p in finalized] == [
        ("payload_keep", 10),
        ("payload_f", None),
    ]

    # Duplicate matches raise WorkspaceAccessError; Arrow uint64 > 2**63 matches cleanly
    work2 = make_workspace()
    with work2._stage_scope(1, st, reads=frozenset(), writes=frozenset(), nested_specs={}):
        work2.defer_payload("stamps", DetectionRowRef(obs_idx=0, column="_det_key", value="dup"), "p")
    with pytest.raises(WorkspaceAccessError, match="multiple"):
        work2._resolve_visit_detection_payloads(
            obs_idx=0, det_df=pd.DataFrame({"_det_key": ["dup", "dup"]}), det_start_idx=0
        )

    work_u64 = make_workspace()
    with work_u64._stage_scope(1, st, reads=frozenset(), writes=frozenset(), nested_specs={}):
        work_u64.defer_payload("s", DetectionRowRef(obs_idx=0, column="_uid", value=big_u64), "ok_u64")
        work_u64.defer_payload("s", DetectionRowRef(obs_idx=0, column="_uid", value=999), "miss_u64")
    det_u64 = pd.DataFrame(
        {"_uid": pd.Series(pa.array([1, big_u64], type=pa.uint64()), dtype=pd.ArrowDtype(pa.uint64()))}
    )
    work_u64._resolve_visit_detection_payloads(obs_idx=0, det_df=det_u64, det_start_idx=0)
    fin_u64 = work_u64._finalize_scene_payloads()
    assert len(fin_u64) == 1 and fin_u64[0].payload == "ok_u64" and fin_u64[0].resolved_history_det_idx == 1


def test_workspace_image_cutout_size_default_and_validation(
    make_workspace: Callable[..., Workspace],
    simple_survey_info: SurveyInfo,
) -> None:
    """Workspace defaults image_cutout_size to stamp_size and validates lower bound and type."""
    work = make_workspace(survey_info=simple_survey_info, stamp_size=51)
    assert work.image_cutout_size == 51
    work_wide = make_workspace(survey_info=simple_survey_info, stamp_size=51, image_cutout_size=102)
    assert work_wide.image_cutout_size == 102
    with pytest.raises(ValueError, match="image_cutout_size"):
        make_workspace(survey_info=simple_survey_info, stamp_size=51, image_cutout_size=50)
    with pytest.raises(TypeError, match="image_cutout_size"):
        make_workspace(survey_info=simple_survey_info, stamp_size=51, image_cutout_size=True)


def test_psf_grid_spec_rotation_and_validation() -> None:
    """PSFGridSpec defaults rotation to 0.0 and rejects boolean or non-finite rotation values."""
    default_spec = PSFGridSpec((11, 11), 0.2)
    assert default_spec.rotation == 0.0
    assert isinstance(default_spec.rotation, float)

    rotated_spec = PSFGridSpec((11, 11), 0.2, rotation=37.5)
    assert rotated_spec.rotation == 37.5
    assert isinstance(rotated_spec.rotation, float)

    for bad_rot in (True, False, np.nan, np.inf, -np.inf):
        with pytest.raises((TypeError, ValueError), match="rotation"):
            PSFGridSpec((11, 11), 0.2, rotation=bad_rot)


class _MinimalPSFModel(PSFModel):
    """Minimal concrete PSFModel implementing only the four abstract methods."""

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
        return np.ones(grid_spec.shape, dtype=np.float64) / float(math.prod(grid_spec.shape))

    def effective_area(self, obs_idx: int) -> float:
        return 1.0

    def fwhm(self, obs_idx: int) -> float:
        return 0.7

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        return (0.1, 0.2, 0.05)


def test_psf_model_hooks_and_gaussian_defaults(simple_obstable: ObsTable) -> None:
    """PSFModel supplies conservative forward-compatible defaults and GaussianPSFModel is isotropic."""
    m = _MinimalPSFModel()
    assert m.estimated is m
    assert m.is_isotropic is False
    assert m.native_stamp_half_width(0) is None
    assert m.native_stamp_half_width(0, rotation=45.0) is None
    assert m.max_native_support_half_width() is None

    g = GaussianPSFModel(simple_obstable)
    assert g.is_isotropic is True
    assert g.estimated is g
    assert g.native_stamp_half_width(0) is None
    assert g.max_native_support_half_width() is None
    ixx, iyy, ixy = g.adaptive_moments(0)
    assert math.isfinite(ixx) and math.isfinite(iyy) and math.isfinite(ixy)
    assert ixx > 0.0 and iyy > 0.0 and (ixx * iyy) > (ixy * ixy)
