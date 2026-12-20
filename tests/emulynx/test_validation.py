"""Unit tests for shared internal validation helpers in ``emulynx._validation``."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from emulynx._validation import (
    INT64_MAX,
    INT64_MIN,
    UINT64_SIGN_BIT,
    coerce_float64_array,
    coerce_int64_array,
    has_default_range_index,
    is_missing_scalar,
    is_path_sequence,
    normalize_path_arg,
    normalize_str_mapping,
    normalize_str_tuple,
    require_float,
    require_int,
    require_nonempty_str,
    series_to_int64,
)


def test_validation_module_is_strict_leaf() -> None:
    """_validation.py imports no other emulynx or lightcurvelynx modules."""
    mod_path = Path(__file__).resolve().parents[2] / "src" / "emulynx" / "_validation.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("emulynx", "lightcurvelynx"))
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert not (node.module or "").startswith(("emulynx", "lightcurvelynx"))


def test_scalar_validators_int_float_str_and_missing() -> None:
    """Scalar helpers guard bools, NaN/inf, whitespace, bounds, and custom exc_type."""
    assert is_missing_scalar(None) and is_missing_scalar(pd.NA)
    assert is_missing_scalar(float("nan")) and is_missing_scalar(np.float32("nan"))
    assert not is_missing_scalar(0) and not is_missing_scalar("")
    assert is_path_sequence([Path("a.parquet"), "b.parquet"])
    assert not is_path_sequence("a.parquet") and not is_path_sequence([]) and not is_path_sequence([1])
    assert normalize_path_arg(Path("out"), name="output_path") == Path("out")
    assert normalize_path_arg("out", name="output_path") == Path("out")
    for bad_path_type in (b"/tmp/out", 123, None):
        with pytest.raises(TypeError, match="output_path"):
            normalize_path_arg(bad_path_type, name="output_path")
    for bad_path_str in ("", "   "):
        with pytest.raises(ValueError, match="output_path"):
            normalize_path_arg(bad_path_str, name="output_path")

    assert require_int(np.int64(5), name="k", min_val=0, max_val=10, check_int64=True) == 5
    assert require_int(1 << 80, name="seed", min_val=0) == 1 << 80
    with pytest.raises(TypeError, match="k"):
        require_int(True, name="k")
    with pytest.raises(ValueError, match="k"):
        require_int(True, name="k", exc_type=ValueError)
    with pytest.raises(TypeError, match="k"):
        require_int(1.5, name="k")
    for bad_bound in (-1, 11):
        with pytest.raises(ValueError, match="k"):
            require_int(bad_bound, name="k", min_val=0, max_val=10)
    with pytest.raises(ValueError, match="int64"):
        require_int(INT64_MAX + 1, name="k", check_int64=True)

    assert require_float(np.int64(3), name="x", min_val=0.0, strict_min=True) == 3.0
    assert require_float(0.0, name="x", min_val=0.0, max_val=1.0) == 0.0
    assert require_float(float("inf"), name="x", min_val=0.0, allow_inf=True) == float("inf")
    assert require_float(-float("inf"), name="x", allow_inf=True) == -float("inf")
    for bad in (True, np.bool_(False), float("nan"), float("inf"), -float("inf"), "1.0"):
        with pytest.raises(ValueError, match="x"):
            require_float(bad, name="x")
    for bad_inf in (True, np.bool_(True), float("nan"), "inf"):
        with pytest.raises(ValueError, match="x"):
            require_float(bad_inf, name="x", allow_inf=True)
    with pytest.raises(ValueError, match="x"):
        require_float(-float("inf"), name="x", min_val=0.0, allow_inf=True)
    with pytest.raises(ValueError, match="x"):
        require_float(float("inf"), name="x", max_val=1.0, allow_inf=True)
    with pytest.raises(ValueError, match="x"):
        require_float(0.0, name="x", min_val=0.0, strict_min=True)
    with pytest.raises(ValueError, match="x"):
        require_float(1.5, name="x", max_val=1.0)

    assert require_nonempty_str(" lsst ", name="s") == " lsst "
    with pytest.raises(ValueError, match="whitespace"):
        require_nonempty_str(" lsst", name="s", reject_outer_ws=True)
    for bad_s in (123, "   "):
        with pytest.raises(ValueError, match="s"):
            require_nonempty_str(bad_s, name="s")


def test_coerce_int64_array_and_series_truth_table() -> None:
    """coerce_int64_array and series_to_int64 enforce the int64/shape/hazard truth table."""
    assert INT64_MIN == -(1 << 63) and INT64_MAX == (1 << 63) - 1 and int(UINT64_SIGN_BIT) == 1 << 63

    # Valid scalars, 0D (including int64 fast path), non-contiguous slices, flat-list fast path, N-D, Series.
    s0 = coerce_int64_array(5, name="x", ndim=1, allow_scalar=True)
    assert s0.shape == () and s0.dtype == np.int64 and int(s0) == 5
    s0_i64 = coerce_int64_array(np.array(5, dtype=np.int64), name="x", ndim=1, allow_scalar=True)
    assert s0_i64.ndim == 0 and s0_i64.shape == () and s0_i64.dtype == np.int64 and int(s0_i64) == 5
    assert coerce_int64_array(np.array(7, dtype=np.int32), name="x").shape == ()
    contig_i64 = np.array([1, 2, 3], dtype=np.int64)
    out_contig = coerce_int64_array(contig_i64, name="x", ndim=1)
    assert out_contig is contig_i64 and out_contig.flags.c_contiguous
    strided_i64 = np.arange(10, dtype=np.int64)[::2]
    assert not strided_i64.flags.c_contiguous
    out_strided = coerce_int64_array(strided_i64, name="x", ndim=1)
    assert out_strided.flags.c_contiguous and out_strided.dtype == np.int64
    np.testing.assert_array_equal(out_strided, np.array([0, 2, 4, 6, 8], dtype=np.int64))
    f_order_i64 = np.asfortranarray(np.arange(6, dtype=np.int64).reshape(2, 3))
    out_f = coerce_int64_array(f_order_i64, name="x", ndim=2)
    assert out_f.flags.c_contiguous and out_f.shape == (2, 3)
    np.testing.assert_array_equal(out_f, f_order_i64)
    np.testing.assert_array_equal(coerce_int64_array([1, 2, 3], name="x", ndim=1), np.array([1, 2, 3]))
    assert coerce_int64_array([[1, 2], [3, 4]], name="x").shape == (2, 2)
    big_u64 = (1 << 53) + 1
    np.testing.assert_array_equal(
        coerce_int64_array([np.uint64(big_u64), 1], name="x", ndim=1),
        np.array([big_u64, 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(coerce_int64_array([], name="x", ndim=1), np.empty(0, dtype=np.int64))
    np.testing.assert_array_equal(coerce_int64_array(range(0), name="x", ndim=1), np.empty(0, dtype=np.int64))
    np.testing.assert_array_equal(coerce_int64_array(range(1, 4), name="x", ndim=1), np.array([1, 2, 3]))
    for ser_dtype in (np.int64, np.int32, np.uint64, pd.Int64Dtype(), pd.ArrowDtype(pa.int64())):
        np.testing.assert_array_equal(
            series_to_int64(pd.Series([1, 2], dtype=ser_dtype), name="col"),
            np.array([1, 2], dtype=np.int64),
        )

    for bad_shape in (5, np.array(5, dtype=np.int64), np.array([[1, 2]], dtype=np.int64), [[1, 2]]):
        with pytest.raises(ValueError):
            coerce_int64_array(bad_shape, name="x", ndim=1, allow_scalar=False)
    with pytest.raises(ValueError):
        coerce_int64_array(pd.Series([1, 2], dtype=np.int64), name="x", ndim=2)

    for bad_type in (
        True,
        "123",
        [1, True],
        [True, 1],
        [[1, True]],
        np.array([True, False]),
        np.array([1.0, 2.0]),
        np.array([], dtype=np.float64),
        pd.Series([], dtype=np.float64),
        pd.Series([True, False], dtype=pd.BooleanDtype()),
        pd.Series([1.0, 2.0], dtype=pd.Float64Dtype()),
        [1, float("nan")],
    ):
        with pytest.raises(TypeError):
            coerce_int64_array(bad_type, name="x")

    for bad_null in (
        None,
        pd.NA,
        [1, None],
        np.array([1, pd.NA], dtype=object),
        pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([1, pd.NA], dtype=pd.ArrowDtype(pa.int64())),
    ):
        with pytest.raises(ValueError):
            coerce_int64_array(bad_null, name="x")

    for bad_ovf in (
        1 << 63,
        [1 << 63, -1],
        np.array([1 << 63], dtype=np.uint64),
        np.array(np.uint64(1 << 63)),
        pd.Series([0, 1 << 63], dtype=np.uint64),
        pd.Series([0, 1 << 63], dtype=pd.UInt64Dtype()),
        pd.Series([0, 1 << 63], dtype=pd.ArrowDtype(pa.uint64())),
    ):
        with pytest.raises(OverflowError):
            coerce_int64_array(bad_ovf, name="x")

    # Unified exc_type maps all failure modes (including series_to_int64).
    for bad_ser in (
        pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([True, False]),
        pd.Series([1.0, 2.0]),
        pd.Series([0, 1 << 63], dtype=np.uint64),
    ):
        with pytest.raises(ValueError, match="col"):
            series_to_int64(bad_ser, name="col")


def test_normalize_str_and_float64_coercion() -> None:
    """String normalizers and float64 coercion reject bare strings and booleans."""
    assert normalize_str_tuple(["a", "b", "a"], name="cols") == ("a", "b", "a")
    assert normalize_str_tuple(["a", "b", "a"], name="cols", deduplicate=True) == ("a", "b")
    assert normalize_str_mapping({"k": ["a", "a"]}, name="m", deduplicate=True) == {"k": ("a",)}

    for bad_seq in ("abc", b"abc", {"a": 1}, 42, ["ok", ""], ["ok", "  "]):
        with pytest.raises(ValueError):
            normalize_str_tuple(bad_seq, name="cols")
    for bad_map in (["a"], {"": ["x"]}, {"k": "bare_str"}):
        with pytest.raises(ValueError):
            normalize_str_mapping(bad_map, name="m")

    np.testing.assert_array_equal(coerce_float64_array([1, 2.5], name="f"), np.array([1.0, 2.5]))
    f64_arr = np.array([1.25, -2.5, np.nan], dtype=np.float64)
    assert coerce_float64_array(f64_arr, name="f") is f64_arr
    f64_0d = np.array(3.5, dtype=np.float64)
    assert coerce_float64_array(f64_0d, name="f") is f64_0d
    f64_ser = pd.Series([1.5, np.nan, -0.5], dtype=np.float64)
    f64_from_ser = coerce_float64_array(f64_ser, name="f")
    assert f64_from_ser.dtype == np.float64 and np.shares_memory(f64_from_ser, f64_ser.to_numpy(copy=False))
    np.testing.assert_array_equal(f64_from_ser, np.array([1.5, np.nan, -0.5]))
    np.testing.assert_array_equal(
        coerce_float64_array(pd.Series([1.0, pd.NA], dtype=pd.Float64Dtype()), name="f"),
        np.array([1.0, np.nan]),
    )
    for bad_f in (
        True,
        [0.0, True],
        [[0.0, True]],
        np.array([True, False]),
        pd.Series([True, 1.5], dtype=object),
        pd.Series([True, False], dtype=pd.BooleanDtype()),
    ):
        with pytest.raises(ValueError, match="f"):
            coerce_float64_array(bad_f, name="f")

    assert has_default_range_index(pd.RangeIndex(0))
    assert has_default_range_index(pd.RangeIndex(3))
    assert not has_default_range_index(pd.RangeIndex(1, 4))
    assert not has_default_range_index(pd.RangeIndex(0, 6, 2))
    assert not has_default_range_index(pd.RangeIndex(0, 3, name="foo"))
    assert not has_default_range_index(pd.Index([0, 1, 2]))
