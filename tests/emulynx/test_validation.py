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
    is_missing_scalar,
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
    """Scalar helpers guard bools, NaN/inf, whitespace, bounds, and custom exceptions."""
    assert is_missing_scalar(None)
    assert is_missing_scalar(pd.NA)
    assert is_missing_scalar(float("nan"))
    assert is_missing_scalar(np.float32("nan"))
    assert not is_missing_scalar(0)
    assert not is_missing_scalar("")

    assert require_int(np.int64(5), name="k", min_val=0, max_val=10, check_int64=True) == 5
    assert require_int(1 << 80, name="seed", min_val=0) == 1 << 80
    with pytest.raises(TypeError, match="k"):
        require_int(True, name="k")
    with pytest.raises(ValueError, match="k"):
        require_int(True, name="k", type_exc=ValueError)
    with pytest.raises(TypeError, match="k"):
        require_int(1.5, name="k")
    with pytest.raises(ValueError, match="k"):
        require_int(-1, name="k", min_val=0)
    with pytest.raises(ValueError, match="k"):
        require_int(11, name="k", max_val=10)
    with pytest.raises(ValueError, match="int64"):
        require_int(INT64_MAX + 1, name="k", check_int64=True)

    assert require_float(np.int64(3), name="x", min_val=0.0, strict_min=True) == 3.0
    assert require_float(0.0, name="x", min_val=0.0, max_val=1.0) == 0.0
    for bad in (True, np.bool_(False), float("nan"), float("inf"), -float("inf"), "1.0"):
        with pytest.raises(ValueError, match="x"):
            require_float(bad, name="x")
    with pytest.raises(ValueError, match="x"):
        require_float(0.0, name="x", min_val=0.0, strict_min=True)
    with pytest.raises(ValueError, match="x"):
        require_float(1.5, name="x", max_val=1.0)

    # require_nonempty_str preserves original spelling (including internal/outer whitespace unless rejected).
    assert require_nonempty_str(" lsst ", name="s") == " lsst "
    with pytest.raises(ValueError, match="whitespace"):
        require_nonempty_str(" lsst", name="s", reject_outer_ws=True)
    with pytest.raises(TypeError, match="s"):
        require_nonempty_str(123, name="s", type_exc=TypeError)
    with pytest.raises(ValueError, match="s"):
        require_nonempty_str("   ", name="s")


def test_coerce_int64_array_and_series_truth_table() -> None:
    """coerce_int64_array and series_to_int64 enforce the full int64/shape/hazard truth table."""
    assert INT64_MIN == -(1 << 63) and INT64_MAX == (1 << 63) - 1 and int(UINT64_SIGN_BIT) == 1 << 63

    # Valid scalars, 0D, 1D, N-D, range, empty list, nullable/Arrow Series, and non-native endian uint64.
    s0 = coerce_int64_array(5, name="x", ndim=1, allow_scalar=True)
    assert s0.shape == () and s0.dtype == np.int64 and int(s0) == 5
    s0_arr = coerce_int64_array(np.array(7, dtype=np.int32), name="x", ndim=None)
    assert s0_arr.shape == () and s0_arr.dtype == np.int64 and int(s0_arr) == 7
    nd = coerce_int64_array([[1, 2], [3, 4]], name="x", ndim=None)
    assert nd.shape == (2, 2) and nd.dtype == np.int64
    np.testing.assert_array_equal(coerce_int64_array([], name="x", ndim=1), np.empty(0, dtype=np.int64))
    np.testing.assert_array_equal(coerce_int64_array(range(1, 4), name="x", ndim=1), np.array([1, 2, 3]))
    np.testing.assert_array_equal(
        coerce_int64_array(np.array([1, INT64_MAX], dtype=">u8"), name="x", ndim=1),
        np.array([1, INT64_MAX], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        series_to_int64(pd.Series([1, 2], dtype=pd.Int64Dtype()), name="col"),
        np.array([1, 2], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        series_to_int64(pd.Series([3, 4], dtype=pd.ArrowDtype(pa.int64())), name="col"),
        np.array([3, 4], dtype=np.int64),
    )

    # Shape rejections (including 0D with allow_scalar=False and ragged lists).
    for bad_shape in (5, np.array(5), [[1, 2]], [1, [2]]):
        with pytest.raises(ValueError):
            coerce_int64_array(bad_shape, name="x", ndim=1, allow_scalar=False)

    # Type rejections (bools, mixed [1, True], nested [[1, True]], bare str, floats, empty float/bool Series).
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
        pd.Series([], dtype=np.bool_),
        pd.Series([True, False], dtype=pd.BooleanDtype()),
        pd.Series([1.0, 2.0], dtype=pd.Float64Dtype()),
        [1, float("nan")],
    ):
        with pytest.raises(TypeError):
            coerce_int64_array(bad_type, name="x", ndim=None)

    # Null rejections (default ValueError, overridable via null_exc).
    for bad_null in (
        None,
        pd.NA,
        [1, None],
        np.array([1, pd.NA], dtype=object),
        pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([1, pd.NA], dtype=pd.ArrowDtype(pa.int64())),
    ):
        with pytest.raises(ValueError):
            coerce_int64_array(bad_null, name="x", ndim=None)
    with pytest.raises(TypeError):
        coerce_int64_array(np.array([1, None], dtype=object), name="x", null_exc=TypeError)

    # Overflow rejections (uint64 >= 2**63, non-native >u8, Arrow/nullable UInt64, [2**63, -1], range).
    for bad_ovf in (
        1 << 63,
        [1 << 63, -1],
        range(1 << 63, (1 << 63) + 2),
        np.array([1 << 63], dtype=np.uint64),
        np.array([1 << 63], dtype=">u8"),
        np.array(np.uint64(1 << 63)),
        pd.Series([0, 1 << 63], dtype=pd.UInt64Dtype()),
        pd.Series([0, 1 << 63], dtype=pd.ArrowDtype(pa.uint64())),
    ):
        with pytest.raises(OverflowError):
            coerce_int64_array(bad_ovf, name="x", ndim=None)

    # series_to_int64 maps all failure modes to uniform exc_type.
    for bad_ser in (
        pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([True, False]),
        pd.Series([1.0, 2.0]),
        pd.Series([0, 1 << 63], dtype=np.uint64),
    ):
        with pytest.raises(ValueError, match="col"):
            series_to_int64(bad_ser, name="col")


def test_normalize_str_tuple_and_mapping() -> None:
    """String tuple/mapping normalizers reject bare str/bytes/Mapping and preserve order."""
    assert normalize_str_tuple(["a", "b", "a"], name="cols") == ("a", "b", "a")
    assert normalize_str_tuple(["a", "b", "a"], name="cols", deduplicate=True) == ("a", "b")
    assert normalize_str_mapping({"k": ["a", "a"]}, name="m", deduplicate=True) == {"k": ("a",)}

    for bad_seq in ("abc", b"abc", {"a": 1}, 42, ["ok", ""], ["ok", "  "]):
        with pytest.raises(ValueError):
            normalize_str_tuple(bad_seq, name="cols")
    for bad_map in (["a"], {"": ["x"]}, {"k": "bare_str"}):
        with pytest.raises(ValueError):
            normalize_str_mapping(bad_map, name="m")

    # coerce_float64_array fast-paths numeric arrays and rejects typed/object/list booleans.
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
