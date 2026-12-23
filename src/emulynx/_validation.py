"""Shared internal validation helpers for emulynx (pure leaf module)."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
UINT64_SIGN_BIT: np.uint64 = np.uint64(1 << 63)


def is_missing_scalar(val: Any) -> bool:
    """Return True if scalar ``val`` is ``None``, ``pd.NA``, or float ``NaN``."""
    return val is None or val is pd.NA or (isinstance(val, float | np.floating) and math.isnan(float(val)))


def is_path_sequence(val: Any) -> bool:
    """Return True if ``val`` is a non-empty non-string sequence of path-like entries."""
    return (
        isinstance(val, Sequence)
        and not isinstance(val, str | bytes | bytearray)
        and len(val) > 0
        and all(isinstance(item, os.PathLike | str) for item in val)
    )


def normalize_path_arg(val: Any, *, name: str) -> Path:
    """Validate a non-empty ``str`` or ``os.PathLike`` argument and return a ``Path``."""
    if not isinstance(val, str | os.PathLike):
        raise TypeError(f"{name} must be a path string or os.PathLike, got {type(val).__name__}.")
    raw = os.fspath(val)
    if not isinstance(raw, str):
        raise TypeError(f"{name} must be a string path, got {type(raw).__name__}.")
    if not raw.strip():
        raise ValueError(f"{name} must be a non-empty path, got {val!r}.")
    return Path(raw)


def require_bool(value: Any, *, name: str) -> bool:
    """Validate a boolean scalar (Python ``bool`` or ``np.bool_``) and return Python ``bool``."""
    if not isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}.")
    return bool(value)


def require_int(
    val: Any,
    *,
    name: str,
    min_val: int | None = None,
    max_val: int | None = None,
    check_int64: bool = False,
    exc_type: type[Exception] | None = None,
) -> int:
    """Validate a strict non-boolean integer scalar and optional inclusive bounds."""
    t_exc, v_exc = (TypeError, ValueError) if exc_type is None else (exc_type, exc_type)
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise t_exc(f"{name} must be an integer, got {type(val).__name__}.")
    ival = int(val)
    if check_int64 and not (INT64_MIN <= ival <= INT64_MAX):
        raise v_exc(f"{name} value {ival} is outside signed int64 range.")
    if min_val is not None and ival < min_val:
        raise v_exc(f"{name} must be >= {min_val}, got {ival}.")
    if max_val is not None and ival > max_val:
        raise v_exc(f"{name} must be <= {max_val}, got {ival}.")
    return ival


def require_float(
    val: Any,
    *,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    allow_inf: bool = False,
    exc_type: type[Exception] = ValueError,
) -> float:
    """Validate a strict non-boolean real scalar (finite by default) and optional bounds."""
    kind = "real number or +/-inf" if allow_inf else "finite real number"
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | float | np.integer | np.floating):
        raise exc_type(f"{name} must be a {kind}, got {val!r}.")
    fval = float(val)
    if math.isnan(fval) or (not allow_inf and not math.isfinite(fval)):
        msg = f"{name} cannot be NaN." if allow_inf else f"{name} must be finite, got {fval}."
        raise exc_type(msg)
    if min_val is not None and (fval <= min_val if strict_min else fval < min_val):
        raise exc_type(f"{name} must be {'>' if strict_min else '>='} {min_val}, got {fval}.")
    if max_val is not None and fval > max_val:
        raise exc_type(f"{name} must be <= {max_val}, got {fval}.")
    return fval


def require_nonempty_str(
    val: Any, *, name: str, reject_outer_ws: bool = False, exc_type: type[Exception] = ValueError
) -> str:
    """Validate a non-empty string and return it unchanged."""
    if not isinstance(val, str) or not (stripped := val.strip()):
        raise exc_type(f"{name} must be a non-empty string, got {val!r}.")
    if reject_outer_ws and val != stripped:
        raise exc_type(f"{name} must not have leading/trailing whitespace, got {val!r}.")
    return val


def _unwrap_pandas_1d(
    values: pd.Series | pd.Index | pd.api.extensions.ExtensionArray,
    *,
    name: str,
    ndim: int | None,
    exc_type: type[Exception],
) -> pd.Series:
    """Convert a 1D pandas container to ``Series`` and validate optional ``ndim``."""
    if ndim is not None and ndim != 1:
        raise exc_type(f"{name} must be {ndim}D, got 1D {type(values).__name__}.")
    return values if isinstance(values, pd.Series) else pd.Series(values)


def _coerce_object_int64(
    arr: NDArray[Any], *, name: str, t_exc: type[Exception], o_exc: type[Exception], v_exc: type[Exception]
) -> NDArray[np.int64]:
    """Validate every element of an object-dtype array and return signed ``int64``."""
    out = np.empty(arr.shape, dtype=np.int64)
    flat_out = out.ravel()
    for idx, item in enumerate(arr.ravel().tolist()):
        if item is None or item is pd.NA:
            raise v_exc(f"{name} cannot contain null values.")
        if isinstance(item, list | tuple | np.ndarray):
            raise v_exc(f"{name} must have a regular shape, got nested sequence.")
        if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
            raise t_exc(f"{name} must contain integers, got {type(item).__name__}.")
        ival = int(item)
        if not (INT64_MIN <= ival <= INT64_MAX):
            raise o_exc(f"{name} value {ival} is outside signed int64 range.")
        flat_out[idx] = ival
    return out


def coerce_int64_array(
    values: Any,
    *,
    name: str,
    ndim: int | None = None,
    allow_scalar: bool = False,
    exc_type: type[Exception] | None = None,
) -> NDArray[np.int64]:
    """Validate non-null, non-boolean signed ``int64`` scalar or array-like inputs."""
    if type(values) is np.ndarray and values.dtype == np.int64:
        if ndim is not None and values.ndim != ndim and not (allow_scalar and values.ndim == 0):
            v_exc = ValueError if exc_type is None else exc_type
            raise v_exc(f"{name} must be {ndim}D, got shape {values.shape}.")
        return values if (values.ndim == 0 or values.flags.c_contiguous) else np.ascontiguousarray(values)
    t_exc, o_exc, v_exc = (
        (TypeError, OverflowError, ValueError) if exc_type is None else (exc_type, exc_type, exc_type)
    )
    if values is None or values is pd.NA:
        raise v_exc(f"{name} cannot be null.")
    if isinstance(values, bool | np.bool_ | str | bytes | bytearray):
        raise t_exc(f"{name} must be integer-valued, not {type(values).__name__}.")
    if isinstance(values, int | np.integer):
        if ndim is not None and not allow_scalar:
            raise v_exc(f"{name} must be {ndim}D, got scalar.")
        ival = int(values)
        if not (INT64_MIN <= ival <= INT64_MAX):
            raise o_exc(f"{name} value {ival} is outside signed int64 range.")
        return np.asarray(ival, dtype=np.int64)
    if isinstance(values, range):
        if ndim is not None and ndim != 1:
            raise v_exc(f"{name} must be {ndim}D, got 1D range.")
        if values and (min(values[0], values[-1]) < INT64_MIN or max(values[0], values[-1]) > INT64_MAX):
            raise o_exc(f"{name} contains values outside signed int64 range.")
        return np.asarray(values, dtype=np.int64)
    if isinstance(values, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        ser = _unwrap_pandas_1d(values, name=name, ndim=ndim, exc_type=v_exc)
        if pd.api.types.is_bool_dtype(ser.dtype):
            raise t_exc(f"{name} must be integer-valued, not bool.")
        if pd.api.types.is_integer_dtype(ser.dtype):
            if not isinstance(ser.dtype, np.dtype) and bool(ser.isna().any()):
                raise v_exc(f"{name} cannot contain null values.")
            arr: NDArray[Any] = ser.to_numpy()
        elif ser.dtype == object:
            arr = np.asarray(ser.tolist(), dtype=object)
        else:
            raise t_exc(f"{name} must have an integral dtype, got {ser.dtype}.")
    elif isinstance(values, list | tuple):
        if not values or all(type(v) is int for v in values):
            if ndim is not None and ndim != 1:
                raise v_exc(f"{name} must be {ndim}D, got 1D sequence.")
            if values and (min(values) < INT64_MIN or max(values) > INT64_MAX):
                raise o_exc(f"{name} contains values outside signed int64 range.")
            return np.asarray(values, dtype=np.int64)
        try:
            arr = np.asarray(values, dtype=object)
        except ValueError as exc:
            raise v_exc(f"{name} must have a regular shape: {exc}") from exc
    else:
        arr = np.asarray(values)

    if ndim is not None and arr.ndim != ndim and not (allow_scalar and arr.ndim == 0):
        raise v_exc(f"{name} must be {ndim}D, got shape {arr.shape}.")
    if arr.dtype == object:
        return _coerce_object_int64(arr, name=name, t_exc=t_exc, o_exc=o_exc, v_exc=v_exc)
    if arr.dtype.kind not in ("i", "u"):
        raise t_exc(f"{name} must have an integer dtype, got {arr.dtype}.")
    if (
        arr.dtype.kind == "u"
        and arr.dtype.itemsize >= 8
        and arr.size > 0
        and bool(np.any(arr.astype(np.uint64, copy=False) >= UINT64_SIGN_BIT))
    ):
        raise o_exc(f"{name} contains unsigned values outside signed int64 range.")
    return np.asarray(arr, dtype=np.int64) if arr.ndim == 0 else np.ascontiguousarray(arr, dtype=np.int64)


def series_to_int64(
    series: pd.Series, *, name: str, exc_type: type[Exception] = ValueError
) -> NDArray[np.int64]:
    """Convert a non-null integral pandas Series to a contiguous ``int64`` array."""
    return coerce_int64_array(series, name=name, ndim=1, exc_type=exc_type)


def coerce_float64_array(
    values: Any, *, name: str, exc_type: type[Exception] = ValueError
) -> NDArray[np.float64]:
    """Convert a real numeric array-like or Series to ``float64``, rejecting booleans."""
    if type(values) is np.ndarray and values.dtype == np.float64:
        return values
    if type(values) is pd.Series and isinstance(values.dtype, np.dtype) and values.dtype == np.float64:
        return values.to_numpy(copy=False)
    if isinstance(values, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        ser = _unwrap_pandas_1d(values, name=name, ndim=None, exc_type=exc_type)
        if pd.api.types.is_bool_dtype(ser.dtype) or (
            ser.dtype == object and any(isinstance(v, bool | np.bool_) for v in ser.tolist())
        ):
            raise exc_type(f"{name} cannot contain booleans.")
        try:
            return np.asarray(ser.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise exc_type(f"{name} must be numeric: {exc}") from exc
    if isinstance(values, list | tuple):
        if not values or all(type(v) in (int, float) for v in values):
            return np.asarray(values, dtype=np.float64)
        try:
            values = np.asarray(values, dtype=object)
        except ValueError as exc:
            raise exc_type(f"{name} must have a regular shape: {exc}") from exc
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or (
        arr.dtype == object and any(isinstance(v, bool | np.bool_) for v in arr.ravel().tolist())
    ):
        raise exc_type(f"{name} cannot contain booleans.")
    try:
        return np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise exc_type(f"{name} must be numeric: {exc}") from exc


def has_default_range_index(index: pd.Index) -> bool:
    """Return True if ``index`` is an unnamed 0-based step-1 ``RangeIndex``."""
    return isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1 and index.name is None


def _sorted_run_spans(sorted_keys: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return ``(starts, stops)`` index arrays delineating equal-key runs in a sorted 1D array."""
    n = sorted_keys.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    change[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.flatnonzero(change).astype(np.int64, copy=False)
    stops = np.empty_like(starts)
    stops[:-1] = starts[1:]
    stops[-1] = n
    return starts, stops


def _isin_sorted_int64(values: NDArray[np.int64], sorted_targets: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Return boolean mask of entries in ``values`` present in sorted ``sorted_targets``."""
    if sorted_targets.size == 0 or values.size == 0:
        return np.zeros(values.shape[0], dtype=np.bool_)
    if sorted_targets.size == 1:
        return np.asarray(values == sorted_targets[0], dtype=np.bool_)
    pos = np.searchsorted(sorted_targets, values)
    safe_pos = np.minimum(pos, sorted_targets.size - 1)
    return np.asarray((pos < sorted_targets.size) & (sorted_targets[safe_pos] == values), dtype=np.bool_)


def _not_in_sorted_int64(values: NDArray[np.int64], sorted_targets: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Return boolean mask of entries in ``values`` absent from sorted ``sorted_targets``."""
    return np.asarray(~_isin_sorted_int64(values, sorted_targets), dtype=np.bool_)


def normalize_str_tuple(
    values: Any, *, name: str, exc_type: type[Exception] = ValueError, deduplicate: bool = False
) -> tuple[str, ...]:
    """Validate a non-string sequence of non-empty strings as a tuple."""
    if isinstance(values, str | bytes | bytearray | Mapping) or not isinstance(values, Sequence):
        raise exc_type(f"{name} must be a sequence of non-empty strings, got {type(values).__name__}.")
    items = [require_nonempty_str(v, name=name, exc_type=exc_type) for v in values]
    return tuple(dict.fromkeys(items)) if deduplicate else tuple(items)


def normalize_str_mapping(
    mapping: Any, *, name: str, exc_type: type[Exception] = ValueError, deduplicate: bool = False
) -> dict[str, tuple[str, ...]]:
    """Validate a ``{str: sequence[str]}`` mapping as ``dict[str, tuple[str, ...]]``."""
    if not isinstance(mapping, Mapping):
        raise exc_type(f"{name} must be a mapping, got {type(mapping).__name__}.")
    return {
        require_nonempty_str(k, name=f"{name} key", exc_type=exc_type): normalize_str_tuple(
            v, name=f"{name}[{k!r}]", exc_type=exc_type, deduplicate=deduplicate
        )
        for k, v in mapping.items()
    }
