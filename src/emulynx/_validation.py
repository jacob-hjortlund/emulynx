"""Shared internal validation helpers for emulynx (pure leaf module)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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


def require_int(
    val: Any,
    *,
    name: str,
    min_val: int | None = None,
    max_val: int | None = None,
    check_int64: bool = False,
    type_exc: type[Exception] = TypeError,
    value_exc: type[Exception] = ValueError,
) -> int:
    """Validate a strict non-boolean integer scalar and optional inclusive bounds."""
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise type_exc(f"{name} must be an integer, got {type(val).__name__}.")
    ival = int(val)
    if check_int64 and (ival < INT64_MIN or ival > INT64_MAX):
        raise value_exc(f"{name} value {ival} is outside signed int64 range.")
    if min_val is not None and ival < min_val:
        raise value_exc(f"{name} must be >= {min_val}, got {ival}.")
    if max_val is not None and ival > max_val:
        raise value_exc(f"{name} must be <= {max_val}, got {ival}.")
    return ival


def require_float(
    val: Any,
    *,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    exc_type: type[Exception] = ValueError,
) -> float:
    """Validate a strict non-boolean finite real scalar and optional bounds."""
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | float | np.integer | np.floating):
        raise exc_type(f"{name} must be a finite real number, got {val!r}.")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise exc_type(f"{name} overflows float64, got {val!r}.") from exc
    if not math.isfinite(fval):
        raise exc_type(f"{name} must be finite, got {fval}.")
    if min_val is not None and (fval <= min_val if strict_min else fval < min_val):
        raise exc_type(f"{name} must be {'>' if strict_min else '>='} {min_val}, got {fval}.")
    if max_val is not None and fval > max_val:
        raise exc_type(f"{name} must be <= {max_val}, got {fval}.")
    return fval


def require_nonempty_str(
    val: Any,
    *,
    name: str,
    reject_outer_ws: bool = False,
    type_exc: type[Exception] | None = None,
    value_exc: type[Exception] = ValueError,
) -> str:
    """Validate a non-empty string and return it unchanged."""
    if not isinstance(val, str):
        raise (value_exc if type_exc is None else type_exc)(
            f"{name} must be a non-empty string, got {type(val).__name__}."
        )
    stripped = val.strip()
    if not stripped:
        raise value_exc(f"{name} must be a non-empty string, got {val!r}.")
    if reject_outer_ws and val != stripped:
        raise value_exc(f"{name} must not have leading/trailing whitespace, got {val!r}.")
    return val


def _coerce_object_int64(
    arr: NDArray[Any],
    *,
    name: str,
    type_exc: type[Exception],
    overflow_exc: type[Exception],
    value_exc: type[Exception],
    null_exc: type[Exception],
) -> NDArray[np.int64]:
    """Validate every element of an object-dtype array and return signed ``int64``."""
    out = np.empty(arr.shape, dtype=np.int64)
    flat_out = out.ravel()
    for idx, item in enumerate(arr.ravel().tolist()):
        if item is None or item is pd.NA:
            raise null_exc(f"{name} cannot contain null values.")
        if isinstance(item, list | tuple | np.ndarray):
            raise value_exc(f"{name} must have a regular shape, got nested sequence.")
        if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
            raise type_exc(f"{name} must contain integers, got {type(item).__name__}.")
        ival = int(item)
        if ival < INT64_MIN or ival > INT64_MAX:
            raise overflow_exc(f"{name} value {ival} is outside signed int64 range.")
        flat_out[idx] = ival
    return out


def coerce_int64_array(
    values: Any,
    *,
    name: str,
    ndim: int | None = None,
    allow_scalar: bool = False,
    type_exc: type[Exception] = TypeError,
    overflow_exc: type[Exception] = OverflowError,
    value_exc: type[Exception] = ValueError,
    null_exc: type[Exception] | None = None,
) -> NDArray[np.int64]:
    """Validate non-null, non-boolean signed ``int64`` scalar or array-like inputs."""
    n_exc = value_exc if null_exc is None else null_exc
    if values is None or values is pd.NA:
        raise n_exc(f"{name} cannot be null.")
    if isinstance(values, bool | np.bool_ | str | bytes | bytearray):
        raise type_exc(f"{name} must be integer-valued, not {type(values).__name__}.")
    if isinstance(values, int | np.integer):
        if ndim is not None and not allow_scalar:
            raise value_exc(f"{name} must be {ndim}D, got scalar.")
        ival = int(values)
        if ival < INT64_MIN or ival > INT64_MAX:
            raise overflow_exc(f"{name} value {ival} is outside signed int64 range.")
        return np.asarray(ival, dtype=np.int64)
    if isinstance(values, range):
        if ndim is not None and ndim != 1:
            raise value_exc(f"{name} must be {ndim}D, got 1D range.")
        if len(values) == 0:
            return np.empty(0, dtype=np.int64)
        if min(values[0], values[-1]) < INT64_MIN or max(values[0], values[-1]) > INT64_MAX:
            raise overflow_exc(f"{name} contains values outside signed int64 range.")
        return np.asarray(values, dtype=np.int64)
    if isinstance(values, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        ser = values if isinstance(values, pd.Series) else pd.Series(values)
        if ndim is not None and ndim != 1:
            raise value_exc(f"{name} must be {ndim}D, got 1D Series.")
        if pd.api.types.is_bool_dtype(ser.dtype):
            raise type_exc(f"{name} must be integer-valued, not bool.")
        if pd.api.types.is_integer_dtype(ser.dtype):
            if bool(ser.isna().any()):
                raise n_exc(f"{name} cannot contain null values.")
            arr: NDArray[Any] = ser.to_numpy()
        elif ser.dtype == object:
            arr = np.asarray(ser.tolist(), dtype=object)
        else:
            raise type_exc(f"{name} must have an integral dtype, got {ser.dtype}.")
    elif isinstance(values, list | tuple):
        if len(values) == 0:
            if ndim is not None and ndim != 1:
                raise value_exc(f"{name} must be {ndim}D, got empty 1D sequence.")
            return np.empty(0, dtype=np.int64)
        try:
            arr = np.asarray(values, dtype=object)
        except ValueError as exc:
            raise value_exc(f"{name} must have a regular shape: {exc}") from exc
    else:
        arr = np.asarray(values)

    if ndim is not None and arr.ndim != ndim and not (allow_scalar and arr.ndim == 0):
        raise value_exc(f"{name} must be {ndim}D, got shape {arr.shape}.")
    if arr.dtype == object:
        return _coerce_object_int64(
            arr, name=name, type_exc=type_exc, overflow_exc=overflow_exc, value_exc=value_exc, null_exc=n_exc
        )
    if arr.dtype.kind not in ("i", "u"):
        raise type_exc(f"{name} must have an integer dtype, got {arr.dtype}.")
    if (
        arr.dtype.kind == "u"
        and arr.dtype.itemsize >= 8
        and arr.size > 0
        and bool(np.any(arr.astype(np.uint64, copy=False) >= UINT64_SIGN_BIT))
    ):
        raise overflow_exc(f"{name} contains unsigned values outside signed int64 range.")
    if arr.ndim == 0:
        return np.asarray(int(arr.item()), dtype=np.int64)
    return np.ascontiguousarray(arr, dtype=np.int64)


def series_to_int64(
    series: pd.Series, *, name: str, exc_type: type[Exception] = ValueError
) -> NDArray[np.int64]:
    """Convert a non-null integral pandas Series to a contiguous ``int64`` array."""
    return coerce_int64_array(
        series, name=name, ndim=1, type_exc=exc_type, overflow_exc=exc_type, value_exc=exc_type
    )


def coerce_float64_array(
    values: Any, *, name: str, exc_type: type[Exception] = ValueError
) -> NDArray[np.float64]:
    """Convert a real numeric array-like or Series to ``float64``, rejecting booleans."""
    if isinstance(values, bool | np.bool_):
        raise exc_type(f"{name} must be numeric, not bool.")
    if isinstance(values, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        ser = values if isinstance(values, pd.Series) else pd.Series(values)
        if pd.api.types.is_bool_dtype(ser.dtype):
            raise exc_type(f"{name} must be numeric, not bool.")
        if ser.dtype == object and any(isinstance(v, bool | np.bool_) for v in ser.tolist()):
            raise exc_type(f"{name} cannot contain booleans.")
        try:
            return np.asarray(ser.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise exc_type(f"{name} must be numeric: {exc}") from exc
    if isinstance(values, list | tuple):
        if len(values) == 0:
            return np.empty(0, dtype=np.float64)
        try:
            obj = np.asarray(values, dtype=object)
        except ValueError as exc:
            raise exc_type(f"{name} must have a regular shape: {exc}") from exc
        if any(isinstance(v, bool | np.bool_) for v in obj.ravel().tolist()):
            raise exc_type(f"{name} cannot contain booleans.")
        values = obj
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or (
        arr.dtype == object and any(isinstance(v, bool | np.bool_) for v in arr.ravel().tolist())
    ):
        raise exc_type(f"{name} cannot contain booleans.")
    try:
        return np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise exc_type(f"{name} must be numeric: {exc}") from exc


def normalize_str_tuple(
    values: Any, *, name: str, exc_type: type[Exception] = ValueError, deduplicate: bool = False
) -> tuple[str, ...]:
    """Validate a non-string sequence of non-empty strings as a tuple."""
    if isinstance(values, str | bytes | bytearray | Mapping) or not isinstance(values, Sequence):
        raise exc_type(f"{name} must be a sequence of non-empty strings, got {type(values).__name__}.")
    items = [require_nonempty_str(v, name=name, value_exc=exc_type) for v in values]
    return tuple(dict.fromkeys(items)) if deduplicate else tuple(items)


def normalize_str_mapping(
    mapping: Any, *, name: str, exc_type: type[Exception] = ValueError, deduplicate: bool = False
) -> dict[str, tuple[str, ...]]:
    """Validate a ``{str: sequence[str]}`` mapping as ``dict[str, tuple[str, ...]]``."""
    if not isinstance(mapping, Mapping):
        raise exc_type(f"{name} must be a mapping, got {type(mapping).__name__}.")
    return {
        require_nonempty_str(k, name=f"{name} key", value_exc=exc_type): normalize_str_tuple(
            v, name=f"{name}[{k!r}]", exc_type=exc_type, deduplicate=deduplicate
        )
        for k, v in mapping.items()
    }
