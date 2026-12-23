"""Workspace specifications, standard products, history, payload references, and default PSF model."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf

from ._validation import (
    coerce_float64_array,
    coerce_int64_array,
    has_default_range_index,
    is_missing_scalar,
    normalize_str_tuple,
    require_float,
    require_int,
    require_nonempty_str,
    series_to_int64,
)
from .components import ComponentTable, _empty_frame
from .exceptions import WorkspaceAccessError
from .sampler import FWHM_TO_SIGMA, KeyedSampler, compute_psf_sigma

__all__ = [
    "FORBIDDEN_STAGE_COLUMN_NAMES",
    "FRAMEWORK_PROVIDED_PRODUCTS",
    "FRAMEWORK_READONLY_PRODUCTS",
    "STANDARD_CORE_COLUMNS",
    "STANDARD_PRODUCTS",
    "ColumnSpec",
    "DetectionRowRef",
    "GaussianPSFModel",
    "ObjectRowRef",
    "PSFGridSpec",
    "PSFModel",
    "ProductLifetime",
    "ProductSpec",
    "ResolvedPayload",
    "RowKind",
    "SceneContext",
    "SceneHistory",
    "VisitContext",
    "Workspace",
    "empty_candidates_frame",
    "empty_detection_links_frame",
    "empty_detections_frame",
    "empty_forced_frame",
    "empty_forced_targets_frame",
    "empty_objects_frame",
    "normalize_output_dtype",
]

ProductLifetime = Literal["visit", "scene"]
RowKind = Literal["object", "detection", "forced", "nested"]

_VALID_LIFETIMES: frozenset[str] = frozenset({"visit", "scene"})
_VALID_ROW_KINDS: frozenset[str] = frozenset({"object", "detection", "forced", "nested"})

FORBIDDEN_STAGE_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "object_id",
        "lightcurve",
        "truth",
        "truth_id",
        "class_label",
        "part",
        "row",
        "group_id",
        "scene_id",
        "local_object_id",
        "n_components",
        "component_count",
    }
)
"""Reserved framework, internal, and blinding column names disallowed in stage ``ColumnSpec``s."""

_DETECTION_FLOAT_COLUMNS: tuple[str, ...] = (
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "flux",
    "fluxerr",
    "snr",
    "ap_flux",
    "ap_fluxerr",
    "ixx",
    "iyy",
    "ixy",
    "ixx_psf",
    "iyy_psf",
    "ixy_psf",
)
_OBJECT_CORE_COLUMN_NAMES: tuple[str, ...] = (
    "object_id",
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "n_detections",
    "first_mjd",
    "last_mjd",
)
_LIGHTCURVE_CORE_COLUMN_NAMES: tuple[str, ...] = (
    "mjd",
    "filter",
    "obs_idx",
    "detected",
    "obj_ra",
    "obj_dec",
    "forced_flux",
    "forced_fluxerr",
    *_DETECTION_FLOAT_COLUMNS,
)
_CORE_OBJECT_COLUMNS: frozenset[str] = frozenset((*_OBJECT_CORE_COLUMN_NAMES, "lightcurve", "truth"))
_CORE_LIGHTCURVE_COLUMNS: frozenset[str] = frozenset(_LIGHTCURVE_CORE_COLUMN_NAMES)

_NUMPY_INT_TO_NULLABLE: dict[np.dtype[Any], Any] = {
    np.dtype(np.int8): pd.Int8Dtype(),
    np.dtype(np.int16): pd.Int16Dtype(),
    np.dtype(np.int32): pd.Int32Dtype(),
    np.dtype(np.int64): pd.Int64Dtype(),
    np.dtype(np.uint8): pd.UInt8Dtype(),
    np.dtype(np.uint16): pd.UInt16Dtype(),
    np.dtype(np.uint32): pd.UInt32Dtype(),
    np.dtype(np.uint64): pd.UInt64Dtype(),
}

_FORCED_TARGET_SCHEMA: dict[str, Any] = {
    **dict.fromkeys(("scene_id", "obs_idx", "local_object_id"), np.int64),
    "obj_ra": np.float64,
    "obj_dec": np.float64,
}
_PRODUCT_SCHEMAS: dict[str, dict[str, Any]] = {
    "candidates": {
        "scene_id": np.int64,
        "obs_idx": np.int64,
        **dict.fromkeys(("ra", "dec", "snr_perfect"), np.float64),
        **dict.fromkeys(("_draw_cell_i", "_draw_cell_j", "_draw_slot"), np.int64),
    },
    "detections": {
        "scene_id": np.int64,
        "obs_idx": np.int64,
        **dict.fromkeys(_DETECTION_FLOAT_COLUMNS, np.float64),
        "local_object_id": pd.Int64Dtype(),
    },
    "objects": {
        "scene_id": np.int64,
        "local_object_id": np.int64,
        **dict.fromkeys(("ra", "dec", "ra_err", "dec_err"), np.float64),
        "n_detections": np.int64,
        "first_mjd": np.float64,
        "last_mjd": np.float64,
    },
    "detection_links": {"history_det_idx": np.int64, "local_object_id": np.int64},
    "forced_targets": _FORCED_TARGET_SCHEMA,
    "forced": {**_FORCED_TARGET_SCHEMA, "forced_flux": np.float64, "forced_fluxerr": np.float64},
}

_HISTORY_DET_SCHEMA: dict[str, Any] = {
    **_PRODUCT_SCHEMAS["detections"],
    "mjd": np.float64,
    "filter": pd.StringDtype(),
    "obj_ra": np.float64,
    "obj_dec": np.float64,
}
_HISTORY_FORCED_SCHEMA: dict[str, Any] = {
    **_PRODUCT_SCHEMAS["forced"],
    "mjd": np.float64,
    "filter": pd.StringDtype(),
}

_EMPTY_PRODUCT_FRAMES: dict[str, pd.DataFrame] = {
    name: _empty_frame(schema) for name, schema in _PRODUCT_SCHEMAS.items()
}
_EMPTY_HISTORY_DET_FRAME: pd.DataFrame = _empty_frame(_HISTORY_DET_SCHEMA)
_EMPTY_HISTORY_FORCED_FRAME: pd.DataFrame = _empty_frame(_HISTORY_FORCED_SCHEMA)


def normalize_output_dtype(dtype: Any) -> Any:
    """Normalize a stage-declared output dtype into a nullable, stdlib-picklable pandas dtype.

    Parameters
    ----------
    dtype : Any
        Requested column dtype: a ``pyarrow.DataType``, ``pandas.ArrowDtype``,
        pandas extension dtype, NumPy dtype/scalar type, Python ``int``/``float``/
        ``bool``/``str``, or canonical dtype string.

    Returns
    -------
    Any
        Normalized nullable, hashable, stdlib-picklable pandas or NumPy dtype.

    Raises
    ------
    TypeError
        If ``dtype`` is ``None``, bare ``object``, or an unrecognized dtype.
    ValueError
        If ``dtype`` is an unconstrained ``CategoricalDtype`` without categories.
    """
    if dtype is None:
        raise TypeError("Output dtype cannot be None.")
    if isinstance(dtype, pa.DataType):
        return pd.ArrowDtype(dtype)
    if dtype is str or dtype == "string" or isinstance(dtype, pd.StringDtype):
        return pd.StringDtype()
    if dtype is object or dtype in ("object", "O"):
        raise TypeError("Bare 'object' output dtype is not permitted; specify an explicit typed dtype.")

    try:
        parsed = (
            dtype if isinstance(dtype, pd.api.extensions.ExtensionDtype) else pd.api.types.pandas_dtype(dtype)
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Unsupported output dtype {dtype!r}.") from exc

    if isinstance(parsed, pd.CategoricalDtype):
        if parsed.categories is None:
            raise ValueError(
                "Unconstrained CategoricalDtype without explicit categories is not permitted; "
                "specify explicit categories or use str / pd.StringDtype()."
            )
        return parsed
    if isinstance(parsed, pd.api.extensions.ExtensionDtype):
        return parsed
    if isinstance(parsed, np.dtype):
        if parsed == np.dtype(object):
            raise TypeError("Bare 'object' output dtype is not permitted; specify an explicit typed dtype.")
        if parsed == np.dtype(np.bool_):
            return pd.BooleanDtype()
        if parsed in _NUMPY_INT_TO_NULLABLE:
            return _NUMPY_INT_TO_NULLABLE[parsed]
        if parsed.kind in ("U", "S"):
            return pd.StringDtype()
        if parsed.kind == "f":
            return parsed
        raise TypeError(f"Unsupported NumPy output dtype {parsed!r}.")
    raise TypeError(f"Unsupported output dtype {dtype!r}.")


def _validate_stage_column_name(name: Any, *, row_kind: RowKind, is_subcolumn: bool = False) -> str:
    """Validate a stage-declared column or nested subcolumn name against reserved sets."""
    label = "Nested subcolumn name" if is_subcolumn else "ColumnSpec.name"
    valid = require_nonempty_str(name, name=label)
    if valid.startswith("_"):
        raise ValueError(f"{label} {valid!r} cannot start with '_' (reserved for internal columns).")
    if valid in FORBIDDEN_STAGE_COLUMN_NAMES:
        raise ValueError(f"{label} {valid!r} is reserved and cannot be declared by a stage.")
    if not is_subcolumn:
        if row_kind in ("object", "nested") and valid in _CORE_OBJECT_COLUMNS:
            raise ValueError(f"ColumnSpec.name {valid!r} collides with a core object output column.")
        if row_kind in ("detection", "forced") and valid in _CORE_LIGHTCURVE_COLUMNS:
            raise ValueError(f"ColumnSpec.name {valid!r} collides with a core lightcurve output column.")
    return valid


@dataclass(frozen=True)
class ProductSpec:
    """Declaration of a named workspace product and its retention lifetime.

    Parameters
    ----------
    name : str
        Non-empty, non-whitespace product name.
    lifetime : {'visit', 'scene'}
        ``'visit'`` products clear at the end of every visit and visit-loop block;
        ``'scene'`` products persist for the entire scene.
    """

    name: str
    lifetime: ProductLifetime

    def __post_init__(self) -> None:
        require_nonempty_str(self.name, name="ProductSpec.name")
        if self.lifetime not in _VALID_LIFETIMES:
            raise ValueError(
                f"ProductSpec.lifetime must be one of {sorted(_VALID_LIFETIMES)}, got {self.lifetime!r}."
            )


@dataclass(frozen=True, init=False)
class ColumnSpec:
    """Immutable, hashable, stdlib-picklable declaration of a stage-added column or nested table.

    Parameters
    ----------
    name : str
        Output column name (or nested table name when ``row_kind == 'nested'``).
    row_kind : {'object', 'detection', 'forced', 'nested'}
        Target output level for the declared column or nested table.
    dtype : Any, optional
        Output dtype normalized via :func:`normalize_output_dtype`. Required for
        ``'object'``, ``'detection'``, and ``'forced'``; must be ``None`` for ``'nested'``.
    subcolumns : mapping of str to Any or sequence of (str, Any), optional
        Required non-empty subcolumn schema when ``row_kind == 'nested'``; must be
        ``None`` for non-nested row kinds.
    """

    name: str
    row_kind: RowKind
    dtype: Any = None
    subcolumns: tuple[tuple[str, Any], ...] | None = None

    def __init__(
        self,
        name: str,
        row_kind: RowKind,
        dtype: Any = None,
        subcolumns: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    ) -> None:
        if row_kind not in _VALID_ROW_KINDS:
            raise ValueError(
                f"ColumnSpec.row_kind must be one of {sorted(_VALID_ROW_KINDS)}, got {row_kind!r}."
            )
        valid_name = _validate_stage_column_name(name, row_kind=row_kind, is_subcolumn=False)
        norm_dtype: Any = None
        norm_subs: tuple[tuple[str, Any], ...] | None = None

        if row_kind == "nested":
            if dtype is not None:
                raise ValueError("ColumnSpec with row_kind='nested' must have dtype=None.")
            pairs = (
                list(subcolumns.items())
                if isinstance(subcolumns, Mapping)
                else (list(subcolumns) if subcolumns is not None else [])
            )
            if not pairs:
                raise ValueError("ColumnSpec with row_kind='nested' requires non-empty subcolumns.")
            seen: set[str] = set()
            normalized_pairs: list[tuple[str, Any]] = []
            for item in pairs:
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError("Each nested subcolumn entry must be a (name, dtype) pair.")
                valid_sub = _validate_stage_column_name(item[0], row_kind=row_kind, is_subcolumn=True)
                if valid_sub in seen:
                    raise ValueError(f"Duplicate nested subcolumn name {valid_sub!r} in '{valid_name}'.")
                seen.add(valid_sub)
                normalized_pairs.append((valid_sub, normalize_output_dtype(item[1])))
            norm_subs = tuple(normalized_pairs)
        else:
            if subcolumns is not None:
                raise ValueError(f"ColumnSpec with row_kind={row_kind!r} must have subcolumns=None.")
            norm_dtype = normalize_output_dtype(dtype)

        object.__setattr__(self, "name", valid_name)
        object.__setattr__(self, "row_kind", row_kind)
        object.__setattr__(self, "dtype", norm_dtype)
        object.__setattr__(self, "subcolumns", norm_subs)

    def subcolumns_dict(self) -> dict[str, Any]:
        """Return a fresh dict mapping nested subcolumn names to normalized dtypes."""
        return {} if self.subcolumns is None else dict(self.subcolumns)


STANDARD_PRODUCTS: Mapping[str, ProductSpec] = MappingProxyType(
    {
        **{
            n: ProductSpec(n, "scene")
            for n in ("components", "psf", "history", "objects", "detection_links", "static_light")
        },
        **{
            n: ProductSpec(n, "visit")
            for n in (
                "candidates",
                "detections",
                "forced_targets",
                "forced",
                "template",
                "science_image",
                "warped_template",
                "matched_template",
                "difference_image",
            )
        },
    }
)
"""Canonical registry of built-in workspace products and their retention lifetimes."""

FRAMEWORK_PROVIDED_PRODUCTS: frozenset[str] = frozenset({"components", "psf", "history"})
"""Standard products populated by the framework on every new ``Workspace``."""

FRAMEWORK_READONLY_PRODUCTS: frozenset[str] = frozenset({"components", "history"})
"""Framework-provided products that no stage is allowed to overwrite."""

STANDARD_CORE_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "components": (
            "truth_id",
            "class_label",
            "part",
            "row",
            "group_id",
            "ra",
            "dec",
            "obs_idx",
            "mjd",
            "filter",
            "flux_perfect",
        ),
        **{name: tuple(schema) for name, schema in _PRODUCT_SCHEMAS.items()},
    }
)
"""Canonical core column names for each standard tabular workspace product."""


def empty_candidates_frame() -> pd.DataFrame:
    """Return an empty ``candidates`` DataFrame with canonical columns and dtypes."""
    return _EMPTY_PRODUCT_FRAMES["candidates"].copy(deep=True)


def empty_detections_frame() -> pd.DataFrame:
    """Return an empty ``detections`` DataFrame with canonical columns and dtypes."""
    return _EMPTY_PRODUCT_FRAMES["detections"].copy(deep=True)


def empty_objects_frame() -> pd.DataFrame:
    """Return an empty ``objects`` DataFrame with canonical columns and dtypes."""
    return _EMPTY_PRODUCT_FRAMES["objects"].copy(deep=True)


def _build_new_objects_frame(
    *,
    scene_id: int | NDArray[np.int64],
    new_oids: NDArray[np.int64],
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    ra_err: NDArray[np.float64] | None,
    dec_err: NDArray[np.float64] | None,
    visit_mjd: float | NDArray[np.float64],
) -> pd.DataFrame:
    """Build a canonical-schema ``objects`` DataFrame for newly spawned objects."""
    n_new = new_oids.shape[0]
    sids = scene_id if isinstance(scene_id, np.ndarray) else np.full(n_new, scene_id, dtype=np.int64)
    mjds = visit_mjd if isinstance(visit_mjd, np.ndarray) else np.full(n_new, visit_mjd, dtype=np.float64)
    return pd.DataFrame(
        {
            "scene_id": sids,
            "local_object_id": new_oids,
            "ra": ra,
            "dec": dec,
            "ra_err": np.full(n_new, np.nan, dtype=np.float64) if ra_err is None else ra_err,
            "dec_err": np.full(n_new, np.nan, dtype=np.float64) if dec_err is None else dec_err,
            "n_detections": np.ones(n_new, dtype=np.int64),
            "first_mjd": mjds,
            "last_mjd": mjds.copy(),
        }
    )


def empty_detection_links_frame() -> pd.DataFrame:
    """Return an empty ``detection_links`` DataFrame for multi-block per-scene association."""
    return _EMPTY_PRODUCT_FRAMES["detection_links"].copy(deep=True)


def empty_forced_targets_frame() -> pd.DataFrame:
    """Return an empty ``forced_targets`` DataFrame with canonical columns and dtypes."""
    return _EMPTY_PRODUCT_FRAMES["forced_targets"].copy(deep=True)


def empty_forced_frame() -> pd.DataFrame:
    """Return an empty ``forced`` DataFrame with canonical columns and dtypes."""
    return _EMPTY_PRODUCT_FRAMES["forced"].copy(deep=True)


@dataclass(frozen=True)
class SceneContext:
    """Diagnostic metadata identifying the active scene and region.

    Attributes
    ----------
    scene_id : int
        Survey-level integer scene identifier assigned by ``SceneStage`` (diagnostic only).
    region : tuple of (int, int)
        ``(healpix_order, healpix_pixel)`` identifying the active region (diagnostic only).
    """

    scene_id: int
    region: tuple[int, int]


@dataclass(frozen=True)
class VisitContext:
    """Immutable metadata and shared tabular error scale for the active visit.

    Attributes
    ----------
    obs_idx : int
        Row index into ``survey_info.obstable``.
    mjd : float
        Visit epoch in MJD [days].
    filter : str
        Filter/band name for this visit.
    pixel_scale : float
        Detector pixel scale [arcsec / px].
    rotation : float
        Visit sky rotation angle [deg] (default ``0.0`` when omitted).
    psf_sigma : float or None
        Equal-effective-area circular Gaussian PSF width ``sigma`` [arcsec], or ``None``.
    sigma_f : callable or None
        Vectorized tabular flux-error callable ``sigma_f(flux) -> ndarray`` [nJy], or ``None``.
    """

    obs_idx: int
    mjd: float
    filter: str
    pixel_scale: float
    rotation: float
    psf_sigma: float | None
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]] | None


def _extract_col_value(ser: pd.Series, index: pd.Index | None = None) -> Any:
    """Return bare NumPy/Extension array for ``ser``, preserving ``object`` dtype on ``index``."""
    if ser.dtype == object:
        return pd.Series(ser.to_numpy(copy=False), dtype=object, index=index, copy=False)
    return ser.to_numpy(copy=False) if isinstance(ser.dtype, np.dtype) else ser.array


def _replace_frame_columns(
    df: pd.DataFrame,
    replacements: Mapping[str, Any],
    *,
    target_index: pd.Index | None = None,
) -> pd.DataFrame:
    """Build a fresh isolated DataFrame replacing or appending ``replacements`` in one shot."""
    idx = df.index if target_index is None else target_index
    data: dict[str, Any] = {
        col: (replacements[col] if col in replacements else _extract_col_value(df[col], idx))
        for col in df.columns
    }
    for col, val in replacements.items():
        if col not in data:
            data[col] = val
    return pd.DataFrame(data, index=idx, copy=True)


def _normalize_arrow_cell(val: Any) -> Any:
    """Convert NumPy arrays, pandas containers, or PyArrow scalars cleanly for ``pa.array``."""
    if isinstance(val, pa.Scalar):
        return val.as_py()
    if isinstance(val, np.ndarray | pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        return val.tolist()
    return val


def _safe_concat_frames(chunks: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate DataFrames without silently promoting 64-bit ints or bool+numeric columns."""
    if len(chunks) == 1:
        return chunks[0].reset_index(drop=True)
    first_cols, first_dtypes = chunks[0].columns, chunks[0].dtypes
    if all(ch.columns.equals(first_cols) and ch.dtypes.equals(first_dtypes) for ch in chunks[1:]):
        return pd.concat(chunks, ignore_index=True)

    all_cols = dict.fromkeys(col for ch in chunks for col in ch.columns)
    upgrade_cols: set[str] = set()
    to_obj_cols: set[str] = set()
    for col in all_cols:
        dtypes = [ch[col].dtype for ch in chunks if col in ch.columns]
        has_bool = any(pd.api.types.is_bool_dtype(dt) for dt in dtypes)
        has_num = any(
            (not pd.api.types.is_bool_dtype(dt))
            and (pd.api.types.is_integer_dtype(dt) or pd.api.types.is_float_dtype(dt))
            for dt in dtypes
        )
        if (has_bool and has_num) or (
            any(pd.api.types.is_signed_integer_dtype(dt) for dt in dtypes)
            and any(pd.api.types.is_unsigned_integer_dtype(dt) for dt in dtypes)
        ):
            to_obj_cols.add(col)
        elif any(isinstance(dt, np.dtype) and dt in _NUMPY_INT_TO_NULLABLE for dt in dtypes) and (
            len(dtypes) < len(chunks) or len(set(dtypes)) > 1
        ):
            upgrade_cols.add(col)

    if not upgrade_cols and not to_obj_cols:
        return pd.concat(chunks, ignore_index=True)

    prepared: list[pd.DataFrame] = []
    for ch in chunks:
        to_obj = [c for c in to_obj_cols if c in ch.columns]
        to_cast = [
            c
            for c in upgrade_cols
            if c in ch.columns and isinstance(ch[c].dtype, np.dtype) and ch[c].dtype in _NUMPY_INT_TO_NULLABLE
        ]
        if not to_obj and not to_cast:
            prepared.append(ch)
            continue
        ch_copy = ch.copy(deep=False)
        for col in to_obj:
            ch_copy[col] = pd.Series(ch[col].tolist(), dtype=object, index=ch.index)
        for col in to_cast:
            ch_copy[col] = pd.Series(
                pd.array(ch[col].to_numpy(), dtype=_NUMPY_INT_TO_NULLABLE[ch[col].dtype]), index=ch.index
            )
        prepared.append(ch_copy)
    return pd.concat(prepared, ignore_index=True)


def _int_bounds(np_dt: Any) -> tuple[int, int]:
    """Return inclusive ``(min, max)`` integer bounds for NumPy integer dtype ``np_dt``."""
    info = np.iinfo(np_dt)
    return int(info.min), int(info.max)


def _target_dtype_info(dtype: Any) -> tuple[str, tuple[int, int] | None, np.dtype[Any] | None]:
    """Classify a target output dtype into ``(kind, int_bounds, numpy_dtype)``."""
    if isinstance(dtype, pd.ArrowDtype):
        pt = dtype.pyarrow_dtype
        if pa.types.is_integer(pt):
            return "int", _int_bounds(pt.to_pandas_dtype()), None
        if (
            pa.types.is_list(pt) or pa.types.is_large_list(pt) or pa.types.is_fixed_size_list(pt)
        ) and pa.types.is_integer(pt.value_type):
            return "int_list", _int_bounds(pt.value_type.to_pandas_dtype()), None
        return (
            ("float" if pa.types.is_floating(pt) else "bool" if pa.types.is_boolean(pt) else "other"),
            None,
            None,
        )
    if isinstance(dtype, np.dtype) or (isinstance(dtype, type) and issubclass(dtype, np.generic)):
        np_dt = np.dtype(dtype)
        if np_dt.kind in ("i", "u"):
            return "int", _int_bounds(np_dt), np_dt
        return ("float" if np_dt.kind == "f" else "bool" if np_dt.kind == "b" else "other"), None, np_dt
    if pd.api.types.is_integer_dtype(dtype):
        return "int", _int_bounds(dtype.numpy_dtype), None
    if pd.api.types.is_float_dtype(dtype):
        return "float", None, None
    return ("bool" if pd.api.types.is_bool_dtype(dtype) else "other"), None, None


def _empty_series_for_dtype(dtype: Any, target_np: np.dtype[Any] | None, index: pd.Index) -> pd.Series:
    """Construct an empty typed Series matching ``dtype`` and ``index``."""
    if isinstance(dtype, pd.ArrowDtype):
        return pd.Series(pa.array([], type=dtype.pyarrow_dtype), dtype=dtype, index=index)
    if target_np is not None:
        return pd.Series(np.empty(0, dtype=target_np), dtype=target_np, index=index)
    return pd.Series([], dtype=dtype, index=index)


def _validate_scalar_for_target(val: Any, kind: str, bounds: tuple[int, int] | None, dtype: Any) -> Any:
    """Validate one non-missing Python scalar against target ``kind`` and integer ``bounds``."""
    if kind == "int":
        if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
            raise ValueError(f"Expected integer values for dtype {dtype}, got {val!r}.")
        ival = int(val)
        if bounds is not None and not (bounds[0] <= ival <= bounds[1]):
            raise ValueError(
                f"Integer value {ival} out of range [{bounds[0]}, {bounds[1]}] for dtype {dtype}."
            )
        return ival
    if kind == "float":
        if isinstance(val, bool | np.bool_) or not isinstance(val, int | float | np.integer | np.floating):
            raise ValueError(f"Expected numeric values for dtype {dtype}, got {val!r}.")
        return float(val)
    if kind == "bool":
        if not isinstance(val, bool | np.bool_):
            raise ValueError(f"Expected boolean values for dtype {dtype}, got {val!r}.")
        return bool(val)
    return val


def _coerce_typed_array(
    values: pd.Series | NDArray[Any],
    dtype: Any,
    kind: str,
    bounds: tuple[int, int] | None,
    target_np: np.dtype[Any] | None,
    target_index: pd.Index,
) -> pd.Series | None:
    """Fast-path typed Series/ndarray coercion after strict dtype and bounds verification."""
    ser = values if isinstance(values, pd.Series) else None
    src_dt = values.dtype
    if ser is not None and ser.dtype == dtype:
        return pd.Series(
            ser.to_numpy(copy=False) if target_np is not None else ser.array, dtype=dtype, index=target_index
        )
    if ser is None and target_np is not None and src_dt == target_np:
        return pd.Series(values, dtype=target_np, index=target_index)
    if kind not in ("int", "float", "bool"):
        return None

    src_bool = bool(pd.api.types.is_bool_dtype(src_dt))
    src_int = not src_bool and bool(pd.api.types.is_integer_dtype(src_dt))
    src_float = bool(pd.api.types.is_float_dtype(src_dt))

    if ser is not None and len(ser) > 0 and not src_bool and target_np is None and bool(ser.isna().all()):
        if isinstance(dtype, pd.ArrowDtype):
            return pd.Series(
                pa.array([None] * len(ser), type=dtype.pyarrow_dtype), dtype=dtype, index=target_index
            )
        return pd.Series(pd.array([pd.NA] * len(ser), dtype=dtype), dtype=dtype, index=target_index)

    if (
        (kind == "int" and not src_int)
        or (kind == "float" and not (src_float or src_int))
        or (kind == "bool" and not src_bool)
    ):
        raise ValueError(f"Incompatible source dtype {src_dt} for target dtype {dtype}.")
    if kind in ("int", "bool") and target_np is not None and ser is not None and bool(ser.isna().any()):
        raise ValueError(f"Cannot coerce null values to non-nullable dtype {dtype}.")
    if len(values) == 0:
        return _empty_series_for_dtype(dtype, target_np, target_index)

    if kind == "float":
        out_np = (
            target_np
            if target_np is not None
            else (
                np.dtype(dtype.pyarrow_dtype.to_pandas_dtype())
                if isinstance(dtype, pd.ArrowDtype)
                else dtype.numpy_dtype
            )
        )
        arr_f = (
            ser.to_numpy(dtype=out_np, na_value=np.nan)
            if ser is not None
            else np.asarray(values, dtype=out_np)
        )
        if isinstance(dtype, pd.ArrowDtype):
            return pd.Series(
                pa.array(arr_f, type=dtype.pyarrow_dtype, from_pandas=True), dtype=dtype, index=target_index
            )
        return pd.Series(
            arr_f if target_np is not None else pd.array(arr_f, dtype=dtype), dtype=dtype, index=target_index
        )

    if kind == "int" and bounds is not None:
        valid = ser.dropna() if ser is not None else values
        if len(valid) > 0 and (int(valid.min()) < bounds[0] or int(valid.max()) > bounds[1]):
            raise ValueError(f"Integer values out of range [{bounds[0]}, {bounds[1]}] for dtype {dtype}.")
    if ser is not None:
        return pd.Series(
            ser.to_numpy(dtype=target_np) if target_np is not None else ser.astype(dtype).array,
            dtype=dtype,
            index=target_index,
        )
    if isinstance(dtype, pd.ArrowDtype):
        arr_c = values.astype(dtype.pyarrow_dtype.to_pandas_dtype(), copy=False) if kind == "int" else values
        return pd.Series(pa.array(arr_c, type=dtype.pyarrow_dtype), dtype=dtype, index=target_index)
    return pd.Series(
        np.asarray(values, dtype=target_np) if target_np is not None else pd.array(values, dtype=dtype),
        dtype=dtype,
        index=target_index,
    )


def coerce_column_to_dtype(
    values: pd.Series | NDArray[Any] | Sequence[Any],
    dtype: Any,
    *,
    index: pd.Index | None = None,
) -> pd.Series:
    """Coerce a Series, ndarray, or sequence to an exact normalized output dtype cleanly.

    Preserves 64-bit signed/unsigned integers without float64 promotion, rejects silent
    float/boolean/string/overflow coercions across NumPy, pandas, and PyArrow targets,
    and avoids Python element loops on already-typed ``Series`` and ``ndarray`` inputs.

    Parameters
    ----------
    values : pandas.Series, numpy.ndarray, or sequence
        Input values (may contain ``None``, ``pd.NA``, or ``NaN``).
    dtype : Any
        Target output dtype (typically from :func:`normalize_output_dtype`).
    index : pandas.Index, optional
        Output Series index; defaults to ``RangeIndex(len(values))``.

    Returns
    -------
    pandas.Series
        Typed Series matching ``dtype`` and ``index``.
    """
    n = len(values)
    target_index = pd.RangeIndex(n) if index is None else index
    kind, bounds, target_np = _target_dtype_info(dtype)

    if isinstance(values, pd.Series | np.ndarray):
        is_arrow_null = isinstance(values.dtype, pd.ArrowDtype) and pa.types.is_null(
            values.dtype.pyarrow_dtype
        )
        if values.dtype != object and not is_arrow_null:
            fast = _coerce_typed_array(values, dtype, kind, bounds, target_np, target_index)
            if fast is not None:
                return fast
        seq: Sequence[Any] = values.tolist()
    else:
        seq = values

    if n == 0:
        return _empty_series_for_dtype(dtype, target_np, target_index)

    if isinstance(dtype, pd.ArrowDtype):
        pa_type = dtype.pyarrow_dtype
        py_vals: list[Any] = []
        for raw in seq:
            if is_missing_scalar(raw):
                py_vals.append(None)
                continue
            cell = _normalize_arrow_cell(raw)
            if kind == "int_list":
                if isinstance(cell, Sequence) and not isinstance(cell, str | bytes):
                    cell = [
                        None
                        if is_missing_scalar(el)
                        else _validate_scalar_for_target(el, "int", bounds, dtype)
                        for el in cell
                    ]
                py_vals.append(cell)
            else:
                py_vals.append(_validate_scalar_for_target(cell, kind, bounds, dtype))
        return pd.Series(pa.array(py_vals, type=pa_type), dtype=dtype, index=target_index)

    if target_np is not None:
        if kind == "float":
            out_f = [
                np.nan if is_missing_scalar(v) else _validate_scalar_for_target(v, "float", None, target_np)
                for v in seq
            ]
            return pd.Series(np.array(out_f, dtype=target_np), dtype=target_np, index=target_index)
        if kind in ("int", "bool"):
            out_v = []
            for v in seq:
                if is_missing_scalar(v):
                    raise ValueError(f"Cannot coerce missing value {v!r} to non-nullable dtype {target_np}.")
                out_v.append(_validate_scalar_for_target(v, kind, bounds, target_np))
            return pd.Series(np.array(out_v, dtype=target_np), dtype=target_np, index=target_index)
        return pd.Series(seq, dtype=target_np, index=target_index)

    cleaned = [
        pd.NA if is_missing_scalar(v) else _validate_scalar_for_target(v, kind, bounds, dtype) for v in seq
    ]
    return pd.Series(pd.array(cleaned, dtype=dtype), index=target_index)


_HISTORY_EXTRA_ORDER: tuple[str, ...] = ("scene_id", "obs_idx", "mjd", "filter", "obj_ra", "obj_dec")


def _extract_nonnull_int64(
    ser: pd.Series, *, name: str
) -> tuple[NDArray[np.int64], NDArray[np.bool_] | None]:
    """Extract non-null signed ``int64`` values and optional valid mask (``None`` means all valid)."""
    dt = ser.dtype
    if dt == pd.Int64Dtype():
        ea = ser.array
        na = np.asarray(ea.isna(), dtype=np.bool_)
        if not bool(na.any()):
            return ea.to_numpy(dtype=np.int64, copy=False), None
        if bool(na.all()):
            return np.empty(0, dtype=np.int64), np.zeros(len(ser), dtype=np.bool_)
        valid = ~na
        return ea[valid].to_numpy(dtype=np.int64, copy=False), valid
    if pd.api.types.is_bool_dtype(dt):
        raise ValueError(f"{name} must be integer-valued, not bool.")
    if isinstance(dt, np.dtype) and dt.kind in ("i", "u"):
        return series_to_int64(ser, name=name), None
    mask = ser.notna().to_numpy(dtype=np.bool_)
    if not bool(mask.any()):
        return np.empty(0, dtype=np.int64), mask
    if bool(mask.all()):
        return series_to_int64(ser, name=name), None
    return series_to_int64(ser.loc[mask], name=name), mask


def _validate_visit_metadata(
    df: pd.DataFrame, *, visit: VisitContext, scene_id: int, table_label: str
) -> dict[str, Any]:
    """Validate existing visit metadata columns on ``df`` and return missing scalar values."""
    cols = set(df.columns)
    missing: dict[str, Any] = {}
    for col, expected in (("scene_id", scene_id), ("obs_idx", visit.obs_idx)):
        if col not in cols:
            missing[col] = int(expected)
        elif not bool(np.all(series_to_int64(df[col], name=f"{table_label}.{col}") == expected)):
            raise ValueError(f"{table_label} rows contain {col} != active {col}={expected}.")
    if "mjd" not in cols:
        missing["mjd"] = float(visit.mjd)
    else:
        mjds = coerce_float64_array(df["mjd"], name=f"{table_label}.mjd")
        if not bool(np.all(np.isfinite(mjds) & (mjds == visit.mjd))):
            raise ValueError(f"{table_label} rows contain mjd != active visit mjd={visit.mjd}.")
    if "filter" not in cols:
        missing["filter"] = str(visit.filter)
    elif bool(df["filter"].isna().any()) or not bool((df["filter"].astype(str) == visit.filter).all()):
        raise ValueError(f"{table_label} rows contain filter != active visit filter={visit.filter!r}.")
    return missing


def _missing_coord_mask(ser: pd.Series) -> NDArray[np.bool_]:
    """Return boolean mask of missing or IEEE NaN entries in a coordinate Series."""
    dt = ser.dtype
    if isinstance(dt, np.dtype) and dt.kind == "f":
        return np.asarray(np.isnan(ser.to_numpy(copy=False)), dtype=np.bool_)
    if pd.api.types.is_float_dtype(dt):
        return np.asarray(np.isnan(ser.to_numpy(dtype=np.float64, na_value=np.nan)), dtype=np.bool_)
    return ser.isna().to_numpy(dtype=np.bool_)


def _apply_obj_coord_fill(
    det_df: pd.DataFrame,
    *,
    has_ra: bool,
    has_dec: bool,
    need_ra: NDArray[np.bool_] | None,
    need_dec: NDArray[np.bool_] | None,
    rows: NDArray[np.intp],
    fill_ra: float | NDArray[np.float64],
    fill_dec: float | NDArray[np.float64],
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Build replacement ``(obj_ra, obj_dec)`` arrays for missing entries at ``rows``."""
    n_det = len(det_df)
    out: list[NDArray[np.float64] | None] = [None, None]
    for idx_c, (col, has_col, need, src_vals) in enumerate(
        (("obj_ra", has_ra, need_ra, fill_ra), ("obj_dec", has_dec, need_dec, fill_dec))
    ):
        if not has_col:
            arr = np.full(n_det, np.nan, dtype=np.float64)
            arr[rows] = src_vals
            out[idx_c] = arr
        elif need is not None:
            fill_mask = need[rows]
            if bool(fill_mask.any()):
                arr = np.array(coerce_float64_array(det_df[col], name=f"detections.{col}"), copy=True)
                arr[rows[fill_mask]] = src_vals if isinstance(src_vals, float) else src_vals[fill_mask]
                out[idx_c] = arr
    return out[0], out[1]


def _fill_obj_coords(
    detections: pd.DataFrame,
    objects: pd.DataFrame | None,
    det_oids: NDArray[np.int64] | None,
    valid_oid: NDArray[np.bool_] | None,
) -> tuple[float | NDArray[np.float64] | None, float | NDArray[np.float64] | None]:
    """Resolve ``obj_ra``/``obj_dec`` values for archived detections without mutating inputs."""
    det_cols = set(detections.columns)
    has_ra, has_dec = "obj_ra" in det_cols, "obj_dec" in det_cols
    nan = float("nan")
    unchanged: tuple[float | NDArray[np.float64] | None, float | NDArray[np.float64] | None] = (
        None if has_ra else nan,
        None if has_dec else nan,
    )
    if (
        objects is None
        or len(objects) == 0
        or det_oids is None
        or det_oids.size == 0
        or not {"local_object_id", "ra", "dec"}.issubset(objects.columns)
    ):
        return unchanged

    need_ra = _missing_coord_mask(detections["obj_ra"]) if has_ra else None
    need_dec = _missing_coord_mask(detections["obj_dec"]) if has_dec else None
    want_ra = (not has_ra) or bool(need_ra is not None and need_ra.any())
    want_dec = (not has_dec) or bool(need_dec is not None and need_dec.any())
    if not (want_ra or want_dec):
        return None, None

    obj_ids = series_to_int64(objects["local_object_id"], name="objects.local_object_id")
    obj_ra_arr = coerce_float64_array(objects["ra"], name="objects.ra")
    obj_dec_arr = coerce_float64_array(objects["dec"], name="objects.dec")
    n_det = len(detections)

    if len(objects) == 1:
        matched = det_oids == obj_ids[0]
        if not bool(matched.any()):
            return unchanged
        if not has_ra and not has_dec and n_det == 1:
            return float(obj_ra_arr[0]), float(obj_dec_arr[0])
        fill_ra: float | NDArray[np.float64] = float(obj_ra_arr[0])
        fill_dec: float | NDArray[np.float64] = float(obj_dec_arr[0])
    else:
        obj_idx = pd.Index(obj_ids)
        if not obj_idx.is_unique:
            keep = ~obj_idx.duplicated(keep="last")
            obj_idx, obj_ra_arr, obj_dec_arr = obj_idx[keep], obj_ra_arr[keep], obj_dec_arr[keep]
        pos = obj_idx.get_indexer(det_oids)
        matched = pos >= 0
        if not bool(matched.any()):
            return unchanged
        mpos = pos[matched]
        fill_ra, fill_dec = obj_ra_arr[mpos], obj_dec_arr[mpos]
    rows = np.flatnonzero(matched) if valid_oid is None else np.flatnonzero(valid_oid)[matched]
    return _apply_obj_coord_fill(
        detections,
        has_ra=has_ra,
        has_dec=has_dec,
        need_ra=need_ra,
        need_dec=need_dec,
        rows=rows,
        fill_ra=fill_ra,
        fill_dec=fill_dec,
    )


def _build_extra_column(col: str, new_extras: Sequence[dict[str, Any]], lens: Sequence[int]) -> Any:
    """Materialize one deferred framework column across homogeneous archived chunks."""
    if col == "filter":
        return pd.array(
            [ex[col] for ex, n in zip(new_extras, lens, strict=True) for _ in range(n)],
            dtype=pd.StringDtype(),
        )
    if col in ("scene_id", "obs_idx"):
        vals_i = np.array([ex[col] for ex in new_extras], dtype=np.int64)
        return vals_i if all(n == 1 for n in lens) else np.repeat(vals_i, lens)
    if all(isinstance(ex[col], float) for ex in new_extras):
        vals_f = np.array([ex[col] for ex in new_extras], dtype=np.float64)
        return vals_f if all(n == 1 for n in lens) else np.repeat(vals_f, lens)
    out_f = np.empty(sum(lens), dtype=np.float64)
    off = 0
    for ex, n in zip(new_extras, lens, strict=True):
        out_f[off : off + n] = ex[col]
        off += n
    return out_f


def _materialize_chunk_extras(
    ch: pd.DataFrame, ex: dict[str, Any], *, cols: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Attach deferred framework metadata columns onto a shallow copy of one archived chunk."""
    if cols is None:
        keys = [c for c in _HISTORY_EXTRA_ORDER if c in ex]
        if not keys:
            return ch
        out = ch.copy(deep=False)
    else:
        present = [c for c in cols if c in ch.columns]
        keys = [c for c in _HISTORY_EXTRA_ORDER if c in ex and c in cols]
        if not present and not keys:
            return ch.iloc[:, :0]
        if not keys:
            return ch[present]
        out = (ch[present] if present else ch.iloc[:, :0]).copy(deep=False)
    lens = (len(ch),)
    for col in keys:
        out[col] = _build_extra_column(col, (ex,), lens)
    return out


def _same_chunk_schema(ch: pd.DataFrame, ex: dict[str, Any], ch0: pd.DataFrame, ex0: dict[str, Any]) -> bool:
    """Return True if ``(ch, ex)`` matches the column names, dtypes, and extra keys of ``(ch0, ex0)``."""
    return ch.columns.equals(ch0.columns) and ch.dtypes.equals(ch0.dtypes) and ex.keys() == ex0.keys()


def _readonly_view(arr: NDArray[Any]) -> NDArray[Any]:
    """Return a read-only NumPy view of ``arr`` without modifying ``arr.flags.writeable``."""
    view = arr.view()
    view.flags.writeable = False
    return view


def _validate_mjd_bound(val: Any, *, name: str) -> float | None:
    """Validate an optional MJD window bound accepting finite reals or ``+/-inf``."""
    return None if val is None else require_float(val, name=name, allow_inf=True)


def _is_masked_dtype(dt: Any) -> bool:
    """Return True if ``dt`` is a pandas ``BaseMaskedDtype`` (nullable int/float/bool)."""
    return isinstance(dt, pd.core.arrays.masked.BaseMaskedDtype)


def _is_masked_numeric_dtype(dt: Any) -> bool:
    """Return True if ``dt`` is a pandas nullable numeric/integer ``BaseMaskedDtype``."""
    return _is_masked_dtype(dt) and dt.numpy_dtype.kind in ("f", "i", "u")


def _masked_parts(ser: pd.Series) -> tuple[NDArray[Any], NDArray[np.bool_]]:
    """Return underlying ``(data, na_mask)`` NumPy arrays for a pandas masked Series."""
    ea = ser.array
    return np.asarray(ea._data), np.asarray(ea._mask, dtype=np.bool_)


def _series_to_readonly_array(ser: pd.Series) -> tuple[NDArray[Any], NDArray[np.bool_] | None]:
    """Convert a pandas Series into read-only ``(values, valid_mask | None)`` NumPy arrays."""
    dt = ser.dtype
    if isinstance(dt, np.dtype):
        arr = ser.to_numpy(copy=False)
        if dt == np.dtype(object):
            na = pd.isna(ser).to_numpy(dtype=np.bool_)
            valid = _readonly_view(~na) if bool(na.any()) else None
            return _readonly_view(arr), valid
        return _readonly_view(arr), None
    if _is_masked_dtype(dt):
        data, na = _masked_parts(ser)
        if bool(na.any()):
            if data.dtype.kind == "f":
                data = data.copy()
                data[na] = np.nan
            return _readonly_view(data), _readonly_view(~na)
        return _readonly_view(data), None
    if isinstance(dt, pd.ArrowDtype):
        pa_type = dt.pyarrow_dtype
        na = ser.isna().to_numpy(dtype=np.bool_)
        has_na = bool(na.any())
        valid = _readonly_view(~na) if has_na else None
        if pa.types.is_floating(pa_type):
            arr = ser.to_numpy(dtype=np.dtype(pa_type.to_pandas_dtype()), na_value=np.nan)
            return _readonly_view(arr), valid
        if pa.types.is_integer(pa_type):
            np_dt = np.dtype(pa_type.to_pandas_dtype())
            arr = ser.to_numpy(dtype=np_dt, na_value=0) if has_na else ser.to_numpy(dtype=np_dt)
            return _readonly_view(arr), valid
        if pa.types.is_boolean(pa_type):
            arr = ser.to_numpy(dtype=np.bool_, na_value=False)
            return _readonly_view(arr), valid
        return _readonly_view(ser.to_numpy(dtype=object)), valid
    na = ser.isna().to_numpy(dtype=np.bool_)
    valid = _readonly_view(~na) if bool(na.any()) else None
    return _readonly_view(ser.to_numpy(dtype=object, na_value=None)), valid


def _col_buffer_spec(
    ch0: pd.DataFrame, ex0: dict[str, Any], col: str
) -> tuple[bool, Any, np.dtype[Any], bool] | None:
    """Return ``(from_extra, pandas_dtype, np_dtype, nullable)`` for bufferable columns, else ``None``."""
    if col in ex0:
        if col == "filter":
            return True, pd.StringDtype(), np.dtype(object), False
        dt_ex = np.dtype(np.int64) if col in ("scene_id", "obs_idx") else np.dtype(np.float64)
        return True, dt_ex, dt_ex, False
    if col in ch0.columns:
        dt = ch0[col].dtype
        if isinstance(dt, np.dtype) and dt.kind in ("f", "i", "u"):
            return False, dt, dt, False
        if _is_masked_numeric_dtype(dt):
            return False, dt, dt.numpy_dtype, True
    return None


class _ColumnBuffer:
    """Amortized-O(1) growable buffer for homogeneous ``SceneHistory`` numeric and extra string columns."""

    __slots__ = (
        "_col",
        "_from_extra",
        "_pandas_dtype",
        "_np_dtype",
        "_nullable",
        "_is_float",
        "_data",
        "_valid",
        "_len",
        "_cap",
        "_synced_chunks",
    )

    def __init__(
        self,
        col: str,
        *,
        from_extra: bool,
        pandas_dtype: Any,
        np_dtype: np.dtype[Any],
        nullable: bool,
    ) -> None:
        self._col = col
        self._from_extra = from_extra
        self._pandas_dtype = pandas_dtype
        self._np_dtype = np_dtype
        self._nullable = nullable
        self._is_float = np_dtype.kind == "f"
        self._data: NDArray[Any] = np.empty(0, dtype=np_dtype)
        self._valid: NDArray[np.bool_] | None = None
        self._len: int = 0
        self._cap: int = 0
        self._synced_chunks: int = 0

    def _ensure_capacity(self, needed: int) -> None:
        """Grow backing arrays geometrically to hold at least ``needed`` rows."""
        if needed <= self._cap:
            return
        new_cap = max(16, self._cap * 2, needed)
        new_data = np.empty(new_cap, dtype=self._np_dtype)
        if self._len > 0:
            new_data[: self._len] = self._data[: self._len]
        self._data = new_data
        if self._valid is not None:
            new_valid = np.ones(new_cap, dtype=np.bool_)
            if self._len > 0:
                new_valid[: self._len] = self._valid[: self._len]
            self._valid = new_valid
        self._cap = new_cap

    def sync(self, chunks: Sequence[pd.DataFrame], extras: Sequence[dict[str, Any]]) -> None:
        """Ingest newly appended homogeneous chunks into the growable backing arrays."""
        n_chunks = len(chunks)
        if self._synced_chunks >= n_chunks:
            return
        add_rows = sum(len(chunks[i]) for i in range(self._synced_chunks, n_chunks))
        self._ensure_capacity(self._len + add_rows)
        off = self._len
        col = self._col
        if self._from_extra:
            for i in range(self._synced_chunks, n_chunks):
                n = len(chunks[i])
                self._data[off : off + n] = extras[i][col]
                off += n
        elif not self._nullable:
            for i in range(self._synced_chunks, n_chunks):
                n = len(chunks[i])
                self._data[off : off + n] = chunks[i][col].to_numpy(copy=False)
                off += n
        else:
            for i in range(self._synced_chunks, n_chunks):
                ch = chunks[i]
                n = len(ch)
                src_data, src_mask = _masked_parts(ch[col])
                dst = self._data[off : off + n]
                dst[:] = src_data
                if bool(src_mask.any()):
                    if self._is_float:
                        dst[src_mask] = np.nan
                    if self._valid is None:
                        self._valid = np.ones(self._cap, dtype=np.bool_)
                    self._valid[off : off + n] = ~src_mask
                elif self._valid is not None:
                    self._valid[off : off + n] = True
                off += n
        self._len = off
        self._synced_chunks = n_chunks

    def all_values(self) -> NDArray[Any]:
        """Return internal populated values slice covering all synced rows."""
        return self._data[: self._len]

    def select_readonly(
        self, sel: slice | NDArray[np.bool_]
    ) -> tuple[NDArray[Any], NDArray[np.bool_] | None]:
        """Return read-only ``(values, valid_mask | None)`` selected by slice or boolean mask."""
        is_slice = isinstance(sel, slice)
        raw = self._data[: self._len][sel]
        vals = _readonly_view(raw) if is_slice else raw
        if not is_slice:
            vals.flags.writeable = False
        if self._valid is None or vals.size == 0:
            return vals, None
        v_raw = self._valid[: self._len][sel]
        if bool(v_raw.all()):
            return vals, None
        if is_slice:
            return vals, _readonly_view(v_raw)
        v_raw.flags.writeable = False
        return vals, v_raw

    def select_series(self, sel: slice | NDArray[np.bool_]) -> pd.Series:
        """Return an isolated deep-copied ``pandas.Series`` selected by slice or boolean mask."""
        arr_copy = np.array(self._data[: self._len][sel], copy=True)
        v_sub = None if self._valid is None else self._valid[: self._len][sel]
        idx = pd.RangeIndex(arr_copy.shape[0])
        if not self._nullable:
            return pd.Series(arr_copy, dtype=self._pandas_dtype, index=idx, name=self._col)
        na_mask = np.zeros(arr_copy.shape[0], dtype=np.bool_) if v_sub is None else ~v_sub
        ea = self._pandas_dtype.construct_array_type()(arr_copy, na_mask, copy=False)
        return pd.Series(ea, index=idx, name=self._col)


def _consolidate_history_chunks(
    chunks: Sequence[pd.DataFrame],
    extras: Sequence[dict[str, Any]],
    prev_cache: pd.DataFrame | None,
    cache_n: int,
    *,
    homogeneous: bool,
    cols: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Consolidate archived chunks incrementally when homogeneous, or via full safe concat otherwise."""
    if not homogeneous:
        return _safe_concat_frames(
            [_materialize_chunk_extras(ch, ex, cols=cols) for ch, ex in zip(chunks, extras, strict=True)]
        )
    new_chunks, new_extras = chunks[cache_n:], extras[cache_n:]
    ch0, ex0 = chunks[0], extras[0]
    if cols is None:
        raw_parts: Sequence[pd.DataFrame] = new_chunks
        extra_keys = [c for c in _HISTORY_EXTRA_ORDER if c in ex0]
    else:
        present = [c for c in cols if c in ch0.columns]
        extra_keys = [c for c in _HISTORY_EXTRA_ORDER if c in ex0 and c in cols]
        if not present and not extra_keys:
            return pd.DataFrame(index=pd.RangeIndex(sum(len(c) for c in chunks)))
        raw_parts = [ch[present] for ch in new_chunks] if present else ()

    lens = [len(ch) for ch in new_chunks]
    if raw_parts:
        batch_df = (
            raw_parts[0].copy(deep=False) if len(raw_parts) == 1 else pd.concat(raw_parts, ignore_index=True)
        )
    else:
        batch_df = pd.DataFrame(index=pd.RangeIndex(sum(lens)))
    for col in extra_keys:
        batch_df[col] = _build_extra_column(col, new_extras, lens)
    return batch_df if prev_cache is None else pd.concat([prev_cache, batch_df], ignore_index=True)


class SceneHistory:
    """Read-only per-scene archive of completed-visit detections and forced measurements."""

    def __init__(self) -> None:
        self._det_chunks: list[pd.DataFrame] = []
        self._det_extras: list[dict[str, Any]] = []
        self._det_homogeneous: bool = True
        self._det_mjd_sorted: bool = True
        self._det_last_mjd: float = -math.inf
        self._forced_chunks: list[pd.DataFrame] = []
        self._forced_extras: list[dict[str, Any]] = []
        self._forced_homogeneous: bool = True
        self._det_count: int = 0
        self._det_cache: pd.DataFrame | None = None
        self._det_cache_n: int = 0
        self._forced_cache: pd.DataFrame | None = None
        self._forced_cache_n: int = 0
        self._det_summary: dict[int, tuple[int, float, float]] = {}
        self._det_summary_err: Exception | None = None
        self._col_buffers: dict[str, _ColumnBuffer] = {}
        self._col_cache: dict[tuple[str, ...], tuple[int, pd.DataFrame]] = {}

    @classmethod
    def _from_batched_frames(
        cls,
        det_df: pd.DataFrame | None,
        forced_df: pd.DataFrame | None,
    ) -> SceneHistory:
        """Construct a ``SceneHistory`` directly from pre-materialized per-scene frames."""
        hist = cls()
        if det_df is not None and len(det_df) > 0:
            hist._det_chunks = [det_df]
            hist._det_extras = [{}]
            hist._det_homogeneous = True
            hist._det_count = len(det_df)
            hist._det_cache = det_df
            hist._det_cache_n = 1
            mjd_arr = coerce_float64_array(det_df["mjd"], name="history.detections.mjd")
            hist._det_mjd_sorted = not bool(np.any(mjd_arr[1:] < mjd_arr[:-1]))
            hist._det_last_mjd = float(mjd_arr[-1])
            if "local_object_id" in det_df.columns:
                try:
                    det_oids, valid_mask = _extract_nonnull_int64(
                        det_df["local_object_id"], name="history.detections.local_object_id"
                    )
                except Exception as exc:
                    hist._det_summary_err = exc
                else:
                    if det_oids.size > 0:
                        valid_mjds = mjd_arr if valid_mask is None else mjd_arr[valid_mask]
                        order = np.argsort(det_oids, kind="mergesort")
                        s_oids = det_oids[order]
                        s_mjds = valid_mjds[order]
                        uniq, starts, counts = np.unique(s_oids, return_index=True, return_counts=True)
                        firsts = np.minimum.reduceat(s_mjds, starts)
                        lasts = np.maximum.reduceat(s_mjds, starts)
                        hist._det_summary = {
                            int(u): (int(c), float(f), float(last_m))
                            for u, c, f, last_m in zip(
                                uniq.tolist(),
                                counts.tolist(),
                                firsts.tolist(),
                                lasts.tolist(),
                                strict=True,
                            )
                        }

        if forced_df is not None and len(forced_df) > 0:
            hist._forced_chunks = [forced_df]
            hist._forced_extras = [{}]
            hist._forced_homogeneous = True
            hist._forced_cache = forced_df
            hist._forced_cache_n = 1

        return hist

    def _detections_view(self) -> pd.DataFrame:
        """Return the cached archived detections DataFrame without copying (internal use)."""
        if not self._det_chunks:
            return _EMPTY_HISTORY_DET_FRAME.copy(deep=False)
        n_chunks = len(self._det_chunks)
        if self._det_cache is None or self._det_cache_n < n_chunks:
            self._det_cache = _consolidate_history_chunks(
                self._det_chunks,
                self._det_extras,
                self._det_cache,
                self._det_cache_n,
                homogeneous=self._det_homogeneous,
            )
            self._det_cache_n = n_chunks
        return self._det_cache

    def _forced_view(self) -> pd.DataFrame:
        """Return the cached archived forced DataFrame without copying (internal use)."""
        if not self._forced_chunks:
            return _EMPTY_HISTORY_FORCED_FRAME.copy(deep=False)
        n_chunks = len(self._forced_chunks)
        if self._forced_cache is None or self._forced_cache_n < n_chunks:
            self._forced_cache = _consolidate_history_chunks(
                self._forced_chunks,
                self._forced_extras,
                self._forced_cache,
                self._forced_cache_n,
                homogeneous=self._forced_homogeneous,
            )
            self._forced_cache_n = n_chunks
        return self._forced_cache

    def _get_col_buffer(self, col: str) -> _ColumnBuffer | None:
        """Return a synced ``_ColumnBuffer`` for ``col`` if homogeneous and bufferable, else ``None``."""
        if not self._det_homogeneous or not self._det_chunks:
            return None
        buf = self._col_buffers.get(col)
        if buf is None:
            spec = _col_buffer_spec(self._det_chunks[0], self._det_extras[0], col)
            if spec is None:
                return None
            from_extra, pandas_dtype, np_dtype, nullable = spec
            buf = _ColumnBuffer(
                col,
                from_extra=from_extra,
                pandas_dtype=pandas_dtype,
                np_dtype=np_dtype,
                nullable=nullable,
            )
            self._col_buffers[col] = buf
        buf.sync(self._det_chunks, self._det_extras)
        return buf

    def _project_fallback_df(self, cols: tuple[str, ...]) -> pd.DataFrame:
        """Consolidate ``cols`` through ``_col_cache`` for heterogeneous or non-bufferable columns."""
        n_chunks = len(self._det_chunks)
        cached = self._col_cache.get(cols)
        cached_n, proj_df = (0, None) if cached is None else cached
        if cached_n < n_chunks:
            proj_df = _consolidate_history_chunks(
                self._det_chunks,
                self._det_extras,
                proj_df,
                cached_n,
                homogeneous=self._det_homogeneous,
                cols=cols,
            )
            self._col_cache[cols] = (n_chunks, proj_df)
        assert proj_df is not None
        return proj_df

    def _resolve_mjd_window(self, min_mjd: float | None, max_mjd: float | None) -> slice | NDArray[np.bool_]:
        """Resolve inclusive ``[min_mjd, max_mjd]`` bounds to a row ``slice`` or boolean mask."""
        if min_mjd is None and max_mjd is None:
            return slice(0, self._det_count)
        mjd_buf = self._get_col_buffer("mjd")
        if mjd_buf is not None:
            mjd_raw = mjd_buf.all_values()
            mjd_f64 = mjd_raw if mjd_raw.dtype == np.float64 else mjd_raw.astype(np.float64, copy=False)
        else:
            mjd_ser = self._project_fallback_df(("mjd",))["mjd"]
            mjd_f64 = coerce_float64_array(mjd_ser, name="history.detections.mjd")
        if self._det_mjd_sorted:
            lo = 0 if min_mjd is None else int(np.searchsorted(mjd_f64, min_mjd, side="left"))
            hi = self._det_count if max_mjd is None else int(np.searchsorted(mjd_f64, max_mjd, side="right"))
            return slice(lo, max(lo, hi))
        mask = np.ones(self._det_count, dtype=np.bool_)
        if min_mjd is not None:
            mask &= mjd_f64 >= min_mjd
        if max_mjd is not None:
            mask &= mjd_f64 <= max_mjd
        return mask

    def _partition_requested_cols(
        self, cols: tuple[str, ...]
    ) -> tuple[dict[str, _ColumnBuffer], tuple[str, ...]]:
        """Split requested columns into synced ``_ColumnBuffer``s and consolidated fallback columns."""
        if not self._det_homogeneous:
            return {}, cols
        ch0, ex0 = self._det_chunks[0], self._det_extras[0]
        bufs: dict[str, _ColumnBuffer] = {}
        fallback: list[str] = []
        for col in cols:
            if col not in ex0 and col not in ch0.columns:
                continue
            buf = self._get_col_buffer(col)
            if buf is not None:
                bufs[col] = buf
            else:
                fallback.append(col)
        return bufs, tuple(fallback)

    def _prepare_detection_projection(
        self,
        columns: Sequence[str],
        min_mjd: float | None,
        max_mjd: float | None,
    ) -> tuple[
        tuple[str, ...],
        slice | NDArray[np.bool_] | None,
        dict[str, _ColumnBuffer],
        pd.DataFrame | None,
    ]:
        """Validate projection args and resolve MJD window, synced buffers, and fallback frame."""
        cols = normalize_str_tuple(columns, name="columns", deduplicate=True)
        min_b = _validate_mjd_bound(min_mjd, name="min_mjd")
        max_b = _validate_mjd_bound(max_mjd, name="max_mjd")
        if not cols or not self._det_chunks:
            return cols, None, {}, None
        window = self._resolve_mjd_window(min_b, max_b)
        bufs, fallback = self._partition_requested_cols(cols)
        proj_df = self._project_fallback_df(fallback) if fallback else None
        return cols, window, bufs, proj_df

    @property
    def n_detections(self) -> int:
        """Return total number of archived detection rows."""
        return self._det_count

    @property
    def detections(self) -> pd.DataFrame:
        """Return a deep copy of all archived detection rows (0-based ``history_det_idx``)."""
        return (
            _EMPTY_HISTORY_DET_FRAME.copy(deep=True)
            if not self._det_chunks
            else self._detections_view().copy(deep=True)
        )

    @property
    def forced(self) -> pd.DataFrame:
        """Return a deep copy of all archived forced-photometry rows (0-based index)."""
        return (
            _EMPTY_HISTORY_FORCED_FRAME.copy(deep=True)
            if not self._forced_chunks
            else self._forced_view().copy(deep=True)
        )

    def detection_object_summary(self) -> dict[int, tuple[int, float, float]]:
        """Return per-object detection counts and MJD bounds across archived detections.

        Returns
        -------
        dict of int to (int, float, float)
            Mapping ``{local_object_id: (count, first_mjd, last_mjd)}`` across all
            archived detection rows with non-null ``local_object_id``. MJD bounds are
            in days and propagate ``NaN`` identically to ``numpy.minimum`` / ``numpy.maximum``.

        Raises
        ------
        ValueError
            If any archived detection chunk contains a non-integer, boolean, or
            out-of-range ``local_object_id`` value.
        """
        if self._det_summary_err is not None:
            raise self._det_summary_err
        return dict(self._det_summary)

    def detection_columns(
        self,
        columns: Sequence[str],
        *,
        min_mjd: float | None = None,
        max_mjd: float | None = None,
    ) -> dict[str, pd.Series]:
        """Return deep-copied archived detection Series for the requested columns and MJD window.

        Parameters
        ----------
        columns : sequence of str
            Non-string sequence of detection column names to project. Duplicate
            names are deduplicated in first-seen order.
        min_mjd : float, optional
            Inclusive lower epoch bound in MJD [days] (finite or ``+/-inf``).
            When ``None``, no lower bound is applied.
        max_mjd : float, optional
            Inclusive upper epoch bound in MJD [days] (finite or ``+/-inf``).
            When ``None``, no upper bound is applied.

        Returns
        -------
        dict of str to pandas.Series
            Mapping ``{col: series}`` for each requested column present in archived
            detections (or in the canonical empty detection schema when no detections
            are archived), filtered to rows satisfying ``min_mjd <= mjd <= max_mjd``,
            each with a canonical 0-based ``RangeIndex``, exact original dtype,
            ``series.name == col``, and deep-copied data. Columns absent from all
            archived chunks are omitted.

        Raises
        ------
        ValueError
            If ``columns`` is not a sequence of non-empty strings or if ``min_mjd`` /
            ``max_mjd`` is boolean, non-numeric, or ``NaN``.

        Notes
        -----
        When both ``min_mjd`` and ``max_mjd`` are ``None``, all archived rows are
        returned (including any rows with ``NaN`` MJD). When either bound is non-``None``
        (including ``+/-inf``), rows with ``NaN`` MJD are excluded.
        """
        cols, window, bufs, proj_df = self._prepare_detection_projection(columns, min_mjd, max_mjd)
        if not cols:
            return {}
        if window is None:
            return {
                c: _EMPTY_HISTORY_DET_FRAME[c].copy(deep=True)
                for c in cols
                if c in _EMPTY_HISTORY_DET_FRAME.columns
            }
        out: dict[str, pd.Series] = {}
        for col in cols:
            if col in bufs:
                out[col] = bufs[col].select_series(window)
            elif proj_df is not None and col in proj_df.columns:
                s = proj_df[col].iloc[window].copy(deep=True)
                s.index = pd.RangeIndex(len(s))
                out[col] = s
        return out

    def detection_column_arrays(
        self,
        columns: Sequence[str],
        *,
        min_mjd: float | None = None,
        max_mjd: float | None = None,
    ) -> dict[str, tuple[NDArray[Any], NDArray[np.bool_] | None]]:
        """Return read-only archived detection NumPy arrays for the requested columns and MJD window.

        Parameters
        ----------
        columns : sequence of str
            Non-string sequence of detection column names to project. Duplicate
            names are deduplicated in first-seen order.
        min_mjd : float, optional
            Inclusive lower epoch bound in MJD [days] (finite or ``+/-inf``).
            When ``None``, no lower bound is applied.
        max_mjd : float, optional
            Inclusive upper epoch bound in MJD [days] (finite or ``+/-inf``).
            When ``None``, no upper bound is applied.

        Returns
        -------
        dict of str to (numpy.ndarray, numpy.ndarray or None)
            Mapping ``{col: (values, valid_mask)}`` for each requested column present
            in archived detections (or in the canonical empty detection schema when no
            detections are archived), filtered inclusively to
            ``min_mjd <= mjd <= max_mjd``. Both ``values`` and ``valid_mask`` (when not
            ``None``) are read-only NumPy arrays (``flags.writeable is False``);
            ``valid_mask`` is ``None`` when all returned entries are valid / non-null.
            When ``valid_mask`` is not ``None``, ``valid_mask[i] == False`` marks
            missing (``pd.NA`` / ``None``) entries whose placeholder values in
            ``values`` are ``NaN`` for floating dtypes and arbitrary/zero for integer
            or boolean dtypes (callers must mask with ``valid_mask``). Columns absent
            from all archived chunks are omitted.

        Raises
        ------
        ValueError
            If ``columns`` is not a sequence of non-empty strings or if ``min_mjd`` /
            ``max_mjd`` is boolean, non-numeric, or ``NaN``.

        Notes
        -----
        When both ``min_mjd`` and ``max_mjd`` are ``None``, all archived rows are
        returned (including any rows with ``NaN`` MJD). When either bound is non-``None``
        (including ``+/-inf``), rows with ``NaN`` MJD are excluded.
        """
        cols, window, bufs, proj_df = self._prepare_detection_projection(columns, min_mjd, max_mjd)
        if not cols:
            return {}
        if window is None:
            return {
                c: _series_to_readonly_array(_EMPTY_HISTORY_DET_FRAME[c])
                for c in cols
                if c in _EMPTY_HISTORY_DET_FRAME.columns
            }
        out: dict[str, tuple[NDArray[Any], NDArray[np.bool_] | None]] = {}
        for col in cols:
            if col in bufs:
                out[col] = bufs[col].select_readonly(window)
            elif proj_df is not None and col in proj_df.columns:
                out[col] = _series_to_readonly_array(proj_df[col].iloc[window])
        return out

    def _update_det_summary(self, oids: NDArray[np.int64], visit_mjd: float) -> None:
        """Incrementally update per-object detection counts and MJD bounds for one archived chunk."""
        mjd_f = float(visit_mjd)
        mjd_is_nan = math.isnan(mjd_f)
        summary = self._det_summary
        for oid_val in oids.tolist():
            prev = summary.get(oid_val)
            if prev is None:
                summary[oid_val] = (1, mjd_f, mjd_f)
            else:
                cnt, first_mjd, last_mjd = prev
                if mjd_is_nan:
                    summary[oid_val] = (cnt + 1, mjd_f, mjd_f)
                else:
                    new_first = first_mjd if (math.isnan(first_mjd) or first_mjd <= mjd_f) else mjd_f
                    new_last = last_mjd if (math.isnan(last_mjd) or last_mjd >= mjd_f) else mjd_f
                    summary[oid_val] = (cnt + 1, new_first, new_last)

    def _append_visit(
        self,
        visit: VisitContext,
        detections: pd.DataFrame | None,
        forced: pd.DataFrame | None,
        objects: pd.DataFrame | None,
        *,
        scene_id: int,
    ) -> tuple[int, int]:
        """Archive surviving visit detections and forced rows into scene history."""
        start_idx = self._det_count
        det_chunk: pd.DataFrame | None = None
        det_extra: dict[str, Any] = {}
        det_oids: NDArray[np.int64] | None = None
        det_oid_err: Exception | None = None
        if detections is not None and len(detections) > 0:
            det_extra = _validate_visit_metadata(
                detections, visit=visit, scene_id=scene_id, table_label="detections"
            )
            valid_oid: NDArray[np.bool_] | None = None
            if "local_object_id" in detections.columns:
                try:
                    det_oids, valid_oid = _extract_nonnull_int64(
                        detections["local_object_id"], name="history.detections.local_object_id"
                    )
                except Exception as exc:
                    det_oid_err = exc
            fill_ra, fill_dec = _fill_obj_coords(detections, objects, det_oids, valid_oid)
            if fill_ra is not None:
                det_extra["obj_ra"] = fill_ra
            if fill_dec is not None:
                det_extra["obj_dec"] = fill_dec
            det_chunk = detections.copy(deep=True)
            if not has_default_range_index(det_chunk.index):
                det_chunk.index = pd.RangeIndex(len(det_chunk))

        forced_chunk: pd.DataFrame | None = None
        forced_extra: dict[str, Any] = {}
        if forced is not None and len(forced) > 0:
            forced_extra = _validate_visit_metadata(
                forced, visit=visit, scene_id=scene_id, table_label="forced"
            )
            forced_chunk = forced.copy(deep=True)
            if not has_default_range_index(forced_chunk.index):
                forced_chunk.index = pd.RangeIndex(len(forced_chunk))

        if det_chunk is not None:
            if (
                self._det_chunks
                and self._det_homogeneous
                and not _same_chunk_schema(det_chunk, det_extra, self._det_chunks[0], self._det_extras[0])
            ):
                self._det_homogeneous = False
                self._col_buffers.clear()
                self._col_cache.clear()
            mjd_f = float(visit.mjd)
            if self._det_mjd_sorted:
                if not math.isfinite(mjd_f) or (self._det_chunks and mjd_f < self._det_last_mjd):
                    self._det_mjd_sorted = False
                else:
                    self._det_last_mjd = mjd_f
            self._det_chunks.append(det_chunk)
            self._det_extras.append(det_extra)
            self._det_count += len(det_chunk)
            if self._det_summary_err is None:
                if det_oid_err is not None:
                    self._det_summary_err = det_oid_err
                elif det_oids is not None and det_oids.size > 0:
                    self._update_det_summary(det_oids, visit.mjd)

        if forced_chunk is not None:
            if self._forced_chunks and self._forced_homogeneous:
                self._forced_homogeneous = _same_chunk_schema(
                    forced_chunk, forced_extra, self._forced_chunks[0], self._forced_extras[0]
                )
            self._forced_chunks.append(forced_chunk)
            self._forced_extras.append(forced_extra)

        return start_idx, self._det_count


@dataclass(frozen=True)
class DetectionRowRef:
    """Reference to a detection row, resolved after vetting and association.

    Parameters
    ----------
    obs_idx : int
        Visit index of the referenced detection.
    column : str
        Column name on ``work["detections"]`` carrying a unique row identifier.
    value : Any
        Unique scalar identifier matched against ``work["detections"][column]``.
    """

    obs_idx: int
    column: str
    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "obs_idx",
            require_int(self.obs_idx, name="DetectionRowRef.obs_idx", min_val=0, exc_type=ValueError),
        )
        require_nonempty_str(self.column, name="DetectionRowRef.column")
        if not pd.api.types.is_scalar(self.value):
            raise TypeError(
                f"DetectionRowRef.value must be a scalar identifier, got {type(self.value).__name__}."
            )


@dataclass(frozen=True)
class ObjectRowRef:
    """Reference to an associated scene-local object (optionally scoped to a visit).

    Parameters
    ----------
    local_object_id : int
        Scene-local object identifier matching ``work["objects"]["local_object_id"]``.
    obs_idx : int, optional
        Optional visit index; when set, payload survives only if the object has a
        surviving ``lightcurve`` row at ``obs_idx``.
    skip_if_detected : bool, default False
        When True (requires ``obs_idx is not None``), drops this payload if the
        object's surviving ``lightcurve`` row at ``obs_idx`` has ``detected == True``.
    """

    local_object_id: int
    obs_idx: int | None = None
    skip_if_detected: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "local_object_id",
            require_int(self.local_object_id, name="ObjectRowRef.local_object_id", exc_type=ValueError),
        )
        if self.obs_idx is not None:
            object.__setattr__(
                self,
                "obs_idx",
                require_int(self.obs_idx, name="ObjectRowRef.obs_idx", min_val=0, exc_type=ValueError),
            )
        if not isinstance(self.skip_if_detected, bool):
            raise ValueError(
                f"ObjectRowRef.skip_if_detected must be a bool, got {type(self.skip_if_detected).__name__}."
            )
        if self.skip_if_detected and self.obs_idx is None:
            raise ValueError("ObjectRowRef(skip_if_detected=True) requires obs_idx to be specified.")


@dataclass(frozen=True)
class ResolvedPayload:
    """Surviving deferred payload passed to ``Stage.finalize_region`` after filtering.

    Attributes
    ----------
    stage_key : str
        Stage-defined key originally passed to ``work.defer_payload``.
    object_id : int
        Final deterministic ``int64`` ``object_id`` of the surviving catalog object.
    obs_idx : int or None
        Visit index associated with the payload, if any.
    payload : Any
        Arbitrary stage-defined auxiliary payload object.
    """

    stage_key: str
    object_id: int
    obs_idx: int | None
    payload: Any


@dataclass(frozen=True)
class PSFGridSpec:
    """Grid geometry specification for rendering a 2D PSF image.

    Parameters
    ----------
    shape : tuple of (int, int)
        Output image dimensions ``(ny, nx)`` in output pixels (both strictly positive).
    pixel_scale : float
        Native detector pixel scale [arcsec / px] (> 0, finite).
    oversampling : int, default 1
        Integer oversampling factor (>= 1).
    convolve_pixel : bool, default False
        If True, convolve the continuous PSF with a native-pixel boxcar of width ``pixel_scale``.
    center_offset : tuple of (float, float), default (0.0, 0.0)
        Subpixel PSF center shift ``(dx, dy)`` [arcsec] relative to grid center.
    rotation : float, default 0.0
        East-of-North rotation angle ``theta_grid`` [deg] of the target grid frame
        relative to celestial ``(East, North)``. Coordinates satisfy
        ``r_det = R(theta_v - theta_grid)(r_grid - delta)``, where ``theta_v`` is the
        visit rotation angle and ``delta = center_offset``.
    """

    shape: tuple[int, int]
    pixel_scale: float
    oversampling: int = 1
    convolve_pixel: bool = False
    center_offset: tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0

    def __post_init__(self) -> None:
        if len(self.shape) != 2:
            raise ValueError(f"PSFGridSpec.shape must be a 2-tuple (ny, nx), got {self.shape!r}.")
        ny = require_int(self.shape[0], name="PSFGridSpec.shape[0]", min_val=1, exc_type=ValueError)
        nx = require_int(self.shape[1], name="PSFGridSpec.shape[1]", min_val=1, exc_type=ValueError)
        object.__setattr__(self, "shape", (ny, nx))
        object.__setattr__(
            self,
            "pixel_scale",
            require_float(self.pixel_scale, name="PSFGridSpec.pixel_scale", min_val=0.0, strict_min=True),
        )
        object.__setattr__(
            self,
            "oversampling",
            require_int(self.oversampling, name="PSFGridSpec.oversampling", min_val=1, exc_type=ValueError),
        )
        if len(self.center_offset) != 2:
            raise ValueError("PSFGridSpec.center_offset must be a 2-tuple (dx, dy) in arcseconds.")
        dx = require_float(self.center_offset[0], name="PSFGridSpec.center_offset[0]")
        dy = require_float(self.center_offset[1], name="PSFGridSpec.center_offset[1]")
        object.__setattr__(self, "center_offset", (dx, dy))
        object.__setattr__(
            self,
            "rotation",
            require_float(self.rotation, name="PSFGridSpec.rotation", allow_inf=False),
        )


class PSFModel(ABC):
    """Abstract interface for per-visit PSF models stored in ``work["psf"]``."""

    @abstractmethod
    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> NDArray[np.float64]:
        """Render a unit-sum 2D PSF image for visit ``obs_idx`` on ``grid_spec``.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.
        grid_spec : PSFGridSpec
            Target rendering grid geometry and native-pixel convolution flag.

        Returns
        -------
        numpy.ndarray of float64
            2D array of shape ``grid_spec.shape`` normalized to unit sum.
        """

    @abstractmethod
    def effective_area(self, obs_idx: int) -> float:
        """Return the PSF effective area ``A_PSF`` [native pixel^2] for visit ``obs_idx``.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        float
            Effective PSF area in native pixel^2.
        """

    @abstractmethod
    def fwhm(self, obs_idx: int) -> float:
        """Return the PSF full width at half maximum [arcsec] for visit ``obs_idx``.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        float
            PSF FWHM in arcseconds.
        """

    @abstractmethod
    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Return PSF adaptive second moments ``(ixx, iyy, ixy)`` in celestial ``(East, North)``.

        Implementations must return finite, strictly positive-definite second moments
        satisfying ``ixx > 0``, ``iyy > 0``, and ``ixx * iyy > ixy**2``.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        ixx, iyy, ixy : tuple of (float, float, float)
            Finite, strictly positive-definite PSF adaptive second moments
            in the celestial ``(East, North)`` frame [arcsec^2].
        """

    @property
    def estimated(self) -> PSFModel:
        """Return the estimated PSF model used for reconstruction and PSF matching.

        Returns
        -------
        PSFModel
            Estimated PSF model; defaults to ``self`` when the true and estimated
            PSFs coincide.
        """
        return self

    @property
    def is_isotropic(self) -> bool:
        """Return whether this PSF is strictly rotationally symmetric.

        Returns
        -------
        bool
            ``True`` if the PSF is invariant under rotation (allowing rotation
            fast paths); defaults conservatively to ``False``.
        """
        return False

    def native_stamp_half_width(self, obs_idx: int, *, rotation: float = 0.0) -> int | None:
        """Return the native PSF stamp half-width [px] for ``obs_idx``, if fixed.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.
        rotation : float, default 0.0
            Target grid East-of-North rotation angle [deg].

        Returns
        -------
        int or None
            Half-width ``H`` in native pixels such that the stamp spans ``2*H + 1``
            pixels per side, or ``None`` if the model has unbounded/analytic support.
        """
        return None

    def max_native_support_half_width(self) -> int | None:
        """Return an upper bound on the PSF support half-width [px] across visits.

        Returns
        -------
        int or None
            Maximum native-pixel half-width across visits and rotations, or ``None``
            if the model does not declare a finite support bound.
        """
        return None


class GaussianPSFModel(PSFModel):
    """Framework-default equal-effective-area circular Gaussian PSF model.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table supplying visit PSF width metadata (``psf_footprint``
        with ``pixel_scale``, or ``seeing``).
    """

    def __init__(self, obstable: ObsTable) -> None:
        self._obstable = obstable

    @property
    def is_isotropic(self) -> bool:
        """Return ``True`` because circular Gaussian PSFs are rotationally symmetric."""
        return True

    def _validate_obs_idx(self, obs_idx: int) -> NDArray[np.int64]:
        """Validate ``obs_idx`` as a non-boolean integer within ``[0, len(obstable))``."""
        idx_int = require_int(obs_idx, name="obs_idx")
        if idx_int < 0 or idx_int >= len(self._obstable):
            raise ValueError(
                f"obs_idx {idx_int} is out of range for ObsTable of length {len(self._obstable)}."
            )
        return np.array([idx_int], dtype=np.int64)

    def _sigma(self, obs_idx: int) -> float:
        """Return Gaussian PSF standard deviation ``sigma`` [arcsec] for visit ``obs_idx``."""
        idx_arr = self._validate_obs_idx(obs_idx)
        if "psf_footprint" in self._obstable:
            self._read_positive_float(self._obstable, "psf_footprint", idx_arr)
            if "pixel_scale" in self._obstable:
                self._read_positive_float(self._obstable, "pixel_scale", idx_arr)
        elif "seeing" in self._obstable:
            self._read_positive_float(self._obstable, "seeing", idx_arr)
        return float(compute_psf_sigma(self._obstable, idx_arr)[0])

    def fwhm(self, obs_idx: int) -> float:
        """Return Gaussian PSF FWHM ``2 * sqrt(2 * ln 2) * sigma`` [arcsec]."""
        return self._sigma(obs_idx) / FWHM_TO_SIGMA

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Return circular Gaussian second moments ``(sigma^2, sigma^2, 0.0)`` [arcsec^2]."""
        sigma = self._sigma(obs_idx)
        var = sigma * sigma
        return (var, var, 0.0)

    @staticmethod
    def _read_positive_float(obstable: ObsTable, col_name: str, idx_arr: NDArray[np.int64]) -> float:
        """Read and validate a strictly positive non-boolean float value from ``obstable``."""
        raw = obstable[col_name]
        if isinstance(raw, Mapping):
            band = obstable.get_value_per_row("filter", indices=idx_arr)[0]
            if band not in raw:
                raise ValueError(f"ObsTable {col_name!r} mapping is missing filter {band!r}.")
            val: Any = raw[band]
        elif pd.api.types.is_scalar(raw):
            val = raw
        else:
            val = obstable.get_value_per_row(col_name, indices=idx_arr)[0]
        return require_float(val, name=f"ObsTable {col_name!r}", min_val=0.0, strict_min=True)

    def effective_area(self, obs_idx: int) -> float:
        """Return Gaussian PSF effective area ``A_PSF = 4 * pi * (sigma / s_pix)^2`` [pixel^2]."""
        idx_arr = self._validate_obs_idx(obs_idx)
        if "psf_footprint" in self._obstable:
            return self._read_positive_float(self._obstable, "psf_footprint", idx_arr)
        sigma = self._sigma(obs_idx)
        if "pixel_scale" not in self._obstable:
            raise ValueError(
                "ObsTable is missing 'pixel_scale' needed to compute GaussianPSFModel.effective_area."
            )
        scale = self._read_positive_float(self._obstable, "pixel_scale", idx_arr)
        return 4.0 * math.pi * (sigma / scale) ** 2

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> NDArray[np.float64]:
        """Render a normalized 2D circular Gaussian PSF on ``grid_spec``."""
        sigma = self._sigma(obs_idx)
        ny, nx = grid_spec.shape
        step = grid_spec.pixel_scale / grid_spec.oversampling
        dx, dy = grid_spec.center_offset

        x = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step - dx
        y = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step - dy

        if grid_spec.convolve_pixel:
            half_pix = 0.5 * grid_spec.pixel_scale
            inv_s = 1.0 / (math.sqrt(2.0) * sigma)
            gx = 0.5 * (erf((x + half_pix) * inv_s) - erf((x - half_pix) * inv_s))
            gy = 0.5 * (erf((y + half_pix) * inv_s) - erf((y - half_pix) * inv_s))
        else:
            inv_2var = -0.5 / (sigma * sigma)
            gx = np.exp(inv_2var * x * x)
            gy = np.exp(inv_2var * y * y)

        img = np.outer(gy, gx)
        total = float(img.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("Rendered GaussianPSFModel has non-positive total weight on the requested grid.")
        return np.asarray(img / total, dtype=np.float64)


_UNSET: Any = object()


@dataclass(frozen=True)
class _ActiveFrame:
    """Stack frame tracking the currently executing stage and its declared workspace permissions."""

    stage_index: int
    stage: Any
    reads: frozenset[str]
    writes: frozenset[str]
    nested_specs: Mapping[str, ColumnSpec]
    saved_visit: VisitContext | None


@dataclass(frozen=True)
class _OnDemandEntry:
    """Registered lazy producer for a product within the active scene or visit-loop block."""

    stage_index: int
    stage: Any
    reads: frozenset[str]
    writes: frozenset[str]
    nested_specs: Mapping[str, ColumnSpec]
    scope: str


@dataclass
class _PendingPayload:
    """Internal deferred payload record awaiting visit/scene/region survival resolution."""

    stage_index: int
    stage_key: str
    row_ref: DetectionRowRef | ObjectRowRef
    payload: Any
    registration_seq: int
    resolved_history_det_idx: int | None = None
    registered_during_visit: bool = True


def _match_detection_rows(det_df: pd.DataFrame, column: str, value: Any) -> list[int]:
    """Return positional row offsets in ``det_df`` where ``det_df[column] == value``."""
    if column not in det_df.columns or len(det_df) == 0 or is_missing_scalar(value):
        return []
    col = det_df[column]
    cmp_val: Any = value
    if (
        isinstance(col.dtype, pd.ArrowDtype)
        and pa.types.is_unsigned_integer(col.dtype.pyarrow_dtype)
        and isinstance(value, int | np.integer)
        and not isinstance(value, bool | np.bool_)
    ):
        ival = int(value)
        if ival < 0 or ival > int(np.iinfo(col.dtype.numpy_dtype).max):
            return []
        cmp_val = pa.scalar(ival, type=col.dtype.pyarrow_dtype)
    mask = (col.notna() & (col == cmp_val)).fillna(False).to_numpy(dtype=np.bool_)
    return np.flatnonzero(mask).tolist()


class Workspace:
    """Per-scene working container enforcing declared stage product and payload contracts.

    Parameters
    ----------
    components : ComponentTable
        Active scene's components slice (exposed read-only as ``work["components"]``).
    survey_info : SurveyInfo
        Active survey metadata and observation table.
    sampler : KeyedSampler
        Stateless survey keyed sampler (exposed as ``work.sampler``).
    stamp_size : int
        Square cutout width in pixels [px] from ``PipelineEmulator``.
    scene : SceneContext
        Diagnostic scene and region identifiers (must never key a random draw).
    product_lifetimes : mapping of str to {'visit', 'scene'}, optional
        Lifetime registry for all standard and custom products in the emulator.
    psf : PSFModel, optional
        Initial scene PSF model (defaults to ``GaussianPSFModel(survey_info.obstable)``).
    stage_dir : pathlib.Path, optional
        Auxiliary per-survey directory for stage-owned region files, or ``None``.
    image_cutout_size : int, optional
        Square image synthesis cutout width in pixels [px] (``>= stamp_size``);
        defaults to ``stamp_size`` when ``None``.
    """

    def __init__(
        self,
        components: ComponentTable,
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        *,
        stamp_size: int,
        scene: SceneContext,
        product_lifetimes: Mapping[str, ProductLifetime] | None = None,
        psf: PSFModel | None = None,
        stage_dir: Path | None = None,
        image_cutout_size: int | None = None,
    ) -> None:
        self._survey_info: SurveyInfo = survey_info
        self._sampler: KeyedSampler = sampler
        self._stamp_size: int = require_int(stamp_size, name="stamp_size", min_val=1)
        self._image_cutout_size: int = (
            self._stamp_size
            if image_cutout_size is None
            else require_int(image_cutout_size, name="image_cutout_size", min_val=self._stamp_size)
        )
        self._scene: SceneContext = scene
        self._stage_dir: Path | None = stage_dir
        self._visit: VisitContext | None = None

        lifetimes: dict[str, ProductLifetime] = {
            name: spec.lifetime for name, spec in STANDARD_PRODUCTS.items()
        }
        if product_lifetimes is not None:
            lifetimes.update(product_lifetimes)
        self._product_lifetimes: dict[str, ProductLifetime] = lifetimes

        self._history: SceneHistory = SceneHistory()
        self._products: dict[str, Any] = {
            "components": components,
            "psf": psf if psf is not None else GaussianPSFModel(survey_info.obstable),
            "history": self._history,
        }
        self._stage_stack: list[_ActiveFrame] = []
        self._on_demand_producers: dict[str, _OnDemandEntry] = {}
        self._nested_rows: dict[str, list[pd.DataFrame]] = {}
        self._pending_detection_payloads: list[_PendingPayload] = []
        self._resolved_scene_payloads: list[_PendingPayload] = []
        self._payload_seq: int = 0

    @property
    def visit(self) -> VisitContext | None:
        """Return the active visit context, or ``None`` inside per-scene stages."""
        return self._visit

    @property
    def survey_info(self) -> SurveyInfo:
        """Return the active survey's ``SurveyInfo``."""
        return self._survey_info

    @property
    def sampler(self) -> KeyedSampler:
        """Return the survey's stateless keyed sampler."""
        return self._sampler

    @property
    def stamp_size(self) -> int:
        """Return the emulator's square cutout width in pixels [px]."""
        return self._stamp_size

    @property
    def image_cutout_size(self) -> int:
        """Return the effective square image synthesis cutout width in pixels [px]."""
        return self._image_cutout_size

    @property
    def scene(self) -> SceneContext:
        """Return diagnostic identifiers for the active scene and region."""
        return self._scene

    @property
    def stage_dir(self) -> Path | None:
        """Return the survey-scoped auxiliary directory for stage files, or ``None``."""
        return self._stage_dir

    def _current_frame(self) -> _ActiveFrame:
        """Return the active stage stack frame or raise ``WorkspaceAccessError``."""
        if not self._stage_stack:
            raise WorkspaceAccessError(
                "Workspace products and payload helpers may only be accessed while a stage is executing."
            )
        return self._stage_stack[-1]

    @contextmanager
    def _stage_scope(
        self,
        stage_index: int,
        stage: Any,
        *,
        reads: frozenset[str],
        writes: frozenset[str],
        nested_specs: Mapping[str, ColumnSpec],
    ) -> Iterator[None]:
        """Push an active stage permission frame onto the workspace stack and restore on exit."""
        saved_visit = self._visit
        self._stage_stack.append(_ActiveFrame(stage_index, stage, reads, writes, nested_specs, saved_visit))
        if getattr(stage, "scope", "visit") == "scene":
            self._visit = None
        try:
            yield
        finally:
            self._stage_stack.pop()
            self._visit = saved_visit

    def _set_visit(self, visit: VisitContext | None) -> None:
        """Set the active ``VisitContext`` for the current visit loop iteration."""
        self._visit = visit

    def _register_on_demand(
        self,
        product_name: str,
        *,
        stage_index: int,
        stage: Any,
        reads: frozenset[str],
        writes: frozenset[str],
        nested_specs: Mapping[str, ColumnSpec],
        scope: str,
    ) -> None:
        """Register an ``on_demand=True`` stage as the lazy producer for ``product_name``."""
        self._on_demand_producers[product_name] = _OnDemandEntry(
            stage_index, stage, reads, writes, nested_specs, scope
        )

    def _clear_visit_on_demand(self) -> None:
        """Unregister all ``scope='visit'`` on-demand producers at the end of a visit-loop block."""
        for name in [n for n, e in self._on_demand_producers.items() if e.scope == "visit"]:
            del self._on_demand_producers[name]

    def _clear_visit_products(self) -> None:
        """Reset every ``visit``-lifetime product back to ``_UNSET``."""
        for name in [n for n in self._products if self._product_lifetimes.get(n) == "visit"]:
            del self._products[name]

    def _get_internal(self, name: str) -> Any:
        """Read a workspace product directly for framework orchestration (``None`` if unset)."""
        val = self._products.get(name, _UNSET)
        return None if val is _UNSET else val

    def _append_visit_history(self, visit: VisitContext) -> tuple[int, int]:
        """Archive the current visit's surviving detections and forced rows into ``SceneHistory``."""
        return self._history._append_visit(
            visit,
            self._get_internal("detections"),
            self._get_internal("forced"),
            self._get_internal("objects"),
            scene_id=self._scene.scene_id,
        )

    def _resolve_detection_ref(
        self,
        pending: _PendingPayload,
        det_df: pd.DataFrame | None,
        *,
        index_map: int | pd.Index,
        label: str,
    ) -> None:
        """Resolve one ``DetectionRowRef`` against ``det_df``, rejecting ambiguous multi-matches."""
        ref = pending.row_ref
        assert isinstance(ref, DetectionRowRef)
        if det_df is None or len(det_df) == 0:
            return
        matches = _match_detection_rows(det_df, ref.column, ref.value)
        if not matches:
            return
        if len(matches) > 1:
            raise WorkspaceAccessError(
                f"DetectionRowRef(obs_idx={ref.obs_idx}, column={ref.column!r}, value={ref.value!r}) "
                f"matched multiple ({len(matches)}) {label} detections."
            )
        pos = matches[0]
        pending.resolved_history_det_idx = (
            index_map + pos if isinstance(index_map, int) else int(index_map[pos])
        )
        self._resolved_scene_payloads.append(pending)

    def _resolve_visit_detection_payloads(
        self, obs_idx: int, det_df: pd.DataFrame | None, det_start_idx: int
    ) -> None:
        """Resolve pending ``DetectionRowRef`` payloads for ``obs_idx`` against surviving detections."""
        if not self._pending_detection_payloads:
            return
        remaining: list[_PendingPayload] = []
        det_reset = (
            None
            if det_df is None
            else (det_df if has_default_range_index(det_df.index) else det_df.reset_index(drop=True))
        )
        for pending in self._pending_detection_payloads:
            ref = pending.row_ref
            assert isinstance(ref, DetectionRowRef)
            if not pending.registered_during_visit or ref.obs_idx != obs_idx:
                remaining.append(pending)
                continue
            self._resolve_detection_ref(pending, det_reset, index_map=det_start_idx, label="surviving")
        self._pending_detection_payloads = remaining

    def _finalize_scene_payloads(self) -> list[_PendingPayload]:
        """Resolve any remaining scene-level ``DetectionRowRef`` payloads against ``SceneHistory``."""
        if self._pending_detection_payloads:
            hist_det = self._history._detections_view()
            has_obs = len(hist_det) > 0 and "obs_idx" in hist_det.columns
            for pending in self._pending_detection_payloads:
                ref = pending.row_ref
                assert isinstance(ref, DetectionRowRef)
                if not has_obs:
                    continue
                visit_rows = hist_det.loc[hist_det["obs_idx"] == ref.obs_idx]
                self._resolve_detection_ref(pending, visit_rows, index_map=visit_rows.index, label="archived")
            self._pending_detection_payloads = []
        return sorted(self._resolved_scene_payloads, key=lambda item: item.registration_seq)

    def _nested_rows_snapshot(self) -> dict[str, list[pd.DataFrame]]:
        """Return the accumulated per-table stage nested row buffers."""
        return {name: list(chunks) for name, chunks in self._nested_rows.items()}

    def __getitem__(self, name: str) -> Any:
        """Read a declared workspace product, triggering ``on_demand`` producers lazily if unset.

        Parameters
        ----------
        name : str
            Product name declared in the active stage's ``reads``.

        Returns
        -------
        Any
            Stored product value (deep-copied for read-only ``pandas.DataFrame`` products
            not in the active stage's ``writes``).
        """
        frame = self._current_frame()
        if name not in frame.reads:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to read undeclared product {name!r}."
            )

        val = self._products.get(name, _UNSET)
        if val is _UNSET:
            entry = self._on_demand_producers.get(name)
            lifetime = self._product_lifetimes.get(name)
            if entry is not None:
                if entry.stage is frame.stage:
                    if lifetime == "scene":
                        return None
                    raise WorkspaceAccessError(
                        f"On-demand stage {frame.stage.__class__.__name__} attempted to self-read "
                        f"unwritten visit-lifetime product {name!r}."
                    )
                if any(active.stage is entry.stage for active in self._stage_stack):
                    raise WorkspaceAccessError(
                        f"Re-entrant on-demand cycle detected while resolving product {name!r} "
                        f"via stage {entry.stage.__class__.__name__}."
                    )
                with self._stage_scope(
                    entry.stage_index,
                    entry.stage,
                    reads=entry.reads,
                    writes=entry.writes,
                    nested_specs=entry.nested_specs,
                ):
                    entry.stage.run(self)
                val = self._products.get(name, _UNSET)
                if val is _UNSET:
                    raise WorkspaceAccessError(
                        f"On-demand stage {entry.stage.__class__.__name__} finished without writing "
                        f"requested product {name!r}."
                    )
            elif lifetime == "scene":
                return None
            else:
                raise WorkspaceAccessError(
                    f"Visit-lifetime product {name!r} was never written by an earlier stage in this visit."
                )

        if isinstance(val, pd.DataFrame) and name not in frame.writes:
            return val.copy(deep=True)
        return val

    def __setitem__(self, name: str, value: Any) -> None:
        """Write a declared workspace product.

        Parameters
        ----------
        name : str
            Product name declared in the active stage's ``writes``.
        value : Any
            Product value (may be ``None``).
        """
        frame = self._current_frame()
        if name in FRAMEWORK_READONLY_PRODUCTS:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} cannot write read-only framework product {name!r}."
            )
        if name not in frame.writes:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to write undeclared product {name!r}."
            )
        self._products[name] = value

    def defer_payload(
        self,
        stage_key: str,
        row_ref: DetectionRowRef | ObjectRowRef,
        payload: Any,
    ) -> None:
        """Register an auxiliary payload for post-filtering delivery to ``Stage.finalize_region``.

        Parameters
        ----------
        stage_key : str
            Non-empty stage-defined tag identifying the payload category.
        row_ref : DetectionRowRef or ObjectRowRef
            Scene-local row reference linking ``payload`` to a detection or object row.
        payload : Any
            Arbitrary stage-defined auxiliary payload.
        """
        frame = self._current_frame()
        require_nonempty_str(stage_key, name="stage_key")
        if not isinstance(row_ref, DetectionRowRef | ObjectRowRef):
            raise TypeError(f"row_ref must be DetectionRowRef or ObjectRowRef, got {type(row_ref).__name__}.")
        pending = _PendingPayload(
            stage_index=frame.stage_index,
            stage_key=stage_key,
            row_ref=row_ref,
            payload=payload,
            registration_seq=self._payload_seq,
            registered_during_visit=(
                self._visit is not None or getattr(frame.stage, "scope", None) == "visit"
            ),
        )
        self._payload_seq += 1
        target = (
            self._pending_detection_payloads
            if isinstance(row_ref, DetectionRowRef)
            else self._resolved_scene_payloads
        )
        target.append(pending)

    def add_nested_rows(
        self,
        table_name: str,
        rows: pd.DataFrame | Sequence[Mapping[str, Any]],
    ) -> None:
        """Append rows to a stage-declared ``row_kind='nested'`` object table.

        Parameters
        ----------
        table_name : str
            Nested table name declared in the active stage's ``columns`` with
            ``row_kind='nested'``.
        rows : pandas.DataFrame or sequence of mapping
            Rows containing ``"local_object_id"`` and declared subcolumns only.
        """
        frame = self._current_frame()
        spec = frame.nested_specs.get(table_name)
        if spec is None or spec.subcolumns is None:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to append rows to undeclared "
                f"nested table {table_name!r}."
            )

        declared = spec.subcolumns_dict()

        def _check_cols(cols: Any) -> None:
            if "local_object_id" not in cols:
                raise WorkspaceAccessError(
                    f"Rows passed to add_nested_rows({table_name!r}) must contain 'local_object_id'."
                )
            extra = [c for c in cols if c != "local_object_id" and c not in declared]
            if extra:
                raise WorkspaceAccessError(
                    f"Undeclared subcolumns {extra} passed to add_nested_rows({table_name!r})."
                )

        if isinstance(rows, pd.DataFrame):
            if len(rows) == 0:
                return
            _check_cols(rows.columns)
            cols_present = set(rows.columns)
            raw_oids: Any = rows["local_object_id"]
            raw_cols: dict[str, Any] = {
                sub: (rows[sub] if sub in cols_present else [None] * len(rows)) for sub, _ in spec.subcolumns
            }
        elif isinstance(rows, Sequence) and not isinstance(rows, str | bytes | bytearray):
            if len(rows) == 0:
                return
            for idx, item in enumerate(rows):
                if not isinstance(item, Mapping):
                    raise TypeError(
                        f"add_nested_rows row {idx} must be a mapping, got {type(item).__name__}."
                    )
                _check_cols(item)
            raw_oids = [r["local_object_id"] for r in rows]
            raw_cols = {sub: [r.get(sub, None) for r in rows] for sub, _ in spec.subcolumns}
        else:
            raise TypeError(f"rows must be a DataFrame or sequence of mappings, got {type(rows).__name__}.")

        oids = coerce_int64_array(
            raw_oids, name=f"{table_name}.local_object_id", ndim=1, exc_type=WorkspaceAccessError
        )
        out_cols: dict[str, pd.Series] = {"local_object_id": pd.Series(oids, dtype=np.int64)}
        for sub_name, sub_dtype in spec.subcolumns:
            out_cols[sub_name] = coerce_column_to_dtype(raw_cols[sub_name], sub_dtype)
        chunk = pd.DataFrame(out_cols)
        if isinstance(rows, pd.DataFrame):
            chunk = chunk.copy(deep=True)
        self._nested_rows.setdefault(table_name, []).append(chunk)
