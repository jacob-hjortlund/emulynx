"""Workspace specifications, standard products, history, payload references, and default PSF model."""

from __future__ import annotations

import copy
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

from .components import ComponentTable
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

_CORE_OBJECT_COLUMNS: frozenset[str] = frozenset(
    {
        "object_id",
        "ra",
        "dec",
        "ra_err",
        "dec_err",
        "n_detections",
        "first_mjd",
        "last_mjd",
        "lightcurve",
        "truth",
    }
)

_CORE_LIGHTCURVE_COLUMNS: frozenset[str] = frozenset(
    {
        "mjd",
        "filter",
        "obs_idx",
        "detected",
        "obj_ra",
        "obj_dec",
        "forced_flux",
        "forced_fluxerr",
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
    }
)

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


def normalize_output_dtype(dtype: Any) -> Any:
    """Normalize a stage-declared output dtype into a nullable, stdlib-picklable pandas dtype.

    Stage-added columns must accommodate missing values on rows where the stage does
    not apply (e.g., detection-only columns on forced-only rows, forced-only columns on
    detection-only rows, object columns on promoted unassociated objects, or omitted
    nested subcolumns). Mapping non-nullable NumPy integer/boolean/string dtypes to
    nullable pandas extension dtypes preserves identical Arrow/Parquet schemas across
    empty and non-empty regions.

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
        If ``dtype`` is ``None``, bare ``object`` (ambiguous Parquet schema), or not
        a recognized NumPy, pandas, or PyArrow dtype.
    """
    if dtype is None:
        raise TypeError("Output dtype cannot be None.")
    if isinstance(dtype, pa.DataType):
        return pd.ArrowDtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return dtype
    if dtype is str or dtype == "string" or isinstance(dtype, pd.StringDtype):
        return pd.StringDtype()
    if dtype is bool or dtype is np.bool_ or isinstance(dtype, pd.BooleanDtype):
        return pd.BooleanDtype()
    if dtype is int:
        return pd.Int64Dtype()
    if dtype is float:
        return np.dtype(np.float64)
    if dtype is object or dtype == "object" or dtype == "O":
        raise TypeError("Bare 'object' output dtype is not permitted; specify an explicit typed dtype.")

    if isinstance(dtype, pd.CategoricalDtype):
        if dtype.categories is None:
            raise ValueError(
                "Unconstrained CategoricalDtype without explicit categories is not permitted "
                "(produces inconsistent Arrow schemas across empty vs non-empty regions); "
                "specify explicit categories or use str / pd.StringDtype()."
            )
        return dtype

    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        return dtype

    try:
        parsed = pd.api.types.pandas_dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Unsupported output dtype {dtype!r}.") from exc

    if isinstance(parsed, pd.CategoricalDtype):
        if parsed.categories is None:
            raise ValueError(
                "Unconstrained CategoricalDtype without explicit categories is not permitted "
                "(produces inconsistent Arrow schemas across empty vs non-empty regions); "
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


def _validate_nonempty_name(name: Any, *, label: str) -> str:
    """Validate that ``name`` is a non-empty, non-whitespace string.

    Parameters
    ----------
    name : Any
        Candidate identifier string.
    label : str
        Descriptive label used in error messages.

    Returns
    -------
    str
        Validated identifier string.

    Raises
    ------
    ValueError
        If ``name`` is not a string or is empty/whitespace.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} must be a non-empty, non-whitespace string, got {name!r}.")
    return name


def _validate_stage_column_name(name: Any, *, row_kind: RowKind, is_subcolumn: bool = False) -> str:
    """Validate a stage-declared column or nested subcolumn name against reserved sets.

    Parameters
    ----------
    name : Any
        Candidate column or subcolumn name.
    row_kind : {'object', 'detection', 'forced', 'nested'}
        Target row kind for the enclosing ``ColumnSpec``.
    is_subcolumn : bool, default False
        True when validating a subcolumn inside a ``row_kind='nested'`` table.

    Returns
    -------
    str
        Validated column name.

    Raises
    ------
    ValueError
        If ``name`` is empty/whitespace, starts with ``'_'``, matches a forbidden
        framework/blinding name, or collides with core columns of its target table.
    """
    label = "Nested subcolumn name" if is_subcolumn else "ColumnSpec.name"
    valid = _validate_nonempty_name(name, label=label)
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

    Raises
    ------
    ValueError
        If ``name`` is empty/whitespace or ``lifetime`` is not ``'visit'`` or ``'scene'``.
    """

    name: str
    lifetime: ProductLifetime

    def __post_init__(self) -> None:
        _validate_nonempty_name(self.name, label="ProductSpec.name")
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
        ``None`` for non-nested row kinds. Stored internally as an immutable, hashable,
        stdlib-picklable ``tuple[tuple[str, Any], ...]``.

    Raises
    ------
    ValueError
        If ``name`` or ``row_kind`` is invalid, if ``name`` collides with reserved or
        core columns, or if ``dtype`` / ``subcolumns`` do not match ``row_kind``.
    TypeError
        If a non-nested ``ColumnSpec`` omits ``dtype`` or supplies an unsupported dtype.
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

        if row_kind == "nested":
            if dtype is not None:
                raise ValueError("ColumnSpec with row_kind='nested' must have dtype=None.")
            if subcolumns is None:
                raise ValueError("ColumnSpec with row_kind='nested' requires non-empty subcolumns.")
            pairs = list(subcolumns.items()) if isinstance(subcolumns, Mapping) else list(subcolumns)
            if len(pairs) == 0:
                raise ValueError("ColumnSpec with row_kind='nested' requires non-empty subcolumns.")
            seen: set[str] = set()
            normalized_pairs: list[tuple[str, Any]] = []
            for item in pairs:
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError("Each nested subcolumn entry must be a (name, dtype) pair.")
                sub_name, sub_dtype = item
                valid_sub = _validate_stage_column_name(sub_name, row_kind=row_kind, is_subcolumn=True)
                if valid_sub in seen:
                    raise ValueError(f"Duplicate nested subcolumn name {valid_sub!r} in '{valid_name}'.")
                seen.add(valid_sub)
                normalized_pairs.append((valid_sub, normalize_output_dtype(sub_dtype)))
            object.__setattr__(self, "name", valid_name)
            object.__setattr__(self, "row_kind", row_kind)
            object.__setattr__(self, "dtype", None)
            object.__setattr__(self, "subcolumns", tuple(normalized_pairs))
        else:
            if subcolumns is not None:
                raise ValueError(f"ColumnSpec with row_kind={row_kind!r} must have subcolumns=None.")
            norm_dtype = normalize_output_dtype(dtype)
            object.__setattr__(self, "name", valid_name)
            object.__setattr__(self, "row_kind", row_kind)
            object.__setattr__(self, "dtype", norm_dtype)
            object.__setattr__(self, "subcolumns", None)

    def subcolumns_dict(self) -> dict[str, Any]:
        """Return a fresh dictionary mapping nested subcolumn names to normalized dtypes.

        Returns
        -------
        dict of str to Any
            Mapping of subcolumn names to their normalized output dtypes (empty dict for
            non-nested ``ColumnSpec`` instances).
        """
        if self.subcolumns is None:
            return {}
        return dict(self.subcolumns)


STANDARD_PRODUCTS: Mapping[str, ProductSpec] = MappingProxyType(
    {
        "components": ProductSpec("components", "scene"),
        "psf": ProductSpec("psf", "scene"),
        "history": ProductSpec("history", "scene"),
        "candidates": ProductSpec("candidates", "visit"),
        "detections": ProductSpec("detections", "visit"),
        "objects": ProductSpec("objects", "scene"),
        "detection_links": ProductSpec("detection_links", "scene"),
        "forced_targets": ProductSpec("forced_targets", "visit"),
        "forced": ProductSpec("forced", "visit"),
        "static_light": ProductSpec("static_light", "scene"),
        "template": ProductSpec("template", "visit"),
        "science_image": ProductSpec("science_image", "visit"),
        "warped_template": ProductSpec("warped_template", "visit"),
        "difference_image": ProductSpec("difference_image", "visit"),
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
        "candidates": (
            "scene_id",
            "obs_idx",
            "ra",
            "dec",
            "snr_perfect",
            "_draw_cell_i",
            "_draw_cell_j",
            "_draw_slot",
        ),
        "detections": (
            "scene_id",
            "obs_idx",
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
            "local_object_id",
        ),
        "objects": (
            "scene_id",
            "local_object_id",
            "ra",
            "dec",
            "ra_err",
            "dec_err",
            "n_detections",
            "first_mjd",
            "last_mjd",
        ),
        "detection_links": ("history_det_idx", "local_object_id"),
        "forced_targets": ("scene_id", "obs_idx", "local_object_id", "obj_ra", "obj_dec"),
        "forced": (
            "scene_id",
            "obs_idx",
            "local_object_id",
            "obj_ra",
            "obj_dec",
            "forced_flux",
            "forced_fluxerr",
        ),
    }
)
"""Canonical core column names for each standard tabular workspace product."""


def empty_candidates_frame() -> pd.DataFrame:
    """Return an empty ``candidates`` DataFrame with canonical column names and dtypes.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame matching ``STANDARD_CORE_COLUMNS["candidates"]``.
    """
    return pd.DataFrame(
        {
            "scene_id": pd.Series([], dtype=np.int64),
            "obs_idx": pd.Series([], dtype=np.int64),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "snr_perfect": pd.Series([], dtype=np.float64),
            "_draw_cell_i": pd.Series([], dtype=np.int64),
            "_draw_cell_j": pd.Series([], dtype=np.int64),
            "_draw_slot": pd.Series([], dtype=np.int64),
        }
    )


def empty_detections_frame() -> pd.DataFrame:
    """Return an empty ``detections`` DataFrame with canonical column names and dtypes.

    Path-specific internal draw keys (``_draw_cell_*``/``_draw_slot`` in the tabular path
    and ``_peak_px_*`` in the image path) are added by their respective detection stages.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame matching ``STANDARD_CORE_COLUMNS["detections"]``, with nullable
        ``Int64Dtype`` for ``local_object_id``.
    """
    return pd.DataFrame(
        {
            "scene_id": pd.Series([], dtype=np.int64),
            "obs_idx": pd.Series([], dtype=np.int64),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "ra_err": pd.Series([], dtype=np.float64),
            "dec_err": pd.Series([], dtype=np.float64),
            "flux": pd.Series([], dtype=np.float64),
            "fluxerr": pd.Series([], dtype=np.float64),
            "snr": pd.Series([], dtype=np.float64),
            "ap_flux": pd.Series([], dtype=np.float64),
            "ap_fluxerr": pd.Series([], dtype=np.float64),
            "ixx": pd.Series([], dtype=np.float64),
            "iyy": pd.Series([], dtype=np.float64),
            "ixy": pd.Series([], dtype=np.float64),
            "ixx_psf": pd.Series([], dtype=np.float64),
            "iyy_psf": pd.Series([], dtype=np.float64),
            "ixy_psf": pd.Series([], dtype=np.float64),
            "local_object_id": pd.Series([], dtype=pd.Int64Dtype()),
        }
    )


def empty_objects_frame() -> pd.DataFrame:
    """Return an empty ``objects`` DataFrame with canonical column names and dtypes.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame matching ``STANDARD_CORE_COLUMNS["objects"]``.
    """
    return pd.DataFrame(
        {
            "scene_id": pd.Series([], dtype=np.int64),
            "local_object_id": pd.Series([], dtype=np.int64),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "ra_err": pd.Series([], dtype=np.float64),
            "dec_err": pd.Series([], dtype=np.float64),
            "n_detections": pd.Series([], dtype=np.int64),
            "first_mjd": pd.Series([], dtype=np.float64),
            "last_mjd": pd.Series([], dtype=np.float64),
        }
    )


def empty_detection_links_frame() -> pd.DataFrame:
    """Return an empty ``detection_links`` DataFrame for multi-block per-scene association.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame with ``history_det_idx`` (``int64``) and ``local_object_id``
        (``int64``) columns.
    """
    return pd.DataFrame(
        {
            "history_det_idx": pd.Series([], dtype=np.int64),
            "local_object_id": pd.Series([], dtype=np.int64),
        }
    )


def empty_forced_targets_frame() -> pd.DataFrame:
    """Return an empty ``forced_targets`` DataFrame with canonical column names and dtypes.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame matching ``STANDARD_CORE_COLUMNS["forced_targets"]``.
    """
    return pd.DataFrame(
        {
            "scene_id": pd.Series([], dtype=np.int64),
            "obs_idx": pd.Series([], dtype=np.int64),
            "local_object_id": pd.Series([], dtype=np.int64),
            "obj_ra": pd.Series([], dtype=np.float64),
            "obj_dec": pd.Series([], dtype=np.float64),
        }
    )


def empty_forced_frame() -> pd.DataFrame:
    """Return an empty ``forced`` DataFrame with canonical column names and dtypes.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame matching ``STANDARD_CORE_COLUMNS["forced"]``.
    """
    return pd.DataFrame(
        {
            "scene_id": pd.Series([], dtype=np.int64),
            "obs_idx": pd.Series([], dtype=np.int64),
            "local_object_id": pd.Series([], dtype=np.int64),
            "obj_ra": pd.Series([], dtype=np.float64),
            "obj_dec": pd.Series([], dtype=np.float64),
            "forced_flux": pd.Series([], dtype=np.float64),
            "forced_fluxerr": pd.Series([], dtype=np.float64),
        }
    )


@dataclass(frozen=True)
class SceneContext:
    """Diagnostic metadata identifying the active scene and region.

    Attributes
    ----------
    scene_id : int
        Survey-level integer scene identifier assigned by ``SceneStage``.
        Diagnostic only; must never key a random draw.
    region : tuple of (int, int)
        ``(healpix_order, healpix_pixel)`` identifying the active region.
        Diagnostic only; must never key a random draw.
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
        Detector pixel scale in arcseconds per pixel [arcsec / px].
    rotation : float
        Visit sky rotation angle in degrees [deg] (default ``0.0`` when omitted).
    psf_sigma : float or None
        Equal-effective-area circular Gaussian PSF width ``sigma`` [arcsec], or
        ``None`` if ``ObsTable`` omits both ``"psf_footprint"`` and ``"seeing"``.
    sigma_f : callable or None
        Vectorized tabular flux-error callable ``sigma_f(flux) -> ndarray`` [nJy]
        applying ``kappa_b * noise_model.compute_flux_error(...)``, or ``None`` when
        ``survey_info.noise_model is None``.
    """

    obs_idx: int
    mjd: float
    filter: str
    pixel_scale: float
    rotation: float
    psf_sigma: float | None
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]] | None


def _is_missing_scalar(val: Any) -> bool:
    """Return True if ``val`` is a scalar missing sentinel (``None``, ``pd.NA``, or ``NaN``)."""
    if val is None or val is pd.NA:
        return True
    if isinstance(val, float | np.floating):
        return math.isnan(float(val))
    return False


def _normalize_arrow_cell(val: Any) -> Any:
    """Convert NumPy arrays or PyArrow scalars cleanly for ``pa.array`` construction."""
    if isinstance(val, pa.Scalar):
        return val.as_py()
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def _deep_copy_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a deep copy of ``df``, including mutable containers in ``object`` columns."""
    out = df.copy(deep=True)
    for col in out.columns:
        if out[col].dtype == object:
            vals = out[col].tolist()
            if any(isinstance(v, np.ndarray | list | dict | set | bytearray) for v in vals):
                copied = [
                    v.copy()
                    if isinstance(v, np.ndarray)
                    else (copy.deepcopy(v) if isinstance(v, list | dict | set | bytearray) else v)
                    for v in vals
                ]
                out[col] = pd.Series(copied, dtype=object, index=out.index)
    return out


def _safe_concat_frames(chunks: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate DataFrames without silently promoting 64-bit integer columns to float64."""
    if len(chunks) == 1:
        return chunks[0].reset_index(drop=True)
    all_cols: list[str] = []
    seen_cols: set[str] = set()
    for ch in chunks:
        for col in ch.columns:
            if col not in seen_cols:
                seen_cols.add(col)
                all_cols.append(col)

    upgrade_cols: dict[str, pd.api.extensions.ExtensionDtype] = {}
    for col in all_cols:
        present_dtypes = [ch[col].dtype for ch in chunks if col in ch.columns]
        has_missing_chunk = len(present_dtypes) < len(chunks)
        int_dtypes = [
            dt for dt in present_dtypes if isinstance(dt, np.dtype) and dt in _NUMPY_INT_TO_NULLABLE
        ]
        if int_dtypes and (has_missing_chunk or len(set(present_dtypes)) > 1):
            # Upgrade NumPy integer chunks to their matching nullable pandas integer dtype
            # so pd.concat inserts pd.NA rather than promoting int64/uint64 to float64.
            upgrade_cols[col] = _NUMPY_INT_TO_NULLABLE[int_dtypes[0]]

    if not upgrade_cols:
        return pd.concat(chunks, ignore_index=True)

    prepared: list[pd.DataFrame] = []
    for ch in chunks:
        cols_to_cast = [c for c in upgrade_cols if c in ch.columns and ch[c].dtype in _NUMPY_INT_TO_NULLABLE]
        if not cols_to_cast:
            prepared.append(ch)
            continue
        ch_copy = ch.copy(deep=False)
        for col in cols_to_cast:
            nullable_dt = _NUMPY_INT_TO_NULLABLE[ch[col].dtype]
            ch_copy[col] = pd.Series(pd.array(ch[col].to_numpy(), dtype=nullable_dt), index=ch.index)
        prepared.append(ch_copy)
    return pd.concat(prepared, ignore_index=True)


def coerce_column_to_dtype(
    values: pd.Series | Sequence[Any],
    dtype: Any,
    *,
    index: pd.Index | None = None,
) -> pd.Series:
    """Coerce a Series or sequence of values to an exact normalized output dtype cleanly.

    Preserves 64-bit signed/unsigned integers without float64 promotion, handles
    ``pd.NA``/``None``/``NaN`` uniformly across Arrow, NumPy float, and pandas
    nullable extension dtypes, and normalizes NumPy array cells for Arrow list types.

    Parameters
    ----------
    values : pandas.Series or sequence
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

    if isinstance(values, pd.Series):
        if values.dtype == dtype and isinstance(dtype, pd.ArrowDtype | pd.api.extensions.ExtensionDtype):
            return pd.Series(values.array, dtype=dtype, index=target_index)
        seq: Sequence[Any] = values.tolist()
    else:
        seq = values

    if isinstance(dtype, pd.ArrowDtype):
        pa_type = dtype.pyarrow_dtype
        if n == 0:
            arr = pa.array([], type=pa_type)
        else:
            py_vals = [None if _is_missing_scalar(v) else _normalize_arrow_cell(v) for v in seq]
            arr = pa.array(py_vals, type=pa_type)
        return pd.Series(arr, dtype=dtype, index=target_index)

    if isinstance(dtype, np.dtype) or (isinstance(dtype, type) and issubclass(dtype, np.generic)):
        np_dtype = np.dtype(dtype)
        if np_dtype.kind == "f":
            if n == 0:
                return pd.Series(np.empty(0, dtype=np_dtype), dtype=np_dtype, index=target_index)
            arr_f = np.array([np.nan if _is_missing_scalar(v) else float(v) for v in seq], dtype=np_dtype)
            return pd.Series(arr_f, dtype=np_dtype, index=target_index)
        if n == 0:
            return pd.Series(np.empty(0, dtype=np_dtype), dtype=np_dtype, index=target_index)
        return pd.Series(seq, dtype=np_dtype, index=target_index)

    if n == 0:
        return pd.Series([], dtype=dtype, index=target_index)
    cleaned = [pd.NA if _is_missing_scalar(v) else v for v in seq]
    return pd.Series(pd.array(cleaned, dtype=dtype), index=target_index)


def _validate_visit_metadata(
    df: pd.DataFrame,
    *,
    visit: VisitContext,
    scene_id: int,
    table_label: str,
) -> None:
    """Validate/fill framework-owned visit metadata columns on an archived chunk."""
    n = len(df)
    if "scene_id" not in df.columns:
        df["scene_id"] = np.full(n, scene_id, dtype=np.int64)
    else:
        vals = df["scene_id"].tolist()
        for v in vals:
            if _is_missing_scalar(v) or isinstance(v, bool | np.bool_) or int(v) != scene_id:
                raise ValueError(
                    f"{table_label} row has scene_id={v!r}, expected active scene_id={scene_id}."
                )
    if "obs_idx" not in df.columns:
        df["obs_idx"] = np.full(n, visit.obs_idx, dtype=np.int64)
    else:
        vals = df["obs_idx"].tolist()
        for v in vals:
            if _is_missing_scalar(v) or isinstance(v, bool | np.bool_) or int(v) != visit.obs_idx:
                raise ValueError(
                    f"{table_label} row has obs_idx={v!r}, expected active visit obs_idx={visit.obs_idx}."
                )
    if "mjd" not in df.columns:
        df["mjd"] = np.full(n, visit.mjd, dtype=np.float64)
    else:
        for v in df["mjd"].tolist():
            if _is_missing_scalar(v) or not math.isfinite(float(v)) or float(v) != visit.mjd:
                raise ValueError(f"{table_label} row has mjd={v!r}, expected active visit mjd={visit.mjd}.")
    if "filter" not in df.columns:
        df["filter"] = pd.Series([visit.filter] * n, dtype=pd.StringDtype())
    else:
        for v in df["filter"].tolist():
            if _is_missing_scalar(v) or str(v) != visit.filter:
                raise ValueError(
                    f"{table_label} row has filter={v!r}, expected active visit filter={visit.filter!r}."
                )


class SceneHistory:
    """Read-only per-scene archive of completed-visit detections and forced measurements.

    Within a single visit-loop block, ``detections`` and ``forced`` contain rows from
    strictly earlier visits. Across multiple visit-loop blocks, ``SceneHistory`` holds
    all rows archived from earlier blocks plus strictly earlier visits of the current
    block. Deep copies on archival and access prevent in-place mutations from corrupting
    archived history under ``pandas>=2.2.2``.
    """

    def __init__(self) -> None:
        self._det_chunks: list[pd.DataFrame] = []
        self._forced_chunks: list[pd.DataFrame] = []
        self._det_count: int = 0
        self._det_cache: pd.DataFrame | None = None
        self._forced_cache: pd.DataFrame | None = None

    @staticmethod
    def _empty_history_detections() -> pd.DataFrame:
        """Return an empty archived detections DataFrame including visit/object snapshot cols.

        Returns
        -------
        pandas.DataFrame
            Empty detections history DataFrame with ``mjd``, ``filter``, ``obj_ra``,
            and ``obj_dec`` columns attached.
        """
        df = empty_detections_frame()
        df["mjd"] = pd.Series([], dtype=np.float64)
        df["filter"] = pd.Series([], dtype=pd.StringDtype())
        df["obj_ra"] = pd.Series([], dtype=np.float64)
        df["obj_dec"] = pd.Series([], dtype=np.float64)
        return df

    @staticmethod
    def _empty_history_forced() -> pd.DataFrame:
        """Return an empty archived forced DataFrame including visit time and band columns.

        Returns
        -------
        pandas.DataFrame
            Empty forced history DataFrame with ``mjd`` and ``filter`` columns attached.
        """
        df = empty_forced_frame()
        df["mjd"] = pd.Series([], dtype=np.float64)
        df["filter"] = pd.Series([], dtype=pd.StringDtype())
        return df

    @property
    def detections(self) -> pd.DataFrame:
        """Return a deep-copied DataFrame of all archived detection rows (0-based index).

        Returns
        -------
        pandas.DataFrame
            Archived detection rows indexed by sequential ``history_det_idx`` ``0..M-1``.
        """
        if not self._det_chunks:
            return self._empty_history_detections()
        if self._det_cache is None:
            self._det_cache = _safe_concat_frames(self._det_chunks)
        return _deep_copy_dataframe(self._det_cache)

    @property
    def forced(self) -> pd.DataFrame:
        """Return a deep-copied DataFrame of all archived forced-photometry rows.

        Returns
        -------
        pandas.DataFrame
            Archived forced-photometry rows with 0-based ``RangeIndex``.
        """
        if not self._forced_chunks:
            return self._empty_history_forced()
        if self._forced_cache is None:
            self._forced_cache = _safe_concat_frames(self._forced_chunks)
        return _deep_copy_dataframe(self._forced_cache)

    def _append_visit(
        self,
        visit: VisitContext,
        detections: pd.DataFrame | None,
        forced: pd.DataFrame | None,
        objects: pd.DataFrame | None,
        *,
        scene_id: int,
    ) -> tuple[int, int]:
        """Archive surviving visit detections and forced rows into scene history.

        Parameters
        ----------
        visit : VisitContext
            Metadata for the completed visit.
        detections : pandas.DataFrame or None
            Surviving detection rows from the visit, if any.
        forced : pandas.DataFrame or None
            Surviving forced-photometry rows from the visit, if any.
        objects : pandas.DataFrame or None
            Running scene objects table used to snapshot ``obj_ra`` and ``obj_dec`` onto
            associated detection rows lacking those columns.
        scene_id : int
            Active scene identifier.

        Returns
        -------
        start_idx, stop_idx : tuple of (int, int)
            Half-open slice ``[start_idx, stop_idx)`` of sequential ``history_det_idx``
            indices assigned to the appended detections (empty range when no detections
            were appended).
        """
        start_idx = self._det_count
        if detections is not None and len(detections) > 0:
            det_copy = _deep_copy_dataframe(detections.reset_index(drop=True))
            n_det = len(det_copy)
            _validate_visit_metadata(det_copy, visit=visit, scene_id=scene_id, table_label="detections")

            if "obj_ra" not in det_copy.columns:
                det_copy["obj_ra"] = np.full(n_det, np.nan, dtype=np.float64)
            if "obj_dec" not in det_copy.columns:
                det_copy["obj_dec"] = np.full(n_det, np.nan, dtype=np.float64)

            if objects is not None and len(objects) > 0 and "local_object_id" in det_copy.columns:
                obj_pos = objects.reset_index(drop=True)
                obj_ra_map = dict(
                    zip(
                        obj_pos["local_object_id"].to_numpy(dtype=np.int64).tolist(),
                        obj_pos["ra"].to_numpy(dtype=np.float64, na_value=np.nan).tolist(),
                        strict=True,
                    )
                )
                obj_dec_map = dict(
                    zip(
                        obj_pos["local_object_id"].to_numpy(dtype=np.int64).tolist(),
                        obj_pos["dec"].to_numpy(dtype=np.float64, na_value=np.nan).tolist(),
                        strict=True,
                    )
                )
                obj_ra_vals = det_copy["obj_ra"].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
                obj_dec_vals = det_copy["obj_dec"].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
                for row_i, oid in enumerate(det_copy["local_object_id"].tolist()):
                    if pd.isna(oid):
                        continue
                    oid_int = int(oid)
                    if math.isnan(obj_ra_vals[row_i]) and oid_int in obj_ra_map:
                        obj_ra_vals[row_i] = obj_ra_map[oid_int]
                    if math.isnan(obj_dec_vals[row_i]) and oid_int in obj_dec_map:
                        obj_dec_vals[row_i] = obj_dec_map[oid_int]
                det_copy["obj_ra"] = obj_ra_vals
                det_copy["obj_dec"] = obj_dec_vals

            self._det_chunks.append(det_copy)
            self._det_count += n_det
            self._det_cache = None

        if forced is not None and len(forced) > 0:
            forced_copy = _deep_copy_dataframe(forced.reset_index(drop=True))
            _validate_visit_metadata(forced_copy, visit=visit, scene_id=scene_id, table_label="forced")
            self._forced_chunks.append(forced_copy)
            self._forced_cache = None

        return start_idx, self._det_count


@dataclass(frozen=True)
class DetectionRowRef:
    """Reference to a detection row, resolved after vetting and association.

    Parameters
    ----------
    obs_idx : int
        Visit index of the referenced detection.
    column : str
        Column name on ``work["detections"]`` carrying a unique identifier for the row
        (e.g., ``"stamp_id"`` or an internal ``_``-prefixed column).
    value : Any
        Unique identifier value matched against ``work["detections"][column]``.

    Raises
    ------
    ValueError
        If ``obs_idx`` is negative/non-integer or ``column`` is empty/whitespace.
    """

    obs_idx: int
    column: str
    value: Any

    def __post_init__(self) -> None:
        if isinstance(self.obs_idx, bool | np.bool_) or not isinstance(self.obs_idx, int | np.integer):
            raise ValueError(f"DetectionRowRef.obs_idx must be a non-negative int, got {self.obs_idx!r}.")
        if int(self.obs_idx) < 0:
            raise ValueError(f"DetectionRowRef.obs_idx must be non-negative, got {self.obs_idx}.")
        object.__setattr__(self, "obs_idx", int(self.obs_idx))
        _validate_nonempty_name(self.column, label="DetectionRowRef.column")


@dataclass(frozen=True)
class ObjectRowRef:
    """Reference to an associated scene-local object (optionally scoped to a visit).

    Parameters
    ----------
    local_object_id : int
        Scene-local object identifier matching ``work["objects"]["local_object_id"]``.
    obs_idx : int, optional
        Optional visit index (e.g., for forced-photometry payloads). When supplied,
        the payload survives only if the object survives and has a ``lightcurve`` row
        at ``obs_idx``.
    skip_if_detected : bool, default False
        When True (requires ``obs_idx is not None``), drops this payload if the
        object's surviving ``lightcurve`` row at ``obs_idx`` has ``detected == True``.

    Raises
    ------
    ValueError
        If ``local_object_id`` or ``obs_idx`` is invalid, or if ``skip_if_detected``
        is True while ``obs_idx`` is ``None``.
    """

    local_object_id: int
    obs_idx: int | None = None
    skip_if_detected: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.local_object_id, bool | np.bool_) or not isinstance(
            self.local_object_id, int | np.integer
        ):
            raise ValueError(f"ObjectRowRef.local_object_id must be an int, got {self.local_object_id!r}.")
        object.__setattr__(self, "local_object_id", int(self.local_object_id))
        if self.obs_idx is not None:
            if isinstance(self.obs_idx, bool | np.bool_) or not isinstance(self.obs_idx, int | np.integer):
                raise ValueError(f"ObjectRowRef.obs_idx must be a non-negative int, got {self.obs_idx!r}.")
            if int(self.obs_idx) < 0:
                raise ValueError(f"ObjectRowRef.obs_idx must be non-negative, got {self.obs_idx}.")
            object.__setattr__(self, "obs_idx", int(self.obs_idx))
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
        Native detector pixel scale in arcseconds per pixel [arcsec / px] (> 0, finite).
    oversampling : int, default 1
        Integer oversampling factor (>= 1). Output subpixel spacing is
        ``pixel_scale / oversampling`` [arcsec].
    convolve_pixel : bool, default False
        If True, convolve the continuous PSF with a square native-pixel boxcar response
        of width ``pixel_scale`` [arcsec].
    center_offset : tuple of (float, float), default (0.0, 0.0)
        Subpixel PSF center shift ``(dx, dy)`` [arcsec] relative to grid center
        ``((nx - 1) / 2, (ny - 1) / 2)`` (``+x`` right, ``+y`` up).

    Raises
    ------
    ValueError
        If ``shape`` does not contain two positive ints, ``pixel_scale`` is not finite
        and positive, ``oversampling < 1``, or ``center_offset`` contains non-finite values.
    """

    shape: tuple[int, int]
    pixel_scale: float
    oversampling: int = 1
    convolve_pixel: bool = False
    center_offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if len(self.shape) != 2:
            raise ValueError(f"PSFGridSpec.shape must be a 2-tuple (ny, nx), got {self.shape!r}.")
        ny, nx = self.shape
        if (
            isinstance(ny, bool | np.bool_)
            or isinstance(nx, bool | np.bool_)
            or not isinstance(ny, int | np.integer)
            or not isinstance(nx, int | np.integer)
            or int(ny) <= 0
            or int(nx) <= 0
        ):
            raise ValueError(f"PSFGridSpec.shape entries must be positive ints, got {self.shape!r}.")
        object.__setattr__(self, "shape", (int(ny), int(nx)))

        ps = float(self.pixel_scale)
        if not math.isfinite(ps) or ps <= 0.0:
            raise ValueError(f"PSFGridSpec.pixel_scale must be finite and positive, got {self.pixel_scale}.")
        object.__setattr__(self, "pixel_scale", ps)

        if (
            isinstance(self.oversampling, bool | np.bool_)
            or not isinstance(self.oversampling, int | np.integer)
            or int(self.oversampling) < 1
        ):
            raise ValueError(f"PSFGridSpec.oversampling must be an int >= 1, got {self.oversampling!r}.")
        object.__setattr__(self, "oversampling", int(self.oversampling))

        if len(self.center_offset) != 2:
            raise ValueError("PSFGridSpec.center_offset must be a 2-tuple (dx, dy) in arcseconds.")
        dx, dy = float(self.center_offset[0]), float(self.center_offset[1])
        if not (math.isfinite(dx) and math.isfinite(dy)):
            raise ValueError("PSFGridSpec.center_offset values must be finite.")
        object.__setattr__(self, "center_offset", (dx, dy))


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
        """Return PSF adaptive second moments ``(ixx, iyy, ixy)`` [arcsec^2].

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        ixx, iyy, ixy : tuple of (float, float, float)
            PSF adaptive second moments in arcsec^2.
        """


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

    def _sigma(self, obs_idx: int) -> float:
        """Return Gaussian PSF standard deviation ``sigma`` [arcsec] for visit ``obs_idx``.

        Parameters
        ----------
        obs_idx : int
            Visit row index into ``self._obstable``.

        Returns
        -------
        float
            Gaussian PSF width ``sigma`` in arcseconds.
        """
        if isinstance(obs_idx, bool | np.bool_) or not isinstance(obs_idx, int | np.integer):
            raise TypeError(f"obs_idx must be an integer, got {type(obs_idx).__name__}.")
        idx_arr = np.array([int(obs_idx)], dtype=np.int64)
        return float(compute_psf_sigma(self._obstable, idx_arr)[0])

    def fwhm(self, obs_idx: int) -> float:
        """Return Gaussian PSF FWHM ``2 * sqrt(2 * ln 2) * sigma`` [arcsec].

        Parameters
        ----------
        obs_idx : int
            Visit row index into the survey's ``ObsTable``.

        Returns
        -------
        float
            PSF full width at half maximum in arcseconds.
        """
        return self._sigma(obs_idx) / FWHM_TO_SIGMA

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Return circular Gaussian second moments ``(sigma^2, sigma^2, 0.0)`` [arcsec^2].

        Parameters
        ----------
        obs_idx : int
            Visit row index into the survey's ``ObsTable``.

        Returns
        -------
        ixx, iyy, ixy : tuple of (float, float, float)
            Circular Gaussian second moments in arcsec^2.
        """
        sigma = self._sigma(obs_idx)
        var = sigma * sigma
        return (var, var, 0.0)

    def effective_area(self, obs_idx: int) -> float:
        """Return Gaussian PSF effective area ``A_PSF = 4 * pi * (sigma / s_pix)^2`` [pixel^2].

        Parameters
        ----------
        obs_idx : int
            Visit row index into the survey's ``ObsTable``.

        Returns
        -------
        float
            Effective PSF area in native pixel^2.

        Raises
        ------
        ValueError
            If ``obs_idx`` is invalid or neither ``psf_footprint`` nor valid positive
            ``pixel_scale`` is present in ``ObsTable``.
        """
        sigma = self._sigma(obs_idx)
        idx_arr = np.array([obs_idx], dtype=np.int64)
        if "psf_footprint" in self._obstable:
            return float(self._obstable.get_value_per_row("psf_footprint", indices=idx_arr)[0])
        if "pixel_scale" not in self._obstable:
            raise ValueError(
                "ObsTable is missing 'pixel_scale' needed to compute GaussianPSFModel.effective_area."
            )
        scale = float(self._obstable.get_value_per_row("pixel_scale", indices=idx_arr)[0])
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"ObsTable 'pixel_scale' must be finite and positive, got {scale}.")
        return 4.0 * math.pi * (sigma / scale) ** 2

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> NDArray[np.float64]:
        """Render a normalized 2D circular Gaussian PSF on ``grid_spec``.

        Parameters
        ----------
        obs_idx : int
            Visit row index into the survey's ``ObsTable``.
        grid_spec : PSFGridSpec
            Grid dimensions, native pixel scale [arcsec / px], oversampling factor,
            pixel-boxcar convolution flag, and center offset [arcsec].

        Returns
        -------
        numpy.ndarray of float64
            Unit-sum 2D PSF array of shape ``grid_spec.shape``.

        Raises
        ------
        ValueError
            If the rendered grid contains zero total PSF weight (e.g., center offset
            far outside the grid).
        """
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
"""Internal sentinel distinguishing an unwritten product from an explicitly written ``None``."""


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


def _cast_series_to_dtype(values: pd.Series, dtype: Any) -> pd.Series:
    """Cast a pandas Series to a normalized nullable output dtype cleanly."""
    return coerce_column_to_dtype(values, dtype)


def _match_detection_rows(det_df: pd.DataFrame, column: str, value: Any) -> list[int]:
    """Return positional row offsets in ``det_df`` where ``det_df[column] == value``.

    Parameters
    ----------
    det_df : pandas.DataFrame
        Detection DataFrame (indexed positionally after ``reset_index(drop=True)``).
    column : str
        Column name to inspect.
    value : Any
        Target scalar value to match (non-null).

    Returns
    -------
    list of int
        Positional offsets ``0..len(det_df)-1`` matching ``value``.
    """
    if column not in det_df.columns or len(det_df) == 0:
        return []
    col_vals = det_df[column].tolist()
    matches: list[int] = []
    for pos, item in enumerate(col_vals):
        if item is None or item is pd.NA:
            continue
        if isinstance(item, float | np.floating) and math.isnan(float(item)):
            continue
        if item == value:
            matches.append(pos)
    return matches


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
        Defaults to all standard products in ``STANDARD_PRODUCTS``.
    psf : PSFModel, optional
        Initial scene PSF model (defaults to ``GaussianPSFModel(survey_info.obstable)``).
    stage_dir : pathlib.Path, optional
        Auxiliary per-survey directory for stage-owned region files (``None`` when
        returning in-memory frames).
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
    ) -> None:
        self._survey_info: SurveyInfo = survey_info
        self._sampler: KeyedSampler = sampler
        self._stamp_size: int = int(stamp_size)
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
        """Return the active visit context, or ``None`` inside per-scene stages.

        Returns
        -------
        VisitContext or None
            Active visit metadata and shared tabular error scale, or ``None``.
        """
        return self._visit

    @property
    def survey_info(self) -> SurveyInfo:
        """Return the active survey's ``SurveyInfo``.

        Returns
        -------
        SurveyInfo
            Survey metadata, observation table, passbands, and noise model.
        """
        return self._survey_info

    @property
    def sampler(self) -> KeyedSampler:
        """Return the survey's stateless keyed sampler.

        Returns
        -------
        KeyedSampler
            Execution-independent keyed random sampler.
        """
        return self._sampler

    @property
    def stamp_size(self) -> int:
        """Return the emulator's square cutout width in pixels [px].

        Returns
        -------
        int
            Square cutout width in pixels.
        """
        return self._stamp_size

    @property
    def scene(self) -> SceneContext:
        """Return diagnostic identifiers for the active scene and region.

        Returns
        -------
        SceneContext
            Scene and region identifiers (diagnostic only; never key a random draw).
        """
        return self._scene

    @property
    def stage_dir(self) -> Path | None:
        """Return the survey-scoped auxiliary directory for stage files, or ``None``.

        Returns
        -------
        pathlib.Path or None
            Auxiliary directory path when writing files, else ``None``.
        """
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
        """Push an active stage permission frame onto the workspace stack and restore on exit.

        Parameters
        ----------
        stage_index : int
            0-based index of ``stage`` in ``PipelineEmulator.stages``.
        stage : Stage
            Executing stage instance.
        reads : frozenset of str
            Declared readable product names for ``stage``.
        writes : frozenset of str
            Declared writable product names for ``stage``.
        nested_specs : mapping of str to ColumnSpec
            Stage-declared ``row_kind='nested'`` column specs keyed by table name.

        Yields
        ------
        None
        """
        saved_visit = self._visit
        frame = _ActiveFrame(
            stage_index=stage_index,
            stage=stage,
            reads=reads,
            writes=writes,
            nested_specs=nested_specs,
            saved_visit=saved_visit,
        )
        self._stage_stack.append(frame)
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
            stage_index=stage_index,
            stage=stage,
            reads=reads,
            writes=writes,
            nested_specs=nested_specs,
            scope=scope,
        )

    def _clear_visit_on_demand(self) -> None:
        """Unregister all ``scope='visit'`` on-demand producers at the end of a visit-loop block."""
        to_remove = [name for name, entry in self._on_demand_producers.items() if entry.scope == "visit"]
        for name in to_remove:
            del self._on_demand_producers[name]

    def _clear_visit_products(self) -> None:
        """Reset every ``visit``-lifetime product back to ``_UNSET``."""
        to_clear = [name for name in self._products if self._product_lifetimes.get(name) == "visit"]
        for name in to_clear:
            del self._products[name]

    def _get_internal(self, name: str) -> Any:
        """Read a workspace product directly for framework orchestration (``None`` if unset)."""
        val = self._products.get(name, _UNSET)
        return None if val is _UNSET else val

    def _append_visit_history(self, visit: VisitContext) -> tuple[int, int]:
        """Archive the current visit's surviving detections and forced rows into ``SceneHistory``."""
        detections = self._get_internal("detections")
        forced = self._get_internal("forced")
        objects = self._get_internal("objects")
        return self._history._append_visit(
            visit,
            detections,
            forced,
            objects,
            scene_id=self._scene.scene_id,
        )

    def _resolve_visit_detection_payloads(
        self,
        obs_idx: int,
        det_df: pd.DataFrame | None,
        det_start_idx: int,
    ) -> None:
        """Resolve pending ``DetectionRowRef`` payloads for ``obs_idx`` against surviving detections.

        Parameters
        ----------
        obs_idx : int
            Completed visit index.
        det_df : pandas.DataFrame or None
            Surviving post-vetting, post-association detection rows for ``obs_idx``.
        det_start_idx : int
            Starting ``history_det_idx`` assigned when ``det_df`` was archived into history.

        Raises
        ------
        WorkspaceAccessError
            If a ``DetectionRowRef`` matches more than one surviving detection row.
        """
        if not self._pending_detection_payloads:
            return
        remaining: list[_PendingPayload] = []
        det_reset = det_df.reset_index(drop=True) if det_df is not None else None
        for pending in self._pending_detection_payloads:
            ref = pending.row_ref
            assert isinstance(ref, DetectionRowRef)
            if not pending.registered_during_visit or ref.obs_idx != obs_idx:
                remaining.append(pending)
                continue
            if det_reset is None or len(det_reset) == 0:
                continue
            matches = _match_detection_rows(det_reset, ref.column, ref.value)
            if len(matches) == 0:
                continue
            if len(matches) > 1:
                raise WorkspaceAccessError(
                    f"DetectionRowRef(obs_idx={ref.obs_idx}, column={ref.column!r}, value={ref.value!r}) "
                    f"matched multiple ({len(matches)}) surviving detections."
                )
            pending.resolved_history_det_idx = det_start_idx + matches[0]
            self._resolved_scene_payloads.append(pending)
        self._pending_detection_payloads = remaining

    def _finalize_scene_payloads(self) -> list[_PendingPayload]:
        """Resolve any remaining scene-level ``DetectionRowRef`` payloads against ``SceneHistory``.

        Returns
        -------
        list of _PendingPayload
            All surviving scene deferred payloads sorted by registration sequence.

        Raises
        ------
        WorkspaceAccessError
            If a deferred ``DetectionRowRef`` matches multiple archived detections in its visit.
        """
        if self._pending_detection_payloads:
            hist_det = self._history.detections
            for pending in self._pending_detection_payloads:
                ref = pending.row_ref
                assert isinstance(ref, DetectionRowRef)
                if len(hist_det) == 0 or "obs_idx" not in hist_det.columns:
                    continue
                visit_mask = hist_det["obs_idx"] == ref.obs_idx
                visit_rows = hist_det.loc[visit_mask]
                if len(visit_rows) == 0:
                    continue
                matches = _match_detection_rows(visit_rows, ref.column, ref.value)
                if len(matches) == 0:
                    continue
                if len(matches) > 1:
                    raise WorkspaceAccessError(
                        f"DetectionRowRef(obs_idx={ref.obs_idx}, column={ref.column!r}, "
                        f"value={ref.value!r}) matched multiple ({len(matches)}) archived detections."
                    )
                pending.resolved_history_det_idx = int(visit_rows.index[matches[0]])
                self._resolved_scene_payloads.append(pending)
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

        Raises
        ------
        WorkspaceAccessError
            If no stage is active, ``name`` is not in the active stage's ``reads``,
            a re-entrant ``on_demand`` cycle occurs, an ``on_demand`` producer finishes
            without writing ``name``, or a non-on-demand ``visit``-lifetime product was
            never written in the current visit.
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
            return _deep_copy_dataframe(val)
        return val

    def __setitem__(self, name: str, value: Any) -> None:
        """Write a declared workspace product.

        Parameters
        ----------
        name : str
            Product name declared in the active stage's ``writes``.
        value : Any
            Product value (may be ``None``).

        Raises
        ------
        WorkspaceAccessError
            If no stage is active, ``name`` is a read-only framework product, or ``name``
            is not in the active stage's ``writes``.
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
            Arbitrary stage-defined auxiliary payload (e.g., quantized cutout arrays).

        Raises
        ------
        WorkspaceAccessError
            If no stage is active.
        ValueError
            If ``stage_key`` is empty/whitespace.
        TypeError
            If ``row_ref`` is neither ``DetectionRowRef`` nor ``ObjectRowRef``.
        """
        frame = self._current_frame()
        _validate_nonempty_name(stage_key, label="stage_key")
        if not isinstance(row_ref, DetectionRowRef | ObjectRowRef):
            raise TypeError(f"row_ref must be DetectionRowRef or ObjectRowRef, got {type(row_ref).__name__}.")
        registered_in_visit = (self._visit is not None) or (getattr(frame.stage, "scope", None) == "visit")
        pending = _PendingPayload(
            stage_index=frame.stage_index,
            stage_key=stage_key,
            row_ref=row_ref,
            payload=payload,
            registration_seq=self._payload_seq,
            registered_during_visit=registered_in_visit,
        )
        self._payload_seq += 1
        if isinstance(row_ref, DetectionRowRef):
            self._pending_detection_payloads.append(pending)
        else:
            self._resolved_scene_payloads.append(pending)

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
            Rows to append. Must contain ``"local_object_id"`` and only columns declared
            in ``ColumnSpec.subcolumns``; omitted declared subcolumns are filled with
            missing values cast to their normalized nullable dtype.

        Raises
        ------
        WorkspaceAccessError
            If no stage is active, ``table_name`` is not declared by the active stage,
            ``"local_object_id"`` is missing/null/non-integer, or undeclared columns appear.
        TypeError
            If ``rows`` is neither a ``DataFrame`` nor a sequence of mappings.
        """
        frame = self._current_frame()
        spec = frame.nested_specs.get(table_name)
        if spec is None or spec.subcolumns is None:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to append rows to undeclared "
                f"nested table {table_name!r}."
            )

        declared_map = spec.subcolumns_dict()

        if isinstance(rows, pd.DataFrame):
            if len(rows) == 0:
                return
            df = _deep_copy_dataframe(rows.reset_index(drop=True))
            if "local_object_id" not in df.columns:
                raise WorkspaceAccessError(
                    f"Rows passed to add_nested_rows({table_name!r}) must contain 'local_object_id'."
                )
            extra_cols = [c for c in df.columns if c != "local_object_id" and c not in declared_map]
            if extra_cols:
                raise WorkspaceAccessError(
                    f"Undeclared subcolumns {extra_cols} passed to add_nested_rows({table_name!r})."
                )
            oid_series = df["local_object_id"]
            if bool(oid_series.isna().any()):
                raise WorkspaceAccessError(f"Null 'local_object_id' in add_nested_rows({table_name!r}).")
            if pd.api.types.is_bool_dtype(oid_series.dtype) or not pd.api.types.is_integer_dtype(
                oid_series.dtype
            ):
                parsed_oids: list[int] = []
                for item in oid_series.tolist():
                    if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
                        raise WorkspaceAccessError(
                            f"Non-integer 'local_object_id' value {item!r} "
                            f"in add_nested_rows({table_name!r})."
                        )
                    parsed_oids.append(int(item))
                out_cols: dict[str, pd.Series] = {"local_object_id": pd.Series(parsed_oids, dtype=np.int64)}
            else:
                out_cols = {"local_object_id": pd.Series(oid_series.to_numpy(dtype=np.int64), dtype=np.int64)}

            n_rows = len(df)
            for sub_name, sub_dtype in spec.subcolumns:
                if sub_name in df.columns:
                    out_cols[sub_name] = coerce_column_to_dtype(df[sub_name], sub_dtype)
                else:
                    out_cols[sub_name] = coerce_column_to_dtype([None] * n_rows, sub_dtype)
            self._nested_rows.setdefault(table_name, []).append(pd.DataFrame(out_cols))
            return

        if isinstance(rows, Sequence) and not isinstance(rows, str | bytes | bytearray):
            if len(rows) == 0:
                return
            rows_list: list[Mapping[str, Any]] = []
            for idx, item in enumerate(rows):
                if not isinstance(item, Mapping):
                    raise TypeError(
                        f"add_nested_rows row {idx} must be a mapping, got {type(item).__name__}."
                    )
                if "local_object_id" not in item:
                    raise WorkspaceAccessError(
                        f"Rows passed to add_nested_rows({table_name!r}) must contain 'local_object_id'."
                    )
                extra_row_cols = [c for c in item if c != "local_object_id" and c not in declared_map]
                if extra_row_cols:
                    raise WorkspaceAccessError(
                        f"Undeclared subcolumns {extra_row_cols} passed to add_nested_rows({table_name!r})."
                    )
                rows_list.append(item)

            parsed_map_oids: list[int] = []
            for item in rows_list:
                raw_oid = item["local_object_id"]
                if _is_missing_scalar(raw_oid):
                    raise WorkspaceAccessError(f"Null 'local_object_id' in add_nested_rows({table_name!r}).")
                if isinstance(raw_oid, bool | np.bool_) or not isinstance(raw_oid, int | np.integer):
                    raise WorkspaceAccessError(
                        f"Non-integer 'local_object_id' value {raw_oid!r} in add_nested_rows({table_name!r})."
                    )
                parsed_map_oids.append(int(raw_oid))

            map_out_cols: dict[str, pd.Series] = {
                "local_object_id": pd.Series(parsed_map_oids, dtype=np.int64)
            }
            for sub_name, sub_dtype in spec.subcolumns:
                raw_vals = [copy.deepcopy(r.get(sub_name, None)) for r in rows_list]
                map_out_cols[sub_name] = coerce_column_to_dtype(raw_vals, sub_dtype)
            self._nested_rows.setdefault(table_name, []).append(pd.DataFrame(map_out_cols))
            return

        raise TypeError(f"rows must be a DataFrame or sequence of mappings, got {type(rows).__name__}.")
