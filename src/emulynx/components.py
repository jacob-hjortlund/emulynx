"""Per-survey component table construction, params projection, and group-invariant checks."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

__all__ = [
    "DEFAULT_CLASS_LABEL",
    "ClassRound",
    "ComponentTable",
    "SimulationRounds",
    "build_component_table",
    "extract_params_columns",
    "format_grouped_id",
    "format_singleton_group_id",
    "resolve_param_patterns",
    "simulation_rounds_to_class_rounds",
    "validate_group_invariant_params",
]

DEFAULT_CLASS_LABEL: str = "default"
"""Default class label used when single-class non-mapping results are passed to ``emulate_products``."""

_COMPONENT_COLUMNS: tuple[str, ...] = (
    "truth_id",
    "class_label",
    "part",
    "row",
    "group_id",
    "ra",
    "dec",
)

_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "truth_id",
    "class_label",
    "group_id",
    "ra",
    "dec",
    "obs_idx",
    "mjd",
    "filter",
    "flux_perfect",
)

_REQUIRED_OUTER_COLUMNS: frozenset[str] = frozenset({"id", "ra", "dec", "lightcurve"})
_REQUIRED_LC_COLUMNS: frozenset[str] = frozenset({"mjd", "filter", "flux_perfect", "survey_idx", "obs_idx"})

_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1


@dataclass(frozen=True)
class ClassRound:
    """One independent simulation round for a single class.

    Parameters
    ----------
    parts : sequence of pandas.DataFrame
        Ordered input frames (typically ``nested_pandas.NestedFrame``) belonging to
        this single simulation round. Equal ``group_col`` values across parts within
        one ``ClassRound`` refer to the same physical system. Separate ``ClassRound``
        instances receive distinct ``round_idx`` values so restarting ``system_id``
        values never collide.

    Raises
    ------
    TypeError
        If ``parts`` is a single ``DataFrame``, is not a sequence, or contains any
        non-``DataFrame`` entry.
    ValueError
        If ``parts`` is empty.
    """

    parts: tuple[pd.DataFrame, ...]

    def __post_init__(self) -> None:
        if isinstance(self.parts, pd.DataFrame) or not isinstance(self.parts, Sequence):
            raise TypeError("ClassRound.parts must be a non-empty sequence of DataFrames.")
        parts_tuple = tuple(self.parts)
        if len(parts_tuple) == 0:
            raise ValueError("ClassRound.parts must be non-empty.")
        for idx, frame in enumerate(parts_tuple):
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"ClassRound.parts[{idx}] must be a DataFrame, got {type(frame).__name__}.")
        object.__setattr__(self, "parts", parts_tuple)


@dataclass(frozen=True, init=False)
class SimulationRounds:
    """Explicit sequence of independent simulation rounds for one class.

    Each entry in ``rounds`` represents one independent ``simulate_lightcurves``
    run (receiving its own ``round_idx`` during component ingestion so restarting
    ``group_col`` values never collide across rounds).

    Parameters
    ----------
    rounds : sequence of pandas.DataFrame or ClassRound
        Non-empty ordered sequence of per-round inputs. A bare ``DataFrame`` entry
        represents a single-part round; a ``ClassRound`` represents a multi-part
        in-memory round.

    Raises
    ------
    TypeError
        If ``rounds`` is a single ``DataFrame``, ``ClassRound``, ``str``, ``bytes``,
        ``Path``, not a sequence, or contains an unsupported entry type (including a
        bare nested sequence of ``DataFrame``s).
    NotImplementedError
        If any round entry is a ``pathlib.Path``, ``str``, or sequence of paths
        (Parquet file ingestion is not yet supported).
    ValueError
        If ``rounds`` is empty.
    """

    rounds: tuple[pd.DataFrame | ClassRound, ...]

    def __init__(self, rounds: Sequence[pd.DataFrame | ClassRound]) -> None:
        if isinstance(
            rounds, pd.DataFrame | ClassRound | str | bytes | bytearray | os.PathLike
        ) or not isinstance(rounds, Sequence):
            raise TypeError(
                "SimulationRounds.rounds must be a non-empty sequence of DataFrame or ClassRound entries."
            )
        rounds_tuple = tuple(rounds)
        if len(rounds_tuple) == 0:
            raise ValueError("SimulationRounds.rounds must be non-empty.")

        validated: list[pd.DataFrame | ClassRound] = []
        for idx, entry in enumerate(rounds_tuple):
            if isinstance(entry, pd.DataFrame | ClassRound):
                validated.append(entry)
                continue
            if isinstance(entry, os.PathLike | str):
                raise NotImplementedError(
                    "Parquet path inputs in SimulationRounds are not yet supported; "
                    "pass in-memory DataFrames or ClassRound instances."
                )
            if isinstance(entry, Sequence) and not isinstance(entry, bytes | bytearray):
                entry_items = tuple(entry)
                if len(entry_items) > 0 and all(isinstance(item, os.PathLike | str) for item in entry_items):
                    raise NotImplementedError(
                        "Parquet path inputs in SimulationRounds are not yet supported; "
                        "pass in-memory DataFrames or ClassRound instances."
                    )
                if len(entry_items) > 0 and all(isinstance(item, pd.DataFrame) for item in entry_items):
                    raise TypeError(
                        f"Ambiguous sequence of DataFrames at SimulationRounds.rounds[{idx}]: "
                        "wrap multi-part in-memory DataFrames for one round in "
                        "ClassRound((part0, part1, ...))."
                    )
            raise TypeError(
                f"SimulationRounds.rounds[{idx}] must be a DataFrame or ClassRound, "
                f"got {type(entry).__name__}."
            )
        object.__setattr__(self, "rounds", tuple(validated))


def simulation_rounds_to_class_rounds(sim_rounds: SimulationRounds) -> tuple[ClassRound, ...]:
    """Convert an in-memory ``SimulationRounds`` instance to a tuple of ``ClassRound`` objects.

    Parameters
    ----------
    sim_rounds : SimulationRounds
        Validated in-memory sequence of independent simulation rounds.

    Returns
    -------
    tuple of ClassRound
        Normalized per-round ``ClassRound`` sequence suitable for
        :func:`build_component_table`.

    Raises
    ------
    TypeError
        If ``sim_rounds`` is not a ``SimulationRounds`` instance.
    """
    if not isinstance(sim_rounds, SimulationRounds):
        raise TypeError(f"Expected SimulationRounds, got {type(sim_rounds).__name__}.")
    return tuple(
        entry if isinstance(entry, ClassRound) else ClassRound((entry,)) for entry in sim_rounds.rounds
    )


def _empty_components_frame() -> pd.DataFrame:
    """Return an empty components DataFrame with canonical schema and dtypes.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame containing the canonical component columns with exact
        ``int64``, ``StringDtype``, and ``float64`` dtypes.
    """
    return pd.DataFrame(
        {
            "truth_id": pd.Series([], dtype=np.int64),
            "class_label": pd.Series([], dtype=pd.StringDtype()),
            "part": pd.Series([], dtype=np.int64),
            "row": pd.Series([], dtype=np.int64),
            "group_id": pd.Series([], dtype=pd.StringDtype()),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
        }
    )


def _empty_observations_frame() -> pd.DataFrame:
    """Return an empty observations DataFrame with canonical schema and dtypes.

    Returns
    -------
    pandas.DataFrame
        Zero-row DataFrame containing the canonical observation columns with exact
        ``int64``, ``StringDtype``, and ``float64`` dtypes.
    """
    return pd.DataFrame(
        {
            "truth_id": pd.Series([], dtype=np.int64),
            "class_label": pd.Series([], dtype=pd.StringDtype()),
            "group_id": pd.Series([], dtype=pd.StringDtype()),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "obs_idx": pd.Series([], dtype=np.int64),
            "mjd": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=pd.StringDtype()),
            "flux_perfect": pd.Series([], dtype=np.float64),
        }
    )


@dataclass(frozen=True)
class ComponentTable:
    """Validated per-survey component table and projected parameters.

    Attributes
    ----------
    survey_idx : int
        Index of the target survey in the shared ``survey_info`` sequence.
    components : pandas.DataFrame
        One row per active component sorted by ``truth_id``, with columns:
        ``truth_id`` (int64), ``class_label`` (string), ``part`` (int64),
        ``row`` (int64), ``group_id`` (string), ``ra`` (float64, deg),
        ``dec`` (float64, deg).
    observations : pandas.DataFrame
        Flattened per-(component, visit) table sorted by ``(truth_id, mjd, obs_idx)``
        with columns: ``truth_id`` (int64), ``class_label`` (string),
        ``group_id`` (string), ``ra`` (float64, deg), ``dec`` (float64, deg),
        ``obs_idx`` (int64), ``mjd`` (float64, days), ``filter`` (string),
        ``flux_perfect`` (float64, nJy, >= 0.0).
    params : dict of str to pandas.DataFrame
        Per-class projected parameter DataFrames for each active class present in
        ``components``, indexed by ``truth_id`` (int64).
    """

    survey_idx: int
    components: pd.DataFrame
    observations: pd.DataFrame
    params: dict[str, pd.DataFrame]

    def __len__(self) -> int:
        """Return the number of active components.

        Returns
        -------
        int
            Number of rows in ``self.components``.
        """
        return len(self.components)

    def select(self, truth_ids: Sequence[int] | NDArray[np.integer[Any]]) -> ComponentTable:
        """Return a sub-table containing only the requested ``truth_id`` values.

        Mutable ``object``-dtype parameter entries are deep-copied so mutating the
        returned sub-table never affects the parent ``ComponentTable``.

        Parameters
        ----------
        truth_ids : sequence of int or numpy.ndarray of int
            Requested component ``truth_id`` values. Duplicate entries are deduplicated
            and rows are returned in canonical ascending ``truth_id`` order.

        Returns
        -------
        ComponentTable
            Sub-table restricted to the requested ``truth_id`` values.

        Raises
        ------
        KeyError
            If any requested ``truth_id`` is not present in this table.
        TypeError
            If ``truth_ids`` contains booleans or non-integer values.
        OverflowError
            If any requested ID falls outside signed ``int64`` range.
        ValueError
            If ``truth_ids`` is not 1D.
        """
        ids_arr = _validate_int_sequence(truth_ids, name="truth_ids")
        if ids_arr.size == 0:
            return ComponentTable(
                survey_idx=self.survey_idx,
                components=_empty_components_frame(),
                observations=_empty_observations_frame(),
                params={},
            )

        unique_ids = np.unique(ids_arr)
        existing_ids = self.components["truth_id"].to_numpy(dtype=np.int64)
        if existing_ids.size == 0:
            raise KeyError(
                f"Cannot select truth_id values {unique_ids.tolist()} from an empty ComponentTable."
            )
        positions = np.searchsorted(existing_ids, unique_ids)
        missing_mask = (positions >= existing_ids.size) | (
            existing_ids[np.minimum(positions, existing_ids.size - 1)] != unique_ids
        )
        if bool(np.any(missing_mask)):
            missing = unique_ids[missing_mask].tolist()
            raise KeyError(f"Unknown truth_id values requested in select(): {missing}.")

        sub_components = self.components.iloc[positions].reset_index(drop=True)
        obs_mask = np.isin(self.observations["truth_id"].to_numpy(dtype=np.int64), unique_ids)
        sub_observations = self.observations.loc[obs_mask].reset_index(drop=True)

        sub_params: dict[str, pd.DataFrame] = {}
        for class_label in sub_components["class_label"].unique().tolist():
            cls_ids = sub_components.loc[sub_components["class_label"] == class_label, "truth_id"].to_numpy(
                dtype=np.int64
            )
            if class_label in self.params:
                sub_params[class_label] = _deepcopy_params_df(self.params[class_label].loc[cls_ids])
            else:
                sub_params[class_label] = pd.DataFrame(index=pd.Index(cls_ids, name="truth_id"))

        return ComponentTable(
            survey_idx=self.survey_idx,
            components=sub_components,
            observations=sub_observations,
            params=sub_params,
        )


def _escape_class_label(class_label: str) -> str:
    """Validate and escape ``\\`` and ``:`` inside ``class_label`` for collision-free IDs.

    Parameters
    ----------
    class_label : str
        Non-empty input class label string.

    Returns
    -------
    str
        Escaped class label safe to embed before ``:`` delimiters.

    Raises
    ------
    ValueError
        If ``class_label`` is not a non-empty string.
    """
    if not isinstance(class_label, str) or not class_label:
        raise ValueError("class_label must be a non-empty string.")
    return class_label.replace("\\", "\\\\").replace(":", "\\:")


def _validate_nonneg_int(val: Any, *, name: str) -> int:
    """Validate a Python or NumPy non-negative integer (rejecting booleans).

    Parameters
    ----------
    val : Any
        Candidate integer value to validate.
    name : str
        Parameter name included in validation error messages.

    Returns
    -------
    int
        Validated non-negative Python ``int``.

    Raises
    ------
    ValueError
        If ``val`` is a boolean, not an integer, or negative.
    """
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}.")
    ival = int(val)
    if ival < 0:
        raise ValueError(f"{name} must be non-negative, got {ival}.")
    return ival


def _classify_group_val(raw_group_val: Any) -> tuple[str, str]:
    """Validate a raw ``group_col`` scalar and return its logical kind and string form.

    Parameters
    ----------
    raw_group_val : Any
        Scalar grouping identifier extracted from ``params[group_col]`` (Python/NumPy
        integer, non-empty string, or valid PyArrow scalar).

    Returns
    -------
    kind : {'int', 'str'}
        Logical scalar kind used to enforce homogeneity across rows and parts.
    formatted_str : str
        Canonical string representation of ``raw_group_val``.

    Raises
    ------
    ValueError
        If ``raw_group_val`` is null/NA, a boolean, an empty string, a float, or a
        non-scalar container.
    """
    if raw_group_val is None or raw_group_val is pd.NA:
        raise ValueError("group_col value cannot be null/NA.")
    if isinstance(raw_group_val, bool | np.bool_):
        raise ValueError("group_col value cannot be a boolean.")
    if isinstance(raw_group_val, int | np.integer):
        return "int", str(int(raw_group_val))
    if isinstance(raw_group_val, str):
        if raw_group_val == "":
            raise ValueError("group_col string value cannot be empty.")
        return "str", raw_group_val
    if isinstance(raw_group_val, pa.Scalar):
        if not raw_group_val.is_valid:
            raise ValueError("group_col value cannot be null/NA.")
        return _classify_group_val(raw_group_val.as_py())
    raise ValueError(
        f"group_col value must be a non-null integer or non-empty string, got {type(raw_group_val).__name__}."
    )


def format_grouped_id(class_label: str, round_idx: int, raw_group_val: Any) -> str:
    """Format a collision-free ``group_id`` namespaced by ``(class_label, round_idx)``.

    Parameters
    ----------
    class_label : str
        Non-empty input class label.
    round_idx : int
        Non-negative simulation round index.
    raw_group_val : int or str
        Non-null grouping identifier from ``params[group_col]``.

    Returns
    -------
    str
        Opaque collision-free ``group_id`` string (e.g. ``"glSNIa:r0:42"``).

    Raises
    ------
    ValueError
        If ``class_label`` is empty, ``round_idx`` is not a non-negative integer, or
        ``raw_group_val`` is null, boolean, empty string, float, or non-scalar.
    """
    escaped = _escape_class_label(class_label)
    r_idx = _validate_nonneg_int(round_idx, name="round_idx")
    _, raw_str = _classify_group_val(raw_group_val)
    return f"{escaped}:r{r_idx}:{raw_str}"


def format_singleton_group_id(class_label: str, round_idx: int, ordinal: int) -> str:
    """Format a collision-free, storage-independent singleton ``group_id``.

    Parameters
    ----------
    class_label : str
        Non-empty input class label.
    round_idx : int
        Non-negative simulation round index.
    ordinal : int
        0-based active component ordinal within ``(class_label, round_idx)`` in
        canonical ``(part, row)`` order.

    Returns
    -------
    str
        Opaque collision-free singleton ``group_id`` string (e.g. ``"SNIa:s0:7"``).

    Raises
    ------
    ValueError
        If ``class_label`` is empty or ``round_idx`` / ``ordinal`` is not a
        non-negative integer.
    """
    escaped = _escape_class_label(class_label)
    r_idx = _validate_nonneg_int(round_idx, name="round_idx")
    ord_idx = _validate_nonneg_int(ordinal, name="ordinal")
    return f"{escaped}:s{r_idx}:{ord_idx}"


def _parse_param_pattern(pattern: str, *, class_label: str) -> tuple[bool, str]:
    """Validate a parameter pattern and return ``(is_wildcard, target)``.

    Parameters
    ----------
    pattern : str
        Exact ``'<node>.<param>'`` or wildcard ``'<node>.*'`` pattern string.
    class_label : str
        Class label included in validation error messages.

    Returns
    -------
    is_wildcard : bool
        True if ``pattern`` is a ``'<node>.*'`` wildcard, False for an exact field name.
    target : str
        Node prefix ``'<node>'`` for wildcards, or the exact ``'<node>.<param>'`` field
        name otherwise.

    Raises
    ------
    ValueError
        If ``pattern`` is empty, lacks ``'.'``, has an empty node or parameter segment,
        or uses an unsupported wildcard form.
    """
    if not isinstance(pattern, str) or not pattern or "." not in pattern:
        raise ValueError(
            f"Invalid params pattern {pattern!r} for class '{class_label}': "
            "expected '<node>.<param>' or '<node>.*'."
        )
    if "*" in pattern:
        parts = pattern.split(".")
        if len(parts) != 2 or not parts[0] or parts[1] != "*" or "*" in parts[0]:
            raise ValueError(
                f"Invalid wildcard params pattern {pattern!r} for class '{class_label}': "
                "only '<node>.*' wildcards are supported."
            )
        return True, parts[0]
    node, param = pattern.split(".", 1)
    if not node or not param:
        raise ValueError(
            f"Invalid exact params pattern {pattern!r} for class '{class_label}': "
            "both node and parameter names must be non-empty."
        )
    return False, pattern


def resolve_param_patterns(
    available_fields: Sequence[str],
    patterns: Sequence[str],
    *,
    class_label: str,
) -> tuple[str, ...]:
    """Resolve exact ``'<node>.<param>'`` and wildcard ``'<node>.*'`` patterns.

    Parameters
    ----------
    available_fields : sequence of str
        Field names present in the class's ``params`` schema.
    patterns : sequence of str
        Requested exact or ``'<node>.*'`` wildcard patterns.
    class_label : str
        Class label used for error reporting.

    Returns
    -------
    tuple of str
        Deduplicated matched field names in deterministic sorted order.

    Raises
    ------
    ValueError
        If any pattern has invalid syntax, an exact field is absent from
        ``available_fields``, or a wildcard pattern matches zero fields.
    """
    available_set = set(available_fields)
    matched: set[str] = set()
    for pattern in patterns:
        is_wildcard, target = _parse_param_pattern(pattern, class_label=class_label)
        if is_wildcard:
            prefix = f"{target}."
            hits = [name for name in available_fields if name.startswith(prefix)]
            if not hits:
                raise ValueError(
                    f"Wildcard params pattern '{pattern}' matched zero fields for class '{class_label}'."
                )
            matched.update(hits)
        else:
            if target not in available_set:
                raise ValueError(f"Required params field '{target}' not found for class '{class_label}'.")
            matched.add(target)
    return tuple(sorted(matched))


def _is_arrow_struct_series(series: pd.Series) -> bool:
    """Return True if ``series`` is backed by a PyArrow ``StructArray`` or ``ChunkedArray``.

    Parameters
    ----------
    series : pandas.Series
        Candidate ``params`` column Series.

    Returns
    -------
    bool
        True when ``series.dtype`` is a ``pandas.ArrowDtype`` wrapping a PyArrow
        ``StructType``.
    """
    return isinstance(series.dtype, pd.ArrowDtype) and bool(pa.types.is_struct(series.dtype.pyarrow_dtype))


def _deepcopy_params_df(df: pd.DataFrame) -> pd.DataFrame:
    """Copy a parameter DataFrame, deep-copying any ``object``-dtype elements.

    Parameters
    ----------
    df : pandas.DataFrame
        Parameter DataFrame to copy for mutation isolation.

    Returns
    -------
    pandas.DataFrame
        Independent copy of ``df`` whose ``object``-dtype cells share no mutable
        containers with the input.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = pd.Series(
                [copy.deepcopy(v) for v in out[col].tolist()],
                dtype=object,
                index=out.index,
            )
    return out


def _validate_int_sequence(
    values: Sequence[int] | NDArray[np.integer[Any]], *, name: str
) -> NDArray[np.int64]:
    """Convert a 1D integer sequence to ``int64``, rejecting booleans, floats, and overflow.

    Parameters
    ----------
    values : sequence of int or numpy.ndarray of int
        1D integer values (any byte order) lying in ``[-2**63, 2**63 - 1]``.
    name : str
        Parameter name included in validation error messages.

    Returns
    -------
    numpy.ndarray of int64
        1D native-endian signed 64-bit integer array.

    Raises
    ------
    ValueError
        If ``values`` is not 1D.
    TypeError
        If ``values`` contains booleans or non-integer elements.
    OverflowError
        If any integer value falls outside signed ``int64`` range.
    """
    if isinstance(values, list | tuple) and len(values) == 0:
        return np.empty(0, dtype=np.int64)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        raise TypeError(f"{name} must contain integers, got dtype {arr.dtype}.")
    if arr.dtype == object:
        out = np.empty(arr.size, dtype=np.int64)
        for i, item in enumerate(arr.tolist()):
            if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
                raise TypeError(f"{name} must contain integers, got {type(item).__name__}.")
            ival = int(item)
            if ival < _INT64_MIN or ival > _INT64_MAX:
                raise OverflowError(f"{name} value {ival} is outside signed int64 range.")
            out[i] = ival
        return out
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must contain integers, got dtype {arr.dtype}.")
    if (
        arr.dtype.kind == "u"
        and arr.dtype.itemsize >= 8
        and arr.size > 0
        and bool(np.any(arr.astype(np.uint64, copy=False) >= np.uint64(1 << 63)))
    ):
        raise OverflowError(f"{name} contains unsigned integer values outside signed int64 range.")
    return np.asarray(arr, dtype=np.int64)


def _get_param_field_names(
    frame: pd.DataFrame,
    row_indices: NDArray[np.int64] | None = None,
) -> tuple[str, ...]:
    """Discover available parameter field names from Arrow Struct or dict ``params``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input frame containing a PyArrow Struct or dict-Series ``params`` column.
    row_indices : numpy.ndarray of int64, optional
        Positional row indices inspected on the dict-Series fallback path. Ignored for
        PyArrow Struct columns whose schema is column-level.

    Returns
    -------
    tuple of str
        Available parameter field names (struct field order for Arrow; sorted union of
        keys across selected rows for dict Series).

    Raises
    ------
    ValueError
        If ``frame`` lacks a ``'params'`` column or any selected dict-Series row is not
        a mapping.
    """
    if "params" not in frame.columns:
        raise ValueError("Input frame is missing required 'params' column.")
    params_col = frame["params"]
    if _is_arrow_struct_series(params_col):
        struct_type = params_col.dtype.pyarrow_dtype
        return tuple(field.name for field in struct_type)

    # Dict-Series fallback: inspect selected rows positionally.
    selected = params_col.iloc[row_indices] if row_indices is not None else params_col
    keys: set[str] = set()
    for pos, item in enumerate(selected.tolist()):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Expected dict/Mapping entry in 'params' column at selected row {pos}, "
                f"got {type(item).__name__}."
            )
        keys.update(item.keys())
    return tuple(sorted(keys))


def extract_params_columns(
    frame: pd.DataFrame,
    field_names: Sequence[str],
    *,
    row_indices: NDArray[np.int64] | None = None,
) -> dict[str, pd.Series]:
    """Extract requested ``params`` fields without converting full rows to Python dicts.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input frame containing a PyArrow Struct or dict-Series ``params`` column.
    field_names : sequence of str
        Exact ``'<node>.<param>'`` field names to extract.
    row_indices : numpy.ndarray of int64, optional
        Positional row indices to extract. If None, extracts all rows.

    Returns
    -------
    dict of str to pandas.Series
        Mapping from field name to extracted ``Series`` (0-based ``RangeIndex``).

    Raises
    ------
    ValueError
        If ``'params'`` is missing when ``field_names`` is non-empty, if ``row_indices``
        is not 1D or out of bounds ``[0, len(frame))``, if any requested field is absent,
        if any selected row has a null/non-mapping ``params`` entry, or if dict-backed
        values within a field mix incompatible logical types.
    TypeError
        If ``row_indices`` contains booleans or non-integer values.
    OverflowError
        If ``row_indices`` contains integers outside signed ``int64`` range.
    """
    names = list(field_names)
    if not names:
        return {}
    if "params" not in frame.columns:
        raise ValueError("Input frame is missing required 'params' column.")

    params_col = frame["params"]
    idx_arr: NDArray[np.int64] | None = None
    if row_indices is not None:
        idx_arr = _validate_int_sequence(row_indices, name="row_indices")
        n_rows = len(frame)
        if idx_arr.size > 0 and (int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= n_rows):
            raise ValueError(f"row_indices must lie in [0, {n_rows}).")

    if _is_arrow_struct_series(params_col):
        arrow_arr: pa.Array | pa.ChunkedArray = pa.array(params_col)
        struct_type = arrow_arr.type
        available = {field.name for field in struct_type}
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"Requested params fields not found in Arrow struct: {missing}.")

        pa_indices = pa.array(idx_arr, type=pa.int64()) if idx_arr is not None else None
        if arrow_arr.null_count > 0:
            null_mask = pc.is_null(arrow_arr)
            if pa_indices is not None:
                null_mask = pc.take(null_mask, pa_indices)
            if bool(pc.any(null_mask).as_py()):
                raise ValueError("Null entry in 'params' column.")

        result: dict[str, pd.Series] = {}
        for name in names:
            child = pc.struct_field(arrow_arr, name)
            taken = pc.take(child, pa_indices) if pa_indices is not None else child
            result[name] = pd.Series(taken, dtype=pd.ArrowDtype(taken.type))
        return result

    # Dict-Series fallback path (positional indexing).
    selected_rows = params_col.iloc[idx_arr].tolist() if idx_arr is not None else params_col.tolist()
    for pos, item in enumerate(selected_rows):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Expected dict/Mapping entry in 'params' column at selected row {pos}, "
                f"got {type(item).__name__}."
            )
        missing = [name for name in names if name not in item]
        if missing:
            raise ValueError(f"Requested params fields missing at selected row {pos}: {missing}.")

    return {
        name: _build_dict_param_series(
            [row[name] for row in selected_rows],
            context=f"field '{name}'",
        )
        for name in names
    }


def _classify_dict_param_val(val: Any) -> str:
    """Classify a non-null dict parameter value into a logical kind.

    Parameters
    ----------
    val : Any
        Non-null Python or NumPy parameter value.

    Returns
    -------
    {'bool', 'int', 'float', 'str', 'vector', 'other'}
        Logical type tag used to enforce lossless Series construction and cross-part
        compatibility.
    """
    if isinstance(val, bool | np.bool_):
        return "bool"
    if isinstance(val, int | np.integer):
        return "int"
    if isinstance(val, float | np.floating):
        return "float"
    if isinstance(val, str):
        return "str"
    if _is_sequence_param(val):
        return "vector"
    return "other"


def _build_dict_param_series(
    values: Sequence[Any],
    *,
    index: pd.Index | None = None,
    context: str,
) -> pd.Series:
    """Build a lossless, mutation-isolated Series from dict-backed parameter values.

    Preserves exact ``int64`` / arbitrary-precision Python integers alongside missing
    values (avoiding lossy ``float64`` coercion) and deep-copies mutable sequence or
    object entries.

    Parameters
    ----------
    values : sequence of Any
        Extracted Python/NumPy parameter values for one column.
    index : pandas.Index, optional
        Explicit index assigned to the resulting ``Series``.
    context : str
        Human-readable label (e.g. class and field name) used in error messages.

    Returns
    -------
    pandas.Series
        Typed, mutation-isolated pandas ``Series`` preserving the values' logical kind.

    Raises
    ------
    ValueError
        If non-null values mix incompatible logical types (e.g. numeric vs string,
        boolean vs numeric, or vector vs scalar).
    """
    kinds: set[str] = set()
    has_null = False
    for val in values:
        if _is_scalar_na(val):
            has_null = True
        else:
            kinds.add(_classify_dict_param_val(val))

    if not kinds:
        return pd.Series([None] * len(values), dtype=object, index=index)
    if kinds == {"bool"}:
        if has_null:
            return pd.Series(
                [pd.NA if _is_scalar_na(v) else bool(v) for v in values],
                dtype=pd.BooleanDtype(),
                index=index,
            )
        return pd.Series([bool(v) for v in values], dtype=np.bool_, index=index)
    if kinds == {"int"}:
        non_null_ints = [int(v) for v in values if not _is_scalar_na(v)]
        if all(_INT64_MIN <= iv <= _INT64_MAX for iv in non_null_ints):
            if has_null:
                return pd.Series(
                    [pd.NA if _is_scalar_na(v) else int(v) for v in values],
                    dtype=pd.Int64Dtype(),
                    index=index,
                )
            return pd.Series([int(v) for v in values], dtype=np.int64, index=index)
        return pd.Series(
            [None if _is_scalar_na(v) else int(v) for v in values],
            dtype=object,
            index=index,
        )
    if kinds <= {"int", "float"}:
        return pd.Series(
            [np.nan if _is_scalar_na(v) else float(v) for v in values],
            dtype=np.float64,
            index=index,
        )
    if kinds == {"str"}:
        return pd.Series(
            [pd.NA if _is_scalar_na(v) else v for v in values],
            dtype=pd.StringDtype(),
            index=index,
        )
    if kinds in ({"vector"}, {"other"}):
        return pd.Series(
            [None if _is_scalar_na(v) else copy.deepcopy(v) for v in values],
            dtype=object,
            index=index,
        )
    raise ValueError(f"Incompatible parameter value types ({sorted(kinds)}) for {context}.")


def _is_scalar_na(val: Any) -> bool:
    """Return True if scalar ``val`` is ``None``, ``pd.NA``, or float ``NaN``.

    Parameters
    ----------
    val : Any
        Candidate scalar or container value. Non-scalar containers always return False.

    Returns
    -------
    bool
        True if ``val`` represents a missing scalar value.
    """
    if val is None or val is pd.NA:
        return True
    if isinstance(val, float | np.floating):
        return bool(math.isnan(float(val)))
    return False


def _is_sequence_param(val: Any) -> bool:
    """Return True if ``val`` is a vector/list parameter rather than a scalar.

    Parameters
    ----------
    val : Any
        Candidate parameter value.

    Returns
    -------
    bool
        True if ``val`` is a ``list``, ``tuple``, or ``numpy.ndarray``.
    """
    return isinstance(val, list | tuple | np.ndarray)


def _param_values_equal(a: Any, b: Any) -> bool:
    """Compare two extracted parameter values with ``NaN == NaN`` and logical list equality.

    Parameters
    ----------
    a, b : Any
        Extracted parameter scalars, PyArrow scalars, or vector values to compare.

    Returns
    -------
    bool
        True if ``a`` and ``b`` are logically equal (exact integer/float arithmetic,
        ``NA == NA``, ``NaN == NaN``, and elementwise equality across sequences).
    """
    if isinstance(a, pa.Scalar):
        a = a.as_py()
    if isinstance(b, pa.Scalar):
        b = b.as_py()

    a_seq = _is_sequence_param(a)
    b_seq = _is_sequence_param(b)
    if a_seq or b_seq:
        if not (a_seq and b_seq):
            return False
        a_list = a.tolist() if isinstance(a, np.ndarray) else list(a)
        b_list = b.tolist() if isinstance(b, np.ndarray) else list(b)
        if len(a_list) != len(b_list):
            return False
        return all(_param_values_equal(x, y) for x, y in zip(a_list, b_list, strict=True))

    a_na = _is_scalar_na(a)
    b_na = _is_scalar_na(b)
    if a_na or b_na:
        return a_na and b_na

    if isinstance(a, bool | np.bool_) or isinstance(b, bool | np.bool_):
        return isinstance(a, bool | np.bool_) and isinstance(b, bool | np.bool_) and bool(a) == bool(b)
    if isinstance(a, int | float | np.number) and isinstance(b, int | float | np.number):
        a_py: int | float = int(a) if isinstance(a, int | np.integer) else float(a)
        b_py: int | float = int(b) if isinstance(b, int | np.integer) else float(b)
        return bool(a_py == b_py)
    if type(a) is not type(b):
        return False
    return bool(a == b)


def _find_first_group_mismatch(
    series: pd.Series,
    check_pos: NDArray[np.int64],
    ref_pos: NDArray[np.int64],
) -> int | None:
    """Return the first positional row in ``check_pos`` disagreeing with its group reference.

    Uses vectorized PyArrow, NumPy, or pandas masked-array comparisons for scalar
    dtypes (with ``NaN == NaN`` and ``NA == NA`` semantics) and falls back to
    elementwise :func:`_param_values_equal` for nested list or ``object`` columns.

    Parameters
    ----------
    series : pandas.Series
        Parameter column positionally aligned with the class's active components.
    check_pos : numpy.ndarray of int64
        Positional indices of non-reference rows belonging to multi-member groups.
    ref_pos : numpy.ndarray of int64
        Positional indices of each checked row's canonical first group member
        (same length as ``check_pos``).

    Returns
    -------
    int or None
        Positional index of the first mismatching row, or ``None`` if every checked
        row matches its group reference.
    """
    dtype = series.dtype

    # Fast path 1: non-nested PyArrow scalar columns (int/uint/float/bool/string/binary/null).
    if isinstance(dtype, pd.ArrowDtype) and not pa.types.is_nested(dtype.pyarrow_dtype):
        pa_type = dtype.pyarrow_dtype
        if pa.types.is_null(pa_type):
            return None
        pa_arr: pa.Array | pa.ChunkedArray = pa.array(series)
        cur = pc.take(pa_arr, pa.array(check_pos, type=pa.int64()))
        ref = pc.take(pa_arr, pa.array(ref_pos, type=pa.int64()))
        if pa.types.is_floating(pa_type):
            cur_na = pc.is_null(cur, nan_is_null=True).to_numpy(zero_copy_only=False).astype(np.bool_)
            ref_na = pc.is_null(ref, nan_is_null=True).to_numpy(zero_copy_only=False).astype(np.bool_)
        else:
            cur_na = pc.is_null(cur).to_numpy(zero_copy_only=False).astype(np.bool_)
            ref_na = pc.is_null(ref).to_numpy(zero_copy_only=False).astype(np.bool_)
        eq = pc.fill_null(pc.equal(cur, ref), False).to_numpy(zero_copy_only=False).astype(np.bool_)
        mismatch = (cur_na != ref_na) | (~cur_na & ~eq)
        if bool(np.any(mismatch)):
            return int(check_pos[int(np.flatnonzero(mismatch)[0])])
        return None

    # Fast path 2: standard NumPy scalar numeric/bool arrays.
    if isinstance(dtype, np.dtype) and dtype.kind in ("b", "i", "u", "f"):
        arr = series.to_numpy()
        cur_np = arr[check_pos]
        ref_np = arr[ref_pos]
        if dtype.kind == "f":
            cur_na = np.isnan(cur_np)
            ref_na = np.isnan(ref_np)
            mismatch = (cur_na != ref_na) | (~cur_na & (cur_np != ref_np))
        else:
            mismatch = cur_np != ref_np
        if bool(np.any(mismatch)):
            return int(check_pos[int(np.flatnonzero(mismatch)[0])])
        return None

    # Fast path 3: pandas nullable scalar ExtensionArrays (Int64/Float64/Boolean/String).
    if isinstance(dtype, pd.StringDtype) or (
        not isinstance(dtype, pd.ArrowDtype | np.dtype)
        and (
            pd.api.types.is_integer_dtype(dtype)
            or pd.api.types.is_float_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        )
    ):
        cur_s = series.iloc[check_pos].reset_index(drop=True)
        ref_s = series.iloc[ref_pos].reset_index(drop=True)
        cur_na = cur_s.isna().to_numpy(dtype=np.bool_)
        ref_na = ref_s.isna().to_numpy(dtype=np.bool_)
        eq = (cur_s == ref_s).fillna(False).to_numpy(dtype=np.bool_)
        mismatch = (cur_na != ref_na) | (~cur_na & ~eq)
        if bool(np.any(mismatch)):
            return int(check_pos[int(np.flatnonzero(mismatch)[0])])
        return None

    # Pre-aligned elementwise fallback for vector/list/object columns (no per-group .loc).
    col_values = series.tolist()
    for pos, rpos in zip(check_pos.tolist(), ref_pos.tolist(), strict=True):
        if not _param_values_equal(col_values[rpos], col_values[pos]):
            return int(pos)
    return None


def validate_group_invariant_params(
    components: pd.DataFrame,
    params_by_class: Mapping[str, pd.DataFrame],
    group_invariant_patterns: Mapping[str, Sequence[str]],
) -> None:
    """Verify every component sharing a ``group_id`` has identical invariant parameters.

    Entries for classes absent from ``components`` are ignored gracefully. Raises
    ``ValueError`` naming the offending node, field, class label, and ``group_id``
    on any mismatch.

    Parameters
    ----------
    components : pandas.DataFrame
        Active component metadata containing ``truth_id``, ``class_label``, ``group_id``.
    params_by_class : mapping of str to pandas.DataFrame
        Per-class parameter DataFrames indexed by ``truth_id``.
    group_invariant_patterns : mapping of str to sequence of str
        Exact or ``'<node>.*'`` patterns required to be constant per ``group_id``.

    Raises
    ------
    ValueError
        If an active class with invariant patterns is missing from ``params_by_class``,
        if any pattern fails to resolve, or if two components sharing a ``group_id``
        disagree on any matched parameter.
    """
    if len(components) == 0 or not group_invariant_patterns:
        return

    present_classes = set(components["class_label"].unique().tolist())
    for class_label, patterns in group_invariant_patterns.items():
        if class_label not in present_classes or not patterns:
            continue
        if class_label not in params_by_class:
            raise ValueError(
                f"Missing projected params DataFrame for class '{class_label}' required by "
                "group_invariant_params."
            )
        cls_params = params_by_class[class_label]
        matched_fields = resolve_param_patterns(
            list(cls_params.columns),
            patterns,
            class_label=class_label,
        )
        cls_comps = components.loc[components["class_label"] == class_label, ["truth_id", "group_id"]]
        n_cls = len(cls_comps)
        if n_cls < 2:
            continue

        codes_raw, uniques = pd.factorize(cls_comps["group_id"], sort=False)
        if len(uniques) == n_cls:
            continue

        codes = np.asarray(codes_raw, dtype=np.int64)
        row_positions = np.arange(n_cls, dtype=np.int64)
        first_pos = np.full(len(uniques), n_cls, dtype=np.int64)
        np.minimum.at(first_pos, codes, row_positions)
        row_ref_positions = first_pos[codes]
        check_pos = np.flatnonzero(row_positions != row_ref_positions).astype(np.int64, copy=False)
        ref_pos = row_ref_positions[check_pos]

        cls_truth_ids = cls_comps["truth_id"].to_numpy(dtype=np.int64)
        if (
            len(cls_params) == n_cls
            and pd.api.types.is_integer_dtype(cls_params.index.dtype)
            and np.array_equal(cls_params.index.to_numpy(dtype=np.int64), cls_truth_ids)
        ):
            aligned_params = cls_params
        else:
            aligned_params = cls_params.loc[cls_truth_ids]

        for field_name in matched_fields:
            bad_pos = _find_first_group_mismatch(aligned_params[field_name], check_pos, ref_pos)
            if bad_pos is not None:
                gid = uniques[codes[bad_pos]]
                node_name = field_name.split(".", 1)[0]
                raise ValueError(
                    f"Group-invariant parameter mismatch for node '{node_name}', "
                    f"field '{field_name}', class '{class_label}', group_id '{gid}'."
                )


def _series_to_strict_int64(series: pd.Series, *, name: str) -> NDArray[np.int64]:
    """Convert a pandas Series (including nullable ``Int64Dtype``) to strict non-null ``int64``.

    Parameters
    ----------
    series : pandas.Series
        Input integer-valued Series (standard NumPy integer, nullable ``Int64Dtype``,
        PyArrow integer, or object Series of Python integers).
    name : str
        Column name included in validation error messages.

    Returns
    -------
    numpy.ndarray of int64
        1D native-endian non-null signed 64-bit integer array.

    Raises
    ------
    ValueError
        If ``series`` contains nulls/NA, booleans, floats, non-integer values, or
        integers outside signed ``int64`` range.
    """
    if bool(series.isna().any()):
        raise ValueError(f"Column '{name}' contains null/NA values.")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column '{name}' must be integer-valued, not boolean.")
    if pd.api.types.is_float_dtype(series.dtype):
        raise ValueError(f"Column '{name}' must be integer-valued, not floating-point.")
    if pd.api.types.is_integer_dtype(series.dtype):
        arr = series.to_numpy()
        if (
            arr.dtype.kind == "u"
            and arr.dtype.itemsize >= 8
            and arr.size > 0
            and bool(np.any(arr.astype(np.uint64, copy=False) >= np.uint64(1 << 63)))
        ):
            raise ValueError(f"Column '{name}' contains values outside signed int64 range.")
        return np.asarray(arr, dtype=np.int64)
    # Object / Arrow integer fallback
    vals = series.tolist()
    out = np.empty(len(vals), dtype=np.int64)
    for i, item in enumerate(vals):
        if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
            raise ValueError(f"Column '{name}' contains non-integer value {item!r}.")
        ival = int(item)
        if ival < _INT64_MIN or ival > _INT64_MAX:
            raise ValueError(f"Column '{name}' value {ival} is outside signed int64 range.")
        out[i] = ival
    return out


def _flatten_lightcurve_positional(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a flattened light-curve DataFrame indexed by positional row ``0..len(frame)-1``.

    Extracts only the five required nested fields (``mjd``, ``filter``,
    ``flux_perfect``, ``survey_idx``, ``obs_idx``) without touching ignored columns
    such as ``flux``, ``fluxerr``, or ``is_saturated``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input frame containing a ``nested_pandas`` ``lightcurve`` column.

    Returns
    -------
    pandas.DataFrame
        Flattened observation DataFrame whose index entries are positional row offsets
        into ``frame`` (empty typed DataFrame if there are no observations).

    Raises
    ------
    ValueError
        If ``frame['lightcurve']`` is not a ``nested_pandas`` ``NestedSeries`` or is
        missing any required light-curve subfield.
    """
    lc_series = frame["lightcurve"].reset_index(drop=True)
    if not hasattr(lc_series, "nest"):
        raise ValueError("Input frame 'lightcurve' column must be a nested_pandas NestedSeries.")
    fields = set(lc_series.nest.columns)
    missing_lc = _REQUIRED_LC_COLUMNS - fields
    if missing_lc:
        raise ValueError(f"Nested 'lightcurve' column is missing required fields: {sorted(missing_lc)}.")
    if len(frame) == 0 or lc_series.nest.flat_length == 0:
        return pd.DataFrame(
            {
                "mjd": pd.Series([], dtype=np.float64),
                "filter": pd.Series([], dtype=pd.StringDtype()),
                "flux_perfect": pd.Series([], dtype=np.float64),
                "survey_idx": pd.Series([], dtype=np.int64),
                "obs_idx": pd.Series([], dtype=np.int64),
            }
        )
    # Extract only the 5 required columns; never touch flux, fluxerr, or is_saturated.
    required_cols = ["mjd", "filter", "flux_perfect", "survey_idx", "obs_idx"]
    flat = lc_series.nest.to_flat(columns=required_cols)
    return flat[required_cols]


def _concat_param_series(
    parts_series: Sequence[pd.Series],
    *,
    truth_ids: NDArray[np.int64],
    class_label: str,
    field_name: str,
) -> pd.Series:
    """Concatenate a parameter field across active parts with Arrow list unification.

    Preserves exact ``pd.ArrowDtype`` when all parts share the same Arrow type,
    unifies mixed ``FixedSizeListType`` / ``ListType`` parts with identical value types
    into ``pa.list_(val_type)``, and enforces lossless logical-type compatibility on
    the dict-Series fallback path.

    Parameters
    ----------
    parts_series : sequence of pandas.Series
        Non-empty sequence of per-part extracted parameter Series for one field.
    truth_ids : numpy.ndarray of int64
        Canonical ``truth_id`` index assigned to the concatenated Series.
    class_label : str
        Class label included in error messages.
    field_name : str
        Parameter field name included in error messages.

    Returns
    -------
    pandas.Series
        Concatenated parameter Series indexed by ``truth_ids`` (named ``'truth_id'``).

    Raises
    ------
    ValueError
        If parts mix Arrow and dict representations, incompatible Arrow types, or
        incompatible dict-Series logical types.
    """
    arrow_flags = [isinstance(s.dtype, pd.ArrowDtype) for s in parts_series]
    if any(arrow_flags) and not all(arrow_flags):
        raise ValueError(
            f"Class '{class_label}' field '{field_name}' mixes Arrow and dict params across parts."
        )

    idx = pd.Index(truth_ids, name="truth_id")
    if all(arrow_flags):
        chunked_list = [
            arr if isinstance(arr, pa.ChunkedArray) else pa.chunked_array([arr])
            for arr in (pa.array(s) for s in parts_series)
        ]
        types = [ca.type for ca in chunked_list]
        first_type = types[0]
        if all(t == first_type for t in types):
            chunks = [c for ca in chunked_list for c in ca.chunks]
            combined = pa.concat_arrays(chunks) if chunks else pa.array([], type=first_type)
            return pd.Series(combined, dtype=pd.ArrowDtype(first_type), index=idx)

        is_list_family = all(
            pa.types.is_list(t) or pa.types.is_fixed_size_list(t) or pa.types.is_large_list(t) for t in types
        )
        if is_list_family:
            value_types = {t.value_type for t in types}
            if len(value_types) == 1:
                val_type = next(iter(value_types))
                use_large = any(pa.types.is_large_list(t) for t in types)
                target_type = pa.large_list(val_type) if use_large else pa.list_(val_type)
                cast_chunks = [
                    c
                    for ca in chunked_list
                    for c in (ca.chunks if ca.type == target_type else pc.cast(ca, target_type).chunks)
                ]
                combined = pa.concat_arrays(cast_chunks) if cast_chunks else pa.array([], type=target_type)
                return pd.Series(combined, dtype=pd.ArrowDtype(target_type), index=idx)

        raise ValueError(
            f"Incompatible cross-part Arrow dtypes for class '{class_label}' field '{field_name}': {types}."
        )

    # Dict-Series fallback: validate logical types losslessly across parts and isolate copies.
    all_values = [val for series in parts_series for val in series.tolist()]
    return _build_dict_param_series(
        all_values,
        index=idx,
        context=f"class '{class_label}' field '{field_name}'",
    )


def _normalize_class_inputs(
    class_inputs: Mapping[str, pd.DataFrame | Sequence[ClassRound]],
) -> dict[str, tuple[ClassRound, ...]]:
    """Validate and normalize per-class inputs to ``{class_label: tuple[ClassRound, ...]}``.

    Parameters
    ----------
    class_inputs : mapping of str to pandas.DataFrame or sequence of ClassRound
        Raw per-class inputs passed to :func:`build_component_table`.

    Returns
    -------
    dict of str to tuple of ClassRound
        Normalized mapping where each single DataFrame is wrapped in a one-part
        ``ClassRound`` and each sequence of ``ClassRound`` is stored as a tuple.

    Raises
    ------
    ValueError
        If any class label key is not a non-empty string.
    TypeError
        If a class value is a bare sequence of DataFrames (ambiguous parts vs rounds)
        or any type other than ``DataFrame`` or sequence of ``ClassRound``.
    """
    normalized: dict[str, tuple[ClassRound, ...]] = {}
    for class_label, raw_val in class_inputs.items():
        if not isinstance(class_label, str) or not class_label:
            raise ValueError("All class_label keys in class_inputs must be non-empty strings.")
        if isinstance(raw_val, pd.DataFrame):
            normalized[class_label] = (ClassRound((raw_val,)),)
        elif isinstance(raw_val, Sequence) and not isinstance(raw_val, str | bytes):
            rounds_list: list[ClassRound] = []
            for item in raw_val:
                if isinstance(item, pd.DataFrame):
                    raise TypeError(
                        f"Ambiguous flat sequence of DataFrames for class '{class_label}': "
                        "wrap parts of one round in ClassRound((part0, part1, ...))."
                    )
                if not isinstance(item, ClassRound):
                    raise TypeError(
                        f"Expected ClassRound entries for class '{class_label}', got {type(item).__name__}."
                    )
                rounds_list.append(item)
            normalized[class_label] = tuple(rounds_list)
        else:
            raise TypeError(
                f"Input for class '{class_label}' must be a DataFrame or sequence of ClassRound, "
                f"got {type(raw_val).__name__}."
            )
    return normalized


def build_component_table(
    class_inputs: Mapping[str, pd.DataFrame | Sequence[ClassRound]],
    *,
    survey_idx: int = 0,
    group_cols: Mapping[str, str] | None = None,
    params: Mapping[str, Sequence[str]] | None = None,
    group_invariant_params: Mapping[str, Sequence[str]] | None = None,
) -> ComponentTable:
    """Build a validated per-survey ``ComponentTable`` from per-class simulation outputs.

    Parameters
    ----------
    class_inputs : mapping of str to DataFrame or sequence of ClassRound
        Per-class simulation outputs (single ``NestedFrame`` or explicit sequence of
        ``ClassRound`` instances).
    survey_idx : int, default 0
        Non-negative index of the target survey in the shared ``survey_info`` list.
    group_cols : mapping of str to str, optional
        Per-class exact ``'<node>.<param>'`` field name identifying physical systems.
        Keys must exist in ``class_inputs``.
    params : mapping of str to sequence of str, optional
        Per-class exact or ``'<node>.*'`` parameter patterns to project onto
        ``ComponentTable.params``. Entries for classes absent from ``class_inputs``
        are ignored gracefully.
    group_invariant_params : mapping of str to sequence of str, optional
        Per-class exact or ``'<node>.*'`` parameter patterns validated constant across
        all active components sharing a ``group_id`` before spatial scene splitting.
        Entries for absent classes are ignored gracefully.

    Returns
    -------
    ComponentTable
        Canonical per-survey component table, flattened observations, and projected params.

    Raises
    ------
    TypeError
        If any entry in ``class_inputs`` is a bare sequence of DataFrames or has an
        unsupported type.
    ValueError
        If ``survey_idx`` is not a non-negative integer, if class labels or ``group_cols``
        keys/patterns are invalid, if required outer or nested columns are missing, if
        ``id`` / ``survey_idx`` / ``obs_idx`` / ``ra`` / ``dec`` / ``mjd`` /
        ``flux_perfect`` / ``filter`` fail validation, if duplicate ``id`` or
        ``(component, obs_idx)`` pairs occur, if ``group_col`` mixes scalar kinds, or if
        parameter schemas, cross-part dtypes, or ``group_invariant_params`` fail
        validation.
    """
    target_survey = _validate_nonneg_int(survey_idx, name="survey_idx")
    normalized_inputs = _normalize_class_inputs(class_inputs)

    resolved_group_cols: dict[str, str] = {}
    if group_cols is not None:
        for cls_key, col_name in group_cols.items():
            if cls_key not in normalized_inputs:
                raise ValueError(
                    f"Unknown class_label '{cls_key}' in group_cols; "
                    f"available classes are {sorted(normalized_inputs.keys())}."
                )
            is_wild, exact_name = _parse_param_pattern(col_name, class_label=cls_key)
            if is_wild:
                raise ValueError(
                    f"group_cols['{cls_key}'] must be an exact '<node>.<param>' field, got '{col_name}'."
                )
            resolved_group_cols[cls_key] = exact_name

    params_map = params or {}
    inv_map = group_invariant_params or {}

    comp_chunks: list[pd.DataFrame] = []
    obs_chunks: list[pd.DataFrame] = []
    out_params: dict[str, pd.DataFrame] = {}
    check_params_for_inv: dict[str, pd.DataFrame] = {}

    next_truth_id = 0

    for class_label in sorted(normalized_inputs.keys()):
        rounds = normalized_inputs[class_label]
        group_col = resolved_group_cols.get(class_label)
        req_param_patterns = tuple(params_map.get(class_label, ()))
        req_inv_patterns = tuple(inv_map.get(class_label, ()))

        active_parts: list[tuple[int, int, pd.DataFrame, NDArray[np.int64], NDArray[np.int64]]] = []
        cls_comp_rows: list[pd.DataFrame] = []
        cls_obs_rows: list[pd.DataFrame] = []
        group_val_kind: str | None = None

        part_counter = 0
        for round_idx, class_round in enumerate(rounds):
            round_ordinal = 0
            for frame in class_round.parts:
                part_idx = part_counter
                part_counter += 1

                missing_outer = _REQUIRED_OUTER_COLUMNS - set(frame.columns)
                if missing_outer:
                    raise ValueError(
                        f"Class '{class_label}' part {part_idx} is missing required columns: "
                        f"{sorted(missing_outer)}."
                    )

                if len(frame) == 0:
                    continue

                flat_lc = _flatten_lightcurve_positional(frame)

                all_ids = _series_to_strict_int64(frame["id"], name="id")
                if int(np.min(all_ids)) < 0:
                    raise ValueError(f"Class '{class_label}' part {part_idx} contains negative 'id' values.")
                if np.unique(all_ids).size != all_ids.size:
                    raise ValueError(f"Duplicate 'id' values in class '{class_label}' part {part_idx}.")

                if len(flat_lc) == 0:
                    continue

                lc_survey = _series_to_strict_int64(flat_lc["survey_idx"], name="survey_idx")
                lc_obs_idx = _series_to_strict_int64(flat_lc["obs_idx"], name="obs_idx")
                survey_mask = lc_survey == target_survey
                if not bool(np.any(survey_mask)):
                    continue

                sub_lc = flat_lc.loc[survey_mask]
                obs_idx_vals = lc_obs_idx[survey_mask]
                obs_pos = np.asarray(sub_lc.index.to_numpy(), dtype=np.int64)
                active_pos = np.unique(obs_pos)

                # Sort active components within (class_label, part) by ascending original row id.
                active_row_ids = all_ids[active_pos]
                row_sort = np.argsort(active_row_ids, kind="mergesort")
                sorted_pos = active_pos[row_sort]
                sorted_row_ids = active_row_ids[row_sort]

                ra_vals = np.asarray(
                    frame["ra"].iloc[sorted_pos].to_numpy(dtype=np.float64), dtype=np.float64
                )
                dec_vals = np.asarray(
                    frame["dec"].iloc[sorted_pos].to_numpy(dtype=np.float64), dtype=np.float64
                )
                if not (np.all(np.isfinite(ra_vals)) and np.all(np.isfinite(dec_vals))):
                    raise ValueError(f"Non-finite ra/dec in class '{class_label}' part {part_idx}.")
                if bool(np.any((dec_vals < -90.0) | (dec_vals > 90.0))):
                    raise ValueError(f"Out-of-range dec (not in [-90, 90]) in class '{class_label}'.")

                n_active = sorted_pos.size
                part_truth_ids = np.arange(next_truth_id, next_truth_id + n_active, dtype=np.int64)
                next_truth_id += n_active

                # Build group_id for each active component in this part.
                if group_col is not None:
                    raw_group_series = extract_params_columns(frame, [group_col], row_indices=sorted_pos)[
                        group_col
                    ]
                    gids: list[str] = []
                    for raw_val in raw_group_series.tolist():
                        val_kind, _ = _classify_group_val(raw_val)
                        if group_val_kind is None:
                            group_val_kind = val_kind
                        elif val_kind != group_val_kind:
                            raise ValueError(
                                f"Class '{class_label}' mixes '{group_val_kind}' and '{val_kind}' values "
                                f"in group_col '{group_col}'."
                            )
                        gids.append(format_grouped_id(class_label, round_idx, raw_val))
                else:
                    gids = [
                        format_singleton_group_id(class_label, round_idx, round_ordinal + k)
                        for k in range(n_active)
                    ]
                    round_ordinal += n_active

                # Map positional row index -> local index [0..n_active-1] for observation join.
                pos_to_local = np.full(len(frame), -1, dtype=np.int64)
                pos_to_local[sorted_pos] = np.arange(n_active, dtype=np.int64)
                obs_local = pos_to_local[obs_pos]

                if int(np.min(obs_idx_vals)) < 0:
                    raise ValueError(f"Negative obs_idx in class '{class_label}' part {part_idx}.")
                mjd_vals = np.asarray(sub_lc["mjd"].to_numpy(dtype=np.float64), dtype=np.float64)
                flux_raw = np.asarray(sub_lc["flux_perfect"].to_numpy(dtype=np.float64), dtype=np.float64)
                if not np.all(np.isfinite(mjd_vals)):
                    raise ValueError(f"Non-finite mjd in class '{class_label}' part {part_idx}.")
                if not np.all(np.isfinite(flux_raw)):
                    raise ValueError(f"Non-finite flux_perfect in class '{class_label}' part {part_idx}.")
                if bool(sub_lc["filter"].isna().any()):
                    raise ValueError(f"Null filter value in class '{class_label}' part {part_idx}.")
                flux_clamped = np.where(flux_raw > 0.0, flux_raw, 0.0)
                filter_vals = sub_lc["filter"].astype(pd.StringDtype()).reset_index(drop=True)

                # Validate unique (component, obs_idx) within the target survey.
                obs_truth_ids = part_truth_ids[obs_local]
                pair_order = np.lexsort((obs_idx_vals, obs_truth_ids))
                if obs_truth_ids.size > 1:
                    t_sorted = obs_truth_ids[pair_order]
                    o_sorted = obs_idx_vals[pair_order]
                    if bool(np.any((t_sorted[1:] == t_sorted[:-1]) & (o_sorted[1:] == o_sorted[:-1]))):
                        raise ValueError(
                            f"Duplicate (component, obs_idx) observation in class '{class_label}' "
                            f"part {part_idx}."
                        )

                gid_series = pd.Series(gids, dtype=pd.StringDtype())
                cls_comp_rows.append(
                    pd.DataFrame(
                        {
                            "truth_id": part_truth_ids,
                            "class_label": pd.Series([class_label] * n_active, dtype=pd.StringDtype()),
                            "part": np.full(n_active, part_idx, dtype=np.int64),
                            "row": sorted_row_ids,
                            "group_id": gid_series,
                            "ra": ra_vals,
                            "dec": dec_vals,
                        }
                    )
                )

                obs_gids = gid_series.iloc[obs_local].reset_index(drop=True)
                cls_obs_rows.append(
                    pd.DataFrame(
                        {
                            "truth_id": obs_truth_ids,
                            "class_label": pd.Series(
                                [class_label] * obs_truth_ids.size, dtype=pd.StringDtype()
                            ),
                            "group_id": obs_gids,
                            "ra": ra_vals[obs_local],
                            "dec": dec_vals[obs_local],
                            "obs_idx": obs_idx_vals,
                            "mjd": mjd_vals,
                            "filter": filter_vals,
                            "flux_perfect": flux_clamped,
                        }
                    )
                )
                active_parts.append((round_idx, part_idx, frame, sorted_pos, part_truth_ids))

        if not active_parts:
            continue

        comp_chunks.extend(cls_comp_rows)
        obs_chunks.extend(cls_obs_rows)

        cls_truth_ids = np.concatenate([p[4] for p in active_parts])

        # Resolve params and group_invariant_params consistently across every active part of this class.
        resolved_param_fields: tuple[str, ...] | None = None
        resolved_inv_fields: tuple[str, ...] | None = None
        if req_param_patterns or req_inv_patterns:
            for _, part_idx, frame, sorted_pos, _ in active_parts:
                avail = _get_param_field_names(frame, row_indices=sorted_pos)
                p_fields = resolve_param_patterns(avail, req_param_patterns, class_label=class_label)
                i_fields = resolve_param_patterns(avail, req_inv_patterns, class_label=class_label)
                if resolved_param_fields is None:
                    resolved_param_fields = p_fields
                    resolved_inv_fields = i_fields
                else:
                    if p_fields != resolved_param_fields or i_fields != resolved_inv_fields:
                        raise ValueError(
                            f"Cross-part params schema mismatch in class '{class_label}' at part {part_idx}."
                        )

        final_param_fields = resolved_param_fields or ()
        final_inv_fields = resolved_inv_fields or ()
        combined_fields = tuple(sorted(set(final_param_fields) | set(final_inv_fields)))

        if combined_fields:
            extracted_per_part = [
                extract_params_columns(frame, combined_fields, row_indices=sorted_pos)
                for _, _, frame, sorted_pos, _ in active_parts
            ]
            combined_cols = {
                field_name: _concat_param_series(
                    [part_dict[field_name] for part_dict in extracted_per_part],
                    truth_ids=cls_truth_ids,
                    class_label=class_label,
                    field_name=field_name,
                )
                for field_name in combined_fields
            }
            combined_df = pd.DataFrame(combined_cols, index=pd.Index(cls_truth_ids, name="truth_id"))
            if final_inv_fields:
                check_params_for_inv[class_label] = combined_df[list(final_inv_fields)]
            out_params[class_label] = _deepcopy_params_df(combined_df[list(final_param_fields)])
        else:
            out_params[class_label] = pd.DataFrame(index=pd.Index(cls_truth_ids, name="truth_id"))

    if not comp_chunks:
        return ComponentTable(
            survey_idx=target_survey,
            components=_empty_components_frame(),
            observations=_empty_observations_frame(),
            params={},
        )

    components_df = pd.concat(comp_chunks, ignore_index=True)
    observations_df = pd.concat(obs_chunks, ignore_index=True)
    observations_df = observations_df.sort_values(
        by=["truth_id", "mjd", "obs_idx"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Validate cross-part group-invariant params before returning.
    if check_params_for_inv:
        active_inv_patterns = {
            cls_label: inv_map[cls_label]
            for cls_label in check_params_for_inv
            if cls_label in inv_map and inv_map[cls_label]
        }
        validate_group_invariant_params(components_df, check_params_for_inv, active_inv_patterns)

    return ComponentTable(
        survey_idx=target_survey,
        components=components_df,
        observations=observations_df,
        params=out_params,
    )
