"""Per-survey component table construction, params projection, and group-invariant checks."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from ._validation import (
    INT64_MAX,
    INT64_MIN,
    coerce_float64_array,
    coerce_int64_array,
    is_missing_scalar,
    is_path_sequence,
    normalize_path_arg,
    require_int,
    require_nonempty_str,
    series_to_int64,
)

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
    "simulation_rounds_to_file_rounds",
    "validate_group_invariant_params",
]

DEFAULT_CLASS_LABEL: str = "default"
"""Default class label used when single-class non-mapping results are passed to ``emulate_products``."""
_REQUIRED_OUTER_COLUMNS: frozenset[str] = frozenset({"id", "ra", "dec", "lightcurve"})
_REQUIRED_LC_COLUMNS: tuple[str, ...] = ("mjd", "filter", "flux_perfect", "survey_idx", "obs_idx")

_COMP_SCHEMA: dict[str, Any] = {
    "truth_id": np.int64,
    "class_label": pd.StringDtype(),
    "part": np.int64,
    "row": np.int64,
    "group_id": pd.StringDtype(),
    "ra": np.float64,
    "dec": np.float64,
}
_OBS_SCHEMA: dict[str, Any] = {
    "truth_id": np.int64,
    "class_label": pd.StringDtype(),
    "group_id": pd.StringDtype(),
    "ra": np.float64,
    "dec": np.float64,
    "obs_idx": np.int64,
    "mjd": np.float64,
    "filter": pd.StringDtype(),
    "flux_perfect": np.float64,
}
_LC_SCHEMA: dict[str, Any] = {
    "mjd": np.float64,
    "filter": pd.StringDtype(),
    "flux_perfect": np.float64,
    "survey_idx": np.int64,
    "obs_idx": np.int64,
}


def _empty_frame(schema: Mapping[str, Any]) -> pd.DataFrame:
    """Return an empty DataFrame with the given column-to-dtype schema."""
    return pd.DataFrame({col: pd.Series([], dtype=dt) for col, dt in schema.items()})


_EMPTY_COMP_FRAME: pd.DataFrame = _empty_frame(_COMP_SCHEMA)
_EMPTY_OBS_FRAME: pd.DataFrame = _empty_frame(_OBS_SCHEMA)


@dataclass(frozen=True)
class ClassRound:
    """One independent simulation round for a single class.

    Parameters
    ----------
    parts : sequence of pandas.DataFrame
        Ordered input frames belonging to this single simulation round. Equal
        ``group_col`` values across parts refer to the same physical system; separate
        ``ClassRound`` instances receive distinct ``round_idx`` values.
    """

    parts: tuple[pd.DataFrame, ...]

    def __post_init__(self) -> None:
        if isinstance(self.parts, pd.DataFrame) or not isinstance(self.parts, Sequence):
            raise TypeError("ClassRound.parts must be a non-empty sequence of DataFrames.")
        parts_tuple = tuple(self.parts)
        if not parts_tuple:
            raise ValueError("ClassRound.parts must be non-empty.")
        for idx, frame in enumerate(parts_tuple):
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"ClassRound.parts[{idx}] must be a DataFrame, got {type(frame).__name__}.")
        object.__setattr__(self, "parts", parts_tuple)


def _normalize_path_sequence(entry: Sequence[Any], *, context: str, ambiguous_msg: str) -> tuple[Path, ...]:
    """Validate a non-empty sequence of Parquet paths, rejecting ambiguous DataFrame sequences."""
    items = tuple(entry)
    if not items:
        raise ValueError(f"{context} must be non-empty.")
    if is_path_sequence(items):
        return tuple(normalize_path_arg(item, name=f"{context}[{j}]") for j, item in enumerate(items))
    if all(isinstance(item, pd.DataFrame) for item in items):
        raise TypeError(ambiguous_msg)
    raise TypeError(f"{context} sequence must contain only path strings or os.PathLike entries.")


@dataclass(frozen=True, init=False)
class SimulationRounds:
    """Explicit sequence of independent simulation rounds for one class.

    Each entry in ``rounds`` represents one independent ``simulate_lightcurves``
    run (receiving its own ``round_idx`` during component ingestion so restarting
    ``group_col`` values never collide across rounds). Entries must be either all
    in-memory (``DataFrame`` or ``ClassRound``) or all Parquet file paths
    (``str`` / ``os.PathLike`` for a single-part round, or a non-empty sequence
    of paths for a multi-part round).

    Parameters
    ----------
    rounds : sequence of (pandas.DataFrame, ClassRound, str, os.PathLike, or sequence of paths)
        Non-empty ordered sequence of per-round inputs.

    Raises
    ------
    TypeError
        If ``rounds`` is not a sequence of supported round entries, contains a bare
        nested sequence of ``DataFrame``s, or mixes in-memory and file-path entries.
    ValueError
        If ``rounds`` or any multi-part path sequence is empty, or if any path string
        is empty or whitespace-only.
    """

    rounds: tuple[pd.DataFrame | ClassRound | Path | tuple[Path, ...], ...]

    def __init__(
        self,
        rounds: Sequence[
            pd.DataFrame | ClassRound | str | os.PathLike[str] | Sequence[str | os.PathLike[str]]
        ],
    ) -> None:
        if isinstance(
            rounds, pd.DataFrame | ClassRound | str | bytes | bytearray | os.PathLike
        ) or not isinstance(rounds, Sequence):
            raise TypeError(
                "SimulationRounds.rounds must be a non-empty sequence of DataFrame/ClassRound "
                "or Parquet path entries."
            )
        raw_rounds = tuple(rounds)
        if not raw_rounds:
            raise ValueError("SimulationRounds.rounds must be non-empty.")

        normalized: list[pd.DataFrame | ClassRound | Path | tuple[Path, ...]] = []
        has_memory = False
        has_file = False
        for idx, entry in enumerate(raw_rounds):
            if isinstance(entry, pd.DataFrame | ClassRound):
                has_memory = True
                normalized.append(entry)
            elif isinstance(entry, str | os.PathLike):
                has_file = True
                normalized.append(normalize_path_arg(entry, name=f"SimulationRounds.rounds[{idx}]"))
            elif isinstance(entry, Sequence) and not isinstance(entry, bytes | bytearray):
                has_file = True
                normalized.append(
                    _normalize_path_sequence(
                        entry,
                        context=f"SimulationRounds.rounds[{idx}]",
                        ambiguous_msg=(
                            f"Ambiguous sequence of DataFrames at SimulationRounds.rounds[{idx}]: "
                            "wrap multi-part in-memory DataFrames for one round in "
                            "ClassRound((part0, part1, ...))."
                        ),
                    )
                )
            else:
                raise TypeError(
                    f"SimulationRounds.rounds[{idx}] must be a DataFrame, ClassRound, path, "
                    f"or sequence of paths, got {type(entry).__name__}."
                )

        if has_memory and has_file:
            raise TypeError(
                "SimulationRounds cannot mix in-memory DataFrame/ClassRound entries with "
                "file-path entries; either load files into memory or save frames to Parquet first."
            )
        object.__setattr__(self, "rounds", tuple(normalized))

    @property
    def is_file_based(self) -> bool:
        """Return whether this ``SimulationRounds`` holds file paths rather than in-memory frames.

        Returns
        -------
        bool
            True if every round entry is a ``Path`` or ``tuple[Path, ...]``; False if in-memory.
        """
        return isinstance(self.rounds[0], Path | tuple)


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
        If ``sim_rounds`` is file-backed rather than in-memory.
    """
    if sim_rounds.is_file_based:
        raise TypeError(
            "simulation_rounds_to_class_rounds requires an in-memory SimulationRounds; "
            "use simulation_rounds_to_file_rounds for file-backed rounds."
        )
    return tuple(
        entry if isinstance(entry, ClassRound) else ClassRound((cast(pd.DataFrame, entry),))
        for entry in sim_rounds.rounds
    )


def simulation_rounds_to_file_rounds(sim_rounds: SimulationRounds) -> tuple[tuple[Path, ...], ...]:
    """Convert a file-backed ``SimulationRounds`` instance to per-round path tuples.

    Parameters
    ----------
    sim_rounds : SimulationRounds
        Validated file-backed sequence of independent simulation rounds.

    Returns
    -------
    tuple of tuple of pathlib.Path
        Normalized per-round tuple of ordered Parquet part paths.

    Raises
    ------
    TypeError
        If ``sim_rounds`` holds in-memory frames rather than file paths.
    """
    if not sim_rounds.is_file_based:
        raise TypeError(
            "simulation_rounds_to_file_rounds requires a file-backed SimulationRounds; "
            "use simulation_rounds_to_class_rounds for in-memory rounds."
        )
    return tuple(entry if isinstance(entry, tuple) else (cast(Path, entry),) for entry in sim_rounds.rounds)


def _slice_observations_from_spans(
    observations: pd.DataFrame,
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    counts: NDArray[np.int64],
) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    """Slice ``observations`` from per-component ``[starts, ends)`` spans and return ``(df, offsets)``."""
    offsets = np.empty(counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    if total == 0:
        return _EMPTY_OBS_FRAME.copy(deep=True), offsets
    if starts.size == 1 or bool(np.all(starts[1:] == ends[:-1])):
        return observations.iloc[int(starts[0]) : int(ends[-1])].reset_index(drop=True), offsets
    idx = np.arange(total, dtype=np.int64) + np.repeat(starts - offsets[:-1], counts)
    return observations.iloc[idx].reset_index(drop=True), offsets


def _slice_observations_by_truth_ids(
    observations: pd.DataFrame,
    obs_truth_ids: NDArray[np.int64],
    sorted_unique_ids: NDArray[np.int64],
) -> pd.DataFrame:
    """Slice ``observations`` (sorted by ``truth_id``) for sorted unique ``truth_id`` values."""
    if sorted_unique_ids.size == 0 or obs_truth_ids.size == 0:
        return _EMPTY_OBS_FRAME.copy(deep=True)
    starts = np.searchsorted(obs_truth_ids, sorted_unique_ids, side="left")
    ends = np.searchsorted(obs_truth_ids, sorted_unique_ids, side="right")
    obs_df, _ = _slice_observations_from_spans(observations, starts, ends, ends - starts)
    return obs_df


@dataclass(frozen=True)
class ComponentTable:
    """Validated per-survey component table and projected parameters.

    Attributes
    ----------
    survey_idx : int
        Index of the target survey in the shared ``survey_info`` sequence.
    components : pandas.DataFrame
        Active components sorted by ``truth_id`` (``truth_id``, ``class_label``, ``part``,
        ``row``, ``group_id``, ``ra`` [deg], ``dec`` [deg]).
    observations : pandas.DataFrame
        Flattened per-(component, visit) observations sorted by ``(truth_id, mjd, obs_idx)``
        (``truth_id``, ``class_label``, ``group_id``, ``ra`` [deg], ``dec`` [deg],
        ``obs_idx``, ``mjd`` [days], ``filter``, ``flux_perfect`` [nJy, >= 0]).
    params : dict of str to pandas.DataFrame
        Per-class projected parameter DataFrames indexed by ``truth_id`` (int64).
    """

    survey_idx: int
    components: pd.DataFrame
    observations: pd.DataFrame
    params: dict[str, pd.DataFrame]

    def __len__(self) -> int:
        """Return the number of active components."""
        return len(self.components)

    def select(self, truth_ids: Sequence[int] | NDArray[np.integer[Any]]) -> ComponentTable:
        """Return a sub-table containing only the requested ``truth_id`` values.

        Parameters
        ----------
        truth_ids : sequence of int or numpy.ndarray of int
            Requested component ``truth_id`` values (deduplicated and sorted ascending).

        Returns
        -------
        ComponentTable
            Sub-table restricted to ``truth_ids``.
        """
        ids_arr = coerce_int64_array(truth_ids, name="truth_ids", ndim=1)
        if ids_arr.size == 0:
            return ComponentTable(
                self.survey_idx, _EMPTY_COMP_FRAME.copy(deep=True), _EMPTY_OBS_FRAME.copy(deep=True), {}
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
            raise KeyError(
                f"Unknown truth_id values requested in select(): {unique_ids[missing_mask].tolist()}."
            )

        sub_components = self.components.iloc[positions].reset_index(drop=True)
        obs_truth_ids = self.observations["truth_id"].to_numpy(dtype=np.int64)
        sub_observations = _slice_observations_by_truth_ids(self.observations, obs_truth_ids, unique_ids)

        sub_params: dict[str, pd.DataFrame] = {}
        for class_label, grp in sub_components.groupby("class_label", sort=False):
            cls_key = str(class_label)
            cls_ids = grp["truth_id"].to_numpy(dtype=np.int64)
            sub_params[cls_key] = (
                self.params[cls_key].loc[cls_ids].copy()
                if cls_key in self.params
                else pd.DataFrame(index=pd.Index(cls_ids, name="truth_id"))
            )
        return ComponentTable(self.survey_idx, sub_components, sub_observations, sub_params)


class _SceneTableSlicer:
    """Pre-indexed O(scene size) slicer over a survey ``ComponentTable``."""

    def __init__(self, comp_table: ComponentTable) -> None:
        self._comp_table = comp_table
        self._comp_tids = comp_table.components["truth_id"].to_numpy(dtype=np.int64)
        self._obs_tids = comp_table.observations["truth_id"].to_numpy(dtype=np.int64)
        self._comp_classes = comp_table.components["class_label"].astype(str).to_numpy()
        self._param_pos_by_cls: dict[str, dict[int, int]] = {
            cls_label: {int(tid): i for i, tid in enumerate(df.index.tolist())}
            for cls_label, df in comp_table.params.items()
        }

    def _slice_params_for_positions(
        self, comp_pos: NDArray[np.int64], tids_arr: NDArray[np.int64]
    ) -> dict[str, pd.DataFrame]:
        """Slice per-class ``params`` DataFrames for component positions ``comp_pos`` and ``tids_arr``."""
        scene_params: dict[str, pd.DataFrame] = {}
        if self._param_pos_by_cls:
            by_cls: dict[str, list[int]] = {}
            for cls_str, tid in zip(self._comp_classes[comp_pos].tolist(), tids_arr.tolist(), strict=True):
                if cls_str in self._param_pos_by_cls:
                    by_cls.setdefault(cls_str, []).append(self._param_pos_by_cls[cls_str][tid])
            for cls_str, rows in by_cls.items():
                scene_params[cls_str] = self._comp_table.params[cls_str].iloc[rows]
        return scene_params

    def slice_preindexed(
        self,
        tids_arr: NDArray[np.int64],
        comp_pos: NDArray[np.int64],
        obs_starts: NDArray[np.int64],
        obs_ends: NDArray[np.int64],
        obs_counts: NDArray[np.int64],
    ) -> tuple[ComponentTable, NDArray[np.int64]]:
        """Slice a chunk ``ComponentTable`` and CSR observation offsets from precomputed indices."""
        chunk_comps = self._comp_table.components.iloc[comp_pos].reset_index(drop=True)
        chunk_obs, offsets = _slice_observations_from_spans(
            self._comp_table.observations, obs_starts, obs_ends, obs_counts
        )
        chunk_params = self._slice_params_for_positions(comp_pos, tids_arr)
        return (
            ComponentTable(self._comp_table.survey_idx, chunk_comps, chunk_obs, chunk_params),
            offsets,
        )

    def slice_scene(self, scene_truth_ids: Sequence[int]) -> ComponentTable:
        """Return a ``ComponentTable`` for ascending ``scene_truth_ids`` in O(scene rows)."""
        tids_arr = np.asarray(scene_truth_ids, dtype=np.int64)
        comp_pos = np.searchsorted(self._comp_tids, tids_arr)
        scene_comps = self._comp_table.components.iloc[comp_pos].reset_index(drop=True)
        scene_obs = _slice_observations_by_truth_ids(self._comp_table.observations, self._obs_tids, tids_arr)
        scene_params = self._slice_params_for_positions(comp_pos, tids_arr)
        return ComponentTable(
            survey_idx=self._comp_table.survey_idx,
            components=scene_comps,
            observations=scene_obs,
            params=scene_params,
        )


def _escape_class_label(class_label: str) -> str:
    r"""Validate and escape ``\`` and ``:`` inside ``class_label`` for collision-free IDs."""
    return require_nonempty_str(class_label, name="class_label").replace("\\", "\\\\").replace(":", "\\:")


def _classify_group_val(raw_group_val: Any) -> tuple[str, str]:
    """Validate a raw ``group_col`` scalar and return its logical kind and string form."""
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


def _format_group_ids_series(
    raw_series: pd.Series,
    *,
    r_prefix: str,
    expected_kind: str | None,
    class_label: str,
    group_col: str,
) -> tuple[pd.Series, str]:
    """Validate and format a part's ``group_col`` Series into ``group_id`` strings."""
    dtype = raw_series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError("group_col value cannot be a boolean.")
    is_int = pd.api.types.is_integer_dtype(dtype)
    is_str = isinstance(dtype, pd.StringDtype) or (
        isinstance(dtype, pd.ArrowDtype)
        and (pa.types.is_string(dtype.pyarrow_dtype) or pa.types.is_large_string(dtype.pyarrow_dtype))
    )
    if is_int or is_str:
        if bool(raw_series.isna().any()):
            raise ValueError("group_col value cannot be null/NA.")
        kind = "int" if is_int else "str"
        if expected_kind is not None and kind != expected_kind:
            raise ValueError(
                f"Class '{class_label}' mixes '{expected_kind}' and '{kind}' in group_col '{group_col}'."
            )
        s_str = raw_series if isinstance(dtype, pd.StringDtype) else raw_series.astype(pd.StringDtype())
        if is_str and bool((s_str == "").any()):
            raise ValueError("group_col string value cannot be empty.")
        return (r_prefix + s_str).reset_index(drop=True), kind

    gids: list[str] = []
    cur_kind = expected_kind
    for raw_val in raw_series.tolist():
        kind, raw_str = _classify_group_val(raw_val)
        if cur_kind is not None and kind != cur_kind:
            raise ValueError(
                f"Class '{class_label}' mixes '{cur_kind}' and '{kind}' in group_col '{group_col}'."
            )
        cur_kind = kind
        gids.append(f"{r_prefix}{raw_str}")
    return pd.Series(gids, dtype=pd.StringDtype()), cur_kind or "int"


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
    """
    escaped = _escape_class_label(class_label)
    r_idx = require_int(round_idx, name="round_idx", min_val=0, exc_type=ValueError)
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
        0-based active component ordinal within ``(class_label, round_idx)``.

    Returns
    -------
    str
        Opaque collision-free singleton ``group_id`` string (e.g. ``"SNIa:s0:7"``).
    """
    escaped = _escape_class_label(class_label)
    r_idx = require_int(round_idx, name="round_idx", min_val=0, exc_type=ValueError)
    ord_idx = require_int(ordinal, name="ordinal", min_val=0, exc_type=ValueError)
    return f"{escaped}:s{r_idx}:{ord_idx}"


def _parse_param_pattern(pattern: str, *, class_label: str) -> tuple[bool, str]:
    """Validate a parameter pattern and return ``(is_wildcard, target)``."""
    if not isinstance(pattern, str) or "." not in pattern:
        raise ValueError(f"Invalid params pattern {pattern!r} for class '{class_label}'.")
    if "*" in pattern:
        node, star, *rest = pattern.split(".")
        if rest or not node or star != "*" or "*" in node:
            raise ValueError(f"Invalid wildcard params pattern {pattern!r} for class '{class_label}'.")
        return True, node
    node, param = pattern.split(".", 1)
    if not node or not param:
        raise ValueError(f"Invalid exact params pattern {pattern!r} for class '{class_label}'.")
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
    """
    if isinstance(patterns, str | bytes | bytearray):
        raise ValueError(f"patterns for class '{class_label}' must be a sequence of strings, not str/bytes.")
    available_set = set(available_fields)
    matched: set[str] = set()
    for pattern in patterns:
        is_wildcard, target = _parse_param_pattern(pattern, class_label=class_label)
        if is_wildcard:
            hits = [name for name in available_fields if name.startswith(f"{target}.")]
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
    """Return True if ``series`` is backed by a PyArrow ``StructArray`` or ``ChunkedArray``."""
    return isinstance(series.dtype, pd.ArrowDtype) and bool(pa.types.is_struct(series.dtype.pyarrow_dtype))


def _get_param_field_names(
    frame: pd.DataFrame, row_indices: NDArray[np.int64] | None = None
) -> tuple[str, ...]:
    """Discover available parameter field names from Arrow Struct or dict ``params``."""
    if "params" not in frame.columns:
        raise ValueError("Input frame is missing required 'params' column.")
    params_col = frame["params"]
    if _is_arrow_struct_series(params_col):
        return tuple(field.name for field in params_col.dtype.pyarrow_dtype)
    selected = params_col.iloc[row_indices] if row_indices is not None else params_col
    keys: set[str] = set()
    for pos, item in enumerate(selected.tolist()):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Expected Mapping in 'params' at selected row {pos}, got {type(item).__name__}."
            )
        keys.update(item.keys())
    return tuple(sorted(keys))


def _check_arrow_struct_non_null(arrow_arr: pa.Array | pa.ChunkedArray, pa_indices: pa.Array | None) -> None:
    """Raise ``ValueError`` if any selected active row has a null outer ``params`` struct."""
    if arrow_arr.null_count == 0:
        return
    null_mask = pc.is_null(arrow_arr)
    if pa_indices is not None:
        null_mask = pc.take(null_mask, pa_indices)
    if bool(pc.any(null_mask).as_py()):
        raise ValueError("Null entry in 'params' column.")


def _widen_narrow_dict_col(col: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Widen ``dictionary<int8|int16, V>`` columns to ``int32`` before multi-chunk ``take``."""
    dtype = col.type
    if pa.types.is_dictionary(dtype) and dtype.index_type in (pa.int8(), pa.int16()):
        return pc.cast(col, pa.dictionary(pa.int32(), dtype.value_type, ordered=dtype.ordered))
    return col


def _take_arrow_struct_field(
    struct_col: pa.Array | pa.ChunkedArray,
    field_name: str,
    pa_indices: pa.Array | None,
    *,
    target_type: pa.DataType | None = None,
) -> pa.Array | pa.ChunkedArray:
    """Extract a struct field, widen or cast before ``take``, and unify dictionary chunks."""
    child = pc.struct_field(struct_col, field_name)
    prepped = (
        _widen_narrow_dict_col(child)
        if target_type is None
        else (child if child.type == target_type else pc.cast(child, target_type))
    )
    taken = prepped if pa_indices is None else pc.take(prepped, pa_indices)
    if isinstance(taken, pa.ChunkedArray) and pa.types.is_dictionary(taken.type):
        taken = taken.unify_dictionaries()
    return taken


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
    """
    if isinstance(field_names, str | bytes):
        raise ValueError("field_names must be a sequence of strings, not str/bytes.")
    names = list(field_names)
    if not names:
        return {}
    if "params" not in frame.columns:
        raise ValueError("Input frame is missing required 'params' column.")

    params_col = frame["params"]
    idx_arr: NDArray[np.int64] | None = None
    if row_indices is not None:
        idx_arr = coerce_int64_array(row_indices, name="row_indices", ndim=1)
        if idx_arr.size > 0 and (int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= len(frame)):
            raise ValueError(f"row_indices must lie in [0, {len(frame)}).")

    if _is_arrow_struct_series(params_col):
        arrow_arr: pa.Array | pa.ChunkedArray = pa.array(params_col.array)
        available = {field.name for field in arrow_arr.type}
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"Requested params fields not found in Arrow struct: {missing}.")
        pa_indices = pa.array(idx_arr, type=pa.int64()) if idx_arr is not None else None
        _check_arrow_struct_non_null(arrow_arr, pa_indices)
        result: dict[str, pd.Series] = {}
        for name in names:
            taken = _take_arrow_struct_field(arrow_arr, name, pa_indices)
            result[name] = pd.Series(taken, dtype=pd.ArrowDtype(taken.type))
        return result

    selected_rows = params_col.iloc[idx_arr].tolist() if idx_arr is not None else params_col.tolist()
    for pos, item in enumerate(selected_rows):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Expected Mapping in 'params' at selected row {pos}, got {type(item).__name__}."
            )
        missing = [name for name in names if name not in item]
        if missing:
            raise ValueError(f"Requested params fields missing at selected row {pos}: {missing}.")
    return {
        name: _build_dict_param_series([row[name] for row in selected_rows], context=f"field '{name}'")
        for name in names
    }


def _build_dict_param_series(
    values: Sequence[Any], *, index: pd.Index | None = None, context: str
) -> pd.Series:
    """Build a lossless typed Series from dict-backed parameter values."""
    kinds: set[str] = set()
    has_null, int_in_range, int_exact_f64 = False, True, True
    out: list[Any] = []
    for val in values:
        if is_missing_scalar(val):
            has_null = True
            out.append(None)
        elif isinstance(val, bool | np.bool_):
            kinds.add("bool")
            out.append(bool(val))
        elif isinstance(val, int | np.integer):
            ival = int(val)
            kinds.add("int")
            int_in_range = int_in_range and (INT64_MIN <= ival <= INT64_MAX)
            int_exact_f64 = int_exact_f64 and (abs(ival) <= (1 << 53))
            out.append(ival)
        elif isinstance(val, float | np.floating):
            kinds.add("float")
            out.append(float(val))
        elif isinstance(val, str):
            kinds.add("str")
            out.append(val)
        else:
            kinds.add("vector" if _is_sequence_param(val) else "other")
            out.append(val)

    if not kinds or kinds in ({"vector"}, {"other"}):
        return pd.Series(out, dtype=object, index=index)
    if kinds == {"bool"}:
        return pd.Series(out, dtype=pd.BooleanDtype() if has_null else np.bool_, index=index)
    if kinds == {"int"}:
        dt: Any = (pd.Int64Dtype() if has_null else np.int64) if int_in_range else object
        return pd.Series(out, dtype=dt, index=index)
    if kinds <= {"int", "float"}:
        return pd.Series(out, dtype=np.float64 if int_exact_f64 else object, index=index)
    if kinds == {"str"}:
        return pd.Series(out, dtype=pd.StringDtype(), index=index)
    raise ValueError(f"Incompatible parameter value types ({sorted(kinds)}) for {context}.")


def _is_sequence_param(val: Any) -> bool:
    """Return True if ``val`` is a vector/list parameter rather than a scalar."""
    return isinstance(val, list | tuple | np.ndarray)


def _param_values_equal(a: Any, b: Any) -> bool:
    """Compare two extracted parameter values with ``NaN == NaN`` and logical list equality."""
    if isinstance(a, np.ndarray) and a.ndim == 0:
        a = a.item()
    if isinstance(b, np.ndarray) and b.ndim == 0:
        b = b.item()
    a_seq, b_seq = _is_sequence_param(a), _is_sequence_param(b)
    if a_seq or b_seq:
        if not (a_seq and b_seq):
            return False
        a_list = a.tolist() if isinstance(a, np.ndarray) else list(a)
        b_list = b.tolist() if isinstance(b, np.ndarray) else list(b)
        return len(a_list) == len(b_list) and all(
            _param_values_equal(x, y) for x, y in zip(a_list, b_list, strict=True)
        )
    a_na, b_na = is_missing_scalar(a), is_missing_scalar(b)
    if a_na or b_na:
        return a_na and b_na
    if isinstance(a, bool | np.bool_) or isinstance(b, bool | np.bool_):
        return isinstance(a, bool | np.bool_) and isinstance(b, bool | np.bool_) and bool(a) == bool(b)
    if isinstance(a, int | float | np.number) and isinstance(b, int | float | np.number):
        a_py: int | float = int(a) if isinstance(a, int | np.integer) else float(a)
        b_py: int | float = int(b) if isinstance(b, int | np.integer) else float(b)
        return bool(a_py == b_py)
    return type(a) is type(b) and bool(a == b)


def _find_first_group_mismatch(
    series: pd.Series, check_pos: NDArray[np.int64], ref_pos: NDArray[np.int64]
) -> int | None:
    """Return the first positional row in ``check_pos`` disagreeing with its group reference."""
    dtype = series.dtype
    if isinstance(dtype, pd.ArrowDtype):
        if pa.types.is_null(dtype.pyarrow_dtype):
            return None
        is_scalar = not pa.types.is_nested(dtype.pyarrow_dtype)
    else:
        is_scalar = isinstance(dtype, pd.StringDtype) or (
            pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_integer_dtype(dtype)
            or pd.api.types.is_float_dtype(dtype)
        )
    if is_scalar:
        cur_s = series.iloc[check_pos].reset_index(drop=True)
        ref_s = series.iloc[ref_pos].reset_index(drop=True)
        cur_na = cur_s.isna().to_numpy(dtype=np.bool_)
        ref_na = ref_s.isna().to_numpy(dtype=np.bool_)
        if pd.api.types.is_float_dtype(dtype):
            cur_na = cur_na | (cur_s != cur_s).fillna(False).to_numpy(dtype=np.bool_)
            ref_na = ref_na | (ref_s != ref_s).fillna(False).to_numpy(dtype=np.bool_)
        eq = (cur_s == ref_s).fillna(False).to_numpy(dtype=np.bool_)
        mismatch = (cur_na != ref_na) | (~cur_na & ~eq)
        if bool(np.any(mismatch)):
            return int(check_pos[int(np.flatnonzero(mismatch)[0])])
        return None

    col_values = series.tolist()
    for pos, rpos in zip(check_pos.tolist(), ref_pos.tolist(), strict=True):
        if not _param_values_equal(col_values[rpos], col_values[pos]):
            return int(pos)
    return None


def _check_aligned_group_invariants(
    gid_series: pd.Series,
    field_series: Mapping[str, pd.Series],
    *,
    class_label: str,
) -> tuple[pd.Index, NDArray[np.int64]]:
    """Validate aligned per-group invariant fields and return ``(unique_group_ids, first_pos)``."""
    n_cls = len(gid_series)
    codes_raw, uniques = pd.factorize(gid_series, sort=False)
    codes = np.asarray(codes_raw, dtype=np.int64)
    if n_cls > 0 and int(np.min(codes)) < 0:
        raise ValueError("components['group_id'] cannot contain null values.")
    if len(uniques) == n_cls:
        return uniques, np.arange(n_cls, dtype=np.int64)
    row_positions = np.arange(n_cls, dtype=np.int64)
    first_pos = np.full(len(uniques), n_cls, dtype=np.int64)
    np.minimum.at(first_pos, codes, row_positions)
    row_ref_positions = first_pos[codes]
    check_pos = np.flatnonzero(row_positions != row_ref_positions).astype(np.int64, copy=False)
    ref_pos = row_ref_positions[check_pos]
    for field_name, series in field_series.items():
        bad_pos = _find_first_group_mismatch(series, check_pos, ref_pos)
        if bad_pos is not None:
            gid = uniques[codes[bad_pos]]
            node_name = field_name.split(".", 1)[0]
            raise ValueError(
                f"Group-invariant parameter mismatch for node '{node_name}', "
                f"field '{field_name}', class '{class_label}', group_id '{gid}'."
            )
    return uniques, first_pos


def validate_group_invariant_params(
    components: pd.DataFrame,
    params_by_class: Mapping[str, pd.DataFrame],
    group_invariant_patterns: Mapping[str, Sequence[str]],
) -> None:
    """Verify every component sharing a ``group_id`` has identical invariant parameters.

    Parameters
    ----------
    components : pandas.DataFrame
        Active component metadata containing ``truth_id``, ``class_label``, ``group_id``.
    params_by_class : mapping of str to pandas.DataFrame
        Per-class parameter DataFrames indexed by ``truth_id``.
    group_invariant_patterns : mapping of str to sequence of str
        Exact or ``'<node>.*'`` patterns required to be constant per ``group_id``.
    """
    if len(components) == 0 or not group_invariant_patterns:
        return

    present_classes = set(components["class_label"].unique().tolist())
    for class_label, patterns in group_invariant_patterns.items():
        if class_label not in present_classes:
            continue
        if isinstance(patterns, str | bytes | bytearray):
            raise ValueError(
                f"group_invariant_params['{class_label}'] must be a sequence of strings, not str/bytes."
            )
        if not patterns:
            continue
        if class_label not in params_by_class:
            raise ValueError(
                f"Missing projected params DataFrame for class '{class_label}' required by "
                "group_invariant_params."
            )
        cls_params = params_by_class[class_label]
        if not cls_params.index.is_unique:
            raise ValueError(
                f"Projected params DataFrame for class '{class_label}' must have a unique truth_id index."
            )
        matched_fields = resolve_param_patterns(list(cls_params.columns), patterns, class_label=class_label)
        cls_comps = components.loc[components["class_label"] == class_label, ["truth_id", "group_id"]]
        n_cls = len(cls_comps)
        if n_cls < 2:
            continue

        cls_truth_ids = cls_comps["truth_id"].to_numpy(dtype=np.int64)
        if (
            len(cls_params) == n_cls
            and pd.api.types.is_integer_dtype(cls_params.index.dtype)
            and np.array_equal(cls_params.index.to_numpy(dtype=np.int64), cls_truth_ids)
        ):
            aligned_params = cls_params
        else:
            aligned_params = cls_params.loc[cls_truth_ids]

        _check_aligned_group_invariants(
            cls_comps["group_id"],
            {f: aligned_params[f] for f in matched_fields},
            class_label=class_label,
        )


def _flatten_lightcurve_positional(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a flattened light-curve DataFrame indexed by positional row ``0..len(frame)-1``."""
    lc_series = frame["lightcurve"].reset_index(drop=True)
    if not hasattr(lc_series, "nest"):
        raise ValueError("Input frame 'lightcurve' column must be a nested_pandas NestedSeries.")
    missing_lc = set(_REQUIRED_LC_COLUMNS) - set(lc_series.nest.columns)
    if missing_lc:
        raise ValueError(f"Nested 'lightcurve' column is missing required fields: {sorted(missing_lc)}.")
    if len(frame) == 0 or lc_series.nest.flat_length == 0:
        return _empty_frame(_LC_SCHEMA)
    # Extract only the 5 required columns; never touch flux, fluxerr, or is_saturated.
    cols = list(_REQUIRED_LC_COLUMNS)
    return lc_series.nest.to_flat(columns=cols)[cols]


def _resolve_arrow_concat_type(
    types: Sequence[pa.DataType], *, class_label: str, field_name: str
) -> pa.DataType:
    """Resolve a unified Arrow type across active parts (including list and dictionary widening)."""
    first_type = types[0]
    if all(pa.types.is_dictionary(t) for t in types):
        if len({t.value_type for t in types}) == 1 and len({t.ordered for t in types}) == 1:
            # Widen int8/int16 dictionary indices to int32 so cross-part/RG unification never overflows.
            idx_type = pa.int64() if any(t.index_type == pa.int64() for t in types) else pa.int32()
            return pa.dictionary(idx_type, first_type.value_type, ordered=first_type.ordered)
        raise ValueError(
            f"Incompatible cross-part Arrow dtypes for class '{class_label}' field '{field_name}': "
            f"{list(types)}."
        )
    if all(t == first_type for t in types):
        return first_type
    if (
        all(pa.types.is_list(t) or pa.types.is_fixed_size_list(t) or pa.types.is_large_list(t) for t in types)
        and len({t.value_type for t in types}) == 1
    ):
        val_type = first_type.value_type
        return (
            pa.large_list(val_type) if any(pa.types.is_large_list(t) for t in types) else pa.list_(val_type)
        )
    raise ValueError(
        f"Incompatible cross-part Arrow dtypes for class '{class_label}' field '{field_name}': {list(types)}."
    )


def _concat_param_series(
    parts_series: Sequence[pd.Series], *, truth_ids: NDArray[np.int64], class_label: str, field_name: str
) -> pd.Series:
    """Concatenate a parameter field across active parts with Arrow list and dictionary unification."""
    idx = pd.Index(truth_ids, name="truth_id")
    if len(parts_series) == 1:
        s0 = parts_series[0]
        if not (isinstance(s0.dtype, pd.ArrowDtype) and pa.types.is_dictionary(s0.dtype.pyarrow_dtype)):
            return s0.set_axis(idx)

    arrow_flags = [isinstance(s.dtype, pd.ArrowDtype) for s in parts_series]
    if any(arrow_flags) and not all(arrow_flags):
        raise ValueError(
            f"Class '{class_label}' field '{field_name}' mixes Arrow and dict params across parts."
        )

    if all(arrow_flags):
        arrays: list[pa.Array | pa.ChunkedArray] = [pa.array(s.array) for s in parts_series]
        target_type = _resolve_arrow_concat_type(
            [arr.type for arr in arrays], class_label=class_label, field_name=field_name
        )
        chunks: list[pa.Array] = []
        for arr in arrays:
            casted = arr if arr.type == target_type else pc.cast(arr, target_type)
            chunks.extend(casted.chunks if isinstance(casted, pa.ChunkedArray) else [casted])
        if pa.types.is_dictionary(target_type):
            combined: pa.Array = (
                pa.chunked_array(chunks, type=target_type).unify_dictionaries().combine_chunks()
            )
        else:
            combined = pa.concat_arrays(chunks)
        return pd.Series(combined, dtype=pd.ArrowDtype(combined.type), index=idx)

    return _build_dict_param_series(
        [val for series in parts_series for val in series.tolist()],
        index=idx,
        context=f"class '{class_label}' field '{field_name}'",
    )


def _normalize_class_inputs(
    class_inputs: Mapping[str, pd.DataFrame | Sequence[ClassRound]],
) -> dict[str, tuple[ClassRound, ...]]:
    """Validate and normalize per-class inputs to ``{class_label: tuple[ClassRound, ...]}``."""
    normalized: dict[str, tuple[ClassRound, ...]] = {}
    for class_label, raw_val in class_inputs.items():
        require_nonempty_str(class_label, name="class_label")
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


class _IngestedPart(NamedTuple):
    """Per-part ingestion output passed to class-level params projection."""

    part_idx: int
    frame: pd.DataFrame
    sorted_pos: NDArray[np.int64]
    truth_ids: NDArray[np.int64]
    comp_df: pd.DataFrame
    obs_df: pd.DataFrame
    raw_group_series: pd.Series | None
    group_val_kind: str | None


def _validate_and_sort_obs_arrays(
    obs_idx_vals: NDArray[np.int64],
    mjd_vals: NDArray[np.float64],
    flux_raw: NDArray[np.float64],
    filter_is_null: bool,
    comp_keys: NDArray[np.int64],
    *,
    class_label: str,
    part_idx: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Validate observations and return ``(sort_order, flux_sorted)`` by ``(comp_key, mjd, obs_idx)``."""
    if int(np.min(obs_idx_vals)) < 0:
        raise ValueError(f"Negative obs_idx in class '{class_label}' part {part_idx}.")
    if not np.all(np.isfinite(mjd_vals)):
        raise ValueError(f"Non-finite mjd in class '{class_label}' part {part_idx}.")
    if not np.all(np.isfinite(flux_raw)):
        raise ValueError(f"Non-finite flux_perfect in class '{class_label}' part {part_idx}.")
    if filter_is_null:
        raise ValueError(f"Null filter value in class '{class_label}' part {part_idx}.")
    if comp_keys.size > 1:
        pair_order = np.lexsort((obs_idx_vals, comp_keys))
        c_s, o_s = comp_keys[pair_order], obs_idx_vals[pair_order]
        if bool(np.any((c_s[1:] == c_s[:-1]) & (o_s[1:] == o_s[:-1]))):
            raise ValueError(
                f"Duplicate (component, obs_idx) observation in class '{class_label}' part {part_idx}."
            )
    obs_order = np.asarray(np.lexsort((obs_idx_vals, mjd_vals, comp_keys)), dtype=np.int64)
    flux_s = flux_raw[obs_order]
    flux_sorted = np.asarray(np.where(flux_s > 0.0, flux_s, 0.0), dtype=np.float64)
    return obs_order, flux_sorted


def _build_part_observations(
    sub_lc: pd.DataFrame,
    *,
    obs_idx_vals: NDArray[np.int64],
    obs_local: NDArray[np.int64],
    part_truth_ids: NDArray[np.int64],
    gid_series: pd.Series,
    ra_vals: NDArray[np.float64],
    dec_vals: NDArray[np.float64],
    class_label: str,
    part_idx: int,
) -> pd.DataFrame:
    """Validate filtered light-curve rows and build the sorted observations frame."""
    mjd_vals = coerce_float64_array(sub_lc["mjd"], name="mjd")
    flux_raw = coerce_float64_array(sub_lc["flux_perfect"], name="flux_perfect")
    obs_truth_ids = part_truth_ids[obs_local]
    obs_order, flux_sorted = _validate_and_sort_obs_arrays(
        obs_idx_vals,
        mjd_vals,
        flux_raw,
        bool(sub_lc["filter"].isna().any()),
        obs_truth_ids,
        class_label=class_label,
        part_idx=part_idx,
    )
    filter_vals = sub_lc["filter"].astype(pd.StringDtype()).reset_index(drop=True)
    obs_local_s = obs_local[obs_order]
    return pd.DataFrame(
        {
            "truth_id": obs_truth_ids[obs_order],
            "class_label": pd.Series(class_label, index=range(obs_order.size), dtype=pd.StringDtype()),
            "group_id": gid_series.iloc[obs_local_s].reset_index(drop=True),
            "ra": ra_vals[obs_local_s],
            "dec": dec_vals[obs_local_s],
            "obs_idx": obs_idx_vals[obs_order],
            "mjd": mjd_vals[obs_order],
            "filter": filter_vals.iloc[obs_order].reset_index(drop=True),
            "flux_perfect": flux_sorted,
        }
    )


class _ActivePartRows(NamedTuple):
    """Validated active component rows and filtered survey light curves for one part."""

    sub_lc: pd.DataFrame
    obs_idx_vals: NDArray[np.int64]
    obs_pos: NDArray[np.int64]
    sorted_pos: NDArray[np.int64]
    sorted_row_ids: NDArray[np.int64]
    ra_vals: NDArray[np.float64]
    dec_vals: NDArray[np.float64]


def _validate_required_outer_columns(
    col_names: Sequence[str] | pd.Index, *, class_label: str, part_idx: int
) -> None:
    """Validate required outer component columns are present in one input part."""
    missing_outer = _REQUIRED_OUTER_COLUMNS - set(col_names)
    if missing_outer:
        raise ValueError(
            f"Class '{class_label}' part {part_idx} is missing required columns: {sorted(missing_outer)}."
        )


def _validate_part_ids(all_ids: NDArray[np.int64], *, class_label: str, part_idx: int) -> None:
    """Validate component ``id`` values are non-negative and unique within one part."""
    if int(np.min(all_ids)) < 0:
        raise ValueError(f"Class '{class_label}' part {part_idx} contains negative 'id' values.")
    if np.unique(all_ids).size != all_ids.size:
        raise ValueError(f"Duplicate 'id' values in class '{class_label}' part {part_idx}.")


def _validate_ra_dec_arrays(
    ra_vals: NDArray[np.float64], dec_vals: NDArray[np.float64], *, class_label: str, part_idx: int
) -> None:
    """Validate sky coordinates are finite and declinations lie within ``[-90, 90]`` degrees."""
    if not (np.all(np.isfinite(ra_vals)) and np.all(np.isfinite(dec_vals))):
        raise ValueError(f"Non-finite ra/dec in class '{class_label}' part {part_idx}.")
    if bool(np.any((dec_vals < -90.0) | (dec_vals > 90.0))):
        raise ValueError(f"Out-of-range dec (not in [-90, 90]) in class '{class_label}'.")


def _resolve_class_param_fields(
    part_available_fields: Sequence[tuple[int, Sequence[str]]],
    *,
    class_label: str,
    req_param_pats: Sequence[str],
    req_inv_pats: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve and verify cross-part schema agreement for ``params`` and ``group_invariant_params``."""
    final_param_fields: tuple[str, ...] = ()
    final_inv_fields: tuple[str, ...] = ()
    if req_param_pats or req_inv_pats:
        for idx_p, (part_idx, avail) in enumerate(part_available_fields):
            p_fields = resolve_param_patterns(avail, req_param_pats, class_label=class_label)
            i_fields = resolve_param_patterns(avail, req_inv_pats, class_label=class_label)
            if idx_p == 0:
                final_param_fields, final_inv_fields = p_fields, i_fields
            elif p_fields != final_param_fields or i_fields != final_inv_fields:
                raise ValueError(
                    f"Cross-part params schema mismatch in class '{class_label}' at part {part_idx}."
                )
    return final_param_fields, final_inv_fields


def _select_active_part_rows(
    frame: pd.DataFrame, *, class_label: str, part_idx: int, target_survey: int
) -> _ActivePartRows | None:
    """Validate outer/light-curve keys and return sorted active rows for ``target_survey``."""
    _validate_required_outer_columns(frame.columns, class_label=class_label, part_idx=part_idx)
    if len(frame) == 0:
        return None

    flat_lc = _flatten_lightcurve_positional(frame)
    all_ids = series_to_int64(frame["id"], name="id")
    _validate_part_ids(all_ids, class_label=class_label, part_idx=part_idx)
    if len(flat_lc) == 0:
        return None

    lc_survey = series_to_int64(flat_lc["survey_idx"], name="survey_idx")
    lc_obs_idx = series_to_int64(flat_lc["obs_idx"], name="obs_idx")
    survey_mask = lc_survey == target_survey
    if not bool(np.any(survey_mask)):
        return None

    sub_lc = flat_lc.loc[survey_mask]
    obs_idx_vals = lc_obs_idx[survey_mask]
    obs_pos = np.asarray(sub_lc.index.to_numpy(), dtype=np.int64)
    active_pos = np.unique(obs_pos)

    active_row_ids = all_ids[active_pos]
    row_sort = np.argsort(active_row_ids, kind="mergesort")
    sorted_pos = active_pos[row_sort]
    sorted_row_ids = active_row_ids[row_sort]

    ra_vals = coerce_float64_array(frame["ra"].iloc[sorted_pos], name="ra")
    dec_vals = coerce_float64_array(frame["dec"].iloc[sorted_pos], name="dec")
    _validate_ra_dec_arrays(ra_vals, dec_vals, class_label=class_label, part_idx=part_idx)
    return _ActivePartRows(sub_lc, obs_idx_vals, obs_pos, sorted_pos, sorted_row_ids, ra_vals, dec_vals)


def _ingest_class_part(
    frame: pd.DataFrame,
    *,
    class_label: str,
    part_idx: int,
    target_survey: int,
    next_truth_id: int,
    group_col: str | None,
    r_prefix: str,
    s_prefix: str,
    round_ordinal: int,
    group_val_kind: str | None,
) -> _IngestedPart | None:
    """Validate and ingest one part DataFrame for a class, or return ``None`` if inactive."""
    active = _select_active_part_rows(
        frame, class_label=class_label, part_idx=part_idx, target_survey=target_survey
    )
    if active is None:
        return None

    n_active = active.sorted_pos.size
    part_truth_ids = np.arange(next_truth_id, next_truth_id + n_active, dtype=np.int64)

    raw_group_series: pd.Series | None = None
    if group_col is not None:
        raw_group_series = extract_params_columns(frame, [group_col], row_indices=active.sorted_pos)[
            group_col
        ]
        gid_series, group_val_kind = _format_group_ids_series(
            raw_group_series,
            r_prefix=r_prefix,
            expected_kind=group_val_kind,
            class_label=class_label,
            group_col=group_col,
        )
    else:
        gid_series = pd.Series(
            [f"{s_prefix}{round_ordinal + k}" for k in range(n_active)], dtype=pd.StringDtype()
        )

    pos_to_local = np.full(len(frame), -1, dtype=np.int64)
    pos_to_local[active.sorted_pos] = np.arange(n_active, dtype=np.int64)
    obs_local = pos_to_local[active.obs_pos]

    obs_df = _build_part_observations(
        active.sub_lc,
        obs_idx_vals=active.obs_idx_vals,
        obs_local=obs_local,
        part_truth_ids=part_truth_ids,
        gid_series=gid_series,
        ra_vals=active.ra_vals,
        dec_vals=active.dec_vals,
        class_label=class_label,
        part_idx=part_idx,
    )
    comp_df = pd.DataFrame(
        {
            "truth_id": part_truth_ids,
            "class_label": pd.Series(class_label, index=range(n_active), dtype=pd.StringDtype()),
            "part": np.full(n_active, part_idx, dtype=np.int64),
            "row": active.sorted_row_ids,
            "group_id": gid_series,
            "ra": active.ra_vals,
            "dec": active.dec_vals,
        }
    )
    return _IngestedPart(
        part_idx, frame, active.sorted_pos, part_truth_ids, comp_df, obs_df, raw_group_series, group_val_kind
    )


def _ingest_class_rounds(
    rounds: Sequence[ClassRound],
    *,
    class_label: str,
    target_survey: int,
    next_truth_id: int,
    group_col: str | None,
) -> tuple[list[_IngestedPart], int]:
    """Ingest all rounds and parts for one class, advancing ``truth_id`` monotonically."""
    active_parts: list[_IngestedPart] = []
    group_val_kind: str | None = None
    escaped_cls = _escape_class_label(class_label)
    part_counter = 0
    for round_idx, class_round in enumerate(rounds):
        round_ordinal = 0
        r_prefix, s_prefix = f"{escaped_cls}:r{round_idx}:", f"{escaped_cls}:s{round_idx}:"
        for frame in class_round.parts:
            part_idx = part_counter
            part_counter += 1
            part = _ingest_class_part(
                frame,
                class_label=class_label,
                part_idx=part_idx,
                target_survey=target_survey,
                next_truth_id=next_truth_id,
                group_col=group_col,
                r_prefix=r_prefix,
                s_prefix=s_prefix,
                round_ordinal=round_ordinal,
                group_val_kind=group_val_kind,
            )
            if part is None:
                continue
            n_active = part.truth_ids.size
            next_truth_id += n_active
            group_val_kind = part.group_val_kind
            if group_col is None:
                round_ordinal += n_active
            active_parts.append(part)
    return active_parts, next_truth_id


def _validate_group_cols_spec(
    group_cols: Mapping[str, str] | None,
    normalized_inputs: Mapping[str, Any],
) -> dict[str, str]:
    """Validate ``group_cols`` class keys and exact ``<node>.<param>`` names."""
    resolved: dict[str, str] = {}
    for cls_key, col_name in (group_cols or {}).items():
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
        resolved[cls_key] = exact_name
    return resolved


def _project_class_params(
    active_parts: Sequence[_IngestedPart],
    *,
    cls_truth_ids: NDArray[np.int64],
    class_label: str,
    group_col: str | None,
    req_param_pats: Sequence[str],
    req_inv_pats: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Resolve and concatenate projected and group-invariant params for one class."""
    part_avail = (
        [(p.part_idx, _get_param_field_names(p.frame, row_indices=p.sorted_pos)) for p in active_parts]
        if (req_param_pats or req_inv_pats)
        else []
    )
    final_param_fields, final_inv_fields = _resolve_class_param_fields(
        part_avail, class_label=class_label, req_param_pats=req_param_pats, req_inv_pats=req_inv_pats
    )

    combined_fields = tuple(sorted(set(final_param_fields) | set(final_inv_fields)))
    truth_index = pd.Index(cls_truth_ids, name="truth_id")
    if not combined_fields:
        return pd.DataFrame(index=truth_index), None

    fields_to_extract = [f for f in combined_fields if f != group_col]
    extracted_per_part: list[dict[str, pd.Series]] = []
    for part in active_parts:
        part_dict = (
            extract_params_columns(part.frame, fields_to_extract, row_indices=part.sorted_pos)
            if fields_to_extract
            else {}
        )
        if group_col is not None and part.raw_group_series is not None and group_col in combined_fields:
            part_dict[group_col] = part.raw_group_series
        extracted_per_part.append(part_dict)
    combined_cols = {
        f: _concat_param_series(
            [d[f] for d in extracted_per_part],
            truth_ids=cls_truth_ids,
            class_label=class_label,
            field_name=f,
        )
        for f in combined_fields
    }
    combined_df = pd.DataFrame(combined_cols, index=truth_index)
    inv_df = combined_df[list(final_inv_fields)] if final_inv_fields else None
    return combined_df[list(final_param_fields)], inv_df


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
        Per-class simulation outputs (single ``NestedFrame`` or sequence of ``ClassRound``).
    survey_idx : int, default 0
        Non-negative index of the target survey in the shared ``survey_info`` list.
    group_cols : mapping of str to str, optional
        Per-class exact ``'<node>.<param>'`` field name identifying physical systems.
    params : mapping of str to sequence of str, optional
        Per-class exact or ``'<node>.*'`` parameter patterns to project onto
        ``ComponentTable.params``.
    group_invariant_params : mapping of str to sequence of str, optional
        Per-class exact or ``'<node>.*'`` parameter patterns validated constant per
        ``group_id`` before spatial scene splitting.

    Returns
    -------
    ComponentTable
        Canonical per-survey component table, flattened observations, and projected params.
    """
    target_survey = require_int(survey_idx, name="survey_idx", min_val=0, exc_type=ValueError)
    normalized_inputs = _normalize_class_inputs(class_inputs)
    resolved_group_cols = _validate_group_cols_spec(group_cols, normalized_inputs)

    params_map, inv_map = params or {}, group_invariant_params or {}
    for map_name, pat_map in (("params", params_map), ("group_invariant_params", inv_map)):
        for cls_key, raw_pats in pat_map.items():
            if cls_key in normalized_inputs and isinstance(raw_pats, str | bytes | bytearray):
                raise ValueError(f"{map_name}['{cls_key}'] must be a sequence of strings, not str/bytes.")
    comp_chunks: list[pd.DataFrame] = []
    obs_chunks: list[pd.DataFrame] = []
    out_params: dict[str, pd.DataFrame] = {}
    check_params_for_inv: dict[str, pd.DataFrame] = {}
    next_truth_id = 0

    for class_label in sorted(normalized_inputs.keys()):
        group_col = resolved_group_cols.get(class_label)
        active_parts, next_truth_id = _ingest_class_rounds(
            normalized_inputs[class_label],
            class_label=class_label,
            target_survey=target_survey,
            next_truth_id=next_truth_id,
            group_col=group_col,
        )
        if not active_parts:
            continue

        comp_chunks.extend(p.comp_df for p in active_parts)
        obs_chunks.extend(p.obs_df for p in active_parts)
        cls_truth_ids = np.concatenate([p.truth_ids for p in active_parts])
        out_params[class_label], inv_df = _project_class_params(
            active_parts,
            cls_truth_ids=cls_truth_ids,
            class_label=class_label,
            group_col=group_col,
            req_param_pats=params_map.get(class_label, ()),
            req_inv_pats=inv_map.get(class_label, ()),
        )
        if inv_df is not None:
            check_params_for_inv[class_label] = inv_df

    if not comp_chunks:
        return ComponentTable(
            target_survey, _EMPTY_COMP_FRAME.copy(deep=True), _EMPTY_OBS_FRAME.copy(deep=True), {}
        )

    components_df = comp_chunks[0] if len(comp_chunks) == 1 else pd.concat(comp_chunks, ignore_index=True)
    observations_df = obs_chunks[0] if len(obs_chunks) == 1 else pd.concat(obs_chunks, ignore_index=True)

    if check_params_for_inv:
        validate_group_invariant_params(
            components_df,
            check_params_for_inv,
            {c: inv_map[c] for c in check_params_for_inv},
        )
    return ComponentTable(target_survey, components_df, observations_df, out_params)
