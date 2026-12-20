"""Three-pass out-of-core Parquet input re-sort workers, coordinator plan, and region loader."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
import struct
import tempfile
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from ._validation import coerce_float64_array, series_to_int64
from .components import (
    _REQUIRED_LC_COLUMNS,
    ComponentTable,
    _check_aligned_group_invariants,
    _check_arrow_struct_non_null,
    _concat_param_series,
    _escape_class_label,
    _format_group_ids_series,
    _resolve_arrow_concat_type,
    _resolve_class_param_fields,
    _take_arrow_struct_field,
    _validate_and_sort_obs_arrays,
    _validate_part_ids,
    _validate_ra_dec_arrays,
    _validate_required_outer_columns,
)
from .hats_io import SkyPartition

# Kept <= PyArrow's 1_048_576 row-group cap so each write_table call emits exactly one row group.
_PASS2_MAX_COMPONENTS_PER_RG: int = 65_536
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _FilePartSpec:
    """Descriptor identifying one ordered input Parquet part file for a class."""

    class_label: str
    round_idx: int
    part_idx: int
    part_seq: int
    path: Path
    group_col: str | None


@dataclass(frozen=True)
class _Pass1Task:
    """Picklable Pass 1 worker payload scanning minimal leaf columns of one Parquet part."""

    part_spec: _FilePartSpec
    survey_idx: int


@dataclass(frozen=True)
class _Pass1Result:
    """Compact Pass 1 summary of active rows, sky coords, group keys, and footer params types."""

    part_spec: _FilePartSpec
    sorted_pos: NDArray[np.int64]
    sorted_row_ids: NDArray[np.int64]
    ra_vals: NDArray[np.float64]
    dec_vals: NDArray[np.float64]
    raw_group_series: pd.Series | None
    params_field_types: dict[str, pa.DataType] | None


@dataclass(frozen=True)
class _Pass1Plan:
    """Coordinator plan linking Pass 1 outputs to scene grouping, HATS partitioning, and Pass 2."""

    active_results: tuple[_Pass1Result, ...]
    all_ra: NDArray[np.float64]
    all_dec: NDArray[np.float64]
    part_slices: dict[int, tuple[int, int]]
    round_ordinal_starts: dict[int, int]
    final_param_fields_by_class: dict[str, tuple[str, ...]]
    final_inv_fields_by_class: dict[str, tuple[str, ...]]
    param_target_types_by_class: dict[str, dict[str, pa.DataType]]
    multi_part_gids_by_seq: dict[int, frozenset[str]]


@dataclass(frozen=True)
class _Pass2Task:
    """Picklable Pass 2 worker payload writing one region-blocked slimmed temporary Parquet file."""

    part_spec: _FilePartSpec
    survey_idx: int
    sorted_pos: NDArray[np.int64]
    sorted_row_ids: NDArray[np.int64]
    ra_vals: NDArray[np.float64]
    dec_vals: NDArray[np.float64]
    truth_id_start: int
    scene_ids: NDArray[np.int64]
    comp_reg_offsets: NDArray[np.int64]
    comp_reg_ids: NDArray[np.int64]
    round_ordinal_start: int
    raw_group_series: pd.Series | None
    final_param_fields: tuple[str, ...]
    final_inv_fields: tuple[str, ...]
    param_target_types: dict[str, pa.DataType]
    multi_part_gids_in_part: frozenset[str]
    run_work_dir: Path


@dataclass(frozen=True)
class _Pass2Result:
    """Compact Pass 2 metadata mapping regions to row groups plus multi-part invariant digests."""

    part_seq: int
    class_label: str
    tmp_path: Path
    final_param_fields: tuple[str, ...]
    region_to_rgs: dict[int, tuple[int, ...]]
    part_multi_digests: dict[str, dict[str, bytes]]


@dataclass(frozen=True)
class _ParquetRegionSource:
    """Picklable Pass 3 descriptor pointing one region at its exact Pass 2 Parquet row groups."""

    survey_idx: int
    chunks: tuple[tuple[str, Path, tuple[str, ...], tuple[int, ...]], ...]


def _is_identity_indices(indices: NDArray[np.int64], length: int) -> bool:
    """Return True if ``indices`` is exactly ``0..length-1``."""
    return indices.size == length and (
        length == 0
        or (
            int(indices[0]) == 0
            and int(indices[-1]) == length - 1
            and bool(np.all(indices[1:] == indices[:-1] + 1))
        )
    )


def _concat_np(parts: Sequence[NDArray[Any]]) -> NDArray[Any]:
    """Return the sole NumPy array or concatenate multiple chunks."""
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _counts_to_offsets(counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """Convert segment ``counts`` to a CSR offset array of length ``len(counts) + 1``."""
    offsets = np.empty(counts.size + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return offsets


def _unique_spans(
    sorted_vals: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Return ``(uniq, starts, stops)`` index spans for a non-empty sorted 1D ``int64`` array."""
    uniq, starts = np.unique(sorted_vals, return_index=True)
    stops = np.empty_like(starts)
    stops[:-1], stops[-1] = starts[1:], sorted_vals.size
    return uniq, starts, stops


def _part_group_prefix(spec: _FilePartSpec) -> str:
    """Return the collision-free ``group_id`` prefix for one input Parquet part."""
    tag = "s" if spec.group_col is None else "r"
    return f"{_escape_class_label(spec.class_label)}:{tag}{spec.round_idx}:"


def _canonical_param_digest(value: Any) -> bytes:
    """Return a deterministic SHA-256 digest for a canonical Arrow ``.as_py()`` parameter value."""
    if value is None:
        return hashlib.sha256(b"NA").digest()
    if isinstance(value, bool):
        return hashlib.sha256(b"B1" if value else b"B0").digest()
    if isinstance(value, int):
        return hashlib.sha256(b"INT:" + str(value).encode("ascii")).digest()
    if isinstance(value, float):
        if math.isnan(value):
            return hashlib.sha256(b"NA").digest()
        return hashlib.sha256(b"FLT:" + struct.pack("!d", 0.0 if value == 0.0 else value)).digest()
    if isinstance(value, str):
        return hashlib.sha256(b"STR:" + value.encode("utf-8")).digest()
    if isinstance(value, bytes):
        return hashlib.sha256(b"BYT:" + value).digest()
    if isinstance(value, list | tuple):
        h = hashlib.sha256(b"SEQ:" + len(value).to_bytes(8, "big"))
        for item in value:
            h.update(_canonical_param_digest(item))
        return h.digest()
    raise TypeError(f"Unsupported non-canonical parameter value of type {type(value).__name__}.")


def _arrow_col_to_int64(col: pa.Array | pa.ChunkedArray, *, name: str) -> NDArray[np.int64]:
    """Validate non-null integral Arrow column and coerce to signed ``int64``."""
    return series_to_int64(pd.Series(col, dtype=pd.ArrowDtype(col.type)), name=name)


def _arrow_col_to_float64(col: pa.Array | pa.ChunkedArray, *, name: str) -> NDArray[np.float64]:
    """Coerce numeric Arrow column to ``float64`` rejecting booleans."""
    return coerce_float64_array(pd.Series(col, dtype=pd.ArrowDtype(col.type)), name=name)


def _validate_pass1_schema(
    arrow_schema: pa.Schema, *, class_label: str, part_idx: int
) -> dict[str, pa.DataType] | None:
    """Validate required outer/lightcurve Parquet footer columns and extract ``params`` field types."""
    _validate_required_outer_columns(arrow_schema.names, class_label=class_label, part_idx=part_idx)
    lc_type = arrow_schema.field("lightcurve").type
    if not pa.types.is_struct(lc_type):
        raise ValueError(
            f"Class '{class_label}' part {part_idx} 'lightcurve' column must be a struct, got {lc_type}."
        )
    lc_children = {field.name: field.type for field in lc_type}
    missing_lc = set(_REQUIRED_LC_COLUMNS) - set(lc_children)
    if missing_lc:
        raise ValueError(f"Nested 'lightcurve' column is missing required fields: {sorted(missing_lc)}.")
    for col_name in _REQUIRED_LC_COLUMNS:
        child_type = lc_children[col_name]
        if not (pa.types.is_list(child_type) or pa.types.is_large_list(child_type)):
            raise ValueError(
                f"Nested lightcurve field '{col_name}' must be a list/large_list, got {child_type}."
            )
    if "params" not in arrow_schema.names:
        return None
    params_type = arrow_schema.field("params").type
    if not pa.types.is_struct(params_type):
        return None
    return {field.name: field.type for field in params_type}


def _empty_pass1_result(
    part_spec: _FilePartSpec, params_field_types: dict[str, pa.DataType] | None
) -> _Pass1Result:
    """Return an empty ``_Pass1Result`` carrying footer ``params`` schema metadata."""
    return _Pass1Result(
        part_spec=part_spec,
        sorted_pos=np.empty(0, dtype=np.int64),
        sorted_row_ids=np.empty(0, dtype=np.int64),
        ra_vals=np.empty(0, dtype=np.float64),
        dec_vals=np.empty(0, dtype=np.float64),
        raw_group_series=None,
        params_field_types=params_field_types,
    )


def _find_active_positions_from_lc(lc_col: pa.ChunkedArray, *, survey_idx: int) -> NDArray[np.int64]:
    """Scan ``lightcurve.survey_idx`` chunk-by-chunk and return sorted active positional indices."""
    active_chunks: list[NDArray[np.int64]] = []
    row_offset = 0
    for lc_chunk in lc_col.chunks:
        if len(lc_chunk) == 0:
            continue
        sidx_list = pc.struct_field(lc_chunk, "survey_idx")
        flat_sidx_pa = pc.list_flatten(sidx_list)
        if len(flat_sidx_pa) > 0:
            flat_sidx = _arrow_col_to_int64(flat_sidx_pa, name="survey_idx")
            mask = flat_sidx == survey_idx
            if bool(np.any(mask)):
                parents = (
                    pc.list_parent_indices(sidx_list)
                    .to_numpy(zero_copy_only=False)
                    .astype(np.int64, copy=False)
                )
                active_chunks.append(np.unique(parents[mask]) + row_offset)
        row_offset += len(lc_chunk)
    return np.empty(0, dtype=np.int64) if not active_chunks else _concat_np(active_chunks)


def _read_parquet_columns(pf: pq.ParquetFile, columns: Sequence[str]) -> pa.Table:
    """Physically read ``columns`` from ``pf``, avoiding PyArrow's multi-RG nested-dict crash."""
    cols = list(columns)
    if pf.num_row_groups <= 1:
        return pf.read(columns=cols)
    # PyArrow 24 raises ArrowNotImplementedError in pf.read() on multi-RG files with nested dictionary leaves.
    return pa.concat_tables([pf.read_row_group(rg, columns=cols) for rg in range(pf.num_row_groups)])


def _run_pass1_task(task: _Pass1Task) -> _Pass1Result:
    """Physically read minimal Pass 1 leaf columns, filter to ``survey_idx``, and return summary."""
    spec = task.part_spec
    with pq.ParquetFile(spec.path) as pf:
        params_field_types = _validate_pass1_schema(
            pf.schema_arrow, class_label=spec.class_label, part_idx=spec.part_idx
        )
        if pf.metadata.num_rows == 0:
            return _empty_pass1_result(spec, params_field_types)

        t1 = _read_parquet_columns(pf, ["id", "lightcurve.survey_idx"])
        all_ids = _arrow_col_to_int64(t1["id"], name="id")
        _validate_part_ids(all_ids, class_label=spec.class_label, part_idx=spec.part_idx)

        active_pos = _find_active_positions_from_lc(t1["lightcurve"], survey_idx=task.survey_idx)
        if active_pos.size == 0:
            return _empty_pass1_result(spec, params_field_types)

        active_row_ids = all_ids[active_pos]
        row_sort = np.argsort(active_row_ids, kind="mergesort")
        sorted_pos = active_pos[row_sort]
        sorted_row_ids = active_row_ids[row_sort]
        del t1, all_ids, active_pos, active_row_ids

        cols2 = ["ra", "dec"]
        if spec.group_col is not None:
            if params_field_types is None or spec.group_col not in params_field_types:
                raise ValueError(
                    f"Required params field '{spec.group_col}' not found for class '{spec.class_label}'."
                )
            cols2.append(f"params.{spec.group_col}")

        t2 = _read_parquet_columns(pf, cols2)

    pa_pos = None if _is_identity_indices(sorted_pos, len(t2)) else pa.array(sorted_pos, type=pa.int64())
    ra_vals = _arrow_col_to_float64(t2["ra"] if pa_pos is None else pc.take(t2["ra"], pa_pos), name="ra")
    dec_vals = _arrow_col_to_float64(t2["dec"] if pa_pos is None else pc.take(t2["dec"], pa_pos), name="dec")
    _validate_ra_dec_arrays(ra_vals, dec_vals, class_label=spec.class_label, part_idx=spec.part_idx)

    raw_group_series: pd.Series | None = None
    if spec.group_col is not None:
        params_col = t2["params"]
        _check_arrow_struct_non_null(params_col, pa_pos)
        child_taken = _take_arrow_struct_field(params_col, spec.group_col, pa_pos)
        raw_group_series = pd.Series(child_taken, dtype=pd.ArrowDtype(child_taken.type))

    return _Pass1Result(
        part_spec=spec,
        sorted_pos=sorted_pos,
        sorted_row_ids=sorted_row_ids,
        ra_vals=ra_vals,
        dec_vals=dec_vals,
        raw_group_series=raw_group_series,
        params_field_types=params_field_types,
    )


def _resolve_class_parquet_params(
    cls_parts: Sequence[_Pass1Result],
    *,
    class_label: str,
    group_col: str | None,
    req_param_pats: Sequence[str],
    req_inv_pats: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, pa.DataType]]:
    """Resolve and unify Arrow ``params`` and ``group_invariant_params`` schemas across active parts."""
    part_avail: list[tuple[int, Sequence[str]]] = []
    if req_param_pats or req_inv_pats:
        for res in cls_parts:
            if res.params_field_types is None:
                raise ValueError("Input frame is missing required 'params' column.")
            part_avail.append((res.part_spec.part_idx, tuple(res.params_field_types.keys())))
    final_param_fields, resolved_inv_fields = _resolve_class_param_fields(
        part_avail, class_label=class_label, req_param_pats=req_param_pats, req_inv_pats=req_inv_pats
    )
    combined = tuple(sorted(set(final_param_fields) | set(resolved_inv_fields)))
    all_target_types: dict[str, pa.DataType] = {}
    for field_name in combined:
        part_types: list[pa.DataType] = []
        for res in cls_parts:
            assert res.params_field_types is not None
            part_types.append(res.params_field_types[field_name])
        all_target_types[field_name] = _resolve_arrow_concat_type(
            part_types, class_label=class_label, field_name=field_name
        )
    # Ungrouped classes have unique singleton group_ids, so skip Pass 2 invariant I/O after dtype checks.
    final_inv_fields = () if group_col is None else resolved_inv_fields
    kept = set(final_param_fields) | set(final_inv_fields)
    target_types = {f: all_target_types[f] for f in combined if f in kept}
    return final_param_fields, final_inv_fields, target_types


def _plan_single_class_parts(
    cls_parts: Sequence[_Pass1Result],
    *,
    class_label: str,
    next_truth_id: int,
    has_inv_fields: bool,
) -> tuple[int, dict[int, tuple[int, int]], dict[int, int], dict[int, frozenset[str]]]:
    """Assign ``truth_id`` slices, round ordinals, and multi-part group IDs for one active class."""
    group_col = cls_parts[0].part_spec.group_col
    track_multi = bool(has_inv_fields and len(cls_parts) >= 2)
    part_slices: dict[int, tuple[int, int]] = {}
    round_ordinal_starts: dict[int, int] = {}
    part_uniq_arrays: list[tuple[int, NDArray[Any]]] = []
    group_val_kind: str | None = None
    prev_round_idx = -1
    round_ordinal = 0

    for res in cls_parts:
        spec = res.part_spec
        if spec.round_idx != prev_round_idx:
            round_ordinal = 0
            prev_round_idx = spec.round_idx
        n_active = int(res.sorted_pos.size)
        part_slices[spec.part_seq] = (next_truth_id, next_truth_id + n_active)
        next_truth_id += n_active
        round_ordinal_starts[spec.part_seq] = round_ordinal

        if group_col is None:
            round_ordinal += n_active
        else:
            r_prefix = _part_group_prefix(spec)
            assert res.raw_group_series is not None
            gid_series, group_val_kind = _format_group_ids_series(
                res.raw_group_series,
                r_prefix=r_prefix,
                expected_kind=group_val_kind,
                class_label=class_label,
                group_col=group_col,
            )
            if track_multi:
                part_uniq_arrays.append((spec.part_seq, np.asarray(gid_series.unique(), dtype=object)))

    multi_by_seq: dict[int, frozenset[str]] = {}
    if track_multi:
        all_uniques = _concat_np([arr for _, arr in part_uniq_arrays])
        counts = pd.Series(all_uniques).value_counts(sort=False)
        multi_gids = set(counts.index[counts >= 2].tolist())
        if multi_gids:
            for part_seq, uniq_arr in part_uniq_arrays:
                if hit := multi_gids.intersection(uniq_arr.tolist()):
                    multi_by_seq[part_seq] = frozenset(hit)
    return next_truth_id, part_slices, round_ordinal_starts, multi_by_seq


def _prepare_pass1_plan(
    pass1_results: Sequence[_Pass1Result],
    *,
    params_map: Mapping[str, Sequence[str]],
    inv_map: Mapping[str, Sequence[str]],
) -> _Pass1Plan | None:
    """Assign global ``truth_id``s, unify class-wide Arrow param types, and locate multi-part groups."""
    sorted_results = sorted(pass1_results, key=lambda r: r.part_spec.part_seq)
    active_results = tuple(r for r in sorted_results if r.sorted_pos.size > 0)
    if not active_results:
        return None

    # active_results is already grouped by sorted class_label via part_seq, aligning with part_slices.
    by_class: dict[str, list[_Pass1Result]] = {}
    for res in active_results:
        by_class.setdefault(res.part_spec.class_label, []).append(res)

    part_slices: dict[int, tuple[int, int]] = {}
    round_ordinal_starts: dict[int, int] = {}
    final_param_fields_by_class: dict[str, tuple[str, ...]] = {}
    final_inv_fields_by_class: dict[str, tuple[str, ...]] = {}
    param_target_types_by_class: dict[str, dict[str, pa.DataType]] = {}
    multi_part_gids_by_seq: dict[int, frozenset[str]] = {}
    next_truth_id = 0

    for class_label, cls_parts in by_class.items():
        p_fields, i_fields, target_types = _resolve_class_parquet_params(
            cls_parts,
            class_label=class_label,
            group_col=cls_parts[0].part_spec.group_col,
            req_param_pats=params_map.get(class_label, ()),
            req_inv_pats=inv_map.get(class_label, ()),
        )
        final_param_fields_by_class[class_label] = p_fields
        final_inv_fields_by_class[class_label] = i_fields
        param_target_types_by_class[class_label] = target_types
        next_truth_id, c_slices, c_ords, c_multi = _plan_single_class_parts(
            cls_parts,
            class_label=class_label,
            next_truth_id=next_truth_id,
            has_inv_fields=bool(i_fields),
        )
        part_slices.update(c_slices)
        round_ordinal_starts.update(c_ords)
        multi_part_gids_by_seq.update(c_multi)

    return _Pass1Plan(
        active_results=active_results,
        all_ra=_concat_np([r.ra_vals for r in active_results]),
        all_dec=_concat_np([r.dec_vals for r in active_results]),
        part_slices=part_slices,
        round_ordinal_starts=round_ordinal_starts,
        final_param_fields_by_class=final_param_fields_by_class,
        final_inv_fields_by_class=final_inv_fields_by_class,
        param_target_types_by_class=param_target_types_by_class,
        multi_part_gids_by_seq=multi_part_gids_by_seq,
    )


def _build_scene_region_csr(
    partition: SkyPartition, *, n_scenes: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Build CSR ``(offsets, reg_ids)`` mapping each ``scene_id`` to ascending region indices."""
    pair_sids_list = [
        np.asarray(partition.region_scene_ids[reg], dtype=np.int64) for reg in partition.regions
    ]
    pair_regs_list = [
        np.full(sids.size, reg_idx, dtype=np.int64) for reg_idx, sids in enumerate(pair_sids_list)
    ]
    all_pair_sids = _concat_np(pair_sids_list)
    all_pair_regs = _concat_np(pair_regs_list)
    s_order = np.argsort(all_pair_sids, kind="mergesort")
    scene_reg_ids = all_pair_regs[s_order]
    scene_reg_offsets = _counts_to_offsets(np.bincount(all_pair_sids, minlength=n_scenes))
    return scene_reg_offsets, scene_reg_ids


def _build_pass2_tasks(
    plan: _Pass1Plan,
    *,
    component_scene_ids: NDArray[np.int64],
    partition: SkyPartition,
    survey_idx: int,
    run_work_dir: Path,
) -> list[_Pass2Task]:
    """Build compact CSR-replicated Pass 2 worker tasks for all active input parts."""
    n_scenes = int(np.max(component_scene_ids)) + 1
    scene_reg_offsets, scene_reg_ids = _build_scene_region_csr(partition, n_scenes=n_scenes)
    scene_reg_counts = np.diff(scene_reg_offsets)
    tasks: list[_Pass2Task] = []
    for res in plan.active_results:
        spec = res.part_spec
        start, stop = plan.part_slices[spec.part_seq]
        part_scene_ids = np.ascontiguousarray(component_scene_ids[start:stop])

        c_starts = scene_reg_offsets[part_scene_ids]
        c_counts = scene_reg_counts[part_scene_ids]
        comp_reg_offsets = _counts_to_offsets(c_counts)
        gather_idx = np.arange(int(comp_reg_offsets[-1]), dtype=np.int64) + np.repeat(
            c_starts - comp_reg_offsets[:-1], c_counts
        )
        tasks.append(
            _Pass2Task(
                part_spec=spec,
                survey_idx=survey_idx,
                sorted_pos=res.sorted_pos,
                sorted_row_ids=res.sorted_row_ids,
                ra_vals=res.ra_vals,
                dec_vals=res.dec_vals,
                truth_id_start=start,
                scene_ids=part_scene_ids,
                comp_reg_offsets=comp_reg_offsets,
                comp_reg_ids=scene_reg_ids[gather_idx],
                round_ordinal_start=plan.round_ordinal_starts[spec.part_seq],
                raw_group_series=res.raw_group_series,
                final_param_fields=plan.final_param_fields_by_class[spec.class_label],
                final_inv_fields=plan.final_inv_fields_by_class[spec.class_label],
                param_target_types=plan.param_target_types_by_class[spec.class_label],
                multi_part_gids_in_part=plan.multi_part_gids_by_seq.get(spec.part_seq, frozenset()),
                run_work_dir=run_work_dir,
            )
        )
    return tasks


def _is_valid_filter_leaf_type(val_type: pa.DataType) -> bool:
    """Return True if ``val_type`` is ``string``, ``large_string``, or string-valued ``dictionary``."""
    if pa.types.is_string(val_type) or pa.types.is_large_string(val_type):
        return True
    return bool(
        pa.types.is_dictionary(val_type)
        and (pa.types.is_string(val_type.value_type) or pa.types.is_large_string(val_type.value_type))
    )


def _extract_lc_chunk_observations(
    lc_chunk: pa.Array,
    *,
    local_offset: int,
    survey_idx: int,
    class_label: str,
    part_idx: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], pa.Array, bool]:
    """Validate one active non-empty ``lightcurve`` struct chunk and extract ``survey_idx`` observations."""
    mjd_l = pc.struct_field(lc_chunk, "mjd")
    flt_l = pc.struct_field(lc_chunk, "filter")
    flux_l = pc.struct_field(lc_chunk, "flux_perfect")
    sidx_l = pc.struct_field(lc_chunk, "survey_idx")
    oidx_l = pc.struct_field(lc_chunk, "obs_idx")

    if any(arr.null_count > 0 for arr in (mjd_l, flt_l, flux_l, sidx_l, oidx_l)):
        raise ValueError(f"Null lightcurve list in class '{class_label}' part {part_idx}.")
    len0 = pc.list_value_length(sidx_l)
    for other_l in (mjd_l, flt_l, flux_l, oidx_l):
        if not bool(pc.all(pc.equal(pc.list_value_length(other_l), len0)).as_py()):
            raise ValueError(f"Mismatched lightcurve list lengths in class '{class_label}' part {part_idx}.")

    # survey_idx was validated as non-null integral in Pass 1 for every row of this part.
    pa_mask = pc.equal(pc.list_flatten(sidx_l), survey_idx)
    parents = (
        pc.filter(pc.list_parent_indices(sidx_l), pa_mask)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64, copy=False)
    )
    oidx_vals = _arrow_col_to_int64(pc.filter(pc.list_flatten(oidx_l), pa_mask), name="obs_idx")
    mjd_vals = _arrow_col_to_float64(pc.filter(pc.list_flatten(mjd_l), pa_mask), name="mjd")
    flux_vals = _arrow_col_to_float64(pc.filter(pc.list_flatten(flux_l), pa_mask), name="flux_perfect")
    flt_filt = pc.filter(pc.list_flatten(flt_l), pa_mask)
    flt_has_null = flt_filt.null_count > 0
    flt_str = flt_filt if pa.types.is_string(flt_filt.type) else pc.cast(flt_filt, pa.string())
    return parents + local_offset, oidx_vals, mjd_vals, flux_vals, flt_str, flt_has_null


def _extract_and_pack_lightcurve(
    lc_col: pa.ChunkedArray,
    *,
    n_active: int,
    survey_idx: int,
    class_label: str,
    part_idx: int,
) -> tuple[pa.LargeListArray, pa.LargeListArray, pa.LargeListArray, pa.LargeListArray]:
    """Validate, filter, sort, and repack active light-curve arrays into four ``LargeListArray``s."""
    flt_val_type = lc_col.type.field("filter").type.value_type
    if not _is_valid_filter_leaf_type(flt_val_type):
        raise ValueError(
            f"Unsupported lightcurve 'filter' Arrow dtype {flt_val_type} "
            f"in class '{class_label}' part {part_idx}."
        )
    comp_parts: list[NDArray[np.int64]] = []
    oidx_parts: list[NDArray[np.int64]] = []
    mjd_parts: list[NDArray[np.float64]] = []
    flux_parts: list[NDArray[np.float64]] = []
    flt_parts: list[pa.Array] = []
    filter_has_null = False
    local_offset = 0

    for lc_chunk in lc_col.chunks:
        if len(lc_chunk) == 0:
            continue
        comp_p, oidx_p, mjd_p, flux_p, flt_p, flt_null = _extract_lc_chunk_observations(
            lc_chunk,
            local_offset=local_offset,
            survey_idx=survey_idx,
            class_label=class_label,
            part_idx=part_idx,
        )
        comp_parts.append(comp_p)
        oidx_parts.append(oidx_p)
        mjd_parts.append(mjd_p)
        flux_parts.append(flux_p)
        flt_parts.append(flt_p)
        filter_has_null = filter_has_null or flt_null
        local_offset += len(lc_chunk)

    flat_comp = _concat_np(comp_parts)
    obs_idx_vals = _concat_np(oidx_parts)
    mjd_vals = _concat_np(mjd_parts)
    flux_raw = _concat_np(flux_parts)
    flat_flt = flt_parts[0] if len(flt_parts) == 1 else pa.concat_arrays(flt_parts)

    obs_order, flux_sorted = _validate_and_sort_obs_arrays(
        obs_idx_vals,
        mjd_vals,
        flux_raw,
        filter_has_null,
        flat_comp,
        class_label=class_label,
        part_idx=part_idx,
    )
    offsets_np = _counts_to_offsets(np.bincount(flat_comp, minlength=n_active))
    offsets_pa = pa.array(offsets_np, type=pa.int64())
    flt_sorted = pc.take(flat_flt, pa.array(obs_order, type=pa.int64()))
    return (
        pa.LargeListArray.from_arrays(offsets_pa, pa.array(obs_idx_vals[obs_order], type=pa.int64())),
        pa.LargeListArray.from_arrays(offsets_pa, pa.array(mjd_vals[obs_order], type=pa.float64())),
        pa.LargeListArray.from_arrays(offsets_pa, flt_sorted),
        pa.LargeListArray.from_arrays(offsets_pa, pa.array(flux_sorted, type=pa.float64())),
    )


def _extract_and_validate_pass2_params(
    task: _Pass2Task,
    tbl: pa.Table,
    *,
    pa_pos: pa.Array | None,
    fields_to_read: Sequence[str],
    gid_series: pd.Series | None,
) -> tuple[dict[str, pa.Array | pa.ChunkedArray], dict[str, dict[str, bytes]]]:
    """Cast projected ``params`` to class-wide types, check invariants, and hash multi-part IDs."""
    spec = task.part_spec
    param_arrays: dict[str, pa.Array | pa.ChunkedArray] = {}

    if fields_to_read:
        params_col = tbl["params"]
        _check_arrow_struct_non_null(params_col, pa_pos)
        for field_name in fields_to_read:
            param_arrays[field_name] = _take_arrow_struct_field(
                params_col,
                field_name,
                pa_pos,
                target_type=task.param_target_types[field_name],
            )

    if spec.group_col is not None and spec.group_col in task.param_target_types:
        assert task.raw_group_series is not None
        g_arr: pa.Array | pa.ChunkedArray = pa.array(task.raw_group_series.array)
        target_type = task.param_target_types[spec.group_col]
        param_arrays[spec.group_col] = g_arr if g_arr.type == target_type else pc.cast(g_arr, target_type)

    part_multi_digests: dict[str, dict[str, bytes]] = {}
    if task.final_inv_fields:
        assert gid_series is not None
        uniques, first_pos = _check_aligned_group_invariants(
            gid_series,
            {
                f: pd.Series(param_arrays[f], dtype=pd.ArrowDtype(param_arrays[f].type))
                for f in task.final_inv_fields
            },
            class_label=spec.class_label,
        )
        if task.multi_part_gids_in_part:
            for uniq_idx, gid_val in enumerate(uniques.tolist()):
                gid_str = str(gid_val)
                if gid_str in task.multi_part_gids_in_part:
                    pos0 = int(first_pos[uniq_idx])
                    part_multi_digests[gid_str] = {
                        f: _canonical_param_digest(param_arrays[f][pos0].as_py())
                        for f in task.final_inv_fields
                    }
    return param_arrays, part_multi_digests


def _compact_rg_dictionaries(rg_table: pa.Table) -> pa.Table:
    """Compact unordered dictionary columns in ``rg_table`` to entries referenced by this row group."""
    for col_idx, field in enumerate(rg_table.schema):
        if pa.types.is_dictionary(field.type) and not field.type.ordered:
            col = rg_table.column(col_idx).combine_chunks()
            compacted = pc.dictionary_encode(col.dictionary_decode()).cast(field.type)
            rg_table = rg_table.set_column(col_idx, field, compacted)
    return rg_table


def _write_region_blocked_parquet(
    slim_table: pa.Table,
    *,
    comp_reg_offsets: NDArray[np.int64],
    comp_reg_ids: NDArray[np.int64],
    run_work_dir: Path,
    part_seq: int,
) -> tuple[Path, dict[int, tuple[int, ...]]]:
    """Replicate ``slim_table`` via CSR and atomically write region-isolated Parquet row groups."""
    n_active = len(slim_table)
    rep_row_idx = np.repeat(np.arange(n_active, dtype=np.int64), np.diff(comp_reg_offsets))
    order = np.lexsort((rep_row_idx, comp_reg_ids))
    ord_row_idx = rep_row_idx[order]
    ord_reg_idx = comp_reg_ids[order]

    final_path = run_work_dir / f"part_{part_seq:06d}.parquet"
    tmp_path = run_work_dir / f".part_{part_seq:06d}.parquet.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    region_to_rgs: dict[int, tuple[int, ...]] = {}
    rg_counter = 0

    try:
        with pq.ParquetWriter(tmp_path, slim_table.schema) as writer:
            uniq_regs, reg_starts, reg_stops = _unique_spans(ord_reg_idx)
            for reg_id, r_start, r_stop in zip(
                uniq_regs.tolist(), reg_starts.tolist(), reg_stops.tolist(), strict=True
            ):
                rgs: list[int] = []
                for c_start in range(int(r_start), int(r_stop), _PASS2_MAX_COMPONENTS_PER_RG):
                    c_stop = min(c_start + _PASS2_MAX_COMPONENTS_PER_RG, int(r_stop))
                    chunk_rows = ord_row_idx[c_start:c_stop]
                    rg_table = _compact_rg_dictionaries(
                        slim_table
                        if _is_identity_indices(chunk_rows, n_active)
                        else slim_table.take(pa.array(chunk_rows, type=pa.int64()))
                    )
                    writer.write_table(rg_table, row_group_size=len(rg_table))
                    rgs.append(rg_counter)
                    rg_counter += 1
                region_to_rgs[int(reg_id)] = tuple(rgs)
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return final_path, region_to_rgs


def _run_pass2_task(task: _Pass2Task) -> _Pass2Result:
    """Physically project Pass 2 columns, validate invariants, replicate scenes, and write temp file."""
    spec = task.part_spec
    n_active = int(task.sorted_pos.size)
    group_prefix = _part_group_prefix(spec)
    truth_ids = np.arange(task.truth_id_start, task.truth_id_start + n_active, dtype=np.int64)
    fields_to_read = [f for f in task.param_target_types if f != spec.group_col]

    with pq.ParquetFile(spec.path) as pf:
        cols = [f"lightcurve.{c}" for c in _REQUIRED_LC_COLUMNS] + [f"params.{f}" for f in fields_to_read]
        tbl = _read_parquet_columns(pf, cols)
    pa_pos = (
        None
        if _is_identity_indices(task.sorted_pos, len(tbl))
        else pa.array(task.sorted_pos, type=pa.int64())
    )

    lc_col = tbl["lightcurve"] if pa_pos is None else pc.take(tbl["lightcurve"], pa_pos)
    lc_obs_idx, lc_mjd, lc_filter, lc_flux = _extract_and_pack_lightcurve(
        lc_col,
        n_active=n_active,
        survey_idx=task.survey_idx,
        class_label=spec.class_label,
        part_idx=spec.part_idx,
    )

    gid_series: pd.Series | None = None
    if spec.group_col is not None:
        assert task.raw_group_series is not None
        gid_series, _ = _format_group_ids_series(
            task.raw_group_series,
            r_prefix=group_prefix,
            expected_kind=None,
            class_label=spec.class_label,
            group_col=spec.group_col,
        )
        gid_pa = pa.array(gid_series, type=pa.string())
    else:
        gid_pa = pa.array(
            [f"{group_prefix}{task.round_ordinal_start + k}" for k in range(n_active)],
            type=pa.string(),
        )

    param_arrays, part_multi_digests = _extract_and_validate_pass2_params(
        task,
        tbl,
        pa_pos=pa_pos,
        fields_to_read=fields_to_read,
        gid_series=gid_series,
    )

    slim_cols: dict[str, Any] = {
        "truth_id": pa.array(truth_ids, type=pa.int64()),
        "part": pa.array(np.full(n_active, spec.part_idx, dtype=np.int64), type=pa.int64()),
        "row": pa.array(task.sorted_row_ids, type=pa.int64()),
        "group_id": gid_pa,
        "ra": pa.array(task.ra_vals, type=pa.float64()),
        "dec": pa.array(task.dec_vals, type=pa.float64()),
        "scene_id": pa.array(task.scene_ids, type=pa.int64()),
        "lc_obs_idx": lc_obs_idx,
        "lc_mjd": lc_mjd,
        "lc_filter": lc_filter,
        "lc_flux_perfect": lc_flux,
    }
    for k, field_name in enumerate(task.final_param_fields):
        slim_cols[f"param_{k}"] = param_arrays[field_name]
    slim_table = pa.table(slim_cols)

    final_path, region_to_rgs = _write_region_blocked_parquet(
        slim_table,
        comp_reg_offsets=task.comp_reg_offsets,
        comp_reg_ids=task.comp_reg_ids,
        run_work_dir=task.run_work_dir,
        part_seq=spec.part_seq,
    )
    return _Pass2Result(
        part_seq=spec.part_seq,
        class_label=spec.class_label,
        tmp_path=final_path,
        final_param_fields=task.final_param_fields,
        region_to_rgs=region_to_rgs,
        part_multi_digests=part_multi_digests,
    )


def _verify_cross_part_digests(pass2_results: Sequence[_Pass2Result]) -> None:
    """Verify multi-part ``group_invariant_params`` SHA-256 digests agree across all active parts."""
    ref_digests: dict[tuple[str, str], dict[str, bytes]] = {}
    for res in sorted(pass2_results, key=lambda r: r.part_seq):
        for gid, digests in res.part_multi_digests.items():
            key = (res.class_label, gid)
            ref = ref_digests.get(key)
            if ref is None:
                ref_digests[key] = digests
                continue
            for field_name, digest in digests.items():
                if digest != ref[field_name]:
                    node_name = field_name.split(".", 1)[0]
                    raise ValueError(
                        f"Group-invariant parameter mismatch for node '{node_name}', "
                        f"field '{field_name}', class '{res.class_label}', group_id '{gid}'."
                    )


def _build_region_sources(
    pass2_results: Sequence[_Pass2Result], *, n_regions: int, survey_idx: int
) -> list[_ParquetRegionSource]:
    """Invert Pass 2 ``region_to_rgs`` maps into per-region ``_ParquetRegionSource``s in one pass."""
    per_region: list[list[tuple[str, Path, tuple[str, ...], tuple[int, ...]]]] = [
        [] for _ in range(n_regions)
    ]
    for res in sorted(pass2_results, key=lambda r: r.part_seq):
        for reg_idx, rg_indices in res.region_to_rgs.items():
            per_region[reg_idx].append((res.class_label, res.tmp_path, res.final_param_fields, rg_indices))
    return [_ParquetRegionSource(survey_idx=survey_idx, chunks=tuple(chunks)) for chunks in per_region]


def _unpack_region_chunk_observations(
    tbl: pa.Table,
    *,
    tids: NDArray[np.int64],
    gids: pd.Series,
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    class_label: str,
) -> pd.DataFrame:
    """Unpack ``lc_*`` ``LargeListArray`` columns from one Pass 3 chunk into canonical observations."""
    oidx_col = tbl["lc_obs_idx"].combine_chunks()
    parents = pc.list_parent_indices(oidx_col).to_numpy(zero_copy_only=False)
    n_obs = parents.size
    return pd.DataFrame(
        {
            "truth_id": tids[parents],
            "class_label": pd.Series(class_label, index=range(n_obs), dtype=pd.StringDtype()),
            "group_id": gids.iloc[parents].reset_index(drop=True),
            "ra": ra[parents],
            "dec": dec[parents],
            "obs_idx": pc.list_flatten(oidx_col).to_numpy(zero_copy_only=False),
            "mjd": pc.list_flatten(tbl["lc_mjd"].combine_chunks()).to_numpy(zero_copy_only=False),
            "filter": pd.Series(
                pc.list_flatten(tbl["lc_filter"].combine_chunks()), dtype=pd.ArrowDtype(pa.string())
            ).astype(pd.StringDtype()),
            "flux_perfect": pc.list_flatten(tbl["lc_flux_perfect"].combine_chunks()).to_numpy(
                zero_copy_only=False
            ),
        }
    )


def _reconstruct_scene_entries(
    sid_chunks: Sequence[NDArray[np.int64]], tid_chunks: Sequence[NDArray[np.int64]]
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Group ``(scene_id, truth_id)`` chunks into canonical ascending scene entry tuples."""
    all_sids = _concat_np(sid_chunks)
    all_tids = _concat_np(tid_chunks)
    s_order = np.lexsort((all_tids, all_sids))
    s_sids, s_tids = all_sids[s_order], all_tids[s_order]
    uniq_sids, starts, stops = _unique_spans(s_sids)
    return tuple(
        (int(sid), tuple(s_tids[int(st) : int(en)].tolist()))
        for sid, st, en in zip(uniq_sids.tolist(), starts.tolist(), stops.tolist(), strict=True)
    )


def _concat_region_params(
    cls_tids_chunks: Mapping[str, Sequence[NDArray[np.int64]]],
    cls_param_fields: Mapping[str, tuple[str, ...]],
    cls_param_series: Mapping[str, Mapping[str, Sequence[pd.Series]]],
) -> dict[str, pd.DataFrame]:
    """Concatenate per-class projected parameter Series across all chunks touching one region."""
    out_params: dict[str, pd.DataFrame] = {}
    for class_label, tids_list in cls_tids_chunks.items():
        cls_tids = _concat_np(tids_list)
        truth_index = pd.Index(cls_tids, name="truth_id")
        out_params[class_label] = pd.DataFrame(
            {
                f: _concat_param_series(
                    cls_param_series[class_label][f],
                    truth_ids=cls_tids,
                    class_label=class_label,
                    field_name=f,
                )
                for f in cls_param_fields[class_label]
            },
            index=truth_index,
        )
    return out_params


def _load_region_component_table(
    source: _ParquetRegionSource,
) -> tuple[ComponentTable, tuple[tuple[int, tuple[int, ...]], ...]]:
    """Read one region's exact Pass 2 row groups and reconstruct ``(ComponentTable, scene_entries)``."""
    comp_chunks: list[pd.DataFrame] = []
    obs_chunks: list[pd.DataFrame] = []
    sid_chunks: list[NDArray[np.int64]] = []
    tid_chunks: list[NDArray[np.int64]] = []
    cls_tids_chunks: dict[str, list[NDArray[np.int64]]] = {}
    cls_param_fields: dict[str, tuple[str, ...]] = {}
    cls_param_series: dict[str, dict[str, list[pd.Series]]] = {}

    for class_label, tmp_path, param_fields, rg_indices in source.chunks:
        with pq.ParquetFile(tmp_path) as pf:
            tbl = pf.read_row_groups(list(rg_indices))
        tids = tbl["truth_id"].to_numpy(zero_copy_only=False)
        parts = tbl["part"].to_numpy(zero_copy_only=False)
        rows = tbl["row"].to_numpy(zero_copy_only=False)
        gids = pd.Series(tbl["group_id"], dtype=pd.ArrowDtype(pa.string())).astype(pd.StringDtype())
        ra = tbl["ra"].to_numpy(zero_copy_only=False)
        dec = tbl["dec"].to_numpy(zero_copy_only=False)
        sids = tbl["scene_id"].to_numpy(zero_copy_only=False)

        comp_chunks.append(
            pd.DataFrame(
                {
                    "truth_id": tids,
                    "class_label": pd.Series(class_label, index=range(tids.size), dtype=pd.StringDtype()),
                    "part": parts,
                    "row": rows,
                    "group_id": gids,
                    "ra": ra,
                    "dec": dec,
                }
            )
        )
        obs_chunks.append(
            _unpack_region_chunk_observations(
                tbl, tids=tids, gids=gids, ra=ra, dec=dec, class_label=class_label
            )
        )
        sid_chunks.append(sids)
        tid_chunks.append(tids)
        cls_tids_chunks.setdefault(class_label, []).append(tids)
        cls_param_fields[class_label] = param_fields
        cls_fields_map = cls_param_series.setdefault(class_label, {f: [] for f in param_fields})
        for k, field_name in enumerate(param_fields):
            p_col = tbl[f"param_{k}"]
            cls_fields_map[field_name].append(pd.Series(p_col, dtype=pd.ArrowDtype(p_col.type)))

    components_df = comp_chunks[0] if len(comp_chunks) == 1 else pd.concat(comp_chunks, ignore_index=True)
    observations_df = obs_chunks[0] if len(obs_chunks) == 1 else pd.concat(obs_chunks, ignore_index=True)
    out_params = _concat_region_params(cls_tids_chunks, cls_param_fields, cls_param_series)
    return (
        ComponentTable(source.survey_idx, components_df, observations_df, out_params),
        _reconstruct_scene_entries(sid_chunks, tid_chunks),
    )


def _safe_dir_token(raw: str, fallback: str) -> str:
    """Return an alphanumeric/hyphen/underscore filename token derived from ``raw``."""
    return "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in raw) or fallback


@contextmanager
def _survey_work_dir(
    work_dir: Path | None,
    *,
    output_path: Path | None,
    survey_name: str,
) -> Iterator[Path]:
    """Create and clean up a run-scoped temporary scratch directory for one survey re-sort."""
    safe_survey = _safe_dir_token(survey_name, "survey")
    prefix = f"emulynx_work_{safe_survey}_"
    parent: Path | None = None
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        parent = work_dir
    elif output_path is not None:
        out_abs = output_path.absolute()
        out_abs.parent.mkdir(parents=True, exist_ok=True)
        parent = out_abs.parent
        prefix = f".emulynx_work_{_safe_dir_token(out_abs.name, 'out')}_{safe_survey}_"

    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=parent)).absolute()
    had_exc = False
    try:
        yield run_dir
    except BaseException:
        had_exc = True
        raise
    finally:
        try:
            shutil.rmtree(run_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            if had_exc:
                _LOGGER.warning("Failed to remove temporary work_dir '%s': %s", run_dir, exc)
            else:
                raise
