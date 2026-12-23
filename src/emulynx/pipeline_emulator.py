"""PipelineEmulator: 6-rule build-time validation, compatibility checks, and stage-block execution."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    _isin_sorted_int64,
    _sorted_run_spans,
    coerce_float64_array,
    coerce_int64_array,
    has_default_range_index,
    normalize_str_mapping,
    normalize_str_tuple,
    require_float,
    require_int,
    series_to_int64,
)
from .batch import (
    _UNSET,
    DEFAULT_BATCH_MAX_OBS,
    BatchContext,
    BatchWorkspace,
    _lookup_band_kappa,
    _validate_diff_noise_factor,
    _VisitMetaCache,
)
from .components import _EMPTY_OBS_FRAME, ComponentTable, _SceneTableSlicer
from .exceptions import CompatibilityError, PipelineOrderError
from .sampler import KeyedSampler, check_psf_sigma_compatibility, compute_psf_sigma
from .stages import SceneStage, Stage, _validate_obstable_float_col
from .workspace import (
    FRAMEWORK_PROVIDED_PRODUCTS,
    FRAMEWORK_READONLY_PRODUCTS,
    STANDARD_CORE_COLUMNS,
    STANDARD_PRODUCTS,
    ColumnSpec,
    GaussianPSFModel,
    ProductLifetime,
    ProductSpec,
    SceneContext,
    SceneHistory,
    VisitContext,
    Workspace,
    _apply_obj_coord_fill,
    _extract_nonnull_int64,
    _missing_coord_mask,
    _PendingPayload,
)

__all__ = [
    "PipelineEmulator",
    "SceneExecutionResult",
    "StageBlock",
]

_ROW_KIND_TO_PRODUCT: dict[str, str] = {
    "detection": "detections",
    "forced": "forced",
    "object": "objects",
}


@dataclass(frozen=True)
class StageBlock:
    """Contiguous execution block partitioned from ``PipelineEmulator.stages[1:]``.

    Attributes
    ----------
    kind : {'scene', 'visit'}
        ``'scene'`` holds one per-scene stage; ``'visit'`` holds a maximal contiguous
        run of per-visit stages sharing one chronological visit loop.
    stages : tuple of (int, Stage)
        Ordered ``(stage_index, stage)`` pairs belonging to this block.
    """

    kind: Literal["scene", "visit"]
    stages: tuple[tuple[int, Stage], ...]


@dataclass(frozen=True)
class _StageMeta:
    """Slim, stdlib-picklable runtime metadata for one non-scene stage."""

    reads: frozenset[str]
    writes: frozenset[str]
    nested_specs: dict[str, ColumnSpec]
    on_demand: bool


@dataclass(frozen=True)
class _StageBuildRecord:
    """Intermediate normalized build-time metadata for one non-scene stage."""

    idx: int
    stage: Stage
    scope: Literal["scene", "visit"]
    meta: _StageMeta
    write_specs: list[ProductSpec]
    resolved_cols: list[ColumnSpec]
    provides_cols: dict[str, tuple[str, ...]]
    reads_cols: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class SceneExecutionResult:
    """Per-scene outputs collected after executing all stage blocks in ``PipelineEmulator``.

    Attributes
    ----------
    scene_id : int
        Survey-level scene identifier assigned by ``SceneStage``.
    components : ComponentTable
        Scene's active components, observations, and projected parameters.
    objects : pandas.DataFrame or None
        Final ``work["objects"]`` table, or ``None`` if no stage wrote ``objects``.
    detection_links : pandas.DataFrame or None
        Optional ``work["detection_links"]`` mapping ``(history_det_idx, local_object_id)``.
    history : SceneHistory
        Archived detections and forced-photometry rows across all completed visits.
    nested_rows : dict of str to list of pandas.DataFrame
        Accumulated per-table rows appended via ``work.add_nested_rows``.
    deferred_payloads : list of _PendingPayload
        Surviving scene deferred payloads awaiting region border filtering and
        ``object_id`` resolution in ``schema.assemble_region_output``.
    """

    scene_id: int
    components: ComponentTable
    objects: pd.DataFrame | None
    detection_links: pd.DataFrame | None
    history: SceneHistory
    nested_rows: dict[str, list[pd.DataFrame]]
    deferred_payloads: list[_PendingPayload]


def _stage_label(stage_index: int, stage: Stage) -> str:
    """Format a clear stage identifier for validation error messages."""
    return f"{stage.__class__.__name__} (stage {stage_index})"


def _normalize_stage_writes(
    st: Stage,
    label: str,
    product_lifetimes: dict[str, ProductLifetime],
) -> tuple[list[ProductSpec], set[str]]:
    """Validate a stage's ``writes`` sequence and update ``product_lifetimes``."""
    if isinstance(st.writes, str | bytes) or not isinstance(st.writes, Sequence):
        raise PipelineOrderError(f"{label}: 'writes' must be a sequence of product names or ProductSpec.")
    write_specs: list[ProductSpec] = []
    seen_writes: set[str] = set()
    for entry in st.writes:
        if isinstance(entry, str):
            if entry not in STANDARD_PRODUCTS:
                raise PipelineOrderError(
                    f"{label} declares non-standard product {entry!r} as a plain string in 'writes'; "
                    "wrap custom products in ProductSpec(name, lifetime='visit'|'scene')."
                )
            spec = STANDARD_PRODUCTS[entry]
        elif isinstance(entry, ProductSpec):
            if entry.name in STANDARD_PRODUCTS and entry.lifetime != STANDARD_PRODUCTS[entry.name].lifetime:
                std_life = STANDARD_PRODUCTS[entry.name].lifetime
                raise PipelineOrderError(
                    f"{label} declares standard product {entry.name!r} with lifetime {entry.lifetime!r}, "
                    f"conflicting with standard lifetime {std_life!r}."
                )
            spec = entry
        else:
            raise PipelineOrderError(
                f"{label}: 'writes' entries must be str or ProductSpec, got {type(entry).__name__}."
            )
        if spec.name in FRAMEWORK_READONLY_PRODUCTS:
            raise PipelineOrderError(f"{label} cannot write read-only framework product {spec.name!r}.")
        if spec.name in product_lifetimes and product_lifetimes[spec.name] != spec.lifetime:
            raise PipelineOrderError(
                f"{label} declares custom product {spec.name!r} with lifetime {spec.lifetime!r}, "
                f"conflicting with previously declared lifetime {product_lifetimes[spec.name]!r}."
            )
        product_lifetimes[spec.name] = spec.lifetime
        if spec.name not in seen_writes:
            seen_writes.add(spec.name)
            write_specs.append(spec)
    return write_specs, seen_writes


def _register_on_demand(
    work: Workspace, idx: int, stage: Stage, meta: _StageMeta, scope: Literal["scene", "visit"]
) -> None:
    """Register every product written by an ``on_demand=True`` stage on ``work``."""
    for prod in meta.writes:
        work._register_on_demand(
            prod,
            stage_index=idx,
            stage=stage,
            reads=meta.reads,
            writes=meta.writes,
            nested_specs=meta.nested_specs,
            scope=scope,
        )


def _merge_stage_param_requirements(
    stages_tuple: tuple[Stage, ...],
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Validate stage types/scopes and merge ``params`` and ``group_invariant_params``."""
    merged_params: dict[str, dict[str, None]] = {}
    merged_inv: dict[str, dict[str, None]] = {}
    for idx_all, st_all in enumerate(stages_tuple):
        lbl = _stage_label(idx_all, st_all)
        if idx_all > 0:
            if not isinstance(st_all, Stage):
                raise PipelineOrderError(
                    f"Stage at index {idx_all} must be a Stage instance, got {type(st_all).__name__}."
                )
            if isinstance(st_all, SceneStage) or st_all.scope == "survey":
                raise PipelineOrderError(f"Only one SceneStage is allowed (at index 0); found extra {lbl}.")
            if st_all.scope not in ("scene", "visit"):
                raise PipelineOrderError(
                    f"{lbl} has invalid scope {st_all.scope!r}; expected 'scene' or 'visit'."
                )
            if not isinstance(st_all.on_demand, bool):
                raise PipelineOrderError(
                    f"{lbl}: on_demand must be a bool, got {type(st_all.on_demand).__name__}."
                )
        for src_attr, dst, attr_name in (
            (st_all.params, merged_params, "params"),
            (st_all.group_invariant_params, merged_inv, "group_invariant_params"),
        ):
            for cls_k, pats in normalize_str_mapping(
                src_attr, name=f"{lbl}: {attr_name}", exc_type=PipelineOrderError
            ).items():
                dst.setdefault(cls_k, {}).update(dict.fromkeys(pats))
    return (
        {k: tuple(v) for k, v in merged_params.items()},
        {k: tuple(v) for k, v in merged_inv.items()},
    )


def _resolve_stage_schemas_and_products(
    stages_tuple: tuple[Stage, ...], stamp_size: int
) -> tuple[
    dict[str, ProductLifetime],
    dict[str, list[tuple[int, Stage, bool]]],
    dict[int, _StageMeta],
    list[_StageBuildRecord],
]:
    """Normalize reads, writes, resolved columns, and column contracts for all non-scene stages."""
    product_lifetimes: dict[str, ProductLifetime] = {
        name: spec.lifetime for name, spec in STANDARD_PRODUCTS.items()
    }
    writers_by_product: dict[str, list[tuple[int, Stage, bool]]] = {}
    stage_metas: dict[int, _StageMeta] = {}
    build_records: list[_StageBuildRecord] = []

    for idx, st in enumerate(stages_tuple[1:], start=1):
        label = _stage_label(idx, st)
        reads_set = frozenset(
            normalize_str_tuple(st.reads, name=f"{label}: reads", exc_type=PipelineOrderError)
        )
        write_specs, seen_writes = _normalize_stage_writes(st, label, product_lifetimes)
        for spec in write_specs:
            writers_by_product.setdefault(spec.name, []).append((idx, st, st.on_demand))

        resolved_raw = st.resolve_columns(stamp_size=stamp_size)
        if not isinstance(resolved_raw, Sequence):
            raise PipelineOrderError(f"{label}: resolve_columns() must return a sequence of ColumnSpec.")
        resolved_cols: list[ColumnSpec] = []
        nested_specs: dict[str, ColumnSpec] = {}
        for col in resolved_raw:
            if not isinstance(col, ColumnSpec):
                raise PipelineOrderError(
                    f"{label}: resolved column entry must be a ColumnSpec, got {type(col).__name__}."
                )
            req_prod = _ROW_KIND_TO_PRODUCT.get(col.row_kind)
            if req_prod is not None and req_prod not in seen_writes:
                raise PipelineOrderError(
                    f"{label} declares {col.row_kind} column {col.name!r} without {req_prod!r} in 'writes'."
                )
            if col.row_kind == "nested":
                nested_specs[col.name] = col
            resolved_cols.append(col)

        provides_cols = normalize_str_mapping(
            st.provides_columns, name=f"{label}: provides_columns", exc_type=PipelineOrderError
        )
        for prod_key in provides_cols:
            if prod_key not in seen_writes:
                raise PipelineOrderError(
                    f"{label} declares provides_columns for product {prod_key!r}, "
                    "which is not in its 'writes'."
                )
        reads_cols = normalize_str_mapping(
            st.reads_columns, name=f"{label}: reads_columns", exc_type=PipelineOrderError
        )

        meta = _StageMeta(
            reads=reads_set,
            writes=frozenset(seen_writes),
            nested_specs=nested_specs,
            on_demand=st.on_demand,
        )
        stage_metas[idx] = meta
        scope_val: Literal["scene", "visit"] = st.scope  # type: ignore[assignment]
        build_records.append(
            _StageBuildRecord(idx, st, scope_val, meta, write_specs, resolved_cols, provides_cols, reads_cols)
        )
    return product_lifetimes, writers_by_product, stage_metas, build_records


def _check_stage_column_rules(
    rec: _StageBuildRecord,
    label: str,
    seen_columns: dict[tuple[str, str], tuple[int, Stage]],
    seen_top_names: dict[str, tuple[int, Stage, str]],
    lc_col_dtypes: dict[str, tuple[int, Stage, Any]],
) -> None:
    """Enforce Rule 4 uniqueness and cross-kind lightcurve dtype consistency for one stage."""
    for col in rec.resolved_cols:
        key = (col.row_kind, col.name)
        if key in seen_columns:
            p_idx, p_st = seen_columns[key]
            raise PipelineOrderError(
                f"Duplicate {col.row_kind!r} column {col.name!r} declared by {label} and "
                f"{_stage_label(p_idx, p_st)}."
            )
        seen_columns[key] = (rec.idx, rec.stage)
        if col.row_kind in ("object", "nested"):
            if col.name in seen_top_names:
                p_idx, p_st, p_kind = seen_top_names[col.name]
                raise PipelineOrderError(
                    f"Top-level {col.row_kind!r} name {col.name!r} in {label} collides with "
                    f"{p_kind!r} name declared by {_stage_label(p_idx, p_st)}."
                )
            seen_top_names[col.name] = (rec.idx, rec.stage, col.row_kind)
        if col.row_kind in ("detection", "forced"):
            if col.name in lc_col_dtypes:
                p_idx, p_st, p_dt = lc_col_dtypes[col.name]
                if col.dtype != p_dt:
                    raise PipelineOrderError(
                        f"Lightcurve column {col.name!r} declared by {label} with dtype "
                        f"{col.dtype!r} conflicts with dtype {p_dt!r} from {_stage_label(p_idx, p_st)}."
                    )
            else:
                lc_col_dtypes[col.name] = (rec.idx, rec.stage, col.dtype)


def _check_on_demand_exclusivity(
    writers_by_product: Mapping[str, list[tuple[int, Stage, bool]]],
) -> None:
    """Enforce Rule 5: ``on_demand=True`` stages must have exclusive write ownership."""
    for prod_name, writers in writers_by_product.items():
        od = [(idx, st) for idx, st, is_od in writers if is_od]
        if not od:
            continue
        od_idx, od_st = od[0]
        if prod_name in FRAMEWORK_PROVIDED_PRODUCTS:
            raise PipelineOrderError(
                f"On-demand {_stage_label(od_idx, od_st)} cannot write "
                f"framework-provided product {prod_name!r}."
            )
        if len(writers) > 1:
            others = ", ".join(_stage_label(i, s) for i, s, _ in writers if i != od_idx)
            raise PipelineOrderError(
                f"On-demand {_stage_label(od_idx, od_st)} writes product {prod_name!r}, "
                f"which is also written by {others}."
            )


def _validate_stage_order_rules(
    build_records: Sequence[_StageBuildRecord],
    product_lifetimes: Mapping[str, ProductLifetime],
    writers_by_product: Mapping[str, list[tuple[int, Stage, bool]]],
) -> tuple[ColumnSpec, ...]:
    """Validate build-time Rules 2–6 and return all resolved stage ``ColumnSpec``s in order."""
    _check_on_demand_exclusivity(writers_by_product)

    available_scene: set[str] = set(FRAMEWORK_PROVIDED_PRODUCTS)
    available_visit: set[str] = set()
    available_cols: dict[str, set[str]] = {"components": set(STANDARD_CORE_COLUMNS["components"])}
    seen_columns: dict[tuple[str, str], tuple[int, Stage]] = {}
    seen_top_names: dict[str, tuple[int, Stage, str]] = {}
    lc_col_dtypes: dict[str, tuple[int, Stage, Any]] = {}
    all_declared_columns: list[ColumnSpec] = []

    for rec in build_records:
        label = _stage_label(rec.idx, rec.stage)
        if rec.scope == "scene":
            for prod in sorted(rec.meta.reads):
                if product_lifetimes.get(prod) == "visit":
                    raise PipelineOrderError(
                        f"Per-scene stage {label} cannot read visit-lifetime product {prod!r}."
                    )
            for spec in rec.write_specs:
                if spec.lifetime == "visit":
                    raise PipelineOrderError(
                        f"Per-scene stage {label} cannot write visit-lifetime product {spec.name!r}."
                    )
            available_visit.clear()
            for prod in [p for p in available_cols if product_lifetimes.get(p) == "visit"]:
                del available_cols[prod]

        self_scene_writes = {spec.name for spec in rec.write_specs if spec.lifetime == "scene"}
        readable_now = available_scene | available_visit | self_scene_writes
        for prod in sorted(rec.meta.reads):
            if prod not in readable_now:
                raise PipelineOrderError(
                    f"{label} reads unavailable product {prod!r} "
                    "(no earlier stage in the current block writes it)."
                )

        for prod, req_cols in rec.reads_cols.items():
            if prod not in rec.meta.reads:
                raise PipelineOrderError(
                    f"{label} declares reads_columns for {prod!r}, which is not listed in 'reads'."
                )
            if prod == "history":
                raise PipelineOrderError(
                    f"{label} cannot declare reads_columns on container product 'history'; "
                    "declare column requirements on 'detections' or 'forced' instead."
                )
            avail_for_prod = available_cols.get(prod, set())
            for col_name in req_cols:
                if col_name not in avail_for_prod:
                    raise PipelineOrderError(
                        f"{label} requires column {col_name!r} on product {prod!r}, "
                        "which is not provided by any earlier stage."
                    )

        _check_stage_column_rules(rec, label, seen_columns, seen_top_names, lc_col_dtypes)
        all_declared_columns.extend(rec.resolved_cols)

        for spec in rec.write_specs:
            (available_scene if spec.lifetime == "scene" else available_visit).add(spec.name)
        for prod, cols in rec.provides_cols.items():
            available_cols.setdefault(prod, set()).update(cols)
        for col in rec.resolved_cols:
            target_prod = _ROW_KIND_TO_PRODUCT.get(col.row_kind)
            if target_prod is not None:
                available_cols.setdefault(target_prod, set()).add(col.name)

    return tuple(all_declared_columns)


def _partition_stage_blocks(build_records: Sequence[_StageBuildRecord]) -> tuple[StageBlock, ...]:
    """Partition non-scene stages into contiguous per-scene and per-visit execution blocks."""
    blocks: list[StageBlock] = []
    visit_buf: list[tuple[int, Stage]] = []
    for rec in build_records:
        if rec.scope == "scene":
            if visit_buf:
                blocks.append(StageBlock(kind="visit", stages=tuple(visit_buf)))
                visit_buf = []
            blocks.append(StageBlock(kind="scene", stages=((rec.idx, rec.stage),)))
        else:
            visit_buf.append((rec.idx, rec.stage))
    if visit_buf:
        blocks.append(StageBlock(kind="visit", stages=tuple(visit_buf)))
    return tuple(blocks)


@dataclass(frozen=True)
class _HandoffProductIndex:
    """Chunk-level per-observation index for one batched visit-lifetime handoff product."""

    empty_template: pd.DataFrame
    sorted_df: pd.DataFrame | None
    span_by_obs_pos: dict[int, tuple[int, int]] | None
    arrow_cols: tuple[str, ...] = ()


def _order_chunk_by_truth_id(
    chunk_entries: list[tuple[int, int, int]],
    c_tids: NDArray[np.int64],
    c_comp_pos: NDArray[np.int64],
    c_obs_starts: NDArray[np.int64],
    c_obs_ends: NDArray[np.int64],
    c_obs_counts: NDArray[np.int64],
) -> tuple[
    list[tuple[int, int, int]],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Sort a 1-component chunk by ascending ``truth_id`` so ``ComponentTable.select()`` stays valid."""
    if c_tids.size <= 1 or bool(np.all(c_tids[1:] > c_tids[:-1])):
        return chunk_entries, c_tids, c_comp_pos, c_obs_starts, c_obs_ends, c_obs_counts
    ord_c = np.argsort(c_tids, kind="mergesort")
    return (
        [chunk_entries[int(i)] for i in ord_c.tolist()],
        c_tids[ord_c],
        c_comp_pos[ord_c],
        c_obs_starts[ord_c],
        c_obs_ends[ord_c],
        c_obs_counts[ord_c],
    )


def _chunk_single_component_scenes(
    obs_counts: NDArray[np.int64],
    batch_max_obs: int,
) -> list[tuple[int, int]]:
    """Partition 1-component scenes sequentially into ``[start, stop)`` observation-bounded chunks."""
    chunks: list[tuple[int, int]] = []
    n = int(obs_counts.shape[0])
    start = 0
    cur_cost = 0
    for i in range(n):
        cost = max(1, int(obs_counts[i]))
        if i > start and cur_cost + cost > batch_max_obs:
            chunks.append((start, i))
            start = i
            cur_cost = cost
        else:
            cur_cost += cost
    if start < n:
        chunks.append((start, n))
    return chunks


def _arrow_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """Return column names in ``df`` backed by PyArrow arrays requiring buffer detachment."""
    return tuple(col for col in df.columns if isinstance(df[col].array, pd.arrays.ArrowExtensionArray))


def _detach_arrow_array(arr: pa.ChunkedArray, start: int, stop: int) -> pa.Array | pa.ChunkedArray:
    """Slice and detach a PyArrow array from parent buffers, compacting dictionary arrays."""
    if stop <= start:
        if pa.types.is_dictionary(arr.type):
            return pa.DictionaryArray.from_arrays(
                pa.array([], type=arr.type.index_type),
                pa.array([], type=arr.type.value_type),
                ordered=arr.type.ordered,
            )
        return pa.array([], type=arr.type)
    sliced = arr.slice(start, stop - start)
    if pa.types.is_dictionary(arr.type):
        decoded = pc.cast(sliced, arr.type.value_type)
        return pc.cast(pc.dictionary_encode(decoded), arr.type)
    return pc.take(sliced, pa.array(np.arange(stop - start, dtype=np.int64), type=pa.int64()))


def _owned_slice(
    df: pd.DataFrame,
    start: int,
    stop: int,
    *,
    arrow_cols: tuple[str, ...],
    preserve_index: bool = False,
) -> pd.DataFrame:
    """Slice ``df[start:stop]`` with one copy, detached Arrow buffers, and canonical ``RangeIndex``."""
    out = df.iloc[start:stop].copy(deep=True)
    if not preserve_index:
        out.index = pd.RangeIndex(stop - start)
    for col in arrow_cols:
        col_arr = df[col].array
        assert isinstance(col_arr, pd.arrays.ArrowExtensionArray)
        detached = _detach_arrow_array(col_arr._pa_array, start, stop)
        out[col] = pd.Series(pd.arrays.ArrowExtensionArray(detached), index=out.index)
    return out


def _span_map(sorted_keys: NDArray[np.int64]) -> dict[int, tuple[int, int]]:
    """Map each unique run key in non-decreasing ``sorted_keys`` to its ``(start, stop)`` span."""
    starts, stops = _sorted_run_spans(sorted_keys)
    return {
        int(k): (int(st), int(en))
        for k, st, en in zip(sorted_keys[starts].tolist(), starts.tolist(), stops.tolist(), strict=True)
    }


def _build_chunk_slice_meta(
    chunk_ct: ComponentTable,
) -> tuple[NDArray[Any], NDArray[np.int64], tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Precompute chunk-local class/param slot map and Arrow column lists for O(1) scene slicing."""
    comp_classes = chunk_ct.components["class_label"].astype(str).to_numpy()
    slot_param_row = np.full(comp_classes.shape[0], -1, dtype=np.int64)
    if chunk_ct.params:
        seen: dict[str, int] = {}
        for slot, cls_str in enumerate(comp_classes.tolist()):
            if cls_str in chunk_ct.params:
                row_i = seen.get(cls_str, 0)
                slot_param_row[slot] = row_i
                seen[cls_str] = row_i + 1
    comp_arrow = _arrow_columns(chunk_ct.components)
    obs_arrow = _arrow_columns(chunk_ct.observations)
    param_arrow = {cls_k: _arrow_columns(df) for cls_k, df in chunk_ct.params.items()}
    return comp_classes, slot_param_row, comp_arrow, obs_arrow, param_arrow


def _slice_chunk_single_scene(
    chunk_ct: ComponentTable,
    offsets: NDArray[np.int64],
    slot: int,
    slice_meta: tuple[
        NDArray[Any], NDArray[np.int64], tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]
    ],
) -> ComponentTable:
    """Slice one 1-component scene ``ComponentTable`` directly from its chunk table in O(1)."""
    comp_classes, slot_param_row, comp_arrow, obs_arrow, param_arrow = slice_meta
    scene_comps = _owned_slice(chunk_ct.components, slot, slot + 1, arrow_cols=comp_arrow)
    o_start, o_end = int(offsets[slot]), int(offsets[slot + 1])
    scene_obs = (
        _EMPTY_OBS_FRAME.copy(deep=True)
        if o_start == o_end
        else _owned_slice(chunk_ct.observations, o_start, o_end, arrow_cols=obs_arrow)
    )
    scene_params: dict[str, pd.DataFrame] = {}
    p_row = int(slot_param_row[slot])
    if p_row >= 0:
        cls_str = str(comp_classes[slot])
        scene_params[cls_str] = _owned_slice(
            chunk_ct.params[cls_str],
            p_row,
            p_row + 1,
            preserve_index=True,
            arrow_cols=param_arrow[cls_str],
        )
    return ComponentTable(chunk_ct.survey_idx, scene_comps, scene_obs, scene_params)


def _index_handoff_products(
    products: Mapping[str, Any],
    ctx: BatchContext,
    *,
    filter_scene_ids: NDArray[np.int64] | None = None,
) -> dict[str, _HandoffProductIndex | None]:
    """Index written batched visit-lifetime handoff products once per chunk by observation position."""
    indexed: dict[str, _HandoffProductIndex | None] = {}
    for prod, val in products.items():
        if val is None:
            indexed[prod] = None
            continue
        if not isinstance(val, pd.DataFrame):
            raise TypeError(
                f"Batched visit product {prod!r} must be a pandas.DataFrame or None, "
                f"got {type(val).__name__}."
            )
        if not {"scene_id", "obs_idx"}.issubset(val.columns):
            raise ValueError(f"Batched visit product {prod!r} must contain 'scene_id' and 'obs_idx' columns.")
        val_arrow = _arrow_columns(val)
        empty_tmpl = _owned_slice(val, 0, 0, arrow_cols=val_arrow)
        if len(val) == 0:
            indexed[prod] = _HandoffProductIndex(empty_tmpl, None, None)
            continue
        if filter_scene_ids is not None:
            row_sids = series_to_int64(val["scene_id"], name=f"{prod}.scene_id")
            keep_f = _isin_sorted_int64(row_sids, filter_scene_ids)
            if not bool(keep_f.any()):
                indexed[prod] = _HandoffProductIndex(empty_tmpl, None, None)
                continue
            if not bool(keep_f.all()):
                val = val.iloc[np.flatnonzero(keep_f)].reset_index(drop=True)
        obs_pos = ctx._obs_positions_for_rows(val["scene_id"], val["obs_idx"])
        if bool(np.any(obs_pos < 0)):
            raise ValueError(
                f"Batched visit product {prod!r} contains (scene_id, obs_idx) absent from chunk observations."
            )
        if obs_pos.size <= 1 or bool(np.all(obs_pos[1:] >= obs_pos[:-1])):
            df_sorted = val if has_default_range_index(val.index) else val.reset_index(drop=True)
            pos_sorted = obs_pos
        else:
            order = np.argsort(obs_pos, kind="mergesort")
            df_sorted = val.iloc[order].reset_index(drop=True)
            pos_sorted = obs_pos[order]
        span_map = _span_map(pos_sorted)
        indexed[prod] = _HandoffProductIndex(empty_tmpl, df_sorted, span_map, val_arrow)
    return indexed


def _attach_batched_frame_mjd_filter(
    df: pd.DataFrame, ctx: BatchContext, *, label: str
) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    """Order ``df`` chronologically by ``obs_pos`` and attach/validate ``mjd`` and ``filter``."""
    if not {"scene_id", "obs_idx"}.issubset(df.columns):
        raise ValueError(f"Batched {label} table must contain 'scene_id' and 'obs_idx' columns.")
    obs_pos = ctx._obs_positions_for_rows(df["scene_id"], df["obs_idx"])
    if bool(np.any(obs_pos < 0)):
        raise ValueError(f"Batched {label} contains (scene_id, obs_idx) absent from chunk observations.")
    if obs_pos.size > 1 and not bool(np.all(obs_pos[1:] >= obs_pos[:-1])):
        order = np.argsort(obs_pos, kind="mergesort")
        out = df.iloc[order].copy(deep=False)
        out.index = pd.RangeIndex(len(out))
        obs_pos = obs_pos[order]
    else:
        out = df.copy(deep=False)
        if not has_default_range_index(out.index):
            out.index = pd.RangeIndex(len(out))
    exp_mjd = ctx._obs_mjd_col[obs_pos]
    exp_flt = ctx._obs_filter_col[obs_pos]
    if "mjd" not in out.columns:
        out["mjd"] = exp_mjd
    else:
        got_mjd = coerce_float64_array(out["mjd"], name=f"{label}.mjd")
        if not bool(np.all(np.isfinite(got_mjd) & (got_mjd == exp_mjd))):
            raise ValueError(f"Batched {label} rows contain mjd != component observation mjd.")
    if "filter" not in out.columns:
        out["filter"] = pd.Series(exp_flt, dtype=pd.StringDtype(), index=out.index)
    else:
        if bool(out["filter"].isna().any()) or not bool(
            np.array_equal(out["filter"].astype(str).to_numpy(dtype=object), exp_flt)
        ):
            raise ValueError(f"Batched {label} rows contain filter != component observation filter.")
    return out, obs_pos


def _lookup_obj_coords_for_dets(
    det_slots: NDArray[np.int64],
    det_oids: NDArray[np.int64],
    objs_df: pd.DataFrame,
    ctx: BatchContext,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized lookup of ``objects.(ra, dec)`` for ``(det_slots, det_oids)`` keeping last duplicate."""
    obj_slots = ctx._scene_slots(objs_df["scene_id"])
    obj_oids = series_to_int64(objs_df["local_object_id"], name="objects.local_object_id")
    obj_ra = coerce_float64_array(objs_df["ra"], name="objects.ra")
    obj_dec = coerce_float64_array(objs_df["dec"], name="objects.dec")
    obj_mi = pd.MultiIndex.from_arrays([obj_slots, obj_oids])
    if not obj_mi.is_unique:
        keep = ~obj_mi.duplicated(keep="last")
        obj_mi, obj_ra, obj_dec = obj_mi[keep], obj_ra[keep], obj_dec[keep]
    pos = obj_mi.get_indexer(pd.MultiIndex.from_arrays([det_slots, det_oids]))
    matched = pos >= 0
    mpos = pos[matched]
    return np.asarray(matched, dtype=np.bool_), obj_ra[mpos], obj_dec[mpos]


def _fill_batched_obj_coords(
    det_df: pd.DataFrame,
    det_obs_pos: NDArray[np.int64],
    objs_raw: Any,
    ctx: BatchContext,
) -> None:
    """Attach or fill missing ``obj_ra``/``obj_dec`` on batched detections from ``objects.(ra, dec)``."""
    n_det = len(det_df)
    has_ra, has_dec = "obj_ra" in det_df.columns, "obj_dec" in det_df.columns

    def _fill_absent_nan() -> None:
        if not has_ra:
            det_df["obj_ra"] = np.full(n_det, np.nan, dtype=np.float64)
        if not has_dec:
            det_df["obj_dec"] = np.full(n_det, np.nan, dtype=np.float64)

    if (
        not isinstance(objs_raw, pd.DataFrame)
        or len(objs_raw) == 0
        or "local_object_id" not in det_df.columns
        or not {"scene_id", "local_object_id", "ra", "dec"}.issubset(objs_raw.columns)
    ):
        _fill_absent_nan()
        return

    need_ra = _missing_coord_mask(det_df["obj_ra"]) if has_ra else None
    need_dec = _missing_coord_mask(det_df["obj_dec"]) if has_dec else None
    want_ra = (not has_ra) or bool(need_ra is not None and need_ra.any())
    want_dec = (not has_dec) or bool(need_dec is not None and need_dec.any())
    if not (want_ra or want_dec):
        return

    det_oids, valid_oid = _extract_nonnull_int64(det_df["local_object_id"], name="detections.local_object_id")
    if det_oids.size == 0:
        _fill_absent_nan()
        return

    det_slots_all = ctx._obs_scene_slots[det_obs_pos]
    det_slots = det_slots_all if valid_oid is None else det_slots_all[valid_oid]
    matched, fill_ra, fill_dec = _lookup_obj_coords_for_dets(det_slots, det_oids, objs_raw, ctx)
    if not bool(matched.any()):
        _fill_absent_nan()
        return

    rows = np.flatnonzero(matched) if valid_oid is None else np.flatnonzero(valid_oid)[matched]
    out_ra, out_dec = _apply_obj_coord_fill(
        det_df,
        has_ra=has_ra,
        has_dec=has_dec,
        need_ra=need_ra,
        need_dec=need_dec,
        rows=rows,
        fill_ra=fill_ra,
        fill_dec=fill_dec,
    )
    if out_ra is not None:
        det_df["obj_ra"] = out_ra
    if out_dec is not None:
        det_df["obj_dec"] = out_dec


def _attach_batched_history_extras(
    det_raw: Any,
    forced_raw: Any,
    objs_raw: Any,
    ctx: BatchContext,
) -> tuple[pd.DataFrame | None, NDArray[np.int64] | None, pd.DataFrame | None, NDArray[np.int64] | None]:
    """Validate, chronologically order, and attach history extra columns on final chunk frames."""
    det_mat: pd.DataFrame | None = None
    det_obs_pos: NDArray[np.int64] | None = None
    if det_raw is not None:
        if not isinstance(det_raw, pd.DataFrame):
            raise TypeError(f"Batched detections must be a DataFrame or None, got {type(det_raw).__name__}.")
        if len(det_raw) > 0:
            det_mat, det_obs_pos = _attach_batched_frame_mjd_filter(det_raw, ctx, label="detections")
            _fill_batched_obj_coords(det_mat, det_obs_pos, objs_raw, ctx)

    forced_mat: pd.DataFrame | None = None
    forced_obs_pos: NDArray[np.int64] | None = None
    if forced_raw is not None:
        if not isinstance(forced_raw, pd.DataFrame):
            raise TypeError(f"Batched forced must be a DataFrame or None, got {type(forced_raw).__name__}.")
        if len(forced_raw) > 0:
            forced_mat, forced_obs_pos = _attach_batched_frame_mjd_filter(forced_raw, ctx, label="forced")

    return det_mat, det_obs_pos, forced_mat, forced_obs_pos


def _group_scene_table(
    raw: Any,
    ctx: BatchContext,
    *,
    label: str,
) -> tuple[pd.DataFrame | None, dict[int, tuple[int, int]], tuple[str, ...]]:
    """Validate and group a scene-lifetime DataFrame by chunk scene slot preserving row order."""
    if raw is None:
        return None, {}, ()
    if not isinstance(raw, pd.DataFrame):
        raise TypeError(f"Batched {label} must be a DataFrame or None, got {type(raw).__name__}.")
    arrow_cols = _arrow_columns(raw)
    if len(raw) == 0:
        return raw, {}, arrow_cols
    if "scene_id" not in raw.columns:
        raise ValueError(f"Batched {label} table must contain 'scene_id' column.")
    row_slots = ctx._scene_slots(raw["scene_id"])
    if row_slots.size > 1 and not bool(np.all(row_slots[1:] >= row_slots[:-1])):
        order = np.argsort(row_slots, kind="mergesort")
        sorted_df = raw.iloc[order].reset_index(drop=True)
        row_slots = row_slots[order]
    else:
        sorted_df = raw if has_default_range_index(raw.index) else raw.reset_index(drop=True)
    return sorted_df, _span_map(row_slots), arrow_cols


def _scene_spans_from_obs_pos(obs_pos: NDArray[np.int64], ctx: BatchContext) -> dict[int, tuple[int, int]]:
    """Derive per-scene ``(start, stop)`` spans directly from monotonically sorted ``obs_pos``."""
    return _span_map(ctx._obs_scene_slots[obs_pos])


class PipelineEmulator:
    """Validated, immutable, stdlib-picklable ordered list of stages for emulating one survey.

    Parameters
    ----------
    stages : sequence of Stage
        Ordered pipeline stages starting with exactly one ``SceneStage``.
    stamp_size : int
        Square cutout width in pixels [px] (strictly positive integer).
    diff_noise_factor : float or mapping of str to float, default 1.0
        Difference-image tabular noise multiplier ``kappa_b`` (scalar or per-band
        mapping) applied to ``work.visit.sigma_f``.
    """

    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        stamp_size: int,
        diff_noise_factor: float | Mapping[str, float] = 1.0,
    ) -> None:
        self._stamp_size: int = require_int(stamp_size, name="stamp_size", min_val=1, exc_type=ValueError)
        self._diff_noise_factor: float | dict[str, float] = _validate_diff_noise_factor(diff_noise_factor)

        if isinstance(stages, str | bytes) or not isinstance(stages, Sequence) or not stages:
            raise PipelineOrderError("PipelineEmulator requires a non-empty sequence of Stage instances.")
        stages_tuple = tuple(stages)

        # Rule 1: First stage must be SceneStage; no other SceneStage permitted.
        first = stages_tuple[0]
        if not isinstance(first, SceneStage):
            raise PipelineOrderError(
                f"First stage must be a SceneStage instance, got {type(first).__name__}."
            )
        if first.scope != "survey" or first.on_demand:
            raise PipelineOrderError(
                f"{_stage_label(0, first)} must have scope='survey' and on_demand=False."
            )

        merged_params, merged_inv = _merge_stage_param_requirements(stages_tuple)
        product_lifetimes, writers_by_product, stage_metas, build_records = (
            _resolve_stage_schemas_and_products(stages_tuple, self._stamp_size)
        )
        declared_columns = _validate_stage_order_rules(build_records, product_lifetimes, writers_by_product)

        cutout_reqs: list[tuple[str, int]] = []
        for idx, st in enumerate(stages_tuple[1:], start=1):
            label = _stage_label(idx, st)
            req = require_int(
                st.required_image_cutout_size(stamp_size=self._stamp_size),
                name=f"{label}.required_image_cutout_size()",
                min_val=0,
            )
            cutout_reqs.append((label, req))
        self._image_cutout_size: int = max(self._stamp_size, max((req for _, req in cutout_reqs), default=0))
        self._cutout_requesters: tuple[str, ...] = tuple(
            label for label, req in cutout_reqs if req > self._stamp_size
        )

        self._stages: tuple[Stage, ...] = stages_tuple
        self._scene_stage: SceneStage = first
        self._stage_metas: dict[int, _StageMeta] = stage_metas
        self._product_lifetimes: dict[str, ProductLifetime] = product_lifetimes
        self._blocks: tuple[StageBlock, ...] = _partition_stage_blocks(build_records)
        self._declared_columns: tuple[ColumnSpec, ...] = declared_columns
        self._merged_params: dict[str, tuple[str, ...]] = merged_params
        self._merged_group_invariant_params: dict[str, tuple[str, ...]] = merged_inv

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Return the immutable tuple of all stages (starting with ``SceneStage``)."""
        return self._stages

    @property
    def scene_stage(self) -> SceneStage:
        """Return the pipeline's survey-level ``SceneStage`` (``stages[0]``)."""
        return self._scene_stage

    @property
    def stamp_size(self) -> int:
        """Return the square cutout width in pixels [px]."""
        return self._stamp_size

    @property
    def image_cutout_size(self) -> int:
        """Return the effective square image cutout width in pixels [px]."""
        return self._image_cutout_size

    @property
    def diff_noise_factor(self) -> float | dict[str, float]:
        """Return the scalar or copied per-band difference-image noise factor ``kappa_b``."""
        return (
            dict(self._diff_noise_factor)
            if isinstance(self._diff_noise_factor, dict)
            else self._diff_noise_factor
        )

    @property
    def blocks(self) -> tuple[StageBlock, ...]:
        """Return contiguous scene and visit-loop execution blocks."""
        return self._blocks

    @property
    def declared_columns(self) -> tuple[ColumnSpec, ...]:
        """Return all resolved stage-added ``ColumnSpec`` declarations in pipeline order."""
        return self._declared_columns

    def _kappa_for_band(self, band: str, *, survey_name: str = "") -> float:
        """Return the difference-image noise factor ``kappa_b`` for ``band``."""
        if isinstance(self._diff_noise_factor, dict):
            return _lookup_band_kappa(self._diff_noise_factor, band, survey_name=survey_name)
        return self._diff_noise_factor

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate survey metadata, per-stage compatibility, and cross-stage interaction radius.

        Validates required ``ObsTable`` geometry/PSF columns and ``diff_noise_factor``
        filter coverage, invokes every stage's :meth:`~emulynx.stages.Stage.check_compatibility`,
        sums positive non-scene :meth:`~emulynx.stages.Stage.required_interaction_radius`
        contributions, combines any enlarged ``image_cutout_size > stamp_size`` rotated
        half-diagonal via ``max`` (skipped on empty ``ObsTable``s), and verifies the
        resulting radius via :meth:`~emulynx.stages.SceneStage.check_interaction_radius`.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        output_path : pathlib.Path, optional
            Output directory for file-writing runs, or ``None`` for in-memory runs.
        group_cols : mapping of str to str, optional
            Resolved per-class ``group_cols`` mapping.
        class_labels : sequence of str, optional
            Active class labels present in the current run.

        Raises
        ------
        CompatibilityError
            If ``survey_info``, ``ObsTable`` metadata, ``diff_noise_factor``, any
            stage's compatibility check, any stage's ``required_interaction_radius``,
            or the scene stage's ``check_interaction_radius`` fails validation.
        """
        if not isinstance(survey_info, SurveyInfo):
            raise CompatibilityError(
                f"survey_info must be a SurveyInfo instance, got {type(survey_info).__name__}."
            )
        obstable = survey_info.obstable
        sname = survey_info.survey_name

        max_pixel_scale = _validate_obstable_float_col(
            obstable, "pixel_scale", survey_name=sname, min_val=0.0, strict_min=True
        )
        _validate_obstable_float_col(obstable, "ra", survey_name=sname)
        _validate_obstable_float_col(obstable, "dec", survey_name=sname, min_val=-90.0, max_val=90.0)
        _validate_obstable_float_col(obstable, "rotation", survey_name=sname, required=False)

        psf_col = (
            "psf_footprint" if "psf_footprint" in obstable else ("seeing" if "seeing" in obstable else None)
        )
        if psf_col is not None:
            _validate_obstable_float_col(obstable, psf_col, survey_name=sname, min_val=0.0, strict_min=True)
            try:
                check_psf_sigma_compatibility(obstable)
            except ValueError as exc:
                raise CompatibilityError(f"Survey '{sname}' has invalid PSF width metadata: {exc}") from exc

        if isinstance(self._diff_noise_factor, dict) and len(obstable) > 0 and "filter" in obstable:
            missing_bands = [
                b for b in sorted({str(f) for f in obstable.filters}) if b not in self._diff_noise_factor
            ]
            if missing_bands:
                raise CompatibilityError(
                    f"PipelineEmulator.diff_noise_factor for survey '{sname}' is missing entries for "
                    f"filters: {missing_bands}."
                )

        for st in self._stages:
            st.check_compatibility(
                survey_info,
                stamp_size=self._stamp_size,
                output_path=output_path,
                group_cols=group_cols,
                class_labels=class_labels,
            )
            if st.requires_output_path and output_path is None:
                Stage.check_compatibility(st, survey_info, output_path=None)

        details: list[tuple[str, float]] = []
        for idx, st in enumerate(self._stages[1:], start=1):
            label = _stage_label(idx, st)
            r = require_float(
                st.required_interaction_radius(survey_info, stamp_size=self._stamp_size),
                name=f"{label}.required_interaction_radius()",
                min_val=0.0,
                exc_type=CompatibilityError,
            )
            if r > 0.0:
                details.append((label, r))
        required_radius = sum(r for _, r in details)
        if self._image_cutout_size > self._stamp_size and max_pixel_scale is not None and len(obstable) > 0:
            cutout_radius = (math.sqrt(2.0) / 2.0) * self._image_cutout_size * max_pixel_scale
            details.append(
                (
                    f"image_cutout_size={self._image_cutout_size} ({', '.join(self._cutout_requesters)})",
                    cutout_radius,
                )
            )
            required_radius = max(required_radius, cutout_radius)
        if details:
            self._scene_stage.check_interaction_radius(
                required_radius,
                survey_info=survey_info,
                details=tuple(details),
            )

    def _build_visit_context(
        self,
        obs_idx: int,
        mjd: float,
        band: str,
        *,
        pixel_scale: float,
        rotation: float,
        psf_sigma: float | None,
        survey_info: SurveyInfo,
    ) -> VisitContext:
        """Construct an immutable ``VisitContext`` for ``(obs_idx, mjd, band)``."""
        sigma_f: Callable[[ArrayLike], NDArray[np.float64]] | None = None
        if survey_info.noise_model is not None:
            obstable = survey_info.obstable
            noise_model = survey_info.noise_model
            kappa_b = self._kappa_for_band(band, survey_name=survey_info.survey_name)
            idx1 = np.array([obs_idx], dtype=np.int64)

            def _sigma_f(flux: ArrayLike) -> NDArray[np.float64]:
                if type(flux) is np.ndarray and flux.dtype == np.float64 and flux.ndim == 1:
                    flat: NDArray[np.float64] = flux
                    orig_shape: tuple[int, ...] = flux.shape
                else:
                    flux_arr = np.asarray(flux, dtype=np.float64)
                    orig_shape = flux_arr.shape
                    flat = flux_arr.ravel()
                if flat.size == 0:
                    return np.empty(orig_shape, dtype=np.float64)
                idx_vec = idx1 if flat.size == 1 else np.full(flat.size, obs_idx, dtype=np.int64)
                raw_err = np.asarray(
                    noise_model.compute_flux_error(flat, obs_table=obstable, indices=idx_vec),
                    dtype=np.float64,
                )
                return np.asarray((kappa_b * raw_err).reshape(orig_shape), dtype=np.float64)

            sigma_f = _sigma_f

        return VisitContext(
            obs_idx=obs_idx,
            mjd=mjd,
            filter=band,
            pixel_scale=pixel_scale,
            rotation=rotation,
            psf_sigma=psf_sigma,
            sigma_f=sigma_f,
        )

    @staticmethod
    def _extract_scene_visits(scene_components: ComponentTable, n_obs: int) -> list[tuple[int, float, str]]:
        """Return unique visits ``(obs_idx, mjd, filter)`` of a scene sorted by ``(mjd, obs_idx)``."""
        obs = scene_components.observations
        if len(obs) == 0:
            return []

        obs_idx_arr = series_to_int64(obs["obs_idx"], name="observations.obs_idx")
        strictly_inc = obs_idx_arr.size <= 1 or bool(np.all(obs_idx_arr[1:] > obs_idx_arr[:-1]))
        min_idx = int(obs_idx_arr[0]) if strictly_inc else int(np.min(obs_idx_arr))
        max_idx = int(obs_idx_arr[-1]) if strictly_inc else int(np.max(obs_idx_arr))
        if min_idx < 0 or max_idx >= n_obs:
            raise ValueError(
                f"Scene observation obs_idx values must lie in [0, {n_obs}), "
                f"got range [{min_idx}, {max_idx}]."
            )

        mjd_arr = obs["mjd"].to_numpy(dtype=np.float64)
        if not bool(np.all(np.isfinite(mjd_arr))):
            bad_i = int(np.flatnonzero(~np.isfinite(mjd_arr))[0])
            raise ValueError(
                f"Scene observation mjd must be finite for obs_idx={int(obs_idx_arr[bad_i])}, "
                f"got {float(mjd_arr[bad_i])}."
            )
        filt_list = obs["filter"].astype(str).tolist()
        if strictly_inc:
            if mjd_arr.size <= 1 or bool(np.all(mjd_arr[1:] >= mjd_arr[:-1])):
                return list(zip(obs_idx_arr.tolist(), mjd_arr.tolist(), filt_list, strict=True))
            order = np.lexsort((obs_idx_arr, mjd_arr))
            return [(int(obs_idx_arr[i]), float(mjd_arr[i]), filt_list[i]) for i in order.tolist()]

        filt_arr = np.asarray(filt_list, dtype=object)
        unique_obs, first_pos, inv = np.unique(obs_idx_arr, return_index=True, return_inverse=True)
        first_mjd, first_filt = mjd_arr[first_pos], filt_arr[first_pos]
        mismatch = (mjd_arr != first_mjd[inv]) | (filt_arr != first_filt[inv])
        if bool(np.any(mismatch)):
            bad_i = int(np.flatnonzero(mismatch)[0])
            first_i = int(first_pos[inv[bad_i]])
            raise ValueError(
                f"Inconsistent (mjd, filter) across scene components for obs_idx={int(obs_idx_arr[bad_i])}: "
                f"{(float(mjd_arr[first_i]), str(filt_arr[first_i]))} vs "
                f"{(float(mjd_arr[bad_i]), str(filt_arr[bad_i]))}."
            )
        order = np.lexsort((unique_obs, first_mjd))
        return [(int(unique_obs[i]), float(first_mjd[i]), str(first_filt[i])) for i in order.tolist()]

    def _build_scene_visit_contexts(
        self,
        scene_components: ComponentTable,
        survey_info: SurveyInfo,
        visit_meta_cache: _VisitMetaCache | None = None,
    ) -> list[VisitContext]:
        """Extract chronological scene visits and build immutable ``VisitContext`` objects."""
        obstable = survey_info.obstable
        visits = self._extract_scene_visits(scene_components, len(obstable))
        if not visits:
            return []
        obs_indices = np.array([v[0] for v in visits], dtype=np.int64)
        if visit_meta_cache is not None:
            ps_vals, rot_vals, psf_vals = visit_meta_cache.visit_metadata(obs_indices)
        else:
            ps_vals = np.asarray(
                obstable.get_value_per_row("pixel_scale", indices=obs_indices), dtype=np.float64
            )
            rot_vals = (
                np.asarray(
                    obstable.get_value_per_row("rotation", indices=obs_indices, default=0.0),
                    dtype=np.float64,
                )
                if "rotation" in obstable
                else np.zeros(obs_indices.size, dtype=np.float64)
            )
            psf_vals = (
                compute_psf_sigma(obstable, obs_indices)
                if ("psf_footprint" in obstable or "seeing" in obstable)
                else None
            )
        return [
            self._build_visit_context(
                obs_idx,
                mjd_val,
                band,
                pixel_scale=float(ps_vals[vi]),
                rotation=float(rot_vals[vi]),
                psf_sigma=float(psf_vals[vi]) if psf_vals is not None else None,
                survey_info=survey_info,
            )
            for vi, (obs_idx, mjd_val, band) in enumerate(visits)
        ]

    def _run_scene_block(self, work: Workspace, block: StageBlock) -> None:
        """Execute or register one per-scene stage block on ``work``."""
        idx, stage = block.stages[0]
        meta = self._stage_metas[idx]
        if meta.on_demand:
            _register_on_demand(work, idx, stage, meta, "scene")
            return
        work._set_visit(None)
        with work._stage_scope(
            idx, stage, reads=meta.reads, writes=meta.writes, nested_specs=meta.nested_specs
        ):
            stage.run(work)

    def _run_visit_block(
        self,
        work: Workspace,
        block: StageBlock,
        visit_contexts: Sequence[VisitContext],
        *,
        start_eager_idx: int = 0,
        handoff_for_visit: Callable[[int], dict[str, Any]] | None = None,
    ) -> None:
        """Execute one visit-loop block, optionally seeding pre-computed batch handoff products."""
        eager_stages: list[tuple[int, Stage, _StageMeta]] = []
        for idx, stage in block.stages:
            meta = self._stage_metas[idx]
            if meta.on_demand:
                _register_on_demand(work, idx, stage, meta, "visit")
            else:
                eager_stages.append((idx, stage, meta))

        tail_stages = eager_stages[start_eager_idx:]
        for vi, visit_ctx in enumerate(visit_contexts):
            work._clear_visit_products()
            work._set_visit(visit_ctx)
            if handoff_for_visit is not None:
                for prod_name, prod_val in handoff_for_visit(vi).items():
                    work._products[prod_name] = prod_val
            for idx, stage, meta in tail_stages:
                with work._stage_scope(
                    idx, stage, reads=meta.reads, writes=meta.writes, nested_specs=meta.nested_specs
                ):
                    stage.run(work)
            det_df = work._get_internal("detections")
            det_start_idx, _ = work._append_visit_history(visit_ctx)
            work._resolve_visit_detection_payloads(visit_ctx.obs_idx, det_df, det_start_idx)

        work._clear_visit_products()
        work._clear_visit_on_demand()
        work._set_visit(None)

    def _run_scene_with_psf(
        self,
        scene_components: ComponentTable,
        *,
        scene_id: int,
        region: tuple[int, int],
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stage_dir: Path | None = None,
        default_psf: GaussianPSFModel | None = None,
        visit_meta_cache: _VisitMetaCache | None = None,
        handoff: tuple[int, int, Mapping[str, _HandoffProductIndex | None], BatchContext, int] | None = None,
    ) -> SceneExecutionResult:
        """Execute all stage blocks for one scene, with optional pre-computed batch handoff."""
        visit_contexts = self._build_scene_visit_contexts(
            scene_components, survey_info, visit_meta_cache=visit_meta_cache
        )
        work = Workspace(
            components=scene_components,
            survey_info=survey_info,
            sampler=sampler,
            stamp_size=self._stamp_size,
            image_cutout_size=self._image_cutout_size,
            scene=SceneContext(scene_id=scene_id, region=region),
            product_lifetimes=self._product_lifetimes,
            psf=default_psf if default_psf is not None else GaussianPSFModel(survey_info.obstable),
            stage_dir=stage_dir,
        )

        target_visit_block_idx: int | None = None
        p_handoff = 0
        seed_visit: Callable[[int], dict[str, Any]] | None = None
        if handoff is not None:
            target_visit_block_idx, p_handoff, handoff_index, handoff_ctx, handoff_slot = handoff
            obs_offset = int(handoff_ctx.scene_obs_offsets[handoff_slot])
            n_vis = len(visit_contexts)
            if bool(handoff_ctx._scene_is_chronological[handoff_slot]):
                visit_obs_pos = np.arange(obs_offset, obs_offset + n_vis, dtype=np.int64)
            else:
                visit_obs_arr = np.array([v.obs_idx for v in visit_contexts], dtype=np.int64)
                visit_obs_pos = handoff_ctx._obs_positions_for_slots(
                    np.full(n_vis, handoff_slot, dtype=np.int64), visit_obs_arr
                )

            def _seed_visit(vi: int) -> dict[str, Any]:
                obs_p = int(visit_obs_pos[vi])
                seeded: dict[str, Any] = {}
                for prod, h_idx in handoff_index.items():
                    if h_idx is None:
                        seeded[prod] = None
                    elif h_idx.span_by_obs_pos is None or h_idx.sorted_df is None:
                        seeded[prod] = h_idx.empty_template.copy(deep=False)
                    else:
                        span = h_idx.span_by_obs_pos.get(obs_p)
                        seeded[prod] = (
                            h_idx.empty_template.copy(deep=False)
                            if span is None
                            else _owned_slice(h_idx.sorted_df, span[0], span[1], arrow_cols=h_idx.arrow_cols)
                        )
                return seeded

            seed_visit = _seed_visit

        for bi, block in enumerate(self._blocks):
            if block.kind == "scene":
                self._run_scene_block(work, block)
            elif target_visit_block_idx is not None and bi == target_visit_block_idx:
                self._run_visit_block(
                    work,
                    block,
                    visit_contexts,
                    start_eager_idx=p_handoff,
                    handoff_for_visit=seed_visit,
                )
            else:
                self._run_visit_block(work, block, visit_contexts)

        return SceneExecutionResult(
            scene_id=scene_id,
            components=scene_components,
            objects=work._get_internal("objects"),
            detection_links=work._get_internal("detection_links"),
            history=work._history,
            nested_rows=work._nested_rows_snapshot(),
            deferred_payloads=work._finalize_scene_payloads(),
        )

    def _plan_visit_block_batch(
        self, visit_block: StageBlock, ctx: BatchContext
    ) -> tuple[list[tuple[int, Stage, _StageMeta]], int, int, list[str]]:
        """Discover maximal stateless prefix, all-or-nothing stateful suffix, and handoff products."""
        eager_stages: list[tuple[int, Stage, _StageMeta]] = []
        on_demand_stages: list[tuple[int, Stage, _StageMeta]] = []
        for idx, stage in visit_block.stages:
            meta = self._stage_metas[idx]
            if meta.on_demand:
                on_demand_stages.append((idx, stage, meta))
            else:
                eager_stages.append((idx, stage, meta))

        prefix_visit_writes: set[str] = set()
        p_stateless = 0
        for _, stage, meta in eager_stages:
            allowed_reads = {"components"} | prefix_visit_writes
            if (
                stage.can_run_batch(ctx)
                and meta.reads <= allowed_reads
                and all(self._product_lifetimes.get(p) == "visit" for p in meta.writes)
                and not meta.nested_specs
            ):
                prefix_visit_writes.update(meta.writes)
                p_stateless += 1
            else:
                break

        p_batch_end = p_stateless
        if len(self._blocks) == 1 and p_stateless < len(eager_stages):
            avail: set[str] = {"components", "history"} | prefix_visit_writes
            suffix_ok = True
            seen_history_reader = False
            seen_scene_writer = False
            for _, stage, meta in eager_stages[p_stateless:]:
                self_scene_writes = {p for p in meta.writes if self._product_lifetimes.get(p) == "scene"}
                if (
                    not stage.can_run_batch(ctx)
                    or not (meta.reads <= (avail | self_scene_writes))
                    or (
                        "detections" in meta.writes
                        and (seen_history_reader or (seen_scene_writer and not self_scene_writes))
                    )
                ):
                    suffix_ok = False
                    break
                avail.update(meta.writes)
                if "history" in meta.reads:
                    seen_history_reader = True
                if self_scene_writes:
                    seen_scene_writer = True
            if suffix_ok:
                p_batch_end = len(eager_stages)

        remainder_reads: set[str] = set()
        for _, _, meta in eager_stages[p_stateless:]:
            remainder_reads.update(meta.reads)
        for _, _, meta in on_demand_stages:
            remainder_reads.update(meta.reads)
        handoff_products = sorted(
            (prefix_visit_writes & remainder_reads) | (prefix_visit_writes & {"detections", "forced"})
        )
        return eager_stages, p_stateless, p_batch_end, handoff_products

    def _materialize_batched_results(
        self,
        batch: BatchWorkspace,
        ctx: BatchContext,
        chunk_ct: ComponentTable,
        slice_meta: tuple[
            NDArray[Any], NDArray[np.int64], tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]
        ],
    ) -> dict[int, SceneExecutionResult]:
        """Materialize ``SceneExecutionResult`` objects for surviving active scenes in ``batch``."""
        active_sids = batch.active_scene_ids
        if active_sids.size == 0:
            return {}
        active_slots = ctx._scene_slots(active_sids)

        objs_val = batch._raw_product("objects")
        objs_sorted, obj_spans, obj_arrow = _group_scene_table(objs_val, ctx, label="objects")
        empty_obj_tmpl: pd.DataFrame | None = None
        if objs_sorted is not None:
            init_obj_tmpl = batch._initial_empty_objects
            tmpl_src = objs_sorted if init_obj_tmpl is None else init_obj_tmpl
            empty_obj_tmpl = _owned_slice(tmpl_src, 0, 0, arrow_cols=_arrow_columns(tmpl_src))

        links_sorted, link_spans, link_arrow = _group_scene_table(
            batch._raw_product("detection_links"), ctx, label="detection_links"
        )
        empty_links_tmpl = (
            None if links_sorted is None else _owned_slice(links_sorted, 0, 0, arrow_cols=link_arrow)
        )

        det_mat, det_obs_pos, forced_mat, forced_obs_pos = _attach_batched_history_extras(
            batch._raw_product("detections"), batch._raw_product("forced"), objs_val, ctx
        )
        det_spans = _scene_spans_from_obs_pos(det_obs_pos, ctx) if det_obs_pos is not None else {}
        forced_spans = _scene_spans_from_obs_pos(forced_obs_pos, ctx) if forced_obs_pos is not None else {}
        det_arrow = _arrow_columns(det_mat) if det_mat is not None else ()
        forced_arrow = _arrow_columns(forced_mat) if forced_mat is not None else ()

        offsets = ctx.scene_obs_offsets
        out: dict[int, SceneExecutionResult] = {}
        for slot in active_slots.tolist():
            sid = int(ctx.scene_ids[slot])
            has_visits = int(offsets[slot + 1]) > int(offsets[slot])
            scene_ct = _slice_chunk_single_scene(chunk_ct, offsets, slot, slice_meta)

            d_span = det_spans.get(slot)
            det_s = (
                None
                if d_span is None or det_mat is None
                else _owned_slice(det_mat, d_span[0], d_span[1], arrow_cols=det_arrow)
            )
            f_span = forced_spans.get(slot)
            forced_s = (
                None
                if f_span is None or forced_mat is None
                else _owned_slice(forced_mat, f_span[0], f_span[1], arrow_cols=forced_arrow)
            )
            o_span = obj_spans.get(slot)
            if o_span is not None and objs_sorted is not None:
                obj_s: pd.DataFrame | None = _owned_slice(
                    objs_sorted, o_span[0], o_span[1], arrow_cols=obj_arrow
                )
            elif empty_obj_tmpl is not None and has_visits:
                obj_s = empty_obj_tmpl.copy(deep=True)
            else:
                obj_s = None

            l_span = link_spans.get(slot)
            if l_span is not None and links_sorted is not None:
                links_s: pd.DataFrame | None = _owned_slice(
                    links_sorted, l_span[0], l_span[1], arrow_cols=link_arrow
                )
            elif empty_links_tmpl is not None and has_visits:
                links_s = empty_links_tmpl.copy(deep=True)
            else:
                links_s = None

            out[slot] = SceneExecutionResult(
                scene_id=sid,
                components=scene_ct,
                objects=obj_s,
                detection_links=links_s,
                history=SceneHistory._from_batched_frames(det_s, forced_s),
                nested_rows={},
                deferred_payloads=[],
            )
        return out

    def _run_batch_chunk_stages(
        self,
        batch: BatchWorkspace,
        ctx: BatchContext,
        chunk_ct: ComponentTable,
        offsets: NDArray[np.int64],
        slice_meta: tuple[
            NDArray[Any], NDArray[np.int64], tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]
        ],
        eager_stages: Sequence[tuple[int, Stage, _StageMeta]],
        p_stateless: int,
        p_batch_end: int,
        handoff_products: Sequence[str],
        *,
        region: tuple[int, int],
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stage_dir: Path | None,
        default_psf: GaussianPSFModel,
        visit_meta_cache: _VisitMetaCache,
        target_visit_block_idx: int,
    ) -> list[SceneExecutionResult]:
        """Run stateless prefix, optional stateful suffix + validation, and fallback/handoff loops."""
        for idx, stage, meta in eager_stages[:p_stateless]:
            with batch._stage_scope(idx, stage, reads=meta.reads, writes=meta.writes):
                stage.run_batch(batch)

        pre_suffix_fallbacks = batch.fallback_scene_ids
        snapshot_products: dict[str, Any] = {}
        if p_stateless < p_batch_end:
            deep_snap = pd.options.mode.copy_on_write is not True
            for prod in handoff_products:
                val = batch._raw_product_or_unset(prod)
                if val is not _UNSET:
                    snapshot_products[prod] = (
                        val.copy(deep=deep_snap) if isinstance(val, pd.DataFrame) else val
                    )
            for idx, stage, meta in eager_stages[p_stateless:p_batch_end]:
                with batch._stage_scope(idx, stage, reads=meta.reads, writes=meta.writes):
                    stage.run_batch(batch)
            for idx, stage, meta in eager_stages[p_stateless:p_batch_end]:
                with batch._stage_scope(idx, stage, reads=meta.reads, writes=frozenset()):
                    stage.validate_batch(batch)

        if p_batch_end == len(eager_stages) and len(self._blocks) == 1:
            by_slot = self._materialize_batched_results(batch, ctx, chunk_ct, slice_meta)
            fallback_sids = batch.fallback_scene_ids
            if not fallback_sids:
                return [by_slot[slot] for slot in range(ctx.n_scenes)]
            suffix_fallbacks = fallback_sids - pre_suffix_fallbacks
            handoff_index: dict[str, _HandoffProductIndex | None] | None = None
            if p_stateless > 0 and suffix_fallbacks:
                fb_arr = np.array(sorted(suffix_fallbacks), dtype=np.int64)
                handoff_index = _index_handoff_products(snapshot_products, ctx, filter_scene_ids=fb_arr)
            for slot in range(ctx.n_scenes):
                if slot in by_slot:
                    continue
                sid = int(ctx.scene_ids[slot])
                ho = (
                    (target_visit_block_idx, p_stateless, handoff_index, ctx, slot)
                    if (handoff_index is not None and sid in suffix_fallbacks)
                    else None
                )
                by_slot[slot] = self._run_scene_with_psf(
                    _slice_chunk_single_scene(chunk_ct, offsets, slot, slice_meta),
                    scene_id=sid,
                    region=region,
                    survey_info=survey_info,
                    sampler=sampler,
                    stage_dir=stage_dir,
                    default_psf=default_psf,
                    visit_meta_cache=visit_meta_cache,
                    handoff=ho,
                )
            return [by_slot[slot] for slot in range(ctx.n_scenes)]

        raw_handoff = {
            p: val for p in handoff_products if (val := batch._raw_product_or_unset(p)) is not _UNSET
        }
        handoff_index_all = _index_handoff_products(raw_handoff, ctx)
        return [
            self._run_scene_with_psf(
                _slice_chunk_single_scene(chunk_ct, offsets, slot, slice_meta),
                scene_id=int(ctx.scene_ids[slot]),
                region=region,
                survey_info=survey_info,
                sampler=sampler,
                stage_dir=stage_dir,
                default_psf=default_psf,
                visit_meta_cache=visit_meta_cache,
                handoff=(target_visit_block_idx, p_batch_end, handoff_index_all, ctx, slot)
                if int(ctx.scene_ids[slot]) not in pre_suffix_fallbacks
                else None,
            )
            for slot in range(ctx.n_scenes)
        ]

    def _run_single_component_chunk(
        self,
        slicer: _SceneTableSlicer,
        chunk_entries: Sequence[tuple[int, int, int]],
        chunk_tids: NDArray[np.int64],
        chunk_comp_pos: NDArray[np.int64],
        chunk_obs_starts: NDArray[np.int64],
        chunk_obs_ends: NDArray[np.int64],
        chunk_obs_counts: NDArray[np.int64],
        *,
        region: tuple[int, int],
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stage_dir: Path | None,
        default_psf: GaussianPSFModel,
        visit_meta_cache: _VisitMetaCache,
        target_visit_block_idx: int,
    ) -> list[SceneExecutionResult]:
        """Execute one observation-bounded chunk of 1-component scenes via batch prefix + suffix/handoff."""
        chunk_ct, offsets = slicer.slice_preindexed(
            chunk_tids, chunk_comp_pos, chunk_obs_starts, chunk_obs_ends, chunk_obs_counts
        )
        slice_meta = _build_chunk_slice_meta(chunk_ct)
        chunk_sids = np.array([sid for _, sid, _ in chunk_entries], dtype=np.int64)
        obs_scene_ids = np.repeat(chunk_sids, chunk_obs_counts)
        ctx = BatchContext(
            components=chunk_ct,
            scene_ids=chunk_sids,
            obs_scene_ids=obs_scene_ids,
            scene_obs_offsets=offsets,
            survey_info=survey_info,
            sampler=sampler,
            stamp_size=self._stamp_size,
            region=region,
            diff_noise_factor=self._diff_noise_factor,
            stage_dir=stage_dir,
            visit_meta_cache=visit_meta_cache,
        )
        eager_stages, p_stateless, p_batch_end, handoff_products = self._plan_visit_block_batch(
            self._blocks[target_visit_block_idx], ctx
        )
        if p_batch_end == 0:
            return [
                self._run_scene_with_psf(
                    _slice_chunk_single_scene(chunk_ct, offsets, slot, slice_meta),
                    scene_id=sid,
                    region=region,
                    survey_info=survey_info,
                    sampler=sampler,
                    stage_dir=stage_dir,
                    default_psf=default_psf,
                    visit_meta_cache=visit_meta_cache,
                )
                for slot, (_, sid, _) in enumerate(chunk_entries)
            ]

        batch = BatchWorkspace(ctx, product_lifetimes=self._product_lifetimes)
        return self._run_batch_chunk_stages(
            batch,
            ctx,
            chunk_ct,
            offsets,
            slice_meta,
            eager_stages,
            p_stateless,
            p_batch_end,
            handoff_products,
            region=region,
            survey_info=survey_info,
            sampler=sampler,
            stage_dir=stage_dir,
            default_psf=default_psf,
            visit_meta_cache=visit_meta_cache,
            target_visit_block_idx=target_visit_block_idx,
        )

    def _run_scenes_with_psf(
        self,
        components: ComponentTable,
        scene_entries: Sequence[tuple[int, Sequence[int]]],
        *,
        region: tuple[int, int],
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stage_dir: Path | None = None,
        batched: bool = True,
        batch_max_obs: int = DEFAULT_BATCH_MAX_OBS,
        default_psf: GaussianPSFModel | None = None,
    ) -> list[SceneExecutionResult]:
        """Execute a sequence of scenes using batched chunks where eligible and reusing shared PSF/caches."""
        if not isinstance(batched, bool):
            raise TypeError(f"batched must be a bool, got {type(batched).__name__}.")
        max_obs = require_int(batch_max_obs, name="batch_max_obs", min_val=1)
        n_total = len(scene_entries)
        if n_total == 0:
            return []

        all_sids = coerce_int64_array([sid for sid, _ in scene_entries], name="scene_ids", ndim=1)
        if all_sids.size > 1 and not bool(np.all(all_sids[1:] > all_sids[:-1])):
            sorted_sids = np.sort(all_sids)
            if bool(np.any(sorted_sids[1:] == sorted_sids[:-1])):
                raise ValueError("scene_entries scene_id values must be unique.")

        psf = default_psf if default_psf is not None else GaussianPSFModel(survey_info.obstable)
        slicer = _SceneTableSlicer(components)
        visit_meta_cache = _VisitMetaCache(survey_info, sampler)

        def _run_loop_scene(sid_v: int, tids_v: Sequence[int]) -> SceneExecutionResult:
            return self._run_scene_with_psf(
                slicer.slice_scene(tids_v),
                scene_id=sid_v,
                region=region,
                survey_info=survey_info,
                sampler=sampler,
                stage_dir=stage_dir,
                default_psf=psf,
                visit_meta_cache=visit_meta_cache,
            )

        target_visit_block_idx = next(
            (bi for bi, blk in enumerate(self._blocks) if blk.kind == "visit"), None
        )
        if not batched or target_visit_block_idx is None:
            return [_run_loop_scene(int(all_sids[i]), tids) for i, (_, tids) in enumerate(scene_entries)]

        single_entries: list[tuple[int, int, int]] = []
        multi_entries: list[tuple[int, int, Sequence[int]]] = []
        for out_pos, (_, scene_tids) in enumerate(scene_entries):
            sid = int(all_sids[out_pos])
            if len(scene_tids) == 1:
                single_entries.append((out_pos, sid, int(scene_tids[0])))
            else:
                multi_entries.append((out_pos, sid, scene_tids))

        results: list[SceneExecutionResult | None] = [None] * n_total
        for out_pos, sid, scene_tids in multi_entries:
            results[out_pos] = _run_loop_scene(sid, scene_tids)

        if single_entries:
            single_tids = np.array([tid for _, _, tid in single_entries], dtype=np.int64)
            comp_pos = np.searchsorted(slicer._comp_tids, single_tids)
            obs_starts = np.searchsorted(slicer._obs_tids, single_tids, side="left")
            obs_ends = np.searchsorted(slicer._obs_tids, single_tids, side="right")
            obs_counts = obs_ends - obs_starts

            for c_start, c_stop in _chunk_single_component_scenes(obs_counts, max_obs):
                chunk_slice, c_tids, c_comp_pos, c_obs_starts, c_obs_ends, c_obs_counts = (
                    _order_chunk_by_truth_id(
                        single_entries[c_start:c_stop],
                        single_tids[c_start:c_stop],
                        comp_pos[c_start:c_stop],
                        obs_starts[c_start:c_stop],
                        obs_ends[c_start:c_stop],
                        obs_counts[c_start:c_stop],
                    )
                )

                chunk_results = self._run_single_component_chunk(
                    slicer,
                    chunk_slice,
                    c_tids,
                    c_comp_pos,
                    c_obs_starts,
                    c_obs_ends,
                    c_obs_counts,
                    region=region,
                    survey_info=survey_info,
                    sampler=sampler,
                    stage_dir=stage_dir,
                    default_psf=psf,
                    visit_meta_cache=visit_meta_cache,
                    target_visit_block_idx=target_visit_block_idx,
                )
                for (out_pos, _, _), res in zip(chunk_slice, chunk_results, strict=True):
                    results[out_pos] = res

        return cast(list[SceneExecutionResult], results)

    def run_scenes(
        self,
        components: ComponentTable,
        scene_entries: Sequence[tuple[int, Sequence[int]]],
        *,
        region: tuple[int, int],
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stage_dir: Path | None = None,
        batched: bool = True,
        batch_max_obs: int = DEFAULT_BATCH_MAX_OBS,
    ) -> list[SceneExecutionResult]:
        """Execute all stage blocks across a sequence of scenes, batching eligible 1-component scenes.

        One-component scenes are partitioned sequentially into observation-bounded whole-scene
        chunks (targeting ``batch_max_obs`` observations per chunk without ever splitting a
        scene) and executed through each batchable leading stage's :meth:`~emulynx.Stage.run_batch`
        before handing off any trailing stages to the canonical per-scene visit loop. Multi-component
        scenes (and all scenes when ``batched=False``) run through :meth:`run_scene`. Results are
        always returned in exact ``scene_entries`` input order.

        Parameters
        ----------
        components : ComponentTable
            Region or survey component table covering all ``truth_id`` values in ``scene_entries``.
        scene_entries : sequence of (int, sequence of int)
            Ordered ``(scene_id, scene_truth_ids)`` pairs to execute.
        region : tuple of (int, int)
            Diagnostic ``(healpix_order, healpix_pixel)`` identifier for the active region.
        survey_info : SurveyInfo
            Active survey metadata, observation table, passbands, and noise model.
        sampler : KeyedSampler
            Survey stateless keyed sampler.
        stage_dir : pathlib.Path, optional
            Auxiliary directory for stage files, or ``None`` for in-memory runs.
        batched : bool, default True
            If True, execute eligible leading stages on 1-component scenes via batched chunks;
            if False, execute every scene through the canonical single-scene loop.
        batch_max_obs : int, default 65_536
            Target maximum observation rows (and scenes) per batched chunk (``>= 1``).

        Returns
        -------
        list of SceneExecutionResult
            Collected per-scene execution results in exact input ``scene_entries`` order.

        Raises
        ------
        TypeError
            If ``batched`` is not a ``bool`` or ``batch_max_obs`` is not a non-boolean ``int``.
        ValueError
            If ``batch_max_obs < 1``, observation ``obs_idx`` / ``mjd`` values are invalid,
            or ``scene_entries`` contains duplicate ``scene_id`` values.
        """
        return self._run_scenes_with_psf(
            components,
            scene_entries,
            region=region,
            survey_info=survey_info,
            sampler=sampler,
            stage_dir=stage_dir,
            batched=batched,
            batch_max_obs=batch_max_obs,
        )

    def run_scene(
        self,
        scene_components: ComponentTable,
        *,
        scene_id: int,
        region: tuple[int, int],
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stage_dir: Path | None = None,
    ) -> SceneExecutionResult:
        """Execute all stage blocks sequentially for a single scene.

        Parameters
        ----------
        scene_components : ComponentTable
            Components slice for this scene (ordered by ascending ``truth_id``).
        scene_id : int
            Diagnostic scene identifier.
        region : tuple of (int, int)
            Diagnostic ``(healpix_order, healpix_pixel)`` identifier.
        survey_info : SurveyInfo
            Active survey metadata and observation table.
        sampler : KeyedSampler
            Survey stateless keyed sampler.
        stage_dir : pathlib.Path, optional
            Auxiliary directory for stage files, or ``None`` for in-memory runs.

        Returns
        -------
        SceneExecutionResult
            Collected scene objects, optional ``detection_links``, archived history,
            stage nested rows, and surviving scene deferred payloads.
        """
        return self._run_scene_with_psf(
            scene_components,
            scene_id=scene_id,
            region=region,
            survey_info=survey_info,
            sampler=sampler,
            stage_dir=stage_dir,
        )
