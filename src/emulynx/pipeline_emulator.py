"""PipelineEmulator: 6-rule build-time validation, compatibility checks, and stage-block execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    normalize_str_mapping,
    normalize_str_tuple,
    require_float,
    require_int,
    require_nonempty_str,
    series_to_int64,
)
from .components import ComponentTable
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


def _validate_diff_noise_factor(
    diff_noise_factor: float | Mapping[str, float],
) -> float | dict[str, float]:
    """Validate scalar or per-band difference-image noise multiplier ``kappa_b``."""
    if isinstance(diff_noise_factor, Mapping):
        if not diff_noise_factor:
            raise ValueError("diff_noise_factor mapping must be non-empty.")
        return {
            require_nonempty_str(band, name="diff_noise_factor band key"): require_float(
                val, name=f"diff_noise_factor[{band!r}]", min_val=0.0, strict_min=True
            )
            for band, val in diff_noise_factor.items()
        }
    return require_float(diff_noise_factor, name="diff_noise_factor", min_val=0.0, strict_min=True)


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

    def _kappa_for_band(self, band: str) -> float:
        """Return the difference-image noise factor ``kappa_b`` for ``band``."""
        if isinstance(self._diff_noise_factor, dict):
            if band not in self._diff_noise_factor:
                raise CompatibilityError(
                    f"PipelineEmulator.diff_noise_factor is missing entry for filter {band!r}."
                )
            return self._diff_noise_factor[band]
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
        contributions, and verifies them via
        :meth:`~emulynx.stages.SceneStage.check_interaction_radius`.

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

        _validate_obstable_float_col(obstable, "pixel_scale", survey_name=sname, min_val=0.0, strict_min=True)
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

        contrib: list[tuple[str, float]] = []
        for idx, st in enumerate(self._stages[1:], start=1):
            label = _stage_label(idx, st)
            r = require_float(
                st.required_interaction_radius(survey_info, stamp_size=self._stamp_size),
                name=f"{label}.required_interaction_radius()",
                min_val=0.0,
                exc_type=CompatibilityError,
            )
            if r > 0.0:
                contrib.append((label, r))
        if contrib:
            self._scene_stage.check_interaction_radius(
                sum(r for _, r in contrib),
                survey_info=survey_info,
                details=tuple(contrib),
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
            kappa_b = self._kappa_for_band(band)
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
        self, scene_components: ComponentTable, survey_info: SurveyInfo
    ) -> list[VisitContext]:
        """Extract chronological scene visits and build immutable ``VisitContext`` objects."""
        obstable = survey_info.obstable
        visits = self._extract_scene_visits(scene_components, len(obstable))
        if not visits:
            return []
        obs_indices = np.array([v[0] for v in visits], dtype=np.int64)
        ps_vals = np.asarray(obstable.get_value_per_row("pixel_scale", indices=obs_indices), dtype=np.float64)
        rot_vals = (
            np.asarray(
                obstable.get_value_per_row("rotation", indices=obs_indices, default=0.0), dtype=np.float64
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
    ) -> SceneExecutionResult:
        """Execute all stage blocks for one scene, optionally reusing a shared ``GaussianPSFModel``."""
        visit_contexts = self._build_scene_visit_contexts(scene_components, survey_info)
        work = Workspace(
            components=scene_components,
            survey_info=survey_info,
            sampler=sampler,
            stamp_size=self._stamp_size,
            scene=SceneContext(scene_id=scene_id, region=region),
            product_lifetimes=self._product_lifetimes,
            psf=default_psf if default_psf is not None else GaussianPSFModel(survey_info.obstable),
            stage_dir=stage_dir,
        )

        for block in self._blocks:
            if block.kind == "scene":
                idx, stage = block.stages[0]
                meta = self._stage_metas[idx]
                if meta.on_demand:
                    _register_on_demand(work, idx, stage, meta, "scene")
                else:
                    work._set_visit(None)
                    with work._stage_scope(
                        idx, stage, reads=meta.reads, writes=meta.writes, nested_specs=meta.nested_specs
                    ):
                        stage.run(work)
            else:
                eager_stages: list[tuple[int, Stage, _StageMeta]] = []
                for idx, stage in block.stages:
                    meta = self._stage_metas[idx]
                    if meta.on_demand:
                        _register_on_demand(work, idx, stage, meta, "visit")
                    else:
                        eager_stages.append((idx, stage, meta))

                for visit_ctx in visit_contexts:
                    work._clear_visit_products()
                    work._set_visit(visit_ctx)
                    for idx, stage, meta in eager_stages:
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

        return SceneExecutionResult(
            scene_id=scene_id,
            components=scene_components,
            objects=work._get_internal("objects"),
            detection_links=work._get_internal("detection_links"),
            history=work._history,
            nested_rows=work._nested_rows_snapshot(),
            deferred_payloads=work._finalize_scene_payloads(),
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
