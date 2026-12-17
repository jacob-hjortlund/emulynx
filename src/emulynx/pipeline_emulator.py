"""PipelineEmulator: 6-rule build-time validation, compatibility checks, and stage-block execution."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from .components import ComponentTable
from .exceptions import CompatibilityError, PipelineOrderError
from .sampler import KeyedSampler, check_psf_sigma_compatibility, compute_psf_sigma
from .stages import SceneStage, Stage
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


@dataclass(frozen=True)
class StageBlock:
    """Contiguous execution block partitioned from ``PipelineEmulator.stages[1:]``.

    Attributes
    ----------
    kind : {'scene', 'visit'}
        ``'scene'`` holds a single per-scene stage; ``'visit'`` holds a maximal
        contiguous run of per-visit stages sharing one chronological visit loop.
    stages : tuple of (int, Stage)
        Ordered ``(stage_index, stage)`` pairs belonging to this block.
    """

    kind: Literal["scene", "visit"]
    stages: tuple[tuple[int, Stage], ...]


@dataclass(frozen=True)
class _StageMeta:
    """Validated, stdlib-picklable metadata snapshot for one non-scene stage."""

    stage_index: int
    stage: Stage
    scope: Literal["scene", "visit"]
    on_demand: bool
    reads: frozenset[str]
    writes: frozenset[str]
    write_specs: tuple[ProductSpec, ...]
    resolved_columns: tuple[ColumnSpec, ...]
    nested_specs: dict[str, ColumnSpec]
    provides_columns: dict[str, tuple[str, ...]]
    reads_columns: dict[str, tuple[str, ...]]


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
        Optional ``work["detection_links"]`` mapping ``(history_det_idx, local_object_id)``
        written by a per-scene multi-block association stage, or ``None``.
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


def _validate_stamp_size(stamp_size: Any) -> int:
    """Validate that ``stamp_size`` is a strictly positive integer (rejecting booleans)."""
    if (
        isinstance(stamp_size, bool | np.bool_)
        or not isinstance(stamp_size, int | np.integer)
        or int(stamp_size) <= 0
    ):
        raise ValueError(f"stamp_size must be a strictly positive integer [pixels], got {stamp_size!r}.")
    return int(stamp_size)


def _validate_diff_noise_factor(
    diff_noise_factor: float | Mapping[str, float],
) -> float | dict[str, float]:
    """Validate scalar or per-band difference-image noise multiplier ``kappa_b``."""
    if isinstance(diff_noise_factor, Mapping):
        if len(diff_noise_factor) == 0:
            raise ValueError("diff_noise_factor mapping must be non-empty.")
        cleaned: dict[str, float] = {}
        for band, val in diff_noise_factor.items():
            if not isinstance(band, str) or not band.strip():
                raise ValueError(f"diff_noise_factor band key must be a non-empty string, got {band!r}.")
            if isinstance(val, bool | np.bool_) or not isinstance(val, int | float | np.number):
                raise ValueError(f"diff_noise_factor[{band!r}] must be a positive finite float, got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(
                    f"diff_noise_factor[{band!r}] must be finite and strictly positive, got {fval}."
                )
            cleaned[band] = fval
        return cleaned

    if isinstance(diff_noise_factor, bool | np.bool_) or not isinstance(
        diff_noise_factor, int | float | np.number
    ):
        raise ValueError(
            "diff_noise_factor must be a positive finite float or per-band mapping, "
            f"got {type(diff_noise_factor).__name__}."
        )
    fval = float(diff_noise_factor)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"diff_noise_factor must be finite and strictly positive, got {fval}.")
    return fval


def _stage_label(stage_index: int, stage: Stage) -> str:
    """Format a clear stage identifier for validation error messages."""
    return f"{stage.__class__.__name__} (stage {stage_index})"


def _normalize_str_tuple(raw: Any, *, field_name: str, label: str) -> tuple[str, ...]:
    """Validate and snapshot a sequence of non-empty strings."""
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
        raise PipelineOrderError(f"{label}: '{field_name}' must be a sequence of strings.")
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise PipelineOrderError(
                f"{label}: '{field_name}' entries must be non-empty strings, got {item!r}."
            )
        result.append(item)
    return tuple(result)


def _normalize_col_mapping(raw: Any, *, field_name: str, label: str) -> dict[str, tuple[str, ...]]:
    """Validate and snapshot a ``{product_name: tuple[str, ...]}`` mapping."""
    if not isinstance(raw, Mapping):
        raise PipelineOrderError(f"{label}: '{field_name}' must be a mapping from product name to columns.")
    out: dict[str, tuple[str, ...]] = {}
    for prod, cols in raw.items():
        if not isinstance(prod, str) or not prod.strip():
            raise PipelineOrderError(f"{label}: '{field_name}' key must be a non-empty string, got {prod!r}.")
        out[prod] = _normalize_str_tuple(cols, field_name=f"{field_name}[{prod!r}]", label=label)
    return out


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
        mapping) applied to ``work.visit.sigma_f``. Ignored by image stages, which
        model template noise explicitly.

    Raises
    ------
    PipelineOrderError
        If any of the 6 build-time order, lifetime, ``on_demand``, or column rules fails.
    ValueError
        If ``stamp_size`` or ``diff_noise_factor`` fails validation.
    """

    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        stamp_size: int,
        diff_noise_factor: float | Mapping[str, float] = 1.0,
    ) -> None:
        self._stamp_size: int = _validate_stamp_size(stamp_size)
        self._diff_noise_factor: float | dict[str, float] = _validate_diff_noise_factor(diff_noise_factor)

        if isinstance(stages, str | bytes) or not isinstance(stages, Sequence) or len(stages) == 0:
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

        for idx, st in enumerate(stages_tuple[1:], start=1):
            if not isinstance(st, Stage):
                raise PipelineOrderError(
                    f"Stage at index {idx} must be a Stage instance, got {type(st).__name__}."
                )
            if isinstance(st, SceneStage) or st.scope == "survey":
                raise PipelineOrderError(
                    f"Only one SceneStage is allowed (at index 0); found extra {_stage_label(idx, st)}."
                )
            if st.scope not in ("scene", "visit"):
                raise PipelineOrderError(
                    f"{_stage_label(idx, st)} has invalid scope {st.scope!r}; expected 'scene' or 'visit'."
                )
            if not isinstance(st.on_demand, bool):
                raise PipelineOrderError(
                    f"{_stage_label(idx, st)}: on_demand must be a bool, got {type(st.on_demand).__name__}."
                )

        # Normalize per-stage metadata, product lifetimes, and resolved columns.
        product_lifetimes: dict[str, ProductLifetime] = {
            name: spec.lifetime for name, spec in STANDARD_PRODUCTS.items()
        }
        stage_metas: list[_StageMeta] = []
        writers_by_product: dict[str, list[tuple[int, Stage, bool]]] = {}

        # Snapshot and validate params and group_invariant_params across all stages (incl. SceneStage).
        merged_params_buf: dict[str, list[str]] = {}
        merged_inv_buf: dict[str, list[str]] = {}
        for idx_all, st_all in enumerate(stages_tuple):
            lbl_all = _stage_label(idx_all, st_all)
            st_params = _normalize_col_mapping(st_all.params, field_name="params", label=lbl_all)
            st_inv = _normalize_col_mapping(
                st_all.group_invariant_params, field_name="group_invariant_params", label=lbl_all
            )
            for cls_k, pats in st_params.items():
                bucket = merged_params_buf.setdefault(cls_k, [])
                for p in pats:
                    if p not in bucket:
                        bucket.append(p)
            for cls_k, pats in st_inv.items():
                bucket = merged_inv_buf.setdefault(cls_k, [])
                for p in pats:
                    if p not in bucket:
                        bucket.append(p)

        for idx, st in enumerate(stages_tuple[1:], start=1):
            label = _stage_label(idx, st)
            reads_tup = _normalize_str_tuple(st.reads, field_name="reads", label=label)

            if isinstance(st.writes, str | bytes) or not isinstance(st.writes, Sequence):
                raise PipelineOrderError(
                    f"{label}: 'writes' must be a sequence of product names or ProductSpec."
                )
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
                    if (
                        entry.name in STANDARD_PRODUCTS
                        and entry.lifetime != STANDARD_PRODUCTS[entry.name].lifetime
                    ):
                        std_life = STANDARD_PRODUCTS[entry.name].lifetime
                        raise PipelineOrderError(
                            f"{label} declares standard product {entry.name!r} with lifetime "
                            f"{entry.lifetime!r}, conflicting with standard lifetime {std_life!r}."
                        )
                    spec = entry
                else:
                    raise PipelineOrderError(
                        f"{label}: 'writes' entries must be str or ProductSpec, got {type(entry).__name__}."
                    )

                if spec.name in FRAMEWORK_READONLY_PRODUCTS:
                    raise PipelineOrderError(
                        f"{label} cannot write read-only framework product {spec.name!r}."
                    )
                if spec.name in product_lifetimes and product_lifetimes[spec.name] != spec.lifetime:
                    raise PipelineOrderError(
                        f"{label} declares custom product {spec.name!r} with lifetime {spec.lifetime!r}, "
                        f"conflicting with previously declared lifetime {product_lifetimes[spec.name]!r}."
                    )
                product_lifetimes[spec.name] = spec.lifetime
                if spec.name not in seen_writes:
                    seen_writes.add(spec.name)
                    write_specs.append(spec)
                    writers_by_product.setdefault(spec.name, []).append((idx, st, st.on_demand))

            resolved_cols_raw = st.resolve_columns(stamp_size=self._stamp_size)
            if not isinstance(resolved_cols_raw, Sequence):
                raise PipelineOrderError(f"{label}: resolve_columns() must return a sequence of ColumnSpec.")
            resolved_cols: list[ColumnSpec] = []
            nested_specs: dict[str, ColumnSpec] = {}
            for col in resolved_cols_raw:
                if not isinstance(col, ColumnSpec):
                    raise PipelineOrderError(
                        f"{label}: resolved column entry must be a ColumnSpec, got {type(col).__name__}."
                    )
                if col.row_kind == "detection" and "detections" not in seen_writes:
                    raise PipelineOrderError(
                        f"{label} declares detection column {col.name!r} without 'detections' in 'writes'."
                    )
                if col.row_kind == "forced" and "forced" not in seen_writes:
                    raise PipelineOrderError(
                        f"{label} declares forced column {col.name!r} without 'forced' in 'writes'."
                    )
                if col.row_kind == "object" and "objects" not in seen_writes:
                    raise PipelineOrderError(
                        f"{label} declares object column {col.name!r} without 'objects' in 'writes'."
                    )
                if col.row_kind == "nested":
                    nested_specs[col.name] = col
                resolved_cols.append(col)

            provides_cols = _normalize_col_mapping(
                st.provides_columns, field_name="provides_columns", label=label
            )
            for prod_key in provides_cols:
                if prod_key not in seen_writes:
                    raise PipelineOrderError(
                        f"{label} declares provides_columns for product {prod_key!r}, "
                        "which is not in its 'writes'."
                    )
            reads_cols = _normalize_col_mapping(st.reads_columns, field_name="reads_columns", label=label)

            stage_metas.append(
                _StageMeta(
                    stage_index=idx,
                    stage=st,
                    scope=st.scope,  # type: ignore[arg-type]
                    on_demand=st.on_demand,
                    reads=frozenset(reads_tup),
                    writes=frozenset(seen_writes),
                    write_specs=tuple(write_specs),
                    resolved_columns=tuple(resolved_cols),
                    nested_specs=nested_specs,
                    provides_columns=provides_cols,
                    reads_columns=reads_cols,
                )
            )

        # Rule 5: on_demand=True stages must have exclusive write ownership.
        for prod_name, writers in writers_by_product.items():
            on_demand_writers = [(idx, st) for idx, st, is_od in writers if is_od]
            if not on_demand_writers:
                continue
            od_idx, od_st = on_demand_writers[0]
            if prod_name in FRAMEWORK_PROVIDED_PRODUCTS:
                raise PipelineOrderError(
                    f"On-demand {_stage_label(od_idx, od_st)} cannot write framework-provided product "
                    f"{prod_name!r}."
                )
            if len(writers) > 1:
                other_desc = ", ".join(_stage_label(i, s) for i, s, _ in writers if i != od_idx)
                raise PipelineOrderError(
                    f"On-demand {_stage_label(od_idx, od_st)} writes product {prod_name!r}, which is "
                    f"also written by {other_desc}."
                )

        # Rules 3, 2, 4, and 6 in stage order.
        available_scene: set[str] = set(FRAMEWORK_PROVIDED_PRODUCTS)
        available_visit: set[str] = set()
        available_cols: dict[str, set[str]] = {
            "components": set(STANDARD_CORE_COLUMNS["components"]),
        }
        seen_columns: dict[tuple[str, str], tuple[int, Stage, ColumnSpec]] = {}
        seen_top_level_names: dict[str, tuple[int, Stage, str]] = {}
        lightcurve_col_dtypes: dict[str, tuple[int, Stage, Any]] = {}
        all_declared_columns: list[ColumnSpec] = []

        for meta in stage_metas:
            label = _stage_label(meta.stage_index, meta.stage)

            # Rule 3: per-scene stages cannot read or write visit-lifetime products.
            if meta.scope == "scene":
                for prod in sorted(meta.reads):
                    if product_lifetimes.get(prod) == "visit":
                        raise PipelineOrderError(
                            f"Per-scene stage {label} cannot read visit-lifetime product {prod!r}."
                        )
                for spec in meta.write_specs:
                    if spec.lifetime == "visit":
                        raise PipelineOrderError(
                            f"Per-scene stage {label} cannot write visit-lifetime product {spec.name!r}."
                        )
                # Entering a per-scene stage ends any preceding visit-loop block.
                available_visit.clear()
                for prod in list(available_cols.keys()):
                    if product_lifetimes.get(prod) == "visit":
                        del available_cols[prod]

            # Rule 2: every read must be provided by framework, earlier stage in scope/block,
            # or a scene-lifetime product written by this stage itself.
            self_scene_writes = {spec.name for spec in meta.write_specs if spec.lifetime == "scene"}
            readable_now = available_scene | available_visit | self_scene_writes
            for prod in sorted(meta.reads):
                if prod not in readable_now:
                    raise PipelineOrderError(
                        f"{label} reads unavailable product {prod!r} (no earlier stage in the current "
                        "block writes it)."
                    )

            # Rule 6: reads_columns must reference read tabular products (never 'history') and
            # columns provided strictly by earlier stages or framework 'components'.
            for prod, req_cols in meta.reads_columns.items():
                if prod not in meta.reads:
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

            # Rule 4: stage-added column uniqueness and cross-kind lightcurve dtype consistency.
            for col in meta.resolved_columns:
                key = (col.row_kind, col.name)
                if key in seen_columns:
                    prev_idx, prev_st, _ = seen_columns[key]
                    raise PipelineOrderError(
                        f"Duplicate {col.row_kind!r} column {col.name!r} declared by {label} and "
                        f"{_stage_label(prev_idx, prev_st)}."
                    )
                seen_columns[key] = (meta.stage_index, meta.stage, col)

                if col.row_kind in ("object", "nested"):
                    if col.name in seen_top_level_names:
                        prev_idx, prev_st, prev_kind = seen_top_level_names[col.name]
                        raise PipelineOrderError(
                            f"Top-level {col.row_kind!r} name {col.name!r} in {label} collides with "
                            f"{prev_kind!r} name declared by {_stage_label(prev_idx, prev_st)}."
                        )
                    seen_top_level_names[col.name] = (meta.stage_index, meta.stage, col.row_kind)

                if col.row_kind in ("detection", "forced"):
                    if col.name in lightcurve_col_dtypes:
                        prev_idx, prev_st, prev_dtype = lightcurve_col_dtypes[col.name]
                        if col.dtype != prev_dtype:
                            raise PipelineOrderError(
                                f"Lightcurve column {col.name!r} declared by {label} with dtype "
                                f"{col.dtype!r} conflicts with dtype {prev_dtype!r} from "
                                f"{_stage_label(prev_idx, prev_st)}."
                            )
                    else:
                        lightcurve_col_dtypes[col.name] = (meta.stage_index, meta.stage, col.dtype)

                all_declared_columns.append(col)

            # Advance available products and columns after this stage runs.
            for spec in meta.write_specs:
                if spec.lifetime == "scene":
                    available_scene.add(spec.name)
                else:
                    available_visit.add(spec.name)

            for prod, cols in meta.provides_columns.items():
                available_cols.setdefault(prod, set()).update(cols)
            for col in meta.resolved_columns:
                if col.row_kind == "detection":
                    available_cols.setdefault("detections", set()).add(col.name)
                elif col.row_kind == "forced":
                    available_cols.setdefault("forced", set()).add(col.name)
                elif col.row_kind == "object":
                    available_cols.setdefault("objects", set()).add(col.name)

        # Partition stages[1:] into contiguous StageBlock objects.
        blocks: list[StageBlock] = []
        visit_buf: list[tuple[int, Stage]] = []
        for meta in stage_metas:
            if meta.scope == "scene":
                if visit_buf:
                    blocks.append(StageBlock(kind="visit", stages=tuple(visit_buf)))
                    visit_buf = []
                blocks.append(StageBlock(kind="scene", stages=((meta.stage_index, meta.stage),)))
            else:
                visit_buf.append((meta.stage_index, meta.stage))
        if visit_buf:
            blocks.append(StageBlock(kind="visit", stages=tuple(visit_buf)))

        self._stages: tuple[Stage, ...] = stages_tuple
        self._scene_stage: SceneStage = first
        self._stage_metas: dict[int, _StageMeta] = {m.stage_index: m for m in stage_metas}
        self._product_lifetimes: dict[str, ProductLifetime] = product_lifetimes
        self._blocks: tuple[StageBlock, ...] = tuple(blocks)
        self._declared_columns: tuple[ColumnSpec, ...] = tuple(all_declared_columns)
        self._merged_params: dict[str, tuple[str, ...]] = {
            cls_k: tuple(pats) for cls_k, pats in merged_params_buf.items()
        }
        self._merged_group_invariant_params: dict[str, tuple[str, ...]] = {
            cls_k: tuple(pats) for cls_k, pats in merged_inv_buf.items()
        }

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Return the immutable tuple of all stages (starting with ``SceneStage``).

        Returns
        -------
        tuple of Stage
            Ordered pipeline stages.
        """
        return self._stages

    @property
    def scene_stage(self) -> SceneStage:
        """Return the pipeline's survey-level ``SceneStage`` (``stages[0]``).

        Returns
        -------
        SceneStage
            The scene-grouping stage.
        """
        return self._scene_stage

    @property
    def stamp_size(self) -> int:
        """Return the square cutout width in pixels [px].

        Returns
        -------
        int
            Square cutout width in pixels.
        """
        return self._stamp_size

    @property
    def diff_noise_factor(self) -> float | dict[str, float]:
        """Return the scalar or copied per-band difference-image noise factor ``kappa_b``.

        Returns
        -------
        float or dict of str to float
            Scalar factor or fresh defensive copy of the per-band mapping.
        """
        if isinstance(self._diff_noise_factor, dict):
            return dict(self._diff_noise_factor)
        return self._diff_noise_factor

    @property
    def blocks(self) -> tuple[StageBlock, ...]:
        """Return contiguous scene and visit-loop execution blocks.

        Returns
        -------
        tuple of StageBlock
            Ordered execution blocks partitioned from ``stages[1:]``.
        """
        return self._blocks

    @property
    def declared_columns(self) -> tuple[ColumnSpec, ...]:
        """Return all resolved stage-added ``ColumnSpec`` declarations in pipeline order.

        Returns
        -------
        tuple of ColumnSpec
            Resolved output column and nested table declarations.
        """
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
        """Validate survey metadata and invoke every stage's ``check_compatibility``.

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
            If ``survey_info`` is not a ``SurveyInfo``, ``ObsTable`` lacks valid positive
            ``pixel_scale``, contains non-finite ``rotation`` or invalid present PSF width
            columns, misses a band in per-band ``diff_noise_factor``, or any stage's
            ``check_compatibility`` fails.
        """
        if not isinstance(survey_info, SurveyInfo):
            raise CompatibilityError(
                f"survey_info must be a SurveyInfo instance, got {type(survey_info).__name__}."
            )
        obstable = survey_info.obstable
        n_obs = len(obstable)

        if "pixel_scale" not in obstable:
            raise CompatibilityError(
                f"Survey '{survey_info.survey_name}' ObsTable is missing required 'pixel_scale' "
                "needed for rotated-stamp geometry and truth-map construction."
            )
        try:
            pix_scales = np.asarray(obstable.get_value_per_row("pixel_scale"), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CompatibilityError(
                f"Survey '{survey_info.survey_name}' ObsTable 'pixel_scale' values must be numeric: {exc}"
            ) from exc
        if n_obs > 0 and not (np.all(np.isfinite(pix_scales)) and np.all(pix_scales > 0.0)):
            raise CompatibilityError(
                f"Survey '{survey_info.survey_name}' ObsTable 'pixel_scale' values must be finite "
                "and strictly positive."
            )

        for coord_col in ("ra", "dec"):
            if coord_col not in obstable:
                raise CompatibilityError(
                    f"Survey '{survey_info.survey_name}' ObsTable is missing required pointing column "
                    f"{coord_col!r} needed for rotated-stamp truth-map construction."
                )
            if n_obs > 0:
                try:
                    coord_vals = np.asarray(obstable.get_value_per_row(coord_col), dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise CompatibilityError(
                        f"Survey '{survey_info.survey_name}' ObsTable {coord_col!r} values must be numeric: "
                        f"{exc}"
                    ) from exc
                if not np.all(np.isfinite(coord_vals)):
                    raise CompatibilityError(
                        f"Survey '{survey_info.survey_name}' ObsTable {coord_col!r} values must be finite."
                    )

        if "rotation" in obstable and n_obs > 0:
            try:
                rot_vals = np.asarray(obstable.get_value_per_row("rotation"), dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise CompatibilityError(
                    f"Survey '{survey_info.survey_name}' ObsTable 'rotation' values must be numeric: {exc}"
                ) from exc
            if not np.all(np.isfinite(rot_vals)):
                raise CompatibilityError(
                    f"Survey '{survey_info.survey_name}' ObsTable 'rotation' values must be finite."
                )

        if "psf_footprint" in obstable or "seeing" in obstable:
            try:
                check_psf_sigma_compatibility(obstable)
            except ValueError as exc:
                raise CompatibilityError(
                    f"Survey '{survey_info.survey_name}' has invalid PSF width metadata: {exc}"
                ) from exc

        if isinstance(self._diff_noise_factor, dict) and n_obs > 0 and "filter" in obstable:
            obs_filters = sorted({str(f) for f in obstable.get_value_per_row("filter")})
            missing_bands = [b for b in obs_filters if b not in self._diff_noise_factor]
            if missing_bands:
                raise CompatibilityError(
                    f"PipelineEmulator.diff_noise_factor for survey '{survey_info.survey_name}' is "
                    f"missing entries for filters: {missing_bands}."
                )

        for st in self._stages:
            st.check_compatibility(
                survey_info,
                stamp_size=self._stamp_size,
                output_path=output_path,
                group_cols=group_cols,
                class_labels=class_labels,
            )

    def _build_visit_context(
        self,
        obs_idx: int,
        mjd: float,
        band: str,
        *,
        survey_info: SurveyInfo,
        has_psf_metadata: bool,
    ) -> VisitContext:
        """Construct an immutable ``VisitContext`` for ``(obs_idx, mjd, band)``."""
        obstable = survey_info.obstable
        idx_arr = np.array([obs_idx], dtype=np.int64)
        pixel_scale = float(obstable.get_value_per_row("pixel_scale", indices=idx_arr)[0])
        rotation = (
            float(obstable.get_value_per_row("rotation", indices=idx_arr, default=0.0)[0])
            if "rotation" in obstable
            else 0.0
        )
        psf_sigma: float | None = float(compute_psf_sigma(obstable, idx_arr)[0]) if has_psf_metadata else None

        sigma_f: Callable[[ArrayLike], NDArray[np.float64]] | None = None
        if survey_info.noise_model is not None:
            noise_model = survey_info.noise_model
            kappa_b = self._kappa_for_band(band)

            def _sigma_f(flux: ArrayLike) -> NDArray[np.float64]:
                flux_arr = np.asarray(flux, dtype=np.float64)
                orig_shape = flux_arr.shape
                flat = flux_arr.ravel()
                if flat.size == 0:
                    return np.empty(orig_shape, dtype=np.float64)
                idx_vec = np.full(flat.size, obs_idx, dtype=np.int64)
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
    def _extract_scene_visits(
        scene_components: ComponentTable,
        n_obs: int,
    ) -> list[tuple[int, float, str]]:
        """Return unique visits ``(obs_idx, mjd, filter)`` of a scene sorted by ``(mjd, obs_idx)``."""
        obs = scene_components.observations
        if len(obs) == 0:
            return []

        obs_idx_arr = obs["obs_idx"].to_numpy(dtype=np.int64)
        if int(np.min(obs_idx_arr)) < 0 or int(np.max(obs_idx_arr)) >= n_obs:
            raise ValueError(
                f"Scene observation obs_idx values must lie in [0, {n_obs}), "
                f"got range [{int(np.min(obs_idx_arr))}, {int(np.max(obs_idx_arr))}]."
            )

        mjd_arr = obs["mjd"].to_numpy(dtype=np.float64)
        filt_list = obs["filter"].astype(str).tolist()

        seen: dict[int, tuple[float, str]] = {}
        for oidx, mjd_val, band in zip(obs_idx_arr.tolist(), mjd_arr.tolist(), filt_list, strict=True):
            prev = seen.get(oidx)
            if prev is None:
                seen[oidx] = (mjd_val, band)
            elif prev[0] != mjd_val or prev[1] != band:
                raise ValueError(
                    f"Inconsistent (mjd, filter) across scene components for obs_idx={oidx}: "
                    f"{prev} vs {(mjd_val, band)}."
                )

        return sorted(
            ((oidx, mjd_val, band) for oidx, (mjd_val, band) in seen.items()),
            key=lambda item: (item[1], item[0]),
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
        obstable = survey_info.obstable
        has_psf_metadata = ("psf_footprint" in obstable) or ("seeing" in obstable)
        visits = self._extract_scene_visits(scene_components, len(obstable))

        work = Workspace(
            components=scene_components,
            survey_info=survey_info,
            sampler=sampler,
            stamp_size=self._stamp_size,
            scene=SceneContext(scene_id=scene_id, region=region),
            product_lifetimes=self._product_lifetimes,
            psf=GaussianPSFModel(obstable),
            stage_dir=stage_dir,
        )

        for block in self._blocks:
            if block.kind == "scene":
                idx, stage = block.stages[0]
                meta = self._stage_metas[idx]
                if meta.on_demand:
                    for prod in meta.writes:
                        work._register_on_demand(
                            prod,
                            stage_index=idx,
                            stage=stage,
                            reads=meta.reads,
                            writes=meta.writes,
                            nested_specs=meta.nested_specs,
                            scope="scene",
                        )
                else:
                    work._set_visit(None)
                    with work._stage_scope(
                        idx,
                        stage,
                        reads=meta.reads,
                        writes=meta.writes,
                        nested_specs=meta.nested_specs,
                    ):
                        stage.run(work)
            else:
                eager_stages: list[tuple[int, Stage, _StageMeta]] = []
                for idx, stage in block.stages:
                    meta = self._stage_metas[idx]
                    if meta.on_demand:
                        for prod in meta.writes:
                            work._register_on_demand(
                                prod,
                                stage_index=idx,
                                stage=stage,
                                reads=meta.reads,
                                writes=meta.writes,
                                nested_specs=meta.nested_specs,
                                scope="visit",
                            )
                    else:
                        eager_stages.append((idx, stage, meta))

                for obs_idx, mjd_val, band in visits:
                    work._clear_visit_products()
                    visit_ctx = self._build_visit_context(
                        obs_idx,
                        mjd_val,
                        band,
                        survey_info=survey_info,
                        has_psf_metadata=has_psf_metadata,
                    )
                    work._set_visit(visit_ctx)

                    for idx, stage, meta in eager_stages:
                        with work._stage_scope(
                            idx,
                            stage,
                            reads=meta.reads,
                            writes=meta.writes,
                            nested_specs=meta.nested_specs,
                        ):
                            stage.run(work)

                    det_df = work._get_internal("detections")
                    det_start_idx, _ = work._append_visit_history(visit_ctx)
                    work._resolve_visit_detection_payloads(obs_idx, det_df, det_start_idx)

                work._clear_visit_products()
                work._clear_visit_on_demand()
                work._set_visit(None)

        deferred = work._finalize_scene_payloads()
        return SceneExecutionResult(
            scene_id=scene_id,
            components=scene_components,
            objects=work._get_internal("objects"),
            detection_links=work._get_internal("detection_links"),
            history=work._history,
            nested_rows=work._nested_rows_snapshot(),
            deferred_payloads=deferred,
        )
