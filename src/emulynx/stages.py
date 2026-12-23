"""Base stage contract, survey-level ``SceneStage``, and minimal base classes for all stage kinds."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from ._validation import (
    coerce_float64_array,
    has_default_range_index,
    is_missing_scalar,
    require_float,
    require_int,
    require_nonempty_str,
    series_to_int64,
)
from .batch import _method_owner
from .exceptions import CompatibilityError, WorkspaceAccessError

if TYPE_CHECKING:
    from .batch import BatchContext, BatchWorkspace
from .hats_io import DEFAULT_MAX_HATS_ORDER, MAX_HATS_ORDER
from .workspace import (
    _DETECTION_FLOAT_COLUMNS,
    STANDARD_CORE_COLUMNS,
    ColumnSpec,
    ProductSpec,
    ResolvedPayload,
    Workspace,
    _build_new_objects_frame,
    _extract_nonnull_int64,
    _safe_concat_frames,
    empty_candidates_frame,
    empty_detections_frame,
    empty_forced_frame,
    empty_forced_targets_frame,
    empty_objects_frame,
)

__all__ = [
    "AssociationStage",
    "BaseVettingStage",
    "CandidatesStage",
    "DetectionStage",
    "ForcedPhotometryStage",
    "ForcedSelectionStage",
    "MeasurementStage",
    "ObjectUpdateStage",
    "PSFStage",
    "SceneStage",
    "ScienceAndDifferenceStage",
    "Stage",
    "StaticLightStage",
    "TemplatesStage",
]

StageScope = Literal["visit", "scene", "survey"]


def _unique_obstable_filters(obstable: Any, *, survey_name: str) -> tuple[str, ...]:
    """Return unique non-empty filter names from ``obstable['filter']`` in first-seen order."""
    if "filter" not in obstable:
        raise CompatibilityError(f"Survey '{survey_name}' ObsTable is missing 'filter' column.")
    raw = obstable["filter"]
    if isinstance(raw, str):
        return (
            require_nonempty_str(
                raw, name=f"Survey '{survey_name}' ObsTable 'filter'", exc_type=CompatibilityError
            ),
        )
    if not isinstance(raw, pd.Series):
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable 'filter' must be a string or Series, got {type(raw).__name__}."
        )
    bands: list[str] = []
    for band in pd.unique(raw):
        if is_missing_scalar(band):
            raise CompatibilityError(f"Survey '{survey_name}' ObsTable 'filter' contains missing value.")
        bands.append(
            require_nonempty_str(
                band, name=f"Survey '{survey_name}' ObsTable 'filter'", exc_type=CompatibilityError
            )
        )
    return tuple(bands)


def _validate_obstable_band_mapping(
    obstable: Any,
    raw: Mapping[Any, Any],
    col_name: str,
    survey_name: str,
    min_val: float | None,
    max_val: float | None,
    strict_min: bool,
) -> float | None:
    """Validate a per-band ``ObsTable`` mapping entry and return its max value, or ``None``."""
    if len(obstable) == 0:
        bands = list(raw.keys())
    else:
        bands = list(_unique_obstable_filters(obstable, survey_name=survey_name))
        for band in bands:
            if band not in raw:
                raise CompatibilityError(
                    f"Survey '{survey_name}' ObsTable {col_name!r} mapping is missing filter {band!r}."
                )
    vals = [
        require_float(
            raw[b],
            name=f"Survey '{survey_name}' ObsTable {col_name}[{b!r}]",
            min_val=min_val,
            max_val=max_val,
            strict_min=strict_min,
            exc_type=CompatibilityError,
        )
        for b in bands
    ]
    return max(vals) if vals else None


def _validate_obstable_scalar(
    raw: Any,
    col_name: str,
    survey_name: str,
    required: bool,
    min_val: float | None,
    max_val: float | None,
    strict_min: bool,
) -> float | None:
    """Validate a scalar ``ObsTable`` survey default and return its float value, or ``None``."""
    if raw is None:
        if required:
            raise CompatibilityError(f"Survey '{survey_name}' ObsTable {col_name!r} default cannot be None.")
        return None
    val = require_float(
        raw,
        name=f"Survey '{survey_name}' ObsTable {col_name!r}",
        min_val=min_val,
        max_val=max_val,
        strict_min=strict_min,
        exc_type=CompatibilityError,
    )
    if not isinstance(raw, float | int | np.float64 | np.int64):
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable scalar {col_name!r} has unsupported type "
            f"{type(raw).__name__}; expected float or int."
        )
    return val


def _validate_obstable_float_col(
    obstable: Any,
    col_name: str,
    *,
    survey_name: str,
    required: bool = True,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float | None:
    """Validate a float-valued ``ObsTable`` column or survey default and return its max, or ``None``."""
    if col_name not in obstable:
        if required:
            raise CompatibilityError(
                f"Survey '{survey_name}' ObsTable is missing required column {col_name!r}."
            )
        return None
    try:
        raw = obstable[col_name]
    except (KeyError, TypeError, ValueError) as exc:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable failed to resolve {col_name!r}: {exc}"
        ) from exc

    if isinstance(raw, Mapping):
        return _validate_obstable_band_mapping(
            obstable, raw, col_name, survey_name, min_val, max_val, strict_min
        )
    if pd.api.types.is_scalar(raw):
        return _validate_obstable_scalar(raw, col_name, survey_name, required, min_val, max_val, strict_min)
    if len(obstable) == 0:
        return None

    try:
        raw_vals = raw if isinstance(raw, pd.Series) else obstable.get_value_per_row(col_name)
    except (KeyError, TypeError, ValueError) as exc:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable failed to resolve {col_name!r}: {exc}"
        ) from exc
    arr = coerce_float64_array(
        raw_vals, name=f"Survey '{survey_name}' ObsTable {col_name!r}", exc_type=CompatibilityError
    )
    if not bool(np.all(np.isfinite(arr))):
        raise CompatibilityError(f"Survey '{survey_name}' ObsTable {col_name!r} values must be finite.")
    if min_val is not None and bool(np.any(arr <= min_val if strict_min else arr < min_val)):
        op = ">" if strict_min else ">="
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable {col_name!r} values must be {op} {min_val}."
        )
    if max_val is not None and bool(np.any(arr > max_val)):
        raise CompatibilityError(f"Survey '{survey_name}' ObsTable {col_name!r} values must be <= {max_val}.")
    return float(np.max(arr))


class Stage:
    """Base class for all stateless pipeline stages executed by ``PipelineEmulator``.

    Subclasses declare their product dependencies, output columns, and parameter needs
    via class attributes (or fixed instance attributes set in ``__init__``) and must not
    mutate instance state during :meth:`run`.

    Attributes
    ----------
    scope : {'visit', 'scene', 'survey'}
        Execution cadence: ``'visit'``, ``'scene'``, or ``'survey'`` (``SceneStage`` only).
    on_demand : bool
        If True, execution defers until a downstream stage reads a product in ``writes``.
    requires_output_path : bool
        If True, :meth:`check_compatibility` rejects in-memory runs where ``output_path`` is
        ``None``. Subclasses overriding :meth:`check_compatibility` should call
        ``super().check_compatibility(...)``;
        :meth:`~emulynx.pipeline_emulator.PipelineEmulator.check_compatibility` also enforces
        this flag unconditionally.
    reads : tuple of str
        Workspace product names read during :meth:`run`.
    writes : tuple of (str or ProductSpec)
        Workspace products created or modified during :meth:`run`.
    provides_columns : mapping of str to tuple of str
        Core standard product columns populated by this stage kind (used by Rule 6).
    reads_columns : mapping of str to tuple of str
        Required input columns per tabular product validated at build time (Rule 6).
    columns : tuple of ColumnSpec
        Stage-added output columns or nested tables (validated for uniqueness by Rule 4).
    params : mapping of str to tuple of str
        Per-class exact ``'<node>.<param>'`` or wildcard ``'<node>.*'`` parameter patterns.
    group_invariant_params : mapping of str to tuple of str
        Per-class parameter patterns validated constant across each ``group_id`` at ingestion.
    """

    scope: StageScope = "visit"
    on_demand: bool = False
    requires_output_path: bool = False

    reads: tuple[str, ...] = ()
    writes: tuple[str | ProductSpec, ...] = ()
    provides_columns: Mapping[str, tuple[str, ...]] = {}
    reads_columns: Mapping[str, tuple[str, ...]] = {}
    columns: tuple[ColumnSpec, ...] = ()
    params: Mapping[str, tuple[str, ...]] = {}
    group_invariant_params: Mapping[str, tuple[str, ...]] = {}
    _batch_guarded_methods: ClassVar[tuple[str, ...]] = ("run",)

    def can_run_batch(self, ctx: BatchContext) -> bool:
        """Return True if this stage implements a batch-compatible ``run_batch`` for ``ctx``.

        Parameters
        ----------
        ctx : BatchContext
            Read-only batch execution context describing the active chunk and survey.

        Returns
        -------
        bool
            True if the most-derived ``run_batch`` definition on ``type(self)`` is a
            subclass of every guarded method owner in ``_batch_guarded_methods``.
        """
        _ = ctx
        cls = type(self)
        batch_owner = _method_owner(cls, "run_batch")
        if batch_owner is None or batch_owner is Stage:
            return False
        for method_name in cls._batch_guarded_methods:
            owner = _method_owner(cls, method_name)
            if owner is not None and not issubclass(batch_owner, owner):
                return False
        return True

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Execute this stage in batch across multiple one-component scenes and visits.

        Batched visit-lifetime tabular products carry ``("scene_id", "obs_idx")`` columns
        identifying each row's scene and visit in chunk chronological order (preserving
        within-visit row order). Random draws and collision-disambiguation keys must be
        scoped strictly per ``(scene_id, obs_idx)`` (never keyed by ``scene_id``). Batched
        execution does not expose ``defer_payload`` or ``add_nested_rows``; stages that emit
        nested rows or register deferred payloads for a scene must either decline batching in
        :meth:`can_run_batch` or route affected scenes to the per-scene loop via
        :meth:`~emulynx.batch.BatchWorkspace.mark_fallback` (for example, conditional nested
        tables such as ``band_updates`` on aging scenes).

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene, multi-visit batch workspace for the active chunk.

        Raises
        ------
        NotImplementedError
            Always raised unless overridden by a batch-capable subclass.
        """
        raise NotImplementedError(f"{self.__class__.__name__}.run_batch(batch) is not implemented.")

    def validate_batch(self, batch: BatchWorkspace) -> None:
        """Validate batched stateful-suffix assumptions inside a read-only stage scope.

        Invoked once per stage in the batched stateful suffix, in pipeline order, after all
        suffix stages finish executing :meth:`run_batch`. Executes with this stage's
        declared ``reads`` and empty ``writes`` so implementations may inspect their
        declared products and call :meth:`~emulynx.batch.BatchWorkspace.mark_fallback` for
        any scene requiring canonical per-scene loop re-execution from the post-stateless
        snapshot. Default implementation is a no-op.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded batch workspace in read-only validation scope for the active chunk.
        """
        _ = batch

    def resolve_columns(self, *, stamp_size: int) -> tuple[ColumnSpec, ...]:
        """Return concrete ``ColumnSpec`` declarations for this stage given ``stamp_size``.

        Parameters
        ----------
        stamp_size : int
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.

        Returns
        -------
        tuple of ColumnSpec
            Concrete output column declarations for this stage.
        """
        _ = stamp_size
        return tuple(self.columns)

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate that survey metadata and run context satisfy this stage's requirements.

        Subclasses overriding this method should call ``super().check_compatibility(...)``
        so :attr:`requires_output_path` is enforced on direct calls as well
        (:meth:`~emulynx.pipeline_emulator.PipelineEmulator.check_compatibility` enforces it
        unconditionally).

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.
        output_path : pathlib.Path, optional
            Output directory when writing files, or ``None`` for in-memory runs.
        group_cols : mapping of str to str, optional
            Resolved per-class ``group_cols`` mapping for the run.
        class_labels : sequence of str, optional
            Active class labels present in the run's simulation inputs.

        Raises
        ------
        CompatibilityError
            If :attr:`requires_output_path` is True and ``output_path`` is ``None``.
        """
        if self.requires_output_path and output_path is None:
            raise CompatibilityError(
                f"{type(self).__name__} requires output_path to be specified "
                "(in-memory runs are not supported)."
            )

    def required_interaction_radius(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
    ) -> float:
        """Return baseline interaction radius [arcsec] contributed by this stage.

        Used by :meth:`~emulynx.pipeline_emulator.PipelineEmulator.check_compatibility`
        to verify that the pipeline's :class:`SceneStage` covers the configured sum of
        footprint-merging and association radii across downstream stages.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.

        Returns
        -------
        float
            Non-negative baseline interaction radius contribution in arcseconds
            [arcsec] (``0.0`` by default).
        """
        _ = (survey_info, stamp_size)
        return 0.0

    def required_image_cutout_size(self, *, stamp_size: int) -> int:
        """Return minimum square image cutout width [px] required by this stage.

        Used by :class:`~emulynx.pipeline_emulator.PipelineEmulator` to determine
        :attr:`~emulynx.pipeline_emulator.PipelineEmulator.image_cutout_size` and
        :attr:`~emulynx.workspace.Workspace.image_cutout_size`. Returning ``0`` or
        any value ``<= stamp_size`` keeps ``image_cutout_size == stamp_size``.

        Parameters
        ----------
        stamp_size : int
            Square output stamp width in pixels [px] configured on ``PipelineEmulator``.

        Returns
        -------
        int
            Non-negative minimum square image cutout width in pixels [px]
            (``0`` by default).
        """
        _ = stamp_size
        return 0

    def run(self, work: Workspace) -> None:
        """Execute this stage against a per-scene ``Workspace``.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace mediating product reads/writes and keyed randomness.
        """
        raise NotImplementedError(f"{self.__class__.__name__}.run(work) must be implemented.")

    def finalize_region(
        self,
        payloads: Sequence[ResolvedPayload],
        *,
        stage_dir: Path | None,
        region: tuple[int, int],
    ) -> None:
        """Optional stateless hook invoked once per region with surviving deferred payloads.

        Distributed executors may retry region tasks despite ``pure=False``, so
        file-producing implementations should be idempotent or write atomically.

        Parameters
        ----------
        payloads : sequence of ResolvedPayload
            Surviving post-filtering deferred payloads registered by this stage.
        stage_dir : pathlib.Path or None
            Survey-scoped auxiliary directory, or ``None`` for in-memory runs.
        region : tuple of (int, int)
            ``(healpix_order, healpix_pixel)`` identifier of the completed region.
        """


class SceneStage(Stage):
    """Survey-level stage grouping active components into independent sky scenes.

    The base implementation assigns every component to its own singleton scene.

    Parameters
    ----------
    max_rows_per_region : int, default 100_000
        Soft target maximum number of active components per HEALPix sky region (> 0).
    margin : float, default 10.0
        Sky border margin [arcsec] used for whole-scene region evaluation (>= 0).
    max_order : int, default 10
        Maximum HEALPix order in ``[0, 10]`` allowed for HATS region alignment.
    """

    scope: StageScope = "survey"

    def __init__(
        self,
        *,
        max_rows_per_region: int = 100_000,
        margin: float = 10.0,
        max_order: int = DEFAULT_MAX_HATS_ORDER,
    ) -> None:
        self.max_rows_per_region: int = require_int(
            max_rows_per_region, name="max_rows_per_region", min_val=1, exc_type=ValueError
        )
        self.margin: float = require_float(margin, name="margin", min_val=0.0)
        self.max_order: int = require_int(
            max_order, name="max_order", min_val=0, max_val=MAX_HATS_ORDER, exc_type=ValueError
        )

    def check_interaction_radius(
        self,
        required_radius: float,
        *,
        survey_info: SurveyInfo,
        details: Sequence[tuple[str, float]] = (),
    ) -> None:
        """Validate that this scene grouper covers ``required_radius`` [arcsec].

        The base :class:`SceneStage` assigns singleton scenes (non-interacting
        components) and therefore performs no check; spatial scene groupers such as
        :class:`~emulynx.scenes.FriendsOfFriendsScenes` override this hook to
        enforce their configured linking radius.

        Parameters
        ----------
        required_radius : float
            Minimum required interaction radius in arcseconds [arcsec] (``>= 0.0``).
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        details : sequence of (str, float), optional
            Per-stage ``(stage_label, radius_arcsec)`` breakdown of positive
            contributions summed to form ``required_radius``.
        """
        _ = (required_radius, survey_info, details)

    def group(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.int64]:
        """Assign a 1D integer scene label to every active component.

        Parameters
        ----------
        ra, dec : numpy.ndarray of float64
            1D component sky coordinates [deg] of equal length ``N``.

        Returns
        -------
        numpy.ndarray of int64
            1D array of scene labels of length ``N`` (``0..N-1`` by default).
        """
        ra_arr = np.asarray(ra, dtype=np.float64)
        dec_arr = np.asarray(dec, dtype=np.float64)
        if ra_arr.ndim != 1 or dec_arr.ndim != 1:
            raise ValueError("SceneStage.group expects 1D ra and dec coordinate arrays.")
        if ra_arr.shape[0] != dec_arr.shape[0]:
            raise ValueError(
                f"SceneStage.group ra and dec lengths must match ({ra_arr.shape[0]} vs {dec_arr.shape[0]})."
            )
        return np.arange(ra_arr.shape[0], dtype=np.int64)

    def run(self, work: Workspace) -> None:
        """Raise ``WorkspaceAccessError`` because ``SceneStage`` runs via ``group(ra, dec)``."""
        _ = work
        raise WorkspaceAccessError("SceneStage runs once per survey via group(ra, dec), not via run(work).")


class PSFStage(Stage):
    """Minimal per-scene PSF stage leaving the framework-default Gaussian ``PSFModel`` intact."""

    scope: StageScope = "scene"
    writes: tuple[str | ProductSpec, ...] = ("psf",)

    def run(self, work: Workspace) -> None:
        """Leave the default ``GaussianPSFModel`` in ``work["psf"]`` unchanged."""
        _ = work


class StaticLightStage(Stage):
    """Minimal lazy per-scene static-light stage rendering no galaxy light."""

    scope: StageScope = "scene"
    on_demand: bool = True
    writes: tuple[str | ProductSpec, ...] = ("static_light",)

    def run(self, work: Workspace) -> None:
        """Write ``None`` to ``work["static_light"]``."""
        work["static_light"] = None


class CandidatesStage(Stage):
    """Minimal per-visit candidate-finding stage emitting an empty ``candidates`` table."""

    reads: tuple[str, ...] = ("components",)
    writes: tuple[str | ProductSpec, ...] = ("candidates",)
    provides_columns: Mapping[str, tuple[str, ...]] = {"candidates": STANDARD_CORE_COLUMNS["candidates"]}

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``candidates`` DataFrame."""
        work["candidates"] = empty_candidates_frame()


class DetectionStage(Stage):
    """Minimal per-visit detection stage emitting an empty ``detections`` table."""

    reads: tuple[str, ...] = ("components", "candidates")
    writes: tuple[str | ProductSpec, ...] = ("detections",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("scene_id", "obs_idx", "ra", "dec", "snr")
    }

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``detections`` DataFrame."""
        work["detections"] = empty_detections_frame()


class TemplatesStage(Stage):
    """Minimal lazy per-visit template stage writing ``work["template"] = None``."""

    on_demand: bool = True
    writes: tuple[str | ProductSpec, ...] = ("template",)

    def run(self, work: Workspace) -> None:
        """Write ``None`` to ``work["template"]``."""
        work["template"] = None


class ScienceAndDifferenceStage(Stage):
    """Minimal lazy per-visit science and difference image stage writing ``None`` images."""

    on_demand: bool = True
    reads: tuple[str, ...] = ("template",)
    writes: tuple[str | ProductSpec, ...] = (
        "science_image",
        "warped_template",
        "matched_template",
        "difference_image",
    )

    def run(self, work: Workspace) -> None:
        """Read ``work["template"]`` and write ``None`` to all four image products."""
        _ = work["template"]
        work["science_image"] = None
        work["warped_template"] = None
        work["matched_template"] = None
        work["difference_image"] = None


class MeasurementStage(Stage):
    """Minimal per-visit measurement stage leaving ``work["detections"]`` unchanged."""

    reads: tuple[str, ...] = ("components", "detections")
    writes: tuple[str | ProductSpec, ...] = ("detections",)
    provides_columns: Mapping[str, tuple[str, ...]] = {"detections": _DETECTION_FLOAT_COLUMNS}

    def run(self, work: Workspace) -> None:
        """Pass ``work["detections"]`` through without adding measurements."""
        work["detections"] = work["detections"]


class BaseVettingStage(Stage):
    """Minimal per-visit vetting base stage retaining all detections unchanged."""

    reads: tuple[str, ...] = ("detections",)
    writes: tuple[str | ProductSpec, ...] = ("detections",)

    def run(self, work: Workspace) -> None:
        """Keep all detections in ``work["detections"]`` unchanged."""
        work["detections"] = work["detections"]


class AssociationStage(Stage):
    """Minimal per-visit association stage assigning every detection to a new object."""

    reads: tuple[str, ...] = ("detections", "objects")
    writes: tuple[str | ProductSpec, ...] = ("detections", "objects")
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("local_object_id",),
        "objects": STANDARD_CORE_COLUMNS["objects"],
    }

    def run(self, work: Workspace) -> None:
        """Create one new catalog object per detection in ``work["detections"]``."""
        detections = work["detections"]
        objects = work["objects"]
        objects = empty_objects_frame() if objects is None else objects.reset_index(drop=True)

        if detections is None or len(detections) == 0:
            work["objects"] = objects
            return

        det_df = detections.reset_index(drop=True)
        n_det = len(det_df)
        next_oid = int(objects["local_object_id"].max()) + 1 if len(objects) > 0 else 0
        new_oids = np.arange(next_oid, next_oid + n_det, dtype=np.int64)
        det_df["local_object_id"] = pd.Series(new_oids, dtype=pd.Int64Dtype())

        mjd_val = float(work.visit.mjd) if work.visit is not None else float("nan")
        ra_vals, dec_vals = (
            det_df[col].to_numpy(dtype=np.float64)
            if col in det_df.columns
            else np.full(n_det, np.nan, dtype=np.float64)
            for col in ("ra", "dec")
        )
        ra_err_vals = det_df["ra_err"].to_numpy(dtype=np.float64) if "ra_err" in det_df.columns else None
        dec_err_vals = det_df["dec_err"].to_numpy(dtype=np.float64) if "dec_err" in det_df.columns else None
        new_objects = _build_new_objects_frame(
            scene_id=work.scene.scene_id,
            new_oids=new_oids,
            ra=ra_vals,
            dec=dec_vals,
            ra_err=ra_err_vals,
            dec_err=dec_err_vals,
            visit_mjd=mjd_val,
        )
        work["detections"] = det_df
        work["objects"] = new_objects if len(objects) == 0 else _safe_concat_frames([objects, new_objects])


def _merge_mjd_bounds(first_a: float, last_a: float, first_b: float, last_b: float) -> tuple[float, float]:
    """Combine two ``(first_mjd, last_mjd)`` pairs with ``NaN`` propagation."""
    first = (
        float("nan")
        if (math.isnan(first_a) or math.isnan(first_b))
        else (first_a if first_a <= first_b else first_b)
    )
    last = (
        float("nan")
        if (math.isnan(last_a) or math.isnan(last_b))
        else (last_a if last_a >= last_b else last_b)
    )
    return first, last


def _prepare_object_update_arrays(
    objects: pd.DataFrame,
) -> tuple[pd.DataFrame, NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Copy/normalize ``objects`` and validate summary arrays without mutating the live input."""
    obj_df = (
        objects.copy(deep=False) if has_default_range_index(objects.index) else objects.reset_index(drop=True)
    )
    obj_ids = series_to_int64(obj_df["local_object_id"], name="objects.local_object_id")
    n_obj = len(obj_df)
    for coord_col in ("ra", "dec", "ra_err", "dec_err"):
        if coord_col not in obj_df.columns:
            obj_df[coord_col] = np.full(n_obj, np.nan, dtype=np.float64)

    n_det_arr = np.zeros(n_obj, dtype=np.int64)
    if "n_detections" in obj_df.columns:
        nd_ser = obj_df["n_detections"]
        if pd.api.types.is_bool_dtype(nd_ser.dtype):
            raise ValueError("objects.n_detections must be integer-valued, not bool.")
        if isinstance(nd_ser.dtype, np.dtype) and nd_ser.dtype.kind in ("i", "u"):
            n_det_arr = series_to_int64(nd_ser, name="objects.n_detections").copy()
        else:
            nd_valid = nd_ser.notna().to_numpy(dtype=np.bool_)
            if bool(nd_valid.any()):
                n_det_arr[nd_valid] = series_to_int64(
                    nd_ser if bool(nd_valid.all()) else nd_ser.loc[nd_valid],
                    name="objects.n_detections",
                )
    first_arr = (
        obj_df["first_mjd"].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        if "first_mjd" in obj_df.columns
        else np.full(n_obj, np.nan, dtype=np.float64)
    )
    last_arr = (
        obj_df["last_mjd"].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        if "last_mjd" in obj_df.columns
        else np.full(n_obj, np.nan, dtype=np.float64)
    )
    return obj_df, obj_ids, n_det_arr, first_arr, last_arr


def _extract_valid_detection_oids_and_mjds(
    detections: pd.DataFrame, visit_mjd: float
) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
    """Extract non-null ``(local_object_id, mjd)`` arrays from visit detections without precision loss."""
    cur_oids, valid_mask = _extract_nonnull_int64(
        detections["local_object_id"], name="detections.local_object_id"
    )
    if cur_oids.size == 0:
        return None
    if "mjd" in detections.columns:
        mjd_ser = detections["mjd"]
        cur_mjds = coerce_float64_array(
            mjd_ser if valid_mask is None else mjd_ser.loc[valid_mask], name="detections.mjd"
        )
    else:
        cur_mjds = np.full(cur_oids.size, visit_mjd, dtype=np.float64)
    return cur_oids, cur_mjds


class ObjectUpdateStage(Stage):
    """Minimal per-visit object-update stage refreshing counts and time bounds only."""

    reads: tuple[str, ...] = ("detections", "objects", "history")
    writes: tuple[str | ProductSpec, ...] = ("objects",)
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("local_object_id",),
        "objects": ("local_object_id",),
    }
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "objects": ("ra", "dec", "ra_err", "dec_err", "n_detections", "first_mjd", "last_mjd")
    }

    def run(self, work: Workspace) -> None:
        """Update ``n_detections``, ``first_mjd``, and ``last_mjd`` while keeping first position."""
        objects = work["objects"]
        detections = work["detections"]
        if (
            objects is None
            or len(objects) == 0
            or detections is None
            or len(detections) == 0
            or "local_object_id" not in detections.columns
        ):
            work["objects"] = objects
            return

        visit_mjd = float(work.visit.mjd) if work.visit is not None else float("nan")
        extracted = _extract_valid_detection_oids_and_mjds(detections, visit_mjd)
        if extracted is None:
            work["objects"] = objects
            return
        cur_oids, cur_mjds = extracted

        history = work["history"]
        hist_summary = history.detection_object_summary() if history.n_detections > 0 else {}
        obj_df, obj_ids, n_det_arr, first_arr, last_arr = _prepare_object_update_arrays(objects)

        if len(obj_df) == 1 and cur_oids.size == 1:
            oid0 = int(cur_oids[0])
            if oid0 == int(obj_ids[0]):
                m0 = float(cur_mjds[0])
                prev = hist_summary.get(oid0)
                if prev is None:
                    n_det_arr[0], first_arr[0], last_arr[0] = 1, m0, m0
                else:
                    n_det_arr[0] = prev[0] + 1
                    first_arr[0], last_arr[0] = _merge_mjd_bounds(prev[1], prev[2], m0, m0)
        else:
            order = np.argsort(cur_oids, kind="mergesort")
            s_oids, s_mjds = cur_oids[order], cur_mjds[order]
            uniq_oids, starts, counts = np.unique(s_oids, return_index=True, return_counts=True)
            cur_first = np.minimum.reduceat(s_mjds, starts)
            cur_last = np.maximum.reduceat(s_mjds, starts)
            obj_idx = pd.Index(obj_ids)
            if not obj_idx.is_unique:
                keep_obj = ~obj_idx.duplicated(keep="last")
                pos_raw = obj_idx[keep_obj].get_indexer(uniq_oids)
                pos = np.where(pos_raw >= 0, np.flatnonzero(keep_obj)[np.maximum(pos_raw, 0)], -1)
            else:
                pos = obj_idx.get_indexer(uniq_oids)
            for u_i in np.flatnonzero(pos >= 0).tolist():
                m_pos = int(pos[u_i])
                oid_val = int(uniq_oids[u_i])
                c_cnt, c_first, c_last = int(counts[u_i]), float(cur_first[u_i]), float(cur_last[u_i])
                prev = hist_summary.get(oid_val)
                if prev is None:
                    n_det_arr[m_pos], first_arr[m_pos], last_arr[m_pos] = c_cnt, c_first, c_last
                else:
                    n_det_arr[m_pos] = prev[0] + c_cnt
                    first_arr[m_pos], last_arr[m_pos] = _merge_mjd_bounds(prev[1], prev[2], c_first, c_last)

        obj_df["n_detections"] = n_det_arr
        obj_df["first_mjd"] = first_arr
        obj_df["last_mjd"] = last_arr
        work["objects"] = obj_df


class ForcedSelectionStage(Stage):
    """Minimal per-visit forced-selection stage selecting no objects."""

    reads: tuple[str, ...] = ("objects", "history")
    writes: tuple[str | ProductSpec, ...] = ("forced_targets",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "forced_targets": STANDARD_CORE_COLUMNS["forced_targets"]
    }

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``forced_targets`` DataFrame."""
        work["forced_targets"] = empty_forced_targets_frame()


class ForcedPhotometryStage(Stage):
    """Minimal per-visit forced-photometry stage emitting an empty ``forced`` table."""

    reads: tuple[str, ...] = ("components", "forced_targets")
    writes: tuple[str | ProductSpec, ...] = ("forced",)
    provides_columns: Mapping[str, tuple[str, ...]] = {"forced": STANDARD_CORE_COLUMNS["forced"]}

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``forced`` DataFrame."""
        work["forced"] = empty_forced_frame()
