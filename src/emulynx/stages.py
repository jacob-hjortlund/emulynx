"""Base stage contract, survey-level ``SceneStage``, and minimal base classes for all stage kinds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from ._validation import coerce_float64_array, require_float, require_int, series_to_int64
from .exceptions import CompatibilityError, WorkspaceAccessError
from .hats_io import DEFAULT_MAX_HATS_ORDER, MAX_HATS_ORDER
from .workspace import (
    ColumnSpec,
    ProductSpec,
    ResolvedPayload,
    Workspace,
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


def _validate_obstable_band_mapping(
    obstable: Any,
    raw_entry: Mapping[Any, Any],
    *,
    survey_name: str,
    col_name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> list[float]:
    """Validate active (or all on 0-row tables) entries of a per-band ``ObsTable`` dict."""
    if not isinstance(raw_entry, dict):
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable per-band {col_name!r} must be a dict, "
            f"got {type(raw_entry).__name__}."
        )
    if len(obstable) == 0:
        return [
            require_float(
                val,
                name=f"Survey '{survey_name}' survey_values[{col_name!r}][{band!r}]",
                min_val=min_val,
                max_val=max_val,
                strict_min=strict_min,
                exc_type=CompatibilityError,
            )
            for band, val in raw_entry.items()
        ]
    if "filter" not in obstable:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable is missing 'filter' column required to resolve "
            f"per-band {col_name!r}."
        )
    active_filters = list(getattr(obstable, "filters", ()))
    if not active_filters:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable has no active filters to resolve per-band {col_name!r}."
        )
    validated: list[float] = []
    for band in active_filters:
        if band not in raw_entry:
            raise CompatibilityError(
                f"Survey '{survey_name}' ObsTable {col_name!r} mapping is missing filter {band!r}."
            )
        validated.append(
            require_float(
                raw_entry[band],
                name=f"Survey '{survey_name}' survey_values[{col_name!r}][{band!r}]",
                min_val=min_val,
                max_val=max_val,
                strict_min=strict_min,
                exc_type=CompatibilityError,
            )
        )
    return validated


def _validate_obstable_pixel_scale(
    obstable: Any,
    *,
    survey_name: str,
    stage_name: str,
) -> float | None:
    """Validate ``ObsTable['pixel_scale']`` and return max active scale [arcsec/px], or ``None``."""
    if "pixel_scale" not in obstable:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable is missing required 'pixel_scale' [arcsec/px] "
            f"needed by {stage_name}."
        )
    raw_entry = obstable["pixel_scale"]
    if isinstance(raw_entry, pd.Series):
        if len(obstable) == 0:
            return None
        ps_arr = coerce_float64_array(
            raw_entry,
            name=f"Survey '{survey_name}' ObsTable 'pixel_scale'",
            exc_type=CompatibilityError,
        )
        if not (bool(np.all(np.isfinite(ps_arr))) and bool(np.all(ps_arr > 0.0))):
            raise CompatibilityError(
                f"Survey '{survey_name}' ObsTable 'pixel_scale' values must be finite "
                "and strictly positive [arcsec/px]."
            )
        return float(np.max(ps_arr))
    if raw_entry is None:
        if len(obstable) == 0:
            return None
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable 'pixel_scale' default cannot be None for populated tables."
        )
    if isinstance(raw_entry, Mapping):
        vals = _validate_obstable_band_mapping(
            obstable,
            raw_entry,
            survey_name=survey_name,
            col_name="pixel_scale",
            min_val=0.0,
            strict_min=True,
        )
        return max(vals) if vals else None
    val = require_float(
        raw_entry,
        name=f"Survey '{survey_name}' survey_values['pixel_scale']",
        min_val=0.0,
        strict_min=True,
        exc_type=CompatibilityError,
    )
    if not isinstance(raw_entry, float | int | np.float64 | np.int64):
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable scalar 'pixel_scale' has unsupported type "
            f"{type(raw_entry).__name__}; expected float or int."
        )
    return val


def _validate_obstable_pointing(
    obstable: Any,
    *,
    survey_name: str,
    check_dec_bounds: bool = False,
) -> None:
    """Validate required pointing columns ``ra``/``dec`` and optional ``rotation``."""
    n_obs = len(obstable)
    cols: tuple[tuple[str, bool, tuple[float, float] | None], ...] = (
        ("ra", True, None),
        ("dec", True, (-90.0, 90.0) if check_dec_bounds else None),
        ("rotation", False, None),
    )
    for col_name, required, bounds in cols:
        if col_name not in obstable:
            if required:
                raise CompatibilityError(
                    f"Survey '{survey_name}' ObsTable is missing required pointing column {col_name!r}."
                )
            continue
        if n_obs == 0:
            continue
        try:
            raw_entry = obstable[col_name]
        except (KeyError, TypeError, ValueError) as exc:
            raise CompatibilityError(
                f"Survey '{survey_name}' ObsTable failed to resolve {col_name!r}: {exc}"
            ) from exc
        if isinstance(raw_entry, Mapping):
            _validate_obstable_band_mapping(
                obstable,
                raw_entry,
                survey_name=survey_name,
                col_name=col_name,
                min_val=None if bounds is None else bounds[0],
                max_val=None if bounds is None else bounds[1],
            )
            continue
        try:
            raw_vals = raw_entry if isinstance(raw_entry, pd.Series) else obstable.get_value_per_row(col_name)
        except (KeyError, TypeError, ValueError) as exc:
            raise CompatibilityError(
                f"Survey '{survey_name}' ObsTable failed to resolve {col_name!r}: {exc}"
            ) from exc
        vals = coerce_float64_array(
            raw_vals,
            name=f"Survey '{survey_name}' ObsTable {col_name!r}",
            exc_type=CompatibilityError,
        )
        if not bool(np.all(np.isfinite(vals))):
            raise CompatibilityError(f"Survey '{survey_name}' ObsTable {col_name!r} values must be finite.")
        if bounds is not None and (bool(np.any(vals < bounds[0])) or bool(np.any(vals > bounds[1]))):
            raise CompatibilityError(
                f"Survey '{survey_name}' ObsTable {col_name!r} values must lie in [{bounds[0]}, {bounds[1]}]."
            )


class Stage:
    """Base class for all stateless pipeline stages executed by ``PipelineEmulator``.

    Subclasses declare their product dependencies, output columns, and parameter needs
    via class attributes (or fixed instance attributes set in ``__init__``) and must not
    mutate instance state during :meth:`run`.

    Attributes
    ----------
    scope : {'visit', 'scene', 'survey'}
        Execution cadence: ``'visit'`` runs per scene and visit in chronological order,
        ``'scene'`` runs once per scene, and ``'survey'`` is reserved for ``SceneStage``.
    on_demand : bool
        If True, execution is deferred until a downstream stage reads a product in
        ``writes`` from the workspace.
    reads : tuple of str
        Workspace product names read during :meth:`run`.
    writes : tuple of (str or ProductSpec)
        Workspace products created or modified during :meth:`run`. Non-standard custom
        products must use :class:`emulynx.workspace.ProductSpec` to declare lifetime.
    provides_columns : mapping of str to tuple of str
        Core standard product columns populated by this stage kind (used by Rule 6).
    reads_columns : mapping of str to tuple of str
        Required input columns per tabular product validated at build time (Rule 6).
    columns : tuple of ColumnSpec
        Stage-added output columns or nested tables (validated for uniqueness by Rule 4).
    params : mapping of str to tuple of str
        Per-class exact ``'<node>.<param>'`` or wildcard ``'<node>.*'`` parameter patterns
        projected into ``work["components"].params``.
    group_invariant_params : mapping of str to tuple of str
        Per-class parameter patterns validated constant across each ``group_id`` at ingestion.
    """

    scope: StageScope = "visit"
    on_demand: bool = False

    reads: tuple[str, ...] = ()
    writes: tuple[str | ProductSpec, ...] = ()
    provides_columns: Mapping[str, tuple[str, ...]] = {}
    reads_columns: Mapping[str, tuple[str, ...]] = {}
    columns: tuple[ColumnSpec, ...] = ()
    params: Mapping[str, tuple[str, ...]] = {}
    group_invariant_params: Mapping[str, tuple[str, ...]] = {}

    def resolve_columns(self, *, stamp_size: int) -> tuple[ColumnSpec, ...]:
        """Return concrete ``ColumnSpec`` declarations for this stage given ``stamp_size``.

        Stateless stages whose column dtypes depend on the emulator's ``stamp_size``
        (such as fixed-length Arrow list postage-stamp columns) override this pure
        method without mutating ``self``.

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

        Subclasses override this method and raise
        :class:`emulynx.exceptions.CompatibilityError` (a ``ValueError`` subclass) with an
        actionable message if any requirement is not met.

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
        """

    def run(self, work: Workspace) -> None:
        """Execute this stage against a per-scene ``Workspace``.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace mediating product reads/writes and keyed randomness.

        Raises
        ------
        NotImplementedError
            Raised on the base ``Stage`` class when not overridden by a subclass.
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

        Parameters
        ----------
        payloads : sequence of ResolvedPayload
            Surviving post-filtering deferred payloads registered by this stage, sorted
            deterministically by ``(object_id, obs_idx, registration_seq)``.
        stage_dir : pathlib.Path or None
            Survey-scoped auxiliary directory outside the catalog output directory, or
            ``None`` when returning in-memory frames.
        region : tuple of (int, int)
            ``(healpix_order, healpix_pixel)`` identifier of the completed region.
        """


class SceneStage(Stage):
    """Survey-level stage grouping active components into independent sky scenes.

    The base implementation assigns every component to its own singleton scene (no
    blending between components).

    Parameters
    ----------
    max_rows_per_region : int, default 100_000
        Soft target maximum number of active components per HEALPix sky region.
        Must be a strictly positive integer.
    margin : float, default 10.0
        Sky border margin in arcseconds [arcsec] used for whole-scene region evaluation.
        Must be finite and non-negative.
    max_order : int, default 10
        Maximum HEALPix order in ``[0, 10]`` allowed for HATS region alignment.

    Raises
    ------
    ValueError
        If ``max_rows_per_region`` is not a positive integer (booleans rejected),
        ``margin`` is non-finite, negative, or a boolean, or ``max_order`` is not
        an integer in ``[0, MAX_HATS_ORDER]``.
    """

    scope: StageScope = "survey"
    on_demand: bool = False
    reads: tuple[str, ...] = ()
    writes: tuple[str | ProductSpec, ...] = ()

    def __init__(
        self,
        *,
        max_rows_per_region: int = 100_000,
        margin: float = 10.0,
        max_order: int = DEFAULT_MAX_HATS_ORDER,
    ) -> None:
        self.max_rows_per_region: int = require_int(
            max_rows_per_region, name="max_rows_per_region", min_val=1, type_exc=ValueError
        )
        self.margin: float = require_float(margin, name="margin", min_val=0.0)
        self.max_order: int = require_int(
            max_order, name="max_order", min_val=0, max_val=MAX_HATS_ORDER, type_exc=ValueError
        )

    def group(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.int64]:
        """Assign a 1D integer scene label to every active component.

        Parameters
        ----------
        ra, dec : numpy.ndarray of float64
            1D component sky coordinates in degrees [deg] of equal length ``N``.

        Returns
        -------
        numpy.ndarray of int64
            1D array of scene labels of length ``N``. The base class places each
            component in its own scene (``0..N-1``).

        Raises
        ------
        ValueError
            If ``ra`` or ``dec`` is not 1D or their lengths do not match.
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
        """Raise ``WorkspaceAccessError`` because ``SceneStage`` runs at survey scope.

        Parameters
        ----------
        work : Workspace
            Unused workspace argument.

        Raises
        ------
        WorkspaceAccessError
            Always raised if invoked directly.
        """
        _ = work
        raise WorkspaceAccessError("SceneStage runs once per survey via group(ra, dec), not via run(work).")


class PSFStage(Stage):
    """Minimal per-scene PSF stage leaving the framework-default Gaussian ``PSFModel`` intact."""

    scope: StageScope = "scene"
    on_demand: bool = False
    reads: tuple[str, ...] = ()
    writes: tuple[str | ProductSpec, ...] = ("psf",)

    def run(self, work: Workspace) -> None:
        """Leave the default ``GaussianPSFModel`` in ``work["psf"]`` unchanged.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        _ = work


class StaticLightStage(Stage):
    """Minimal lazy per-scene static-light stage rendering no galaxy light."""

    scope: StageScope = "scene"
    on_demand: bool = True
    reads: tuple[str, ...] = ()
    writes: tuple[str | ProductSpec, ...] = ("static_light",)

    def run(self, work: Workspace) -> None:
        """Write ``None`` to ``work["static_light"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["static_light"] = None


class CandidatesStage(Stage):
    """Minimal per-visit candidate-finding stage emitting an empty ``candidates`` table."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("components",)
    writes: tuple[str | ProductSpec, ...] = ("candidates",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "candidates": (
            "scene_id",
            "obs_idx",
            "ra",
            "dec",
            "snr_perfect",
            "_draw_cell_i",
            "_draw_cell_j",
            "_draw_slot",
        )
    }

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``candidates`` DataFrame.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["candidates"] = empty_candidates_frame()


class DetectionStage(Stage):
    """Minimal per-visit detection stage emitting an empty ``detections`` table."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("components", "candidates")
    writes: tuple[str | ProductSpec, ...] = ("detections",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("scene_id", "obs_idx", "ra", "dec", "snr")
    }

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``detections`` DataFrame.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["detections"] = empty_detections_frame()


class TemplatesStage(Stage):
    """Minimal lazy per-visit template stage writing ``work["template"] = None``."""

    scope: StageScope = "visit"
    on_demand: bool = True
    reads: tuple[str, ...] = ()
    writes: tuple[str | ProductSpec, ...] = ("template",)

    def run(self, work: Workspace) -> None:
        """Write ``None`` to ``work["template"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["template"] = None


class ScienceAndDifferenceStage(Stage):
    """Minimal lazy per-visit science and difference image stage writing ``None`` images."""

    scope: StageScope = "visit"
    on_demand: bool = True
    reads: tuple[str, ...] = ("template",)
    writes: tuple[str | ProductSpec, ...] = ("science_image", "warped_template", "difference_image")

    def run(self, work: Workspace) -> None:
        """Read ``work["template"]`` and write ``None`` to all three image products.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        _ = work["template"]
        work["science_image"] = None
        work["warped_template"] = None
        work["difference_image"] = None


class MeasurementStage(Stage):
    """Minimal per-visit measurement stage leaving ``work["detections"]`` unchanged."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("components", "detections")
    writes: tuple[str | ProductSpec, ...] = ("detections",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": (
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
    }

    def run(self, work: Workspace) -> None:
        """Pass ``work["detections"]`` through without adding measurements.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["detections"] = work["detections"]


class BaseVettingStage(Stage):
    """Minimal per-visit vetting base stage retaining all detections unchanged."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("detections",)
    writes: tuple[str | ProductSpec, ...] = ("detections",)

    def run(self, work: Workspace) -> None:
        """Keep all detections in ``work["detections"]`` unchanged.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["detections"] = work["detections"]


class AssociationStage(Stage):
    """Minimal per-visit association stage assigning every detection to a new object."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("detections", "objects")
    writes: tuple[str | ProductSpec, ...] = ("detections", "objects")
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("local_object_id",),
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
    }

    def run(self, work: Workspace) -> None:
        """Create one new catalog object per detection in ``work["detections"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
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

        visit = work.visit
        mjd_val = float(visit.mjd) if visit is not None else float("nan")
        ra_vals, dec_vals, ra_err_vals, dec_err_vals = (
            det_df[col].to_numpy(dtype=np.float64)
            if col in det_df.columns
            else np.full(n_det, np.nan, dtype=np.float64)
            for col in ("ra", "dec", "ra_err", "dec_err")
        )
        new_objects = pd.DataFrame(
            {
                "scene_id": np.full(n_det, work.scene.scene_id, dtype=np.int64),
                "local_object_id": new_oids,
                "ra": ra_vals,
                "dec": dec_vals,
                "ra_err": ra_err_vals,
                "dec_err": dec_err_vals,
                "n_detections": np.ones(n_det, dtype=np.int64),
                "first_mjd": np.full(n_det, mjd_val, dtype=np.float64),
                "last_mjd": np.full(n_det, mjd_val, dtype=np.float64),
            }
        )
        updated_objects = new_objects if len(objects) == 0 else _safe_concat_frames([objects, new_objects])
        work["detections"] = det_df
        work["objects"] = updated_objects


class ObjectUpdateStage(Stage):
    """Minimal per-visit object-update stage refreshing counts and time bounds only."""

    scope: StageScope = "visit"
    on_demand: bool = False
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
        """Update ``n_detections``, ``first_mjd``, and ``last_mjd`` while keeping first position.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        objects = work["objects"]
        detections = work["detections"]
        if objects is None or len(objects) == 0 or detections is None or len(detections) == 0:
            work["objects"] = objects
            return

        det_df = detections.reset_index(drop=True)
        if "local_object_id" not in det_df.columns:
            work["objects"] = objects
            return

        valid_mask = det_df["local_object_id"].notna()
        if not bool(valid_mask.any()):
            work["objects"] = objects
            return

        obj_df = objects.reset_index(drop=True)
        visit_mjd = float(work.visit.mjd) if work.visit is not None else float("nan")
        hist_det = work["history"].detections

        cur_oids = series_to_int64(
            det_df.loc[valid_mask, "local_object_id"], name="detections.local_object_id"
        )
        cur_mjds = (
            det_df.loc[valid_mask, "mjd"].to_numpy(dtype=np.float64)
            if "mjd" in det_df.columns
            else np.full(cur_oids.size, visit_mjd, dtype=np.float64)
        )

        # Combine historical detections with current visit detections per touched object
        touched_oids = set(cur_oids.tolist())
        oid_mjds: dict[int, list[float]] = {oid: [] for oid in touched_oids}
        if len(hist_det) > 0 and "local_object_id" in hist_det.columns and "mjd" in hist_det.columns:
            hist_valid = hist_det["local_object_id"].notna()
            if bool(hist_valid.any()):
                h_oids = series_to_int64(
                    hist_det.loc[hist_valid, "local_object_id"], name="history.detections.local_object_id"
                ).tolist()
                h_mjds = hist_det.loc[hist_valid, "mjd"].to_numpy(dtype=np.float64).tolist()
                for oid, mjd in zip(h_oids, h_mjds, strict=True):
                    if oid in oid_mjds:
                        oid_mjds[oid].append(float(mjd))

        for oid, mjd in zip(cur_oids.tolist(), cur_mjds.tolist(), strict=True):
            oid_mjds[oid].append(float(mjd))

        oid_to_row = {
            int(oid): pos
            for pos, oid in enumerate(
                series_to_int64(obj_df["local_object_id"], name="objects.local_object_id")
            )
        }
        n_obj = len(obj_df)
        for coord_col in ("ra", "dec", "ra_err", "dec_err"):
            if coord_col not in obj_df.columns:
                obj_df[coord_col] = np.full(n_obj, np.nan, dtype=np.float64)

        n_det_arr = (
            obj_df["n_detections"].to_numpy(dtype=np.int64, na_value=0, copy=True)
            if "n_detections" in obj_df.columns
            else np.zeros(n_obj, dtype=np.int64)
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

        for oid, mjds in oid_mjds.items():
            row_pos = oid_to_row.get(oid)
            if row_pos is None or not mjds:
                continue
            n_det_arr[row_pos] = len(mjds)
            first_arr[row_pos] = min(mjds)
            last_arr[row_pos] = max(mjds)

        obj_df["n_detections"] = n_det_arr
        obj_df["first_mjd"] = first_arr
        obj_df["last_mjd"] = last_arr
        work["objects"] = obj_df


class ForcedSelectionStage(Stage):
    """Minimal per-visit forced-selection stage selecting no objects."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("objects", "history")
    writes: tuple[str | ProductSpec, ...] = ("forced_targets",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "forced_targets": ("scene_id", "obs_idx", "local_object_id", "obj_ra", "obj_dec")
    }

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``forced_targets`` DataFrame.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["forced_targets"] = empty_forced_targets_frame()


class ForcedPhotometryStage(Stage):
    """Minimal per-visit forced-photometry stage emitting an empty ``forced`` table."""

    scope: StageScope = "visit"
    on_demand: bool = False
    reads: tuple[str, ...] = ("components", "forced_targets")
    writes: tuple[str | ProductSpec, ...] = ("forced",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "forced": (
            "scene_id",
            "obs_idx",
            "local_object_id",
            "obj_ra",
            "obj_dec",
            "forced_flux",
            "forced_fluxerr",
        )
    }

    def run(self, work: Workspace) -> None:
        """Write an empty canonical ``forced`` DataFrame.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace.
        """
        work["forced"] = empty_forced_frame()
