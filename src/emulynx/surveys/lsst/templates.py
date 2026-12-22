"""LSST coadd template selection stage with quality cuts and extinction lookup."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from ..._validation import require_float, require_int, require_nonempty_str
from ...exceptions import CompatibilityError
from ...images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from ...images.templates import (
    _COADD_CACHE_PRODUCT,
    _EMPTY_INT64,
    CoaddTemplates,
    Template,
    _SceneTemplateCache,
)
from ...sampler import _read_obstable_floats
from ...stages import _unique_obstable_filters, _validate_obstable_float_col
from ...workspace import VisitContext, Workspace

__all__ = ["LSST_DEFAULT_EXT_COEFF", "Templates"]

LSST_DEFAULT_EXT_COEFF: dict[str, float] = {
    "u": 0.458,
    "g": 0.208,
    "r": 0.122,
    "i": 0.074,
    "z": 0.057,
    "y": 0.095,
}
"""Default clear-sky atmospheric extinction magnitudes ``|k_b|`` [mag / airmass] for LSST ``ugrizy``."""

_FOOTPRINT_TO_FWHM_SQ: float = 2.0 * math.log(2.0) / math.pi
_EMPTY_FLOAT64: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_FLOAT64.flags.writeable = False
_SelectionParams = tuple[float, float, float, int, dict[str, float] | float | None]
_TemplateKey = tuple[int, float, int]


@dataclass(slots=True)
class _ReleaseCacheEntry:
    """Mutable active-release selection and template cache entry for one band."""

    release_num: int
    eff_cutoff: float
    n_det: int
    selected: NDArray[np.int64]
    params: _SelectionParams
    tmpl_key: _TemplateKey | None = None
    cached_tmpl: Template | None = None


def _select_sharpest(
    obs_idx: NDArray[np.int64], seeing: NDArray[np.float64], limit: int
) -> NDArray[np.int64]:
    """Return up to ``limit`` sharpest visits ordered ascending by ``(seeing, obs_idx)``."""
    if obs_idx.size <= 1:
        return obs_idx
    order = np.lexsort((obs_idx, seeing))
    selected = np.asarray(obs_idx[order[:limit]], dtype=np.int64)
    selected.flags.writeable = False
    return selected


def _normalize_ext_coeff(
    ext_coeff: Mapping[str, float] | float | None,
) -> dict[str, float] | float | None:
    """Validate and normalize ``ext_coeff`` into ``None``, ``float``, or plain ``dict[str, float]``."""
    if ext_coeff is None:
        return None
    if isinstance(ext_coeff, Mapping):
        return {
            require_nonempty_str(k, name="ext_coeff key"): abs(require_float(v, name=f"ext_coeff[{k!r}]"))
            for k, v in ext_coeff.items()
        }
    return abs(require_float(ext_coeff, name="ext_coeff"))


class Templates(CoaddTemplates):
    """LSST DRP coadd template stage with seeing, transparency, and release-schedule selection.

    Subclasses :class:`~emulynx.images.CoaddTemplates` with LSSTCam DRP defaults for
    seeing and effective-time zeropoint-scale quality cuts, annual data-release
    cadence selection, and per-axis detector-cell astrometric error. Transparency
    evaluation follows a strict four-tier precedence:

    0. Direct ``effTimeZeroPointScale`` column in ``ObsTable`` (bypasses ``airmass``
       and ``ext_coeff``).
    1. Explicit ``ext_coeff`` constructor scalar or per-band mapping (takes ``abs(k)``;
       an explicit mapping must cover every survey band with no partial fallback).
    2. ``ObsTable`` ``ext_coeff`` (scalar, per-band mapping, or per-row Series; takes
       ``abs(k)`` for OpSim compatibility).
    3. :data:`LSST_DEFAULT_EXT_COEFF` fallback for standard LSST ``ugrizy`` bands.

    Parameters
    ----------
    min_visits : int, default 1
        Minimum number of selected visits required to emit a template; fewer writes
        ``None``. Must be a non-boolean integer ``>= 1``.
    max_seeing : float, default 1.4
        Maximum allowed equal-area Gaussian seeing FWHM [arcsec]; strictly positive
        and finite. Note that ``OpSimObsTable`` populates ``"psf_footprint"`` from
        ``"seeing"`` and therefore uses the ``psf_footprint`` conversion branch.
    min_eff_time_zp_scale : float, default 0.75
        Minimum allowed ``effTimeZeroPointScale`` [dimensionless]; finite and ``>= 0.0``.
    release_interval : float, default 365.25
        Interval between annual DRP data releases [days]; strictly positive and finite.
    release_lag : float, default 365.25
        Publication lag after each data release cutoff [days]; finite and ``>= 0.0``.
    survey_start : float or None, optional
        Explicit survey-start MJD [days] anchoring the release calendar, or ``None``
        to derive from ``ObsTable.time_bounds()[0]``. Must be finite when provided.
    quantile_max : float, default 0.33
        Upper seeing quantile retained in active DRP releases [dimensionless]; finite
        and in ``(0.0, 1.0]``.
    n_visits_min : int, default 12
        Minimum sharpest-visit target count retained per active DRP release; must be
        a non-boolean integer ``>= 1``.
    pre_release_max_visits : int, default 12
        Maximum number of sharpest earlier visits retained prior to DR1; must be a
        non-boolean integer ``>= 1``.
    ext_coeff : mapping of str to float, float, or None, optional
        Optional extinction coefficient override ``k`` [mag / airmass] (positive or
        negative; stored as ``abs(k)``). Mappings are copied into a plain ``dict``.
    astrometric_error : float, default 0.010
        Per-axis RMS astrometric error [arcsec] drawn per visit and detector cell;
        finite and ``>= 0.0``.
    cell_size_px : int, default 4000
        Square boresight-centered detector-cell width [pixels]; must be a non-boolean
        integer ``>= 1``.

    Raises
    ------
    TypeError
        If any integer argument is boolean or non-integer.
    ValueError
        If any numeric argument is boolean, non-finite, or out of bounds, or if an
        ``ext_coeff`` mapping contains an empty/non-string key or invalid value.
    """

    def __init__(
        self,
        *,
        min_visits: int = 1,
        max_seeing: float = 1.4,
        min_eff_time_zp_scale: float = 0.75,
        release_interval: float = 365.25,
        release_lag: float = 365.25,
        survey_start: float | None = None,
        quantile_max: float = 0.33,
        n_visits_min: int = 12,
        pre_release_max_visits: int = 12,
        ext_coeff: Mapping[str, float] | float | None = None,
        astrometric_error: float = DEFAULT_ASTROMETRIC_ERROR_ARCSEC,
        cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
    ) -> None:
        super().__init__(
            min_visits=min_visits,
            astrometric_error=astrometric_error,
            cell_size_px=cell_size_px,
        )
        self.max_seeing: float = require_float(max_seeing, name="max_seeing", min_val=0.0, strict_min=True)
        self.min_eff_time_zp_scale: float = require_float(
            min_eff_time_zp_scale, name="min_eff_time_zp_scale", min_val=0.0, strict_min=False
        )
        self.release_interval: float = require_float(
            release_interval, name="release_interval", min_val=0.0, strict_min=True
        )
        self.release_lag: float = require_float(
            release_lag, name="release_lag", min_val=0.0, strict_min=False
        )
        self.survey_start: float | None = (
            None if survey_start is None else require_float(survey_start, name="survey_start")
        )
        self.quantile_max: float = require_float(
            quantile_max, name="quantile_max", min_val=0.0, max_val=1.0, strict_min=True
        )
        self.n_visits_min: int = require_int(n_visits_min, name="n_visits_min", min_val=1)
        self.pre_release_max_visits: int = require_int(
            pre_release_max_visits, name="pre_release_max_visits", min_val=1
        )
        self.ext_coeff: dict[str, float] | float | None = _normalize_ext_coeff(ext_coeff)

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate ``ObsTable`` grid, variance, seeing, transparency, and extinction coverage.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Square cutout width in pixels [px] (unused).
        output_path : pathlib.Path, optional
            Output directory path (unused).
        group_cols : mapping of str to str, optional
            Resolved per-class group column mapping (unused).
        class_labels : sequence of str, optional
            Active class labels in the simulation (unused).

        Raises
        ------
        CompatibilityError
            If ``super().check_compatibility`` fails, ``effTimeZeroPointScale`` is
            invalid/negative, ``airmass`` is missing or ``< 1.0`` (when direct
            ``effTimeZeroPointScale`` is absent), an explicit ``ext_coeff`` mapping
            omits any survey band, ``ObsTable`` ``ext_coeff`` is invalid, or a survey
            band lacks a default entry in :data:`LSST_DEFAULT_EXT_COEFF`.
        """
        super().check_compatibility(
            survey_info,
            stamp_size=stamp_size,
            output_path=output_path,
            group_cols=group_cols,
            class_labels=class_labels,
        )
        obstable = survey_info.obstable
        survey_name = survey_info.survey_name
        if "effTimeZeroPointScale" in obstable:
            _validate_obstable_float_col(
                obstable,
                "effTimeZeroPointScale",
                survey_name=survey_name,
                required=True,
                min_val=0.0,
                strict_min=False,
            )
            return

        _validate_obstable_float_col(
            obstable,
            "airmass",
            survey_name=survey_name,
            required=True,
            min_val=1.0,
            strict_min=False,
        )
        if isinstance(self.ext_coeff, float):
            return
        if isinstance(self.ext_coeff, dict):
            for band in _unique_obstable_filters(obstable, survey_name=survey_name):
                if band not in self.ext_coeff:
                    raise CompatibilityError(
                        f"Survey '{survey_name}' ext_coeff mapping is missing filter {band!r}."
                    )
            return
        if "ext_coeff" in obstable:
            _validate_obstable_float_col(obstable, "ext_coeff", survey_name=survey_name, required=True)
            return
        for band in _unique_obstable_filters(obstable, survey_name=survey_name):
            if band not in LSST_DEFAULT_EXT_COEFF:
                raise CompatibilityError(
                    f"Survey '{survey_name}' filter {band!r} has no default extinction coefficient "
                    "and no 'ext_coeff' was provided."
                )

    def _resolve_ext_coeff(
        self, obstable: ObsTable, obs_idx: NDArray[np.int64], band: str
    ) -> float | NDArray[np.float64]:
        """Resolve non-negative ``|k|`` [mag / airmass] via explicit, table, or LSST default tier."""
        if isinstance(self.ext_coeff, float):
            return self.ext_coeff
        if isinstance(self.ext_coeff, dict):
            return self.ext_coeff[band]
        if "ext_coeff" in obstable:
            raw_ext = obstable["ext_coeff"]
            if isinstance(raw_ext, Mapping):
                return abs(float(raw_ext[band]))
            if pd.api.types.is_scalar(raw_ext):
                return abs(float(raw_ext))
            return np.asarray(np.abs(_read_obstable_floats(obstable, "ext_coeff", obs_idx)), dtype=np.float64)
        return LSST_DEFAULT_EXT_COEFF[band]

    def _filter_quality_and_seeing(
        self, obstable: ObsTable, obs_idx: NDArray[np.int64], band: str
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Filter ``obs_idx`` by seeing and transparency cuts, returning kept indices and FWHM [arcsec]."""
        if obs_idx.size == 0:
            return _EMPTY_INT64, _EMPTY_FLOAT64

        if "psf_footprint" not in obstable and "seeing" in obstable:
            seeing = _read_obstable_floats(obstable, "seeing", obs_idx)
        else:
            psf_footprint = _read_obstable_floats(obstable, "psf_footprint", obs_idx)
            pixel_scale = _read_obstable_floats(obstable, "pixel_scale", obs_idx)
            seeing = np.asarray(
                pixel_scale * np.sqrt(psf_footprint * _FOOTPRINT_TO_FWHM_SQ), dtype=np.float64
            )

        if "effTimeZeroPointScale" in obstable:
            eff_zp = _read_obstable_floats(obstable, "effTimeZeroPointScale", obs_idx)
        else:
            airmass = _read_obstable_floats(obstable, "airmass", obs_idx)
            abs_k = self._resolve_ext_coeff(obstable, obs_idx, band)
            eff_zp = np.power(10.0, -0.8 * abs_k * (airmass - 1.0))

        mask = (seeing <= self.max_seeing) & (eff_zp >= self.min_eff_time_zp_scale)
        return np.asarray(obs_idx[mask], dtype=np.int64), np.asarray(seeing[mask], dtype=np.float64)

    def _release_number(self, visit_mjd: float, t0: float) -> int:
        """Return active DRP release number (``0`` for pre-release, ``>= 1`` for DRn)."""
        interval = self.release_interval
        lag = self.release_lag
        release_num = max(0, math.floor((visit_mjd - t0 - lag) / interval))
        while visit_mjd >= t0 + (release_num + 1) * interval + lag:
            release_num += 1
        while release_num > 0 and visit_mjd < t0 + release_num * interval + lag:
            release_num -= 1
        return release_num

    def _resolve_active_release_entry(
        self, cache: _SceneTemplateCache, visit: VisitContext, work: Workspace
    ) -> tuple[int, float, int, _SelectionParams, _ReleaseCacheEntry | None] | None:
        """Resolve active DRP release metadata and validate any cached band entry, or ``None`` pre-DR1."""
        t0 = self.survey_start
        if t0 is None:
            cached_t0: float | None = cache.selection_cache.get("_t0")
            if cached_t0 is None:
                cached_t0 = float(work.survey_info.obstable.time_bounds()[0])
                cache.selection_cache["_t0"] = cached_t0
            t0 = cached_t0

        band = visit.filter
        visit_time = cache.visit_time(band, visit.obs_idx, fallback=visit.mjd)
        release_num = self._release_number(visit_time, t0)
        if release_num < 1:
            return None

        eff_cutoff = t0 + release_num * self.release_interval
        params: _SelectionParams = (
            self.max_seeing,
            self.min_eff_time_zp_scale,
            self.quantile_max,
            self.n_visits_min,
            self.ext_coeff,
        )
        band_cache: dict[str, _ReleaseCacheEntry] = cache.selection_cache.setdefault("_bands", {})
        n_det = cache.last_n_detections
        entry = band_cache.get(band)
        if (
            entry is not None
            and entry.release_num == release_num
            and entry.eff_cutoff == eff_cutoff
            and entry.params == params
        ):
            if n_det == entry.n_det:
                return release_num, eff_cutoff, n_det, params, entry
            if n_det > entry.n_det:
                order_map = cache.obs_order_by_band.get(band)
                valid = order_map is None
                if not valid:
                    assert order_map is not None
                    band_times = cache.covering_by_band[band][0]
                    det_obs = work["history"].detection_column_arrays(("obs_idx",))["obs_idx"][0]
                    valid = not any(
                        (pos := order_map.get(oid)) is not None and float(band_times[pos]) < eff_cutoff
                        for oid in det_obs[entry.n_det : n_det].tolist()
                    )
                if valid:
                    entry.n_det = n_det
                    return release_num, eff_cutoff, n_det, params, entry
        return release_num, eff_cutoff, n_det, params, None

    def _try_cached_template(
        self, cache: _SceneTemplateCache, visit: VisitContext, work: Workspace
    ) -> tuple[bool, Template | None]:
        """Return ``(True, cached_template)`` on a valid active-release cache hit."""
        if type(self)._select_visits is not Templates._select_visits:
            return False, None
        resolved = self._resolve_active_release_entry(cache, visit, work)
        entry = None if resolved is None else resolved[4]
        if entry is not None and entry.tmpl_key == (
            self.min_visits,
            self.astrometric_error,
            self.cell_size_px,
        ):
            return True, entry.cached_tmpl
        return False, None

    def _select_visits(self, candidate_obs_idx: NDArray[np.int64], work: Workspace) -> NDArray[np.int64]:
        """Select quality-filtered sharpest visits using pre-release or cached active DRP rules."""
        visit = work.visit
        assert visit is not None
        obstable, band = work.survey_info.obstable, visit.filter
        cache: _SceneTemplateCache = work[_COADD_CACHE_PRODUCT]
        resolved = self._resolve_active_release_entry(cache, visit, work)
        if resolved is None:
            qual_obs, qual_seeing = self._filter_quality_and_seeing(obstable, candidate_obs_idx, band)
            return _select_sharpest(qual_obs, qual_seeing, self.pre_release_max_visits)

        release_num, eff_cutoff, n_det, params, entry = resolved
        if entry is None:
            cov_entry = cache.covering_by_band.get(band)
            cut = (
                0
                if candidate_obs_idx.size == 0 or cov_entry is None
                else int(np.searchsorted(cov_entry[0], eff_cutoff, side="left"))
            )
            order_map = cache.obs_order_by_band[band] if cut > 0 else {}
            pool = (
                np.array(
                    [o for o in candidate_obs_idx.tolist() if order_map.get(o, cut) < cut], dtype=np.int64
                )
                if cut > 0
                else _EMPTY_INT64
            )
            qual_obs, qual_seeing = self._filter_quality_and_seeing(obstable, pool, band)
            limit = max(int(np.round(self.quantile_max * qual_obs.size)), self.n_visits_min)
            selected = _select_sharpest(qual_obs, qual_seeing, limit)
            entry = _ReleaseCacheEntry(release_num, eff_cutoff, n_det, selected, params)
            cache.selection_cache["_bands"][band] = entry
        if type(self)._select_visits is Templates._select_visits:
            cache.selection_cache["_pending_tmpl_entry"] = entry
        return entry.selected

    def run(self, work: Workspace) -> None:
        """Build or reuse the band's LSST coadd :class:`~emulynx.images.Template` on ``work["template"]``.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace with an active visit context.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None`` or grid metadata is invalid.
        ValueError
            If any selected visit has non-positive or non-finite background variance.
        """
        pre_cache: _SceneTemplateCache | None = None if work.visit is None else work[_COADD_CACHE_PRODUCT]
        if pre_cache is not None:
            pre_cache.selection_cache.pop("_pending_tmpl_entry", None)
        super().run(work)
        cache: _SceneTemplateCache = work[_COADD_CACHE_PRODUCT]
        pending: _ReleaseCacheEntry | None = cache.selection_cache.pop("_pending_tmpl_entry", None)
        if pending is not None and work.visit is not None:
            pending.tmpl_key = (self.min_visits, self.astrometric_error, self.cell_size_px)
            pending.cached_tmpl = (
                None
                if pending.selected.size < self.min_visits
                else cache.accumulators[work.visit.filter].template
            )
