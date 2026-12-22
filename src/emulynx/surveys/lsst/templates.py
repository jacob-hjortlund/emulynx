"""LSST coadd template selection stage with quality cuts and extinction lookup."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from ..._validation import require_float, require_int, require_nonempty_str
from ...exceptions import CompatibilityError
from ...images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from ...images.templates import CoaddTemplates
from ...sampler import _read_obstable_floats
from ...stages import _unique_obstable_filters, _validate_obstable_float_col

__all__ = [
    "LSST_DEFAULT_EXT_COEFF",
    "Templates",
]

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
_EMPTY_INT64: NDArray[np.int64] = np.empty(0, dtype=np.int64)
_EMPTY_INT64.flags.writeable = False
_EMPTY_FLOAT64: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_FLOAT64.flags.writeable = False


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
    """LSST DRP coadd template stage applying seeing, transparency, and release parameters.

    Subclasses :class:`~emulynx.images.CoaddTemplates` with LSSTCam DRP defaults for
    seeing and effective-time zeropoint-scale quality cuts, annual data-release
    cadence parameters, and per-axis detector-cell astrometric error. Transparency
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
        and finite.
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
            if band not in self.ext_coeff:
                raise CompatibilityError(f"ext_coeff mapping is missing filter {band!r}.")
            return self.ext_coeff[band]
        if "ext_coeff" in obstable:
            raw_ext = obstable["ext_coeff"]
            if isinstance(raw_ext, Mapping):
                if band not in raw_ext:
                    raise CompatibilityError(f"ObsTable 'ext_coeff' mapping is missing filter {band!r}.")
                return abs(
                    require_float(raw_ext[band], name=f"ext_coeff[{band!r}]", exc_type=CompatibilityError)
                )
            if pd.api.types.is_scalar(raw_ext):
                return abs(require_float(raw_ext, name="ext_coeff", exc_type=CompatibilityError))
            return np.asarray(np.abs(_read_obstable_floats(obstable, "ext_coeff", obs_idx)), dtype=np.float64)
        if band not in LSST_DEFAULT_EXT_COEFF:
            raise CompatibilityError(
                f"Filter {band!r} has no default LSST extinction coefficient and no 'ext_coeff' was provided."
            )
        return LSST_DEFAULT_EXT_COEFF[band]

    def _filter_quality_and_seeing(
        self, obstable: ObsTable, obs_idx: NDArray[np.int64], band: str
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Filter ``obs_idx`` by seeing and transparency cuts, returning kept indices and FWHM [arcsec]."""
        if obs_idx.size == 0:
            return _EMPTY_INT64, _EMPTY_FLOAT64

        if "psf_footprint" not in obstable and "seeing" in obstable:
            seeing = _read_obstable_floats(obstable, "seeing", obs_idx, min_val=0.0, strict_min=True)
        else:
            psf_footprint = _read_obstable_floats(
                obstable, "psf_footprint", obs_idx, min_val=0.0, strict_min=True
            )
            pixel_scale = _read_obstable_floats(
                obstable, "pixel_scale", obs_idx, min_val=0.0, strict_min=True
            )
            seeing = np.asarray(
                pixel_scale * np.sqrt(psf_footprint * _FOOTPRINT_TO_FWHM_SQ), dtype=np.float64
            )

        if "effTimeZeroPointScale" in obstable:
            eff_zp = _read_obstable_floats(
                obstable, "effTimeZeroPointScale", obs_idx, min_val=0.0, strict_min=False
            )
        else:
            airmass = _read_obstable_floats(obstable, "airmass", obs_idx, min_val=1.0, strict_min=False)
            abs_k = self._resolve_ext_coeff(obstable, obs_idx, band)
            eff_zp = np.power(10.0, -0.8 * abs_k * (airmass - 1.0))

        mask = (seeing <= self.max_seeing) & (eff_zp >= self.min_eff_time_zp_scale)
        return np.asarray(obs_idx[mask], dtype=np.int64), np.asarray(seeing[mask], dtype=np.float64)
