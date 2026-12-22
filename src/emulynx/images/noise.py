"""Shared ``ObsTable`` pixel-variance helpers for image-domain stages."""

from __future__ import annotations

import numpy as np
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray

from .._validation import coerce_float64_array, coerce_int64_array, require_int
from ..exceptions import CompatibilityError
from ..sampler import _read_obstable_floats
from ..stages import _validate_obstable_float_col

__all__ = [
    "check_pixel_variance_compatibility",
    "visit_background_variance",
    "visit_pixel_variance",
]


def _visit_bg_variance_and_zp(
    obstable: ObsTable, idx: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(bg_var, zp)`` arrays [nJy^2, nJy/e-] for pre-validated 1D visit indices."""
    zp = _read_obstable_floats(obstable, "zp", idx, min_val=0.0, strict_min=True)
    sky_bg_e = _read_obstable_floats(obstable, "sky_bg_e", idx, min_val=0.0, strict_min=False)
    read_noise = _read_obstable_floats(obstable, "read_noise", idx, min_val=0.0, strict_min=False)
    dark_current = _read_obstable_floats(obstable, "dark_current", idx, min_val=0.0, strict_min=False)
    exptime = _read_obstable_floats(obstable, "exptime", idx, min_val=0.0, strict_min=False)
    n_col = "nexposure" if "nexposure" in obstable else "exposure_count"
    n_exp = _read_obstable_floats(obstable, n_col, idx, min_val=0.0, strict_min=True, default=1.0)
    bg_var = np.asarray(
        (sky_bg_e + read_noise * read_noise * n_exp + dark_current * exptime) * (zp * zp),
        dtype=np.float64,
    )
    return bg_var, zp


def check_pixel_variance_compatibility(obstable: ObsTable, *, survey_name: str) -> None:
    """Validate that ``obstable`` supports per-pixel Poisson variance evaluation.

    Requires non-empty ``obstable`` with finite ``zp > 0`` [nJy / e-],
    non-negative ``sky_bg_e`` [e- / pixel], ``read_noise`` [e- / pixel / exposure],
    ``dark_current`` [e- / pixel / s], and ``exptime`` [s], optional strictly positive
    ``nexposure`` (or ``exposure_count`` fallback; default ``1.0``), and strictly positive
    finite background pixel variance on every visit. Does not require ``noise_model``,
    ``psf_footprint``, or ``zp_err_mag``.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table to validate.
    survey_name : str
        Survey name included in diagnostic error messages.

    Raises
    ------
    CompatibilityError
        If ``obstable`` is empty, lacks any required metadata, has invalid values,
        or yields non-positive or non-finite background variance for any visit.
    """
    if len(obstable) == 0:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable is empty; cannot validate pixel variance metadata."
        )
    _validate_obstable_float_col(obstable, "zp", survey_name=survey_name, min_val=0.0, strict_min=True)
    for col in ("sky_bg_e", "read_noise", "dark_current", "exptime"):
        _validate_obstable_float_col(obstable, col, survey_name=survey_name, min_val=0.0, strict_min=False)
    n_col = (
        "nexposure"
        if "nexposure" in obstable
        else ("exposure_count" if "exposure_count" in obstable else None)
    )
    if n_col is not None:
        _validate_obstable_float_col(obstable, n_col, survey_name=survey_name, min_val=0.0, strict_min=True)
    bg_var, _ = _visit_bg_variance_and_zp(obstable, np.arange(len(obstable), dtype=np.int64))
    if not bool(np.all(np.isfinite(bg_var))) or bool(np.any(bg_var <= 0.0)):
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable yields non-positive or non-finite background pixel variance."
        )


def visit_background_variance(obstable: ObsTable, obs_idx: int | ArrayLike) -> float | NDArray[np.float64]:
    """Compute per-pixel background variance ``v_bar_i`` [nJy^2 / pixel] for visits.

    Evaluates ``(sky_bg_e + read_noise**2 * n_exp + dark_current * exptime) * zp**2``,
    using ``nexposure`` when present, else ``exposure_count``, else ``1.0``. Allows
    exact ``0.0`` background variance for direct unit testing.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table supplying pixel-noise metadata.
    obs_idx : int or 1D array-like of int
        Single non-boolean visit index or 1D sequence/array of visit indices.

    Returns
    -------
    float or numpy.ndarray of float64
        Scalar Python ``float`` for scalar ``obs_idx``, or 1D ``float64`` array of
        per-pixel background variances [nJy^2 / pixel] matching ``obs_idx``.

    Raises
    ------
    TypeError, ValueError, IndexError, KeyError
        If ``obs_idx`` is boolean, non-integer, wrong-dimensional, or out of bounds,
        or required ``ObsTable`` metadata is missing or invalid.
    """
    if isinstance(obs_idx, bool | np.bool_):
        raise TypeError(f"obs_idx must be an integer or 1D integer array, got {type(obs_idx).__name__}.")
    if isinstance(obs_idx, int | np.integer):
        idx_scalar = require_int(obs_idx, name="obs_idx", check_int64=True)
        bg_var, _ = _visit_bg_variance_and_zp(obstable, np.array([idx_scalar], dtype=np.int64))
        return float(bg_var[0])
    idx_arr = coerce_int64_array(obs_idx, name="obs_idx", ndim=1)
    bg_var, _ = _visit_bg_variance_and_zp(obstable, idx_arr)
    return bg_var


def visit_pixel_variance(
    obstable: ObsTable,
    obs_idx: int,
    image_njy: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute per-pixel Poisson + background variance [nJy^2 / pixel] for one visit.

    Negative signal pixels are clamped to ``0.0`` before adding source Poisson variance,
    returning ``bg_var + np.maximum(image_njy, 0.0) * zp``. Matches
    ``lightcurvelynx.noise_models.noise_utils.poisson_bandflux_std(..., psf_footprint=1.0,
    zp_err_mag=0.0) ** 2`` on non-negative signal pixels.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table supplying pixel-noise metadata.
    obs_idx : int
        Single non-boolean visit row index into ``obstable``.
    image_njy : numpy.ndarray of float64
        Expected signal image [nJy / pixel] (must contain only finite values).

    Returns
    -------
    numpy.ndarray of float64
        Per-pixel variance array [(nJy / pixel)^2] with the same shape as ``image_njy``.

    Raises
    ------
    TypeError, ValueError, IndexError, KeyError
        If ``obs_idx`` is invalid or out of bounds, ``image_njy`` contains booleans or
        non-finite entries, or required ``ObsTable`` metadata is missing or invalid.
    """
    idx_scalar = require_int(obs_idx, name="obs_idx", check_int64=True)
    img = coerce_float64_array(image_njy, name="image_njy")
    if not bool(np.all(np.isfinite(img))):
        raise ValueError("image_njy values must be finite.")
    bg_var, zp = _visit_bg_variance_and_zp(obstable, np.array([idx_scalar], dtype=np.int64))
    return np.asarray(float(bg_var[0]) + np.maximum(img, 0.0) * float(zp[0]), dtype=np.float64)
