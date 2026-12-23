"""Boresight-centered detector-cell astrometric and flux-scale error helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray

from .._validation import coerce_float64_array, coerce_int64_array, require_float, require_int
from ..sampler import (
    _MAX_LATTICE_COORD,
    KeyedSampler,
    _check_obs_idx_bounds,
    _resolve_obstable_column_values,
    rotate_tangent_to_frame,
)

__all__ = [
    "DEFAULT_ASTROMETRIC_ERROR_ARCSEC",
    "DEFAULT_DETECTOR_CELL_PX",
    "FLUX_SCALE_STREAM",
    "detector_cell_indices",
    "draw_astrometric_error",
    "draw_flux_scale_error",
    "rotate_tangent_to_frame",
]

DEFAULT_DETECTOR_CELL_PX: int = 4000
"""Default square detector-cell width [pixels] centered on the visit boresight."""

DEFAULT_ASTROMETRIC_ERROR_ARCSEC: float = 0.010
"""Default per-axis RMS astrometric error [arcsec] per visit and detector cell."""

FLUX_SCALE_STREAM: str = "emulynx.flux_scale_error"
"""Reserved keyed-sampler stream for per-visit, per-detector-cell flux-scale errors."""

_EAST_STREAM: str = "emulynx.astrometric_error_east"
_NORTH_STREAM: str = "emulynx.astrometric_error_north"


def _prepare_astrometry_inputs(
    sampler: KeyedSampler,
    obs_idx: int | ArrayLike,
    ra_deg: float | ArrayLike,
    dec_deg: float | ArrayLike,
    *,
    pixel_scale: float,
    cell_size_px: int,
) -> tuple[
    ObsTable,
    float,
    int,
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[int, ...],
]:
    """Validate sampler/parameters, Series alignment, bounds, and output broadcast shape."""
    obstable = sampler._require_obstable()
    ps = require_float(pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True)
    cell_px = require_int(cell_size_px, name="cell_size_px", min_val=1)
    series_inputs = [v for v in (obs_idx, ra_deg, dec_deg) if isinstance(v, pd.Series)]
    for other in series_inputs[1:]:
        if not series_inputs[0].index.equals(other.index):
            raise ValueError("Input pandas Series (obs_idx, ra_deg, dec_deg) must share identical indexes.")
    obs_arr = coerce_int64_array(obs_idx, name="obs_idx", allow_scalar=True)
    _check_obs_idx_bounds(obs_arr, len(obstable))
    ra_arr = coerce_float64_array(ra_deg, name="ra_deg")
    dec_arr = coerce_float64_array(dec_deg, name="dec_deg")
    if not (bool(np.all(np.isfinite(ra_arr))) and bool(np.all(np.isfinite(dec_arr)))):
        raise ValueError("Astrometry sky coordinates (ra_deg, dec_deg) must be finite.")
    if bool(np.any((dec_arr < -90.0) | (dec_arr > 90.0))):
        raise ValueError("Astrometry dec_deg must lie in [-90, 90] degrees.")
    out_shape = np.broadcast_shapes(obs_arr.shape, ra_arr.shape, dec_arr.shape)
    return obstable, ps, cell_px, obs_arr, ra_arr, dec_arr, out_shape


def _cell_indices_validated(
    sampler: KeyedSampler,
    obstable: ObsTable,
    obs_arr: NDArray[np.int64],
    ra_arr: NDArray[np.float64],
    dec_arr: NDArray[np.float64],
    *,
    pixel_scale: float,
    cell_size_px: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Compute signed boresight-centered detector-cell indices for validated arrays."""
    rot_flat = _resolve_obstable_column_values(obstable, "rotation", obs_arr.reshape(-1), default=0.0)
    rot: float | NDArray[np.float64] = (
        float(rot_flat[0]) if obs_arr.ndim == 0 else rot_flat.reshape(obs_arr.shape)
    )
    x_e, y_n = sampler.sky_to_tangent(ra_arr, dec_arr, obs_arr)
    x_d, y_d = rotate_tangent_to_frame(x_e, y_n, rot)
    with np.errstate(over="ignore"):
        px_x = x_d / pixel_scale
        px_y = y_d / pixel_scale
    if not (
        bool(np.all(np.abs(px_x) <= _MAX_LATTICE_COORD)) and bool(np.all(np.abs(px_y) <= _MAX_LATTICE_COORD))
    ):
        raise ValueError("Detector-cell lattice coordinates exceed safe int64 range or are non-finite.")
    half_cell = 0.5 * cell_size_px
    cell_i = np.asarray(np.floor((px_x + half_cell) / cell_size_px), dtype=np.int64)
    cell_j = np.asarray(np.floor((px_y + half_cell) / cell_size_px), dtype=np.int64)
    return cell_i, cell_j


def detector_cell_indices(
    sampler: KeyedSampler,
    obs_idx: int | ArrayLike,
    ra_deg: float | ArrayLike,
    dec_deg: float | ArrayLike,
    *,
    pixel_scale: float,
    cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Map sky coordinates to boresight-centered rotated detector-cell indices.

    Projects ``(ra_deg, dec_deg)`` onto each visit's gnomonic tangent plane, rotates
    by the visit's East-of-North ``rotation`` [deg] (default ``0.0`` when absent from
    ``sampler.obstable``) via :func:`emulynx.sampler.rotate_tangent_to_frame`, converts
    to pixels using ``pixel_scale``, and bins onto a square grid centered at the
    boresight: ``floor((px + cell_size_px / 2) / cell_size_px)``.

    Parameters
    ----------
    sampler : KeyedSampler
        Stateless keyed random sampler attached to the survey ``ObsTable``.
    obs_idx : int or array-like of int
        Non-boolean visit row index or indices into ``sampler.obstable``.
    ra_deg, dec_deg : float or array-like of float
        Target sky coordinates [deg] (``dec_deg`` in ``[-90, 90]``), broadcast with
        ``obs_idx``.
    pixel_scale : float
        Detector pixel scale [arcsec / pixel]; must be strictly positive and finite.
    cell_size_px : int, optional
        Square detector-cell width [pixels] (default :data:`DEFAULT_DETECTOR_CELL_PX`).
        Must be a non-boolean integer ``>= 1``.

    Returns
    -------
    cell_i, cell_j : tuple of numpy.ndarray of int64
        Signed detector-cell indices along the rotated detector ``x`` and ``y`` axes,
        with the broadcast shape of ``(obs_idx, ra_deg, dec_deg)``.

    Raises
    ------
    TypeError
        If ``obs_idx`` or ``cell_size_px`` is boolean or non-integer.
    IndexError
        If any ``obs_idx`` lies outside ``[0, len(sampler.obstable))``.
    ValueError
        If ``sampler.obstable`` is ``None``, ``pixel_scale`` or ``cell_size_px`` is out
        of bounds, input pandas ``Series`` have misaligned indexes, coordinates are
        non-finite or outside ``dec`` ``[-90, 90]``, or projected pixel coordinates
        exceed ``_MAX_LATTICE_COORD``.
    """
    obstable, ps, cell_px, obs_arr, ra_arr, dec_arr, _ = _prepare_astrometry_inputs(
        sampler, obs_idx, ra_deg, dec_deg, pixel_scale=pixel_scale, cell_size_px=cell_size_px
    )
    return _cell_indices_validated(
        sampler, obstable, obs_arr, ra_arr, dec_arr, pixel_scale=ps, cell_size_px=cell_px
    )


def draw_astrometric_error(
    sampler: KeyedSampler,
    obs_idx: int | ArrayLike,
    ra_deg: float | ArrayLike,
    dec_deg: float | ArrayLike,
    *,
    pixel_scale: float,
    astrometric_error: float = DEFAULT_ASTROMETRIC_ERROR_ARCSEC,
    cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
) -> tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw keyed per-cell East/North astrometric offsets [arcsec] for visits.

    Targets falling in the same ``(obs_idx, cell_i, cell_j)`` share identical
    independent Gaussian draws along East and North with standard deviation
    ``astrometric_error`` [arcsec]. Distinct cells or visits receive independent draws
    from the reserved streams ``"emulynx.astrometric_error_east"`` and
    ``"emulynx.astrometric_error_north"``.

    Parameters
    ----------
    sampler : KeyedSampler
        Stateless keyed random sampler attached to the survey ``ObsTable``.
    obs_idx : int or array-like of int
        Non-boolean visit row index or indices into ``sampler.obstable``.
    ra_deg, dec_deg : float or array-like of float
        Target sky coordinates [deg] (``dec_deg`` in ``[-90, 90]``), broadcast with
        ``obs_idx``.
    pixel_scale : float
        Detector pixel scale [arcsec / pixel]; must be strictly positive and finite.
    astrometric_error : float, optional
        Per-axis Gaussian RMS astrometric offset [arcsec] (default
        :data:`DEFAULT_ASTROMETRIC_ERROR_ARCSEC`). Must be finite and ``>= 0.0``. When
        ``0.0``, validates coordinates and visit bounds without invoking the RNG.
    cell_size_px : int, optional
        Square detector-cell width [pixels] (default :data:`DEFAULT_DETECTOR_CELL_PX`).
        Must be a non-boolean integer ``>= 1``.

    Returns
    -------
    d_east, d_north : tuple of float or tuple of numpy.ndarray of float64
        East and North astrometric offsets [arcsec]. Returns Python ``float`` values
        when all of ``obs_idx``, ``ra_deg``, and ``dec_deg`` are 0D scalars, otherwise
        ``float64`` arrays with their broadcast shape.

    Raises
    ------
    TypeError
        If ``obs_idx`` or ``cell_size_px`` is boolean or non-integer.
    IndexError
        If any ``obs_idx`` lies outside ``[0, len(sampler.obstable))``.
    ValueError
        If ``sampler.obstable`` is ``None``, parameters are invalid/non-finite/negative,
        input pandas ``Series`` have misaligned indexes, coordinates are non-finite or
        outside ``dec`` ``[-90, 90]``, or projected pixel coordinates exceed
        ``_MAX_LATTICE_COORD``.
    """
    err_arcsec = require_float(astrometric_error, name="astrometric_error", min_val=0.0, strict_min=False)
    obstable, ps, cell_px, obs_arr, ra_arr, dec_arr, out_shape = _prepare_astrometry_inputs(
        sampler, obs_idx, ra_deg, dec_deg, pixel_scale=pixel_scale, cell_size_px=cell_size_px
    )
    is_scalar = len(out_shape) == 0
    if err_arcsec == 0.0:
        if is_scalar:
            return 0.0, 0.0
        return np.zeros(out_shape, dtype=np.float64), np.zeros(out_shape, dtype=np.float64)

    cell_i, cell_j = _cell_indices_validated(
        sampler, obstable, obs_arr, ra_arr, dec_arr, pixel_scale=ps, cell_size_px=cell_px
    )
    d_east = sampler._normal(_EAST_STREAM, obs_arr, cell_i, cell_j) * err_arcsec
    d_north = sampler._normal(_NORTH_STREAM, obs_arr, cell_i, cell_j) * err_arcsec
    if is_scalar:
        return float(d_east.item()), float(d_north.item())
    return np.asarray(d_east, dtype=np.float64), np.asarray(d_north, dtype=np.float64)


def draw_flux_scale_error(
    sampler: KeyedSampler,
    obs_idx: int | ArrayLike,
    ra_deg: float | ArrayLike,
    dec_deg: float | ArrayLike,
    *,
    pixel_scale: float,
    flux_scale_error: float = 0.005,
    cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
) -> float | NDArray[np.float64]:
    """Draw keyed multiplicative per-cell flux-scale errors for visits.

    Targets falling in the same ``(obs_idx, cell_i, cell_j)`` share an identical
    Gaussian draw ``1 + flux_scale_error * z`` with ``z ~ Normal(0, 1)`` from the
    reserved stream :data:`FLUX_SCALE_STREAM` (``"emulynx.flux_scale_error"``).
    Distinct cells or visits receive independent draws.

    Parameters
    ----------
    sampler : KeyedSampler
        Stateless keyed random sampler attached to the survey ``ObsTable``.
    obs_idx : int or array-like of int
        Non-boolean visit row index or indices into ``sampler.obstable``.
    ra_deg, dec_deg : float or array-like of float
        Target sky coordinates [deg] (``dec_deg`` in ``[-90, 90]``), broadcast with
        ``obs_idx``.
    pixel_scale : float
        Detector pixel scale [arcsec / pixel]; must be strictly positive and finite.
    flux_scale_error : float, optional
        Fractional Gaussian RMS flux-scale error (dimensionless, default ``0.005``).
        Must be finite and ``>= 0.0``. When ``0.0``, validates visit bounds,
        coordinates, and detector-cell projection and returns ``1.0`` without
        invoking the RNG.
    cell_size_px : int, optional
        Square detector-cell width [pixels] (default :data:`DEFAULT_DETECTOR_CELL_PX`).
        Must be a non-boolean integer ``>= 1``.

    Returns
    -------
    float or numpy.ndarray of float64
        Multiplicative flux-scale factor(s) centered on ``1.0``. Returns a Python
        ``float`` when all of ``obs_idx``, ``ra_deg``, and ``dec_deg`` are 0D scalars,
        otherwise a ``float64`` array with their broadcast shape.

    Raises
    ------
    TypeError
        If ``obs_idx`` or ``cell_size_px`` is boolean or non-integer.
    IndexError
        If any ``obs_idx`` lies outside ``[0, len(sampler.obstable))``.
    ValueError
        If ``sampler.obstable`` is ``None``, parameters are invalid/non-finite/negative,
        input pandas ``Series`` have misaligned indexes, coordinates are non-finite or
        outside ``dec`` ``[-90, 90]``, or projected pixel coordinates exceed
        ``_MAX_LATTICE_COORD``.
    """
    scale_err = require_float(
        flux_scale_error, name="flux_scale_error", min_val=0.0, strict_min=False, allow_inf=False
    )
    obstable, scale, cell_px, obs_arr, ra_arr, dec_arr, out_shape = _prepare_astrometry_inputs(
        sampler, obs_idx, ra_deg, dec_deg, pixel_scale=pixel_scale, cell_size_px=cell_size_px
    )
    cell_i, cell_j = _cell_indices_validated(
        sampler, obstable, obs_arr, ra_arr, dec_arr, pixel_scale=scale, cell_size_px=cell_px
    )
    if scale_err == 0.0:
        result = np.ones(out_shape, dtype=np.float64)
    else:
        z = sampler._normal(FLUX_SCALE_STREAM, obs_arr, cell_i, cell_j)
        result = np.asarray(1.0 + scale_err * z, dtype=np.float64).reshape(out_shape)
    return float(result.item()) if out_shape == () else result
