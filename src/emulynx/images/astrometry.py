"""Boresight-centered detector-cell astrometric error helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray

from .._validation import coerce_float64_array, coerce_int64_array, require_float, require_int
from ..sampler import _MAX_LATTICE_COORD, KeyedSampler, _read_obstable_floats, rotate_tangent_to_frame

__all__ = [
    "DEFAULT_ASTROMETRIC_ERROR_ARCSEC",
    "DEFAULT_DETECTOR_CELL_PX",
    "detector_cell_indices",
    "draw_astrometric_error",
    "rotate_tangent_to_frame",
]

DEFAULT_DETECTOR_CELL_PX: int = 4000
"""Default square detector-cell width [pixels] centered on the visit boresight."""

DEFAULT_ASTROMETRIC_ERROR_ARCSEC: float = 0.010
"""Default per-axis RMS astrometric error [arcsec] per visit and detector cell."""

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
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Validate sampler/parameters, Series alignment, bounds, and broadcast inputs."""
    obstable = sampler._require_obstable()
    ps = require_float(pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True)
    cell_px = require_int(cell_size_px, name="cell_size_px", min_val=1)
    series_inputs = [v for v in (obs_idx, ra_deg, dec_deg) if isinstance(v, pd.Series)]
    for other in series_inputs[1:]:
        if not series_inputs[0].index.equals(other.index):
            raise ValueError("Input pandas Series (obs_idx, ra_deg, dec_deg) must share identical indexes.")
    obs_arr = coerce_int64_array(obs_idx, name="obs_idx", allow_scalar=True)
    n_obs = len(obstable)
    if obs_arr.size > 0 and (int(obs_arr.min()) < 0 or int(obs_arr.max()) >= n_obs):
        raise IndexError(f"obs_idx values must lie in [0, {n_obs}).")
    ra_arr = coerce_float64_array(ra_deg, name="ra_deg")
    dec_arr = coerce_float64_array(dec_deg, name="dec_deg")
    if not (bool(np.all(np.isfinite(ra_arr))) and bool(np.all(np.isfinite(dec_arr)))):
        raise ValueError("Astrometry sky coordinates (ra_deg, dec_deg) must be finite.")
    if bool(np.any((dec_arr < -90.0) | (dec_arr > 90.0))):
        raise ValueError("Astrometry dec_deg must lie in [-90, 90] degrees.")
    obs_b, ra_b, dec_b = np.broadcast_arrays(obs_arr, ra_arr, dec_arr)
    return obstable, ps, cell_px, obs_arr, obs_b, ra_b, dec_b


def _cell_indices_validated(
    sampler: KeyedSampler,
    obstable: ObsTable,
    obs_arr: NDArray[np.int64],
    obs_b: NDArray[np.int64],
    ra_b: NDArray[np.float64],
    dec_b: NDArray[np.float64],
    *,
    pixel_scale: float,
    cell_size_px: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Compute signed boresight-centered detector-cell indices for validated arrays."""
    if obs_arr.ndim == 0:
        rot: float | NDArray[np.float64] = float(
            _read_obstable_floats(obstable, "rotation", obs_arr.reshape(1), default=0.0)[0]
        )
    else:
        rot = _read_obstable_floats(obstable, "rotation", obs_b.reshape(-1), default=0.0).reshape(obs_b.shape)
    x_e, y_n = sampler.sky_to_tangent(ra_b, dec_b, obs_arr if obs_arr.ndim == 0 else obs_b)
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
        of bounds, coordinates are non-finite or outside ``dec`` ``[-90, 90]``, or
        projected pixel coordinates exceed ``_MAX_LATTICE_COORD``.
    """
    obstable, ps, cell_px, obs_arr, obs_b, ra_b, dec_b = _prepare_astrometry_inputs(
        sampler, obs_idx, ra_deg, dec_deg, pixel_scale=pixel_scale, cell_size_px=cell_size_px
    )
    return _cell_indices_validated(
        sampler, obstable, obs_arr, obs_b, ra_b, dec_b, pixel_scale=ps, cell_size_px=cell_px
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
        coordinates are non-finite or outside ``dec`` ``[-90, 90]``, or projected pixel
        coordinates exceed ``_MAX_LATTICE_COORD``.
    """
    err_arcsec = require_float(astrometric_error, name="astrometric_error", min_val=0.0, strict_min=False)
    obstable, ps, cell_px, obs_arr, obs_b, ra_b, dec_b = _prepare_astrometry_inputs(
        sampler, obs_idx, ra_deg, dec_deg, pixel_scale=pixel_scale, cell_size_px=cell_size_px
    )
    is_scalar = obs_b.ndim == 0
    if err_arcsec == 0.0:
        if is_scalar:
            return 0.0, 0.0
        return np.zeros(obs_b.shape, dtype=np.float64), np.zeros(obs_b.shape, dtype=np.float64)

    cell_i, cell_j = _cell_indices_validated(
        sampler, obstable, obs_arr, obs_b, ra_b, dec_b, pixel_scale=ps, cell_size_px=cell_px
    )
    obs_key = obs_arr if obs_arr.ndim == 0 else obs_b
    d_east = sampler._normal(_EAST_STREAM, obs_key, cell_i, cell_j) * err_arcsec
    d_north = sampler._normal(_NORTH_STREAM, obs_key, cell_i, cell_j) * err_arcsec
    if is_scalar:
        return float(d_east.item()), float(d_north.item())
    return np.asarray(d_east, dtype=np.float64), np.asarray(d_north, dtype=np.float64)
