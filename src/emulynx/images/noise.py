"""Shared ``ObsTable`` pixel-variance and keyed visit pixel-noise helpers."""

from __future__ import annotations

import math

import numpy as np
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray

from .._validation import coerce_float64_array, coerce_int64_array, require_int, require_nonempty_str
from ..exceptions import CompatibilityError
from ..sampler import (
    _MAX_LATTICE_COORD,
    RESERVED_DRAW_NAME_PREFIXES,
    KeyedSampler,
    _check_obs_idx_bounds,
    _resolve_obstable_column_values,
    rotate_tangent_to_frame,
)
from .grid import ImagePlane

__all__ = [
    "SCIENCE_NOISE_STREAM",
    "TEMPLATE_NOISE_STREAM",
    "check_pixel_variance_compatibility",
    "draw_visit_pixel_noise",
    "visit_background_variance",
    "visit_pixel_variance",
]

SCIENCE_NOISE_STREAM: str = "emulynx.science_visit_pixel_noise"
"""Reserved keyed-sampler stream for science-visit pixel noise realizations."""

TEMPLATE_NOISE_STREAM: str = "emulynx.template_visit_pixel_noise"
"""Reserved keyed-sampler stream for template-visit pixel noise realizations."""


def _exposure_count_col(obstable: ObsTable) -> str:
    """Return ``'nexposure'`` when present, otherwise ``'exposure_count'``."""
    return "nexposure" if "nexposure" in obstable else "exposure_count"


def _resolve_bg_var_and_zp(
    obstable: ObsTable, idx: NDArray[np.int64] | None
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Resolve ``(bg_var, zp)`` for full ``obstable`` (``None``) or pre-validated 1D indices."""
    zp = _resolve_obstable_column_values(obstable, "zp", idx, min_val=0.0, strict_min=True)
    sky_bg_e = _resolve_obstable_column_values(obstable, "sky_bg_e", idx, min_val=0.0, strict_min=False)
    read_noise = _resolve_obstable_column_values(obstable, "read_noise", idx, min_val=0.0, strict_min=False)
    dark_current = _resolve_obstable_column_values(
        obstable, "dark_current", idx, min_val=0.0, strict_min=False
    )
    exptime = _resolve_obstable_column_values(obstable, "exptime", idx, min_val=0.0, strict_min=False)
    n_exp = _resolve_obstable_column_values(
        obstable,
        _exposure_count_col(obstable),
        idx,
        min_val=0.0,
        strict_min=True,
        default=1.0,
    )
    bg_var = (sky_bg_e + read_noise * read_noise * n_exp + dark_current * exptime) * (zp * zp)
    return bg_var, zp


def _visit_bg_variance_and_zp(
    obstable: ObsTable, idx: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(bg_var, zp)`` arrays [nJy^2, nJy/e-] for pre-validated 1D visit indices."""
    _check_obs_idx_bounds(idx, len(obstable))
    bg_var, zp = _resolve_bg_var_and_zp(obstable, idx)
    return np.asarray(bg_var, dtype=np.float64), np.asarray(zp, dtype=np.float64)


def check_pixel_variance_compatibility(obstable: ObsTable, *, survey_name: str) -> None:
    """Validate that ``obstable`` supports per-pixel Poisson variance evaluation.

    Requires non-empty ``obstable`` with finite ``zp > 0`` [nJy / e-],
    non-negative ``sky_bg_e`` [e- / pixel], ``read_noise`` [e- / pixel / exposure],
    ``dark_current`` [e- / pixel / s], and ``exptime`` [s], optional strictly positive
    ``nexposure`` (or ``exposure_count`` fallback; default ``1.0``), and strictly positive
    background pixel variance on every visit. Does not require ``noise_model``,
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
        or yields non-positive background variance for any visit.
    """
    if len(obstable) == 0:
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable is empty; cannot validate pixel variance metadata."
        )
    try:
        bg_var, _ = _resolve_bg_var_and_zp(obstable, None)
    except (KeyError, ValueError, TypeError) as exc:
        detail = f"missing column {exc.args[0]!r}" if isinstance(exc, KeyError) and exc.args else str(exc)
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable invalid or missing pixel variance metadata: {detail}"
        ) from exc
    if not bool(np.all(bg_var > 0.0)):
        raise CompatibilityError(
            f"Survey '{survey_name}' ObsTable yields non-positive background pixel variance."
        )


def visit_background_variance(obstable: ObsTable, obs_idx: int | ArrayLike) -> float | NDArray[np.float64]:
    """Compute per-pixel background variance ``v_bar_i`` [nJy^2] for visits.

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
        per-pixel background variances [nJy^2] matching ``obs_idx``.

    Raises
    ------
    TypeError, ValueError, IndexError, KeyError
        If ``obs_idx`` is boolean, non-integer, wrong-dimensional, or out of bounds,
        or required ``ObsTable`` metadata is missing or invalid.
    """
    if isinstance(obs_idx, int | np.integer):
        idx_scalar = require_int(obs_idx, name="obs_idx")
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
    """Compute per-pixel Poisson + background variance [nJy^2] for one visit.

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
        Per-pixel variance array [nJy^2] with the same shape as ``image_njy``.

    Raises
    ------
    TypeError, ValueError, IndexError, KeyError
        If ``obs_idx`` is invalid or out of bounds, ``image_njy`` contains booleans or
        non-finite entries, or required ``ObsTable`` metadata is missing or invalid.
    """
    idx_scalar = require_int(obs_idx, name="obs_idx")
    img = coerce_float64_array(image_njy, name="image_njy")
    if not bool(np.all(np.isfinite(img))):
        raise ValueError("image_njy values must be finite.")
    bg_var, zp = _visit_bg_variance_and_zp(obstable, np.array([idx_scalar], dtype=np.int64))
    return np.asarray(float(bg_var[0]) + np.maximum(img, 0.0) * float(zp[0]), dtype=np.float64)


def _draw_visit_unit_noise_grid(
    sampler: KeyedSampler,
    obs_idx: int,
    *,
    ra0: float,
    dec0: float,
    rotation: float,
    pixel_scale: float,
    rel_i_2d: NDArray[np.int64],
    rel_j_2d: NDArray[np.int64],
    stream: str,
) -> NDArray[np.float64]:
    """Draw keyed unit-normal visit pixel noise on a rotated integer pixel lattice."""
    x_e, y_n = sampler.sky_to_tangent(ra0, dec0, obs_idx)
    x_p, y_p = rotate_tangent_to_frame(x_e, y_n, rotation)
    fx = float(x_p) / pixel_scale
    fy = float(y_p) / pixel_scale
    if not (
        math.isfinite(fx)
        and math.isfinite(fy)
        and abs(fx) <= _MAX_LATTICE_COORD
        and abs(fy) <= _MAX_LATTICE_COORD
    ):
        raise ValueError("Pixel-noise lattice coordinates exceed safe int64 range or are non-finite.")
    base_i = math.floor(fx + 0.5)
    base_j = math.floor(fy + 0.5)
    return sampler._normal(stream, obs_idx, base_i + rel_i_2d, base_j + rel_j_2d)


def draw_visit_pixel_noise(
    sampler: KeyedSampler,
    obs_idx: int,
    plane: ImagePlane,
    *,
    stream: str = SCIENCE_NOISE_STREAM,
) -> NDArray[np.float64]:
    """Draw keyed unit-variance Gaussian pixel noise for one visit on ``plane``.

    Each pixel is keyed deterministically by ``(stream, obs_idx, i_frame, j_frame)``,
    where ``(i_frame, j_frame)`` are rounded boresight-anchored pixel lattice indices
    in the plane's rotated East-of-North frame (via
    :func:`emulynx.sampler.rotate_tangent_to_frame`). Sub-planes created with
    :meth:`emulynx.images.ImagePlane.subplane` reproduce identical values to the
    corresponding slice of the parent plane.

    Parameters
    ----------
    sampler : KeyedSampler
        Stateless keyed random sampler attached to the survey ``ObsTable``.
    obs_idx : int
        Single non-boolean visit row index into ``sampler.obstable``.
    plane : ImagePlane
        Target image plane defining shape ``(ny, nx)``, tangent point ``(ra0, dec0)``
        [deg], East-of-North ``rotation`` [deg], ``pixel_scale`` [arcsec / pixel],
        and integer pixel origins ``(origin_i, origin_j)``.
    stream : str, optional
        Reserved keyed-sampler stream name (default :data:`SCIENCE_NOISE_STREAM`).
        Must be non-empty and begin with a prefix in ``RESERVED_DRAW_NAME_PREFIXES``.

    Returns
    -------
    numpy.ndarray of float64
        2D array of dimensionless ``Normal(0, 1)`` pixel noise draws with shape
        ``plane.shape``.

    Raises
    ------
    TypeError
        If ``obs_idx`` is boolean or non-integer.
    IndexError
        If ``obs_idx`` is outside ``[0, len(sampler.obstable))``.
    ValueError
        If ``sampler.obstable`` is ``None``, ``stream`` is empty or not reserved, or
        projected pixel lattice coordinates are non-finite or exceed ``_MAX_LATTICE_COORD``.
    """
    obstable = sampler._require_obstable()
    idx_scalar = require_int(obs_idx, name="obs_idx")
    n_obs = len(obstable)
    if idx_scalar < 0 or idx_scalar >= n_obs:
        raise IndexError(f"obs_idx must lie in [0, {n_obs}), got {idx_scalar}.")
    require_nonempty_str(stream, name="stream")
    if not stream.startswith(RESERVED_DRAW_NAME_PREFIXES):
        raise ValueError(
            f"Noise stream {stream!r} must start with one of the reserved prefixes "
            f"{RESERVED_DRAW_NAME_PREFIXES}."
        )
    ny, nx = plane.shape
    rel_i = plane.origin_i + np.arange(nx, dtype=np.int64)
    rel_j = plane.origin_j + np.arange(ny, dtype=np.int64)
    rel_i_2d, rel_j_2d = np.meshgrid(rel_i, rel_j, indexing="xy")
    return _draw_visit_unit_noise_grid(
        sampler,
        idx_scalar,
        ra0=plane.ra0,
        dec0=plane.dec0,
        rotation=plane.rotation,
        pixel_scale=plane.pixel_scale,
        rel_i_2d=rel_i_2d,
        rel_j_2d=rel_j_2d,
        stream=stream,
    )
