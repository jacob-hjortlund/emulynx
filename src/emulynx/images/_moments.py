"""Shared iterative Gaussian-weighted adaptive moments for PSF and stamp measurement."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ..workspace import PSFModel

__all__ = [
    "detector_moments_to_sky",
    "measure_adaptive_moments",
    "measure_psf_trace_sigma",
    "psf_det_sigma_px",
]

_MIN_DET: float = 1e-12
_MIN_FALLBACK_VAR: float = 1e-4
_NAN_MOMENTS: tuple[float, float, float, float, float] = (np.nan, np.nan, np.nan, np.nan, np.nan)
_POSDEF_FACTOR: float = 1.0 + 1e-6


def _fallback_moments(stamp: NDArray[np.float64]) -> tuple[float, float, float, float, float]:
    """Compute isotropic effective-area fallback moments when adaptive iteration fails."""
    s1 = float(np.sum(stamp))
    s2 = float(np.sum(stamp * stamp))
    sig2 = max((s1 * s1 / s2) / (4.0 * math.pi), _MIN_FALLBACK_VAR) if s2 > 0.0 and s1 != 0.0 else 1.0
    return (0.0, 0.0, sig2, sig2, 0.0)


def measure_adaptive_moments(
    stamp: NDArray[np.float64],
    *,
    max_iter: int = 100,
    tol: float = 1e-5,
    max_shift: float = 4.0,
    fallback_on_failure: bool = True,
) -> tuple[float, float, float, float, float]:
    """Measure damped iterative Gaussian-weighted adaptive moments on a 2D stamp.

    Uses a unit-peak elliptical Gaussian weight seeded isotropically from the stamp's
    effective-area variance ``(sum(I)**2 / sum(I**2)) / (4 * pi)`` (clamped to
    ``[1.0, max(4.0, 0.25 * min(ny, nx)**2)]``, defaulting to ``4.0`` when
    ``sum(I) <= 0`` or ``sum(I**2) <= 0``) and iteratively matched to the stamp
    covariance with 0.5 damping on both centroid and second-moment updates (factor-of-2
    correction matching Hirata-Seljak / ``SdssShape`` for a Gaussian signal). Signed
    negative pixels (such as empirical PSF wings) are preserved without clipping.

    If the weighted sum becomes non-positive or non-finite, the covariance collapses
    or loses strict positive-definiteness (``ixx * iyy <= (1 + 1e-6) * ixy**2``), or
    iteration exhausts ``max_iter`` without reaching ``tol``:

    - When ``fallback_on_failure`` is ``True``, returns a deterministic isotropic
      fallback ``(0.0, 0.0, sig2, sig2, 0.0)`` with
      ``sig2 = max((sum(I)**2 / sum(I**2)) / (4 * pi), 1e-4)`` (or ``1.0`` when
      ``sum(I**2) == 0`` or ``sum(I) == 0``), and clips centroid updates exceeding
      ``max_shift``.
    - When ``fallback_on_failure`` is ``False``, returns 5 ``NaN``s on any of those
      failure conditions or when a damped, unclipped centroid update exceeds the shift limit.

    Parameters
    ----------
    stamp : numpy.ndarray of float64
        Non-empty finite 2D image stamp of shape ``(ny, nx)``. Signed values are
        preserved unclipped.
    max_iter : int, default 100
        Maximum number of damped adaptive-moment iterations.
    tol : float, default 1e-5
        Early-stopping tolerance on the maximum absolute centroid shift [px] and
        relative second-moment change.
    max_shift : float, default 4.0
        Maximum allowed centroid excursion [px] from the stamp center along each
        axis, further capped by ``0.5 * min(ny, nx)``.
    fallback_on_failure : bool, default True
        If ``True``, return isotropic effective-area fallback moments and clip
        centroid excursions; if ``False``, return 5 ``NaN``s on failure or shift
        excursion.

    Returns
    -------
    tuple[float, float, float, float, float]
        ``(cx, cy, ixx, iyy, ixy)`` where ``(cx, cy)`` is the centroid offset [px]
        relative to the stamp center ``((nx - 1) / 2, (ny - 1) / 2)`` (which equals
        ``(nx // 2, ny // 2)`` for odd-sized stamps) and ``(ixx, iyy, ixy)`` are the
        adaptive second moments [px^2], or 5 ``NaN``s when ``fallback_on_failure`` is
        ``False`` and measurement fails.

    Raises
    ------
    ValueError
        If ``stamp`` is not a non-empty 2D array or contains non-finite values
        (regardless of ``fallback_on_failure``).
    """
    arr = np.asarray(stamp, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2D stamp array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Stamp must contain only finite values.")

    ny, nx = arr.shape
    dx0 = np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)
    dy0 = np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)

    cx = 0.0
    cy = 0.0
    s1 = float(np.sum(arr))
    s2 = float(np.sum(arr * arr))
    init_var = (s1 * s1 / s2) / (4.0 * math.pi) if s1 > 0.0 and s2 > 0.0 else 4.0
    mxx = myy = min(max(init_var, 1.0), max(4.0, 0.25 * (min(ny, nx) ** 2)))
    mxy = 0.0
    det = mxx * myy
    shift_limit = min(0.5 * min(ny, nx), max_shift)

    for _ in range(max_iter):
        inv_det = 1.0 / det
        inv_xx = myy * inv_det
        inv_yy = mxx * inv_det
        inv_xy = -mxy * inv_det

        dx = dx0 - cx
        dy = dy0 - cy
        dx2 = dx * dx
        dy2 = dy * dy
        quad = inv_xx * dx2[None, :] + (2.0 * inv_xy * dy[:, None]) * dx[None, :] + inv_yy * dy2[:, None]
        # Preserve signed negative wings in WI without clipping.
        wi = np.exp(-0.5 * quad) * arr

        wi_x = np.sum(wi, axis=0)
        w_sum = float(np.sum(wi_x))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            return _fallback_moments(arr) if fallback_on_failure else _NAN_MOMENTS
        wi_y = np.sum(wi, axis=1)

        dcx = float(np.dot(wi_x, dx)) / w_sum
        dcy = float(np.dot(wi_y, dy)) / w_sum
        cx_raw = cx + 0.5 * dcx
        cy_raw = cy + 0.5 * dcy
        if not fallback_on_failure and (abs(cx_raw) > shift_limit or abs(cy_raw) > shift_limit):
            return _NAN_MOMENTS
        cx_new = float(np.clip(cx_raw, -shift_limit, shift_limit))
        cy_new = float(np.clip(cy_raw, -shift_limit, shift_limit))

        cxx = float(np.dot(wi_x, dx2)) / w_sum - dcx * dcx
        cyy = float(np.dot(wi_y, dy2)) / w_sum - dcy * dcy
        cxy = float(np.dot(dy, wi @ dx)) / w_sum - dcx * dcy

        # Damped factor-of-2 covariance update: 0.5 * M + 0.5 * (2.0 * Cov(WI)).
        mxx_new = 0.5 * mxx + cxx
        myy_new = 0.5 * myy + cyy
        mxy_new = 0.5 * mxy + cxy

        det_new = mxx_new * myy_new - mxy_new * mxy_new
        if not (
            math.isfinite(det_new)
            and mxx_new > 0.0
            and myy_new > 0.0
            and det_new > _MIN_DET
            and mxx_new * myy_new > _POSDEF_FACTOR * mxy_new * mxy_new
        ):
            return _fallback_moments(arr) if fallback_on_failure else _NAN_MOMENTS

        delta = max(
            abs(cx_new - cx),
            abs(cy_new - cy),
            abs(mxx_new - mxx) / mxx,
            abs(myy_new - myy) / myy,
            abs(mxy_new - mxy) / math.sqrt(mxx * myy),
        )
        cx, cy, mxx, myy, mxy, det = cx_new, cy_new, mxx_new, myy_new, mxy_new, det_new
        if delta < tol:
            return (cx, cy, mxx, myy, mxy)

    return _fallback_moments(arr) if fallback_on_failure else _NAN_MOMENTS


def measure_psf_trace_sigma(kernel: NDArray[np.float64]) -> float:
    """Measure the PSF trace-radius sigma ``sqrt((ixx + iyy) / 2)`` in pixels.

    Parameters
    ----------
    kernel : numpy.ndarray of float64
        Non-empty finite 2D PSF kernel array of shape ``(ny, nx)``.

    Returns
    -------
    float
        Trace-radius sigma ``sqrt(0.5 * (ixx + iyy))`` [px] derived from
        :func:`measure_adaptive_moments`.

    Raises
    ------
    ValueError
        If ``kernel`` is not a non-empty 2D array or contains non-finite values.
    """
    _, _, ixx, iyy, _ = measure_adaptive_moments(kernel)
    return math.sqrt(0.5 * (ixx + iyy))


def _moments_det_sigma_px(ixx: float, iyy: float, ixy: float, pixel_scale: float) -> float:
    """Compute rotation-invariant PSF determinant radius ``det(M)**(1/4)`` [px] from moments."""
    return float(((ixx * iyy - ixy * ixy) ** 0.25) / pixel_scale)


def psf_det_sigma_px(psf_est: PSFModel, obs_idx: int, pixel_scale: float) -> float:
    """Compute the rotation-invariant PSF determinant radius ``det(M)**(1/4)`` in pixels.

    Parameters
    ----------
    psf_est : PSFModel
        Estimated PSF model providing celestial adaptive moments via
        ``psf_est.adaptive_moments(obs_idx)`` [arcsec^2].
    obs_idx : int
        Visit index into the survey's ``ObsTable``.
    pixel_scale : float
        Native detector pixel scale [arcsec / px].

    Returns
    -------
    float
        Rotation-invariant determinant sigma ``(ixx * iyy - ixy**2)**0.25 / pixel_scale``
        [px].
    """
    ixx, iyy, ixy = psf_est.adaptive_moments(obs_idx)
    return _moments_det_sigma_px(ixx, iyy, ixy, pixel_scale)


def detector_moments_to_sky(
    ixx_f: float,
    iyy_f: float,
    ixy_f: float,
    *,
    pixel_scale: float,
    rotation_deg: float,
) -> tuple[float, float, float]:
    """Transform detector-frame second moments [px^2] to celestial ``(East, North)`` [arcsec^2].

    Applies ``pixel_scale**2 * R(-rotation_deg) @ M_det @ R(-rotation_deg).T`` using the
    East-of-North convention of :func:`emulynx.sampler.rotate_tangent_to_frame`.

    Parameters
    ----------
    ixx_f, iyy_f, ixy_f : float
        Adaptive second moments ``(Ixx, Iyy, Ixy)`` in the detector frame [px^2].
    pixel_scale : float
        Native detector pixel scale [arcsec / px].
    rotation_deg : float
        East-of-North rotation angle of the detector frame relative to celestial
        ``(East, North)`` [deg].

    Returns
    -------
    tuple[float, float, float]
        Celestial ``(ixx, iyy, ixy)`` second moments [arcsec^2], or
        ``(nan, nan, nan)`` if any input moment is non-finite.
    """
    if not (math.isfinite(ixx_f) and math.isfinite(iyy_f) and math.isfinite(ixy_f)):
        return (np.nan, np.nan, np.nan)
    rad = math.radians(rotation_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    ps2 = pixel_scale * pixel_scale
    ixx = ps2 * (c * c * ixx_f + s * s * iyy_f + 2.0 * c * s * ixy_f)
    iyy = ps2 * (s * s * ixx_f + c * c * iyy_f - 2.0 * c * s * ixy_f)
    ixy = ps2 * (c * s * (iyy_f - ixx_f) + (c * c - s * s) * ixy_f)
    return (ixx, iyy, ixy)
