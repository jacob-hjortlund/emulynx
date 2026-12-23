"""Shared iterative Gaussian-weighted adaptive moments for PSF and stamp measurement."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "measure_adaptive_moments",
    "measure_psf_trace_sigma",
]

_MIN_DET: float = 1e-12
_MIN_FALLBACK_VAR: float = 1e-4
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
    iteration exhausts ``max_iter`` without reaching ``tol``, returns a deterministic
    isotropic fallback ``(0.0, 0.0, sig2, sig2, 0.0)`` with
    ``sig2 = max((sum(I)**2 / sum(I**2)) / (4 * pi), 1e-4)`` (or ``1.0`` when
    ``sum(I**2) == 0`` or ``sum(I) == 0``).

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

    Returns
    -------
    tuple[float, float, float, float, float]
        ``(cx, cy, ixx, iyy, ixy)`` where ``(cx, cy)`` is the centroid offset [px]
        relative to the stamp center ``((nx - 1) / 2, (ny - 1) / 2)`` (which equals
        ``(nx // 2, ny // 2)`` for odd-sized stamps) and ``(ixx, iyy, ixy)`` are the
        adaptive second moments [px^2].

    Raises
    ------
    ValueError
        If ``stamp`` is not a non-empty 2D array or contains non-finite values.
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
    if not math.isfinite(init_var):
        init_var = 4.0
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
            return _fallback_moments(arr)
        wi_y = np.sum(wi, axis=1)

        dcx = float(np.dot(wi_x, dx)) / w_sum
        dcy = float(np.dot(wi_y, dy)) / w_sum
        cx_new = float(np.clip(cx + 0.5 * dcx, -shift_limit, shift_limit))
        cy_new = float(np.clip(cy + 0.5 * dcy, -shift_limit, shift_limit))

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
            return _fallback_moments(arr)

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

    return _fallback_moments(arr)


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
