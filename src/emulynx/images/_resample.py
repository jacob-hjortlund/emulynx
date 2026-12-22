"""Pure-NumPy 2D separable Lanczos3 image and normalized-L3^2 variance resampling."""

from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "LANCZOS3_BORDER_PX",
    "lanczos3_resample",
    "lanczos3_resample_with_variance",
]

LANCZOS3_BORDER_PX: int = 3
_LANCZOS3_OFFSETS: NDArray[np.int64] = np.arange(-2, 4, dtype=np.int64)
_LANCZOS3_OFFSETS.flags.writeable = False


def _lanczos3_weights_1d(frac: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute normalized 6-tap Lanczos3 weights for fractional offsets in [0, 1)."""
    t = frac[..., None] - _LANCZOS3_OFFSETS
    w = np.where(np.abs(t) < LANCZOS3_BORDER_PX, np.sinc(t) * np.sinc(t / LANCZOS3_BORDER_PX), 0.0)
    w /= np.sum(w, axis=-1, keepdims=True)
    return np.asarray(w, dtype=np.float64)


@overload
def _lanczos3_eval(
    image: NDArray[np.float64],
    j_coords: NDArray[np.float64],
    i_coords: NDArray[np.float64],
    *,
    variance: None = None,
) -> tuple[NDArray[np.float64], None]: ...


@overload
def _lanczos3_eval(
    image: NDArray[np.float64],
    j_coords: NDArray[np.float64],
    i_coords: NDArray[np.float64],
    *,
    variance: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


def _lanczos3_eval(
    image: NDArray[np.float64],
    j_coords: NDArray[np.float64],
    i_coords: NDArray[np.float64],
    *,
    variance: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Evaluate zero-padded 2D separable Lanczos3 image and optional normalized-L3^2 variance."""
    image_arr = np.asarray(image, dtype=np.float64)
    if image_arr.ndim != 2:
        raise ValueError(f"Expected a 2D image array, got shape {image_arr.shape}.")

    j_arr = np.asarray(j_coords, dtype=np.float64)
    i_arr = np.asarray(i_coords, dtype=np.float64)
    if j_arr.shape != i_arr.shape:
        raise ValueError(f"j_coords shape {j_arr.shape} does not match i_coords shape {i_arr.shape}.")

    var_arr: NDArray[np.float64] | None = None
    if variance is not None:
        var_arr = np.asarray(variance, dtype=np.float64)
        if var_arr.shape != image_arr.shape:
            raise ValueError(f"variance shape {var_arr.shape} does not match image shape {image_arr.shape}.")

    ny, nx = image_arr.shape
    out_img = np.zeros(j_arr.shape, dtype=np.float64)
    out_var = np.zeros(j_arr.shape, dtype=np.float64) if var_arr is not None else None
    if ny == 0 or nx == 0 or j_arr.size == 0:
        return out_img, out_var

    j0 = np.floor(j_arr).astype(np.int64)
    i0 = np.floor(i_arr).astype(np.int64)
    wy = _lanczos3_weights_1d(j_arr - j0)
    wx = _lanczos3_weights_1d(i_arr - i0)

    jj = j0[..., None] + _LANCZOS3_OFFSETS
    ii = i0[..., None] + _LANCZOS3_OFFSETS
    vy = (jj >= 0) & (jj < ny)
    vx = (ii >= 0) & (ii < nx)
    jj_c = np.clip(jj, 0, ny - 1)
    ii_c = np.clip(ii, 0, nx - 1)

    wy_var: NDArray[np.float64] | None = None
    wx_var: NDArray[np.float64] | None = None
    if out_var is not None:
        wy_var = wy * wy
        wy_var /= np.sum(wy_var, axis=-1, keepdims=True)
        wx_var = wx * wx
        wx_var /= np.sum(wx_var, axis=-1, keepdims=True)

    # Accumulate row-by-row over the 6 taps to avoid allocating a (..., 6, 6) temporary.
    for a in range(_LANCZOS3_OFFSETS.shape[0]):
        ja = jj_c[..., a, None]
        mask_a = vy[..., a, None] & vx
        row_img = np.where(mask_a, image_arr[ja, ii_c], 0.0)
        out_img += np.sum(row_img * wx, axis=-1) * wy[..., a]
        if var_arr is not None and out_var is not None and wy_var is not None and wx_var is not None:
            row_var = np.where(mask_a, var_arr[ja, ii_c], 0.0)
            out_var += np.sum(row_var * wx_var, axis=-1) * wy_var[..., a]

    return out_img, out_var


def lanczos3_resample(
    image: NDArray[np.float64],
    j_coords: NDArray[np.float64],
    i_coords: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Resample a 2D image with zero-padded separable Lanczos3 interpolation.

    Parameters
    ----------
    image : numpy.ndarray of float64
        Input 2D image array of shape ``(ny, nx)``. Signed values (including negative
        wings or ringing lobes) are preserved without clipping.
    j_coords : numpy.ndarray of float64
        Input row coordinates (in pixels) at which to sample ``image``.
    i_coords : numpy.ndarray of float64
        Input column coordinates (in pixels), matching the shape of ``j_coords``.

    Returns
    -------
    numpy.ndarray of float64
        Resampled image with shape ``j_coords.shape``. Coordinates whose taps fall
        outside ``[0, ny) x [0, nx)`` treat out-of-bounds pixels strictly as ``0.0``.

    Raises
    ------
    ValueError
        If ``image`` is not 2D or ``j_coords.shape != i_coords.shape``.
    """
    out_img, _ = _lanczos3_eval(image, j_coords, i_coords)
    return out_img


def lanczos3_resample_with_variance(
    image: NDArray[np.float64],
    variance: NDArray[np.float64],
    j_coords: NDArray[np.float64],
    i_coords: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Resample a 2D image and propagate variance with normalized L3^2 weights.

    The image is interpolated with separable Lanczos3 weights ``w`` (preserving signed
    ringing lobes), and the variance is propagated with separable normalized squared
    weights ``w^2 / sum(w^2)`` so non-negative input variances remain non-negative and
    flat background variances are preserved without sub-pixel phase banding.

    Parameters
    ----------
    image : numpy.ndarray of float64
        Input 2D image array of shape ``(ny, nx)``.
    variance : numpy.ndarray of float64
        Input 2D variance array matching ``image.shape``.
    j_coords : numpy.ndarray of float64
        Input row coordinates (in pixels) at which to sample.
    i_coords : numpy.ndarray of float64
        Input column coordinates (in pixels), matching the shape of ``j_coords``.

    Returns
    -------
    tuple[numpy.ndarray of float64, numpy.ndarray of float64]
        Pair ``(resampled_image, resampled_variance)``, each of shape ``j_coords.shape``.
        ``resampled_image`` is bit-identical to :func:`lanczos3_resample`. Out-of-bounds
        taps are treated strictly as ``0.0``.

    Raises
    ------
    ValueError
        If ``image`` is not 2D, ``j_coords.shape != i_coords.shape``, or
        ``variance.shape != image.shape``.
    """
    return _lanczos3_eval(image, j_coords, i_coords, variance=variance)
