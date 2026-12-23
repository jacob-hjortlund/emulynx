"""LSST pixel-domain difference-image measurement helpers and schema constants."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import series_to_int64
from ...images._moments import detector_moments_to_sky, measure_adaptive_moments
from ...workspace import _DETECTION_FLOAT_COLUMNS, ColumnSpec

if TYPE_CHECKING:
    from ...images.grid import ImagePlane

_STAGE_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("bbox_size", "detection", pd.Int32Dtype()),
    ColumnSpec("psf_chi2", "detection", np.float64),
    ColumnSpec("psf_ndata", "detection", pd.Int32Dtype()),
    ColumnSpec("science_flux", "detection", np.float64),
    ColumnSpec("science_fluxerr", "detection", np.float64),
    ColumnSpec("template_flux", "detection", np.float64),
    ColumnSpec("template_fluxerr", "detection", np.float64),
    ColumnSpec("ra_dec_cov", "detection", np.float64),
)

_INTERNAL_CENTROID_COLUMNS: tuple[str, ...] = ("_centroid_x_g", "_centroid_y_g")

_PIXEL_MEASUREMENT_COLUMN_DTYPES: dict[str, Any] = {
    **dict.fromkeys(_DETECTION_FLOAT_COLUMNS, np.dtype(np.float64)),
    **{spec.name: spec.dtype for spec in _STAGE_COLUMNS},
    **dict.fromkeys(_INTERNAL_CENTROID_COLUMNS, np.dtype(np.float64)),
}

_EMPTY_PIXEL_MEAS_TEMPLATE: pd.DataFrame = pd.DataFrame(
    {col: pd.Series([], dtype=dtype) for col, dtype in _PIXEL_MEASUREMENT_COLUMN_DTYPES.items()},
    index=pd.RangeIndex(0),
)


def _compute_bbox_size(
    x_g: float,
    y_g: float,
    fp_min_i: int,
    fp_max_i: int,
    fp_min_j: int,
    fp_max_j: int,
) -> int:
    """Compute LSST ``computeBBoxSizes`` square side length [px] in global coords."""
    width = fp_max_i - fp_min_i + 1
    height = fp_max_j - fp_min_j + 1
    max_size = 2 * max(width, height)
    raw = math.ceil(
        2.0
        * max(
            abs(fp_max_i - x_g),
            abs(fp_min_i - x_g),
            abs(fp_max_j - y_g),
            abs(fp_min_j - y_g),
        )
    )
    return int(min(raw, max_size))


def _measure_object_moments_sky(
    diff_plane: ImagePlane,
    x_c: float,
    y_c: float,
    *,
    half_width: int,
    psf_sigma_px: float,
    negate: bool,
) -> tuple[float, float, float]:
    """Measure adaptive moments around ``(x_c, y_c)`` inside ``valid_slices`` in celestial [arcsec^2]."""
    ix = math.floor(x_c + 0.5)
    iy = math.floor(y_c + 0.5)
    vj, vi = diff_plane.valid_slices
    j0, j1 = vj.start, vj.stop
    i0, i1 = vi.start, vi.stop
    h_mom = min(
        max(half_width, math.ceil(4.0 * psf_sigma_px)),
        ix - i0,
        i1 - 1 - ix,
        iy - j0,
        j1 - 1 - iy,
    )
    if h_mom < 2:
        return (np.nan, np.nan, np.nan)
    cutout = diff_plane.data[iy - h_mom : iy + h_mom + 1, ix - h_mom : ix + h_mom + 1]
    if negate:
        cutout = -cutout
    _, _, ixx_f, iyy_f, ixy_f = measure_adaptive_moments(cutout, fallback_on_failure=False)
    return detector_moments_to_sky(
        ixx_f,
        iyy_f,
        ixy_f,
        pixel_scale=diff_plane.pixel_scale,
        rotation_deg=diff_plane.rotation,
    )


def _resolve_initial_peaks_and_polarity(
    dets: pd.DataFrame,
    diff_plane: ImagePlane,
    psf_kernel: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Resolve image-local integer peaks and detection polarity, falling back to PSF correlation."""
    if "_peak_px_i" in dets.columns and "_peak_px_j" in dets.columns:
        peak_i = series_to_int64(dets["_peak_px_i"], name="_peak_px_i") - np.int64(diff_plane.origin_i)
        peak_j = series_to_int64(dets["_peak_px_j"], name="_peak_px_j") - np.int64(diff_plane.origin_j)
    else:
        ra = dets["ra"].to_numpy(dtype=np.float64, copy=False)
        dec = dets["dec"].to_numpy(dtype=np.float64, copy=False)
        px, py = diff_plane.sky_to_pixel(ra, dec)
        peak_i = np.floor(px + 0.5).astype(np.int64)
        peak_j = np.floor(py + 0.5).astype(np.int64)

    if "_peak_is_negative" in dets.columns:
        is_neg = np.asarray(dets["_peak_is_negative"].to_numpy(dtype=np.bool_, copy=True), dtype=np.bool_)
        return peak_i, peak_j, is_neg

    n_det = len(peak_i)
    is_neg = np.zeros(n_det, dtype=np.bool_)
    kh, kw = psf_kernel.shape
    hy, hx = kh // 2, kw // 2
    vj, vi = diff_plane.valid_slices
    j_lo, j_hi = vj.start, vj.stop
    i_lo, i_hi = vi.start, vi.stop
    data = diff_plane.data
    for idx in range(n_det):
        pi, pj = int(peak_i[idx]), int(peak_j[idx])
        sj0, si0 = pj - hy, pi - hx
        j0, j1 = max(sj0, j_lo), min(sj0 + kh, j_hi)
        i0, i1 = max(si0, i_lo), min(si0 + kw, i_hi)
        if j0 < j1 and i0 < i1:
            corr = float(np.sum(data[j0:j1, i0:i1] * psf_kernel[j0 - sj0 : j1 - sj0, i0 - si0 : i1 - si0]))
            is_neg[idx] = corr < 0.0
    return peak_i, peak_j, is_neg


def _empty_pixel_measurement_frame(dets: pd.DataFrame) -> pd.DataFrame:
    """Return a fresh 0-row measurement frame preserving ``dets`` columns and exact dtypes."""
    cols: dict[str, pd.Series] = {}
    for col in dets.columns:
        if col in _PIXEL_MEASUREMENT_COLUMN_DTYPES:
            cols[col] = _EMPTY_PIXEL_MEAS_TEMPLATE[col].copy(deep=True)
        else:
            cols[col] = dets[col].take([]).reset_index(drop=True)
    for col in _EMPTY_PIXEL_MEAS_TEMPLATE.columns:
        if col not in cols:
            cols[col] = _EMPTY_PIXEL_MEAS_TEMPLATE[col].copy(deep=True)
    return pd.DataFrame(cols, index=pd.RangeIndex(0), copy=True)
