"""LSST pixel-domain difference-image measurement stage, helpers, and schema constants."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import has_default_range_index, require_float, series_to_int64
from ...images._moments import detector_moments_to_sky, measure_adaptive_moments, psf_det_sigma_px
from ...images._photometry import (
    evaluate_psf_photometry,
    naive_circular_aperture_flux,
    prepare_psf_stamp,
)
from ...images.psf import psf_native_half_width, render_native_psf_stamp
from ...stages import MeasurementStage
from ...workspace import _DETECTION_FLOAT_COLUMNS, ColumnSpec
from ._centroid import propagate_pixel_covariance_to_sky, sdss_centroid_pixel

if TYPE_CHECKING:
    from ...images.grid import ImagePlane
    from ...workspace import PSFModel, Workspace

__all__ = ["PixelMeasurement"]

_FP_COLUMNS: tuple[str, ...] = ("_fp_min_i", "_fp_max_i", "_fp_min_j", "_fp_max_j")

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


def _extract_fp_bounds(
    dets: pd.DataFrame,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]] | None:
    """Extract global ``int64`` footprint bounding-box arrays when all ``_fp_*`` columns are present."""
    if not all(col in dets.columns for col in _FP_COLUMNS):
        return None
    return (
        series_to_int64(dets["_fp_min_i"], name="_fp_min_i"),
        series_to_int64(dets["_fp_max_i"], name="_fp_max_i"),
        series_to_int64(dets["_fp_min_j"], name="_fp_min_j"),
        series_to_int64(dets["_fp_max_j"], name="_fp_max_j"),
    )


def _measure_visit_rows(
    dets: pd.DataFrame,
    diff_plane: ImagePlane,
    sci_plane: ImagePlane,
    tmpl_plane: ImagePlane,
    psf_est: PSFModel,
    obs_idx: int,
    *,
    max_shift: float,
    aperture_radius: float,
) -> dict[str, Any]:
    """Run per-detection centroiding, triad PSF/aperture photometry, moments, and bbox sizing."""
    ixx_psf, iyy_psf, ixy_psf = psf_est.adaptive_moments(obs_idx)
    psf_sigma_px = psf_det_sigma_px(psf_est, obs_idx, diff_plane.pixel_scale)
    half_width = psf_native_half_width(psf_est, obs_idx, rotation=diff_plane.rotation)
    psf_kernel = render_native_psf_stamp(
        psf_est, obs_idx, diff_plane.pixel_scale, half_width=half_width, rotation=diff_plane.rotation
    )
    peak_i, peak_j, is_neg = _resolve_initial_peaks_and_polarity(dets, diff_plane, psf_kernel)
    fp_arrays = _extract_fp_bounds(dets)

    n = len(dets)
    buf = np.empty((19, n), dtype=np.float64)
    (
        ra,
        dec,
        ra_err,
        dec_err,
        ra_dec_cov,
        flux,
        fluxerr,
        psf_chi2,
        sci_flux,
        sci_fluxerr,
        tmpl_flux,
        tmpl_fluxerr,
        ap_flux,
        ap_fluxerr,
        ixx,
        iyy,
        ixy,
        cx_g,
        cy_g,
    ) = buf
    psf_ndata = np.empty(n, dtype=np.int32)
    bbox_vals = np.zeros(n, dtype=np.int32)
    bbox_mask = np.ones(n, dtype=np.bool_)
    origin_i, origin_j = diff_plane.origin_i, diff_plane.origin_j

    for k in range(n):
        neg_flag = bool(is_neg[k])
        fp_bounds = (
            None
            if fp_arrays is None
            else (int(fp_arrays[0][k]), int(fp_arrays[1][k]), int(fp_arrays[2][k]), int(fp_arrays[3][k]))
        )
        x_c, y_c, x_err, y_err = sdss_centroid_pixel(
            diff_plane,
            int(peak_i[k]),
            int(peak_j[k]),
            psf_kernel=psf_kernel,
            psf_sigma_px=psf_sigma_px,
            is_negative=neg_flag,
            max_shift=max_shift,
            fp_bounds_global=fp_bounds,
        )
        ra[k], dec[k], ra_err[k], dec_err[k], ra_dec_cov[k] = propagate_pixel_covariance_to_sky(
            diff_plane, x_c, y_c, x_err, y_err
        )
        x_g, y_g = x_c + origin_i, y_c + origin_j
        cx_g[k], cy_g[k] = x_g, y_g
        placement = prepare_psf_stamp(psf_est, obs_idx, diff_plane, x_c, y_c, half_width=half_width)
        psf_ndata[k] = placement.ndata
        f_k, fe_k, chi2_k = evaluate_psf_photometry(diff_plane, placement, compute_chi2=True)
        flux[k], fluxerr[k], psf_chi2[k] = f_k, fe_k, chi2_k
        sci_flux[k], sci_fluxerr[k], _ = evaluate_psf_photometry(sci_plane, placement)
        tmpl_flux[k], tmpl_fluxerr[k], _ = evaluate_psf_photometry(tmpl_plane, placement)
        ap_flux[k], ap_fluxerr[k] = naive_circular_aperture_flux(diff_plane, x_c, y_c, aperture_radius)
        negate = (math.isfinite(f_k) and f_k < 0.0) or (not math.isfinite(f_k) and neg_flag)
        ixx[k], iyy[k], ixy[k] = _measure_object_moments_sky(
            diff_plane, x_c, y_c, half_width=half_width, psf_sigma_px=psf_sigma_px, negate=negate
        )
        if fp_bounds is not None and math.isfinite(x_c) and math.isfinite(y_c):
            bbox_vals[k] = _compute_bbox_size(x_g, y_g, *fp_bounds)
            bbox_mask[k] = False

    snr_arr = (
        dets["snr"].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        if "snr" in dets.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    return {
        "ra": ra,
        "dec": dec,
        "ra_err": ra_err,
        "dec_err": dec_err,
        "flux": flux,
        "fluxerr": fluxerr,
        "snr": snr_arr,
        "ap_flux": ap_flux,
        "ap_fluxerr": ap_fluxerr,
        "ixx": ixx,
        "iyy": iyy,
        "ixy": ixy,
        "ixx_psf": np.full(n, float(ixx_psf), dtype=np.float64),
        "iyy_psf": np.full(n, float(iyy_psf), dtype=np.float64),
        "ixy_psf": np.full(n, float(ixy_psf), dtype=np.float64),
        "bbox_size": pd.arrays.IntegerArray(bbox_vals, bbox_mask, copy=False),
        "psf_chi2": psf_chi2,
        "psf_ndata": pd.arrays.IntegerArray(psf_ndata, np.zeros(n, dtype=np.bool_), copy=False),
        "science_flux": sci_flux,
        "science_fluxerr": sci_fluxerr,
        "template_flux": tmpl_flux,
        "template_fluxerr": tmpl_fluxerr,
        "ra_dec_cov": ra_dec_cov,
        "_centroid_x_g": cx_g,
        "_centroid_y_g": cy_g,
    }


def _build_measurement_frame(dets: pd.DataFrame, measured: dict[str, Any]) -> pd.DataFrame:
    """Combine preserved input columns and measured arrays into an isolated ``RangeIndex`` frame."""
    default_idx = has_default_range_index(dets.index)
    cols: dict[str, Any] = {}
    for col in dets.columns:
        if col in measured:
            continue
        ser = dets[col] if default_idx else dets[col].reset_index(drop=True)
        cols[col] = pd.Series(ser, dtype=object) if ser.dtype == object else ser
    cols.update(measured)
    return pd.DataFrame(cols, index=pd.RangeIndex(len(dets)), copy=True)


class PixelMeasurement(MeasurementStage):
    """LSST pixel-domain difference-image measurement stage.

    Refines each detection peak via LSST ``base_SdssCentroid``, propagates
    diagonal pixel centroid uncertainties through the local TAN Jacobian to
    celestial covariance, evaluates a single shared native PSF stamp placement
    across unmodified ``difference_image``, ``science_image``, and
    ``matched_template`` planes, measures naive circular aperture flux and
    object adaptive moments in celestial ``(East, North)`` coordinates, and
    computes ``computeBBoxSizes`` when footprint bounds are present.

    Parameters
    ----------
    max_centroid_shift : float, default 5.0
        Non-negative finite maximum radial centroid shift [px] from the initial
        peak before resetting coordinates to the peak pixel. Set to ``0.0`` to
        disable the shift cap.
    aperture_radius : float, default 12.0
        Strictly positive finite circular aperture radius [px] for naive
        whole-pixel aperture photometry.

    Raises
    ------
    ValueError
        If ``max_centroid_shift`` or ``aperture_radius`` is boolean, non-finite,
        or outside its valid range.

    Notes
    -----
    Input ``detections["snr"]`` emitted by :class:`~emulynx.surveys.lsst.PixelDetection`
    is preserved verbatim (never overwritten by ``abs(flux / fluxerr)``); when
    omitted by a minimal ``DetectionStage``, ``snr`` is populated with ``NaN``.
    Internal ``_centroid_x_g`` and ``_centroid_y_g`` [global px] are emitted
    for downstream cutout centering and stripped automatically during catalog
    assembly.
    """

    reads: tuple[str, ...] = (
        "detections",
        "psf",
        "difference_image",
        "science_image",
        "matched_template",
    )
    writes: tuple[str, ...] = ("detections",)
    columns: tuple[ColumnSpec, ...] = _STAGE_COLUMNS

    def __init__(
        self,
        *,
        max_centroid_shift: float = 5.0,
        aperture_radius: float = 12.0,
    ) -> None:
        self._max_centroid_shift = require_float(max_centroid_shift, name="max_centroid_shift", min_val=0.0)
        self._aperture_radius = require_float(
            aperture_radius, name="aperture_radius", min_val=0.0, strict_min=True
        )

    @property
    def max_centroid_shift(self) -> float:
        """Return the maximum radial centroid shift cap [px]."""
        return self._max_centroid_shift

    @property
    def aperture_radius(self) -> float:
        """Return the circular aperture photometry radius [px]."""
        return self._aperture_radius

    def run(self, work: Workspace) -> None:
        """Measure pixel-domain centroids, fluxes, moments, and bbox sizes on detections.

        Short-circuits to a typed empty frame without reading ``psf``,
        ``difference_image``, ``science_image``, or ``matched_template`` when
        ``detections`` is empty, and without reading ``psf``, ``science_image``,
        or ``matched_template`` when ``difference_image`` is ``None``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections``, ``psf``,
            ``difference_image``, ``science_image``, and ``matched_template``.
        """
        dets = work["detections"]
        if len(dets) == 0:
            work["detections"] = _empty_pixel_measurement_frame(dets)
            return
        diff_plane = work["difference_image"]
        if diff_plane is None:
            work["detections"] = _empty_pixel_measurement_frame(dets)
            return
        visit = work.visit
        assert visit is not None
        measured = _measure_visit_rows(
            dets,
            diff_plane,
            work["science_image"],
            work["matched_template"],
            work["psf"].estimated,
            visit.obs_idx,
            max_shift=self._max_centroid_shift,
            aperture_radius=self._aperture_radius,
        )
        work["detections"] = _build_measurement_frame(dets, measured)
