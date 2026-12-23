"""LSST pixel-domain difference-image measurement stage, helpers, and schema constants."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import require_float, series_to_int64
from ...images._moments import _moments_det_sigma_px, detector_moments_to_sky, measure_adaptive_moments
from ...images._photometry import (
    evaluate_psf_photometry,
    naive_circular_aperture_flux,
    prepare_psf_stamp,
)
from ...images.psf import psf_native_half_width, render_native_psf_stamp
from ...stages import MeasurementStage
from ...workspace import _DETECTION_FLOAT_COLUMNS, ColumnSpec, _replace_frame_columns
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

_FLOAT_OUT_COLUMNS: tuple[str, ...] = (
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "ra_dec_cov",
    "flux",
    "fluxerr",
    "psf_chi2",
    "science_flux",
    "science_fluxerr",
    "template_flux",
    "template_fluxerr",
    "ap_flux",
    "ap_fluxerr",
    "ixx",
    "iyy",
    "ixy",
    "_centroid_x_g",
    "_centroid_y_g",
)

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
            cols[col] = _EMPTY_PIXEL_MEAS_TEMPLATE[col]
        else:
            cols[col] = dets[col].take([]).reset_index(drop=True)
    for col in _EMPTY_PIXEL_MEAS_TEMPLATE.columns:
        if col not in cols:
            cols[col] = _EMPTY_PIXEL_MEAS_TEMPLATE[col]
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


def _finalize_visit_columns(
    dets: pd.DataFrame,
    floats: dict[str, NDArray[np.float64]],
    psf_moments: tuple[float, float, float],
    bbox_vals: NDArray[np.int32],
    bbox_mask: NDArray[np.bool_],
    psf_ndata: NDArray[np.int32],
) -> dict[str, Any]:
    """Assemble final per-visit column arrays in canonical schema order."""
    n = len(dets)
    ixx_psf, iyy_psf, ixy_psf = psf_moments
    snr_arr = (
        dets["snr"].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        if "snr" in dets.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    extras: dict[str, Any] = {
        "snr": snr_arr,
        "ixx_psf": np.full(n, float(ixx_psf), dtype=np.float64),
        "iyy_psf": np.full(n, float(iyy_psf), dtype=np.float64),
        "ixy_psf": np.full(n, float(ixy_psf), dtype=np.float64),
        "bbox_size": pd.arrays.IntegerArray(bbox_vals, bbox_mask, copy=False),
        "psf_ndata": pd.arrays.IntegerArray(psf_ndata, np.zeros(n, dtype=np.bool_), copy=False),
    }
    return {col: floats[col] if col in floats else extras[col] for col in _PIXEL_MEASUREMENT_COLUMN_DTYPES}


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
    psf_sigma_px = _moments_det_sigma_px(ixx_psf, iyy_psf, ixy_psf, diff_plane.pixel_scale)
    half_width = psf_native_half_width(psf_est, obs_idx, rotation=diff_plane.rotation)
    psf_kernel = render_native_psf_stamp(
        psf_est, obs_idx, diff_plane.pixel_scale, half_width=half_width, rotation=diff_plane.rotation
    )
    peak_i, peak_j, is_neg = _resolve_initial_peaks_and_polarity(dets, diff_plane, psf_kernel)
    fp_arrays = _extract_fp_bounds(dets)

    n = len(dets)
    buf = np.empty((len(_FLOAT_OUT_COLUMNS), n), dtype=np.float64)
    floats = dict(zip(_FLOAT_OUT_COLUMNS, buf, strict=True))
    psf_ndata = np.empty(n, dtype=np.int32)
    bbox_vals = np.zeros(n, dtype=np.int32)
    bbox_mask = np.ones(n, dtype=np.bool_)
    origin_i, origin_j = diff_plane.origin_i, diff_plane.origin_j

    for k in range(n):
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
            is_negative=bool(is_neg[k]),
            max_shift=max_shift,
            fp_bounds_global=fp_bounds,
        )
        ra_k, dec_k, ra_err_k, dec_err_k, cov_k = propagate_pixel_covariance_to_sky(
            diff_plane, x_c, y_c, x_err, y_err
        )
        floats["ra"][k], floats["dec"][k] = ra_k, dec_k
        floats["ra_err"][k], floats["dec_err"][k], floats["ra_dec_cov"][k] = ra_err_k, dec_err_k, cov_k
        x_g, y_g = x_c + origin_i, y_c + origin_j
        floats["_centroid_x_g"][k], floats["_centroid_y_g"][k] = x_g, y_g
        placement = prepare_psf_stamp(psf_est, obs_idx, diff_plane, x_c, y_c, half_width=half_width)
        psf_ndata[k] = placement.ndata
        f_k, fe_k, chi2_k = evaluate_psf_photometry(diff_plane, placement, compute_chi2=True)
        floats["flux"][k], floats["fluxerr"][k], floats["psf_chi2"][k] = f_k, fe_k, chi2_k
        floats["science_flux"][k], floats["science_fluxerr"][k], _ = evaluate_psf_photometry(
            sci_plane, placement
        )
        floats["template_flux"][k], floats["template_fluxerr"][k], _ = evaluate_psf_photometry(
            tmpl_plane, placement
        )
        floats["ap_flux"][k], floats["ap_fluxerr"][k] = naive_circular_aperture_flux(
            diff_plane, x_c, y_c, aperture_radius
        )
        ixx_k, iyy_k, ixy_k = _measure_object_moments_sky(
            diff_plane, x_c, y_c, half_width=half_width, psf_sigma_px=psf_sigma_px, negate=f_k < 0.0
        )
        floats["ixx"][k], floats["iyy"][k], floats["ixy"][k] = ixx_k, iyy_k, ixy_k
        if fp_bounds is not None:
            bbox_vals[k] = _compute_bbox_size(x_g, y_g, *fp_bounds)
            bbox_mask[k] = False

    return _finalize_visit_columns(dets, floats, (ixx_psf, iyy_psf, ixy_psf), bbox_vals, bbox_mask, psf_ndata)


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
        work["detections"] = _replace_frame_columns(dets, measured, target_index=pd.RangeIndex(len(dets)))
