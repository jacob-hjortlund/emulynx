"""Closed-form circular-Gaussian tabular measurement stage ``GaussianMeasurement``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree
from scipy.stats import ncx2

from .._validation import require_float
from ..sampler import _TABULAR_DRAW_KEY_COLUMNS, _extract_sky_coords, _resolve_tabular_draw_keys
from ..stages import MeasurementStage
from ..workspace import Workspace
from ._common import (
    APERTURE_NOISE_DRAW_NAME,
    MOMENT_NOISE_DRAW_NAME,
    _check_tabular_compatibility,
    _empty_tabular_detections_frame,
    _eval_flux_map_derivatives,
    _extract_visit_positive_components,
    _require_tabular_visit,
    _sigma_f_array,
    _sigma_f_scalar,
    _sym2x2_eigh,
)

__all__ = [
    "GaussianMeasurement",
]

_ADAPTIVE_MOMENT_MAX_ITER: int = 100
_ADAPTIVE_MOMENT_TOL: float = 1e-6
_ADAPTIVE_MOMENT_MAX_WALK_NSIGMA: float = 5.0
_APERTURE_TAIL_NSIGMA: float = 12.0
_APERTURE_DIRECT_MAX_PAIRS: int = 64
_SQRT2: float = math.sqrt(2.0)

_MEASUREMENT_FLOAT_COLUMNS: tuple[str, ...] = (
    "ra_err",
    "dec_err",
    "flux",
    "fluxerr",
    "snr",
    "ap_flux",
    "ap_fluxerr",
    "ixx",
    "iyy",
    "ixy",
    "ixx_psf",
    "iyy_psf",
    "ixy_psf",
)


def _enclosed_fraction(
    d_vals: NDArray[np.float64],
    *,
    r_norm: float,
    r2: float,
    a_corr: float,
) -> NDArray[np.float64]:
    """Compute circular-aperture enclosed PSF fraction for normalized offsets ``d / sigma``."""
    enclosed = np.empty(d_vals.shape, dtype=np.float64)
    is_zero = d_vals == 0.0
    is_outer = (~is_zero) & ((d_vals - r_norm) > _APERTURE_TAIL_NSIGMA)
    is_inner = (~is_zero) & (~is_outer) & ((r_norm - d_vals) > _APERTURE_TAIL_NSIGMA)
    is_mid = ~(is_zero | is_outer | is_inner)
    enclosed[is_zero] = a_corr
    enclosed[is_outer] = 0.0
    enclosed[is_inner] = 1.0
    if bool(np.any(is_mid)):
        d_mid = d_vals[is_mid]
        enclosed[is_mid] = np.clip(ncx2.cdf(r2, 2.0, d_mid * d_mid), 0.0, 1.0)
    return enclosed


def _compute_position_errors(
    hxx: NDArray[np.float64],
    hyy: NDArray[np.float64],
    hxy: NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    *,
    sigma: float,
    max_shift_arcsec: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute Hessian Cramér-Rao ``(ra_err, dec_err)`` [arcsec] with singular-axis saturation."""
    n_det = hxx.size
    ra_err = np.empty(n_det, dtype=np.float64)
    dec_err = np.empty(n_det, dtype=np.float64)
    inv_sqrt2_sigma = 1.0 / (_SQRT2 * sigma)

    for m in range(n_det):
        scale = float(fluxerr[m]) * inv_sqrt2_sigma
        lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh(float(hxx[m]), float(hxy[m]), float(hyy[m]))
        if not (
            math.isfinite(scale)
            and math.isfinite(lam1)
            and math.isfinite(lam2)
            and math.isfinite(v1x)
            and math.isfinite(v1y)
            and math.isfinite(v2x)
            and math.isfinite(v2y)
        ):
            ra_err[m] = max_shift_arcsec
            dec_err[m] = max_shift_arcsec
            continue

        abs_l1 = abs(lam1)
        abs_l2 = abs(lam2)
        for axis, (v1a, v2a) in enumerate(((v1x, v2x), (v1y, v2y))):
            av1 = abs(v1a)
            av2 = abs(v2a)
            sat1 = (v1a != 0.0) and (scale * av1 >= max_shift_arcsec * abs_l1)
            sat2 = (v2a != 0.0) and (scale * av2 >= max_shift_arcsec * abs_l2)
            if sat1 or sat2:
                err_val = max_shift_arcsec
            else:
                t1 = 0.0 if v1a == 0.0 else scale * av1 / abs_l1
                t2 = 0.0 if v2a == 0.0 else scale * av2 / abs_l2
                err_val = min(math.hypot(t1, t2), max_shift_arcsec)
            if axis == 0:
                ra_err[m] = err_val
            else:
                dec_err[m] = err_val

    return ra_err, dec_err


def _compute_aperture_flux(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    *,
    sigma: float,
    aperture_radius_arcsec: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    fluxerr: NDArray[np.float64],
    n_val: NDArray[np.float64],
    xi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute correlated circular-aperture ``(ap_flux, ap_fluxerr)`` [nJy] with PSD variance cap."""
    n_det = cx.size
    r_norm = aperture_radius_arcsec / sigma
    r2 = r_norm * r_norm
    a_corr = -math.expm1(-0.5 * r2)
    f_ap0 = np.zeros(n_det, dtype=np.float64)

    if comp_flux.size > 0 and n_det > 0:
        if comp_flux.size * n_det <= _APERTURE_DIRECT_MAX_PAIRS:
            d_all = np.hypot(cx[:, None] - comp_x[None, :], cy[:, None] - comp_y[None, :]) / sigma
            terms = _enclosed_fraction(d_all, r_norm=r_norm, r2=r2, a_corr=a_corr) * comp_flux[None, :]
            if comp_flux.size == 1:
                f_ap0 = terms[:, 0]
            else:
                for m in range(n_det):
                    f_ap0[m] = math.fsum(terms[m].tolist())
        else:
            cutoff_nsigma = r_norm + _APERTURE_TAIL_NSIGMA
            query_rad = cutoff_nsigma * sigma * (1.0 + 1e-12)
            tree = cKDTree(np.column_stack((comp_x, comp_y)))
            neighbors_list = tree.query_ball_point(np.column_stack((cx, cy)), r=query_rad)
            for m, nbrs in enumerate(neighbors_list):
                if not nbrs:
                    continue
                idx = np.sort(np.asarray(nbrs, dtype=np.int64))
                d_vals = np.hypot(cx[m] - comp_x[idx], cy[m] - comp_y[idx]) / sigma
                enclosed = _enclosed_fraction(d_vals, r_norm=r_norm, r2=r2, a_corr=a_corr)
                f_ap0[m] = math.fsum((comp_flux[idx] * enclosed).tolist())

    sigma_0 = _sigma_f_scalar(sigma_f, 0.0)
    sigma_f_ap = _sigma_f_array(sigma_f, f_ap0)
    bg_scale = aperture_radius_arcsec / (2.0 * sigma)
    var_ap = (bg_scale * bg_scale) * (sigma_0 * sigma_0) + (sigma_f_ap * sigma_f_ap - sigma_0 * sigma_0)
    ap_fluxerr = np.sqrt(np.maximum(0.0, var_ap))

    shared_std = np.minimum(a_corr * fluxerr, ap_fluxerr)
    indep_std = np.sqrt(np.maximum(0.0, ap_fluxerr * ap_fluxerr - shared_std * shared_std))
    ap_flux = f_ap0 + shared_std * n_val + indep_std * xi
    return ap_flux, ap_fluxerr


def _compute_adaptive_moments(
    cx: float,
    cy: float,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
) -> tuple[float, float, float, float] | None:
    """Compute noise-free Gaussian-weighted adaptive moments ``(mxx, myy, mxy, f_m)`` or ``None``."""
    if comp_flux.size == 0:
        return None

    p = sigma * sigma
    max_walk = _ADAPTIVE_MOMENT_MAX_WALK_NSIGMA * sigma
    cw_x = float(cx)
    cw_y = float(cy)
    mxx = p
    myy = p
    mxy = 0.0
    converged = False

    for _ in range(_ADAPTIVE_MOMENT_MAX_ITER):
        pm_xx = p + mxx
        pm_yy = p + myy
        det_pm = pm_xx * pm_yy - mxy * mxy
        if not (math.isfinite(det_pm) and det_pm > 0.0):
            return None

        inv_det = 1.0 / det_pm
        inv_xx = pm_yy * inv_det
        inv_yy = pm_xx * inv_det
        inv_xy = -mxy * inv_det

        # Displacement is strictly component minus weight centroid (d_k = u_k - c_w).
        dx = comp_x - cw_x
        dy = comp_y - cw_y
        q = inv_xx * dx * dx + 2.0 * inv_xy * dx * dy + inv_yy * dy * dy
        a = comp_flux * np.exp(-0.5 * q)
        a_sum = float(np.sum(a))
        if not (math.isfinite(a_sum) and a_sum > 0.0):
            return None

        w_xx = mxx * inv_xx + mxy * inv_xy
        w_yy = mxy * inv_xy + myy * inv_yy
        w_off = 0.5 * ((mxx * inv_xy + mxy * inv_yy) + (mxy * inv_xx + myy * inv_xy))
        c_xx = p * w_xx
        c_yy = p * w_yy
        c_xy = p * w_off

        dmu_x = w_xx * dx + w_off * dy
        dmu_y = w_off * dx + w_yy * dy
        bar_x = float(np.sum(a * dmu_x)) / a_sum
        bar_y = float(np.sum(a * dmu_y)) / a_sum

        rx = dmu_x - bar_x
        ry = dmu_y - bar_y
        mxx_new = 2.0 * (c_xx + float(np.sum(a * rx * rx)) / a_sum)
        myy_new = 2.0 * (c_yy + float(np.sum(a * ry * ry)) / a_sum)
        mxy_new = 2.0 * (c_xy + float(np.sum(a * rx * ry)) / a_sum)

        if not (
            math.isfinite(bar_x)
            and math.isfinite(bar_y)
            and math.isfinite(mxx_new)
            and math.isfinite(myy_new)
            and math.isfinite(mxy_new)
        ):
            return None

        dm_frob = math.hypot(mxx_new - mxx, myy_new - myy, _SQRT2 * (mxy_new - mxy))
        tr_m = mxx + myy
        step_c = math.hypot(bar_x, bar_y)
        cw_x += bar_x
        cw_y += bar_y
        mxx, myy, mxy = mxx_new, myy_new, mxy_new
        if math.hypot(cw_x - cx, cw_y - cy) > max_walk:
            return None

        if step_c <= _ADAPTIVE_MOMENT_TOL * sigma and dm_frob <= _ADAPTIVE_MOMENT_TOL * tr_m:
            converged = True
            break

    if not converged:
        return None
    if not (math.isfinite(mxx) and math.isfinite(myy) and math.isfinite(mxy) and mxx > 0.0 and myy > 0.0):
        return None

    det_m = mxx * myy - mxy * mxy
    pm_xx = p + mxx
    pm_yy = p + myy
    det_pm = pm_xx * pm_yy - mxy * mxy
    if not (math.isfinite(det_m) and det_m > 0.0 and math.isfinite(det_pm) and det_pm > 0.0):
        return None

    inv_det = 1.0 / det_pm
    inv_xx = pm_yy * inv_det
    inv_yy = pm_xx * inv_det
    inv_xy = -mxy * inv_det
    dx = comp_x - cw_x
    dy = comp_y - cw_y
    q = inv_xx * dx * dx + 2.0 * inv_xy * dx * dy + inv_yy * dy * dy
    a_sum = float(np.sum(comp_flux * np.exp(-0.5 * q)))
    f_m = 2.0 * math.sqrt(det_m / det_pm) * a_sum
    if not (math.isfinite(f_m) and f_m > 0.0):
        return None
    return mxx, myy, mxy, f_m


class GaussianMeasurement(MeasurementStage):
    """Per-visit closed-form circular-Gaussian measurement stage.

    Populates PSF flux and uncertainty (``flux``, ``fluxerr`` [nJy], ``snr``
    [dimensionless]), Hessian Cramér-Rao astrometric errors (``ra_err``, ``dec_err``
    [arcsec]), correlated circular-aperture photometry (``ap_flux``, ``ap_fluxerr``
    [nJy]), Gaussian-weighted adaptive second moments with correlated Wishart-limit
    noise (``ixx``, ``iyy``, ``ixy`` [arcsec^2]), and exact circular PSF moments
    (``ixx_psf``, ``iyy_psf``, ``ixy_psf`` [arcsec^2]) for every detection row in
    ``work["detections"]``, while ensuring canonical tabular draw keys
    (``_draw_cell_i``, ``_draw_cell_j``, ``_draw_slot``) are validated or derived
    and persisted for downstream stages.

    Parameters
    ----------
    aperture_radius : float, optional
        Circular aperture radius in pixels (default ``12.0`` px, matching LSST
        12-pixel circular aperture photometry). Must be finite and strictly positive.
    max_centroid_shift : float, optional
        Upper saturation cap on per-axis position uncertainty in pixels (default
        ``5.0`` px). Must be finite and strictly positive.

    Raises
    ------
    ValueError
        If ``aperture_radius`` or ``max_centroid_shift`` is boolean, non-finite,
        or non-positive.

    Notes
    -----
    Adaptive-moment fixed-point iteration aborts to ``NaN`` if the weight centroid
    walks more than ``5 * sigma`` from the measured detection centroid (preventing
    extreme-offset or low-S/N detections from acquiring moments of unrelated distant
    sources). The convergence tolerance (``1e-6``) bounds per-iteration step size.
    """

    reads_columns: Mapping[str, tuple[str, ...]] = {"detections": ("ra", "dec")}
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": (
            *MeasurementStage.provides_columns["detections"],
            "_draw_cell_i",
            "_draw_cell_j",
            "_draw_slot",
        )
    }

    def __init__(
        self,
        aperture_radius: float = 12.0,
        max_centroid_shift: float = 5.0,
    ) -> None:
        self.aperture_radius = require_float(
            aperture_radius, name="aperture_radius", min_val=0.0, strict_min=True
        )
        self.max_centroid_shift = require_float(
            max_centroid_shift, name="max_centroid_shift", min_val=0.0, strict_min=True
        )

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Verify that ``survey_info`` has valid PSF metadata and a deterministic noise model.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Unused square cutout width [px] from the ``Stage`` protocol.
        output_path : pathlib.Path, optional
            Unused output directory from the ``Stage`` protocol.
        group_cols : mapping of str to str, optional
            Unused grouping column mapping from the ``Stage`` protocol.
        class_labels : sequence of str, optional
            Unused active class labels from the ``Stage`` protocol.

        Raises
        ------
        CompatibilityError
            If ``survey_info`` lacks valid pointing/pixel-scale/PSF metadata or a
            deterministic, elementwise, strictly positive, monotonic ``FluxNoiseModel``.

        Notes
        -----
        Determinism, elementwise independence, and physical monotonicity are probed on
        representative visits (first, middle, last) and fluxes ``(0, 100, 10_000)`` nJy,
        alongside an all-visit zero-flux positivity check. Finite probes cannot
        mathematically prove global behavior of arbitrary custom noise models; runtime
        helpers continue validating finiteness and strict positivity on every call.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        _check_tabular_compatibility(survey_info, stage_name="GaussianMeasurement")

    def run(self, work: Workspace) -> None:
        """Measure PSF flux, astrometric errors, aperture flux, and moments on ``work["detections"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``components``, ``detections``,
            and visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` lacks valid PSF width, pixel scale, rotation, or ``sigma_f``.
        ValueError
            If ``work["detections"]`` supplies a partial draw-key triplet, null or
            non-integer draw keys, duplicate draw keys, or duplicate coordinates in a
            keyless custom detection table.
        """
        visit, sigma, sigma_f = _require_tabular_visit(work, stage_name="GaussianMeasurement")
        detections = work["detections"]
        if detections is None:
            work["detections"] = _empty_tabular_detections_frame()
            return
        if len(detections) == 0:
            out = detections.reset_index(drop=True)
            for col in _MEASUREMENT_FLOAT_COLUMNS:
                out[col] = pd.Series([], dtype=np.float64)
            for col in _TABULAR_DRAW_KEY_COLUMNS:
                out[col] = pd.Series([], dtype=np.int64)
            work["detections"] = out
            return

        det_df = detections.reset_index(drop=True)
        comp_x, comp_y, comp_flux = _extract_visit_positive_components(work, obs_idx=visit.obs_idx)
        det_ra, det_dec = _extract_sky_coords(det_df, context="Detections")
        cx, cy = work.sampler.sky_to_tangent(det_ra, det_dec, visit.obs_idx)

        cell_i, cell_j, slot, _ = _resolve_tabular_draw_keys(
            det_df,
            sampler=work.sampler,
            obs_idx=visit.obs_idx,
            psf_sigma=sigma,
            cx=cx,
            cy=cy,
        )
        det_df["_draw_cell_i"] = cell_i
        det_df["_draw_cell_j"] = cell_j
        det_df["_draw_slot"] = slot

        # 1. PSF flux, error, and unsigned SNR at measured detection centroids.
        f0, _, _, hxx, hyy, hxy = _eval_flux_map_derivatives(cx, cy, comp_x, comp_y, comp_flux, sigma)
        fluxerr = _sigma_f_array(sigma_f, f0)
        n_val = work.sampler.noise_field_tangent(cx, cy, visit.obs_idx)
        flux = f0 + fluxerr * n_val
        snr = np.abs(flux / fluxerr)

        # 2. Cramér-Rao astrometric uncertainty [arcsec] with singular-Hessian saturation.
        max_shift_arcsec = self.max_centroid_shift * visit.pixel_scale
        ra_err, dec_err = _compute_position_errors(
            hxx,
            hyy,
            hxy,
            fluxerr,
            sigma=sigma,
            max_shift_arcsec=max_shift_arcsec,
        )

        # 3. Correlated circular-aperture flux and uncertainty [nJy].
        ap_radius_arcsec = self.aperture_radius * visit.pixel_scale
        xi = work.sampler._normal(APERTURE_NOISE_DRAW_NAME, visit.obs_idx, cell_i, cell_j, slot)
        ap_flux, ap_fluxerr = _compute_aperture_flux(
            cx,
            cy,
            comp_x,
            comp_y,
            comp_flux,
            sigma=sigma,
            aperture_radius_arcsec=ap_radius_arcsec,
            sigma_f=sigma_f,
            fluxerr=fluxerr,
            n_val=n_val,
            xi=xi,
        )

        # 4. Adaptive second moments [arcsec^2] with Wishart-limit noise and exact PSF moments.
        n_det = cx.size
        ixx = np.full(n_det, np.nan, dtype=np.float64)
        iyy = np.full(n_det, np.nan, dtype=np.float64)
        ixy = np.full(n_det, np.nan, dtype=np.float64)
        ixx_psf = np.full(n_det, sigma * sigma, dtype=np.float64)
        iyy_psf = np.full(n_det, sigma * sigma, dtype=np.float64)
        ixy_psf = np.zeros(n_det, dtype=np.float64)

        if comp_flux.size > 0:
            mxx_arr = np.empty(n_det, dtype=np.float64)
            myy_arr = np.empty(n_det, dtype=np.float64)
            mxy_arr = np.empty(n_det, dtype=np.float64)
            fm_arr = np.empty(n_det, dtype=np.float64)
            valid = np.zeros(n_det, dtype=np.bool_)

            for m in range(n_det):
                res = _compute_adaptive_moments(float(cx[m]), float(cy[m]), comp_x, comp_y, comp_flux, sigma)
                if res is not None:
                    mxx_arr[m], myy_arr[m], mxy_arr[m], fm_arr[m] = res
                    valid[m] = True

            if bool(np.any(valid)):
                valid_idx = np.flatnonzero(valid)
                z_mom = work.sampler._normal(
                    MOMENT_NOISE_DRAW_NAME,
                    visit.obs_idx,
                    cell_i[valid_idx, None],
                    cell_j[valid_idx, None],
                    slot[valid_idx, None],
                    np.array([0, 1, 2], dtype=np.int64)[None, :],
                )
                sigma_fm = _sigma_f_array(sigma_f, fm_arr[valid_idx])
                for k_pos, m in enumerate(valid_idx.tolist()):
                    mxx = float(mxx_arr[m])
                    myy = float(myy_arr[m])
                    mxy = float(mxy_arr[m])
                    f_m = float(fm_arr[m])
                    det_m = mxx * myy - mxy * mxy
                    nu = (f_m / float(sigma_fm[k_pos])) * (sigma / (det_m**0.25))
                    if not (math.isfinite(nu) and nu > 0.0):
                        continue

                    l00 = math.sqrt(mxx)
                    l10 = mxy / l00
                    l11 = math.sqrt(det_m) / l00
                    e00 = _SQRT2 * float(z_mom[k_pos, 0])
                    e11 = _SQRT2 * float(z_mom[k_pos, 1])
                    e01 = float(z_mom[k_pos, 2])

                    t00 = l00 * e00
                    t01 = l00 * e01
                    t10 = l10 * e00 + l11 * e01
                    t11 = l10 * e01 + l11 * e11

                    fac = 2.0 / nu
                    ixx_val = mxx + fac * (t00 * l00)
                    ixy_val = mxy + fac * (t00 * l10 + t01 * l11)
                    iyy_val = myy + fac * (t10 * l10 + t11 * l11)
                    if (
                        math.isfinite(ixx_val)
                        and math.isfinite(iyy_val)
                        and math.isfinite(ixy_val)
                        and ixx_val > 0.0
                        and iyy_val > 0.0
                        and (ixx_val * iyy_val - ixy_val * ixy_val) > 0.0
                    ):
                        ixx[m] = ixx_val
                        iyy[m] = iyy_val
                        ixy[m] = ixy_val

        det_df["ra_err"] = ra_err
        det_df["dec_err"] = dec_err
        det_df["flux"] = flux
        det_df["fluxerr"] = fluxerr
        det_df["snr"] = snr
        det_df["ap_flux"] = ap_flux
        det_df["ap_fluxerr"] = ap_fluxerr
        det_df["ixx"] = ixx
        det_df["iyy"] = iyy
        det_df["ixy"] = ixy
        det_df["ixx_psf"] = ixx_psf
        det_df["iyy_psf"] = iyy_psf
        det_df["ixy_psf"] = ixy_psf
        work["detections"] = det_df
