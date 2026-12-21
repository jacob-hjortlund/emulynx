"""Closed-form circular-Gaussian tabular measurement stage ``GaussianMeasurement``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree
from scipy.stats import ncx2

from .._validation import require_float, series_to_int64
from ..batch import BatchContext, BatchWorkspace
from ..sampler import (
    _TABULAR_DRAW_KEY_COLUMNS,
    KeyedSampler,
    _extract_sky_coords,
    _resolve_tabular_draw_keys,
    _resolve_tabular_draw_keys_batch,
)
from ..stages import MeasurementStage
from ..workspace import Workspace, _replace_frame_columns
from ._common import (
    APERTURE_NOISE_DRAW_NAME,
    MOMENT_NOISE_DRAW_NAME,
    _empty_tabular_detections_frame,
    _eval_flux_map_derivatives,
    _eval_k1_flux_derivatives_batch,
    _extract_visit_positive_components,
    _project_positive_components_batch,
    _require_tabular_batch,
    _require_tabular_visit,
    _sigma_f_array,
    _sigma_f_scalar,
    _sym2x2_eigh,
    _sym2x2_eigh_batch,
    _TabularStageMixin,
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
_EMPTY_F64_ARR: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_I64_ARR: NDArray[np.int64] = np.empty(0, dtype=np.int64)
_EMPTY_MEASUREMENT_COLS: dict[str, NDArray[Any]] = {
    **{col: _EMPTY_F64_ARR for col in _MEASUREMENT_FLOAT_COLUMNS},
    **{col: _EMPTY_I64_ARR for col in _TABULAR_DRAW_KEY_COLUMNS},
}


def _merge_detection_columns(
    detections: pd.DataFrame,
    new_cols: Mapping[str, Any],
    n_rows: int,
) -> pd.DataFrame:
    """Merge measured columns onto ``detections`` in one shot with canonical ``RangeIndex``."""
    return _replace_frame_columns(detections, new_cols, target_index=pd.RangeIndex(n_rows))


def _build_measured_detections_frame(
    detections: pd.DataFrame,
    draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    *,
    ra_err: NDArray[np.float64],
    dec_err: NDArray[np.float64],
    flux: NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    snr: NDArray[np.float64],
    ap_flux: NDArray[np.float64],
    ap_fluxerr: NDArray[np.float64],
    ixx: NDArray[np.float64],
    iyy: NDArray[np.float64],
    ixy: NDArray[np.float64],
    psf_var: NDArray[np.float64],
    n_det: int,
) -> pd.DataFrame:
    """Merge all measured photometry, astrometry, moment, and draw-key columns onto ``detections``."""
    cell_i, cell_j, slot = draw_keys
    return _merge_detection_columns(
        detections,
        {
            "_draw_cell_i": cell_i,
            "_draw_cell_j": cell_j,
            "_draw_slot": slot,
            "ra_err": ra_err,
            "dec_err": dec_err,
            "flux": flux,
            "fluxerr": fluxerr,
            "snr": snr,
            "ap_flux": ap_flux,
            "ap_fluxerr": ap_fluxerr,
            "ixx": ixx,
            "iyy": iyy,
            "ixy": ixy,
            "ixx_psf": psf_var,
            "iyy_psf": psf_var,
            "ixy_psf": np.zeros(n_det, dtype=np.float64),
        },
        n_det,
    )


def _enclosed_fraction(
    d_vals: NDArray[np.float64],
    *,
    r_norm: float | NDArray[np.float64],
    r2: float | NDArray[np.float64],
    a_corr: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute circular-aperture enclosed PSF fraction for normalized offsets ``d / sigma``."""
    enclosed = np.empty(d_vals.shape, dtype=np.float64)
    is_zero = d_vals == 0.0
    is_outer = (~is_zero) & ((d_vals - r_norm) > _APERTURE_TAIL_NSIGMA)
    is_inner = (~is_zero) & (~is_outer) & ((r_norm - d_vals) > _APERTURE_TAIL_NSIGMA)
    is_mid = ~(is_zero | is_outer | is_inner)
    enclosed[is_zero] = a_corr[is_zero] if isinstance(a_corr, np.ndarray) else a_corr
    enclosed[is_outer] = 0.0
    enclosed[is_inner] = 1.0
    if bool(np.any(is_mid)):
        d_mid = d_vals[is_mid]
        r2_mid = r2[is_mid] if isinstance(r2, np.ndarray) else r2
        enclosed[is_mid] = np.clip(ncx2.cdf(r2_mid, 2.0, d_mid * d_mid), 0.0, 1.0)
    return enclosed


def _finalize_aperture_flux(
    f_ap0: NDArray[np.float64],
    *,
    sigma: float | NDArray[np.float64],
    aperture_radius_arcsec: float | NDArray[np.float64],
    sigma_0: float | NDArray[np.float64],
    sigma_f_ap: NDArray[np.float64],
    a_corr: float | NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    n_val: NDArray[np.float64],
    xi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Combine noise-free aperture flux with correlated background and independent Poisson noise."""
    bg_scale = aperture_radius_arcsec / (2.0 * sigma)
    var_ap = (bg_scale * bg_scale) * (sigma_0 * sigma_0) + (sigma_f_ap * sigma_f_ap - sigma_0 * sigma_0)
    ap_fluxerr = np.sqrt(np.maximum(0.0, var_ap))
    shared_std = np.minimum(a_corr * fluxerr, ap_fluxerr)
    indep_std = np.sqrt(np.maximum(0.0, ap_fluxerr * ap_fluxerr - shared_std * shared_std))
    ap_flux = f_ap0 + shared_std * n_val + indep_std * xi
    return ap_flux, ap_fluxerr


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
    ra_err = np.full(n_det, max_shift_arcsec, dtype=np.float64)
    dec_err = np.full(n_det, max_shift_arcsec, dtype=np.float64)
    inv_sqrt2_sigma = 1.0 / (_SQRT2 * sigma)

    def _axis_err(scale: float, abs_l1: float, abs_l2: float, v1a: float, v2a: float) -> float:
        av1, av2 = abs(v1a), abs(v2a)
        if (v1a != 0.0 and scale * av1 >= max_shift_arcsec * abs_l1) or (
            v2a != 0.0 and scale * av2 >= max_shift_arcsec * abs_l2
        ):
            return max_shift_arcsec
        t1 = 0.0 if v1a == 0.0 else scale * av1 / abs_l1
        t2 = 0.0 if v2a == 0.0 else scale * av2 / abs_l2
        return min(math.hypot(t1, t2), max_shift_arcsec)

    for m in range(n_det):
        scale = float(fluxerr[m]) * inv_sqrt2_sigma
        lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh(float(hxx[m]), float(hxy[m]), float(hyy[m]))
        if not all(math.isfinite(v) for v in (scale, lam1, lam2, v1x, v1y, v2x, v2y)):
            continue
        abs_l1, abs_l2 = abs(lam1), abs(lam2)
        ra_err[m] = _axis_err(scale, abs_l1, abs_l2, v1x, v2x)
        dec_err[m] = _axis_err(scale, abs_l1, abs_l2, v1y, v2y)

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

    return _finalize_aperture_flux(
        f_ap0,
        sigma=sigma,
        aperture_radius_arcsec=aperture_radius_arcsec,
        sigma_0=_sigma_f_scalar(sigma_f, 0.0),
        sigma_f_ap=_sigma_f_array(sigma_f, f_ap0),
        a_corr=a_corr,
        fluxerr=fluxerr,
        n_val=n_val,
        xi=xi,
    )


def _eval_moment_weights(
    cw_x: float,
    cw_y: float,
    mxx: float,
    myy: float,
    mxy: float,
    p: float,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
) -> (
    tuple[
        float,
        float,
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        float,
    ]
    | None
):
    """Evaluate adaptive-moment Gaussian weights ``(det_pm, inv_xx, inv_yy, inv_xy, dx, dy, a, a_sum)``."""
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
    a_sum = float(a.sum())
    if not (math.isfinite(a_sum) and a_sum > 0.0):
        return None
    return det_pm, inv_xx, inv_yy, inv_xy, dx, dy, a, a_sum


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
        w_res = _eval_moment_weights(cw_x, cw_y, mxx, myy, mxy, p, comp_x, comp_y, comp_flux)
        if w_res is None:
            return None
        _, inv_xx, inv_yy, inv_xy, dx, dy, a, a_sum = w_res

        w_xx = mxx * inv_xx + mxy * inv_xy
        w_yy = mxy * inv_xy + myy * inv_yy
        w_off = 0.5 * ((mxx * inv_xy + mxy * inv_yy) + (mxy * inv_xx + myy * inv_xy))
        c_xx = p * w_xx
        c_yy = p * w_yy
        c_xy = p * w_off

        dmu_x = w_xx * dx + w_off * dy
        dmu_y = w_off * dx + w_yy * dy
        bar_x = float((a * dmu_x).sum()) / a_sum
        bar_y = float((a * dmu_y).sum()) / a_sum

        rx = dmu_x - bar_x
        ry = dmu_y - bar_y
        mxx_new = 2.0 * (c_xx + float((a * rx * rx).sum()) / a_sum)
        myy_new = 2.0 * (c_yy + float((a * ry * ry).sum()) / a_sum)
        mxy_new = 2.0 * (c_xy + float((a * rx * ry).sum()) / a_sum)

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
    if not (math.isfinite(det_m) and det_m > 0.0):
        return None
    final_w = _eval_moment_weights(cw_x, cw_y, mxx, myy, mxy, p, comp_x, comp_y, comp_flux)
    if final_w is None:
        return None
    det_pm, _, _, _, _, _, _, a_sum = final_w
    f_m = 2.0 * math.sqrt(det_m / det_pm) * a_sum
    if not (math.isfinite(f_m) and f_m > 0.0):
        return None
    return mxx, myy, mxy, f_m


def _apply_wishart_moment_noise(
    mxx_arr: NDArray[np.float64],
    myy_arr: NDArray[np.float64],
    mxy_arr: NDArray[np.float64],
    fm_arr: NDArray[np.float64],
    valid: NDArray[np.bool_],
    *,
    sigma: float | NDArray[np.float64],
    sigma_fm_fn: Callable[[NDArray[np.intp], NDArray[np.float64]], NDArray[np.float64]],
    draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    obs_idx: int | NDArray[np.int64],
    sampler: KeyedSampler,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply correlated Wishart-limit noise to valid adaptive moments and drop non-PD draws."""
    n_det = valid.shape[0]
    nan_arr = np.full(n_det, np.nan, dtype=np.float64)
    ixx, iyy, ixy = nan_arr, nan_arr.copy(), nan_arr.copy()
    if not bool(np.any(valid)):
        return ixx, iyy, ixy

    cell_i, cell_j, slot = draw_keys
    valid_idx = np.flatnonzero(valid)
    obs_key: int | NDArray[np.int64] = (
        obs_idx[valid_idx, None] if isinstance(obs_idx, np.ndarray) else obs_idx
    )
    z_mom = sampler._normal(
        MOMENT_NOISE_DRAW_NAME,
        obs_key,
        cell_i[valid_idx, None],
        cell_j[valid_idx, None],
        slot[valid_idx, None],
        np.array([0, 1, 2], dtype=np.int64)[None, :],
    )
    fm_v = fm_arr[valid_idx]
    sigma_fm = sigma_fm_fn(valid_idx, fm_v)
    mxx_v, myy_v, mxy_v = mxx_arr[valid_idx], myy_arr[valid_idx], mxy_arr[valid_idx]
    sig_v = sigma[valid_idx] if isinstance(sigma, np.ndarray) else sigma
    det_m = mxx_v * myy_v - mxy_v * mxy_v
    sqrt_det = np.sqrt(det_m)
    nu = (fm_v / sigma_fm) * (sig_v / np.sqrt(sqrt_det))
    ok_nu = np.isfinite(nu) & (nu > 0.0)

    l00 = np.sqrt(mxx_v)
    l10, l11 = mxy_v / l00, sqrt_det / l00
    e00, e11, e01 = _SQRT2 * z_mom[:, 0], _SQRT2 * z_mom[:, 1], z_mom[:, 2]
    t00, t01 = l00 * e00, l00 * e01
    t10, t11 = l10 * e00 + l11 * e01, l10 * e01 + l11 * e11

    fac = np.where(ok_nu, 2.0 / np.where(ok_nu, nu, 1.0), np.nan)
    ixx_v = mxx_v + fac * (t00 * l00)
    ixy_v = mxy_v + fac * (t00 * l10 + t01 * l11)
    iyy_v = myy_v + fac * (t10 * l10 + t11 * l11)
    pd_ok = (
        ok_nu
        & np.isfinite(ixx_v)
        & np.isfinite(iyy_v)
        & np.isfinite(ixy_v)
        & (ixx_v > 0.0)
        & (iyy_v > 0.0)
        & ((ixx_v * iyy_v - ixy_v * ixy_v) > 0.0)
    )
    keep_m = valid_idx[pd_ok]
    ixx[keep_m], iyy[keep_m], ixy[keep_m] = ixx_v[pd_ok], iyy_v[pd_ok], ixy_v[pd_ok]
    return ixx, iyy, ixy


def _compute_noisy_moments(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    comps: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    *,
    sigma: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    sampler: KeyedSampler,
    obs_idx: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute adaptive second moments ``(ixx, iyy, ixy)`` [arcsec^2] with Wishart-limit noise."""
    comp_x, comp_y, comp_flux = comps
    n_det = cx.size
    if comp_flux.size == 0:
        nan_arr = np.full(n_det, np.nan, dtype=np.float64)
        return nan_arr, nan_arr.copy(), nan_arr.copy()

    mxx_arr, myy_arr, mxy_arr, fm_arr = (np.empty(n_det, dtype=np.float64) for _ in range(4))
    valid = np.zeros(n_det, dtype=np.bool_)
    for m in range(n_det):
        res = _compute_adaptive_moments(float(cx[m]), float(cy[m]), comp_x, comp_y, comp_flux, sigma)
        if res is not None:
            mxx_arr[m], myy_arr[m], mxy_arr[m], fm_arr[m] = res
            valid[m] = True

    return _apply_wishart_moment_noise(
        mxx_arr,
        myy_arr,
        mxy_arr,
        fm_arr,
        valid,
        sigma=sigma,
        sigma_fm_fn=lambda _idx, fm_v: _sigma_f_array(sigma_f, fm_v),
        draw_keys=draw_keys,
        obs_idx=obs_idx,
        sampler=sampler,
    )


def _axis_err_batch(
    scale: NDArray[np.float64],
    abs_l1: NDArray[np.float64],
    abs_l2: NDArray[np.float64],
    v1a: NDArray[np.float64],
    v2a: NDArray[np.float64],
    max_shift: NDArray[np.float64],
    finite_all: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Compute vectorized per-axis Cramér-Rao position error [arcsec] with saturation."""
    av1, av2 = np.abs(v1a), np.abs(v2a)
    sat = (
        ~finite_all
        | ((v1a != 0.0) & (scale * av1 >= max_shift * abs_l1))
        | ((v2a != 0.0) & (scale * av2 >= max_shift * abs_l2))
    )
    skip1 = sat | (v1a == 0.0)
    skip2 = sat | (v2a == 0.0)
    t1 = np.where(skip1, 0.0, scale * av1 / np.where(skip1, 1.0, abs_l1))
    t2 = np.where(skip2, 0.0, scale * av2 / np.where(skip2, 1.0, abs_l2))
    return np.asarray(np.where(sat, max_shift, np.minimum(np.hypot(t1, t2), max_shift)), dtype=np.float64)


def _compute_position_errors_batch(
    hxx: NDArray[np.float64],
    hyy: NDArray[np.float64],
    hxy: NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    *,
    sigma: NDArray[np.float64],
    max_shift_arcsec: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute vectorized Hessian Cramér-Rao ``(ra_err, dec_err)`` [arcsec]."""
    scale = fluxerr / (_SQRT2 * sigma)
    lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh_batch(hxx, hxy, hyy)
    finite_all = (
        np.isfinite(scale)
        & np.isfinite(lam1)
        & np.isfinite(lam2)
        & np.isfinite(v1x)
        & np.isfinite(v1y)
        & np.isfinite(v2x)
        & np.isfinite(v2y)
    )
    abs_l1, abs_l2 = np.abs(lam1), np.abs(lam2)
    ra_err = _axis_err_batch(scale, abs_l1, abs_l2, v1x, v2x, max_shift_arcsec, finite_all)
    dec_err = _axis_err_batch(scale, abs_l1, abs_l2, v1y, v2y, max_shift_arcsec, finite_all)
    return ra_err, dec_err


def _compute_aperture_flux_batch(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    *,
    sigma: NDArray[np.float64],
    aperture_radius_arcsec: NDArray[np.float64],
    ctx: BatchContext,
    obs_idx: NDArray[np.int64],
    kappa: float | NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    n_val: NDArray[np.float64],
    xi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute vectorized ``K = 1`` correlated circular-aperture ``(ap_flux, ap_fluxerr)`` [nJy]."""
    n_det = cx.size
    r_norm = aperture_radius_arcsec / sigma
    r2 = r_norm * r_norm
    a_corr = -np.expm1(-0.5 * r2)
    f_ap0 = np.zeros(n_det, dtype=np.float64)

    pos = comp_flux > 0.0
    if bool(np.any(pos)):
        d_vals = np.hypot(cx[pos] - comp_x[pos], cy[pos] - comp_y[pos]) / sigma[pos]
        enclosed = _enclosed_fraction(d_vals, r_norm=r_norm[pos], r2=r2[pos], a_corr=a_corr[pos])
        f_ap0[pos] = enclosed * comp_flux[pos]

    return _finalize_aperture_flux(
        f_ap0,
        sigma=sigma,
        aperture_radius_arcsec=aperture_radius_arcsec,
        sigma_0=ctx._sigma_0_for_kappa(obs_idx, kappa),
        sigma_f_ap=ctx._sigma_f_for_kappa(f_ap0, obs_idx, kappa),
        a_corr=a_corr,
        fluxerr=fluxerr,
        n_val=n_val,
        xi=xi,
    )


def _solve_k1_adaptive_moments_batch(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """Solve noise-free ``K = 1`` adaptive moments and weight-centroid fluxes."""
    n_det = cx.size
    mxx_arr = np.empty(n_det, dtype=np.float64)
    myy_arr = np.empty(n_det, dtype=np.float64)
    mxy_arr = np.empty(n_det, dtype=np.float64)
    fm_arr = np.empty(n_det, dtype=np.float64)
    valid = np.zeros(n_det, dtype=np.bool_)

    pos = comp_flux > 0.0
    if not bool(np.any(pos)):
        return mxx_arr, myy_arr, mxy_arr, fm_arr, valid

    dist = np.zeros(n_det, dtype=np.float64)
    dist[pos] = np.hypot(cx[pos] - comp_x[pos], cy[pos] - comp_y[pos])
    fast_mask = pos & (dist <= 4.99 * sigma)
    if bool(np.any(fast_mask)):
        f_idx = np.flatnonzero(fast_mask)
        d_f = dist[f_idx]
        sig_f = sigma[f_idx]
        cf_f = comp_flux[f_idx]
        nz = d_f > 0.0
        k = np.zeros(f_idx.size, dtype=np.int64)
        if bool(np.any(nz)):
            k[nz] = np.maximum(1, np.ceil(np.log2(d_f[nz] / (_ADAPTIVE_MOMENT_TOL * sig_f[nz])))).astype(
                np.int64
            )
        rem = d_f * np.ldexp(1.0, -k)
        a0 = cf_f * np.exp(-0.25 * (d_f / sig_f) ** 2)
        fm = cf_f * np.exp(-0.25 * (rem / sig_f) ** 2)
        ok_f = np.isfinite(a0) & (a0 > 0.0) & np.isfinite(fm) & (fm > 0.0)
        if bool(np.any(ok_f)):
            good_idx = f_idx[ok_f]
            sig2 = sig_f[ok_f] * sig_f[ok_f]
            mxx_arr[good_idx] = sig2
            myy_arr[good_idx] = sig2
            mxy_arr[good_idx] = 0.0
            fm_arr[good_idx] = fm[ok_f]
            valid[good_idx] = True

    slow_mask = pos & ~fast_mask
    if bool(np.any(slow_mask)):
        for m in np.flatnonzero(slow_mask).tolist():
            res = _compute_adaptive_moments(
                float(cx[m]),
                float(cy[m]),
                np.array([comp_x[m]], dtype=np.float64),
                np.array([comp_y[m]], dtype=np.float64),
                np.array([comp_flux[m]], dtype=np.float64),
                float(sigma[m]),
            )
            if res is not None:
                mxx_arr[m], myy_arr[m], mxy_arr[m], fm_arr[m] = res
                valid[m] = True
    return mxx_arr, myy_arr, mxy_arr, fm_arr, valid


def _compute_noisy_moments_batch(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    *,
    sigma: NDArray[np.float64],
    ctx: BatchContext,
    obs_idx: NDArray[np.int64],
    kappa: float | NDArray[np.float64],
    sampler: KeyedSampler,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute vectorized ``K = 1`` adaptive second moments ``(ixx, iyy, ixy)`` [arcsec^2]."""
    mxx_arr, myy_arr, mxy_arr, fm_arr, valid = _solve_k1_adaptive_moments_batch(
        cx, cy, comp_x, comp_y, comp_flux, sigma
    )
    return _apply_wishart_moment_noise(
        mxx_arr,
        myy_arr,
        mxy_arr,
        fm_arr,
        valid,
        sigma=sigma,
        sigma_fm_fn=lambda v_idx, fm_v: ctx._sigma_f_for_kappa(
            fm_v, obs_idx[v_idx], kappa[v_idx] if isinstance(kappa, np.ndarray) else kappa
        ),
        draw_keys=draw_keys,
        obs_idx=obs_idx,
        sampler=sampler,
    )


class GaussianMeasurement(_TabularStageMixin, MeasurementStage):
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
        n_det = len(detections)
        if n_det == 0:
            work["detections"] = _merge_detection_columns(detections, _EMPTY_MEASUREMENT_COLS, 0)
            return

        comps = _extract_visit_positive_components(work, obs_idx=visit.obs_idx)
        det_ra, det_dec = _extract_sky_coords(detections, context="Detections")
        cx, cy = work.sampler.sky_to_tangent(det_ra, det_dec, visit.obs_idx)
        cell_i, cell_j, slot, _ = _resolve_tabular_draw_keys(
            detections, sampler=work.sampler, obs_idx=visit.obs_idx, psf_sigma=sigma, cx=cx, cy=cy
        )

        # 1. PSF flux, error, and unsigned SNR at measured detection centroids.
        f0, _, _, hxx, hyy, hxy = _eval_flux_map_derivatives(cx, cy, *comps, sigma)
        fluxerr = _sigma_f_array(sigma_f, f0)
        n_val = work.sampler.noise_field_tangent(cx, cy, visit.obs_idx)
        flux = f0 + fluxerr * n_val
        snr = np.abs(flux / fluxerr)

        # 2. Cramér-Rao astrometric uncertainty [arcsec] with singular-Hessian saturation.
        ra_err, dec_err = _compute_position_errors(
            hxx, hyy, hxy, fluxerr, sigma=sigma, max_shift_arcsec=self.max_centroid_shift * visit.pixel_scale
        )

        # 3. Correlated circular-aperture flux and uncertainty [nJy].
        xi = work.sampler._normal(APERTURE_NOISE_DRAW_NAME, visit.obs_idx, cell_i, cell_j, slot)
        ap_flux, ap_fluxerr = _compute_aperture_flux(
            cx,
            cy,
            *comps,
            sigma=sigma,
            aperture_radius_arcsec=self.aperture_radius * visit.pixel_scale,
            sigma_f=sigma_f,
            fluxerr=fluxerr,
            n_val=n_val,
            xi=xi,
        )

        # 4. Adaptive second moments [arcsec^2] with Wishart-limit noise and exact PSF moments.
        keys = (cell_i, cell_j, slot)
        ixx, iyy, ixy = _compute_noisy_moments(
            cx, cy, comps, keys, sigma=sigma, sigma_f=sigma_f, sampler=work.sampler, obs_idx=visit.obs_idx
        )
        psf_var = np.full(n_det, sigma * sigma, dtype=np.float64)
        work["detections"] = _build_measured_detections_frame(
            detections,
            keys,
            ra_err=ra_err,
            dec_err=dec_err,
            flux=flux,
            fluxerr=fluxerr,
            snr=snr,
            ap_flux=ap_flux,
            ap_fluxerr=ap_fluxerr,
            ixx=ixx,
            iyy=iyy,
            ixy=ixy,
            psf_var=psf_var,
            n_det=n_det,
        )

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Measure PSF flux, astrometric errors, aperture flux, and moments on ``batch["detections"]``.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene, multi-visit batch workspace for one-component scenes.

        Raises
        ------
        CompatibilityError
            If the survey lacks a valid ``noise_model``, ``pixel_scale``, ``rotation``,
            or ``psf_sigma`` [arcsec].
        ValueError
            If ``batch["detections"]`` supplies partial/null/non-integer/duplicate draw keys
            within a ``(scene_id, obs_idx)`` visit or duplicate coordinates in a keyless table.
        """
        ps_all, _, sigma_all = _require_tabular_batch(batch, stage_name="GaussianMeasurement")
        detections = batch["detections"]
        if detections is None:
            batch["detections"] = _empty_tabular_detections_frame()
            return
        n_det = len(detections)
        if n_det == 0:
            batch["detections"] = _merge_detection_columns(detections, _EMPTY_MEASUREMENT_COLS, 0)
            return

        ctx = batch.context
        det_sids = series_to_int64(detections["scene_id"], name="Detections column 'scene_id'")
        det_obs = series_to_int64(detections["obs_idx"], name="Detections column 'obs_idx'")
        det_slots = ctx._scene_slots(det_sids)
        obs_pos = ctx._require_present_obs_positions_for_slots(det_slots, det_obs)
        ps, sigma = ps_all[obs_pos], sigma_all[obs_pos]

        det_ra, det_dec = _extract_sky_coords(detections, context="Detections")
        cx, cy = batch.sampler.sky_to_tangent(det_ra, det_dec, det_obs)
        cell_i, cell_j, slot, _, _ = _resolve_tabular_draw_keys_batch(
            detections,
            scene_slots=det_slots,
            obs_idx=det_obs,
            obs_stride=ctx._obs_stride,
            psf_sigma=sigma,
            sampler=batch.sampler,
            cx=cx,
            cy=cy,
            context="Detections",
        )

        comp_ra, comp_dec, comp_flux = batch.component_for_rows(det_sids, det_obs)
        kappa = ctx._kappa_for_obs_pos(obs_pos)
        comp_x, comp_y = _project_positive_components_batch(
            comp_ra, comp_dec, comp_flux, det_obs, batch.sampler
        )

        f0, _, _, hxx, hyy, hxy = _eval_k1_flux_derivatives_batch(cx, cy, comp_x, comp_y, comp_flux, sigma)
        fluxerr = ctx._sigma_f_for_kappa(f0, det_obs, kappa)
        n_val = batch.sampler.noise_field_tangent(cx, cy, det_obs)
        flux = f0 + fluxerr * n_val
        snr = np.abs(flux / fluxerr)

        ra_err, dec_err = _compute_position_errors_batch(
            hxx, hyy, hxy, fluxerr, sigma=sigma, max_shift_arcsec=self.max_centroid_shift * ps
        )

        xi = batch.sampler._normal(APERTURE_NOISE_DRAW_NAME, det_obs, cell_i, cell_j, slot)
        ap_flux, ap_fluxerr = _compute_aperture_flux_batch(
            cx,
            cy,
            comp_x,
            comp_y,
            comp_flux,
            sigma=sigma,
            aperture_radius_arcsec=self.aperture_radius * ps,
            ctx=ctx,
            obs_idx=det_obs,
            kappa=kappa,
            fluxerr=fluxerr,
            n_val=n_val,
            xi=xi,
        )

        ixx, iyy, ixy = _compute_noisy_moments_batch(
            cx,
            cy,
            comp_x,
            comp_y,
            comp_flux,
            (cell_i, cell_j, slot),
            sigma=sigma,
            ctx=ctx,
            obs_idx=det_obs,
            kappa=kappa,
            sampler=batch.sampler,
        )
        batch["detections"] = _build_measured_detections_frame(
            detections,
            (cell_i, cell_j, slot),
            ra_err=ra_err,
            dec_err=dec_err,
            flux=flux,
            fluxerr=fluxerr,
            snr=snr,
            ap_flux=ap_flux,
            ap_fluxerr=ap_fluxerr,
            ixx=ixx,
            iyy=iyy,
            ixy=ixy,
            psf_var=sigma * sigma,
            n_det=n_det,
        )
