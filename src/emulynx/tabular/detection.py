"""Closed-form noisy peak climbing, bounded-memory footprint merging, and ``GaussianDetection``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as ndimage_label
from scipy.spatial import cKDTree

from .._validation import (
    _sorted_run_spans,
    coerce_float64_array,
    has_default_range_index,
    require_float,
    series_to_int64,
)
from ..batch import BatchWorkspace
from ..sampler import (
    KeyedSampler,
    _extract_sky_coords,
    _resolve_tabular_draw_keys,
    _resolve_tabular_draw_keys_batch,
    compute_psf_sigma,
)
from ..stages import DetectionStage
from ..workspace import VisitContext, Workspace
from ._common import (
    _EMPTY_COMPONENTS,
    _canonicalize_components,
    _DisjointSet,
    _empty_tabular_detections_frame,
    _eval_flux_map,
    _eval_flux_map_derivatives_scalar,
    _eval_k1_flux_batch,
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
    "GaussianDetection",
    "merge_gaussian_footprints",
]

_NEWTON_STEP_CAP_NSIGMA: float = 0.5
_NEWTON_POS_TOL_NSIGMA: float = 1e-5
_NEWTON_GRAD_TOL_SCALE: float = 1e-4
_NEWTON_MAX_ITER: int = 30
_NEWTON_MAX_BACKTRACK: int = 12
_NEWTON_ARMIJO_C1: float = 1e-4
_NEWTON_BATCH_BLOCK_SIZE: int = 8_192
_PEAK_MERGE_TOL_NSIGMA: float = 1e-3

_FOOTPRINT_TILE_SIZE: int = 256
_FOOTPRINT_COMPACT_THRESHOLD: int = 65_536
_FOOTPRINT_BOUNDARY_TOL: float = 1e-11
_CONN4: NDArray[np.int8] = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

_DomainBoxes = tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]
_GridExtents = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class _FootprintGridCtx:
    """Immutable per-call geometry, flux-surface, and tiling context for footprint merging."""

    ux: NDArray[np.float64]
    uy: NDArray[np.float64]
    uf: NDArray[np.float64]
    comp_u: NDArray[np.float64]
    comp_v: NDArray[np.float64]
    sigma: float
    pixel_scale: float
    threshold: float
    r_grow_px: float
    cos_t: float
    sin_t: float
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]]
    sigma_0: float
    noise_field_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None
    tile_size: int


def _eval_noisy_surface(
    x: float,
    y: float,
    sigma_hat: float,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
    sampler: KeyedSampler,
    obs_idx: int,
) -> tuple[float, float, float, float, float, float]:
    """Evaluate ``G(x) = F_0(x) + sigma_hat * n(x)`` and its tangent-plane derivatives."""
    f0, gx0, gy0, hxx0, hyy0, hxy0 = _eval_flux_map_derivatives_scalar(x, y, comp_x, comp_y, comp_flux, sigma)
    ns = sampler.noise_field_tangent_derivatives(x, y, obs_idx)
    val = f0 + sigma_hat * float(ns.value)
    gx = gx0 + sigma_hat * float(ns.dx)
    gy = gy0 + sigma_hat * float(ns.dy)
    hxx = hxx0 + sigma_hat * float(ns.dxx)
    hyy = hyy0 + sigma_hat * float(ns.dyy)
    hxy = hxy0 + sigma_hat * float(ns.dxy)
    return val, gx, gy, hxx, hyy, hxy


def _neg_def_newton_step(
    gx: float,
    gy: float,
    hxx: float,
    hxy: float,
    hyy: float,
    c_scale: float,
) -> tuple[bool, float, float, float, float]:
    """Compute eigendecomposition and negative-definite Newton step ``(is_neg_def, lam1, lam2, px, py)``."""
    lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh(hxx, hxy, hyy)
    if lam2 < -1e-12 * c_scale:
        g1 = v1x * gx + v1y * gy
        g2 = v2x * gx + v2y * gy
        px = -(g1 / lam1) * v1x - (g2 / lam2) * v2x
        py = -(g1 / lam1) * v1y - (g2 / lam2) * v2y
        return True, lam1, lam2, px, py
    return False, lam1, lam2, 0.0, 0.0


def _climb_noisy_peak(
    x0: float,
    y0: float,
    *,
    f0_start: float,
    sigma_hat: float,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
    pixel_scale: float,
    max_centroid_shift: float,
    sampler: KeyedSampler,
    obs_idx: int,
) -> tuple[float, float, bool]:
    """Climb ``G(x) = F_0(x) + sigma_hat * n(x)`` via safeguarded eigendecomposition Newton steps."""
    max_shift_arcsec = max_centroid_shift * pixel_scale
    if max_shift_arcsec <= 0.0:
        return x0, y0, False

    f_scale = max(f0_start, sigma_hat)
    c_scale = (f0_start + sigma_hat) / (2.0 * sigma * sigma)
    max_step = _NEWTON_STEP_CAP_NSIGMA * sigma
    pos_tol = _NEWTON_POS_TOL_NSIGMA * sigma
    grad_tol = _NEWTON_GRAD_TOL_SCALE * f_scale / sigma
    excursion_limit = max(1.5 * max_shift_arcsec, max_shift_arcsec + sigma)

    x = x0
    y = y0
    val, gx, gy, hxx, hyy, hxy = _eval_noisy_surface(
        x, y, sigma_hat, comp_x, comp_y, comp_flux, sigma, sampler, obs_idx
    )
    converged = False

    for _ in range(_NEWTON_MAX_ITER):
        is_neg_def, lam1, lam2, px, py = _neg_def_newton_step(gx, gy, hxx, hxy, hyy, c_scale)
        g_norm = math.hypot(gx, gy)

        if is_neg_def:
            raw_p_norm = math.hypot(px, py)
            if raw_p_norm <= pos_tol and g_norm <= grad_tol:
                converged = True
                break
        else:
            if g_norm <= 1e-12 * f_scale / sigma:
                break
            denom = max(c_scale, abs(lam1), abs(lam2))
            px = gx / denom
            py = gy / denom
            raw_p_norm = math.hypot(px, py)

        if raw_p_norm > max_step:
            scale = max_step / raw_p_norm
            px *= scale
            py *= scale

        dir_deriv = gx * px + gy * py
        if not math.isfinite(dir_deriv) or dir_deriv <= 0.0:
            break

        step_norm = math.hypot(px, py)
        alpha = 1.0
        accepted = False
        new_state = (val, gx, gy, hxx, hyy, hxy)
        nx = x
        ny = y
        for _ in range(_NEWTON_MAX_BACKTRACK):
            cand_x = x + alpha * px
            cand_y = y + alpha * py
            cand_state = _eval_noisy_surface(
                cand_x, cand_y, sigma_hat, comp_x, comp_y, comp_flux, sigma, sampler, obs_idx
            )
            if cand_state[0] >= val + _NEWTON_ARMIJO_C1 * alpha * dir_deriv or (
                alpha * step_norm <= 1e-12 * sigma and cand_state[0] >= val
            ):
                nx, ny = cand_x, cand_y
                new_state = cand_state
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            if is_neg_def and raw_p_norm <= 10.0 * pos_tol and g_norm <= grad_tol:
                converged = True
            break

        x, y = nx, ny
        val, gx, gy, hxx, hyy, hxy = new_state
        if math.hypot(x - x0, y - y0) > excursion_limit:
            break

    if not converged:
        is_neg_def, _, _, px, py = _neg_def_newton_step(gx, gy, hxx, hxy, hyy, c_scale)
        if is_neg_def and math.hypot(px, py) <= pos_tol and math.hypot(gx, gy) <= grad_tol:
            converged = True

    if converged and math.hypot(x - x0, y - y0) <= max_shift_arcsec:
        return x, y, True
    return x0, y0, False


def _eval_noisy_surface_batch(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    sigma_hat: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: NDArray[np.float64],
    sampler: KeyedSampler,
    obs_idx: NDArray[np.int64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate elementwise ``G(x) = F_0(x) + sigma_hat * n(x)`` and derivatives for ``K = 1``."""
    f0, gx0, gy0, hxx0, hyy0, hxy0 = _eval_k1_flux_derivatives_batch(x, y, comp_x, comp_y, comp_flux, sigma)
    ns = sampler.noise_field_tangent_derivatives(x, y, obs_idx)
    return (
        f0 + sigma_hat * ns.value,
        gx0 + sigma_hat * ns.dx,
        gy0 + sigma_hat * ns.dy,
        hxx0 + sigma_hat * ns.dxx,
        hyy0 + sigma_hat * ns.dyy,
        hxy0 + sigma_hat * ns.dxy,
    )


def _eval_newton_step_batch(
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    hxx: NDArray[np.float64],
    hxy: NDArray[np.float64],
    hyy: NDArray[np.float64],
    c_scale: NDArray[np.float64],
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute batch eigendecomposition and negative-definite Newton step arrays."""
    lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh_batch(hxx, hxy, hyy)
    is_neg_def = lam2 < -1e-12 * c_scale
    safe_l1 = np.where(is_neg_def, lam1, -1.0)
    safe_l2 = np.where(is_neg_def, lam2, -1.0)
    g1 = v1x * gx + v1y * gy
    g2 = v2x * gx + v2y * gy
    px_nd = -(g1 / safe_l1) * v1x - (g2 / safe_l2) * v2x
    py_nd = -(g1 / safe_l1) * v1y - (g2 / safe_l2) * v2y
    return is_neg_def, lam1, lam2, px_nd, py_nd


def _climb_noisy_peak_batch_block(
    x0: NDArray[np.float64],
    y0: NDArray[np.float64],
    *,
    f0_start: NDArray[np.float64],
    sigma_hat: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: NDArray[np.float64],
    pixel_scale: NDArray[np.float64],
    max_centroid_shift: float,
    sampler: KeyedSampler,
    obs_idx: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Climb one bounded block of independent ``K = 1`` noisy peaks over shrinking active masks."""
    max_shift_arcsec = max_centroid_shift * pixel_scale
    n = x0.shape[0]
    x = x0.copy()
    y = y0.copy()
    f_scale = np.maximum(f0_start, sigma_hat)
    c_scale = (f0_start + sigma_hat) / (2.0 * sigma * sigma)
    max_step = _NEWTON_STEP_CAP_NSIGMA * sigma
    pos_tol = _NEWTON_POS_TOL_NSIGMA * sigma
    grad_tol = _NEWTON_GRAD_TOL_SCALE * f_scale / sigma
    excursion_limit = np.maximum(1.5 * max_shift_arcsec, max_shift_arcsec + sigma)
    converged = np.zeros(n, dtype=np.bool_)
    active = np.arange(n, dtype=np.int64)

    val, gx, gy, hxx, hyy, hxy = _eval_noisy_surface_batch(
        x, y, sigma_hat, comp_x, comp_y, comp_flux, sigma, sampler, obs_idx
    )

    for _ in range(_NEWTON_MAX_ITER):
        if active.size == 0:
            break
        a_cs, a_fs, a_sig = c_scale[active], f_scale[active], sigma[active]
        is_neg_def, lam1, lam2, px_nd, py_nd = _eval_newton_step_batch(gx, gy, hxx, hxy, hyy, a_cs)
        g_norm = np.hypot(gx, gy)
        denom = np.maximum(a_cs, np.maximum(np.abs(lam1), np.abs(lam2)))
        px = np.where(is_neg_def, px_nd, gx / denom)
        py = np.where(is_neg_def, py_nd, gy / denom)
        raw_p_norm = np.hypot(px, py)

        conv_now = is_neg_def & (raw_p_norm <= pos_tol[active]) & (g_norm <= grad_tol[active])
        if bool(np.any(conv_now)):
            converged[active[conv_now]] = True
        stall_now = (~is_neg_def) & (g_norm <= 1e-12 * a_fs / a_sig)

        a_max_step = max_step[active]
        too_big = raw_p_norm > a_max_step
        scale = np.where(too_big, a_max_step / np.where(too_big, raw_p_norm, 1.0), 1.0)
        px = px * scale
        py = py * scale
        dir_deriv = gx * px + gy * py
        cont = ~(conv_now | stall_now | (~np.isfinite(dir_deriv)) | (dir_deriv <= 0.0))
        if not bool(np.any(cont)):
            active = np.empty(0, dtype=np.int64)
            break

        active = active[cont]
        val, gx, gy, hxx, hyy, hxy = val[cont], gx[cont], gy[cont], hxx[cont], hyy[cont], hxy[cont]
        px, py, dir_deriv = px[cont], py[cont], dir_deriv[cont]
        is_neg_def, raw_p_norm, g_norm = is_neg_def[cont], raw_p_norm[cont], g_norm[cont]
        step_norm = np.hypot(px, py)

        m = active.size
        accepted = np.zeros(m, dtype=np.bool_)
        bt_idx = np.arange(m, dtype=np.int64)
        alpha = 1.0
        for _ in range(_NEWTON_MAX_BACKTRACK):
            if bt_idx.size == 0:
                break
            g_act = active[bt_idx]
            cand_x = x[g_act] + alpha * px[bt_idx]
            cand_y = y[g_act] + alpha * py[bt_idx]
            c_val, c_gx, c_gy, c_hxx, c_hyy, c_hxy = _eval_noisy_surface_batch(
                cand_x,
                cand_y,
                sigma_hat[g_act],
                comp_x[g_act],
                comp_y[g_act],
                comp_flux[g_act],
                sigma[g_act],
                sampler,
                obs_idx[g_act],
            )
            ok_bt = (c_val >= val[bt_idx] + _NEWTON_ARMIJO_C1 * alpha * dir_deriv[bt_idx]) | (
                (alpha * step_norm[bt_idx] <= 1e-12 * sigma[g_act]) & (c_val >= val[bt_idx])
            )
            if bool(np.any(ok_bt)):
                loc_ok, glob_ok = bt_idx[ok_bt], g_act[ok_bt]
                x[glob_ok], y[glob_ok] = cand_x[ok_bt], cand_y[ok_bt]
                val[loc_ok], gx[loc_ok], gy[loc_ok] = c_val[ok_bt], c_gx[ok_bt], c_gy[ok_bt]
                hxx[loc_ok], hyy[loc_ok], hxy[loc_ok] = c_hxx[ok_bt], c_hyy[ok_bt], c_hxy[ok_bt]
                accepted[loc_ok] = True
            bt_idx = bt_idx[~ok_bt]
            alpha *= 0.5

        fb_conv = (
            (~accepted) & is_neg_def & (raw_p_norm <= 10.0 * pos_tol[active]) & (g_norm <= grad_tol[active])
        )
        if bool(np.any(fb_conv)):
            converged[active[fb_conv]] = True

        excursion = np.hypot(x[active] - x0[active], y[active] - y0[active])
        in_bounds = accepted & (excursion <= excursion_limit[active])
        active = active[in_bounds]
        val, gx, gy = val[in_bounds], gx[in_bounds], gy[in_bounds]
        hxx, hyy, hxy = hxx[in_bounds], hyy[in_bounds], hxy[in_bounds]

    if active.size > 0:
        is_neg_def, _, _, px_f, py_f = _eval_newton_step_batch(gx, gy, hxx, hxy, hyy, c_scale[active])
        fin_conv = (
            is_neg_def & (np.hypot(px_f, py_f) <= pos_tol[active]) & (np.hypot(gx, gy) <= grad_tol[active])
        )
        if bool(np.any(fin_conv)):
            converged[active[fin_conv]] = True

    keep_climbed = converged & (np.hypot(x - x0, y - y0) <= max_shift_arcsec)
    return np.where(keep_climbed, x, x0), np.where(keep_climbed, y, y0)


def _climb_noisy_peak_batch(
    x0: NDArray[np.float64],
    y0: NDArray[np.float64],
    *,
    f0_start: NDArray[np.float64],
    sigma_hat: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: NDArray[np.float64],
    pixel_scale: NDArray[np.float64],
    max_centroid_shift: float,
    sampler: KeyedSampler,
    obs_idx: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Climb ``K = 1`` noisy peaks in bounded memory blocks matching ``_climb_noisy_peak`` bit-for-bit."""
    if max_centroid_shift <= 0.0:
        return x0.copy(), y0.copy()
    n = x0.shape[0]
    cx_out = np.empty(n, dtype=np.float64)
    cy_out = np.empty(n, dtype=np.float64)
    for start in range(0, n, _NEWTON_BATCH_BLOCK_SIZE):
        stop = min(start + _NEWTON_BATCH_BLOCK_SIZE, n)
        cx_out[start:stop], cy_out[start:stop] = _climb_noisy_peak_batch_block(
            x0[start:stop],
            y0[start:stop],
            f0_start=f0_start[start:stop],
            sigma_hat=sigma_hat[start:stop],
            comp_x=comp_x[start:stop],
            comp_y=comp_y[start:stop],
            comp_flux=comp_flux[start:stop],
            sigma=sigma[start:stop],
            pixel_scale=pixel_scale[start:stop],
            max_centroid_shift=max_centroid_shift,
            sampler=sampler,
            obs_idx=obs_idx[start:stop],
        )
    return cx_out, cy_out


def _select_group_winners(
    groups: Mapping[int, list[int]],
    score: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    cell_i: NDArray[np.int64],
    cell_j: NDArray[np.int64],
    slot: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Select one canonical winning index per group by ``(-score, x, y, cell_i, cell_j, slot)``."""
    winners = [
        min(
            members,
            key=lambda m: (
                -float(score[m]),
                float(x[m]),
                float(y[m]),
                int(cell_i[m]),
                int(cell_j[m]),
                int(slot[m]),
            ),
        )
        for members in groups.values()
    ]
    return np.array(winners, dtype=np.int64)


def _merge_converged_peaks(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    converged: NDArray[np.bool_],
    x0: NDArray[np.float64],
    y0: NDArray[np.float64],
    snr_perf: NDArray[np.float64],
    cell_i: NDArray[np.int64],
    cell_j: NDArray[np.int64],
    slot: NDArray[np.int64],
    *,
    merge_tol: float,
) -> NDArray[np.int64]:
    """Merge converged climbs within ``merge_tol`` [arcsec] and return canonical winning indices."""
    dsu = _DisjointSet(cx.size)
    conv_idx = np.flatnonzero(converged)
    if conv_idx.size > 1:
        pts = np.column_stack((cx[conv_idx], cy[conv_idx]))
        for a, b in sorted(cKDTree(pts).query_pairs(r=merge_tol)):
            dsu.union(int(conv_idx[a]), int(conv_idx[b]))
    return _select_group_winners(dsu.groups(), snr_perf, x0, y0, cell_i, cell_j, slot)


def _sweep_overlap_clusters(
    u_pts: NDArray[np.float64],
    v_pts: NDArray[np.float64],
    pads: NDArray[np.float64],
) -> list[list[int]]:
    """Group points whose axis-aligned square boxes ``[u-p, u+p] x [v-p, v+p]`` touch or overlap."""
    n = u_pts.size
    dsu = _DisjointSet(n)
    u_lo = u_pts - pads
    u_hi = u_pts + pads
    order = np.argsort(u_lo, kind="mergesort")
    active: list[int] = []
    for idx_np in order.tolist():
        idx = int(idx_np)
        cur_lo = float(u_lo[idx])
        cur_v = float(v_pts[idx])
        cur_p = float(pads[idx])
        next_active: list[int] = []
        for other in active:
            if float(u_hi[other]) < cur_lo:
                continue
            next_active.append(other)
            if abs(float(v_pts[other]) - cur_v) <= float(pads[other]) + cur_p:
                dsu.union(other, idx)
        next_active.append(idx)
        active = next_active

    groups = dsu.groups()
    return [groups[root] for root in sorted(groups)]


def _cluster_pad_radius(
    comp_ids: list[int],
    comp_flux: NDArray[np.float64],
    sig_comp: NDArray[np.float64],
    *,
    sigma: float,
    threshold: float,
    sigma_0: float,
    base_pad: float,
) -> float:
    """Compute reconciled cluster padding radius ``r_pad_C`` [arcsec] from summed component flux."""
    if not comp_ids:
        return base_pad
    f_sum = math.fsum(float(comp_flux[c]) for c in comp_ids)
    sig_min_c = min(sigma_0, min(float(sig_comp[c]) for c in comp_ids))
    ratio_c = f_sum / (threshold * sig_min_c)
    r_core_c = 2.0 * sigma * math.sqrt(math.log(ratio_c)) if ratio_c > 1.0 else 0.0
    return r_core_c + base_pad


def _cluster_boxes_fixed_point(
    peak_u: NDArray[np.float64],
    peak_v: NDArray[np.float64],
    ctx: _FootprintGridCtx,
    r_grow: float,
) -> list[tuple[list[int], list[int], float]]:
    """Build fixed-point-reconciled clusters ``(peak_indices, comp_indices, r_pad_cluster)``."""
    n_peaks = peak_u.size
    n_comp = ctx.comp_u.size
    base_pad = r_grow + 3.0 * ctx.sigma + 2.0 * ctx.pixel_scale

    all_u = np.concatenate([peak_u, ctx.comp_u]) if n_comp > 0 else peak_u.copy()
    all_v = np.concatenate([peak_v, ctx.comp_v]) if n_comp > 0 else peak_v.copy()
    pads = np.full(n_peaks + n_comp, base_pad, dtype=np.float64)

    if n_comp > 0:
        f_eff = _eval_flux_map(ctx.ux, ctx.uy, ctx.ux, ctx.uy, ctx.uf, ctx.sigma)
        sig_eff = _sigma_f_array(ctx.sigma_f, f_eff)
        sig_comp = _sigma_f_array(ctx.sigma_f, ctx.uf)
        for k in range(n_comp):
            sig_min = min(ctx.sigma_0, float(sig_eff[k]))
            ratio = float(f_eff[k]) / (ctx.threshold * sig_min)
            r_core = 2.0 * ctx.sigma * math.sqrt(math.log(ratio)) if ratio > 1.0 else 0.0
            pads[n_peaks + k] = r_core + base_pad
    else:
        sig_comp = np.empty(0, dtype=np.float64)

    clusters = _sweep_overlap_clusters(all_u, all_v, pads)
    while True:
        expanded = False
        cluster_meta: list[tuple[list[int], list[int], float]] = []
        for members in clusters:
            p_ids = [m for m in members if m < n_peaks]
            c_ids = [m - n_peaks for m in members if m >= n_peaks]
            r_pad_c = _cluster_pad_radius(
                c_ids,
                ctx.uf,
                sig_comp,
                sigma=ctx.sigma,
                threshold=ctx.threshold,
                sigma_0=ctx.sigma_0,
                base_pad=base_pad,
            )
            cluster_meta.append((p_ids, c_ids, r_pad_c))
            for m in members:
                if r_pad_c > float(pads[m]):
                    pads[m] = r_pad_c
                    expanded = True
        if not expanded:
            return cluster_meta
        new_clusters = _sweep_overlap_clusters(all_u, all_v, pads)
        if len(new_clusters) == len(clusters):
            return cluster_meta
        clusters = new_clusters


def _member_domain_boxes(
    p_ids: list[int],
    c_ids: list[int],
    peak_u: NDArray[np.float64],
    peak_v: NDArray[np.float64],
    comp_u: NDArray[np.float64],
    comp_v: NDArray[np.float64],
    r_pad_cluster: float,
    pixel_scale: float,
) -> tuple[
    tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    int,
    int,
    int,
    int,
]:
    """Compute bounding pixel extents and clipped rectangles defining canonical domain ``D_C``."""
    u_m = np.concatenate([peak_u[p_ids], comp_u[c_ids]]) if c_ids else peak_u[p_ids]
    v_m = np.concatenate([peak_v[p_ids], comp_v[c_ids]]) if c_ids else peak_v[p_ids]
    i_min = int(math.floor((float(np.min(u_m)) - r_pad_cluster) / pixel_scale))
    i_max = int(math.ceil((float(np.max(u_m)) + r_pad_cluster) / pixel_scale))
    j_min = int(math.floor((float(np.min(v_m)) - r_pad_cluster) / pixel_scale))
    j_max = int(math.ceil((float(np.max(v_m)) + r_pad_cluster) / pixel_scale))
    bi0 = np.maximum(i_min, np.floor((u_m - r_pad_cluster) / pixel_scale).astype(np.int64))
    bi1 = np.minimum(i_max, np.ceil((u_m + r_pad_cluster) / pixel_scale).astype(np.int64))
    bj0 = np.maximum(j_min, np.floor((v_m - r_pad_cluster) / pixel_scale).astype(np.int64))
    bj1 = np.minimum(j_max, np.ceil((v_m + r_pad_cluster) / pixel_scale).astype(np.int64))
    return (bi0, bi1, bj0, bj1), i_min, i_max, j_min, j_max


def _fill_domain_mask(
    boxes: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    i0: int,
    i1: int,
    j0: int,
    j1: int,
) -> NDArray[np.bool_]:
    """Rasterize canonical domain union ``D_C`` onto subgrid ``[i0..i1] x [j0..j1]``."""
    b_i0, b_i1, b_j0, b_j1 = boxes
    mask = np.zeros((i1 - i0 + 1, j1 - j0 + 1), dtype=np.bool_)
    ov = np.flatnonzero((b_i1 >= i0) & (b_i0 <= i1) & (b_j1 >= j0) & (b_j0 <= j1))
    for k in ov.tolist():
        a0 = max(i0, int(b_i0[k])) - i0
        a1 = min(i1, int(b_i1[k])) - i0 + 1
        c0 = max(j0, int(b_j0[k])) - j0
        c1 = min(j1, int(b_j1[k])) - j0 + 1
        mask[a0:a1, c0:c1] = True
    return mask


def _eval_above_grid(
    i_lo: int,
    i_hi: int,
    j_lo: int,
    j_hi: int,
    *,
    in_domain: NDArray[np.bool_],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    ctx: _FootprintGridCtx,
) -> NDArray[np.bool_]:
    """Evaluate ``in_domain & ((S + n) >= threshold)`` with exact ``fsum`` on boundary pixels."""
    if not bool(np.any(in_domain)):
        return np.zeros_like(in_domain, dtype=np.bool_)

    u_vec = np.arange(i_lo, i_hi + 1, dtype=np.float64) * ctx.pixel_scale
    v_vec = np.arange(j_lo, j_hi + 1, dtype=np.float64) * ctx.pixel_scale
    u_grid, v_grid = np.meshgrid(u_vec, v_vec, indexing="ij")
    x_grid = u_grid * ctx.cos_t - v_grid * ctx.sin_t
    y_grid = u_grid * ctx.sin_t + v_grid * ctx.cos_t

    f0_grid = _eval_flux_map(x_grid, y_grid, ux, uy, uf, ctx.sigma)
    ferr_grid = _sigma_f_array(ctx.sigma_f, f0_grid)
    sig_grid = f0_grid / ferr_grid
    n_grid: NDArray[np.float64] | None = None
    if ctx.noise_field_fn is not None:
        n_grid = np.asarray(ctx.noise_field_fn(x_grid, y_grid), dtype=np.float64)
        if n_grid.shape != sig_grid.shape:
            raise ValueError(f"noise_field_fn returned shape {n_grid.shape}, expected {sig_grid.shape}.")
        if not bool(np.all(np.isfinite(n_grid))):
            raise ValueError("noise_field_fn must return finite values.")
        sig_grid = sig_grid + n_grid

    # Recompute exact math.fsum over all canonical emitters on pixels within 1e-11 of threshold
    # so direct and tiled component subsets agree to the last bit.
    near_tol = _FOOTPRINT_BOUNDARY_TOL * max(1.0, ctx.threshold)
    boundary = in_domain & (np.abs(sig_grid - ctx.threshold) <= near_tol)
    if bool(np.any(boundary)) and ctx.uf.size > 0:
        bi, bj = np.nonzero(boundary)
        inv_4s2 = 1.0 / (4.0 * ctx.sigma * ctx.sigma)
        f0_exact = np.empty(bi.size, dtype=np.float64)
        for idx_b, (ii, jj) in enumerate(zip(bi.tolist(), bj.tolist(), strict=True)):
            dx = float(x_grid[ii, jj]) - ctx.ux
            dy = float(y_grid[ii, jj]) - ctx.uy
            w = ctx.uf * np.exp(-(dx * dx + dy * dy) * inv_4s2)
            f0_exact[idx_b] = math.fsum(w.tolist())
        ferr_exact = _sigma_f_array(ctx.sigma_f, f0_exact)
        sig_exact = f0_exact / ferr_exact
        if n_grid is not None:
            sig_exact = sig_exact + n_grid[bi, bj]
        sig_grid[bi, bj] = sig_exact

    return np.asarray(in_domain & (sig_grid >= ctx.threshold), dtype=np.bool_)


def _compact_tiled_dsu(
    dsu: _DisjointSet,
    row_bottom: dict[int, NDArray[np.int64]],
    peak_raw_label: dict[int, int],
) -> _DisjointSet:
    """Compact tiled union-find to live roots referenced by active row edges and peaks."""
    live_roots: set[int] = set()
    for edge in row_bottom.values():
        for lbl in np.unique(edge[edge > 0]).tolist():
            live_roots.add(dsu.find(int(lbl)))
    for lbl in peak_raw_label.values():
        if lbl > 0:
            live_roots.add(dsu.find(lbl))

    root_to_new = {root: idx + 1 for idx, root in enumerate(sorted(live_roots))}
    for tj, edge in row_bottom.items():
        nz = edge > 0
        if bool(np.any(nz)):
            new_edge = np.zeros_like(edge)
            new_edge[nz] = [root_to_new[dsu.find(int(v))] for v in edge[nz].tolist()]
            row_bottom[tj] = new_edge
    for p, lbl in peak_raw_label.items():
        if lbl > 0:
            peak_raw_label[p] = root_to_new[dsu.find(lbl)]
    return _DisjointSet(len(root_to_new) + 1)


def _union_tile_edges(dsu: _DisjointSet, a: NDArray[np.int64], b: NDArray[np.int64]) -> None:
    """Union adjacent positive footprint labels along a shared tile boundary."""
    both = (a > 0) & (b > 0)
    if bool(np.any(both)):
        for la, lb in zip(a[both].tolist(), b[both].tolist(), strict=True):
            dsu.union(la, lb)


def _merge_cluster_single_tile(
    p_ids: list[int],
    peak_ij: list[tuple[int, int, int]],
    boxes: _DomainBoxes,
    extents: _GridExtents,
    ctx: _FootprintGridCtx,
) -> dict[int, int]:
    """Label footprints directly on canonical domain ``D_C`` when the cluster fits in one tile."""
    i_min, i_max, j_min, j_max = extents
    in_domain = _fill_domain_mask(boxes, i_min, i_max, j_min, j_max)
    above = _eval_above_grid(
        i_min, i_max, j_min, j_max, in_domain=in_domain, ux=ctx.ux, uy=ctx.uy, uf=ctx.uf, ctx=ctx
    )
    if not bool(np.any(above)):
        return {p: -(k + 1) for k, p in enumerate(p_ids)}
    grown = above if ctx.r_grow_px <= 0.0 else ((distance_transform_edt(~above) <= ctx.r_grow_px) & in_domain)
    labels, _ = ndimage_label(grown, structure=_CONN4)
    return {
        p: (lbl if (lbl := int(labels[pi_p - i_min, pj_p - j_min])) > 0 else -(k + 1))
        for k, (p, pi_p, pj_p) in enumerate(peak_ij)
    }


def _build_tile_schedule(
    boxes: _DomainBoxes,
    peak_ij: list[tuple[int, int, int]],
    i_min: int,
    j_min: int,
    ctx: _FootprintGridCtx,
) -> tuple[dict[int, set[int]], dict[tuple[int, int], list[tuple[int, int, int]]], NDArray[np.float64]]:
    """Build active tile coordinates, per-tile peak lists, and component cutoff radii."""
    b_i0, b_i1, b_j0, b_j1 = boxes
    tile_size = ctx.tile_size
    rows_by_ti: dict[int, set[int]] = {}
    for bi0, bi1, bj0, bj1 in zip(b_i0.tolist(), b_i1.tolist(), b_j0.tolist(), b_j1.tolist(), strict=True):
        for ti in range((bi0 - i_min) // tile_size, (bi1 - i_min) // tile_size + 1):
            rows_by_ti.setdefault(ti, set()).update(
                range((bj0 - j_min) // tile_size, (bj1 - j_min) // tile_size + 1)
            )

    peaks_by_tile: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for p, pi_p, pj_p in peak_ij:
        ti, tj = (pi_p - i_min) // tile_size, (pj_p - j_min) // tile_size
        rows_by_ti.setdefault(ti, set()).add(tj)
        peaks_by_tile.setdefault((ti, tj), []).append((p, pi_p, pj_p))

    # Component cutoffs bound omitted flux across all dropped emitters < 1e-16 * threshold * sigma_0.
    if ctx.uf.size > 0:
        per_comp_floor = (1e-16 * ctx.threshold * ctx.sigma_0) / float(ctx.uf.size)
        ratios = np.maximum(ctx.uf / per_comp_floor, 1.0)
        comp_cutoffs = 2.0 * ctx.sigma * np.sqrt(np.log(ratios))
    else:
        comp_cutoffs = np.empty(0, dtype=np.float64)
    return rows_by_ti, peaks_by_tile, comp_cutoffs


def _eval_tile_grown_mask(
    pad_extents: _GridExtents,
    interior_slices: tuple[slice, slice],
    boxes: _DomainBoxes,
    comp_cutoffs: NDArray[np.float64],
    ctx: _FootprintGridCtx,
) -> NDArray[np.bool_] | None:
    """Evaluate the grown footprint mask inside one tile interior, or ``None`` if empty."""
    pad_i0, pad_i1, pad_j0, pad_j1 = pad_extents
    in_domain_pad = _fill_domain_mask(boxes, pad_i0, pad_i1, pad_j0, pad_j1)
    in_domain_int = in_domain_pad[interior_slices[0], interior_slices[1]]
    if not bool(np.any(in_domain_int)):
        return None
    if ctx.uf.size > 0:
        local_mask = (
            (ctx.comp_u + comp_cutoffs >= pad_i0 * ctx.pixel_scale)
            & (ctx.comp_u - comp_cutoffs <= pad_i1 * ctx.pixel_scale)
            & (ctx.comp_v + comp_cutoffs >= pad_j0 * ctx.pixel_scale)
            & (ctx.comp_v - comp_cutoffs <= pad_j1 * ctx.pixel_scale)
        )
        loc_ux, loc_uy, loc_uf = ctx.ux[local_mask], ctx.uy[local_mask], ctx.uf[local_mask]
    else:
        loc_ux, loc_uy, loc_uf = ctx.ux, ctx.uy, ctx.uf
    above_pad = _eval_above_grid(
        pad_i0, pad_i1, pad_j0, pad_j1, in_domain=in_domain_pad, ux=loc_ux, uy=loc_uy, uf=loc_uf, ctx=ctx
    )
    if not bool(np.any(above_pad)):
        return None
    grown_pad = above_pad if ctx.r_grow_px <= 0.0 else (distance_transform_edt(~above_pad) <= ctx.r_grow_px)
    cand_int = grown_pad[interior_slices[0], interior_slices[1]] & in_domain_int
    return cand_int if bool(np.any(cand_int)) else None


def _merge_cluster_tiled_stream(
    p_ids: list[int],
    rows_by_ti: dict[int, set[int]],
    peaks_by_tile: dict[tuple[int, int], list[tuple[int, int, int]]],
    comp_cutoffs: NDArray[np.float64],
    boxes: _DomainBoxes,
    extents: _GridExtents,
    ctx: _FootprintGridCtx,
) -> dict[int, int]:
    """Stream halo-reconciled tiles over canonical domain ``D_C`` with live-root DSU compaction."""
    i_min, i_max, j_min, j_max = extents
    tile_size = ctx.tile_size
    halo = int(math.ceil(ctx.r_grow_px)) + 1
    dsu = _DisjointSet(1)  # Label 0 is background sentinel; active labels start at 1.
    compact_threshold = _FOOTPRINT_COMPACT_THRESHOLD
    peak_raw_label: dict[int, int] = {}
    prev_row_bottom: dict[int, NDArray[np.int64]] = {}
    prev_ti: int | None = None

    for ti in sorted(rows_by_ti):
        if prev_ti is None or ti != prev_ti + 1:
            prev_row_bottom.clear()
        curr_row_bottom: dict[int, NDArray[np.int64]] = {}
        prev_tj: int | None = None
        prev_right: NDArray[np.int64] | None = None

        pi0 = i_min + ti * tile_size
        pi1 = min(i_max, pi0 + tile_size - 1)
        pad_i0, pad_i1 = max(i_min, pi0 - halo), min(i_max, pi1 + halo)
        sl_i = slice(pi0 - pad_i0, pi1 - pad_i0 + 1)

        for tj in sorted(rows_by_ti[ti]):
            pj0 = j_min + tj * tile_size
            pj1 = min(j_max, pj0 + tile_size - 1)
            pad_j0, pad_j1 = max(j_min, pj0 - halo), min(j_max, pj1 + halo)
            sl_j = slice(pj0 - pad_j0, pj1 - pad_j0 + 1)
            peak_entries = peaks_by_tile.get((ti, tj), ())

            grown_int = _eval_tile_grown_mask(
                (pad_i0, pad_i1, pad_j0, pad_j1), (sl_i, sl_j), boxes, comp_cutoffs, ctx
            )
            if grown_int is None:
                for p, _, _ in peak_entries:
                    peak_raw_label[p] = 0
                prev_tj, prev_right = tj, None
                continue

            lbl_raw, n_lbl = ndimage_label(grown_int, structure=_CONN4)
            shift = dsu.add_labels(int(n_lbl)) - 1
            top_e = np.where(lbl_raw[0, :] > 0, lbl_raw[0, :].astype(np.int64) + shift, 0)
            bot_e = np.where(lbl_raw[-1, :] > 0, lbl_raw[-1, :].astype(np.int64) + shift, 0)
            left_e = np.where(lbl_raw[:, 0] > 0, lbl_raw[:, 0].astype(np.int64) + shift, 0)
            right_e = np.where(lbl_raw[:, -1] > 0, lbl_raw[:, -1].astype(np.int64) + shift, 0)

            for p, pi_p, pj_p in peak_entries:
                raw_v = int(lbl_raw[pi_p - pi0, pj_p - pj0])
                peak_raw_label[p] = raw_v + shift if raw_v > 0 else 0

            top_nbr = prev_row_bottom.get(tj)
            if top_nbr is not None:
                _union_tile_edges(dsu, top_nbr, top_e)
            if prev_right is not None and prev_tj == tj - 1:
                _union_tile_edges(dsu, prev_right, left_e)

            if bool(np.any(bot_e > 0)):
                curr_row_bottom[tj] = bot_e
            prev_tj = tj
            prev_right = right_e if bool(np.any(right_e > 0)) else None

        prev_row_bottom = curr_row_bottom
        prev_ti = ti
        if len(dsu.parent) >= compact_threshold:
            dsu = _compact_tiled_dsu(dsu, prev_row_bottom, peak_raw_label)
            compact_threshold = max(_FOOTPRINT_COMPACT_THRESHOLD, 2 * len(dsu.parent))

    return {
        p: (dsu.find(raw_l) if (raw_l := peak_raw_label[p]) > 0 else -(k + 1)) for k, p in enumerate(p_ids)
    }


def _merge_cluster_footprints(
    p_ids: list[int],
    peak_u: NDArray[np.float64],
    peak_v: NDArray[np.float64],
    boxes: _DomainBoxes,
    extents: _GridExtents,
    ctx: _FootprintGridCtx,
) -> dict[int, int]:
    """Label footprints on canonical domain ``D_C`` directly (1 tile) or via halo-reconciled tiles."""
    i_min, i_max, j_min, j_max = extents
    peak_ij = [
        (
            p,
            int(math.floor(float(peak_u[p]) / ctx.pixel_scale + 0.5)),
            int(math.floor(float(peak_v[p]) / ctx.pixel_scale + 0.5)),
        )
        for p in p_ids
    ]
    if i_max - i_min + 1 <= ctx.tile_size and j_max - j_min + 1 <= ctx.tile_size:
        return _merge_cluster_single_tile(p_ids, peak_ij, boxes, extents, ctx)
    rows_by_ti, peaks_by_tile, comp_cutoffs = _build_tile_schedule(boxes, peak_ij, i_min, j_min, ctx)
    return _merge_cluster_tiled_stream(p_ids, rows_by_ti, peaks_by_tile, comp_cutoffs, boxes, extents, ctx)


def _relabel_peak_keys(raw_keys: list[tuple[int, int]]) -> NDArray[np.int64]:
    """Map per-peak ``(cluster_idx, local_label)`` keys to canonical ``0..n-1`` IDs by appearance."""
    key_to_id: dict[tuple[int, int], int] = {}
    out = np.empty(len(raw_keys), dtype=np.int64)
    next_id = 0
    for i, key in enumerate(raw_keys):
        fid = key_to_id.get(key)
        if fid is None:
            fid = next_id
            key_to_id[key] = fid
            next_id += 1
        out[i] = fid
    return out


def _merge_gaussian_footprints_canonical(
    px_arr: NDArray[np.float64],
    py_arr: NDArray[np.float64],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    *,
    sigma_val: float,
    ps_val: float,
    thresh_val: float,
    grow_val: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    noise_field_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None,
    rot_val: float = 0.0,
    tile_size: int = _FOOTPRINT_TILE_SIZE,
) -> NDArray[np.int64]:
    """Label merged footprints for pre-validated peaks and canonicalized positive components."""
    n_peaks = px_arr.size
    if n_peaks == 0:
        return np.empty(0, dtype=np.int64)
    if n_peaks == 1:
        return np.array([0], dtype=np.int64)

    theta = math.radians(rot_val)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    peak_u = px_arr * cos_t + py_arr * sin_t
    peak_v = -px_arr * sin_t + py_arr * cos_t
    comp_u = ux * cos_t + uy * sin_t
    comp_v = -ux * sin_t + uy * cos_t

    r_grow = grow_val * sigma_val
    ctx = _FootprintGridCtx(
        ux=ux,
        uy=uy,
        uf=uf,
        comp_u=comp_u,
        comp_v=comp_v,
        sigma=sigma_val,
        pixel_scale=ps_val,
        threshold=thresh_val,
        r_grow_px=r_grow / ps_val,
        cos_t=cos_t,
        sin_t=sin_t,
        sigma_f=sigma_f,
        sigma_0=_sigma_f_scalar(sigma_f, 0.0),
        noise_field_fn=noise_field_fn,
        tile_size=tile_size,
    )
    clusters = _cluster_boxes_fixed_point(peak_u, peak_v, ctx, r_grow)
    raw_keys: list[tuple[int, int]] = [(0, 0)] * n_peaks
    for cl_idx, (p_ids, c_ids, r_pad_c) in enumerate(clusters):
        if len(p_ids) == 0:
            continue
        if len(p_ids) == 1:
            raw_keys[p_ids[0]] = (cl_idx, 0)
            continue

        boxes, i_min, i_max, j_min, j_max = _member_domain_boxes(
            p_ids, c_ids, peak_u, peak_v, comp_u, comp_v, r_pad_c, ps_val
        )
        cl_labels = _merge_cluster_footprints(p_ids, peak_u, peak_v, boxes, (i_min, i_max, j_min, j_max), ctx)
        for p, lbl in cl_labels.items():
            raw_keys[p] = (cl_idx, lbl)

    return _relabel_peak_keys(raw_keys)


def merge_gaussian_footprints(
    peak_x: ArrayLike,
    peak_y: ArrayLike,
    comp_x: ArrayLike,
    comp_y: ArrayLike,
    comp_flux: ArrayLike,
    *,
    sigma: float,
    pixel_scale: float,
    threshold: float,
    footprint_grow_nsigma: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    noise_field_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None,
    rotation_deg: float = 0.0,
) -> NDArray[np.int64]:
    """Group detected peaks into merged 4-connected grown pixel footprints on the visit grid.

    Evaluates ``S(x) + n(x) >= threshold`` on integer pixel centers anchored at the
    visit pointing in the rotated pixel frame ``(u, v)`` restricted to the canonical
    member-padded pixel union ``D_C`` of each fixed-point reconciled cluster, dilates
    above-threshold pixels within ``D_C`` by an exact Euclidean radius of
    ``footprint_grow_nsigma * sigma``, and labels 4-connected footprints. Multi-peak
    clusters whose bounding box exceeds ``256 x 256`` pixels switch automatically to
    streaming halo-reconciled tiled evaluation over the exact same domain ``D_C`` with
    exact ``math.fsum`` boundary-pixel parity and compacted union-find state. Any peak
    falling outside all pixel footprints receives its own singleton footprint ID (peaks
    are never removed by the pixel grid).

    Parameters
    ----------
    peak_x, peak_y : 1D array-like of float
        Detected peak tangent-plane coordinates in arcseconds [arcsec].
    comp_x, comp_y : 1D array-like of float
        Scene component tangent-plane coordinates in arcseconds [arcsec].
    comp_flux : 1D array-like of float
        Noise-free component fluxes in nanoJanskys [nJy] (non-negative).
    sigma : float
        Circular Gaussian PSF width ``sigma`` in arcseconds [arcsec] (> 0).
    pixel_scale : float
        Detector pixel scale in arcseconds per pixel [arcsec / px] (> 0).
    threshold : float
        Detection significance threshold ``S + n >= threshold`` [dimensionless] (> 0).
    footprint_grow_nsigma : float
        Isotropic footprint growth radius in units of PSF ``sigma`` (>= 0).
    sigma_f : callable
        Vectorized flux-error callable accepting a 1D ``float64`` flux array [nJy]
        and returning strictly positive finite flux errors [nJy].
    noise_field_fn : callable, optional
        Callable ``(x_grid, y_grid) -> n_grid`` evaluating the unit-variance visit
        noise field on 2D tangent-plane arrays [arcsec]. Defaults to zero noise when
        ``None``.
    rotation_deg : float, default 0.0
        Visit sky rotation angle in degrees [deg] defining the pixel frame ``(u, v)``.

    Returns
    -------
    numpy.ndarray of int64
        1D canonical footprint IDs in ``0..n_footprints-1`` (ordered by first peak
        appearance), with length matching ``peak_x``.

    Raises
    ------
    ValueError
        If scalar parameters are invalid, arrays have mismatched shapes, coordinates
        are non-finite, component fluxes are non-finite or negative, ``sigma_f``
        returns invalid shapes or non-positive/non-finite values, or ``noise_field_fn``
        returns invalid shapes or non-finite values.
    """
    sigma_val = require_float(sigma, name="sigma", min_val=0.0, strict_min=True)
    ps_val = require_float(pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True)
    thresh_val = require_float(threshold, name="threshold", min_val=0.0, strict_min=True)
    grow_val = require_float(footprint_grow_nsigma, name="footprint_grow_nsigma", min_val=0.0)
    rot_val = require_float(rotation_deg, name="rotation_deg")

    px_arr = coerce_float64_array(peak_x, name="peak_x")
    py_arr = coerce_float64_array(peak_y, name="peak_y")
    if px_arr.ndim != 1 or py_arr.ndim != 1:
        raise ValueError("peak_x and peak_y must be 1D arrays.")
    if px_arr.shape[0] != py_arr.shape[0]:
        raise ValueError(f"peak_x and peak_y lengths must match ({px_arr.shape[0]} vs {py_arr.shape[0]}).")
    if px_arr.size > 0 and not (bool(np.all(np.isfinite(px_arr))) and bool(np.all(np.isfinite(py_arr)))):
        raise ValueError("peak_x and peak_y coordinates must be finite.")

    ux, uy, uf = _canonicalize_components(comp_x, comp_y, comp_flux)
    return _merge_gaussian_footprints_canonical(
        px_arr,
        py_arr,
        ux,
        uy,
        uf,
        sigma_val=sigma_val,
        ps_val=ps_val,
        thresh_val=thresh_val,
        grow_val=grow_val,
        sigma_f=sigma_f,
        noise_field_fn=noise_field_fn,
        rot_val=rot_val,
    )


def _climb_and_merge_candidates(
    x0: NDArray[np.float64],
    y0: NDArray[np.float64],
    snr_perf: NDArray[np.float64],
    draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    comps: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    *,
    sigma: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    visit: VisitContext,
    max_centroid_shift: float,
    sampler: KeyedSampler,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Climb noisy peaks from all candidates and merge distinct converged climbs within ``1e-3*sigma``."""
    cell_i, cell_j, slot = draw_keys
    comp_x, comp_y, comp_flux = comps
    f0_start = _eval_flux_map(x0, y0, comp_x, comp_y, comp_flux, sigma)
    sigma_hat = _sigma_f_array(sigma_f, f0_start)

    n_cand = x0.size
    cx = np.empty(n_cand, dtype=np.float64)
    cy = np.empty(n_cand, dtype=np.float64)
    converged = np.empty(n_cand, dtype=np.bool_)
    for m in range(n_cand):
        mx, my, conv = _climb_noisy_peak(
            float(x0[m]),
            float(y0[m]),
            f0_start=float(f0_start[m]),
            sigma_hat=float(sigma_hat[m]),
            comp_x=comp_x,
            comp_y=comp_y,
            comp_flux=comp_flux,
            sigma=sigma,
            pixel_scale=visit.pixel_scale,
            max_centroid_shift=max_centroid_shift,
            sampler=sampler,
            obs_idx=visit.obs_idx,
        )
        cx[m], cy[m], converged[m] = mx, my, conv

    if n_cand == 1:
        return cx, cy, cell_i, cell_j, slot

    # Merge distinct converged climbs landing within 1e-3 * sigma; fallbacks never merge here.
    win_idx = _merge_converged_peaks(
        cx, cy, converged, x0, y0, snr_perf, cell_i, cell_j, slot, merge_tol=_PEAK_MERGE_TOL_NSIGMA * sigma
    )
    return cx[win_idx], cy[win_idx], cell_i[win_idx], cell_j[win_idx], slot[win_idx]


def _build_detections_frame(
    cx_k: NDArray[np.float64],
    cy_k: NDArray[np.float64],
    snr_k: NDArray[np.float64],
    draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    *,
    scene_id: int | NDArray[np.int64],
    obs_idx: int | NDArray[np.int64],
    sampler: KeyedSampler,
    sort_canonical: bool = False,
) -> pd.DataFrame:
    """Project surviving detections to sky and build the canonical detections DataFrame."""
    ci_k, cj_k, sl_k = draw_keys
    n_det = cx_k.size
    if sort_canonical and n_det > 1:
        order = np.lexsort((sl_k, cj_k, ci_k, cy_k, cx_k, -snr_k))
        cx_k, cy_k, snr_k = cx_k[order], cy_k[order], snr_k[order]
        ci_k, cj_k, sl_k = ci_k[order], cj_k[order], sl_k[order]

    det_ra, det_dec = sampler.tangent_to_sky(cx_k, cy_k, obs_idx)
    sids_col = (
        scene_id.astype(np.int64, copy=False)
        if isinstance(scene_id, np.ndarray)
        else np.full(n_det, scene_id, dtype=np.int64)
    )
    obs_col = (
        obs_idx.astype(np.int64, copy=False)
        if isinstance(obs_idx, np.ndarray)
        else np.full(n_det, obs_idx, dtype=np.int64)
    )
    nan_col = np.full(n_det, np.nan, dtype=np.float64)
    all_na_oid = pd.arrays.IntegerArray(
        np.zeros(n_det, dtype=np.int64), np.ones(n_det, dtype=np.bool_), copy=False
    )
    return pd.DataFrame(
        {
            "scene_id": sids_col,
            "obs_idx": obs_col,
            "ra": det_ra.astype(np.float64, copy=False),
            "dec": det_dec.astype(np.float64, copy=False),
            "ra_err": nan_col,
            "dec_err": nan_col,
            "flux": nan_col,
            "fluxerr": nan_col,
            "snr": snr_k.astype(np.float64, copy=False),
            "ap_flux": nan_col,
            "ap_fluxerr": nan_col,
            "ixx": nan_col,
            "iyy": nan_col,
            "ixy": nan_col,
            "ixx_psf": nan_col,
            "iyy_psf": nan_col,
            "ixy_psf": nan_col,
            "local_object_id": all_na_oid,
            "_draw_cell_i": ci_k.astype(np.int64, copy=False),
            "_draw_cell_j": cj_k.astype(np.int64, copy=False),
            "_draw_slot": sl_k.astype(np.int64, copy=False),
        },
        copy=True,
    )


class GaussianDetection(_TabularStageMixin, DetectionStage):
    """Per-visit tabular detection stage climbing noisy Gaussian PSF peaks and merging footprints.

    Climbs the local noisy surface ``G(x) = F_0(x) + sigma_hat * n(x)`` from each
    candidate using safeguarded eigendecomposition Newton steps (falling back to the
    candidate position if unconverged or if the shift exceeds ``max_centroid_shift``
    pixels), merges distinct converged climbs landing within ``1e-3 * sigma``,
    thresholds at ``S(c) + n(c) >= threshold``, and optionally merges peaks sharing a
    grown 4-connected pixel footprint when ``deblend=False``.

    Parameters
    ----------
    threshold : float, default 5.0
        Minimum noisy significance ``S(c) + n(c)`` [dimensionless] required for a
        detection (> 0).
    footprint_grow_nsigma : float, default 2.4
        Footprint dilation radius in units of PSF ``sigma`` (>= 0).
    max_centroid_shift : float, default 5.0
        Maximum allowed centroid climb distance ``|c - x_0|`` in pixels [px] (>= 0;
        ``0.0`` disables climbing and keeps exact candidate positions).
    deblend : bool, default False
        If ``False``, emit one detection per merged footprint at its highest-significance
        peak; if ``True``, emit one detection per thresholded peak.

    Raises
    ------
    ValueError
        If ``threshold``, ``footprint_grow_nsigma``, or ``max_centroid_shift`` is
        non-finite, boolean, or outside its valid range.
    TypeError
        If ``deblend`` is not a boolean.
    """

    reads_columns: Mapping[str, tuple[str, ...]] = {
        "candidates": ("ra", "dec", "snr_perfect", "_draw_cell_i", "_draw_cell_j", "_draw_slot")
    }
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": (
            "scene_id",
            "obs_idx",
            "ra",
            "dec",
            "snr",
            "_draw_cell_i",
            "_draw_cell_j",
            "_draw_slot",
        )
    }

    def __init__(
        self,
        threshold: float = 5.0,
        footprint_grow_nsigma: float = 2.4,
        max_centroid_shift: float = 5.0,
        deblend: bool = False,
    ) -> None:
        self.threshold: float = require_float(threshold, name="threshold", min_val=0.0, strict_min=True)
        self.footprint_grow_nsigma: float = require_float(
            footprint_grow_nsigma, name="footprint_grow_nsigma", min_val=0.0
        )
        self.max_centroid_shift: float = require_float(
            max_centroid_shift, name="max_centroid_shift", min_val=0.0
        )
        if not isinstance(deblend, bool | np.bool_):
            raise TypeError(f"deblend must be a bool, got {type(deblend).__name__}.")
        self.deblend: bool = bool(deblend)

    def required_interaction_radius(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
    ) -> float:
        """Return baseline footprint-merge interaction radius [arcsec] for ``survey_info``.

        When ``deblend=False`` and ``survey_info.obstable`` has at least one visit,
        returns ``2 * footprint_grow_nsigma * max(psf_sigma)`` as a necessary
        configured lower bound (flux-dependent above-threshold footprint growth and
        centroid climb are runtime-dependent). Returns ``0.0`` when ``deblend=True``,
        ``footprint_grow_nsigma == 0.0``, or the observation table is empty.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Unused square cutout width [px] from the ``Stage`` protocol.

        Returns
        -------
        float
            Non-negative footprint-merge interaction radius in arcseconds [arcsec].
        """
        _ = stamp_size
        if self.deblend or self.footprint_grow_nsigma == 0.0 or len(survey_info.obstable) == 0:
            return 0.0
        obstable = survey_info.obstable
        psf_sigmas = compute_psf_sigma(obstable, np.arange(len(obstable), dtype=np.int64))
        return 2.0 * self.footprint_grow_nsigma * float(np.max(psf_sigmas))

    def _merge_detected_footprints(
        self,
        cx_k: NDArray[np.float64],
        cy_k: NDArray[np.float64],
        snr_k: NDArray[np.float64],
        draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
        comps: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        *,
        sigma: float,
        sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
        visit: VisitContext,
        sampler: KeyedSampler,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    ]:
        """Merge thresholded peaks sharing a grown pixel footprint when ``deblend=False``."""
        ci_k, cj_k, sl_k = draw_keys
        comp_x, comp_y, comp_flux = comps
        fp_ids = _merge_gaussian_footprints_canonical(
            cx_k,
            cy_k,
            comp_x,
            comp_y,
            comp_flux,
            sigma_val=sigma,
            ps_val=visit.pixel_scale,
            thresh_val=self.threshold,
            grow_val=self.footprint_grow_nsigma,
            sigma_f=sigma_f,
            noise_field_fn=lambda gx, gy: sampler.noise_field_tangent(gx, gy, visit.obs_idx),
            rot_val=visit.rotation,
        )
        fp_groups: dict[int, list[int]] = {}
        for idx_k, fid in enumerate(fp_ids.tolist()):
            fp_groups.setdefault(int(fid), []).append(idx_k)
        fp_idx = _select_group_winners(fp_groups, snr_k, cx_k, cy_k, ci_k, cj_k, sl_k)
        return cx_k[fp_idx], cy_k[fp_idx], snr_k[fp_idx], (ci_k[fp_idx], cj_k[fp_idx], sl_k[fp_idx])

    def _detect_single_visit(
        self,
        x0: NDArray[np.float64],
        y0: NDArray[np.float64],
        snr_perf: NDArray[np.float64],
        draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
        comps: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        *,
        sigma: float,
        sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
        visit: VisitContext,
        scene_id: int,
        sampler: KeyedSampler,
    ) -> pd.DataFrame | None:
        """Climb, threshold, optionally merge footprints, and format detections for one visit."""
        cx_w, cy_w, ci_w, cj_w, sl_w = _climb_and_merge_candidates(
            x0,
            y0,
            snr_perf,
            draw_keys,
            comps,
            sigma=sigma,
            sigma_f=sigma_f,
            visit=visit,
            max_centroid_shift=self.max_centroid_shift,
            sampler=sampler,
        )
        f0_peak = _eval_flux_map(cx_w, cy_w, comps[0], comps[1], comps[2], sigma)
        ferr_peak = _sigma_f_array(sigma_f, f0_peak)
        noisy_snr = f0_peak / ferr_peak + sampler.noise_field_tangent(cx_w, cy_w, visit.obs_idx)

        keep = noisy_snr >= self.threshold
        if not bool(np.any(keep)):
            return None

        cx_k, cy_k, snr_k = cx_w[keep], cy_w[keep], noisy_snr[keep]
        keys_k = (ci_w[keep], cj_w[keep], sl_w[keep])
        if not self.deblend and cx_k.size >= 2:
            cx_k, cy_k, snr_k, keys_k = self._merge_detected_footprints(
                cx_k,
                cy_k,
                snr_k,
                keys_k,
                comps,
                sigma=sigma,
                sigma_f=sigma_f,
                visit=visit,
                sampler=sampler,
            )
        return _build_detections_frame(
            cx_k,
            cy_k,
            snr_k,
            keys_k,
            scene_id=scene_id,
            obs_idx=visit.obs_idx,
            sampler=sampler,
            sort_canonical=True,
        )

    def run(self, work: Workspace) -> None:
        """Climb noisy peaks from ``work["candidates"]`` and write ``work["detections"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``components``, ``candidates``, and
            visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` lacks valid PSF width, pixel scale, or ``sigma_f``.
        ValueError
            If ``work["candidates"]`` supplies invalid coordinates, non-finite or
            boolean ``snr_perfect``, or invalid/negative/duplicate draw-key columns.
        """
        visit, sigma, sigma_f = _require_tabular_visit(work, stage_name="GaussianDetection")
        candidates = work["candidates"]
        if candidates is None or len(candidates) == 0:
            work["detections"] = _empty_tabular_detections_frame()
            return

        cand_df = (
            candidates if has_default_range_index(candidates.index) else candidates.reset_index(drop=True)
        )
        comps = _extract_visit_positive_components(work, obs_idx=visit.obs_idx)
        ra0, dec0 = _extract_sky_coords(cand_df, context="Candidates")
        snr_perf = coerce_float64_array(cand_df["snr_perfect"], name="Candidates column 'snr_perfect'")
        if not bool(np.all(np.isfinite(snr_perf))):
            raise ValueError("Candidates 'snr_perfect' values must be finite.")
        cell_i, cell_j, slot, _ = _resolve_tabular_draw_keys(
            cand_df,
            sampler=work.sampler,
            obs_idx=visit.obs_idx,
            psf_sigma=sigma,
            context="Candidates",
            allow_derive=False,
        )
        x0, y0 = work.sampler.sky_to_tangent(ra0, dec0, visit.obs_idx)
        det_df = self._detect_single_visit(
            x0,
            y0,
            snr_perf,
            (cell_i, cell_j, slot),
            comps,
            sigma=sigma,
            sigma_f=sigma_f,
            visit=visit,
            scene_id=work.scene.scene_id,
            sampler=work.sampler,
        )
        work["detections"] = _empty_tabular_detections_frame() if det_df is None else det_df

    def _run_batch_unique_subset(
        self,
        batch: BatchWorkspace,
        sids: NDArray[np.int64],
        obs_idx: NDArray[np.int64],
        obs_pos: NDArray[np.int64],
        ra0: NDArray[np.float64],
        dec0: NDArray[np.float64],
        keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
        ps: NDArray[np.float64],
        sigma: NDArray[np.float64],
    ) -> pd.DataFrame | None:
        """Vectorized ``K = 1`` climb and threshold path for unique ``(scene_id, obs_idx)`` candidates."""
        ctx = batch.context
        comp_ra, comp_dec, comp_flux = batch.component_for_rows(sids, obs_idx)
        kappa = ctx._kappa_for_obs_pos(obs_pos)
        x0, y0 = batch.sampler.sky_to_tangent(ra0, dec0, obs_idx)
        comp_x, comp_y = _project_positive_components_batch(
            comp_ra, comp_dec, comp_flux, obs_idx, batch.sampler
        )

        f0_start = _eval_k1_flux_batch(x0, y0, comp_x, comp_y, comp_flux, sigma)
        sigma_hat = ctx._sigma_f_for_kappa(f0_start, obs_idx, kappa)
        cx_w, cy_w = _climb_noisy_peak_batch(
            x0,
            y0,
            f0_start=f0_start,
            sigma_hat=sigma_hat,
            comp_x=comp_x,
            comp_y=comp_y,
            comp_flux=comp_flux,
            sigma=sigma,
            pixel_scale=ps,
            max_centroid_shift=self.max_centroid_shift,
            sampler=batch.sampler,
            obs_idx=obs_idx,
        )

        f0_peak = _eval_k1_flux_batch(cx_w, cy_w, comp_x, comp_y, comp_flux, sigma)
        ferr_peak = ctx._sigma_f_for_kappa(f0_peak, obs_idx, kappa)
        noisy_snr = f0_peak / ferr_peak + batch.sampler.noise_field_tangent(cx_w, cy_w, obs_idx)

        keep = noisy_snr >= self.threshold
        if not bool(np.any(keep)):
            return None
        ci, cj, sl = keys
        return _build_detections_frame(
            cx_w[keep],
            cy_w[keep],
            noisy_snr[keep],
            (ci[keep], cj[keep], sl[keep]),
            scene_id=sids[keep],
            obs_idx=obs_idx[keep],
            sampler=batch.sampler,
        )

    def _run_batch_duplicate_group(
        self,
        batch: BatchWorkspace,
        sid: int,
        oi: int,
        obs_pos_1: NDArray[np.int64],
        ra_g: NDArray[np.float64],
        dec_g: NDArray[np.float64],
        snr_g: NDArray[np.float64],
        keys_g: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
        *,
        ps_v: float,
        rot_v: float,
        sig_v: float,
    ) -> pd.DataFrame | None:
        """Delegate a multi-candidate ``(scene_id, obs_idx)`` group to canonical per-visit helpers."""
        ctx = batch.context
        sid_1 = np.array([sid], dtype=np.int64)
        oi_1 = np.array([oi], dtype=np.int64)
        comp_ra, comp_dec, comp_flux = batch.component_for_rows(sid_1, oi_1)
        flt_val = str(ctx._obs_filter_col[obs_pos_1[0]])
        mjd_val = float(ctx._obs_mjd_col[obs_pos_1[0]])
        kappa_raw = ctx._kappa_for_obs_pos(obs_pos_1)
        kappa_val = float(kappa_raw) if isinstance(kappa_raw, float) else float(kappa_raw[0])
        if comp_flux[0] > 0.0:
            cx_c, cy_c = batch.sampler.sky_to_tangent(comp_ra, comp_dec, oi)
            comps = _canonicalize_components(cx_c, cy_c, comp_flux)
        else:
            comps = _EMPTY_COMPONENTS

        def _sigma_f_visit(flux_in: ArrayLike) -> NDArray[np.float64]:
            arr = np.asarray(flux_in, dtype=np.float64)
            flat = arr.ravel()
            if flat.size == 0:
                return np.empty(arr.shape, dtype=np.float64)
            obs_vec = np.full(flat.size, oi, dtype=np.int64)
            return ctx._sigma_f_for_kappa(flat, obs_vec, kappa_val).reshape(arr.shape)

        visit_ctx = VisitContext(
            obs_idx=oi,
            mjd=mjd_val,
            filter=flt_val,
            pixel_scale=ps_v,
            rotation=rot_v,
            psf_sigma=sig_v,
            sigma_f=_sigma_f_visit,
        )
        x0, y0 = batch.sampler.sky_to_tangent(ra_g, dec_g, oi)
        return self._detect_single_visit(
            x0,
            y0,
            snr_g,
            keys_g,
            comps,
            sigma=sig_v,
            sigma_f=_sigma_f_visit,
            visit=visit_ctx,
            scene_id=sid,
            sampler=batch.sampler,
        )

    def _run_batch_with_duplicates(
        self,
        batch: BatchWorkspace,
        cand_sids: NDArray[np.int64],
        cand_obs: NDArray[np.int64],
        cand_slots: NDArray[np.int64],
        obs_pos: NDArray[np.int64],
        ra0: NDArray[np.float64],
        dec0: NDArray[np.float64],
        snr_perf: NDArray[np.float64],
        draw_keys: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
        ps: NDArray[np.float64],
        rot: NDArray[np.float64],
        sigma: NDArray[np.float64],
    ) -> pd.DataFrame:
        """Process mixed unique and multi-candidate ``(scene_id, obs_idx)`` groups in one batch."""
        ctx = batch.context
        cell_i, cell_j, slot = draw_keys
        keys = cand_slots * ctx._obs_stride + cand_obs
        _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        is_dup = counts[inv] > 1
        parts: list[pd.DataFrame] = []
        if bool(np.any(~is_dup)):
            u = ~is_dup
            u_df = self._run_batch_unique_subset(
                batch,
                cand_sids[u],
                cand_obs[u],
                obs_pos[u],
                ra0[u],
                dec0[u],
                (cell_i[u], cell_j[u], slot[u]),
                ps[u],
                sigma[u],
            )
            if u_df is not None:
                parts.append(u_df)

        dup_idx = np.flatnonzero(is_dup)
        dup_keys = keys[dup_idx]
        order = np.argsort(dup_keys, kind="mergesort")
        starts, stops = _sorted_run_spans(dup_keys[order])
        for st, en in zip(starts.tolist(), stops.tolist(), strict=True):
            g = dup_idx[order[st:en]]
            g0 = int(g[0])
            g_df = self._run_batch_duplicate_group(
                batch,
                int(cand_sids[g0]),
                int(cand_obs[g0]),
                obs_pos[g0 : g0 + 1],
                ra0[g],
                dec0[g],
                snr_perf[g],
                (cell_i[g], cell_j[g], slot[g]),
                ps_v=float(ps[g0]),
                rot_v=float(rot[g0]),
                sig_v=float(sigma[g0]),
            )
            if g_df is not None:
                parts.append(g_df)

        if not parts:
            return _empty_tabular_detections_frame()
        if len(parts) == 1:
            return parts[0]
        merged = pd.concat(parts, ignore_index=True)
        obs_pos = ctx._obs_positions_for_rows(merged["scene_id"], merged["obs_idx"])
        if obs_pos.size > 1 and not bool(np.all(obs_pos[1:] >= obs_pos[:-1])):
            merged = merged.iloc[np.argsort(obs_pos, kind="mergesort")].reset_index(drop=True)
        return merged

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Climb noisy peaks from ``batch["candidates"]`` and write ``batch["detections"]``.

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
            If ``batch["candidates"]`` has invalid coordinates, non-finite ``snr_perfect``,
            or invalid/duplicate draw-key columns within a ``(scene_id, obs_idx)`` visit.
        """
        ps_all, rot_all, sigma_all = _require_tabular_batch(batch, stage_name="GaussianDetection")
        candidates = batch["candidates"]
        if candidates is None or len(candidates) == 0:
            batch["detections"] = _empty_tabular_detections_frame()
            return

        cand_df = (
            candidates if has_default_range_index(candidates.index) else candidates.reset_index(drop=True)
        )
        ctx = batch.context
        cand_sids = series_to_int64(cand_df["scene_id"], name="Candidates column 'scene_id'")
        cand_obs = series_to_int64(cand_df["obs_idx"], name="Candidates column 'obs_idx'")
        cand_slots = ctx._scene_slots(cand_sids)
        ra0, dec0 = _extract_sky_coords(cand_df, context="Candidates")
        snr_perf = coerce_float64_array(cand_df["snr_perfect"], name="Candidates column 'snr_perfect'")
        if not bool(np.all(np.isfinite(snr_perf))):
            raise ValueError("Candidates 'snr_perfect' values must be finite.")

        obs_pos = ctx._require_present_obs_positions_for_slots(cand_slots, cand_obs)
        ps, rot, sigma = ps_all[obs_pos], rot_all[obs_pos], sigma_all[obs_pos]
        cell_i, cell_j, slot, _, has_dups = _resolve_tabular_draw_keys_batch(
            cand_df,
            scene_slots=cand_slots,
            obs_idx=cand_obs,
            obs_stride=ctx._obs_stride,
            psf_sigma=None,
            sampler=batch.sampler,
            context="Candidates",
            allow_derive=False,
        )
        keys = (cell_i, cell_j, slot)
        if not has_dups:
            det_out = self._run_batch_unique_subset(
                batch, cand_sids, cand_obs, obs_pos, ra0, dec0, keys, ps, sigma
            )
            batch["detections"] = _empty_tabular_detections_frame() if det_out is None else det_out
            return
        batch["detections"] = self._run_batch_with_duplicates(
            batch, cand_sids, cand_obs, cand_slots, obs_pos, ra0, dec0, snr_perf, keys, ps, rot, sigma
        )
