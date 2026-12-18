"""Closed-form noisy peak climbing, bounded-memory footprint merging, and ``GaussianDetection``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as ndimage_label
from scipy.spatial import cKDTree

from .._validation import coerce_float64_array, require_float, series_to_int64
from ..sampler import KeyedSampler, _extract_sky_coords, _validate_unique_draw_keys
from ..stages import DetectionStage
from ..workspace import Workspace
from ._common import (
    _canonicalize_components,
    _check_tabular_compatibility,
    _DisjointSet,
    _empty_tabular_detections_frame,
    _eval_flux_map,
    _eval_flux_map_derivatives_scalar,
    _extract_visit_positive_components,
    _require_tabular_visit,
    _sigma_f_array,
    _sigma_f_scalar,
    _sym2x2_eigh,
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
_PEAK_MERGE_TOL_NSIGMA: float = 1e-3

_FOOTPRINT_DIRECT_MAX_PIXELS: int = 262_144
_FOOTPRINT_TILE_SIZE: int = 256
_FOOTPRINT_COMPACT_THRESHOLD: int = 65_536
_FOOTPRINT_BOUNDARY_TOL: float = 1e-11
_CONN4: NDArray[np.int8] = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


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
    comp_u: NDArray[np.float64],
    comp_v: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    *,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    sigma: float,
    pixel_scale: float,
    threshold: float,
    r_grow: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    sigma_0: float,
) -> list[tuple[list[int], list[int], float]]:
    """Build fixed-point-reconciled clusters ``(peak_indices, comp_indices, r_pad_cluster)``."""
    n_peaks = peak_u.size
    n_comp = comp_u.size
    base_pad = r_grow + 3.0 * sigma + 2.0 * pixel_scale

    all_u = np.concatenate([peak_u, comp_u]) if n_comp > 0 else peak_u.copy()
    all_v = np.concatenate([peak_v, comp_v]) if n_comp > 0 else peak_v.copy()
    pads = np.full(n_peaks + n_comp, base_pad, dtype=np.float64)

    if n_comp > 0:
        f_eff = _eval_flux_map(ux, uy, ux, uy, comp_flux, sigma)
        sig_eff = _sigma_f_array(sigma_f, f_eff)
        sig_comp = _sigma_f_array(sigma_f, comp_flux)
        for k in range(n_comp):
            sig_min = min(sigma_0, float(sig_eff[k]))
            ratio = float(f_eff[k]) / (threshold * sig_min)
            r_core = 2.0 * sigma * math.sqrt(math.log(ratio)) if ratio > 1.0 else 0.0
            pads[n_peaks + k] = r_core + base_pad
    else:
        sig_comp = np.empty(0, dtype=np.float64)

    clusters = _sweep_overlap_clusters(all_u, all_v, pads)
    while True:
        expanded = False
        for members in clusters:
            comp_ids = [m - n_peaks for m in members if m >= n_peaks]
            r_pad_c = _cluster_pad_radius(
                comp_ids,
                comp_flux,
                sig_comp,
                sigma=sigma,
                threshold=threshold,
                sigma_0=sigma_0,
                base_pad=base_pad,
            )
            for m in members:
                if r_pad_c > float(pads[m]):
                    pads[m] = r_pad_c
                    expanded = True
        if not expanded:
            break
        new_clusters = _sweep_overlap_clusters(all_u, all_v, pads)
        if len(new_clusters) == len(clusters):
            clusters = new_clusters
            break
        clusters = new_clusters

    result: list[tuple[list[int], list[int], float]] = []
    for members in clusters:
        p_ids = [m for m in members if m < n_peaks]
        c_ids = [m - n_peaks for m in members if m >= n_peaks]
        r_pad_c = _cluster_pad_radius(
            c_ids,
            comp_flux,
            sig_comp,
            sigma=sigma,
            threshold=threshold,
            sigma_0=sigma_0,
            base_pad=base_pad,
        )
        result.append((p_ids, c_ids, r_pad_c))
    return result


def _member_domain_boxes(
    p_ids: list[int],
    c_ids: list[int],
    peak_u: NDArray[np.float64],
    peak_v: NDArray[np.float64],
    comp_u: NDArray[np.float64],
    comp_v: NDArray[np.float64],
    r_pad_cluster: float,
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
    pixel_scale: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Build clipped integer pixel rectangles defining canonical cluster domain ``D_C``."""
    u_m = np.concatenate([peak_u[p_ids], comp_u[c_ids]]) if c_ids else peak_u[p_ids]
    v_m = np.concatenate([peak_v[p_ids], comp_v[c_ids]]) if c_ids else peak_v[p_ids]
    bi0 = np.maximum(i_min, np.floor((u_m - r_pad_cluster) / pixel_scale).astype(np.int64))
    bi1 = np.minimum(i_max, np.ceil((u_m + r_pad_cluster) / pixel_scale).astype(np.int64))
    bj0 = np.maximum(j_min, np.floor((v_m - r_pad_cluster) / pixel_scale).astype(np.int64))
    bj1 = np.minimum(j_max, np.ceil((v_m + r_pad_cluster) / pixel_scale).astype(np.int64))
    return bi0, bi1, bj0, bj1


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
    full_ux: NDArray[np.float64],
    full_uy: NDArray[np.float64],
    full_uf: NDArray[np.float64],
    sigma: float,
    pixel_scale: float,
    threshold: float,
    cos_t: float,
    sin_t: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    noise_field_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None,
) -> NDArray[np.bool_]:
    """Evaluate ``in_domain & ((S + n) >= threshold)`` with exact ``fsum`` on boundary pixels."""
    if not bool(np.any(in_domain)):
        return np.zeros_like(in_domain, dtype=np.bool_)

    u_vec = np.arange(i_lo, i_hi + 1, dtype=np.float64) * pixel_scale
    v_vec = np.arange(j_lo, j_hi + 1, dtype=np.float64) * pixel_scale
    u_grid, v_grid = np.meshgrid(u_vec, v_vec, indexing="ij")
    x_grid = u_grid * cos_t - v_grid * sin_t
    y_grid = u_grid * sin_t + v_grid * cos_t

    f0_grid = _eval_flux_map(x_grid, y_grid, ux, uy, uf, sigma)
    ferr_grid = _sigma_f_array(sigma_f, f0_grid)
    sig_grid = f0_grid / ferr_grid
    n_grid: NDArray[np.float64] | None = None
    if noise_field_fn is not None:
        n_grid = np.asarray(noise_field_fn(x_grid, y_grid), dtype=np.float64)
        if n_grid.shape != sig_grid.shape:
            raise ValueError(f"noise_field_fn returned shape {n_grid.shape}, expected {sig_grid.shape}.")
        if not bool(np.all(np.isfinite(n_grid))):
            raise ValueError("noise_field_fn must return finite values.")
        sig_grid = sig_grid + n_grid

    # Recompute exact math.fsum over all canonical emitters on pixels within 1e-11 of threshold
    # so direct and tiled component subsets agree to the last bit.
    near_tol = _FOOTPRINT_BOUNDARY_TOL * max(1.0, threshold)
    boundary = in_domain & (np.abs(sig_grid - threshold) <= near_tol)
    if bool(np.any(boundary)) and full_uf.size > 0:
        bi, bj = np.nonzero(boundary)
        inv_4s2 = 1.0 / (4.0 * sigma * sigma)
        f0_exact = np.empty(bi.size, dtype=np.float64)
        for idx_b, (ii, jj) in enumerate(zip(bi.tolist(), bj.tolist(), strict=True)):
            dx = float(x_grid[ii, jj]) - full_ux
            dy = float(y_grid[ii, jj]) - full_uy
            w = full_uf * np.exp(-(dx * dx + dy * dy) * inv_4s2)
            f0_exact[idx_b] = math.fsum(w.tolist())
        ferr_exact = _sigma_f_array(sigma_f, f0_exact)
        sig_exact = f0_exact / ferr_exact
        if n_grid is not None:
            sig_exact = sig_exact + n_grid[bi, bj]
        sig_grid[bi, bj] = sig_exact

    return np.asarray(in_domain & (sig_grid >= threshold), dtype=np.bool_)


def _merge_cluster_direct(
    p_ids: list[int],
    peak_u: NDArray[np.float64],
    peak_v: NDArray[np.float64],
    boxes: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
    *,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
    pixel_scale: float,
    threshold: float,
    r_grow_px: float,
    cos_t: float,
    sin_t: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    noise_field_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None,
) -> dict[int, int]:
    """Label footprints for one cluster directly on canonical pixel domain ``D_C``."""
    in_domain = _fill_domain_mask(boxes, i_min, i_max, j_min, j_max)
    above = _eval_above_grid(
        i_min,
        i_max,
        j_min,
        j_max,
        in_domain=in_domain,
        ux=ux,
        uy=uy,
        uf=uf,
        full_ux=ux,
        full_uy=uy,
        full_uf=uf,
        sigma=sigma,
        pixel_scale=pixel_scale,
        threshold=threshold,
        cos_t=cos_t,
        sin_t=sin_t,
        sigma_f=sigma_f,
        noise_field_fn=noise_field_fn,
    )
    if not bool(np.any(above)):
        return {p: -(k + 1) for k, p in enumerate(p_ids)}

    grown = above if r_grow_px <= 0.0 else ((distance_transform_edt(~above) <= r_grow_px) & in_domain)
    labels, _ = ndimage_label(grown, structure=_CONN4)
    out: dict[int, int] = {}
    singleton_id = -1
    for p in p_ids:
        ri = int(math.floor(float(peak_u[p]) / pixel_scale + 0.5)) - i_min
        rj = int(math.floor(float(peak_v[p]) / pixel_scale + 0.5)) - j_min
        lbl = int(labels[ri, rj])
        if lbl > 0:
            out[p] = lbl
        else:
            out[p] = singleton_id
            singleton_id -= 1
    return out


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


def _merge_cluster_tiled(
    p_ids: list[int],
    peak_u: NDArray[np.float64],
    peak_v: NDArray[np.float64],
    comp_u: NDArray[np.float64],
    comp_v: NDArray[np.float64],
    boxes: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
    *,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
    pixel_scale: float,
    threshold: float,
    r_grow_px: float,
    cos_t: float,
    sin_t: float,
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    sigma_0: float,
    noise_field_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None,
    tile_size: int,
) -> dict[int, int]:
    """Label footprints on ``D_C`` via streaming halo-reconciled tiles with compacted union-find."""
    halo = int(math.ceil(r_grow_px)) + 1
    b_i0, b_i1, b_j0, b_j1 = boxes

    # Active tiles are exactly those overlapping canonical domain D_C (independent of tile_size).
    rows_by_ti: dict[int, set[int]] = {}
    for bi0, bi1, bj0, bj1 in zip(b_i0.tolist(), b_i1.tolist(), b_j0.tolist(), b_j1.tolist(), strict=True):
        ti_lo = (bi0 - i_min) // tile_size
        ti_hi = (bi1 - i_min) // tile_size
        tj_lo = (bj0 - j_min) // tile_size
        tj_hi = (bj1 - j_min) // tile_size
        for ti in range(ti_lo, ti_hi + 1):
            row_set = rows_by_ti.setdefault(ti, set())
            for tj in range(tj_lo, tj_hi + 1):
                row_set.add(tj)

    peaks_by_tile: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for p in p_ids:
        pi_p = int(math.floor(float(peak_u[p]) / pixel_scale + 0.5))
        pj_p = int(math.floor(float(peak_v[p]) / pixel_scale + 0.5))
        ti = (pi_p - i_min) // tile_size
        tj = (pj_p - j_min) // tile_size
        rows_by_ti.setdefault(ti, set()).add(tj)
        peaks_by_tile.setdefault((ti, tj), []).append((p, pi_p, pj_p))

    # Component cutoffs bound total omitted flux across all dropped emitters < 1e-16 * threshold * sigma_0.
    if uf.size > 0:
        per_comp_floor = (1e-16 * threshold * sigma_0) / float(uf.size)
        comp_cutoffs = np.array(
            [
                2.0 * sigma * math.sqrt(max(0.0, math.log(float(f) / per_comp_floor)))
                if float(f) > per_comp_floor
                else 0.0
                for f in uf.tolist()
            ],
            dtype=np.float64,
        )
    else:
        comp_cutoffs = np.empty(0, dtype=np.float64)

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
        pad_i0 = max(i_min, pi0 - halo)
        pad_i1 = min(i_max, pi1 + halo)
        off_i = pi0 - pad_i0
        len_i = pi1 - pi0 + 1

        for tj in sorted(rows_by_ti[ti]):
            pj0 = j_min + tj * tile_size
            pj1 = min(j_max, pj0 + tile_size - 1)
            pad_j0 = max(j_min, pj0 - halo)
            pad_j1 = min(j_max, pj1 + halo)
            off_j = pj0 - pad_j0
            len_j = pj1 - pj0 + 1

            in_domain_pad = _fill_domain_mask(boxes, pad_i0, pad_i1, pad_j0, pad_j1)
            in_domain_int = in_domain_pad[off_i : off_i + len_i, off_j : off_j + len_j]
            peak_entries = peaks_by_tile.get((ti, tj), ())

            if not bool(np.any(in_domain_int)):
                for p, _, _ in peak_entries:
                    peak_raw_label[p] = 0
                prev_tj = tj
                prev_right = None
                continue

            if uf.size > 0:
                u_lo_tile = pad_i0 * pixel_scale
                u_hi_tile = pad_i1 * pixel_scale
                v_lo_tile = pad_j0 * pixel_scale
                v_hi_tile = pad_j1 * pixel_scale
                local_mask = (
                    (comp_u + comp_cutoffs >= u_lo_tile)
                    & (comp_u - comp_cutoffs <= u_hi_tile)
                    & (comp_v + comp_cutoffs >= v_lo_tile)
                    & (comp_v - comp_cutoffs <= v_hi_tile)
                )
                loc_ux = ux[local_mask]
                loc_uy = uy[local_mask]
                loc_uf = uf[local_mask]
            else:
                loc_ux, loc_uy, loc_uf = ux, uy, uf

            above_pad = _eval_above_grid(
                pad_i0,
                pad_i1,
                pad_j0,
                pad_j1,
                in_domain=in_domain_pad,
                ux=loc_ux,
                uy=loc_uy,
                uf=loc_uf,
                full_ux=ux,
                full_uy=uy,
                full_uf=uf,
                sigma=sigma,
                pixel_scale=pixel_scale,
                threshold=threshold,
                cos_t=cos_t,
                sin_t=sin_t,
                sigma_f=sigma_f,
                noise_field_fn=noise_field_fn,
            )

            if not bool(np.any(above_pad)):
                for p, _, _ in peak_entries:
                    peak_raw_label[p] = 0
                prev_tj = tj
                prev_right = None
                continue

            grown_pad = above_pad if r_grow_px <= 0.0 else (distance_transform_edt(~above_pad) <= r_grow_px)
            grown_int = grown_pad[off_i : off_i + len_i, off_j : off_j + len_j] & in_domain_int
            if not bool(np.any(grown_int)):
                for p, _, _ in peak_entries:
                    peak_raw_label[p] = 0
                prev_tj = tj
                prev_right = None
                continue

            lbl_raw, n_lbl = ndimage_label(grown_int, structure=_CONN4)

            # Discard interior noise islands touching neither a tile boundary nor a peak.
            edge_parts = [lbl_raw[0, :], lbl_raw[-1, :], lbl_raw[:, 0], lbl_raw[:, -1]]
            if peak_entries:
                edge_parts.append(
                    np.array(
                        [int(lbl_raw[pi_p - pi0, pj_p - pj0]) for _, pi_p, pj_p in peak_entries],
                        dtype=np.int64,
                    )
                )
            needed = np.unique(np.concatenate(edge_parts))
            needed = needed[needed > 0]
            remap = np.zeros(int(n_lbl) + 1, dtype=np.int64)
            if needed.size > 0:
                start_id = dsu.add_labels(int(needed.size))
                remap[needed] = np.arange(start_id, start_id + int(needed.size), dtype=np.int64)

            top_e = remap[lbl_raw[0, :]]
            bot_e = remap[lbl_raw[-1, :]]
            left_e = remap[lbl_raw[:, 0]]
            right_e = remap[lbl_raw[:, -1]]

            for p, pi_p, pj_p in peak_entries:
                peak_raw_label[p] = int(remap[int(lbl_raw[pi_p - pi0, pj_p - pj0])])

            top_nbr = prev_row_bottom.get(tj)
            if top_nbr is not None:
                both = (top_nbr > 0) & (top_e > 0)
                if bool(np.any(both)):
                    for la, lb in zip(top_nbr[both].tolist(), top_e[both].tolist(), strict=True):
                        dsu.union(int(la), int(lb))

            if prev_right is not None and prev_tj == tj - 1:
                both = (prev_right > 0) & (left_e > 0)
                if bool(np.any(both)):
                    for la, lb in zip(prev_right[both].tolist(), left_e[both].tolist(), strict=True):
                        dsu.union(int(la), int(lb))

            if bool(np.any(bot_e > 0)):
                curr_row_bottom[tj] = bot_e
            prev_tj = tj
            prev_right = right_e if bool(np.any(right_e > 0)) else None

        prev_row_bottom = curr_row_bottom
        prev_ti = ti
        if len(dsu.parent) >= compact_threshold:
            dsu = _compact_tiled_dsu(dsu, prev_row_bottom, peak_raw_label)
            compact_threshold = max(_FOOTPRINT_COMPACT_THRESHOLD, 2 * len(dsu.parent))

    out: dict[int, int] = {}
    singleton_id = -1
    for p in p_ids:
        raw_l = peak_raw_label[p]
        if raw_l > 0:
            out[p] = dsu.find(raw_l)
        else:
            out[p] = singleton_id
            singleton_id -= 1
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
    direct_max_pixels: int = _FOOTPRINT_DIRECT_MAX_PIXELS,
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
    r_grow_px = r_grow / ps_val
    sigma_0 = _sigma_f_scalar(sigma_f, 0.0)

    clusters = _cluster_boxes_fixed_point(
        peak_u,
        peak_v,
        comp_u,
        comp_v,
        uf,
        ux=ux,
        uy=uy,
        sigma=sigma_val,
        pixel_scale=ps_val,
        threshold=thresh_val,
        r_grow=r_grow,
        sigma_f=sigma_f,
        sigma_0=sigma_0,
    )

    raw_keys: list[tuple[int, int]] = [(0, 0)] * n_peaks
    for cl_idx, (p_ids, c_ids, r_pad_c) in enumerate(clusters):
        if len(p_ids) == 0:
            continue
        if len(p_ids) == 1:
            raw_keys[p_ids[0]] = (cl_idx, 0)
            continue

        u_vals = np.concatenate([peak_u[p_ids], comp_u[c_ids]]) if c_ids else peak_u[p_ids]
        v_vals = np.concatenate([peak_v[p_ids], comp_v[c_ids]]) if c_ids else peak_v[p_ids]
        i_min = int(math.floor((float(np.min(u_vals)) - r_pad_c) / ps_val))
        i_max = int(math.ceil((float(np.max(u_vals)) + r_pad_c) / ps_val))
        j_min = int(math.floor((float(np.min(v_vals)) - r_pad_c) / ps_val))
        j_max = int(math.ceil((float(np.max(v_vals)) + r_pad_c) / ps_val))
        boxes = _member_domain_boxes(
            p_ids,
            c_ids,
            peak_u,
            peak_v,
            comp_u,
            comp_v,
            r_pad_c,
            i_min,
            i_max,
            j_min,
            j_max,
            ps_val,
        )
        n_pix = (i_max - i_min + 1) * (j_max - j_min + 1)

        if n_pix <= direct_max_pixels:
            cl_labels = _merge_cluster_direct(
                p_ids,
                peak_u,
                peak_v,
                boxes,
                i_min,
                i_max,
                j_min,
                j_max,
                ux=ux,
                uy=uy,
                uf=uf,
                sigma=sigma_val,
                pixel_scale=ps_val,
                threshold=thresh_val,
                r_grow_px=r_grow_px,
                cos_t=cos_t,
                sin_t=sin_t,
                sigma_f=sigma_f,
                noise_field_fn=noise_field_fn,
            )
        else:
            cl_labels = _merge_cluster_tiled(
                p_ids,
                peak_u,
                peak_v,
                comp_u,
                comp_v,
                boxes,
                i_min,
                i_max,
                j_min,
                j_max,
                ux=ux,
                uy=uy,
                uf=uf,
                sigma=sigma_val,
                pixel_scale=ps_val,
                threshold=thresh_val,
                r_grow_px=r_grow_px,
                cos_t=cos_t,
                sin_t=sin_t,
                sigma_f=sigma_f,
                sigma_0=sigma_0,
                noise_field_fn=noise_field_fn,
                tile_size=tile_size,
            )
        for p, lbl in cl_labels.items():
            raw_keys[p] = (cl_idx, lbl)

    key_to_id: dict[tuple[int, int], int] = {}
    out = np.empty(n_peaks, dtype=np.int64)
    next_id = 0
    for i, key in enumerate(raw_keys):
        fid = key_to_id.get(key)
        if fid is None:
            fid = next_id
            key_to_id[key] = fid
            next_id += 1
        out[i] = fid
    return out


def _merge_gaussian_footprints_impl(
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
    direct_max_pixels: int = _FOOTPRINT_DIRECT_MAX_PIXELS,
    tile_size: int = _FOOTPRINT_TILE_SIZE,
) -> NDArray[np.int64]:
    """Internal parameterized footprint merger supporting forced-tile parity verification."""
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
        direct_max_pixels=direct_max_pixels,
        tile_size=tile_size,
    )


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
    clusters whose bounding box exceeds ``512 x 512`` pixels switch automatically to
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
    return _merge_gaussian_footprints_impl(
        peak_x,
        peak_y,
        comp_x,
        comp_y,
        comp_flux,
        sigma=sigma,
        pixel_scale=pixel_scale,
        threshold=threshold,
        footprint_grow_nsigma=footprint_grow_nsigma,
        sigma_f=sigma_f,
        noise_field_fn=noise_field_fn,
        rotation_deg=rotation_deg,
    )


class GaussianDetection(DetectionStage):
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
        _check_tabular_compatibility(survey_info, stage_name="GaussianDetection")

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

        cand_df = candidates.reset_index(drop=True)
        comp_x, comp_y, comp_flux = _extract_visit_positive_components(work, obs_idx=visit.obs_idx)

        ra0, dec0 = _extract_sky_coords(cand_df, context="Candidates")
        raw_snr = cand_df["snr_perfect"]
        if not isinstance(raw_snr, pd.Series):
            raise ValueError("Candidates table contains duplicate 'snr_perfect' columns.")
        snr_perf = coerce_float64_array(raw_snr, name="Candidates column 'snr_perfect'")
        if not bool(np.all(np.isfinite(snr_perf))):
            raise ValueError("Candidates 'snr_perfect' values must be finite.")
        key_cols: list[NDArray[np.int64]] = []
        for col_name in ("_draw_cell_i", "_draw_cell_j", "_draw_slot"):
            raw_key = cand_df[col_name]
            if not isinstance(raw_key, pd.Series):
                raise ValueError(f"Candidates table contains duplicate {col_name!r} columns.")
            key_cols.append(series_to_int64(raw_key, name=f"Candidates draw-key column {col_name!r}"))
        cell_i, cell_j, slot = key_cols
        if slot.size > 0 and int(np.min(slot)) < 0:
            raise ValueError("Candidates '_draw_slot' values must be non-negative.")
        _validate_unique_draw_keys(
            (cell_i, cell_j, slot),
            label="(_draw_cell_i, _draw_cell_j, _draw_slot)",
            context="Candidates",
        )

        x0, y0 = work.sampler.sky_to_tangent(ra0, dec0, visit.obs_idx)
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
                max_centroid_shift=self.max_centroid_shift,
                sampler=work.sampler,
                obs_idx=visit.obs_idx,
            )
            cx[m] = mx
            cy[m] = my
            converged[m] = conv

        # Merge distinct converged climbs landing within 1e-3 * sigma; fallbacks never merge here.
        win_idx = _merge_converged_peaks(
            cx,
            cy,
            converged,
            x0,
            y0,
            snr_perf,
            cell_i,
            cell_j,
            slot,
            merge_tol=_PEAK_MERGE_TOL_NSIGMA * sigma,
        )
        cx_w = cx[win_idx]
        cy_w = cy[win_idx]
        ci_w = cell_i[win_idx]
        cj_w = cell_j[win_idx]
        sl_w = slot[win_idx]

        # Threshold on noisy significance S(c) + n(c) >= threshold.
        f0_peak = _eval_flux_map(cx_w, cy_w, comp_x, comp_y, comp_flux, sigma)
        ferr_peak = _sigma_f_array(sigma_f, f0_peak)
        n_peak = work.sampler.noise_field_tangent(cx_w, cy_w, visit.obs_idx)
        noisy_snr = f0_peak / ferr_peak + n_peak

        keep = noisy_snr >= self.threshold
        if not bool(np.any(keep)):
            work["detections"] = _empty_tabular_detections_frame()
            return

        cx_k = cx_w[keep]
        cy_k = cy_w[keep]
        snr_k = noisy_snr[keep]
        ci_k = ci_w[keep]
        cj_k = cj_w[keep]
        sl_k = sl_w[keep]

        # Footprint merging when deblend=False and >= 2 thresholded peaks exist.
        if not self.deblend and cx_k.size >= 2:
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
                noise_field_fn=lambda gx, gy: work.sampler.noise_field_tangent(gx, gy, visit.obs_idx),
                rot_val=visit.rotation,
            )
            fp_groups: dict[int, list[int]] = {}
            for idx_k, fid in enumerate(fp_ids.tolist()):
                fp_groups.setdefault(int(fid), []).append(idx_k)
            fp_idx = _select_group_winners(fp_groups, snr_k, cx_k, cy_k, ci_k, cj_k, sl_k)
            cx_k = cx_k[fp_idx]
            cy_k = cy_k[fp_idx]
            snr_k = snr_k[fp_idx]
            ci_k = ci_k[fp_idx]
            cj_k = cj_k[fp_idx]
            sl_k = sl_k[fp_idx]

        order = np.lexsort((sl_k, cj_k, ci_k, cy_k, cx_k, -snr_k))
        cx_out = cx_k[order]
        cy_out = cy_k[order]
        snr_out = snr_k[order]
        ci_out = ci_k[order]
        cj_out = cj_k[order]
        sl_out = sl_k[order]

        det_ra, det_dec = work.sampler.tangent_to_sky(cx_out, cy_out, visit.obs_idx)
        n_det = order.size
        nan_col = np.full(n_det, np.nan, dtype=np.float64)
        work["detections"] = pd.DataFrame(
            {
                "scene_id": np.full(n_det, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n_det, visit.obs_idx, dtype=np.int64),
                "ra": det_ra.astype(np.float64, copy=False),
                "dec": det_dec.astype(np.float64, copy=False),
                "ra_err": nan_col.copy(),
                "dec_err": nan_col.copy(),
                "flux": nan_col.copy(),
                "fluxerr": nan_col.copy(),
                "snr": snr_out.astype(np.float64, copy=False),
                "ap_flux": nan_col.copy(),
                "ap_fluxerr": nan_col.copy(),
                "ixx": nan_col.copy(),
                "iyy": nan_col.copy(),
                "ixy": nan_col.copy(),
                "ixx_psf": nan_col.copy(),
                "iyy_psf": nan_col.copy(),
                "ixy_psf": nan_col.copy(),
                "local_object_id": pd.array([pd.NA] * n_det, dtype=pd.Int64Dtype()),
                "_draw_cell_i": ci_out.astype(np.int64, copy=False),
                "_draw_cell_j": cj_out.astype(np.int64, copy=False),
                "_draw_slot": sl_out.astype(np.int64, copy=False),
            }
        )
