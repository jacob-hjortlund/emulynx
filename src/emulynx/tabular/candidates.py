"""Closed-form circular-Gaussian candidate mode finder and ``GaussianCandidates`` stage."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .._validation import require_float
from ..sampler import LATTICE_SPACING_SIGMA, KeyedSampler, assign_draw_slots
from ..stages import CandidatesStage
from ..workspace import Workspace, empty_candidates_frame
from ._common import (
    _canonicalize_components,
    _check_tabular_compatibility,
    _DisjointSet,
    _eval_flux_map,
    _eval_flux_map_derivatives_scalar,
    _eval_flux_map_scalar,
    _extract_visit_positive_components,
    _require_tabular_visit,
    _sigma_f_array,
    _sym2x2_eigh,
)

__all__ = [
    "GaussianCandidates",
    "find_gaussian_candidates",
]

_CLUSTER_LINK_NSIGMA: float = 6.0
_STENCIL_SPACING_NSIGMA: float = 0.5
_STENCIL_RADIUS_NSIGMA: float = 2.0
_MIDPOINT_SNAP_NSIGMA: float = 0.25
_TRIPLE_LINK_NSIGMA: float = 4.5
_MAX_EXACT_PAIR_MIDPOINTS: int = 64
_MAX_EXACT_TRIPLE_CENTROIDS: int = 64
_PRE_MEANSHIFT_ITERS: int = 20
_MODE_MAX_ITER: int = 100
_MODE_GRAD_TOL_SCALE: float = 1e-9
_MODE_NEWTON_POS_TOL_NSIGMA: float = 1e-9
_MODE_STEP_CAP_NSIGMA: float = 0.5
_MODE_EIG_EPS: float = 1e-12
_MODE_INFLECTION_CURV_RATIO: float = 1e-2
_MODE_PROBE_RADII_NSIGMA: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
_MODE_MERGE_TOL_NSIGMA: float = 1e-3
_MODE_VALLEY_CHECK_NSIGMA: float = 5e-2
_DEGEN_DIRS_12: tuple[tuple[float, float], ...] = tuple(
    (math.cos(k * math.pi / 6.0), math.sin(k * math.pi / 6.0)) for k in range(12)
)


def _cluster_emitters(
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    link_radius: float,
) -> list[list[int]]:
    """Group canonical emitters into connected clusters within ``link_radius`` [arcsec]."""
    n = ux.size
    dsu = _DisjointSet(n)
    if n > 1:
        pts = np.column_stack((ux, uy))
        tree = cKDTree(pts)
        for i, j in sorted(tree.query_pairs(r=link_radius)):
            dsu.union(int(i), int(j))
    groups = dsu.groups()
    return [groups[root] for root in sorted(groups)]


def _solve_two_emitter_line(
    u1x: float,
    u1y: float,
    f1: float,
    u2x: float,
    u2y: float,
    f2: float,
    sigma: float,
) -> list[tuple[float, float]]:
    """Compute exact 1D maxima along the segment connecting two circular-Gaussian emitters."""
    dx = u2x - u1x
    dy = u2y - u1y
    dist = math.hypot(dx, dy)
    if dist == 0.0:
        return [(u1x, u1y)]

    c = (dist * dist) / (4.0 * sigma * sigma)
    if c >= 2500.0:
        return [(u1x, u1y), (u2x, u2y)]
    log_ratio = 0.0 if f1 == f2 else math.log(f1) - math.log(f2)
    mid = (0.5 * (u1x + u2x), 0.5 * (u1y + u2y))

    def _psi(t: float) -> float:
        """Evaluate 2-emitter log-flux-ratio curve ``psi(t)`` on ``(0, 1)``."""
        return math.log((1.0 - t) / t) + c * (2.0 * t - 1.0)

    def _psi_s(s: float) -> float:
        """Evaluate ``psi(1 - s)`` accurately for ``s`` near zero."""
        return math.log(s / (1.0 - s)) + c * (1.0 - 2.0 * s)

    def _solve_lower(hi_t: float) -> tuple[float, float]:
        """Solve ``psi(t) == log_ratio`` on the strictly decreasing lower branch ``(0, hi_t)``."""
        lo_t = min(0.5 * hi_t, 1e-15)
        while lo_t > 1e-300 and _psi(lo_t) < log_ratio:
            lo_t *= 0.01
        if _psi(lo_t) <= log_ratio:
            return (u1x, u1y)
        t_root = float(brentq(lambda t: _psi(t) - log_ratio, lo_t, hi_t, xtol=1e-14, rtol=1e-14))
        return (u1x + t_root * dx, u1y + t_root * dy)

    def _solve_upper(hi_s: float) -> tuple[float, float]:
        """Solve ``psi(1 - s) == log_ratio`` on the strictly increasing upper branch ``(0, hi_s)``."""
        lo_s = min(0.5 * hi_s, 1e-15)
        while lo_s > 1e-300 and _psi_s(lo_s) > log_ratio:
            lo_s *= 0.01
        if _psi_s(lo_s) >= log_ratio:
            return (u2x, u2y)
        s_root = float(brentq(lambda s: _psi_s(s) - log_ratio, lo_s, hi_s, xtol=1e-14, rtol=1e-14))
        return (u2x - s_root * dx, u2y - s_root * dy)

    disc = 1.0 - 2.0 / c
    if disc <= 0.0:
        if f1 == f2:
            return [mid]
        if log_ratio > 0.0:
            return [_solve_lower(0.5)]
        return [_solve_upper(0.5)]

    u = math.sqrt(disc)
    if u < 1e-3:
        u2 = u * u
        y_crit = 2.0 * (u * u2) * (2.0 / 3.0 + (4.0 / 5.0) * u2 + (6.0 / 7.0) * (u2 * u2))
    else:
        y_crit = 2.0 * (u / (1.0 - u * u) - math.atanh(u))

    tol_y = 1e-13 * max(1.0, abs(y_crit))
    if y_crit <= 1e-13 and abs(log_ratio) <= 1e-13:
        return [mid]

    t_minus = 0.5 - 0.5 * u
    pts: list[tuple[float, float]] = []
    if log_ratio > -y_crit + tol_y:
        pts.append(_solve_lower(t_minus))
    if log_ratio < y_crit - tol_y:
        pts.append(_solve_upper(t_minus))
    return pts


def _append_snapped_points(
    cand_pts: list[tuple[float, float]],
    *,
    max_exact: int,
    min_x: float,
    min_y: float,
    snap: float,
    seeds_x: list[float],
    seeds_y: list[float],
    is_emitter: list[bool],
) -> None:
    """Append candidate seed points directly or snapped onto a ``snap`` grid when numerous."""
    if len(cand_pts) > max_exact:
        seen: set[tuple[int, int]] = set()
        for px, py in cand_pts:
            key = (int(math.floor((px - min_x) / snap + 0.5)), int(math.floor((py - min_y) / snap + 0.5)))
            if key not in seen:
                seen.add(key)
                seeds_x.append(px)
                seeds_y.append(py)
                is_emitter.append(False)
    else:
        for px, py in cand_pts:
            seeds_x.append(px)
            seeds_y.append(py)
            is_emitter.append(False)


def _generate_cluster_seeds(
    cluster_x: NDArray[np.float64],
    cluster_y: NDArray[np.float64],
    cluster_flux: NDArray[np.float64],
    sigma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Build deterministic initial seeds for one local emitter cluster."""
    mc = cluster_x.size
    if mc == 1:
        return (
            cluster_x.copy(),
            cluster_y.copy(),
            np.ones(1, dtype=np.bool_),
        )

    seeds_x: list[float] = cluster_x.tolist()
    seeds_y: list[float] = cluster_y.tolist()
    is_emitter: list[bool] = [True] * mc

    if mc == 2:
        # Include exact 2-emitter line maxima plus midpoint alongside both emitters.
        exact_pts = _solve_two_emitter_line(
            float(cluster_x[0]),
            float(cluster_y[0]),
            float(cluster_flux[0]),
            float(cluster_x[1]),
            float(cluster_y[1]),
            float(cluster_flux[1]),
            sigma,
        )
        mid_pt = (0.5 * float(cluster_x[0] + cluster_x[1]), 0.5 * float(cluster_y[0] + cluster_y[1]))
        for px, py in (*exact_pts, mid_pt):
            seeds_x.append(px)
            seeds_y.append(py)
            is_emitter.append(False)
        return (
            np.array(seeds_x, dtype=np.float64),
            np.array(seeds_y, dtype=np.float64),
            np.array(is_emitter, dtype=np.bool_),
        )

    min_x = float(np.min(cluster_x))
    max_x = float(np.max(cluster_x))
    min_y = float(np.min(cluster_y))
    max_y = float(np.max(cluster_y))
    snap = _MIDPOINT_SNAP_NSIGMA * sigma

    # Cluster unweighted and flux-weighted centroids cover symmetric and slightly asymmetric central modes.
    f_tot = float(np.sum(cluster_flux))
    seeds_x.append(float(np.mean(cluster_x)))
    seeds_y.append(float(np.mean(cluster_y)))
    is_emitter.append(False)
    if f_tot > 0.0:
        seeds_x.append(float(np.sum(cluster_flux * cluster_x)) / f_tot)
        seeds_y.append(float(np.sum(cluster_flux * cluster_y)) / f_tot)
        is_emitter.append(False)

    # Close pairwise midpoints (<= 4 * sigma).
    pair_rad_sq = (4.0 * sigma) ** 2
    pair_pts: list[tuple[float, float]] = []
    for i in range(mc):
        xi = float(cluster_x[i])
        yi = float(cluster_y[i])
        for j in range(i + 1, mc):
            dx = xi - float(cluster_x[j])
            dy = yi - float(cluster_y[j])
            if dx * dx + dy * dy <= pair_rad_sq:
                pair_pts.append((0.5 * (xi + float(cluster_x[j])), 0.5 * (yi + float(cluster_y[j]))))
    _append_snapped_points(
        pair_pts,
        max_exact=_MAX_EXACT_PAIR_MIDPOINTS,
        min_x=min_x,
        min_y=min_y,
        snap=snap,
        seeds_x=seeds_x,
        seeds_y=seeds_y,
        is_emitter=is_emitter,
    )

    # Close-triple unweighted and flux-weighted centroids (pairwise <= 4.5*sigma) cover narrow central basins
    # of equilateral and near-equilateral triangles up to the 2*sqrt(3)*sigma monkey-saddle bifurcation.
    triple_rad = _TRIPLE_LINK_NSIGMA * sigma
    triple_pts: list[tuple[float, float]] = []
    pts_c = np.column_stack((cluster_x, cluster_y))
    nbrs_list = cKDTree(pts_c).query_ball_point(pts_c, r=triple_rad)
    adj_sets = [set(nbrs) for nbrs in nbrs_list]
    for i in range(mc):
        nbrs_i = sorted(j for j in adj_sets[i] if j > i)
        for pos_j, j in enumerate(nbrs_i):
            adj_j = adj_sets[j]
            for k in nbrs_i[pos_j + 1 :]:
                if k in adj_j:
                    ax, ay = float(cluster_x[i]), float(cluster_y[i])
                    bx, by = float(cluster_x[j]), float(cluster_y[j])
                    cx_t, cy_t = float(cluster_x[k]), float(cluster_y[k])
                    triple_pts.append(((ax + bx + cx_t) / 3.0, (ay + by + cy_t) / 3.0))
                    fi = float(cluster_flux[i])
                    fj = float(cluster_flux[j])
                    fk = float(cluster_flux[k])
                    ft = fi + fj + fk
                    if ft > 0.0:
                        triple_pts.append(
                            ((fi * ax + fj * bx + fk * cx_t) / ft, (fi * ay + fj * by + fk * cy_t) / ft)
                        )
                    # Interior orthocenter for acute non-degenerate triangles covers narrow 4-mode basins.
                    dot_a = (bx - ax) * (cx_t - ax) + (by - ay) * (cy_t - ay)
                    dot_b = (ax - bx) * (cx_t - bx) + (ay - by) * (cy_t - by)
                    dot_c = (ax - cx_t) * (bx - cx_t) + (ay - cy_t) * (by - cy_t)
                    if dot_a > 0.0 and dot_b > 0.0 and dot_c > 0.0:
                        wa = 1.0 / dot_a
                        wb = 1.0 / dot_b
                        wc = 1.0 / dot_c
                        wsum = wa + wb + wc
                        triple_pts.append(
                            ((wa * ax + wb * bx + wc * cx_t) / wsum, (wa * ay + wb * by + wc * cy_t) / wsum)
                        )
    _append_snapped_points(
        triple_pts,
        max_exact=_MAX_EXACT_TRIPLE_CENTROIDS,
        min_x=min_x,
        min_y=min_y,
        snap=snap,
        seeds_x=seeds_x,
        seeds_y=seeds_y,
        is_emitter=is_emitter,
    )

    # Local 0.5*sigma lattice points within 2*sigma of >=1 cluster emitter and inside cluster bbox.
    step = _STENCIL_SPACING_NSIGMA * sigma
    rad = _STENCIL_RADIUS_NSIGMA * sigma
    rad_sq = rad * rad
    seen_cells: set[tuple[int, int]] = set()
    for i in range(mc):
        xi = float(cluster_x[i])
        yi = float(cluster_y[i])
        a_lo = int(math.ceil((max(min_x, xi - rad) - min_x) / step))
        a_hi = int(math.floor((min(max_x, xi + rad) - min_x) / step))
        b_lo = int(math.ceil((max(min_y, yi - rad) - min_y) / step))
        b_hi = int(math.floor((min(max_y, yi + rad) - min_y) / step))
        for a in range(a_lo, a_hi + 1):
            gx = min_x + a * step
            dx = gx - xi
            for b in range(b_lo, b_hi + 1):
                gy = min_y + b * step
                dy = gy - yi
                if dx * dx + dy * dy <= rad_sq and (a, b) not in seen_cells:
                    seen_cells.add((a, b))
                    seeds_x.append(gx)
                    seeds_y.append(gy)
                    is_emitter.append(False)

    return (
        np.array(seeds_x, dtype=np.float64),
        np.array(seeds_y, dtype=np.float64),
        np.array(is_emitter, dtype=np.bool_),
    )


def _pre_collapse_seeds(
    sx: NDArray[np.float64],
    sy: NDArray[np.float64],
    is_emitter: NDArray[np.bool_],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Run vectorized mean-shift steps to collapse redundant seeds before scalar Newton polish."""
    n_seeds = sx.size
    if n_seeds <= 2:
        return sx, sy, is_emitter

    px = sx.copy()
    py = sy.copy()
    inv_4s2 = 1.0 / (4.0 * sigma * sigma)
    chunk = max(1, min(1024, max(1, (128 * 1024) // max(1, uf.size))))
    for _ in range(_PRE_MEANSHIFT_ITERS):
        for start in range(0, n_seeds, chunk):
            stop = min(start + chunk, n_seeds)
            dx = px[start:stop, None] - ux[None, :]
            dy = py[start:stop, None] - uy[None, :]
            w = uf[None, :] * np.exp(-(dx * dx + dy * dy) * inv_4s2)
            ws = np.sum(w, axis=-1)
            valid = ws > 0.0
            if bool(np.any(valid)):
                wv = w[valid]
                wsv = ws[valid]
                nx = np.sum(wv * ux[None, :], axis=-1) / wsv
                ny = np.sum(wv * uy[None, :], axis=-1) / wsv
                pv_idx = np.flatnonzero(valid) + start
                px[pv_idx] = nx
                py[pv_idx] = ny

    # Deduplicate seeds already collapsed within 1e-3 * sigma while keeping emitter flag if any merged.
    dsu = _DisjointSet(n_seeds)
    pts = np.column_stack((px, py))
    for i, j in sorted(cKDTree(pts).query_pairs(r=_MODE_MERGE_TOL_NSIGMA * sigma)):
        dsu.union(int(i), int(j))

    groups = dsu.groups()
    keep_x: list[float] = []
    keep_y: list[float] = []
    keep_em: list[bool] = []
    for root in sorted(groups):
        members = groups[root]
        keep_x.append(float(px[root]))
        keep_y.append(float(py[root]))
        keep_em.append(any(bool(is_emitter[m]) for m in members))
    return (
        np.array(keep_x, dtype=np.float64),
        np.array(keep_y, dtype=np.float64),
        np.array(keep_em, dtype=np.bool_),
    )


def _mean_shift_scalar(
    x: float,
    y: float,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[float, float, float]:
    """Compute one monotonic mean-shift step ``(x_ms, y_ms, f_ms)`` on ``F_0``."""
    inv_4s2 = 1.0 / (4.0 * sigma * sigma)
    dx = x - ux
    dy = y - uy
    w = uf * np.exp(-(dx * dx + dy * dy) * inv_4s2)
    ws = float(np.sum(w))
    if ws <= 0.0:
        return x, y, 0.0
    x_ms = float(np.sum(w * ux)) / ws
    y_ms = float(np.sum(w * uy)) / ws
    f_ms = _eval_flux_map_scalar(x_ms, y_ms, ux, uy, uf, sigma)
    return x_ms, y_ms, f_ms


def _eval_directional_d3_d4(
    x: float,
    y: float,
    dx_d: float,
    dy_d: float,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[float, float]:
    """Evaluate exact analytical 3rd and 4th directional derivatives of ``F_0`` along ``(dx_d, dy_d)``."""
    s2 = 2.0 * sigma * sigma
    inv_s2 = 1.0 / s2
    rx = x - ux
    ry = y - uy
    w = uf * np.exp(-(rx * rx + ry * ry) * (0.5 * inv_s2))
    t = dx_d * rx + dy_d * ry
    q = t * t * inv_s2
    inv_s2_sq = inv_s2 * inv_s2
    d3 = float(np.sum(w * t * (3.0 - q))) * inv_s2_sq
    d4 = float(np.sum(w * (3.0 - 6.0 * q + q * q))) * inv_s2_sq
    return d3, d4


def _escape_along_dirs(
    x: float,
    y: float,
    f0: float,
    dirs: tuple[tuple[float, float], ...],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[float, float] | None:
    """Find an uphill escape step along ``dirs`` using value and directional-gradient probes."""
    g_tol = 1e-14 * f0 / sigma
    for r_nsig in _MODE_PROBE_RADII_NSIGMA:
        radius = r_nsig * sigma
        best_score = -math.inf
        best_pt: tuple[float, float] | None = None
        for dx_d, dy_d in dirs:
            px = x + radius * dx_d
            py = y + radius * dy_d
            pf, pgx, pgy, _, _, _ = _eval_flux_map_derivatives_scalar(px, py, ux, uy, uf, sigma)
            dir_g = dx_d * pgx + dy_d * pgy
            if pf > f0 * (1.0 + 1e-14) or dir_g > g_tol:
                score = (pf - f0) + radius * dir_g
                if score > best_score:
                    best_score = score
                    best_pt = (px, py)
        if best_pt is not None:
            return best_pt
    return None


def _eval_mixed_d122(
    x: float,
    y: float,
    v1x: float,
    v1y: float,
    v2x: float,
    v2y: float,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> float:
    """Evaluate exact mixed third directional derivative ``D_{v1, v2, v2} F_0(x, y)``."""
    inv_s2 = 1.0 / (2.0 * sigma * sigma)
    rx = x - ux
    ry = y - uy
    w = uf * np.exp(-(rx * rx + ry * ry) * (0.5 * inv_s2))
    t1 = v1x * rx + v1y * ry
    t2 = v2x * rx + v2y * ry
    q2 = t2 * t2 * inv_s2
    return float(np.sum(w * t1 * (1.0 - q2))) * (inv_s2 * inv_s2)


def _classify_degenerate_stationary(
    x: float,
    y: float,
    f0: float,
    lam1: float,
    c_ref: float,
    v1x: float,
    v1y: float,
    v2x: float,
    v2y: float,
    is_emitter_seed: bool,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[str, float, float]:
    """Classify a degenerate stationary point (``|lam2| <= eps``) via analytical 3rd/4th derivatives."""
    d3_tol = 1e-9 * f0 / (sigma * sigma * sigma)
    d4_tol = 1e-9 * f0 / (sigma**4)

    if abs(lam1) <= _MODE_EIG_EPS * c_ref:
        # Both eigenvalues vanish (e.g., 3-fold monkey saddle rotated by any angle): check 12 unit rays.
        best_d3 = 0.0
        best_dir: tuple[float, float] | None = None
        max_d4 = -math.inf
        for dx_d, dy_d in _DEGEN_DIRS_12:
            d3, d4 = _eval_directional_d3_d4(x, y, dx_d, dy_d, ux, uy, uf, sigma)
            if d3 > best_d3:
                best_d3 = d3
                best_dir = (dx_d, dy_d)
            if d4 > max_d4:
                max_d4 = d4
        if best_dir is not None and best_d3 > d3_tol:
            escaped = _escape_along_dirs(x, y, f0, (best_dir,), ux, uy, uf, sigma)
            if escaped is not None:
                return "step", escaped[0], escaped[1]
            return "reject", x, y
        if max_d4 < -d4_tol:
            return "accept", x, y
        if max_d4 > d4_tol and is_emitter_seed:
            escaped = _escape_along_dirs(x, y, f0, _DEGEN_DIRS_12, ux, uy, uf, sigma)
            if escaped is not None:
                return "step", escaped[0], escaped[1]
        return "reject", x, y

    # 1D degeneracy along v2: include transverse coupling -3 * D122^2 / lam1 along curved ridge y(s).
    d3, d4 = _eval_directional_d3_d4(x, y, v2x, v2y, ux, uy, uf, sigma)
    if abs(d3) > d3_tol:
        sign_d3 = 1.0 if d3 > 0.0 else -1.0
        up_dir = ((sign_d3 * v2x, sign_d3 * v2y),)
        escaped = _escape_along_dirs(x, y, f0, up_dir, ux, uy, uf, sigma)
        if escaped is not None:
            return "step", escaped[0], escaped[1]
        return "reject", x, y
    d122 = _eval_mixed_d122(x, y, v1x, v1y, v2x, v2y, ux, uy, uf, sigma)
    d4_eff = d4 - 3.0 * (d122 * d122) / lam1
    if d4_eff < -d4_tol:
        return "accept", x, y
    if d4_eff > d4_tol:
        if is_emitter_seed:
            ridge_c = -0.5 * d122 / lam1
            for r_nsig in _MODE_PROBE_RADII_NSIGMA:
                rad = r_nsig * sigma
                for sign in (1.0, -1.0):
                    s = sign * rad
                    y_off = ridge_c * s * s
                    px = x + s * v2x + y_off * v1x
                    py = y + s * v2y + y_off * v1y
                    if _eval_flux_map_scalar(px, py, ux, uy, uf, sigma) > f0 * (1.0 + 1e-14):
                        return "step", px, py
        return "reject", x, y

    # Higher-order degeneracy (d3 == d4_eff == 0): verify strict downhill on +/- v2.
    escaped = _escape_along_dirs(x, y, f0, ((v2x, v2y), (-v2x, -v2y)), ux, uy, uf, sigma)
    if escaped is not None:
        return "step", escaped[0], escaped[1]
    return "reject", x, y


def _try_accept_mode(
    x: float,
    y: float,
    f0: float,
    gx: float,
    gy: float,
    lam1: float,
    lam2: float,
    v1x: float,
    v1y: float,
    v2x: float,
    v2y: float,
    c_ref: float,
    pos_tol: float,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[str, float, float, float]:
    """Evaluate Newton step and strict convergence + Kantorovich fold check for negative-definite Hessian."""
    g1 = v1x * gx + v1y * gy
    g2 = v2x * gx + v2y * gy
    pnx = -(g1 / lam1) * v1x - (g2 / lam2) * v2x
    pny = -(g1 / lam1) * v1y - (g2 / lam2) * v2y
    pn_norm = math.hypot(pnx, pny)
    if math.hypot(gx, gy) <= _MODE_GRAD_TOL_SCALE * (f0 / sigma) and pn_norm <= pos_tol:
        if abs(lam2) < _MODE_INFLECTION_CURV_RATIO * c_ref:
            # Kantorovich fold-inflection guard: at a genuine maximum, 2|g2*d3| << lam2^2;
            # crawling down a saddle-node inflection keeps 2|g2*d3| / lam2^2 == 1 identically.
            d3, _ = _eval_directional_d3_d4(x, y, v2x, v2y, ux, uy, uf, sigma)
            if 2.0 * abs(g2 * d3) > 1e-3 * (lam2 * lam2):
                return "fold", pnx, pny, d3
        return "accept", pnx, pny, 0.0
    return "continue", pnx, pny, 0.0


def _polish_mode_seed(
    x_init: float,
    y_init: float,
    is_emitter_seed: bool,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[float, float, float] | None:
    """Ascend from one seed via hybrid mean-shift, Newton polish, and analytical catastrophe checks."""
    x = x_init
    y = y_init
    step_cap = _MODE_STEP_CAP_NSIGMA * sigma
    pos_tol = _MODE_NEWTON_POS_TOL_NSIGMA * sigma

    for _ in range(_MODE_MAX_ITER):
        f0, gx, gy, hxx, hyy, hxy = _eval_flux_map_derivatives_scalar(x, y, ux, uy, uf, sigma)
        if not math.isfinite(f0) or f0 <= 0.0:
            return None
        lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh(hxx, hxy, hyy)
        c_ref = f0 / (2.0 * sigma * sigma)
        g_ref = f0 / sigma
        g_norm = math.hypot(gx, gy)

        if lam2 < -_MODE_EIG_EPS * c_ref:
            status, pnx, pny, d3 = _try_accept_mode(
                x, y, f0, gx, gy, lam1, lam2, v1x, v1y, v2x, v2y, c_ref, pos_tol, ux, uy, uf, sigma
            )
            if status == "accept":
                return x, y, f0
            pn_norm = math.hypot(pnx, pny)
            if status == "fold":
                if pn_norm > 1e-12 * sigma and pn_norm <= step_cap and (gx * pnx + gy * pny) > 0.0:
                    xn = x + pnx
                    yn = y + pny
                    if _eval_flux_map_scalar(xn, yn, ux, uy, uf, sigma) >= f0 * (1.0 - 1e-14):
                        x, y = xn, yn
                        continue
                d3_tol = 1e-9 * f0 / (sigma * sigma * sigma)
                if abs(d3) > d3_tol:
                    s_jump = math.copysign(max(1e-4 * sigma, 3.0 * abs(lam2 / d3)), d3)
                    px = x + s_jump * v2x
                    py = y + s_jump * v2y
                    pf, pgx, pgy, _, _, _ = _eval_flux_map_derivatives_scalar(px, py, ux, uy, uf, sigma)
                    dir_g = math.copysign(1.0, d3) * (v2x * pgx + v2y * pgy)
                    if pf > f0 * (1.0 + 1e-14) or dir_g > 1e-14 * f0 / sigma:
                        x, y = px, py
                        continue
                    return None
                return x, y, f0

            x_ms, y_ms, f_ms = _mean_shift_scalar(x, y, ux, uy, uf, sigma)
            if pn_norm <= step_cap and (gx * pnx + gy * pny) > 0.0:
                xn = x + pnx
                yn = y + pny
                f_n = _eval_flux_map_scalar(xn, yn, ux, uy, uf, sigma)
                if f_n >= f0 * (1.0 - 1e-14) and f_n >= f_ms * (1.0 - 1e-14):
                    x, y = xn, yn
                    continue
            x, y = x_ms, y_ms
            continue

        if lam2 > _MODE_EIG_EPS * c_ref:
            if g_norm <= _MODE_GRAD_TOL_SCALE * g_ref:
                if not is_emitter_seed:
                    return None
                escaped = _escape_along_dirs(x, y, f0, ((v2x, v2y), (-v2x, -v2y)), ux, uy, uf, sigma)
                if escaped is not None:
                    x, y = escaped
                    continue
                return None
            x, y, _ = _mean_shift_scalar(x, y, ux, uy, uf, sigma)
            continue

        # Degenerate stationary-point branch (|lam2| <= eig_eps * c_ref).
        if g_norm <= _MODE_GRAD_TOL_SCALE * g_ref:
            status_d, nx, ny = _classify_degenerate_stationary(
                x, y, f0, lam1, c_ref, v1x, v1y, v2x, v2y, is_emitter_seed, ux, uy, uf, sigma
            )
            if status_d == "accept":
                return x, y, f0
            if status_d == "step":
                x, y = nx, ny
                continue
            return None
        x, y, _ = _mean_shift_scalar(x, y, ux, uy, uf, sigma)

    # Final strict verification check after max iterations (no relaxed gradient-only acceptance).
    f0, gx, gy, hxx, hyy, hxy = _eval_flux_map_derivatives_scalar(x, y, ux, uy, uf, sigma)
    if not math.isfinite(f0) or f0 <= 0.0:
        return None
    lam1, lam2, v1x, v1y, v2x, v2y = _sym2x2_eigh(hxx, hxy, hyy)
    c_ref = f0 / (2.0 * sigma * sigma)
    if lam2 < -_MODE_EIG_EPS * c_ref:
        status, _, _, _ = _try_accept_mode(
            x, y, f0, gx, gy, lam1, lam2, v1x, v1y, v2x, v2y, c_ref, pos_tol, ux, uy, uf, sigma
        )
        return (x, y, f0) if status == "accept" else None
    if abs(lam2) <= _MODE_EIG_EPS * c_ref and math.hypot(gx, gy) <= _MODE_GRAD_TOL_SCALE * (f0 / sigma):
        status_d, _, _ = _classify_degenerate_stationary(
            x, y, f0, lam1, c_ref, v1x, v1y, v2x, v2y, is_emitter_seed, ux, uy, uf, sigma
        )
        if status_d == "accept":
            return x, y, f0
    return None


def _deduplicate_modes(
    modes: list[tuple[float, float, float]],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Merge duplicate maxima by distance or missing segment valley and sort canonically."""
    n = len(modes)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    dsu = _DisjointSet(n)
    merge_tol = _MODE_MERGE_TOL_NSIGMA * sigma
    valley_tol = _MODE_VALLEY_CHECK_NSIGMA * sigma
    t_grid = np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0], dtype=np.float64)

    if n > 1:
        pts = np.array([[m[0], m[1]] for m in modes], dtype=np.float64)
        for i, j in sorted(cKDTree(pts).query_pairs(r=valley_tol)):
            if dsu.find(i) == dsu.find(j):
                continue
            xi, yi, fi = modes[i]
            xj, yj, fj = modes[j]
            dist = math.hypot(xi - xj, yi - yj)
            if dist <= merge_tol:
                dsu.union(i, j)
            else:
                sx = xi + t_grid * (xj - xi)
                sy = yi + t_grid * (yj - yi)
                f_seg = _eval_flux_map(sx, sy, ux, uy, uf, sigma)
                if float(np.min(f_seg)) >= min(fi, fj) * (1.0 - 1e-12):
                    dsu.union(i, j)

    groups = dsu.groups()
    unique_modes: list[tuple[float, float, float]] = []
    for members in groups.values():
        best = min((modes[m] for m in members), key=lambda m: (-m[2], m[0], m[1]))
        unique_modes.append(best)

    unique_modes.sort(key=lambda m: (-m[2], m[0], m[1]))
    cx = np.array([m[0] for m in unique_modes], dtype=np.float64)
    cy = np.array([m[1] for m in unique_modes], dtype=np.float64)
    cf = np.array([m[2] for m in unique_modes], dtype=np.float64)
    return cx, cy, cf


def _find_gaussian_candidates_canonical(
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uf: NDArray[np.float64],
    sigma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Find local maxima of ``F_0`` for already-canonicalized positive components."""
    m = uf.size
    if m == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    if m == 1:
        return ux.copy(), uy.copy(), uf.copy()

    # Normalize fluxes for scale-invariant mode positions, then evaluate returned heights on raw uf.
    f_max = float(np.max(uf))
    uf_norm = uf / f_max

    if m == 2:
        pts_2 = _solve_two_emitter_line(
            float(ux[0]),
            float(uy[0]),
            float(uf_norm[0]),
            float(ux[1]),
            float(uy[1]),
            float(uf_norm[1]),
            sigma,
        )
        cx = np.array([p[0] for p in pts_2], dtype=np.float64)
        cy = np.array([p[1] for p in pts_2], dtype=np.float64)
        cf = _eval_flux_map(cx, cy, ux, uy, uf, sigma)
        order = np.lexsort((cy, cx, -cf))
        return cx[order], cy[order], cf[order]

    clusters = _cluster_emitters(ux, uy, _CLUSTER_LINK_NSIGMA * sigma)
    accepted: list[tuple[float, float, float]] = []
    for member_indices in clusters:
        idx_arr = np.array(member_indices, dtype=np.int64)
        sx, sy, is_em = _generate_cluster_seeds(ux[idx_arr], uy[idx_arr], uf_norm[idx_arr], sigma)
        if sx.size > idx_arr.size:
            sx, sy, is_em = _pre_collapse_seeds(sx, sy, is_em, ux, uy, uf_norm, sigma)
        for k in range(sx.size):
            res = _polish_mode_seed(float(sx[k]), float(sy[k]), bool(is_em[k]), ux, uy, uf_norm, sigma)
            if res is not None:
                accepted.append(res)

    cx, cy, _ = _deduplicate_modes(accepted, ux, uy, uf_norm, sigma)
    cf = _eval_flux_map(cx, cy, ux, uy, uf, sigma)
    order = np.lexsort((cy, cx, -cf))
    return cx[order], cy[order], cf[order]


def find_gaussian_candidates(
    comp_x: ArrayLike,
    comp_y: ArrayLike,
    comp_flux: ArrayLike,
    sigma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Find local maxima of the noise-free blended circular-Gaussian PSF flux map.

    Evaluates the continuous blended PSF flux surface
    ``F_0(x) = sum_k f_k * exp(-|x - x_k|^2 / (4 * sigma^2))`` on a Euclidean tangent
    plane using normalized fluxes during optimization for global flux-scale invariance
    before evaluating heights on the original fluxes. Mode recovery is analytically
    exact for 1- or 2-emitter scenes; for local ``6 * sigma`` clusters with 3 or more
    emitters, recovery is deterministic and seed-based (seeding from emitters,
    cluster/triple centroids, acute-triple orthocenters, close pairwise midpoints, and
    a ``0.5 * sigma`` stencil inside the ``2 * sigma`` emitter-union neighborhood) and
    may miss extremely narrow higher-order non-emitter basins outside those seeds.

    Parameters
    ----------
    comp_x, comp_y : 1D array-like of float
        Component tangent-plane coordinates in arcseconds [arcsec].
    comp_flux : 1D array-like of float
        Noise-free component fluxes in nanoJanskys [nJy] (must be non-negative;
        zero-flux entries are ignored).
    sigma : float
        Circular Gaussian PSF width ``sigma`` in arcseconds [arcsec] (> 0).

    Returns
    -------
    cand_x, cand_y, cand_flux : tuple of 1D numpy.ndarray of float64
        Tangent-plane positions [arcsec] and noise-free PSF fluxes ``F_0`` [nJy] of
        each strictly positive local maximum, sorted canonically by
        ``(-cand_flux, cand_x, cand_y)``.

    Raises
    ------
    ValueError
        If ``sigma`` is not a finite positive float, if input arrays are not 1D with
        matching lengths, or if any coordinate/flux is non-finite or flux is negative.
    """
    sigma_val = require_float(sigma, name="sigma", min_val=0.0, strict_min=True)
    ux, uy, uf = _canonicalize_components(comp_x, comp_y, comp_flux)
    return _find_gaussian_candidates_canonical(ux, uy, uf, sigma_val)


class GaussianCandidates(CandidatesStage):
    """Per-visit tabular candidate finder locating positive-flux Gaussian PSF maxima.

    Finds local maxima of the noise-free blended circular-Gaussian PSF flux surface
    ``F_0(x)`` (identical to maxima of ``S(x) = F_0(x) / sigma_F(F_0(x))`` for all
    physical noise models with strictly increasing ``F / sigma_F(F)``), assigns
    deterministic collision-free lattice cell and slot keys within each scene before
    any optional ``min_snr`` cut, and writes the canonical ``candidates`` DataFrame to
    ``work["candidates"]``.

    Parameters
    ----------
    min_snr : float or None, optional
        Optional lower bound on noise-free ``snr_perfect`` [dimensionless] applied
        after draw-key slot assignment. ``None`` (default) keeps all positive-flux
        local maxima. Must be finite and non-negative when specified.

    Raises
    ------
    ValueError
        If ``min_snr`` is boolean, non-finite, or negative.
    """

    def __init__(self, min_snr: float | None = None) -> None:
        self.min_snr: float | None = (
            None if min_snr is None else require_float(min_snr, name="min_snr", min_val=0.0)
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
        _check_tabular_compatibility(survey_info, stage_name="GaussianCandidates")

    def run(self, work: Workspace) -> None:
        """Populate ``work["candidates"]`` with positive-flux noise-free maxima for the visit.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``components`` and visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` lacks valid PSF width, pixel scale, or ``sigma_f``.
        """
        visit, sigma, sigma_f = _require_tabular_visit(work, stage_name="GaussianCandidates")
        comp_x, comp_y, comp_flux = _extract_visit_positive_components(work, obs_idx=visit.obs_idx)
        if comp_flux.size == 0:
            work["candidates"] = empty_candidates_frame()
            return

        cand_x, cand_y, cand_flux = _find_gaussian_candidates_canonical(comp_x, comp_y, comp_flux, sigma)
        if cand_x.size == 0:
            work["candidates"] = empty_candidates_frame()
            return

        delta = LATTICE_SPACING_SIGMA * sigma
        cell_i, cell_j = KeyedSampler._checked_lattice_indices(cand_x / delta, cand_y / delta, offset=0.0)
        slot = assign_draw_slots(cell_i, cell_j, cand_x, cand_y)

        cand_ra, cand_dec = work.sampler.tangent_to_sky(cand_x, cand_y, visit.obs_idx)
        fluxerr = _sigma_f_array(sigma_f, cand_flux)
        snr_perfect = cand_flux / fluxerr

        if self.min_snr is not None:
            keep = snr_perfect >= self.min_snr
            if not bool(np.any(keep)):
                work["candidates"] = empty_candidates_frame()
                return
            cand_x = cand_x[keep]
            cand_y = cand_y[keep]
            cand_ra = cand_ra[keep]
            cand_dec = cand_dec[keep]
            snr_perfect = snr_perfect[keep]
            cell_i = cell_i[keep]
            cell_j = cell_j[keep]
            slot = slot[keep]

        order = np.lexsort((slot, cell_j, cell_i, cand_y, cand_x, -snr_perfect))
        n = order.size
        work["candidates"] = pd.DataFrame(
            {
                "scene_id": np.full(n, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n, visit.obs_idx, dtype=np.int64),
                "ra": cand_ra[order].astype(np.float64, copy=False),
                "dec": cand_dec[order].astype(np.float64, copy=False),
                "snr_perfect": snr_perfect[order].astype(np.float64, copy=False),
                "_draw_cell_i": cell_i[order].astype(np.int64, copy=False),
                "_draw_cell_j": cell_j[order].astype(np.int64, copy=False),
                "_draw_slot": slot[order].astype(np.int64, copy=False),
            }
        )
