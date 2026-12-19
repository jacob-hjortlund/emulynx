"""LSST per-visit object-update stage computing chi2-inflated mean positions over a sliding window."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import coerce_float64_array
from ...hats_io import (
    _canonicalize_1d_sky_coords,
    _canonicalize_validated_arrays,
    _sky_to_unit_vectors_canon,
)
from ...sampler import _sky_to_tangent_validated, _tangent_to_sky_validated
from ...stages import ObjectUpdateStage, _merge_mjd_bounds, _prepare_object_update_arrays
from ...workspace import ProductSpec, SceneHistory, Workspace, _extract_nonnull_int64
from ._common import (
    _extract_history_oids,
    _history_array_to_float64,
    _map_oids_to_positions,
    _require_optional_frame,
    _require_visit_mjd,
    _sorted_unique_object_ids,
    _validate_history_window,
)

__all__ = [
    "ObjectUpdate",
]

_HISTORY_COLS: tuple[str, ...] = ("local_object_id", "ra", "dec", "ra_err", "dec_err")


class _DetectionArrays(NamedTuple):
    """Aligned 1D detection ID, sky coordinate, and astrometric error arrays."""

    oids: NDArray[np.int64]
    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]


class _GroupedHistory(NamedTuple):
    """Archived in-window detections stably grouped by updated-object index."""

    slices: dict[int, tuple[int, int]]
    ra: NDArray[np.float64] | None
    dec: NDArray[np.float64] | None
    ra_err: NDArray[np.float64] | None
    dec_err: NDArray[np.float64] | None


def _spherical_mean_canon(ra_c: NDArray[np.float64], dec_c: NDArray[np.float64]) -> tuple[float, float]:
    """Compute canonical unweighted spherical mean ``(ra0, dec0)`` [deg] from canonical 1D arrays."""
    xyz = _sky_to_unit_vectors_canon(ra_c, dec_c)
    s = np.asarray(np.sum(xyz, axis=0, dtype=np.float64), dtype=np.float64)
    norm = float(np.linalg.norm(s))
    if norm == 0.0:
        return float(ra_c[0]), float(dec_c[0])
    sx, sy, sz = float(s[0]) / norm, float(s[1]) / norm, float(s[2]) / norm
    dec0 = max(-90.0, min(90.0, math.degrees(math.atan2(sz, math.hypot(sx, sy)))))
    ra0 = math.degrees(math.atan2(sy, sx))
    ra0_arr, dec0_arr = _canonicalize_validated_arrays(
        np.array([ra0], dtype=np.float64),
        np.array([dec0], dtype=np.float64),
    )
    return float(ra0_arr[0]), float(dec0_arr[0])


def _compute_mean_position(
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    ra_err: NDArray[np.float64],
    dec_err: NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Compute LSST ``MeanDiaPosition`` ``(ra, dec, ra_err, dec_err)`` for one object's detections."""
    ra_c, dec_c = _canonicalize_1d_sky_coords(ra, dec, caller="ObjectUpdate")
    finite_diag = np.isfinite(ra_err) & (ra_err > 0.0) & np.isfinite(dec_err) & (dec_err > 0.0)
    n_diag = int(np.count_nonzero(finite_diag))
    if n_diag == 1:
        idx = int(np.flatnonzero(finite_diag)[0])
        return float(ra_c[idx]), float(dec_c[idx]), float(ra_err[idx]), float(dec_err[idx])
    if n_diag > 1:
        ra_v = ra_c[finite_diag]
        dec_v = dec_c[finite_diag]
        ra_err_v = ra_err[finite_diag]
        dec_err_v = dec_err[finite_diag]
        ra0, dec0 = _spherical_mean_canon(ra_v, dec_v)
        dx_v, dy_v = _sky_to_tangent_validated(
            ra_v, dec_v, np.full(n_diag, ra0, dtype=np.float64), np.full(n_diag, dec0, dtype=np.float64)
        )
        w_ra = 1.0 / (ra_err_v * ra_err_v)
        w_dec = 1.0 / (dec_err_v * dec_err_v)
        sum_w_ra = float(np.sum(w_ra))
        sum_w_dec = float(np.sum(w_dec))
        mu_x = float(np.sum(w_ra * dx_v)) / sum_w_ra
        mu_y = float(np.sum(w_dec * dy_v)) / sum_w_dec
        ra_out, dec_out = _tangent_to_sky_validated(
            np.array([mu_x], dtype=np.float64),
            np.array([mu_y], dtype=np.float64),
            np.array([ra0], dtype=np.float64),
            np.array([dec0], dtype=np.float64),
        )
        ra_obj, dec_obj = _canonicalize_validated_arrays(ra_out, dec_out)
        res_x = (dx_v - mu_x) / ra_err_v
        res_y = (dy_v - mu_y) / dec_err_v
        chi2 = float(np.sum(res_x * res_x + res_y * res_y))
        error_scale = math.sqrt(max(1.0, chi2 / (2 * (n_diag - 1))))
        return (
            float(ra_obj[0]),
            float(dec_obj[0]),
            (1.0 / math.sqrt(sum_w_ra)) * error_scale,
            (1.0 / math.sqrt(sum_w_dec)) * error_scale,
        )
    n = ra_c.shape[0]
    if n == 1:
        return float(ra_c[0]), float(dec_c[0]), float("nan"), float("nan")
    ra0, dec0 = _spherical_mean_canon(ra_c, dec_c)
    dx, dy = _sky_to_tangent_validated(
        ra_c, dec_c, np.full(n, ra0, dtype=np.float64), np.full(n, dec0, dtype=np.float64)
    )
    inv_sqrt_n = 1.0 / math.sqrt(n)
    return ra0, dec0, float(np.std(dx, ddof=1)) * inv_sqrt_n, float(np.std(dy, ddof=1)) * inv_sqrt_n


def _coerce_hist_float_array(
    entry: tuple[NDArray[Any], NDArray[np.bool_] | None] | None,
    *,
    n_rows: int,
    keep_mask: NDArray[np.bool_] | None,
    name: str,
) -> NDArray[np.float64]:
    """Extract a ``float64`` array from a ``detection_column_arrays`` entry (``NaN`` if absent/null)."""
    if entry is None:
        return np.full(n_rows, np.nan, dtype=np.float64)
    vals, valid = entry
    if keep_mask is not None:
        vals = vals[keep_mask]
        valid = None if valid is None else valid[keep_mask]
    return _history_array_to_float64(vals, valid, name=name)


def _fetch_history_window(
    history: SceneHistory,
    *,
    min_mjd: float,
    visit_mjd: float,
) -> _DetectionArrays | None:
    """Fetch archived in-window detection arrays with non-null ``local_object_id``, or ``None`` if empty."""
    if history.n_detections == 0:
        return None
    hist_cols = history.detection_column_arrays(_HISTORY_COLS, min_mjd=min_mjd, max_mjd=visit_mjd)
    oid_entry = hist_cols.get("local_object_id")
    if oid_entry is None:
        return None
    raw_oids, oid_valid = oid_entry
    h_oids = _extract_history_oids(raw_oids, oid_valid)
    if h_oids is None:
        return None
    if "ra" not in hist_cols or "dec" not in hist_cols:
        raise ValueError("ObjectUpdate requires 'ra' and 'dec' columns in archived history detections.")
    n_h = h_oids.shape[0]
    h_ra = _coerce_hist_float_array(
        hist_cols["ra"], n_rows=n_h, keep_mask=oid_valid, name="history.detections.ra"
    )
    h_dec = _coerce_hist_float_array(
        hist_cols["dec"], n_rows=n_h, keep_mask=oid_valid, name="history.detections.dec"
    )
    h_ra_err = _coerce_hist_float_array(
        hist_cols.get("ra_err"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.ra_err"
    )
    h_dec_err = _coerce_hist_float_array(
        hist_cols.get("dec_err"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.dec_err"
    )
    return _DetectionArrays(h_oids, h_ra, h_dec, h_ra_err, h_dec_err)


def _extract_current_detections(
    detections: pd.DataFrame,
    *,
    visit_mjd: float,
) -> tuple[_DetectionArrays, NDArray[np.float64]] | None:
    """Extract non-null current-visit detection arrays and epoch MJDs needed by ``ObjectUpdate``."""
    for req_col in ("local_object_id", "ra", "dec"):
        if req_col not in detections.columns:
            raise ValueError(f"ObjectUpdate requires column {req_col!r} on detections.")
    cur_oids, valid_mask = _extract_nonnull_int64(
        detections["local_object_id"], name="detections.local_object_id"
    )
    if cur_oids.size == 0:
        return None
    n_cur = cur_oids.shape[0]
    ra_ser = detections["ra"] if valid_mask is None else detections["ra"].iloc[valid_mask]
    dec_ser = detections["dec"] if valid_mask is None else detections["dec"].iloc[valid_mask]
    cur_ra, cur_dec = _canonicalize_1d_sky_coords(ra_ser, dec_ser, caller="ObjectUpdate")
    if "ra_err" in detections.columns:
        ser_re = detections["ra_err"] if valid_mask is None else detections["ra_err"].iloc[valid_mask]
        cur_ra_err = coerce_float64_array(ser_re, name="detections.ra_err")
    else:
        cur_ra_err = np.full(n_cur, np.nan, dtype=np.float64)
    if "dec_err" in detections.columns:
        ser_de = detections["dec_err"] if valid_mask is None else detections["dec_err"].iloc[valid_mask]
        cur_dec_err = coerce_float64_array(ser_de, name="detections.dec_err")
    else:
        cur_dec_err = np.full(n_cur, np.nan, dtype=np.float64)
    if "mjd" in detections.columns:
        ser_m = detections["mjd"] if valid_mask is None else detections["mjd"].iloc[valid_mask]
        cur_mjds = coerce_float64_array(ser_m, name="detections.mjd")
    else:
        cur_mjds = np.full(n_cur, visit_mjd, dtype=np.float64)
    return _DetectionArrays(cur_oids, cur_ra, cur_dec, cur_ra_err, cur_dec_err), cur_mjds


def _copy_object_coord_arrays(
    obj_df: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return fresh writable ``float64`` copies of ``ra``, ``dec``, ``ra_err``, and ``dec_err``."""
    return (
        np.array(coerce_float64_array(obj_df["ra"], name="objects.ra"), copy=True),
        np.array(coerce_float64_array(obj_df["dec"], name="objects.dec"), copy=True),
        np.array(coerce_float64_array(obj_df["ra_err"], name="objects.ra_err"), copy=True),
        np.array(coerce_float64_array(obj_df["dec_err"], name="objects.dec_err"), copy=True),
    )


def _group_history_by_updated_oids(
    hist_win: _DetectionArrays | None, u_oids: NDArray[np.int64]
) -> _GroupedHistory:
    """Filter archived in-window detections to sorted ``u_oids`` and group stably per updated object."""
    if hist_win is None:
        return _GroupedHistory({}, None, None, None, None)
    h_oids, r_ra, r_dec, r_re, r_de = hist_win
    h_u_idx = _map_oids_to_positions(h_oids, u_oids)
    h_keep = np.flatnonzero(h_u_idx >= 0)
    if h_keep.size == 0:
        return _GroupedHistory({}, None, None, None, None)
    hk_u = h_u_idx[h_keep]
    h_ord = np.argsort(hk_u, kind="mergesort")
    h_sel = h_keep[h_ord]
    hu_vals, hu_starts, hu_counts = np.unique(hk_u[h_ord], return_index=True, return_counts=True)
    h_slices = {
        int(uid): (int(st), int(st + cnt))
        for uid, st, cnt in zip(hu_vals.tolist(), hu_starts.tolist(), hu_counts.tolist(), strict=True)
    }
    return _GroupedHistory(h_slices, r_ra[h_sel], r_dec[h_sel], r_re[h_sel], r_de[h_sel])


def _update_objects(
    obj_df: pd.DataFrame,
    oids_sorted: NDArray[np.int64],
    obj_order: NDArray[np.int64] | None,
    *,
    cur_data: _DetectionArrays,
    cur_mjds: NDArray[np.float64],
    history: SceneHistory,
    min_mjd: float,
    visit_mjd: float,
    n_det_arr: NDArray[np.int64],
    first_arr: NDArray[np.float64],
    last_arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Update all detected catalog objects; return updated coordinate arrays or ``None`` if unmatched."""
    cur_oids, cur_ra, cur_dec, cur_re, cur_de = cur_data
    c_order = np.argsort(cur_oids, kind="mergesort")
    s_oids = cur_oids[c_order]
    uniq_oids, c_starts, c_counts = np.unique(s_oids, return_index=True, return_counts=True)
    sorted_pos = _map_oids_to_positions(uniq_oids, oids_sorted)
    matched_u = np.flatnonzero(sorted_pos >= 0)
    if matched_u.size == 0:
        return None

    ra_arr, dec_arr, ra_err_arr, dec_err_arr = _copy_object_coord_arrays(obj_df)
    u_oids = uniq_oids[matched_u]
    u_pos = sorted_pos[matched_u] if obj_order is None else obj_order[sorted_pos[matched_u]]
    u_c_starts, u_c_counts = c_starts[matched_u], c_counts[matched_u]
    s_ra, s_dec = cur_ra[c_order], cur_dec[c_order]
    s_re, s_de = cur_re[c_order], cur_de[c_order]
    s_mjd = cur_mjds[c_order]
    cur_first_all = np.minimum.reduceat(s_mjd, c_starts)[matched_u]
    cur_last_all = np.maximum.reduceat(s_mjd, c_starts)[matched_u]

    hist_summary = history.detection_object_summary() if history.n_detections > 0 else {}
    hist_win = _fetch_history_window(history, min_mjd=min_mjd, visit_mjd=visit_mjd)
    grouped = _group_history_by_updated_oids(hist_win, u_oids)

    for u_i in range(u_oids.size):
        m_pos, oid_val = int(u_pos[u_i]), int(u_oids[u_i])
        c0, c1 = int(u_c_starts[u_i]), int(u_c_starts[u_i] + u_c_counts[u_i])
        c_ra, c_dec, c_re, c_de = s_ra[c0:c1], s_dec[c0:c1], s_re[c0:c1], s_de[c0:c1]
        h_bounds = grouped.slices.get(u_i)
        if h_bounds is not None and grouped.ra is not None:
            h0, h1 = h_bounds
            assert grouped.dec is not None and grouped.ra_err is not None and grouped.dec_err is not None
            ra_all = np.concatenate((grouped.ra[h0:h1], c_ra))
            dec_all = np.concatenate((grouped.dec[h0:h1], c_dec))
            re_all = np.concatenate((grouped.ra_err[h0:h1], c_re))
            de_all = np.concatenate((grouped.dec_err[h0:h1], c_de))
        else:
            ra_all, dec_all, re_all, de_all = c_ra, c_dec, c_re, c_de
        ra_o, dec_o, re_o, de_o = _compute_mean_position(ra_all, dec_all, re_all, de_all)
        ra_arr[m_pos], dec_arr[m_pos] = ra_o, dec_o
        ra_err_arr[m_pos], dec_err_arr[m_pos] = re_o, de_o
        n_det_arr[m_pos] = int(ra_all.size)
        c_first, c_last = float(cur_first_all[u_i]), float(cur_last_all[u_i])
        prev = hist_summary.get(oid_val)
        first_arr[m_pos], last_arr[m_pos] = (
            (c_first, c_last) if prev is None else _merge_mjd_bounds(prev[1], prev[2], c_first, c_last)
        )
    return ra_arr, dec_arr, ra_err_arr, dec_err_arr


class ObjectUpdate(ObjectUpdateStage):
    """LSST per-visit object-update stage mirroring ``lsst.meas.base.MeanDiaPosition``.

    Recomputes ``(ra, dec)`` [deg], :math:`\\chi^2`-inflated ``(ra_err, dec_err)`` [arcsec],
    in-window ``n_detections``, and all-time ``(first_mjd, last_mjd)`` [days] for every
    object receiving a detection in the current visit over the trailing
    ``[visit.mjd - history_window, visit.mjd]`` window. Objects undetected in the current
    visit are left untouched.

    Parameters
    ----------
    history_window : float, default 360.0
        Trailing sliding window duration in days [d] (finite ``>= 0.0`` or ``+inf`` for
        unbounded history). Detections older than ``visit.mjd - history_window`` age out
        of ``ra``, ``dec``, ``ra_err``, ``dec_err``, and ``n_detections``, while
        ``first_mjd`` retains the earliest detection epoch ever recorded.

    Raises
    ------
    ValueError
        If ``history_window`` is boolean, non-numeric, ``NaN``, ``-inf``, or negative.

    Notes
    -----
    Position aggregation follows LSST ``MeanDiaPosition`` missing-error semantics:
    rows with finite, strictly positive ``ra_err`` and ``dec_err`` (``finite_diag``)
    are selected first. When ``n_diag == 1``, that valid detection's canonical
    ``(ra, dec, ra_err, dec_err)`` is passed through directly. When ``n_diag > 1``,
    an unweighted spherical tangent reference ``(ra0, dec0)`` and inverse-variance
    weighted tangent-plane mean are computed strictly over ``finite_diag`` rows (so
    excluded bad-error rows cannot shift the reference or fit), inflating formal
    standard errors isotropically by ``sqrt(max(1.0, chi2 / (2 * (n_diag - 1))))``
    and canonicalizing poles (``|dec| == 90`` -> ``ra == 0.0``). When ``n_diag == 0``,
    single-detection objects keep canonical ``(ra, dec)`` with ``(NaN, NaN)`` errors,
    and multi-detection objects use the unweighted spherical mean with empirical
    tangent-plane SEM ``std(..., ddof=1) / sqrt(n)``.

    Optional columns ``ra_err`` and ``dec_err`` default to ``NaN`` when absent;
    optional ``mjd`` on ``detections`` defaults to ``work.visit.mjd``.
    Intentional differences from LSST Science Pipelines: the tangent reference uses
    only ``finite_diag`` rows when ``n_diag > 1``, ``ra_dec_Cov`` is omitted, and
    no per-visit ``UserWarning`` is emitted when ``n_diag == 0``.
    """

    reads: tuple[str, ...] = ("detections", "objects", "history")
    writes: tuple[str | ProductSpec, ...] = ("objects",)
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("local_object_id", "ra", "dec"),
        "objects": ("local_object_id",),
    }

    def __init__(self, history_window: float = 360.0) -> None:
        self._history_window: float = _validate_history_window(history_window)

    @property
    def history_window(self) -> float:
        """Return the trailing history window duration in days [d] (``+inf`` if unbounded)."""
        return self._history_window

    def run(self, work: Workspace) -> None:
        """Recompute updated objects' positions, uncertainties, counts, and MJD bounds.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections``, ``objects``,
            ``history``, and visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None``.
        TypeError
            If ``work["objects"]`` or ``work["detections"]`` is neither a
            ``pandas.DataFrame`` nor ``None``.
        ValueError
            If ``visit.mjd`` is non-finite, required columns are missing,
            coordinates or numeric columns are invalid, or
            ``objects["local_object_id"]`` contains duplicates.
        """
        visit_mjd, _ = _require_visit_mjd(work, stage_name="ObjectUpdate")
        objects = _require_optional_frame(work, "objects")
        detections = _require_optional_frame(work, "detections")
        if objects is None or detections is None or len(objects) == 0 or len(detections) == 0:
            work["objects"] = objects
            return

        oids_sorted, obj_order = _sorted_unique_object_ids(
            objects, caller="ObjectUpdate", required_cols=("local_object_id",)
        )
        extracted = _extract_current_detections(detections, visit_mjd=visit_mjd)
        if extracted is None:
            work["objects"] = objects
            return
        cur_data, cur_mjds = extracted

        obj_df, _, n_det_arr, first_arr, last_arr = _prepare_object_update_arrays(objects)
        history: SceneHistory = work["history"]
        coords = _update_objects(
            obj_df,
            oids_sorted,
            obj_order,
            cur_data=cur_data,
            cur_mjds=cur_mjds,
            history=history,
            min_mjd=visit_mjd - self._history_window,
            visit_mjd=visit_mjd,
            n_det_arr=n_det_arr,
            first_arr=first_arr,
            last_arr=last_arr,
        )
        if coords is None:
            work["objects"] = objects
            return
        ra_arr, dec_arr, ra_err_arr, dec_err_arr = coords

        out_df = obj_df.copy(deep=True)
        out_df["ra"] = ra_arr
        out_df["dec"] = dec_arr
        out_df["ra_err"] = ra_err_arr
        out_df["dec_err"] = dec_err_arr
        out_df["n_detections"] = n_det_arr
        out_df["first_mjd"] = first_arr
        out_df["last_mjd"] = last_arr
        work["objects"] = out_df
