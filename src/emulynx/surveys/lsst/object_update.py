"""LSST per-visit object-update stage computing positions, per-band flux records, and sparse aging."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from ..._validation import coerce_float64_array, series_to_int64
from ...exceptions import CompatibilityError
from ...hats_io import (
    _canonicalize_1d_sky_coords,
    _canonicalize_validated_arrays,
    _sky_to_unit_vectors_canon,
)
from ...sampler import _sky_to_tangent_validated, _tangent_to_sky_validated
from ...stages import ObjectUpdateStage, _merge_mjd_bounds, _prepare_object_update_arrays
from ...workspace import ColumnSpec, ProductSpec, SceneHistory, Workspace, _extract_nonnull_int64
from ._common import (
    _extract_history_oids,
    _history_array_to_float64,
    _map_oids_to_positions,
    _require_optional_frame,
    _require_visit_mjd,
    _sorted_unique_object_ids,
    _validate_history_window,
)
from .summaries import (
    _EMPTY_BAND_SUMMARY,
    BAND_FLUX_FLOAT_METRICS,
    BAND_FLUX_METRICS,
    BAND_UPDATES_SUBCOLUMNS,
    LSST_BANDS,
    _band_object_col_specs,
    _band_summary_changed,
    _BandSummary,
    _compute_band_summary,
    _detection_delta_col_specs,
    _normalize_bands,
)

__all__ = [
    "ObjectUpdate",
]

_HISTORY_COLS: tuple[str, ...] = (
    "local_object_id",
    "mjd",
    "filter",
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "flux",
    "fluxerr",
)


class _CurrentDetections(NamedTuple):
    """Aligned non-null current-visit detection arrays and row positions into ``detections``."""

    oids: NDArray[np.int64]
    mjd: NDArray[np.float64]
    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]
    flux: NDArray[np.float64]
    fluxerr: NDArray[np.float64]
    orig_pos: NDArray[np.int64]


class _HistoryWindow(NamedTuple):
    """Archived in-window detection arrays with non-null ``local_object_id``."""

    oids: NDArray[np.int64]
    mjd: NDArray[np.float64]
    filt: NDArray[Any]
    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]
    flux: NDArray[np.float64]
    fluxerr: NDArray[np.float64]


class _GroupedHistory(NamedTuple):
    """Archived in-window detections stably grouped by updated-object index."""

    slices: dict[int, tuple[int, int]]
    mjd: NDArray[np.float64] | None
    filt: NDArray[Any] | None
    ra: NDArray[np.float64] | None
    dec: NDArray[np.float64] | None
    ra_err: NDArray[np.float64] | None
    dec_err: NDArray[np.float64] | None
    flux: NDArray[np.float64] | None
    fluxerr: NDArray[np.float64] | None


class _DetDeltaBuffers:
    """Contiguous column buffers for the 11 stage-added detection delta columns."""

    __slots__ = (
        "obj_ra_err",
        "obj_dec_err",
        "obj_n_det",
        "obj_n_det_na",
        "band_floats",
        "band_ndata",
        "band_ndata_na",
    )

    def __init__(self, n_det: int) -> None:
        self.obj_ra_err = np.full(n_det, np.nan, dtype=np.float64)
        self.obj_dec_err = np.full(n_det, np.nan, dtype=np.float64)
        self.obj_n_det = np.zeros(n_det, dtype=np.int64)
        self.obj_n_det_na = np.ones(n_det, dtype=np.bool_)
        self.band_floats = tuple(np.full(n_det, np.nan, dtype=np.float64) for _ in range(7))
        self.band_ndata = np.zeros(n_det, dtype=np.int64)
        self.band_ndata_na = np.ones(n_det, dtype=np.bool_)

    def write_rows(
        self,
        det_rows: NDArray[np.int64],
        ra_err: float,
        dec_err: float,
        n_det: int,
        summary: _BandSummary,
    ) -> None:
        """Populate detection delta rows for one updated object and visit band summary."""
        self.obj_ra_err[det_rows] = ra_err
        self.obj_dec_err[det_rows] = dec_err
        self.obj_n_det[det_rows] = n_det
        self.obj_n_det_na[det_rows] = False
        self.band_floats[0][det_rows] = summary[0]
        self.band_floats[1][det_rows] = summary[1]
        self.band_ndata[det_rows] = summary[2]
        self.band_ndata_na[det_rows] = False
        self.band_floats[2][det_rows] = summary[3]
        self.band_floats[3][det_rows] = summary[4]
        self.band_floats[4][det_rows] = summary[5]
        self.band_floats[5][det_rows] = summary[6]
        self.band_floats[6][det_rows] = summary[7]

    def apply_to_dict(self, data: dict[str, Any]) -> None:
        """Insert all 11 typed detection delta arrays into ``data``."""
        data["obj_ra_err"] = self.obj_ra_err
        data["obj_dec_err"] = self.obj_dec_err
        data["obj_n_detections"] = pd.arrays.IntegerArray(self.obj_n_det, self.obj_n_det_na, copy=False)
        data["band_flux_mean"] = self.band_floats[0]
        data["band_flux_mean_err"] = self.band_floats[1]
        data["band_flux_ndata"] = pd.arrays.IntegerArray(self.band_ndata, self.band_ndata_na, copy=False)
        data["band_flux_sigma"] = self.band_floats[2]
        data["band_flux_min"] = self.band_floats[3]
        data["band_flux_max"] = self.band_floats[4]
        data["band_flux_max_slope"] = self.band_floats[5]
        data["band_flux_err_mean"] = self.band_floats[6]


class _BandColumnsState:
    """Lazy per-band writable buffer manager for top-level ``{band}_flux_*`` object columns."""

    __slots__ = ("_obj_df", "_bands", "_n_obj", "_has_prev_cols", "_row_has_na", "_floats", "_ndata")

    def __init__(self, obj_df: pd.DataFrame, bands: tuple[str, ...], obj_band_cols: tuple[str, ...]) -> None:
        self._obj_df = obj_df
        self._bands = bands
        self._n_obj = len(obj_df)
        cols = set(obj_df.columns)
        self._has_prev_cols = all(c in cols for c in obj_band_cols)
        self._row_has_na: NDArray[np.bool_] | None = None
        if self._has_prev_cols:
            any_na = np.zeros(self._n_obj, dtype=np.bool_)
            for b in bands:
                ser = obj_df[f"{b}_flux_ndata"]
                if ser.dtype == pd.Int64Dtype():
                    na = np.asarray(ser.array.isna(), dtype=np.bool_)
                else:
                    na = ser.isna().to_numpy(dtype=np.bool_)
                any_na |= na
            self._row_has_na = any_na
        self._floats: dict[str, tuple[NDArray[np.float64], ...]] = {}
        self._ndata: dict[str, tuple[NDArray[np.int64], NDArray[np.bool_]]] = {}

    def row_has_prev_bands(self, pos: int) -> bool:
        """Return True if row ``pos`` has initialized non-null prior per-band columns."""
        return self._row_has_na is not None and not bool(self._row_has_na[pos])

    def read_band(self, band: str, pos: int) -> _BandSummary:
        """Read the existing 8-tuple band summary at row ``pos`` without copying unmodified columns."""
        if band in self._floats:
            fl = self._floats[band]
            nd_data, nd_na = self._ndata[band]
            ndata = 0 if nd_na[pos] else int(nd_data[pos])
            return (
                float(fl[0][pos]),
                float(fl[1][pos]),
                ndata,
                float(fl[2][pos]),
                float(fl[3][pos]),
                float(fl[4][pos]),
                float(fl[5][pos]),
                float(fl[6][pos]),
            )
        obj_df = self._obj_df
        nd_val = obj_df[f"{band}_flux_ndata"].iat[pos]
        ndata = 0 if pd.isna(nd_val) else int(nd_val)
        vals = [
            math.nan if pd.isna(v := obj_df[f"{band}_{m}"].iat[pos]) else float(v)
            for m in BAND_FLUX_FLOAT_METRICS
        ]
        return (vals[0], vals[1], ndata, vals[2], vals[3], vals[4], vals[5], vals[6])

    def _ensure_writable(self, band: str) -> None:
        """Lazily copy writable float64 and nullable int64 buffers for ``band``."""
        if band in self._floats:
            return
        obj_df = self._obj_df
        n_obj = self._n_obj
        fl_list: list[NDArray[np.float64]] = []
        for m in BAND_FLUX_FLOAT_METRICS:
            col = f"{band}_{m}"
            if col in obj_df.columns:
                fl_list.append(np.array(coerce_float64_array(obj_df[col], name=f"objects.{col}"), copy=True))
            else:
                fl_list.append(np.full(n_obj, np.nan, dtype=np.float64))
        self._floats[band] = tuple(fl_list)

        nd_col = f"{band}_flux_ndata"
        if nd_col in obj_df.columns:
            ser = obj_df[nd_col]
            if ser.dtype == pd.Int64Dtype():
                ea = ser.array
                na_mask = np.array(ea.isna(), dtype=np.bool_, copy=True)
                data = np.array(
                    ea.to_numpy(dtype=np.int64, na_value=0, copy=False), dtype=np.int64, copy=True
                )
            else:
                if pd.api.types.is_bool_dtype(ser.dtype):
                    raise ValueError(f"objects.{nd_col} must be integer-valued, not bool.")
                na_mask = ser.isna().to_numpy(dtype=np.bool_, copy=True)
                data = np.zeros(n_obj, dtype=np.int64)
                valid = ~na_mask
                if bool(valid.any()):
                    data[valid] = series_to_int64(
                        ser if bool(valid.all()) else ser.loc[valid], name=f"objects.{nd_col}"
                    )
        else:
            data = np.zeros(n_obj, dtype=np.int64)
            na_mask = np.ones(n_obj, dtype=np.bool_)
        self._ndata[band] = (data, na_mask)

    def write_band(self, band: str, pos: int, summary: _BandSummary) -> None:
        """Write an 8-tuple band summary at row ``pos`` for ``band``."""
        self._ensure_writable(band)
        fl = self._floats[band]
        nd_data, nd_na = self._ndata[band]
        fl[0][pos] = summary[0]
        fl[1][pos] = summary[1]
        nd_data[pos] = summary[2]
        nd_na[pos] = False
        fl[2][pos] = summary[3]
        fl[3][pos] = summary[4]
        fl[4][pos] = summary[5]
        fl[5][pos] = summary[6]
        fl[6][pos] = summary[7]

    def apply_to_dict(self, col_dict: dict[str, Any]) -> None:
        """Write modified or newly initialized band columns into ``col_dict`` in canonical band order."""
        n_obj = self._n_obj
        for b in self._bands:
            if b in self._floats:
                fl = self._floats[b]
                nd_data, nd_na = self._ndata[b]
                f_i = 0
                for m in BAND_FLUX_METRICS:
                    col = f"{b}_{m}"
                    if m == "flux_ndata":
                        col_dict[col] = pd.arrays.IntegerArray(nd_data, nd_na, copy=False)
                    else:
                        col_dict[col] = fl[f_i]
                        f_i += 1
            elif not self._has_prev_cols:
                for m in BAND_FLUX_METRICS:
                    col = f"{b}_{m}"
                    if col not in col_dict:
                        if m == "flux_ndata":
                            col_dict[col] = pd.arrays.IntegerArray(
                                np.zeros(n_obj, dtype=np.int64), np.ones(n_obj, dtype=np.bool_), copy=False
                            )
                        else:
                            col_dict[col] = np.full(n_obj, np.nan, dtype=np.float64)


def _extract_col_value(ser: pd.Series) -> Any:
    """Return bare NumPy array for NumPy-backed Series or ExtensionArray otherwise."""
    return ser.to_numpy(copy=False) if isinstance(ser.dtype, np.dtype) else ser.array


def _attach_detection_deltas(
    detections: pd.DataFrame, deltas: _DetDeltaBuffers | None = None
) -> pd.DataFrame:
    """Build an isolated copy of ``detections`` carrying all 11 uniform delta columns in one shot."""
    buf = _DetDeltaBuffers(len(detections)) if deltas is None else deltas
    data: dict[str, Any] = {col: _extract_col_value(detections[col]) for col in detections.columns}
    buf.apply_to_dict(data)
    return pd.DataFrame(data, index=detections.index, copy=True)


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
) -> _HistoryWindow | None:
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
    filt_entry = hist_cols.get("filter")
    if filt_entry is None:
        h_filt: NDArray[Any] = np.full(n_h, None, dtype=object)
    else:
        f_vals, _ = filt_entry
        h_filt = f_vals if oid_valid is None else f_vals[oid_valid]
    return _HistoryWindow(
        oids=h_oids,
        mjd=_coerce_hist_float_array(
            hist_cols.get("mjd"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.mjd"
        ),
        filt=h_filt,
        ra=_coerce_hist_float_array(
            hist_cols["ra"], n_rows=n_h, keep_mask=oid_valid, name="history.detections.ra"
        ),
        dec=_coerce_hist_float_array(
            hist_cols["dec"], n_rows=n_h, keep_mask=oid_valid, name="history.detections.dec"
        ),
        ra_err=_coerce_hist_float_array(
            hist_cols.get("ra_err"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.ra_err"
        ),
        dec_err=_coerce_hist_float_array(
            hist_cols.get("dec_err"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.dec_err"
        ),
        flux=_coerce_hist_float_array(
            hist_cols.get("flux"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.flux"
        ),
        fluxerr=_coerce_hist_float_array(
            hist_cols.get("fluxerr"), n_rows=n_h, keep_mask=oid_valid, name="history.detections.fluxerr"
        ),
    )


def _extract_optional_det_float(
    detections: pd.DataFrame,
    col: str,
    valid_mask: NDArray[np.bool_] | None,
    n_cur: int,
    fill_val: float = math.nan,
) -> NDArray[np.float64]:
    """Extract an optional ``float64`` column from ``detections`` or return a filled array."""
    if col not in detections.columns:
        return np.full(n_cur, fill_val, dtype=np.float64)
    ser = detections[col] if valid_mask is None else detections[col].iloc[valid_mask]
    return coerce_float64_array(ser, name=f"detections.{col}")


def _extract_current_detections(
    detections: pd.DataFrame,
    *,
    visit_mjd: float,
) -> _CurrentDetections | None:
    """Extract non-null current-visit detection arrays and positional row indices."""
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
    orig_pos = (
        np.arange(n_cur, dtype=np.int64)
        if valid_mask is None
        else np.flatnonzero(valid_mask).astype(np.int64, copy=False)
    )
    return _CurrentDetections(
        oids=cur_oids,
        mjd=_extract_optional_det_float(detections, "mjd", valid_mask, n_cur, fill_val=visit_mjd),
        ra=cur_ra,
        dec=cur_dec,
        ra_err=_extract_optional_det_float(detections, "ra_err", valid_mask, n_cur),
        dec_err=_extract_optional_det_float(detections, "dec_err", valid_mask, n_cur),
        flux=_extract_optional_det_float(detections, "flux", valid_mask, n_cur),
        fluxerr=_extract_optional_det_float(detections, "fluxerr", valid_mask, n_cur),
        orig_pos=orig_pos,
    )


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
    hist_win: _HistoryWindow | None, u_oids: NDArray[np.int64]
) -> _GroupedHistory:
    """Filter archived in-window detections to sorted ``u_oids`` and group stably per updated object."""
    if hist_win is None:
        return _GroupedHistory({}, None, None, None, None, None, None, None, None)
    h_u_idx = _map_oids_to_positions(hist_win.oids, u_oids)
    h_keep = np.flatnonzero(h_u_idx >= 0)
    if h_keep.size == 0:
        return _GroupedHistory({}, None, None, None, None, None, None, None, None)
    hk_u = h_u_idx[h_keep]
    h_ord = np.argsort(hk_u, kind="mergesort")
    h_sel = h_keep[h_ord]
    hu_vals, hu_starts, hu_counts = np.unique(hk_u[h_ord], return_index=True, return_counts=True)
    h_slices = {
        int(uid): (int(st), int(st + cnt))
        for uid, st, cnt in zip(hu_vals.tolist(), hu_starts.tolist(), hu_counts.tolist(), strict=True)
    }
    return _GroupedHistory(
        h_slices,
        hist_win.mjd[h_sel],
        hist_win.filt[h_sel],
        hist_win.ra[h_sel],
        hist_win.dec[h_sel],
        hist_win.ra_err[h_sel],
        hist_win.dec_err[h_sel],
        hist_win.flux[h_sel],
        hist_win.fluxerr[h_sel],
    )


def _find_expired_bands_by_u(
    history: SceneHistory,
    u_oids: NDArray[np.int64],
    strip_u_indices: list[int],
    strip_prev_cutoffs: list[float],
    *,
    min_mjd: float,
    visit_band: str,
    band_set: frozenset[str],
) -> dict[int, set[str]]:
    """Query the narrow expiry strip once to find aged-out other bands per Case C object."""
    expired: dict[int, set[str]] = {u_i: set() for u_i in strip_u_indices}
    if not strip_u_indices or history.n_detections == 0:
        return expired
    min_prev_cutoff = min(strip_prev_cutoffs)
    strip_cols = history.detection_column_arrays(
        ("local_object_id", "mjd", "filter"), min_mjd=min_prev_cutoff, max_mjd=min_mjd
    )
    oid_entry = strip_cols.get("local_object_id")
    if oid_entry is None:
        return expired
    raw_oids, oid_valid = oid_entry
    s_oids = _extract_history_oids(raw_oids, oid_valid)
    if s_oids is None:
        return expired
    n_s = s_oids.shape[0]
    s_mjd = _coerce_hist_float_array(
        strip_cols.get("mjd"), n_rows=n_s, keep_mask=oid_valid, name="history.detections.mjd"
    )
    filt_entry = strip_cols.get("filter")
    if filt_entry is None:
        return expired
    s_filt = filt_entry[0] if oid_valid is None else filt_entry[0][oid_valid]

    # strip_u_indices is sorted ascending so strip_oids is strictly ascending
    strip_oids = u_oids[np.asarray(strip_u_indices, dtype=np.int64)]
    pos_arr = _map_oids_to_positions(s_oids, strip_oids)
    strict_mask = (pos_arr >= 0) & (s_mjd < min_mjd)
    if not bool(strict_mask.any()):
        return expired
    for idx in np.flatnonzero(strict_mask).tolist():
        sp = int(pos_arr[idx])
        if float(s_mjd[idx]) < strip_prev_cutoffs[sp]:
            continue
        band_val = s_filt[idx]
        if band_val != visit_band and band_val in band_set:
            expired[strip_u_indices[sp]].add(str(band_val))
    return expired


def _compute_visit_band_summary(
    grouped: _GroupedHistory,
    h_bounds: tuple[int, int] | None,
    *,
    visit_band: str,
    c_flux: NDArray[np.float64],
    c_fluxerr: NDArray[np.float64],
    c_mjd: NDArray[np.float64],
) -> _BandSummary:
    """Compute the 8-metric summary for ``visit_band`` over archived in-window + current detections."""
    if h_bounds is not None and grouped.filt is not None:
        h0, h1 = h_bounds
        b_mask = grouped.filt[h0:h1] == visit_band
        if bool(b_mask.any()):
            assert grouped.flux is not None and grouped.fluxerr is not None and grouped.mjd is not None
            return _compute_band_summary(
                np.concatenate((grouped.flux[h0:h1][b_mask], c_flux)),
                np.concatenate((grouped.fluxerr[h0:h1][b_mask], c_fluxerr)),
                np.concatenate((grouped.mjd[h0:h1][b_mask], c_mjd)),
            )
    return _compute_band_summary(c_flux, c_fluxerr, c_mjd)


def _update_other_bands_case_c(
    band_state: _BandColumnsState,
    grouped: _GroupedHistory,
    h_bounds: tuple[int, int] | None,
    *,
    oid_val: int,
    m_pos: int,
    visit_obs_idx: int,
    visit_mjd: float,
    visit_band: str,
    bands: tuple[str, ...],
    candidate_bands: set[str] | None,
    row_has_prev: bool,
    band_update_rows: list[tuple[Any, ...]],
) -> None:
    """Recompute Case C other bands in ``bands`` order and emit ``band_updates`` on changes."""
    h_filt = None if (h_bounds is None or grouped.filt is None) else grouped.filt[h_bounds[0] : h_bounds[1]]
    for b in bands:
        if b == visit_band or (candidate_bands is not None and b not in candidate_bands):
            continue
        if h_filt is not None and h_bounds is not None:
            b_mask = h_filt == b
            if bool(b_mask.any()):
                h0, h1 = h_bounds
                assert grouped.flux is not None and grouped.fluxerr is not None and grouped.mjd is not None
                new_sum = _compute_band_summary(
                    grouped.flux[h0:h1][b_mask],
                    grouped.fluxerr[h0:h1][b_mask],
                    grouped.mjd[h0:h1][b_mask],
                )
            else:
                new_sum = _EMPTY_BAND_SUMMARY
        else:
            new_sum = _EMPTY_BAND_SUMMARY
        if row_has_prev:
            old_sum = band_state.read_band(b, m_pos)
            if _band_summary_changed(old_sum, new_sum):
                band_state.write_band(b, m_pos, new_sum)
                band_update_rows.append((oid_val, visit_obs_idx, visit_mjd, b, *new_sum))
        else:
            band_state.write_band(b, m_pos, new_sum)


def _build_band_updates_frame(rows: list[tuple[Any, ...]]) -> pd.DataFrame:
    """Construct a typed ``band_updates`` DataFrame from accumulated per-band aging tuples."""
    cols = list(zip(*rows, strict=True))
    return pd.DataFrame(
        {
            "local_object_id": np.asarray(cols[0], dtype=np.int64),
            "obs_idx": pd.array(cols[1], dtype=pd.Int64Dtype()),
            "mjd": np.asarray(cols[2], dtype=np.float64),
            "filter": pd.array(cols[3], dtype=pd.StringDtype()),
            "flux_mean": np.asarray(cols[4], dtype=np.float64),
            "flux_mean_err": np.asarray(cols[5], dtype=np.float64),
            "flux_ndata": pd.array(cols[6], dtype=pd.Int64Dtype()),
            "flux_sigma": np.asarray(cols[7], dtype=np.float64),
            "flux_min": np.asarray(cols[8], dtype=np.float64),
            "flux_max": np.asarray(cols[9], dtype=np.float64),
            "flux_max_slope": np.asarray(cols[10], dtype=np.float64),
            "flux_err_mean": np.asarray(cols[11], dtype=np.float64),
        }
    )


def _collect_expired_bands(
    history: SceneHistory,
    u_oids: NDArray[np.int64],
    u_pos: NDArray[np.int64],
    prev_n_det_all: NDArray[np.int64],
    band_state: _BandColumnsState,
    hist_summary: Mapping[int, tuple[int, float, float]],
    grouped: _GroupedHistory,
    *,
    history_window: float,
    visit_mjd: float,
    min_mjd: float,
    visit_band: str,
    band_set: frozenset[str],
) -> dict[int, set[str]]:
    """Collect Case C strip candidates and query expired other bands once for the visit."""
    strip_u: list[int] = []
    strip_cutoffs: list[float] = []
    for u_i in range(u_oids.size):
        m_pos, oid_val = int(u_pos[u_i]), int(u_oids[u_i])
        prev = hist_summary.get(oid_val)
        if prev is None or not band_state.row_has_prev_bands(m_pos):
            continue
        if math.isfinite(prev[2]) and prev[2] <= visit_mjd:
            hb = grouped.slices.get(u_i)
            h_cnt = 0 if hb is None else (hb[1] - hb[0])
            if h_cnt < int(prev_n_det_all[m_pos]):
                strip_u.append(u_i)
                strip_cutoffs.append(prev[2] - history_window)
    return _find_expired_bands_by_u(
        history,
        u_oids,
        strip_u,
        strip_cutoffs,
        min_mjd=min_mjd,
        visit_band=visit_band,
        band_set=band_set,
    )


class _UpdateContext(NamedTuple):
    """Per-visit sorted current detection arrays and writable output buffers for ``ObjectUpdate``."""

    cur: _CurrentDetections
    grouped: _GroupedHistory
    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]
    n_det: NDArray[np.int64]
    first_mjd: NDArray[np.float64]
    last_mjd: NDArray[np.float64]
    band_state: _BandColumnsState
    deltas: _DetDeltaBuffers
    band_update_rows: list[tuple[Any, ...]]
    visit_obs_idx: int
    visit_mjd: float
    visit_band: str
    bands: tuple[str, ...]


def _update_single_object(
    ctx: _UpdateContext,
    m_pos: int,
    oid_val: int,
    c0: int,
    c1: int,
    *,
    c_first: float,
    c_last: float,
    h_bounds: tuple[int, int] | None,
    prev: tuple[int, float, float] | None,
    prev_n_det: int,
    candidate_bands: set[str] | None,
) -> None:
    """Update position, MJD bounds, band summaries, and deltas for one detected object."""
    cur, grouped = ctx.cur, ctx.grouped
    c_ra, c_dec, c_re, c_de = cur.ra[c0:c1], cur.dec[c0:c1], cur.ra_err[c0:c1], cur.dec_err[c0:c1]
    h_cnt = 0 if h_bounds is None else (h_bounds[1] - h_bounds[0])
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
    n_det_new = int(ra_all.size)
    ctx.ra[m_pos], ctx.dec[m_pos] = ra_o, dec_o
    ctx.ra_err[m_pos], ctx.dec_err[m_pos] = re_o, de_o
    ctx.n_det[m_pos] = n_det_new
    ctx.first_mjd[m_pos], ctx.last_mjd[m_pos] = (
        (c_first, c_last) if prev is None else _merge_mjd_bounds(prev[1], prev[2], c_first, c_last)
    )

    visit_summary = _compute_visit_band_summary(
        grouped,
        h_bounds,
        visit_band=ctx.visit_band,
        c_flux=cur.flux[c0:c1],
        c_fluxerr=cur.fluxerr[c0:c1],
        c_mjd=cur.mjd[c0:c1],
    )
    ctx.band_state.write_band(ctx.visit_band, m_pos, visit_summary)
    ctx.deltas.write_rows(cur.orig_pos[c0:c1], re_o, de_o, n_det_new, visit_summary)

    if prev is None:
        for b in ctx.bands:
            if b != ctx.visit_band:
                ctx.band_state.write_band(b, m_pos, _EMPTY_BAND_SUMMARY)
        return

    row_has_prev = ctx.band_state.row_has_prev_bands(m_pos)
    if row_has_prev and h_cnt == prev_n_det and math.isfinite(prev[2]) and prev[2] <= ctx.visit_mjd:
        return

    _update_other_bands_case_c(
        ctx.band_state,
        grouped,
        h_bounds,
        oid_val=oid_val,
        m_pos=m_pos,
        visit_obs_idx=ctx.visit_obs_idx,
        visit_mjd=ctx.visit_mjd,
        visit_band=ctx.visit_band,
        bands=ctx.bands,
        candidate_bands=candidate_bands,
        row_has_prev=row_has_prev,
        band_update_rows=ctx.band_update_rows,
    )


def _sort_current_detections(cur_data: _CurrentDetections, order: NDArray[np.intp]) -> _CurrentDetections:
    """Reorder all current-visit detection arrays by ``order``."""
    return _CurrentDetections(
        cur_data.oids[order],
        cur_data.mjd[order],
        cur_data.ra[order],
        cur_data.dec[order],
        cur_data.ra_err[order],
        cur_data.dec_err[order],
        cur_data.flux[order],
        cur_data.fluxerr[order],
        cur_data.orig_pos[order],
    )


def _build_updated_objects_frame(obj_df: pd.DataFrame, ctx: _UpdateContext) -> pd.DataFrame:
    """Assemble the updated ``objects`` DataFrame in one shot with ``CoW=0``/``1`` isolation."""
    col_dict: dict[str, Any] = {col: _extract_col_value(obj_df[col]) for col in obj_df.columns}
    col_dict["ra"] = ctx.ra
    col_dict["dec"] = ctx.dec
    col_dict["ra_err"] = ctx.ra_err
    col_dict["dec_err"] = ctx.dec_err
    col_dict["n_detections"] = ctx.n_det
    col_dict["first_mjd"] = ctx.first_mjd
    col_dict["last_mjd"] = ctx.last_mjd
    ctx.band_state.apply_to_dict(col_dict)
    return pd.DataFrame(col_dict, index=obj_df.index, copy=True)


def _update_objects_and_deltas(
    obj_df: pd.DataFrame,
    oids_sorted: NDArray[np.int64],
    obj_order: NDArray[np.int64] | None,
    *,
    cur_data: _CurrentDetections,
    n_det_rows: int,
    history: SceneHistory,
    history_window: float,
    visit_mjd: float,
    visit_obs_idx: int,
    visit_band: str,
    bands: tuple[str, ...],
    band_set: frozenset[str],
    obj_band_cols: tuple[str, ...],
    n_det_arr: NDArray[np.int64],
    first_arr: NDArray[np.float64],
    last_arr: NDArray[np.float64],
) -> tuple[pd.DataFrame, _DetDeltaBuffers, list[tuple[Any, ...]]] | None:
    """Update detected catalog objects, detection deltas, and sparse ``band_updates`` rows."""
    c_order = np.argsort(cur_data.oids, kind="mergesort")
    uniq_oids, c_starts, c_counts = np.unique(cur_data.oids[c_order], return_index=True, return_counts=True)
    sorted_pos = _map_oids_to_positions(uniq_oids, oids_sorted)
    matched_u = np.flatnonzero(sorted_pos >= 0)
    if matched_u.size == 0:
        return None

    sorted_cur = _sort_current_detections(cur_data, c_order)
    ra_arr, dec_arr, ra_err_arr, dec_err_arr = _copy_object_coord_arrays(obj_df)
    prev_n_det_all = n_det_arr.copy()
    band_state = _BandColumnsState(obj_df, bands, obj_band_cols)
    deltas = _DetDeltaBuffers(n_det_rows)

    u_oids = uniq_oids[matched_u]
    u_pos = sorted_pos[matched_u] if obj_order is None else obj_order[sorted_pos[matched_u]]
    u_c_starts, u_c_counts = c_starts[matched_u], c_counts[matched_u]
    cur_first_all = np.minimum.reduceat(sorted_cur.mjd, c_starts)[matched_u]
    cur_last_all = np.maximum.reduceat(sorted_cur.mjd, c_starts)[matched_u]

    min_mjd = visit_mjd - history_window
    hist_summary = history.detection_object_summary() if history.n_detections > 0 else {}
    hist_win = _fetch_history_window(history, min_mjd=min_mjd, visit_mjd=visit_mjd)
    grouped = _group_history_by_updated_oids(hist_win, u_oids)
    expired_by_u = _collect_expired_bands(
        history,
        u_oids,
        u_pos,
        prev_n_det_all,
        band_state,
        hist_summary,
        grouped,
        history_window=history_window,
        visit_mjd=visit_mjd,
        min_mjd=min_mjd,
        visit_band=visit_band,
        band_set=band_set,
    )

    band_update_rows: list[tuple[Any, ...]] = []
    ctx = _UpdateContext(
        sorted_cur,
        grouped,
        ra_arr,
        dec_arr,
        ra_err_arr,
        dec_err_arr,
        n_det_arr,
        first_arr,
        last_arr,
        band_state,
        deltas,
        band_update_rows,
        visit_obs_idx,
        visit_mjd,
        visit_band,
        bands,
    )
    for u_i in range(u_oids.size):
        m_pos, oid_val, c0 = int(u_pos[u_i]), int(u_oids[u_i]), int(u_c_starts[u_i])
        _update_single_object(
            ctx,
            m_pos,
            oid_val,
            c0,
            c0 + int(u_c_counts[u_i]),
            c_first=float(cur_first_all[u_i]),
            c_last=float(cur_last_all[u_i]),
            h_bounds=grouped.slices.get(u_i),
            prev=hist_summary.get(oid_val),
            prev_n_det=int(prev_n_det_all[m_pos]),
            candidate_bands=expired_by_u.get(u_i),
        )

    return _build_updated_objects_frame(obj_df, ctx), deltas, band_update_rows


class ObjectUpdate(ObjectUpdateStage):
    """LSST per-visit object-update stage computing the full ``DIAObject`` record.

    Recomputes ``(ra, dec)`` [deg], :math:`\\chi^2`-inflated ``(ra_err, dec_err)`` [arcsec],
    in-window ``n_detections``, all-time ``(first_mjd, last_mjd)`` [d], and 8 per-band
    difference-PSF-flux summary metrics (``flux_mean`` [nJy], ``flux_mean_err`` [nJy],
    ``flux_ndata``, ``flux_sigma`` [nJy], ``flux_min`` [nJy], ``flux_max`` [nJy],
    ``flux_max_slope`` [nJy/d], ``flux_err_mean`` [nJy]) for every object detected in the
    current visit over the trailing inclusive ``[visit.mjd - history_window, visit.mjd]``
    window. Also attaches 11 compact object-state delta columns onto ``detections`` and
    emits sparse ``band_updates`` nested rows whenever window aging modifies summaries in
    bands other than the current visit's filter. Objects undetected in the current visit
    are left untouched.

    Parameters
    ----------
    history_window : float, default 360.0
        Trailing sliding window duration in days [d] (finite ``>= 0.0`` or ``+inf`` for
        unbounded history). Detections older than ``visit.mjd - history_window`` age out
        of positions, counts, and per-band flux summaries, while ``first_mjd`` retains the
        earliest detection epoch ever recorded.
    bands : sequence of str, default ('u', 'g', 'r', 'i', 'z', 'y')
        Ordered, non-empty sequence of unique filter names whose ``{band}_flux_*``
        columns are maintained on ``objects``.

    Raises
    ------
    ValueError
        If ``history_window`` is boolean, non-numeric, ``NaN``, ``-inf``, or negative, or
        if ``bands`` is empty, not a sequence of non-empty strings, or contains duplicates.

    Notes
    -----
    Position aggregation mirrors LSST ``MeanDiaPosition`` missing-error semantics; per-band
    flux summaries mirror LSST's five enabled difference-PSF-flux ``diaCalculationPlugins``
    (``WeightedMeanDiaPsfFlux``, ``SigmaDiaPsfFlux``, ``MinMaxDiaPsfFlux``,
    ``MaxSlopeDiaPsfFlux``, and ``ErrMeanDiaPsfFlux``). Bands with zero remaining
    in-window detections are deterministically blanked to ``flux_ndata = 0`` and ``NaN``
    for the 7 floating-point summaries. Full per-alert ``DIAObject`` snapshots can be
    reconstructed post-hoc via :func:`~emulynx.surveys.lsst.expand_object_state`.
    """

    reads: tuple[str, ...] = ("detections", "objects", "history")
    writes: tuple[str | ProductSpec, ...] = ("detections", "objects")
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("local_object_id", "ra", "dec"),
        "objects": ("local_object_id",),
    }

    def __init__(
        self,
        history_window: float = 360.0,
        bands: Sequence[str] = LSST_BANDS,
    ) -> None:
        self._history_window: float = _validate_history_window(history_window)
        self._bands: tuple[str, ...] = _normalize_bands(bands)
        self._band_set: frozenset[str] = frozenset(self._bands)
        self._obj_band_col_names: tuple[str, ...] = tuple(
            f"{b}_{m}" for b in self._bands for m in BAND_FLUX_METRICS
        )
        self.columns: tuple[ColumnSpec, ...] = (
            *_band_object_col_specs(self._bands),
            *_detection_delta_col_specs(),
            ColumnSpec("band_updates", "nested", subcolumns=BAND_UPDATES_SUBCOLUMNS),
        )

    @property
    def history_window(self) -> float:
        """Return the trailing history window duration in days [d] (``+inf`` if unbounded)."""
        return self._history_window

    @property
    def bands(self) -> tuple[str, ...]:
        """Return the ordered tuple of supported filter band names."""
        return self._bands

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate that all ``ObsTable`` filters are contained in :attr:`bands`.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Unused by this stage.
        output_path : pathlib.Path, optional
            Unused by this stage.
        group_cols : mapping of str to str, optional
            Unused by this stage.
        class_labels : sequence of str, optional
            Unused by this stage.

        Raises
        ------
        CompatibilityError
            If ``survey_info.obstable`` contains any filter outside :attr:`bands`.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        obstable = survey_info.obstable
        if len(obstable) == 0 or "filter" not in obstable:
            return
        unsupported = sorted(str(f) for f in obstable.filters if str(f) not in self._band_set)
        if unsupported:
            raise CompatibilityError(
                f"ObjectUpdate does not support ObsTable filter(s) {unsupported}; "
                f"configured bands are {self._bands}."
            )

    def run(self, work: Workspace) -> None:
        """Recompute updated objects' positions, per-band summaries, deltas, and ``band_updates``.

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
            If ``visit.mjd`` is non-finite, ``visit.filter`` is outside :attr:`bands`,
            required columns are missing, coordinates or numeric columns are invalid, or
            ``objects["local_object_id"]`` contains duplicates.
        """
        visit_mjd, visit_obs_idx = _require_visit_mjd(work, stage_name="ObjectUpdate")
        assert work.visit is not None
        visit_band = str(work.visit.filter)
        if visit_band not in self._band_set:
            raise ValueError(
                f"ObjectUpdate received visit filter {visit_band!r} outside configured bands {self._bands}."
            )

        objects = _require_optional_frame(work, "objects")
        detections = _require_optional_frame(work, "detections")
        if detections is None or len(detections) == 0:
            work["objects"] = objects
            work["detections"] = detections
            return
        if objects is None or len(objects) == 0:
            work["objects"] = objects
            work["detections"] = _attach_detection_deltas(detections)
            return

        oids_sorted, obj_order = _sorted_unique_object_ids(
            objects, caller="ObjectUpdate", required_cols=("local_object_id",)
        )
        cur_data = _extract_current_detections(detections, visit_mjd=visit_mjd)
        if cur_data is None:
            work["objects"] = objects
            work["detections"] = _attach_detection_deltas(detections)
            return

        obj_df, _, n_det_arr, first_arr, last_arr = _prepare_object_update_arrays(objects)
        history: SceneHistory = work["history"]
        result = _update_objects_and_deltas(
            obj_df,
            oids_sorted,
            obj_order,
            cur_data=cur_data,
            n_det_rows=len(detections),
            history=history,
            history_window=self._history_window,
            visit_mjd=visit_mjd,
            visit_obs_idx=visit_obs_idx,
            visit_band=visit_band,
            bands=self._bands,
            band_set=self._band_set,
            obj_band_cols=self._obj_band_col_names,
            n_det_arr=n_det_arr,
            first_arr=first_arr,
            last_arr=last_arr,
        )
        if result is None:
            work["objects"] = objects
            work["detections"] = _attach_detection_deltas(detections)
            return

        out_objects, deltas, band_update_rows = result
        if band_update_rows:
            work.add_nested_rows("band_updates", _build_band_updates_frame(band_update_rows))
        work["detections"] = _attach_detection_deltas(detections, deltas)
        work["objects"] = out_objects
