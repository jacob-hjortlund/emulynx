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

from ..._validation import _not_in_sorted_int64, _sorted_run_spans, coerce_float64_array, series_to_int64
from ...batch import BatchContext, BatchWorkspace
from ...exceptions import CompatibilityError
from ...hats_io import (
    _canonicalize_1d_sky_coords,
    _canonicalize_validated_arrays,
    _sky_to_unit_vectors_canon,
)
from ...sampler import _ARCSEC_PER_RAD, _sky_to_tangent_validated, _tangent_to_sky_validated
from ...stages import ObjectUpdateStage, _merge_mjd_bounds, _prepare_object_update_arrays
from ...workspace import (
    ColumnSpec,
    ProductSpec,
    SceneHistory,
    Workspace,
    _extract_nonnull_int64,
    _replace_frame_columns,
)
from ._common import (
    _extract_history_oids,
    _fallback_non_chronological_scenes,
    _history_array_to_float64,
    _map_oids_to_positions,
    _require_optional_frame,
    _require_visit_mjd,
    _screen_single_object_batch,
    _sorted_unique_object_ids,
    _validate_history_window,
)
from .summaries import (
    _BAND_FLOAT_INDICES,
    _BAND_NDATA_INDEX,
    _EMPTY_BAND_SUMMARY,
    BAND_FLUX_FLOAT_METRICS,
    BAND_FLUX_METRICS,
    BAND_UPDATES_SUBCOLUMNS,
    LSST_BANDS,
    _band_object_col_specs,
    _band_summary_changed,
    _BandSummary,
    _compute_band_summaries_bucketed,
    _compute_band_summary,
    _detection_delta_col_specs,
    _iter_length_buckets,
    _LengthBucket,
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
_BAND_UPDATE_KEYS: tuple[str, ...] = ("local_object_id", *(name for name, _ in BAND_UPDATES_SUBCOLUMNS))

_EMPTY_F64: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_OBJ: NDArray[Any] = np.empty(0, dtype=object)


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
    mjd: NDArray[np.float64]
    filt: NDArray[Any]
    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]
    flux: NDArray[np.float64]
    fluxerr: NDArray[np.float64]


_EMPTY_GROUPED = _GroupedHistory(
    {}, _EMPTY_F64, _EMPTY_OBJ, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64
)


def _assign_band_metric_cols(
    target: dict[str, Any],
    prefix: str,
    floats: tuple[NDArray[np.float64], ...],
    ndata: NDArray[np.int64],
    ndata_na: NDArray[np.bool_],
) -> None:
    """Populate 8 prefixed band-flux metric columns in canonical ``BAND_FLUX_METRICS`` order."""
    f_i = 0
    for m in BAND_FLUX_METRICS:
        col = f"{prefix}_{m}"
        if m == "flux_ndata":
            target[col] = pd.arrays.IntegerArray(ndata, ndata_na, copy=False)
        else:
            target[col] = floats[f_i]
            f_i += 1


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
        self.band_floats = tuple(np.full(n_det, np.nan, dtype=np.float64) for _ in _BAND_FLOAT_INDICES)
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
        self.band_ndata[det_rows] = summary[_BAND_NDATA_INDEX]
        self.band_ndata_na[det_rows] = False
        for f_i, s_i in enumerate(_BAND_FLOAT_INDICES):
            self.band_floats[f_i][det_rows] = summary[s_i]

    def apply_to_dict(self, data: dict[str, Any]) -> None:
        """Insert all 11 typed detection delta arrays into ``data``."""
        data["obj_ra_err"] = self.obj_ra_err
        data["obj_dec_err"] = self.obj_dec_err
        data["obj_n_detections"] = pd.arrays.IntegerArray(self.obj_n_det, self.obj_n_det_na, copy=False)
        _assign_band_metric_cols(data, "band", self.band_floats, self.band_ndata, self.band_ndata_na)


class _BandColumnsState:
    """Lazy per-band writable buffer manager for top-level ``{band}_flux_*`` object columns."""

    __slots__ = ("_obj_df", "_bands", "_n_obj", "_row_has_na", "_floats", "_ndata")

    def __init__(self, obj_df: pd.DataFrame, bands: tuple[str, ...], obj_band_cols: tuple[str, ...]) -> None:
        self._obj_df = obj_df
        self._bands = bands
        self._n_obj = len(obj_df)
        self._row_has_na: NDArray[np.bool_] | None = None
        if all(c in obj_df.columns for c in obj_band_cols):
            any_na = np.zeros(self._n_obj, dtype=np.bool_)
            for b in bands:
                any_na |= obj_df[f"{b}_flux_ndata"].isna().to_numpy(dtype=np.bool_)
            self._row_has_na = any_na
        self._floats: dict[str, tuple[NDArray[np.float64], ...]] = {}
        self._ndata: dict[str, tuple[NDArray[np.int64], NDArray[np.bool_]]] = {}

    def row_has_prev_bands(self, pos: int) -> bool:
        """Return True if row ``pos`` has initialized non-null prior per-band columns."""
        return self._row_has_na is not None and not bool(self._row_has_na[pos])

    def read_band(self, band: str, pos: int) -> _BandSummary:
        """Read the initialized 8-tuple band summary at row ``pos`` without copying unmodified columns."""
        if band in self._floats:
            fl = self._floats[band]
            ndata = int(self._ndata[band][0][pos])
            vals = [float(arr[pos]) for arr in fl]
        else:
            obj_df = self._obj_df
            ndata = int(obj_df[f"{band}_flux_ndata"].iat[pos])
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
        self._floats[band] = tuple(
            np.array(coerce_float64_array(obj_df[col], name=f"objects.{col}"), copy=True)
            if (col := f"{band}_{m}") in obj_df.columns
            else np.full(n_obj, np.nan, dtype=np.float64)
            for m in BAND_FLUX_FLOAT_METRICS
        )
        nd_col = f"{band}_flux_ndata"
        if nd_col in obj_df.columns:
            ser = obj_df[nd_col]
            data = ser.to_numpy(dtype=np.int64, na_value=0, copy=True)
            na_mask = ser.isna().to_numpy(dtype=np.bool_, copy=True)
        else:
            data = np.zeros(n_obj, dtype=np.int64)
            na_mask = np.ones(n_obj, dtype=np.bool_)
        self._ndata[band] = (data, na_mask)

    def write_band(self, band: str, pos: int, summary: _BandSummary) -> None:
        """Write an 8-tuple band summary at row ``pos`` for ``band``."""
        self._ensure_writable(band)
        fl = self._floats[band]
        nd_data, nd_na = self._ndata[band]
        nd_data[pos] = summary[_BAND_NDATA_INDEX]
        nd_na[pos] = False
        for f_i, s_i in enumerate(_BAND_FLOAT_INDICES):
            fl[f_i][pos] = summary[s_i]

    def modified_columns(self) -> dict[str, Any]:
        """Return modified band column arrays in canonical band/metric order."""
        out: dict[str, Any] = {}
        for b in self._bands:
            if b not in self._floats:
                continue
            nd_data, nd_na = self._ndata[b]
            _assign_band_metric_cols(out, b, self._floats[b], nd_data, nd_na)
        return out


def _attach_detection_deltas(
    detections: pd.DataFrame, deltas: _DetDeltaBuffers | None = None
) -> pd.DataFrame:
    """Build an isolated copy of ``detections`` carrying all 11 uniform delta columns in one shot."""
    buf = _DetDeltaBuffers(len(detections)) if deltas is None else deltas
    repl: dict[str, Any] = {}
    buf.apply_to_dict(repl)
    return _replace_frame_columns(detections, repl)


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
    f_vals = hist_cols["filter"][0]
    return _HistoryWindow(
        oids=h_oids,
        mjd=_coerce_hist_float_array(
            hist_cols["mjd"], n_rows=n_h, keep_mask=oid_valid, name="history.detections.mjd"
        ),
        filt=f_vals if oid_valid is None else f_vals[oid_valid],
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
        return _EMPTY_GROUPED
    h_u_idx = _map_oids_to_positions(hist_win.oids, u_oids)
    h_keep = np.flatnonzero(h_u_idx >= 0)
    if h_keep.size == 0:
        return _EMPTY_GROUPED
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
) -> dict[int, set[str]]:
    """Query the narrow expiry strip once to find aged-out other bands per chronological Case C object."""
    expired: dict[int, set[str]] = {u_i: set() for u_i in strip_u_indices}
    if not strip_u_indices:
        return expired
    strip_cols = history.detection_column_arrays(
        ("local_object_id", "mjd", "filter"), min_mjd=min(strip_prev_cutoffs), max_mjd=min_mjd
    )
    raw_oids, oid_valid = strip_cols["local_object_id"]
    s_oids = _extract_history_oids(raw_oids, oid_valid)
    if s_oids is None:
        return expired
    s_mjd = _coerce_hist_float_array(
        strip_cols["mjd"], n_rows=s_oids.shape[0], keep_mask=oid_valid, name="history.detections.mjd"
    )
    s_filt = strip_cols["filter"][0]
    if oid_valid is not None:
        s_filt = s_filt[oid_valid]

    strip_oids = u_oids[np.asarray(strip_u_indices, dtype=np.int64)]
    pos_arr = _map_oids_to_positions(s_oids, strip_oids)
    for idx in np.flatnonzero((pos_arr >= 0) & (s_mjd < min_mjd)).tolist():
        sp = int(pos_arr[idx])
        if float(s_mjd[idx]) < strip_prev_cutoffs[sp]:
            continue
        band_val = s_filt[idx]
        if band_val != visit_band:
            expired[strip_u_indices[sp]].add(str(band_val))
    return expired


def _plan_other_band_updates(
    history: SceneHistory,
    u_oids: NDArray[np.int64],
    u_pos: NDArray[np.int64],
    n_det_arr: NDArray[np.int64],
    band_state: _BandColumnsState,
    hist_summary: Mapping[int, tuple[int, float, float]],
    grouped: _GroupedHistory,
    *,
    history_window: float,
    visit_mjd: float,
    min_mjd: float,
    visit_band: str,
) -> list[tuple[bool, set[str] | None]]:
    """Classify each updated object once into skip, narrow-strip, or full-band update mode."""
    # Each entry is (row_has_prev, candidate_bands): empty set = skip, non-empty = strip subset, None = all.
    hist_monotonic = history._det_mjd_sorted
    strip_u: list[int] = []
    strip_cutoffs: list[float] = []
    plans: list[tuple[bool, set[str] | None]] = []
    for u_i in range(u_oids.size):
        m_pos, oid_val = int(u_pos[u_i]), int(u_oids[u_i])
        prev = hist_summary.get(oid_val)
        row_has_prev = band_state.row_has_prev_bands(m_pos)
        if prev is not None and row_has_prev and hist_monotonic and prev[2] <= visit_mjd:
            hb = grouped.slices.get(u_i)
            h_cnt = 0 if hb is None else (hb[1] - hb[0])
            if h_cnt == int(n_det_arr[m_pos]):
                plans.append((True, set()))
                continue
            strip_u.append(u_i)
            strip_cutoffs.append(prev[2] - history_window)
        plans.append((row_has_prev, None))

    expired_by_u = _find_expired_bands_by_u(
        history, u_oids, strip_u, strip_cutoffs, min_mjd=min_mjd, visit_band=visit_band
    )
    for u_i, exp_bands in expired_by_u.items():
        plans[u_i] = (True, exp_bands)
    return plans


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
    if h_bounds is not None:
        h0, h1 = h_bounds
        b_mask = grouped.filt[h0:h1] == visit_band
        if bool(b_mask.any()):
            return _compute_band_summary(
                np.concatenate((grouped.flux[h0:h1][b_mask], c_flux)),
                np.concatenate((grouped.fluxerr[h0:h1][b_mask], c_fluxerr)),
                np.concatenate((grouped.mjd[h0:h1][b_mask], c_mjd)),
            )
    return _compute_band_summary(c_flux, c_fluxerr, c_mjd)


def _update_other_bands_case_c(
    ctx: _UpdateContext,
    h_bounds: tuple[int, int] | None,
    *,
    oid_val: int,
    m_pos: int,
    candidate_bands: set[str] | None,
    row_has_prev: bool,
) -> None:
    """Recompute Case C other bands in ``ctx.bands`` order and emit ``band_updates`` on changes."""
    if candidate_bands is not None and not candidate_bands:
        return
    for b in ctx.bands:
        if b == ctx.visit_band or (candidate_bands is not None and b not in candidate_bands):
            continue
        if h_bounds is None:
            new_sum = _EMPTY_BAND_SUMMARY
        else:
            h0, h1 = h_bounds
            b_mask = ctx.grouped.filt[h0:h1] == b
            new_sum = _compute_band_summary(
                ctx.grouped.flux[h0:h1][b_mask],
                ctx.grouped.fluxerr[h0:h1][b_mask],
                ctx.grouped.mjd[h0:h1][b_mask],
            )
        if row_has_prev:
            old_sum = ctx.band_state.read_band(b, m_pos)
            if _band_summary_changed(old_sum, new_sum):
                ctx.band_state.write_band(b, m_pos, new_sum)
                ctx.band_update_rows.append(
                    dict(
                        zip(
                            _BAND_UPDATE_KEYS,
                            (oid_val, ctx.visit_obs_idx, ctx.visit_mjd, b, *new_sum),
                            strict=True,
                        )
                    )
                )
        else:
            ctx.band_state.write_band(b, m_pos, new_sum)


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
    band_update_rows: list[dict[str, Any]]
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
    row_has_prev: bool,
    candidate_bands: set[str] | None,
) -> None:
    """Update position, MJD bounds, band summaries, and deltas for one detected object."""
    cur, grouped = ctx.cur, ctx.grouped
    c_ra, c_dec, c_re, c_de = cur.ra[c0:c1], cur.dec[c0:c1], cur.ra_err[c0:c1], cur.dec_err[c0:c1]
    if h_bounds is not None:
        h0, h1 = h_bounds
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

    _update_other_bands_case_c(
        ctx,
        h_bounds,
        oid_val=oid_val,
        m_pos=m_pos,
        candidate_bands=candidate_bands,
        row_has_prev=row_has_prev,
    )


def _build_updated_objects_frame(obj_df: pd.DataFrame, ctx: _UpdateContext) -> pd.DataFrame:
    """Assemble the updated ``objects`` DataFrame in one shot with ``CoW=0``/``1`` isolation."""
    replacements: dict[str, Any] = {
        "ra": ctx.ra,
        "dec": ctx.dec,
        "ra_err": ctx.ra_err,
        "dec_err": ctx.dec_err,
        "n_detections": ctx.n_det,
        "first_mjd": ctx.first_mjd,
        "last_mjd": ctx.last_mjd,
        **ctx.band_state.modified_columns(),
    }
    return _replace_frame_columns(obj_df, replacements)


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
    obj_band_cols: tuple[str, ...],
    n_det_arr: NDArray[np.int64],
    first_arr: NDArray[np.float64],
    last_arr: NDArray[np.float64],
) -> tuple[pd.DataFrame, _DetDeltaBuffers, list[dict[str, Any]]] | None:
    """Update detected catalog objects, detection deltas, and sparse ``band_updates`` rows."""
    c_order = np.argsort(cur_data.oids, kind="mergesort")
    uniq_oids, c_starts, c_counts = np.unique(cur_data.oids[c_order], return_index=True, return_counts=True)
    sorted_pos = _map_oids_to_positions(uniq_oids, oids_sorted)
    matched_u = np.flatnonzero(sorted_pos >= 0)
    if matched_u.size == 0:
        return None

    sorted_cur = _CurrentDetections._make(arr[c_order] for arr in cur_data)
    ra_arr, dec_arr, ra_err_arr, dec_err_arr = _copy_object_coord_arrays(obj_df)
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
    plans = _plan_other_band_updates(
        history,
        u_oids,
        u_pos,
        n_det_arr,
        band_state,
        hist_summary,
        grouped,
        history_window=history_window,
        visit_mjd=visit_mjd,
        min_mjd=min_mjd,
        visit_band=visit_band,
    )

    band_update_rows: list[dict[str, Any]] = []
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
        row_has_prev, candidate_bands = plans[u_i]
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
            row_has_prev=row_has_prev,
            candidate_bands=candidate_bands,
        )

    return _build_updated_objects_frame(obj_df, ctx), deltas, band_update_rows


def _compute_bucket_rotation_rows(
    bkt: _LengthBucket,
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uz: NDArray[np.float64],
    ra_first: NDArray[np.float64],
    dec_first: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
]:
    """Compute per-prefix unweighted spherical means and exact 3x3 rotating-frame East/North rows."""
    n_rows, width = bkt.g_idx.shape[0], bkt.width
    mat_ux = np.zeros((n_rows, width), dtype=np.float64)
    mat_uy = np.zeros((n_rows, width), dtype=np.float64)
    mat_uz = np.zeros((n_rows, width), dtype=np.float64)
    mat_ux[bkt.rows, bkt.cols] = ux[bkt.flat_idx]
    mat_uy[bkt.rows, bkt.cols] = uy[bkt.flat_idx]
    mat_uz[bkt.rows, bkt.cols] = uz[bkt.flat_idx]

    sx = np.cumsum(mat_ux, axis=1)
    sy = np.cumsum(mat_uy, axis=1)
    sz = np.cumsum(mat_uz, axis=1)
    norm = np.hypot(np.hypot(sx, sy), sz)
    safe_norm = np.where((norm > 0.0) & bkt.valid_mask, norm, 1.0)
    nx, ny, nz = sx / safe_norm, sy / safe_norm, sz / safe_norm
    dec0_k = np.clip(np.degrees(np.arctan2(nz, np.hypot(nx, ny))), -90.0, 90.0)
    ra0_k = np.mod(np.degrees(np.arctan2(ny, nx)), 360.0)
    ra0_k = np.where((ra0_k == 360.0) | (ra0_k == 0.0), 0.0, ra0_k)

    da_deg = ra0_k - ra_first[:, None]
    da_deg = da_deg - 360.0 * np.round(da_deg / 360.0)
    da = np.deg2rad(da_deg)
    d0 = np.deg2rad(dec_first[:, None])
    dk = np.deg2rad(dec0_k)

    sin_da, cos_da = np.sin(da), np.cos(da)
    sin_half_da2 = np.sin(0.5 * da) ** 2
    sin_d0, cos_d0 = np.sin(d0), np.cos(d0)
    sin_dk = np.sin(dk)

    qx = (cos_da, sin_d0 * sin_da, -cos_d0 * sin_da)
    qy = (
        -sin_dk * sin_da,
        np.cos(dk - d0) - 2.0 * sin_d0 * sin_dk * sin_half_da2,
        np.sin(d0 - dk) + 2.0 * cos_d0 * sin_dk * sin_half_da2,
    )
    return ra0_k, dec0_k, qx, qy


def _eval_axis_moments_2d(
    mat_w: NDArray[np.float64],
    mat_a: NDArray[np.float64],
    mat_b: NDArray[np.float64],
    mat_d: NDArray[np.float64],
    q: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    bkt: _LengthBucket,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute centered cumulative weighted mean [arcsec], chi2, energy, and weight sum on one axis."""
    q0, q1, q2 = q
    cum_w = np.cumsum(mat_w, axis=1)
    sw_final = cum_w[:, -1]
    safe_swf = np.where(np.isfinite(sw_final) & (sw_final > 0.0), sw_final, 1.0)

    mean_a = np.sum(mat_w * mat_a, axis=1) / safe_swf
    mean_b = np.sum(mat_w * mat_b, axis=1) / safe_swf
    mean_d = np.sum(mat_w * mat_d, axis=1) / safe_swf

    ta = np.where(bkt.valid_mask, mat_a - mean_a[:, None], 0.0)
    tb = np.where(bkt.valid_mask, mat_b - mean_b[:, None], 0.0)
    td = np.where(bkt.valid_mask, mat_d - mean_d[:, None], 0.0)

    w_ta, w_tb, w_td = mat_w * ta, mat_w * tb, mat_w * td
    safe_cw = np.where(np.isfinite(cum_w) & (cum_w > 0.0), cum_w, 1.0)
    mu_tilde = (
        q0 * np.cumsum(w_ta, axis=1) + q1 * np.cumsum(w_tb, axis=1) + q2 * np.cumsum(w_td, axis=1)
    ) / safe_cw
    mu_arcsec = _ARCSEC_PER_RAD * (
        mu_tilde + q0 * mean_a[:, None] + q1 * mean_b[:, None] + q2 * mean_d[:, None] + q2
    )
    quad = q0 * q0 * np.cumsum(w_ta * ta, axis=1)
    quad += q1 * q1 * np.cumsum(w_tb * tb, axis=1)
    quad += q2 * q2 * np.cumsum(w_td * td, axis=1)
    cross = q0 * q1 * np.cumsum(w_ta * tb, axis=1)
    cross += q0 * q2 * np.cumsum(w_ta * td, axis=1)
    cross += q1 * q2 * np.cumsum(w_tb * td, axis=1)
    quad += 2.0 * cross
    arc2 = _ARCSEC_PER_RAD * _ARCSEC_PER_RAD
    energy = arc2 * quad
    chi2 = np.maximum(0.0, arc2 * (quad - cum_w * mu_tilde * mu_tilde))
    return mu_arcsec, chi2, energy, cum_w


def _solve_position_bucket(
    bkt: _LengthBucket,
    *,
    det_ra: NDArray[np.float64],
    det_dec: NDArray[np.float64],
    ra_err: NDArray[np.float64],
    dec_err: NDArray[np.float64],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    uz: NDArray[np.float64],
    a_loc: NDArray[np.float64],
    b_loc: NDArray[np.float64],
    d_loc: NDArray[np.float64],
    w_ra_all: NDArray[np.float64],
    w_dec_all: NDArray[np.float64],
    starts: NDArray[np.int64],
    scene_ids_per_span: NDArray[np.int64],
    ra_out: NDArray[np.float64],
    dec_out: NDArray[np.float64],
    ra_err_out: NDArray[np.float64],
    dec_err_out: NDArray[np.float64],
) -> NDArray[np.int64] | None:
    """Solve one length bucket of rotating-frame astrometry, writing outputs and returning bad scene IDs."""
    n_rows, width = bkt.g_idx.shape[0], bkt.width
    g_starts = starts[bkt.g_idx]
    ra0_k, dec0_k, qx, qy = _compute_bucket_rotation_rows(
        bkt, ux, uy, uz, det_ra[g_starts], det_dec[g_starts]
    )
    mat_a = np.zeros((n_rows, width), dtype=np.float64)
    mat_b = np.zeros((n_rows, width), dtype=np.float64)
    mat_d = np.zeros((n_rows, width), dtype=np.float64)
    mat_w_ra = np.zeros((n_rows, width), dtype=np.float64)
    mat_w_dec = np.zeros((n_rows, width), dtype=np.float64)
    mat_a[bkt.rows, bkt.cols] = a_loc[bkt.flat_idx]
    mat_b[bkt.rows, bkt.cols] = b_loc[bkt.flat_idx]
    mat_d[bkt.rows, bkt.cols] = d_loc[bkt.flat_idx]
    mat_w_ra[bkt.rows, bkt.cols] = w_ra_all[bkt.flat_idx]
    mat_w_dec[bkt.rows, bkt.cols] = w_dec_all[bkt.flat_idx]

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mu_x, chi2_x, energy_x, cum_w_ra = _eval_axis_moments_2d(mat_w_ra, mat_a, mat_b, mat_d, qx, bkt)
        mu_y, chi2_y, energy_y, cum_w_dec = _eval_axis_moments_2d(mat_w_dec, mat_a, mat_b, mat_d, qy, bkt)
        chi2 = chi2_x + chi2_y
        energy = energy_x + energy_y
        k_col = np.arange(width, dtype=np.float64)[None, :]
        valid_k1 = bkt.valid_mask & (k_col >= 1.0)
        bad_row = np.any(
            valid_k1
            & (
                ~np.isfinite(cum_w_ra)
                | (cum_w_ra <= 0.0)
                | ~np.isfinite(cum_w_dec)
                | (cum_w_dec <= 0.0)
                | ~np.isfinite(chi2)
                | ~np.isfinite(energy)
                | ~np.isfinite(mu_x)
                | ~np.isfinite(mu_y)
                | (energy > 1e8 * np.maximum(chi2, 2.0 * k_col))
            ),
            axis=1,
        )

    bad_out = scene_ids_per_span[bkt.g_idx[bad_row]] if bool(np.any(bad_row)) else None
    good_row = ~bad_row
    if not bool(np.any(good_row)):
        return bad_out

    row_is_good = good_row[bkt.rows]
    flat_good = bkt.flat_idx[row_is_good]
    r_good, c_good = bkt.rows[row_is_good], bkt.cols[row_is_good]
    is_k0 = c_good == 0
    f0 = flat_good[is_k0]
    ra_out[f0], dec_out[f0] = det_ra[f0], det_dec[f0]
    ra_err_out[f0], dec_err_out[f0] = ra_err[f0], dec_err[f0]

    is_k1 = ~is_k0
    f1 = flat_good[is_k1]
    r1, c1 = r_good[is_k1], c_good[is_k1]
    ra_raw, dec_raw = _tangent_to_sky_validated(mu_x[r1, c1], mu_y[r1, c1], ra0_k[r1, c1], dec0_k[r1, c1])
    ra_out[f1], dec_out[f1] = _canonicalize_validated_arrays(ra_raw, dec_raw)
    err_scale = np.sqrt(np.maximum(1.0, chi2[r1, c1] / (2.0 * c1.astype(np.float64))))
    ra_err_out[f1] = (1.0 / np.sqrt(cum_w_ra[r1, c1])) * err_scale
    dec_err_out[f1] = (1.0 / np.sqrt(cum_w_dec[r1, c1])) * err_scale
    return bad_out


def _project_and_screen_multi_positions(
    *,
    det_ra: NDArray[np.float64],
    det_dec: NDArray[np.float64],
    ra_err: NDArray[np.float64],
    dec_err: NDArray[np.float64],
    counts: NDArray[np.int64],
    multi_mask: NDArray[np.bool_],
    multi_idx: NDArray[np.int64],
    scene_ids_per_span: NDArray[np.int64],
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Screen Conditions 6 and sub-mas Condition 7 and project multi-detection rows once."""
    n_det = det_ra.shape[0]
    m_counts = counts[multi_idx]
    m_rows = np.flatnonzero(np.repeat(multi_mask, counts))
    m_row_span = np.repeat(np.arange(m_counts.size, dtype=np.int64), m_counts)
    m_offsets = np.empty(m_counts.size, dtype=np.int64)
    m_offsets[0] = 0
    if m_counts.size > 1:
        np.cumsum(m_counts[:-1], out=m_offsets[1:])
    m_first_local = np.repeat(m_offsets, m_counts)

    m_ra, m_dec = det_ra[m_rows], det_dec[m_rows]
    xyz_m = _sky_to_unit_vectors_canon(m_ra, m_dec)
    dot0 = np.sum(xyz_m * xyz_m[m_first_local], axis=-1)
    bad_coarse = (np.abs(m_dec) > 89.5) | (ra_err[m_rows] < 2e-3) | (dec_err[m_rows] < 2e-3) | (dot0 < 0.99)
    bad_span = np.zeros(m_counts.size, dtype=np.bool_)
    if bool(np.any(bad_coarse)):
        bad_span[m_row_span[bad_coarse]] = True

    ux = np.empty(n_det, dtype=np.float64)
    uy = np.empty(n_det, dtype=np.float64)
    uz = np.empty(n_det, dtype=np.float64)
    a_loc = np.empty(n_det, dtype=np.float64)
    b_loc = np.empty(n_det, dtype=np.float64)
    d_loc = np.empty(n_det, dtype=np.float64)

    ok_row = ~bad_span[m_row_span]
    if bool(np.any(ok_row)):
        p_ra, p_dec = m_ra[ok_row], m_dec[ok_row]
        p_f = m_first_local[ok_row]
        p_ra0, p_dec0 = m_ra[p_f], m_dec[p_f]
        p_det_rows, p_span = m_rows[ok_row], m_row_span[ok_row]
        p_xyz = xyz_m[ok_row]
        dx0, dy0 = _sky_to_tangent_validated(p_ra, p_dec, p_ra0, p_dec0)
        spread = np.hypot(dx0, dy0)
        cos_dec0 = np.maximum(np.cos(np.deg2rad(p_dec0)), 1e-4)
        too_wide = (spread > 5.0) | (spread > 15.0 * cos_dec0)
        if bool(np.any(too_wide)):
            bad_span[p_span[too_wide]] = True
        x_rad, y_rad = dx0 / _ARCSEC_PER_RAD, dy0 / _ARCSEC_PER_RAD
        r2 = x_rad * x_rad + y_rad * y_rad
        sq = np.sqrt(1.0 + r2)
        ux[p_det_rows], uy[p_det_rows], uz[p_det_rows] = p_xyz[:, 0], p_xyz[:, 1], p_xyz[:, 2]
        a_loc[p_det_rows] = x_rad / sq
        b_loc[p_det_rows] = y_rad / sq
        d_loc[p_det_rows] = -r2 / (sq * (1.0 + sq))

    good_multi = multi_idx[~bad_span]
    bad_sids = scene_ids_per_span[multi_idx[bad_span]]
    return good_multi, bad_sids, ux, uy, uz, a_loc, b_loc, d_loc


def _compute_positions_bucketed(
    *,
    det_ra: NDArray[np.float64],
    det_dec: NDArray[np.float64],
    ra_err: NDArray[np.float64],
    dec_err: NDArray[np.float64],
    starts: NDArray[np.int64],
    stops: NDArray[np.int64],
    scene_ids_per_span: NDArray[np.int64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """Compute exact per-prefix rotating-frame astrometry via capped 2D length buckets."""
    n_det = det_ra.shape[0]
    ra_out = np.empty(n_det, dtype=np.float64)
    dec_out = np.empty(n_det, dtype=np.float64)
    ra_err_out = np.empty(n_det, dtype=np.float64)
    dec_err_out = np.empty(n_det, dtype=np.float64)
    counts = stops - starts
    single_idx = np.flatnonzero(counts == 1).astype(np.int64, copy=False)
    multi_mask = counts >= 2
    multi_idx = np.flatnonzero(multi_mask).astype(np.int64, copy=False)

    if single_idx.size > 0:
        sp = starts[single_idx]
        ra_out[sp], dec_out[sp] = det_ra[sp], det_dec[sp]
        ra_err_out[sp], dec_err_out[sp] = ra_err[sp], dec_err[sp]

    if multi_idx.size == 0:
        return ra_out, dec_out, ra_err_out, dec_err_out, np.empty(0, dtype=np.int64)

    good_multi, bad_c6, ux, uy, uz, a_loc, b_loc, d_loc = _project_and_screen_multi_positions(
        det_ra=det_ra,
        det_dec=det_dec,
        ra_err=ra_err,
        dec_err=dec_err,
        counts=counts,
        multi_mask=multi_mask,
        multi_idx=multi_idx,
        scene_ids_per_span=scene_ids_per_span,
    )
    bad_sids: list[NDArray[np.int64]] = [bad_c6] if bad_c6.size > 0 else []
    if good_multi.size == 0:
        return ra_out, dec_out, ra_err_out, dec_err_out, np.unique(bad_c6)

    w_ra_all, w_dec_all = 1.0 / (ra_err * ra_err), 1.0 / (dec_err * dec_err)
    for bkt in _iter_length_buckets(good_multi, starts, counts):
        bad_b = _solve_position_bucket(
            bkt,
            det_ra=det_ra,
            det_dec=det_dec,
            ra_err=ra_err,
            dec_err=dec_err,
            ux=ux,
            uy=uy,
            uz=uz,
            a_loc=a_loc,
            b_loc=b_loc,
            d_loc=d_loc,
            w_ra_all=w_ra_all,
            w_dec_all=w_dec_all,
            starts=starts,
            scene_ids_per_span=scene_ids_per_span,
            ra_out=ra_out,
            dec_out=dec_out,
            ra_err_out=ra_err_out,
            dec_err_out=dec_err_out,
        )
        if bad_b is not None:
            bad_sids.append(bad_b)

    bad_arr = np.unique(np.concatenate(bad_sids)) if bad_sids else np.empty(0, dtype=np.int64)
    return ra_out, dec_out, ra_err_out, dec_err_out, bad_arr


def _validate_batch_chunk_filters(
    ctx: BatchContext,
    band_set: frozenset[str],
    bands: tuple[str, ...],
) -> None:
    """Validate unique chunk observation filters against ``band_set`` before empty returns."""
    if ctx._obs_filter_col.size == 0:
        return
    for raw_band in pd.unique(ctx._obs_filter_col).tolist():
        band_str = str(raw_band)
        if band_str not in band_set:
            raise ValueError(
                f"ObjectUpdate received visit filter {band_str!r} outside configured bands {bands}."
            )


class _BatchPreparedUpdate(NamedTuple):
    """Validated, chronologically ordered batch arrays for surviving ``ObjectUpdate`` scenes."""

    detections: pd.DataFrame
    objects: pd.DataFrame
    det_sid: NDArray[np.int64]
    det_obs_pos: NDArray[np.int64]
    det_ra: NDArray[np.float64]
    det_dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]
    flux: NDArray[np.float64]
    fluxerr: NDArray[np.float64]
    starts: NDArray[np.int64]
    stops: NDArray[np.int64]
    scene_obj_rows: NDArray[np.int64]


def _finalize_prepared_update(
    ctx: BatchContext,
    detections: pd.DataFrame,
    objects: pd.DataFrame,
    det_sid: NDArray[np.int64],
    det_obs_pos: NDArray[np.int64],
    det_ra: NDArray[np.float64],
    det_dec: NDArray[np.float64],
    ra_err: NDArray[np.float64],
    dec_err: NDArray[np.float64],
    flux: NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    o_ord: NDArray[np.int64],
    o_sids: NDArray[np.int64],
) -> _BatchPreparedUpdate:
    """Chronologically align surviving detections and map scene spans to ``objects`` rows."""
    if det_obs_pos.size > 1 and not bool(np.all(det_obs_pos[1:] > det_obs_pos[:-1])):
        order = np.argsort(det_obs_pos, kind="mergesort")
        detections = detections.iloc[order].reset_index(drop=True)
        det_sid, det_obs_pos = det_sid[order], det_obs_pos[order]
        det_ra, det_dec = det_ra[order], det_dec[order]
        ra_err, dec_err = ra_err[order], dec_err[order]
        flux, fluxerr = flux[order], fluxerr[order]
    starts, stops = _sorted_run_spans(ctx._obs_scene_slots[det_obs_pos])
    scene_obj_rows = o_ord[np.searchsorted(o_sids, det_sid[starts])]
    return _BatchPreparedUpdate(
        detections,
        objects,
        det_sid,
        det_obs_pos,
        det_ra,
        det_dec,
        ra_err,
        dec_err,
        flux,
        fluxerr,
        starts,
        stops,
        scene_obj_rows,
    )


def _screen_object_update_fallbacks(
    batch: BatchWorkspace,
    detections: pd.DataFrame,
    objects: pd.DataFrame,
    *,
    history_window: float,
) -> _BatchPreparedUpdate | None:
    """Validate single-object assumptions and Conditions 3 and 5 (all D>=1), pruning fallback scenes."""
    for req_col in ("scene_id", "obs_idx", "local_object_id", "ra", "dec"):
        if req_col not in detections.columns:
            raise ValueError(f"ObjectUpdate requires column {req_col!r} on detections.")
    for req_col in ("scene_id", "local_object_id"):
        if req_col not in objects.columns:
            raise ValueError(f"ObjectUpdate requires column {req_col!r} on objects.")

    ctx = batch.context
    if any(col not in detections.columns for col in ("ra_err", "dec_err", "flux", "fluxerr")):
        det_sid_only = series_to_int64(detections["scene_id"], name="detections.scene_id")
        batch.mark_fallback(np.unique(det_sid_only))
        return None

    screen = _screen_single_object_batch(ctx, objects, detections, require_matching_scenes=True)
    det_sid, det_obs_pos = screen.det_sid, screen.det_obs_pos
    obj_sid, o_ord, o_sids, bad_parts = screen.obj_sid, screen.o_ord, screen.o_sids, screen.bad_parts

    ra_err = coerce_float64_array(detections["ra_err"], name="detections.ra_err")
    dec_err = coerce_float64_array(detections["dec_err"], name="detections.dec_err")
    flux = coerce_float64_array(detections["flux"], name="detections.flux")
    fluxerr = coerce_float64_array(detections["fluxerr"], name="detections.fluxerr")
    det_ra, det_dec = _canonicalize_1d_sky_coords(detections["ra"], detections["dec"], caller="ObjectUpdate")

    bad_c5 = (
        ~(np.isfinite(ra_err) & (ra_err > 0.0))
        | ~(np.isfinite(dec_err) & (dec_err > 0.0))
        | ~(np.isfinite(flux) & np.isfinite(fluxerr) & (fluxerr > 0.0))
    )
    if bool(np.any(bad_c5)):
        bad_parts.append(det_sid[bad_c5])

    if not math.isinf(history_window):
        if det_obs_pos.size > 1 and not bool(np.all(det_obs_pos[1:] > det_obs_pos[:-1])):
            ord_v = np.argsort(det_obs_pos, kind="mergesort")
            v_pos, v_sid = det_obs_pos[ord_v], det_sid[ord_v]
        else:
            v_pos, v_sid = det_obs_pos, det_sid
        v_starts, v_stops = _sorted_run_spans(ctx._obs_scene_slots[v_pos])
        v_mjd = ctx._obs_mjd_col[v_pos]
        aging = v_mjd[v_starts] < (v_mjd[v_stops - 1] - history_window)
        if bool(np.any(aging)):
            bad_parts.append(v_sid[v_starts][aging])

    if bad_parts:
        bad_sids = np.unique(np.concatenate(bad_parts))
        batch.mark_fallback(bad_sids)
        rem_det = _require_optional_frame(batch, "detections")
        rem_obj = _require_optional_frame(batch, "objects")
        if rem_det is None or len(rem_det) == 0 or rem_obj is None or len(rem_obj) == 0:
            return None
        keep_d = _not_in_sorted_int64(det_sid, bad_sids)
        keep_o = _not_in_sorted_int64(obj_sid, bad_sids)
        detections, objects = rem_det, rem_obj
        det_sid, det_obs_pos = det_sid[keep_d], det_obs_pos[keep_d]
        det_ra, det_dec = det_ra[keep_d], det_dec[keep_d]
        ra_err, dec_err, flux, fluxerr = ra_err[keep_d], dec_err[keep_d], flux[keep_d], fluxerr[keep_d]
        obj_sid = obj_sid[keep_o]
        o_ord = np.argsort(obj_sid, kind="mergesort")
        o_sids = obj_sid[o_ord]

    return _finalize_prepared_update(
        ctx,
        detections,
        objects,
        det_sid,
        det_obs_pos,
        det_ra,
        det_dec,
        ra_err,
        dec_err,
        flux,
        fluxerr,
        o_ord,
        o_sids,
    )


def _prune_prepared_c7_fallbacks(
    batch: BatchWorkspace,
    prep: _BatchPreparedUpdate,
    span_sids: NDArray[np.int64],
    bad_c7: NDArray[np.int64],
    ra_det: NDArray[np.float64],
    dec_det: NDArray[np.float64],
    ra_err_det: NDArray[np.float64],
    dec_err_det: NDArray[np.float64],
) -> (
    tuple[
        _BatchPreparedUpdate,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
):
    """Mark Condition 6/7 scenes fallback and slice prepared arrays to surviving rows."""
    batch.mark_fallback(bad_c7)
    rem_obj = _require_optional_frame(batch, "objects")
    keep_rows = np.repeat(_not_in_sorted_int64(span_sids, bad_c7), prep.stops - prep.starts)
    if not bool(np.any(keep_rows)) or rem_obj is None or len(rem_obj) == 0:
        return None
    rem_det = prep.detections.iloc[np.flatnonzero(keep_rows)].reset_index(drop=True)
    ctx = batch.context
    det_sid, det_obs_pos = prep.det_sid[keep_rows], prep.det_obs_pos[keep_rows]
    starts, stops = _sorted_run_spans(ctx._obs_scene_slots[det_obs_pos])
    obj_sid = series_to_int64(rem_obj["scene_id"], name="objects.scene_id")
    o_ord = np.argsort(obj_sid, kind="mergesort")
    scene_obj_rows = o_ord[np.searchsorted(obj_sid[o_ord], det_sid[starts])]
    new_prep = _BatchPreparedUpdate(
        rem_det,
        rem_obj,
        det_sid,
        det_obs_pos,
        prep.det_ra[keep_rows],
        prep.det_dec[keep_rows],
        prep.ra_err[keep_rows],
        prep.dec_err[keep_rows],
        prep.flux[keep_rows],
        prep.fluxerr[keep_rows],
        starts,
        stops,
        scene_obj_rows,
    )
    return new_prep, ra_det[keep_rows], dec_det[keep_rows], ra_err_det[keep_rows], dec_err_det[keep_rows]


def _build_batched_object_update_frames(
    prep: _BatchPreparedUpdate,
    *,
    ra_det: NDArray[np.float64],
    dec_det: NDArray[np.float64],
    ra_err_det: NDArray[np.float64],
    dec_err_det: NDArray[np.float64],
    det_band_floats: tuple[NDArray[np.float64], ...],
    det_band_ndata: NDArray[np.int64],
    obj_band_floats: NDArray[np.float64],
    obj_band_ndata: NDArray[np.int64],
    det_mjd: NDArray[np.float64],
    bands: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble fresh isolated batched ``detections`` and ``objects`` DataFrames in one shot."""
    n_det = len(prep.detections)
    counts = prep.stops - prep.starts
    row_span = np.repeat(np.arange(prep.starts.size, dtype=np.int64), counts)
    det_n_arr = np.arange(n_det, dtype=np.int64) - prep.starts[row_span] + 1
    no_na_det = np.zeros(n_det, dtype=np.bool_)

    det_repl: dict[str, Any] = {
        "obj_ra_err": ra_err_det,
        "obj_dec_err": dec_err_det,
        "obj_n_detections": pd.arrays.IntegerArray(det_n_arr, no_na_det, copy=False),
    }
    _assign_band_metric_cols(det_repl, "band", det_band_floats, det_band_ndata, no_na_det)
    det_repl["obj_ra"] = ra_det
    det_repl["obj_dec"] = dec_det
    out_det = _replace_frame_columns(prep.detections, det_repl, target_index=pd.RangeIndex(n_det))

    obj_df, _, n_det_arr, first_arr, last_arr = _prepare_object_update_arrays(prep.objects)
    ra_arr, dec_arr, ra_err_arr, dec_err_arr = _copy_object_coord_arrays(obj_df)
    last_pos = prep.stops - 1
    r_idx = prep.scene_obj_rows
    ra_arr[r_idx] = ra_det[last_pos]
    dec_arr[r_idx] = dec_det[last_pos]
    ra_err_arr[r_idx] = ra_err_det[last_pos]
    dec_err_arr[r_idx] = dec_err_det[last_pos]
    n_det_arr[r_idx] = counts
    first_arr[r_idx] = det_mjd[prep.starts]
    last_arr[r_idx] = det_mjd[last_pos]

    n_obj = len(obj_df)
    replacements: dict[str, Any] = {
        "ra": ra_arr,
        "dec": dec_arr,
        "ra_err": ra_err_arr,
        "dec_err": dec_err_arr,
        "n_detections": n_det_arr,
        "first_mjd": first_arr,
        "last_mjd": last_arr,
    }
    no_na_obj = np.zeros(n_obj, dtype=np.bool_)
    for b_i, b_name in enumerate(bands):
        b_fls = tuple(np.ascontiguousarray(obj_band_floats[:, b_i, f_i]) for f_i in range(7))
        b_nd = np.ascontiguousarray(obj_band_ndata[:, b_i])
        _assign_band_metric_cols(replacements, b_name, b_fls, b_nd, no_na_obj)
    out_objs = _replace_frame_columns(obj_df, replacements, target_index=pd.RangeIndex(n_obj))
    return out_det, out_objs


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
    **Position aggregation (LSST ``MeanDiaPosition``):** Rows with finite, strictly
    positive ``ra_err`` and ``dec_err`` (``finite_diag``) are selected first. When
    ``n_diag == 1``, that detection's canonical ``(ra, dec, ra_err, dec_err)`` passes
    through directly. When ``n_diag > 1``, an unweighted spherical tangent reference and
    inverse-variance weighted tangent-plane mean are computed strictly over
    ``finite_diag`` rows, inflating formal uncertainties isotropically by
    ``sqrt(max(1.0, chi2 / (2 * (n_diag - 1))))`` and canonicalizing poles
    (``|dec| == 90`` -> ``ra == 0.0``). When ``n_diag == 0``, single detections keep
    ``(NaN, NaN)`` errors and multi-detection objects use the unweighted spherical mean
    with empirical tangent-plane SEM ``std(..., ddof=1) / sqrt(n)``.

    **Per-band flux summaries (LSST ``diaCalculationPlugins``):** Mirrors LSST's five
    enabled difference-PSF-flux plugins (``WeightedMeanDiaPsfFlux``, ``SigmaDiaPsfFlux``,
    ``MinMaxDiaPsfFlux``, ``MaxSlopeDiaPsfFlux``, ``ErrMeanDiaPsfFlux``). Each metric
    masks invalid entries independently on mixed-validity bands; bands with zero remaining
    in-window detections are deterministically blanked to ``flux_ndata = 0`` and ``NaN``
    for the 7 float summaries. Full per-alert ``DIAObject`` snapshots can be reconstructed
    post-hoc via :func:`~emulynx.surveys.lsst.expand_object_state`.

    **Intentional simplifications vs. LSST Science Pipelines:** ``ra_err``, ``dec_err``,
    ``flux``, and ``fluxerr`` default to ``NaN`` (and ``mjd`` to ``visit.mjd``) when
    absent; ``flux_mean``/``flux_mean_err``/``flux_ndata`` require finite ``fluxerr > 0``;
    ``flux_max_slope`` skips consecutive pairs with ``dt == 0`` instead of dividing by
    zero; all float summaries stay ``float64``; ``ra_dec_Cov``,
    ``{band}_scienceFluxMean/MeanErr``, and ``{band}_fpFluxMean/MeanErr`` are omitted;
    and no per-visit warning is emitted when ``n_diag == 0``.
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
            work.add_nested_rows("band_updates", band_update_rows)
        work["detections"] = _attach_detection_deltas(detections, deltas)
        work["objects"] = out_objects

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Compute cumulative positions, band summaries, and deltas in batch across 1-component scenes.

        Validates all chunk observation filters against :attr:`bands` before any empty-detection
        return, routes non-chronological scenes and scenes triggering Conditions 3 (aging), 5
        (missing or invalid errors/fluxes for all ``D >= 1``), 6 (near-pole or wide spread), or 7
        (sub-mas or ill-conditioned cumulative chi-squared) to loop fallback, and writes fresh
        ``detections`` (with 11 delta columns plus internal running ``obj_ra``/``obj_dec``) and
        ``objects`` (preserving custom columns) in one shot.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene batch workspace for the active chunk.

        Raises
        ------
        TypeError
            If ``batch["objects"]`` or ``batch["detections"]`` is neither a DataFrame nor ``None``.
        ValueError
            If any chunk observation filter lies outside :attr:`bands` or required columns /
            numeric fields are invalid.
        """
        _validate_batch_chunk_filters(batch.context, self._band_set, self._bands)
        _fallback_non_chronological_scenes(batch)
        if batch.active_scene_ids.size == 0:
            return
        objects = _require_optional_frame(batch, "objects")
        detections = _require_optional_frame(batch, "detections")
        if detections is None or len(detections) == 0:
            batch["objects"] = objects
            batch["detections"] = detections
            return
        if objects is None or len(objects) == 0:
            batch["objects"] = objects
            batch["detections"] = _attach_detection_deltas(detections)
            return

        prep = _screen_object_update_fallbacks(
            batch, detections, objects, history_window=self._history_window
        )
        if prep is None:
            return

        span_sids = prep.det_sid[prep.starts]
        ra_det, dec_det, ra_err_det, dec_err_det, bad_c7 = _compute_positions_bucketed(
            det_ra=prep.det_ra,
            det_dec=prep.det_dec,
            ra_err=prep.ra_err,
            dec_err=prep.dec_err,
            starts=prep.starts,
            stops=prep.stops,
            scene_ids_per_span=span_sids,
        )
        if bad_c7.size > 0:
            pruned = _prune_prepared_c7_fallbacks(
                batch, prep, span_sids, bad_c7, ra_det, dec_det, ra_err_det, dec_err_det
            )
            if pruned is None:
                return
            prep, ra_det, dec_det, ra_err_det, dec_err_det = pruned

        ctx = batch.context
        det_mjd = ctx._obs_mjd_col[prep.det_obs_pos]
        det_filters = ctx._obs_filter_col[prep.det_obs_pos]
        det_band_idx = np.asarray(pd.Index(self._bands).get_indexer(det_filters), dtype=np.int64)
        det_obj_pos = np.repeat(prep.scene_obj_rows, prep.stops - prep.starts)

        det_b_fl, det_b_nd, obj_b_fl, obj_b_nd = _compute_band_summaries_bucketed(
            det_obj_pos,
            det_band_idx,
            prep.flux,
            prep.fluxerr,
            det_mjd,
            n_obj=len(prep.objects),
            n_bands=len(self._bands),
        )
        out_det, out_objs = _build_batched_object_update_frames(
            prep,
            ra_det=ra_det,
            dec_det=dec_det,
            ra_err_det=ra_err_det,
            dec_err_det=dec_err_det,
            det_band_floats=det_b_fl,
            det_band_ndata=det_b_nd,
            obj_band_floats=obj_b_fl,
            obj_band_ndata=obj_b_nd,
            det_mjd=det_mjd,
            bands=self._bands,
        )
        batch["detections"] = out_det
        batch["objects"] = out_objs
