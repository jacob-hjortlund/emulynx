"""LSST per-band ``DIAObject`` flux summary math and alert-state reconstruction."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
from nested_pandas import NestedDtype, NestedFrame, NestedSeries
from numpy.typing import NDArray

from ..._validation import _sorted_run_spans, normalize_str_tuple
from ...schema import _make_nested_series
from ...workspace import ColumnSpec

__all__ = [
    "BAND_FLUX_FLOAT_METRICS",
    "BAND_FLUX_METRICS",
    "BAND_UPDATES_SUBCOLUMNS",
    "LSST_BANDS",
    "OBJECT_DELTA_DET_COLUMNS",
    "expand_object_state",
]

LSST_BANDS: tuple[str, ...] = ("u", "g", "r", "i", "z", "y")

_BAND_FLUX_SPECS: tuple[tuple[str, Any], ...] = (
    ("flux_mean", np.float64),
    ("flux_mean_err", np.float64),
    ("flux_ndata", pd.Int64Dtype()),
    ("flux_sigma", np.float64),
    ("flux_min", np.float64),
    ("flux_max", np.float64),
    ("flux_max_slope", np.float64),
    ("flux_err_mean", np.float64),
)

BAND_FLUX_METRICS: tuple[str, ...] = tuple(name for name, _ in _BAND_FLUX_SPECS)
BAND_FLUX_FLOAT_METRICS: tuple[str, ...] = tuple(name for name, dt in _BAND_FLUX_SPECS if dt == np.float64)
_BAND_FLOAT_INDICES: tuple[int, ...] = tuple(
    i for i, (_, dt) in enumerate(_BAND_FLUX_SPECS) if dt == np.float64
)
_BAND_NDATA_INDEX: int = BAND_FLUX_METRICS.index("flux_ndata")

OBJECT_DELTA_DET_COLUMNS: tuple[tuple[str, Any], ...] = (
    ("obj_ra_err", np.float64),
    ("obj_dec_err", np.float64),
    ("obj_n_detections", pd.Int64Dtype()),
    *((f"band_{name}", dt) for name, dt in _BAND_FLUX_SPECS),
)

BAND_UPDATES_SUBCOLUMNS: tuple[tuple[str, Any], ...] = (
    ("obs_idx", pd.Int64Dtype()),
    ("mjd", np.float64),
    ("filter", pd.StringDtype()),
    *_BAND_FLUX_SPECS,
)

_OBJECT_STATE_CORE_NAMES: tuple[str, ...] = (
    "obs_idx",
    "mjd",
    "filter",
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "n_detections",
    "first_mjd",
    "last_mjd",
)

_BandSummary = tuple[float, float, int, float, float, float, float, float]

_EMPTY_BAND_SUMMARY: _BandSummary = (
    math.nan,
    math.nan,
    0,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
)

_LC_BAND_FLOAT_COLS: tuple[str, ...] = tuple(f"band_{m}" for m in BAND_FLUX_FLOAT_METRICS)

_REQUIRED_LC_COLS: tuple[str, ...] = (
    "obs_idx",
    "mjd",
    "filter",
    "detected",
    "obj_ra",
    "obj_dec",
    *(name for name, _ in OBJECT_DELTA_DET_COLUMNS),
)

_REQUIRED_BU_COLS: tuple[str, ...] = tuple(name for name, _ in BAND_UPDATES_SUBCOLUMNS)


class _FlatAlerts(NamedTuple):
    """Contiguous flat arrays extracted from alert rows of ``lightcurve``."""

    obs: NDArray[np.int64]
    mjd: NDArray[np.float64]
    filt: NDArray[Any]
    band_idx: NDArray[np.int64]
    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    ra_err: NDArray[np.float64]
    dec_err: NDArray[np.float64]
    ndet: NDArray[np.int64]
    ndet_na: NDArray[np.bool_]
    bfloats: NDArray[np.float64]
    bndata: NDArray[np.int64]
    bndata_na: NDArray[np.bool_]


class _FlatBandUpdates(NamedTuple):
    """Contiguous flat arrays extracted from nested ``band_updates`` rows."""

    obs: NDArray[np.int64]
    band_idx: NDArray[np.int64]
    bfloats: NDArray[np.float64]
    bndata: NDArray[np.int64]
    bndata_na: NDArray[np.bool_]


def _normalize_bands(bands: Sequence[str]) -> tuple[str, ...]:
    """Validate and return a non-empty tuple of unique band names."""
    resolved = normalize_str_tuple(bands, name="bands")
    if not resolved:
        raise ValueError("bands must be a non-empty sequence of band names.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"bands must not contain duplicates, got {resolved!r}.")
    return resolved


def _band_object_col_specs(bands: tuple[str, ...]) -> tuple[ColumnSpec, ...]:
    """Return ``ColumnSpec`` declarations for top-level ``{band}_flux_*`` object columns."""
    return tuple(ColumnSpec(f"{b}_{name}", "object", dt) for b in bands for name, dt in _BAND_FLUX_SPECS)


def _detection_delta_col_specs() -> tuple[ColumnSpec, ...]:
    """Return ``ColumnSpec`` declarations for the 11 stage-added detection delta columns."""
    return tuple(ColumnSpec(name, "detection", dtype) for name, dtype in OBJECT_DELTA_DET_COLUMNS)


def _object_state_names(bands: tuple[str, ...]) -> list[str]:
    """Return the canonical ordered subcolumn names for the nested ``object_state`` table."""
    return [*_OBJECT_STATE_CORE_NAMES, *(f"{b}_{m}" for b in bands for m in BAND_FLUX_METRICS)]


def _compute_band_summary(
    flux: NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    mjd: NDArray[np.float64],
) -> _BandSummary:
    """Compute the 8 LSST per-band difference-flux summary metrics for one ``(object, band)``."""
    n = flux.shape[0]
    if n == 0:
        return _EMPTY_BAND_SUMMARY
    if n == 1:
        f0 = float(flux[0])
        e0 = float(fluxerr[0])
        f_ok = math.isfinite(f0)
        e_ok = math.isfinite(e0)
        if f_ok and e_ok and e0 > 0.0:
            f_mean, f_mean_err, f_ndata = f0, e0, 1
        else:
            f_mean, f_mean_err, f_ndata = math.nan, math.nan, 0
        f_ext = f0 if f_ok else math.nan
        return (f_mean, f_mean_err, f_ndata, math.nan, f_ext, f_ext, math.nan, e0 if e_ok else math.nan)

    f_fin_mask = np.isfinite(flux)
    e_fin_mask = np.isfinite(fluxerr)
    w_mask = f_fin_mask & e_fin_mask & (fluxerr > 0.0)
    flux_ndata = int(np.count_nonzero(w_mask))
    if flux_ndata > 0:
        f_w = flux[w_mask]
        e_w = fluxerr[w_mask]
        w = 1.0 / (e_w * e_w)
        sum_w = float(np.sum(w))
        if math.isfinite(sum_w) and sum_w > 0.0:
            flux_mean = float(np.sum(f_w * w)) / sum_w
            flux_mean_err = 1.0 / math.sqrt(sum_w)
        else:
            flux_mean, flux_mean_err = math.nan, math.nan
    else:
        flux_mean, flux_mean_err = math.nan, math.nan

    f_fin = flux[f_fin_mask]
    if f_fin.size >= 1:
        flux_min = float(np.min(f_fin))
        flux_max = float(np.max(f_fin))
    else:
        flux_min, flux_max = math.nan, math.nan
    flux_sigma = float(np.std(f_fin, ddof=1)) if f_fin.size >= 2 else math.nan

    e_fin = fluxerr[e_fin_mask]
    flux_err_mean = float(np.mean(e_fin)) if e_fin.size >= 1 else math.nan

    t_mask = f_fin_mask & np.isfinite(mjd)
    if int(np.count_nonzero(t_mask)) >= 2:
        t_s = mjd[t_mask]
        f_s = flux[t_mask]
        if bool(np.any(t_s[1:] < t_s[:-1])):
            order = np.argsort(t_s, kind="mergesort")
            t_s = t_s[order]
            f_s = f_s[order]
        dt = np.diff(t_s)
        df = np.diff(f_s)
        pos = dt > 0.0
        flux_max_slope = float(np.max(df[pos] / dt[pos])) if bool(pos.any()) else math.nan
    else:
        flux_max_slope = math.nan

    return (
        flux_mean,
        flux_mean_err,
        flux_ndata,
        flux_sigma,
        flux_min,
        flux_max,
        flux_max_slope,
        flux_err_mean,
    )


_BUCKET_MAX_ELEMS: int = 32_768
_SUMMARY_BUCKET_MAX_ELEMS: int = 16_384


class _LengthBucket(NamedTuple):
    """Power-of-2 length-bucketed 2D scatter/gather indexing for row-isolated cumulative kernels."""

    g_idx: NDArray[np.int64]
    width: int
    rows: NDArray[np.intp]
    cols: NDArray[np.int64]
    flat_idx: NDArray[np.int64]
    last_cols: NDArray[np.int64]
    valid_mask: NDArray[np.bool_]


def _iter_length_buckets(
    multi_idx: NDArray[np.int64],
    starts: NDArray[np.int64],
    counts: NDArray[np.int64],
    *,
    max_elems: int = _BUCKET_MAX_ELEMS,
) -> Iterator[_LengthBucket]:
    """Yield power-of-2 2D length buckets for ``multi_idx`` capped at ``max_elems`` padded entries."""
    if multi_idx.size == 0:
        return
    multi_counts = counts[multi_idx]
    bkt_keys = np.frexp((multi_counts - 1).astype(np.float64))[1].astype(np.int64, copy=False)
    ord_b = np.argsort(bkt_keys, kind="mergesort")
    s_keys = bkt_keys[ord_b]
    b_starts, b_stops = _sorted_run_spans(s_keys)

    for bs, be in zip(b_starts.tolist(), b_stops.tolist(), strict=True):
        width = 1 << int(s_keys[bs])
        rows_per_chunk = max(1, max_elems // width)
        for sub_start in range(bs, be, rows_per_chunk):
            sub_stop = min(sub_start + rows_per_chunk, be)
            g_idx = multi_idx[ord_b[sub_start:sub_stop]]
            g_starts = starts[g_idx]
            g_counts = counts[g_idx]
            n_rows = g_idx.shape[0]
            total = int(g_counts.sum())
            rows = np.repeat(np.arange(n_rows, dtype=np.intp), g_counts)
            grp_offsets = np.empty(n_rows, dtype=np.int64)
            grp_offsets[0] = 0
            if n_rows > 1:
                np.cumsum(g_counts[:-1], out=grp_offsets[1:])
            cols = np.arange(total, dtype=np.int64) - np.repeat(grp_offsets, g_counts)
            flat_idx = np.repeat(g_starts, g_counts) + cols
            last_cols = (g_counts - 1).astype(np.int64, copy=False)
            valid_mask = np.arange(width, dtype=np.int64)[None, :] < g_counts[:, None]
            yield _LengthBucket(g_idx, width, rows, cols, flat_idx, last_cols, valid_mask)


def _compute_bucket_band_metrics(
    bkt: _LengthBucket,
    flux_s: NDArray[np.float64],
    err_s: NDArray[np.float64],
    mjd_s: NDArray[np.float64],
) -> tuple[tuple[NDArray[np.float64], ...], NDArray[np.int64]]:
    """Compute strictly row-isolated 2D cumulative 8-metric band summaries for one length bucket."""
    n_rows, width = bkt.g_idx.shape[0], bkt.width
    mat_flux = np.zeros((n_rows, width), dtype=np.float64)
    mat_err = np.zeros((n_rows, width), dtype=np.float64)
    mat_mjd = np.zeros((n_rows, width), dtype=np.float64)
    mat_flux[bkt.rows, bkt.cols] = flux_s[bkt.flat_idx]
    mat_err[bkt.rows, bkt.cols] = err_s[bkt.flat_idx]
    mat_mjd[bkt.rows, bkt.cols] = mjd_s[bkt.flat_idx]

    w_arr = np.where(bkt.valid_mask, 1.0 / np.where(bkt.valid_mask, mat_err * mat_err, 1.0), 0.0)
    cum_w = np.cumsum(w_arr, axis=1)
    cum_fw = np.cumsum(mat_flux * w_arr, axis=1)
    valid_w = np.isfinite(cum_w) & (cum_w > 0.0)
    safe_w = np.where(valid_w, cum_w, 1.0)
    cum_mean = np.where(valid_w, cum_fw / safe_w, np.nan)
    cum_mean_err = np.where(valid_w, 1.0 / np.sqrt(safe_w), np.nan)
    cum_mean[:, 0] = mat_flux[:, 0]
    cum_mean_err[:, 0] = mat_err[:, 0]

    n_col = np.arange(1, width + 1, dtype=np.float64)[None, :]
    df_shift = np.where(bkt.valid_mask, mat_flux - mat_flux[:, 0:1], 0.0)
    s1 = np.cumsum(df_shift, axis=1)
    s2 = np.cumsum(df_shift * df_shift, axis=1)
    var_num = np.maximum(0.0, s2 - (s1 * s1) / n_col)
    cum_sigma = np.sqrt(var_num / np.maximum(1.0, n_col - 1.0))
    cum_sigma[:, 0] = np.nan

    mat_fmin = np.where(bkt.valid_mask, mat_flux, np.inf)
    mat_fmax = np.where(bkt.valid_mask, mat_flux, -np.inf)
    cum_min = np.minimum.accumulate(mat_fmin, axis=1)
    cum_max = np.maximum.accumulate(mat_fmax, axis=1)

    mat_slope = np.full((n_rows, width), -np.inf, dtype=np.float64)
    dt = mat_mjd[:, 1:] - mat_mjd[:, :-1]
    df_step = mat_flux[:, 1:] - mat_flux[:, :-1]
    pos_dt = bkt.valid_mask[:, 1:] & (dt > 0.0)
    mat_slope[:, 1:] = np.where(pos_dt, df_step / np.where(pos_dt, dt, 1.0), -np.inf)
    cum_slope_raw = np.maximum.accumulate(mat_slope, axis=1)
    cum_slope = np.where(np.isneginf(cum_slope_raw), np.nan, cum_slope_raw)

    cum_err_mean = np.cumsum(mat_err, axis=1) / n_col
    cum_err_mean[:, 0] = mat_err[:, 0]

    ndata = np.broadcast_to(np.arange(1, width + 1, dtype=np.int64), (n_rows, width))
    return (
        (cum_mean, cum_mean_err, cum_sigma, cum_min, cum_max, cum_slope, cum_err_mean),
        ndata,
    )


def _compute_band_summaries_bucketed(
    obj_pos: NDArray[np.int64],
    band_idx: NDArray[np.int64],
    flux: NDArray[np.float64],
    fluxerr: NDArray[np.float64],
    mjd: NDArray[np.float64],
    *,
    n_obj: int,
    n_bands: int,
) -> tuple[tuple[NDArray[np.float64], ...], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """Compute cumulative per-detection and final per-object band summaries via 2D length buckets."""
    n_det = obj_pos.shape[0]
    det_floats = tuple(np.full(n_det, np.nan, dtype=np.float64) for _ in range(7))
    det_ndata = np.zeros(n_det, dtype=np.int64)
    obj_floats = np.full((n_obj, n_bands, 7), np.nan, dtype=np.float64)
    obj_ndata = np.zeros((n_obj, n_bands), dtype=np.int64)

    group_key = obj_pos * n_bands + band_idx
    order = np.argsort(group_key, kind="mergesort")
    s_keys = group_key[order]
    flux_s = flux[order]
    err_s = fluxerr[order]
    mjd_s = mjd[order]

    starts, stops = _sorted_run_spans(s_keys)
    counts = stops - starts
    grp_keys = s_keys[starts]
    grp_obj = grp_keys // n_bands
    grp_band = grp_keys % n_bands

    single_idx = np.flatnonzero(counts == 1).astype(np.int64, copy=False)
    multi_idx = np.flatnonzero(counts >= 2).astype(np.int64, copy=False)
    if single_idx.size > 0:
        s_pos = starts[single_idx]
        orig_s = order[s_pos]
        f0 = flux_s[s_pos]
        e0 = err_s[s_pos]
        det_floats[0][orig_s] = f0
        det_floats[1][orig_s] = e0
        det_floats[3][orig_s] = f0
        det_floats[4][orig_s] = f0
        det_floats[6][orig_s] = e0
        det_ndata[orig_s] = 1

        so, sb = grp_obj[single_idx], grp_band[single_idx]
        obj_floats[so, sb, 0] = f0
        obj_floats[so, sb, 1] = e0
        obj_floats[so, sb, 3] = f0
        obj_floats[so, sb, 4] = f0
        obj_floats[so, sb, 6] = e0
        obj_ndata[so, sb] = 1

    for bkt in _iter_length_buckets(multi_idx, starts, counts, max_elems=_SUMMARY_BUCKET_MAX_ELEMS):
        mats, ndata_mat = _compute_bucket_band_metrics(bkt, flux_s, err_s, mjd_s)
        orig_rows = order[bkt.flat_idx]
        det_ndata[orig_rows] = ndata_mat[bkt.rows, bkt.cols]
        go, gb = grp_obj[bkt.g_idx], grp_band[bkt.g_idx]
        m_arange = np.arange(bkt.g_idx.shape[0], dtype=np.intp)
        obj_ndata[go, gb] = ndata_mat[m_arange, bkt.last_cols]
        for f_i, mat in enumerate(mats):
            det_floats[f_i][orig_rows] = mat[bkt.rows, bkt.cols]
            obj_floats[go, gb, f_i] = mat[m_arange, bkt.last_cols]

    return det_floats, det_ndata, obj_floats, obj_ndata


def _band_summary_changed(old: _BandSummary, new: _BandSummary) -> bool:
    """Return True if two 8-tuple band summaries differ (treating ``NaN == NaN``)."""
    if old[_BAND_NDATA_INDEX] != new[_BAND_NDATA_INDEX]:
        return True
    for idx in _BAND_FLOAT_INDICES:
        a, b = old[idx], new[idx]
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            return True
    return False


def _validate_expand_inputs(frame: Any, bands: Sequence[str] | None) -> tuple[str, ...]:
    """Validate ``expand_object_state`` inputs and return ordered band names."""
    if not isinstance(frame, NestedFrame):
        raise TypeError(f"frame must be a NestedFrame, got {type(frame).__name__}.")
    for nested_col in ("lightcurve", "band_updates"):
        if nested_col not in frame.columns or not isinstance(frame[nested_col].dtype, NestedDtype):
            raise ValueError(f"frame must contain nested column {nested_col!r} with NestedDtype.")

    if bands is None:
        col_set = set(frame.columns)
        inferred: list[str] = []
        suffix = "_flux_mean"
        for col in frame.columns:
            if isinstance(col, str) and col.endswith(suffix):
                prefix = col[: -len(suffix)]
                if prefix and all(f"{prefix}_{m}" in col_set for m in BAND_FLUX_METRICS):
                    inferred.append(prefix)
        resolved = tuple(dict.fromkeys(inferred))
        if not resolved:
            raise ValueError(
                "Could not infer bands from top-level '{band}_flux_*' columns; pass bands explicitly."
            )
    else:
        resolved = _normalize_bands(bands)

    lc_subcols = set(frame["lightcurve"].nest.columns)
    missing_lc = [c for c in _REQUIRED_LC_COLS if c not in lc_subcols]
    if missing_lc:
        raise ValueError(f"lightcurve is missing required ObjectUpdate delta subcolumn(s): {missing_lc}.")
    bu_subcols = set(frame["band_updates"].nest.columns)
    missing_bu = [c for c in _REQUIRED_BU_COLS if c not in bu_subcols]
    if missing_bu:
        raise ValueError(f"band_updates is missing required subcolumn(s): {missing_bu}.")
    return resolved


def _flatten_nonnull_nested(ser: NestedSeries, cols: tuple[str, ...]) -> pd.DataFrame:
    """Flatten selected subcolumns of non-null parent cells in ``ser``."""
    na = ser.isna().to_numpy(dtype=np.bool_)
    target = ser.iloc[~na] if bool(na.any()) else ser
    return target.nest.to_flat(columns=list(cols))


def _extract_nonnull_obs_idx(ser: pd.Series, *, table: str) -> NDArray[np.int64]:
    """Extract non-null ``obs_idx`` values as ``int64``, raising ``ValueError`` if any are missing."""
    if bool(ser.isna().any()):
        raise ValueError(f"{table} contains missing obs_idx values.")
    return ser.to_numpy(dtype=np.int64)


def _map_filters_to_band_idx(
    ser: pd.Series,
    band_to_idx: Mapping[str, int],
    *,
    table: str,
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """Validate non-null filter strings and map them to integer band indices."""
    if bool(ser.isna().any()):
        raise ValueError(f"{table} contains missing filter values outside configured bands.")
    raw = ser.to_numpy(dtype=object)
    try:
        idx_list = [band_to_idx[v] for v in raw]
    except KeyError:
        unknown = sorted({str(v) for v in raw if v not in band_to_idx})
        raise ValueError(
            f"{table} contains filter(s) {unknown} outside configured bands {tuple(band_to_idx)}."
        ) from None
    return raw, np.asarray(idx_list, dtype=np.int64)


def _build_empty_object_state_series(
    offsets: NDArray[np.int64],
    bands: tuple[str, ...],
    index: pd.Index,
) -> NestedSeries:
    """Build an empty-alert ``object_state`` ``NestedSeries`` with the exact pinned Arrow schema."""
    ei = pa.array([], type=pa.int64())
    ef = pa.array([], type=pa.float64())
    es = pa.array([], type=pa.string())
    arrays: list[pa.Array] = [ei, ef, es, ef, ef, ef, ef, ei, ef, ef]
    for _ in bands:
        for _, dt in _BAND_FLUX_SPECS:
            arrays.append(ei if dt == pd.Int64Dtype() else ef)
    return _make_nested_series(offsets, arrays, _object_state_names(bands), index=index, name="object_state")


def _extract_flat_alerts(lc_alerts: pd.DataFrame, band_to_idx: Mapping[str, int]) -> _FlatAlerts:
    """Extract flat alert NumPy arrays from filtered ``lightcurve`` alert rows."""
    filt, band_idx = _map_filters_to_band_idx(lc_alerts["filter"], band_to_idx, table="lightcurve")
    bfloats = np.column_stack(
        [lc_alerts[c].to_numpy(dtype=np.float64, na_value=np.nan) for c in _LC_BAND_FLOAT_COLS]
    )
    return _FlatAlerts(
        obs=_extract_nonnull_obs_idx(lc_alerts["obs_idx"], table="lightcurve"),
        mjd=lc_alerts["mjd"].to_numpy(dtype=np.float64, na_value=np.nan),
        filt=filt,
        band_idx=band_idx,
        ra=lc_alerts["obj_ra"].to_numpy(dtype=np.float64, na_value=np.nan),
        dec=lc_alerts["obj_dec"].to_numpy(dtype=np.float64, na_value=np.nan),
        ra_err=lc_alerts["obj_ra_err"].to_numpy(dtype=np.float64, na_value=np.nan),
        dec_err=lc_alerts["obj_dec_err"].to_numpy(dtype=np.float64, na_value=np.nan),
        ndet=lc_alerts["obj_n_detections"].to_numpy(dtype=np.int64, na_value=0),
        ndet_na=lc_alerts["obj_n_detections"].isna().to_numpy(dtype=np.bool_),
        bfloats=bfloats,
        bndata=lc_alerts["band_flux_ndata"].to_numpy(dtype=np.int64, na_value=0),
        bndata_na=lc_alerts["band_flux_ndata"].isna().to_numpy(dtype=np.bool_),
    )


def _extract_band_updates_flat(
    bu_series: NestedSeries,
    bu_offsets: NDArray[np.int64],
    band_to_idx: Mapping[str, int],
) -> _FlatBandUpdates | None:
    """Flatten required ``band_updates`` subcolumns into contiguous NumPy arrays, or ``None`` if empty."""
    if int(bu_offsets[-1]) == 0:
        return None
    bu_flat = _flatten_nonnull_nested(bu_series, _REQUIRED_BU_COLS)
    _, band_idx = _map_filters_to_band_idx(bu_flat["filter"], band_to_idx, table="band_updates")
    bfloats = np.column_stack(
        [bu_flat[m].to_numpy(dtype=np.float64, na_value=np.nan) for m in BAND_FLUX_FLOAT_METRICS]
    )
    return _FlatBandUpdates(
        obs=_extract_nonnull_obs_idx(bu_flat["obs_idx"], table="band_updates"),
        band_idx=band_idx,
        bfloats=bfloats,
        bndata=bu_flat["flux_ndata"].to_numpy(dtype=np.int64, na_value=0),
        bndata_na=bu_flat["flux_ndata"].isna().to_numpy(dtype=np.bool_),
    )


def _reorder_alert_span(alerts: _FlatAlerts, start: int, end: int, order: NDArray[np.intp]) -> _FlatAlerts:
    """Ensure writable buffers and reorder slice ``[start, end)`` across all flat alert arrays."""
    writable = _FlatAlerts._make(arr if arr.flags.writeable else np.array(arr, copy=True) for arr in alerts)
    for arr in writable:
        arr[start:end] = arr[start:end][order]
    return writable


def _replay_alert_states(
    alerts: _FlatAlerts,
    out_offsets: NDArray[np.int64],
    bu: _FlatBandUpdates | None,
    bu_offsets: NDArray[np.int64],
    n_bands: int,
) -> tuple[_FlatAlerts, NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.bool_]]:
    """Forward-replay per-alert band deltas and ``band_updates`` into contiguous alert-major buffers."""
    total_alerts = int(out_offsets[-1])
    out_first_mjd = np.empty(total_alerts, dtype=np.float64)
    out_band_floats = np.empty((total_alerts, n_bands, 7), dtype=np.float64)
    out_band_ndata = np.empty((total_alerts, n_bands), dtype=np.int64)
    out_band_ndata_na = np.zeros((total_alerts, n_bands), dtype=np.bool_)

    n_obj = out_offsets.shape[0] - 1
    for i in range(n_obj):
        s, e = int(out_offsets[i]), int(out_offsets[i + 1])
        if e == s:
            continue
        if e - s > 1:
            m_sl = alerts.mjd[s:e]
            o_sl = alerts.obs[s:e]
            if not bool(np.all((m_sl[1:] > m_sl[:-1]) | ((m_sl[1:] == m_sl[:-1]) & (o_sl[1:] >= o_sl[:-1])))):
                alerts = _reorder_alert_span(alerts, s, e, np.lexsort((o_sl, m_sl)))

        out_first_mjd[s:e] = alerts.mjd[s]
        cur_f = np.full((n_bands, 7), np.nan, dtype=np.float64)
        cur_n = np.zeros(n_bands, dtype=np.int64)
        cur_na = np.zeros(n_bands, dtype=np.bool_)

        bu_map: dict[int, list[int]] | None = None
        if bu is not None:
            bs, be = int(bu_offsets[i]), int(bu_offsets[i + 1])
            if be > bs:
                bu_map = {}
                for r in range(bs, be):
                    bu_map.setdefault(int(bu.obs[r]), []).append(r)

        for k in range(s, e):
            b = int(alerts.band_idx[k])
            cur_f[b] = alerts.bfloats[k]
            cur_n[b] = alerts.bndata[k]
            cur_na[b] = alerts.bndata_na[k]
            if bu_map is not None:
                rows = bu_map.get(int(alerts.obs[k]))
                if rows is not None:
                    assert bu is not None
                    for r in rows:
                        bb = int(bu.band_idx[r])
                        cur_f[bb] = bu.bfloats[r]
                        cur_n[bb] = bu.bndata[r]
                        cur_na[bb] = bu.bndata_na[r]
            out_band_floats[k] = cur_f
            out_band_ndata[k] = cur_n
            out_band_ndata_na[k] = cur_na

    return alerts, out_first_mjd, out_band_floats, out_band_ndata, out_band_ndata_na


def _pack_object_state_series(
    alerts: _FlatAlerts,
    out_offsets: NDArray[np.int64],
    out_first_mjd: NDArray[np.float64],
    out_band_floats: NDArray[np.float64],
    out_band_ndata: NDArray[np.int64],
    out_band_ndata_na: NDArray[np.bool_],
    bands: tuple[str, ...],
    index: pd.Index,
) -> NestedSeries:
    """Pack replayed alert arrays into a single PyArrow-backed ``object_state`` ``NestedSeries``."""
    arrays: list[pa.Array] = [
        pa.array(alerts.obs, type=pa.int64()),
        pa.array(alerts.mjd, type=pa.float64(), from_pandas=True),
        pa.array(alerts.filt, type=pa.string()),
        pa.array(alerts.ra, type=pa.float64(), from_pandas=True),
        pa.array(alerts.dec, type=pa.float64(), from_pandas=True),
        pa.array(alerts.ra_err, type=pa.float64(), from_pandas=True),
        pa.array(alerts.dec_err, type=pa.float64(), from_pandas=True),
        pa.array(alerts.ndet, type=pa.int64(), mask=alerts.ndet_na if bool(alerts.ndet_na.any()) else None),
        pa.array(out_first_mjd, type=pa.float64(), from_pandas=True),
        pa.array(alerts.mjd, type=pa.float64(), from_pandas=True),
    ]
    for b_i in range(len(bands)):
        f_i = 0
        for _, dt in _BAND_FLUX_SPECS:
            if dt == pd.Int64Dtype():
                n_col = np.ascontiguousarray(out_band_ndata[:, b_i])
                na_col = np.ascontiguousarray(out_band_ndata_na[:, b_i])
                arrays.append(pa.array(n_col, type=pa.int64(), mask=na_col if bool(na_col.any()) else None))
            else:
                f_col = np.ascontiguousarray(out_band_floats[:, b_i, f_i])
                arrays.append(pa.array(f_col, type=pa.float64(), from_pandas=True))
                f_i += 1
    return _make_nested_series(
        out_offsets, arrays, _object_state_names(bands), index=index, name="object_state"
    )


def expand_object_state(
    frame: NestedFrame,
    *,
    bands: Sequence[str] | None = None,
) -> NestedFrame:
    """Reconstruct the full per-alert ``DIAObject`` snapshot table for an LSST catalog.

    Parameters
    ----------
    frame : nested_pandas.NestedFrame
        Emulated LSST output catalog (blinded or unblinded; ``truth`` is not required)
        containing nested ``lightcurve`` and ``band_updates`` columns produced by
        chronological :class:`~emulynx.surveys.lsst.ObjectUpdate` execution.
    bands : sequence of str, optional
        Ordered band names whose ``{band}_flux_*`` columns are reconstructed. When
        ``None`` (default), inferred in column order from top-level ``{band}_flux_mean``
        columns on ``frame``.

    Returns
    -------
    nested_pandas.NestedFrame
        Shallow copy of ``frame`` (preserving ``frame.index``, including custom or
        duplicate indices, and never mutating ``frame``) with an added (or replaced)
        nested ``object_state`` column. Each object's ``object_state`` sub-table has
        one row per alert (``lightcurve.detected == True``) in chronological
        ``(mjd, obs_idx)`` order, carrying keys ``obs_idx``, ``mjd`` [d], ``filter``
        plus the full ``DIAObject`` record (``ra`` [deg], ``dec`` [deg],
        ``ra_err`` [arcsec], ``dec_err`` [arcsec], ``n_detections``, ``first_mjd`` [d],
        ``last_mjd`` [d], and ``{band}_flux_*`` [nJy / nJy/d] for every band in
        ``bands``).

    Raises
    ------
    TypeError
        If ``frame`` is not a ``NestedFrame``.
    ValueError
        If required ``lightcurve`` or ``band_updates`` columns/subcolumns are missing,
        if ``bands`` cannot be inferred or is invalid, or if an alert or ``band_updates``
        row has a missing ``obs_idx`` or references a filter outside ``bands``.

    Notes
    -----
    Exact reconstruction assumes each alert row carries contemporaneous
    ``ObjectUpdate`` deltas (the standard alert-pipeline contract). If an alert row
    comes from an unassociated promoted detection (missing ``obj_n_detections`` or
    ``band_flux_ndata``), null counts are propagated as Arrow ``null`` rather than
    retroactively reconstructed.
    """
    resolved_bands = _validate_expand_inputs(frame, bands)
    out = frame.copy(deep=False)
    n_obj = len(frame)

    lc_lens = np.asarray(frame["lightcurve"].array.list_lengths, dtype=np.int64)
    bu_lens = np.asarray(frame["band_updates"].array.list_lengths, dtype=np.int64)
    lc_offsets = np.zeros(n_obj + 1, dtype=np.int64)
    np.cumsum(lc_lens, out=lc_offsets[1:])
    bu_offsets = np.zeros(n_obj + 1, dtype=np.int64)
    np.cumsum(bu_lens, out=bu_offsets[1:])

    band_to_idx = {b: i for i, b in enumerate(resolved_bands)}
    bu = _extract_band_updates_flat(frame["band_updates"], bu_offsets, band_to_idx)
    if int(lc_offsets[-1]) == 0:
        out["object_state"] = _build_empty_object_state_series(
            np.zeros(n_obj + 1, dtype=np.int64), resolved_bands, out.index
        )
        return out

    lc_flat = _flatten_nonnull_nested(frame["lightcurve"], _REQUIRED_LC_COLS)
    det_mask = lc_flat["detected"].fillna(False).to_numpy(dtype=np.bool_)
    det_cumsum = np.zeros(det_mask.size + 1, dtype=np.int64)
    np.cumsum(det_mask, out=det_cumsum[1:])
    out_offsets = det_cumsum[lc_offsets]
    if int(out_offsets[-1]) == 0:
        out["object_state"] = _build_empty_object_state_series(out_offsets, resolved_bands, out.index)
        return out

    alerts = _extract_flat_alerts(lc_flat.loc[det_mask], band_to_idx)
    alerts, out_first_mjd, out_band_floats, out_band_ndata, out_band_ndata_na = _replay_alert_states(
        alerts, out_offsets, bu, bu_offsets, len(resolved_bands)
    )
    out["object_state"] = _pack_object_state_series(
        alerts,
        out_offsets,
        out_first_mjd,
        out_band_floats,
        out_band_ndata,
        out_band_ndata_na,
        resolved_bands,
        out.index,
    )
    return out
