"""Unit and reconstruction tests for LSST per-band flux summaries and expand_object_state."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from nested_pandas import NestedDtype, NestedFrame

from emulynx.schema import _make_nested_series
from emulynx.surveys.lsst import expand_object_state
from emulynx.surveys.lsst.summaries import (
    _EMPTY_BAND_SUMMARY,
    BAND_FLUX_FLOAT_METRICS,
    BAND_FLUX_METRICS,
    BAND_UPDATES_SUBCOLUMNS,
    LSST_BANDS,
    OBJECT_DELTA_DET_COLUMNS,
    _band_summary_changed,
    _compute_band_summary,
    _normalize_bands,
)


def _make_synthetic_lsst_frame(
    rows: list[dict[str, Any]],
    *,
    bands: tuple[str, ...] = LSST_BANDS,
    index: pd.Index | None = None,
    include_top_band_cols: bool = True,
    null_lc_rows: set[int] | None = None,
    null_bu_rows: set[int] | None = None,
    drop_lc_cols: set[str] | None = None,
    drop_bu_cols: set[str] | None = None,
    extra_lc_col: bool = False,
) -> NestedFrame:
    """Construct a synthetic LSST output NestedFrame for expand_object_state unit tests."""
    n_obj = len(rows)
    idx = pd.RangeIndex(n_obj) if index is None else index
    top_data: dict[str, Any] = {
        "object_id": pd.Series(list(range(n_obj)), dtype=np.int64, index=idx),
        "ra": pd.Series([10.0] * n_obj, dtype=np.float64, index=idx),
        "dec": pd.Series([0.0] * n_obj, dtype=np.float64, index=idx),
        "ra_err": pd.Series([0.05] * n_obj, dtype=np.float64, index=idx),
        "dec_err": pd.Series([0.05] * n_obj, dtype=np.float64, index=idx),
        "n_detections": pd.Series([1] * n_obj, dtype=np.int64, index=idx),
        "first_mjd": pd.Series([60000.0] * n_obj, dtype=np.float64, index=idx),
        "last_mjd": pd.Series([60000.0] * n_obj, dtype=np.float64, index=idx),
    }
    if include_top_band_cols:
        for b in bands:
            for m in BAND_FLUX_METRICS:
                if m == "flux_ndata":
                    top_data[f"{b}_{m}"] = pd.Series(pd.array([0] * n_obj, dtype=pd.Int64Dtype()), index=idx)
                else:
                    top_data[f"{b}_{m}"] = pd.Series(np.full(n_obj, np.nan, dtype=np.float64), index=idx)

    nf = NestedFrame(top_data, index=idx)

    # Pack lightcurve nested column
    lc_offsets = np.zeros(n_obj + 1, dtype=np.int64)
    lc_flat: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        items = [] if (null_lc_rows and i in null_lc_rows) else list(r.get("lightcurve", []))
        lc_flat.extend(items)
        lc_offsets[i + 1] = lc_offsets[i] + len(items)

    lc_schema: list[tuple[str, pa.DataType]] = [
        ("mjd", pa.float64()),
        ("filter", pa.string()),
        ("obs_idx", pa.int64()),
        ("detected", pa.bool_()),
        ("obj_ra", pa.float64()),
        ("obj_dec", pa.float64()),
        ("obj_ra_err", pa.float64()),
        ("obj_dec_err", pa.float64()),
        ("obj_n_detections", pa.int64()),
        ("band_flux_mean", pa.float64()),
        ("band_flux_mean_err", pa.float64()),
        ("band_flux_ndata", pa.int64()),
        ("band_flux_sigma", pa.float64()),
        ("band_flux_min", pa.float64()),
        ("band_flux_max", pa.float64()),
        ("band_flux_max_slope", pa.float64()),
        ("band_flux_err_mean", pa.float64()),
    ]
    if extra_lc_col:
        lc_schema.append(("unused_blob", pa.string()))
    if drop_lc_cols:
        lc_schema = [(k, t) for k, t in lc_schema if k not in drop_lc_cols]

    lc_arrays: list[pa.Array] = []
    lc_names: list[str] = []
    for col, pt in lc_schema:
        lc_names.append(col)
        vals = [row.get(col) for row in lc_flat]
        if pa.types.is_floating(pt):
            arr = pa.array(
                [None if v is None or v is pd.NA else float(v) for v in vals], type=pt, from_pandas=True
            )
        elif pa.types.is_integer(pt):
            arr = pa.array([None if v is None or v is pd.NA else int(v) for v in vals], type=pt)
        elif pa.types.is_boolean(pt):
            arr = pa.array([None if v is None or v is pd.NA else bool(v) for v in vals], type=pt)
        else:
            arr = pa.array([None if v is None or v is pd.NA else str(v) for v in vals], type=pt)
        lc_arrays.append(arr)

    if null_lc_rows:
        mask = pa.array([i in null_lc_rows for i in range(n_obj)], type=pa.bool_())
        struct_arr = pa.StructArray.from_arrays(
            [pa.LargeListArray.from_arrays(lc_offsets, a) for a in lc_arrays], names=lc_names, mask=mask
        )
        nf["lightcurve"] = pd.Series(
            struct_arr, dtype=NestedDtype(struct_arr.type), index=idx, name="lightcurve"
        )
    else:
        nf["lightcurve"] = _make_nested_series(lc_offsets, lc_arrays, lc_names, index=idx, name="lightcurve")

    # Pack band_updates nested column
    bu_offsets = np.zeros(n_obj + 1, dtype=np.int64)
    bu_flat: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        items = [] if (null_bu_rows and i in null_bu_rows) else list(r.get("band_updates", []))
        bu_flat.extend(items)
        bu_offsets[i + 1] = bu_offsets[i] + len(items)

    bu_schema: list[tuple[str, pa.DataType]] = [
        (
            col,
            pa.int64()
            if col in ("obs_idx", "flux_ndata")
            else (pa.string() if col == "filter" else pa.float64()),
        )
        for col, _ in BAND_UPDATES_SUBCOLUMNS
    ]
    if drop_bu_cols:
        bu_schema = [(k, t) for k, t in bu_schema if k not in drop_bu_cols]

    bu_arrays: list[pa.Array] = []
    bu_names: list[str] = []
    for col, pt in bu_schema:
        bu_names.append(col)
        vals = [row.get(col) for row in bu_flat]
        if pa.types.is_floating(pt):
            arr = pa.array(
                [None if v is None or v is pd.NA else float(v) for v in vals], type=pt, from_pandas=True
            )
        elif pa.types.is_integer(pt):
            arr = pa.array([None if v is None or v is pd.NA else int(v) for v in vals], type=pt)
        else:
            arr = pa.array([None if v is None or v is pd.NA else str(v) for v in vals], type=pt)
        bu_arrays.append(arr)

    if null_bu_rows:
        mask = pa.array([i in null_bu_rows for i in range(n_obj)], type=pa.bool_())
        struct_arr = pa.StructArray.from_arrays(
            [pa.LargeListArray.from_arrays(bu_offsets, a) for a in bu_arrays], names=bu_names, mask=mask
        )
        nf["band_updates"] = pd.Series(
            struct_arr, dtype=NestedDtype(struct_arr.type), index=idx, name="band_updates"
        )
    else:
        nf["band_updates"] = _make_nested_series(
            bu_offsets, bu_arrays, bu_names, index=idx, name="band_updates"
        )

    return nf


def test_normalize_bands_validation() -> None:
    """_normalize_bands accepts ordered string sequences and rejects invalid inputs."""
    assert LSST_BANDS == ("u", "g", "r", "i", "z", "y")
    assert len(BAND_FLUX_METRICS) == 8
    assert len(BAND_FLUX_FLOAT_METRICS) == 7
    assert len(OBJECT_DELTA_DET_COLUMNS) == 11
    assert len(BAND_UPDATES_SUBCOLUMNS) == 11

    assert _normalize_bands(["g", "r"]) == ("g", "r")
    assert _normalize_bands(LSST_BANDS) == LSST_BANDS
    assert _normalize_bands(("lsst_r",)) == ("lsst_r",)

    for bad in (
        (),
        [],
        ("r", "r"),
        ("g", "r", "g"),
        "ugrizy",
        b"rg",
        "",
        ("",),
        ("   ",),
        [1, "r"],
        None,
        {"r": 1},
    ):
        with pytest.raises(ValueError):
            _normalize_bands(bad)  # type: ignore[arg-type]


def test_compute_band_summary_analytic_oracles() -> None:
    """_compute_band_summary matches hand-derived LSST plugin formulas for N=0, N=1, and N=4 series."""
    # N = 0 empty fast path
    s0 = _compute_band_summary(
        np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    )
    assert s0[2] == 0
    assert not _band_summary_changed(s0, _EMPTY_BAND_SUMMARY)
    for idx in (0, 1, 3, 4, 5, 6, 7):
        assert math.isnan(s0[idx])

    # N = 1 valid fast path
    s1 = _compute_band_summary(
        np.array([125.5], dtype=np.float64),
        np.array([8.25], dtype=np.float64),
        np.array([60000.0], dtype=np.float64),
    )
    assert s1[0] == pytest.approx(125.5, rel=1e-12)
    assert s1[1] == pytest.approx(8.25, rel=1e-12)
    assert s1[2] == 1
    assert math.isnan(s1[3])
    assert s1[4] == pytest.approx(125.5, rel=1e-12)
    assert s1[5] == pytest.approx(125.5, rel=1e-12)
    assert math.isnan(s1[6])
    assert s1[7] == pytest.approx(8.25, rel=1e-12)

    # N = 4 heterogeneous errors with brightening max slope
    flux = np.array([100.0, 260.0, 180.0, 220.0], dtype=np.float64)
    ferr = np.array([10.0, 20.0, 5.0, 25.0], dtype=np.float64)
    mjd = np.array([60000.0, 60004.0, 60006.0, 60010.0], dtype=np.float64)

    w = 1.0 / (ferr**2)
    exp_mean = float(np.sum(flux * w) / np.sum(w))
    exp_mean_err = float(1.0 / math.sqrt(float(np.sum(w))))
    exp_sigma = float(np.std(flux, ddof=1))
    exp_min, exp_max = 100.0, 260.0
    # Consecutive slopes: (260-100)/4 = +40.0, (180-260)/2 = -40.0, (220-180)/4 = +10.0 -> max = +40.0
    exp_slope = 40.0
    exp_err_mean = float(np.mean(ferr))

    s4 = _compute_band_summary(flux, ferr, mjd)
    assert s4[2] == 4
    for got, exp in zip(
        (s4[0], s4[1], s4[3], s4[4], s4[5], s4[6], s4[7]),
        (exp_mean, exp_mean_err, exp_sigma, exp_min, exp_max, exp_slope, exp_err_mean),
        strict=True,
    ):
        assert got == pytest.approx(exp, rel=1e-12, abs=1e-12)

    # Unsorted MJD input produces identical summary
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    s4_unsorted = _compute_band_summary(flux[perm], ferr[perm], mjd[perm])
    assert s4_unsorted[2] == s4[2]
    for idx in (0, 1, 3, 4, 5, 6, 7):
        assert s4_unsorted[idx] == pytest.approx(s4[idx], rel=1e-12, abs=1e-12)

    # Purely fading series: signed max slope is least negative, NOT max(abs(slope))
    f_fade = np.array([300.0, 200.0, 180.0, 20.0], dtype=np.float64)
    e_fade = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    t_fade = np.array([60000.0, 60010.0, 60020.0, 60030.0], dtype=np.float64)
    # Consecutive slopes: -10.0, -2.0, -16.0 -> signed max = -2.0
    s_fade = _compute_band_summary(f_fade, e_fade, t_fade)
    assert s_fade[6] == pytest.approx(-2.0, rel=1e-12)


def test_compute_band_summary_mixed_validity_and_equal_mjd() -> None:
    """Mixed NaN/non-positive errors mask independently per metric and equal MJDs warn-free skip dt==0."""
    # N = 1 with finite flux and NaN fluxerr -> ndata=0, mean/mean_err/err_mean NaN, min=max=100
    s_nan_e = _compute_band_summary(
        np.array([100.0], dtype=np.float64),
        np.array([np.nan], dtype=np.float64),
        np.array([60000.0], dtype=np.float64),
    )
    assert s_nan_e[2] == 0
    assert math.isnan(s_nan_e[0]) and math.isnan(s_nan_e[1]) and math.isnan(s_nan_e[3])
    assert s_nan_e[4] == 100.0 and s_nan_e[5] == 100.0
    assert math.isnan(s_nan_e[6]) and math.isnan(s_nan_e[7])

    # N = 1 with NaN flux and finite fluxerr -> err_mean=5.0, flux metrics NaN, ndata=0
    s_nan_f = _compute_band_summary(
        np.array([np.nan], dtype=np.float64),
        np.array([5.0], dtype=np.float64),
        np.array([60000.0], dtype=np.float64),
    )
    assert s_nan_f[2] == 0 and s_nan_f[7] == 5.0
    for idx in (0, 1, 3, 4, 5, 6):
        assert math.isnan(s_nan_f[idx])

    # N = 3: row0 fluxerr<=0, row1 flux=NaN, row2 valid
    flux_m = np.array([100.0, np.nan, 160.0], dtype=np.float64)
    ferr_m = np.array([0.0, 20.0, 10.0], dtype=np.float64)
    mjd_m = np.array([60000.0, 60005.0, 60010.0], dtype=np.float64)
    sm = _compute_band_summary(flux_m, ferr_m, mjd_m)
    assert sm[2] == 1
    assert sm[0] == pytest.approx(160.0, rel=1e-12)
    assert sm[1] == pytest.approx(10.0, rel=1e-12)
    assert sm[3] == pytest.approx(float(np.std([100.0, 160.0], ddof=1)), rel=1e-12)
    assert sm[4] == 100.0 and sm[5] == 160.0
    assert sm[6] == pytest.approx((160.0 - 100.0) / 10.0, rel=1e-12)
    assert sm[7] == pytest.approx((0.0 + 20.0 + 10.0) / 3.0, rel=1e-12)

    # Negative fluxerr & +inf fluxerr excluded from weighted mean/ndata
    flux_neg = np.array([50.0, 80.0], dtype=np.float64)
    ferr_neg = np.array([-5.0, np.inf], dtype=np.float64)
    mjd_neg = np.array([60000.0, 60002.0], dtype=np.float64)
    sn = _compute_band_summary(flux_neg, ferr_neg, mjd_neg)
    assert sn[2] == 0 and math.isnan(sn[0]) and math.isnan(sn[1])
    assert sn[4] == 50.0 and sn[5] == 80.0 and sn[7] == pytest.approx(-5.0)

    # Equal MJDs: skip dt == 0 with zero RuntimeWarnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s_tie_some = _compute_band_summary(
            np.array([10.0, 30.0, 40.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            np.array([60000.0, 60000.0, 60002.0], dtype=np.float64),
        )
        assert s_tie_some[6] == pytest.approx((40.0 - 30.0) / 2.0, rel=1e-12)

        s_tie_all = _compute_band_summary(
            np.array([10.0, 30.0, 50.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            np.array([60000.0, 60000.0, 60000.0], dtype=np.float64),
        )
        assert math.isnan(s_tie_all[6])

    # _band_summary_changed comparison semantics
    assert not _band_summary_changed(_EMPTY_BAND_SUMMARY, _EMPTY_BAND_SUMMARY)
    assert not _band_summary_changed(s_nan_e, s_nan_e)
    assert _band_summary_changed(_EMPTY_BAND_SUMMARY, s_nan_e)  # min/max changed from NaN to 100.0
    assert _band_summary_changed(
        (math.nan, math.nan, 0, math.nan, math.nan, math.nan, math.nan, math.nan),
        (math.nan, math.nan, 1, math.nan, math.nan, math.nan, math.nan, math.nan),
    )


def test_expand_object_state_validation_errors() -> None:
    """expand_object_state rejects invalid frame types, missing tables, bad bands, and unknown filters."""
    with pytest.raises(TypeError, match="NestedFrame"):
        expand_object_state(pd.DataFrame({"object_id": [0]}))  # type: ignore[arg-type]

    base = _make_synthetic_lsst_frame([])
    with pytest.raises(ValueError, match="lightcurve"):
        expand_object_state(base.drop(columns=["lightcurve"]))
    with pytest.raises(ValueError, match="band_updates"):
        expand_object_state(base.drop(columns=["band_updates"]))

    bad_non_nested = base.copy(deep=False)
    bad_non_nested["lightcurve"] = pd.Series([], dtype=np.int64)
    with pytest.raises(ValueError, match="lightcurve"):
        expand_object_state(bad_non_nested)

    bad_non_nested_bu = base.copy(deep=False)
    bad_non_nested_bu["band_updates"] = pd.Series([], dtype=np.int64)
    with pytest.raises(ValueError, match="band_updates"):
        expand_object_state(bad_non_nested_bu)

    # Missing required subcolumn on lightcurve or band_updates
    with pytest.raises(ValueError, match="band_flux_mean"):
        expand_object_state(_make_synthetic_lsst_frame([], drop_lc_cols={"band_flux_mean"}))
    with pytest.raises(ValueError, match="flux_max_slope"):
        expand_object_state(_make_synthetic_lsst_frame([], drop_bu_cols={"flux_max_slope"}))

    # Uninferable bands=None (no top-level {b}_flux_* columns or incomplete set)
    no_band_cols = _make_synthetic_lsst_frame([], include_top_band_cols=False)
    with pytest.raises(ValueError, match="bands"):
        expand_object_state(no_band_cols)
    incomplete = _make_synthetic_lsst_frame([], bands=("r",)).drop(columns=["r_flux_ndata"])
    with pytest.raises(ValueError, match="bands"):
        expand_object_state(incomplete)

    # Invalid explicit bands
    for bad_bands in ((), ("r", "r"), "ugrizy"):
        with pytest.raises(ValueError):
            expand_object_state(base, bands=bad_bands)  # type: ignore[arg-type]

    # Alert filter outside configured bands
    bad_alert_f = _make_synthetic_lsst_frame(
        [
            {
                "lightcurve": [
                    {
                        "mjd": 60000.0,
                        "filter": "K",
                        "obs_idx": 0,
                        "detected": True,
                        "obj_ra": 10.0,
                        "obj_dec": 0.0,
                        "obj_ra_err": 0.05,
                        "obj_dec_err": 0.05,
                        "obj_n_detections": 1,
                        "band_flux_mean": 100.0,
                        "band_flux_mean_err": 10.0,
                        "band_flux_ndata": 1,
                        "band_flux_min": 100.0,
                        "band_flux_max": 100.0,
                        "band_flux_err_mean": 10.0,
                    }
                ]
            }
        ],
        bands=("g", "r"),
    )
    with pytest.raises(ValueError, match="filter"):
        expand_object_state(bad_alert_f)

    # band_updates filter outside configured bands
    bad_bu_f = _make_synthetic_lsst_frame(
        [
            {
                "lightcurve": [
                    {
                        "mjd": 60000.0,
                        "filter": "r",
                        "obs_idx": 0,
                        "detected": True,
                        "obj_ra": 10.0,
                        "obj_dec": 0.0,
                        "obj_ra_err": 0.05,
                        "obj_dec_err": 0.05,
                        "obj_n_detections": 1,
                        "band_flux_mean": 100.0,
                        "band_flux_mean_err": 10.0,
                        "band_flux_ndata": 1,
                        "band_flux_min": 100.0,
                        "band_flux_max": 100.0,
                        "band_flux_err_mean": 10.0,
                    }
                ],
                "band_updates": [
                    {"obs_idx": 0, "mjd": 60000.0, "filter": "z", "flux_ndata": 0},
                ],
            }
        ],
        bands=("g", "r"),
    )
    with pytest.raises(ValueError, match="filter"):
        expand_object_state(bad_bu_f)

    # Null filter in alert raises ValueError
    null_filt = _make_synthetic_lsst_frame(
        [
            {
                "lightcurve": [
                    {
                        "mjd": 60000.0,
                        "filter": None,
                        "obs_idx": 0,
                        "detected": True,
                        "obj_ra": 10.0,
                        "obj_dec": 0.0,
                        "obj_n_detections": 1,
                        "band_flux_ndata": 1,
                    }
                ]
            }
        ],
        bands=("g", "r"),
    )
    with pytest.raises(ValueError, match="filter"):
        expand_object_state(null_filt)


def test_expand_object_state_degenerate_partitions_and_arrow_parity() -> None:
    """expand_object_state matches Arrow schema across empty/zero-alert/populated frames and edge shapes."""
    # (a) 0-row empty frame
    f_empty = _make_synthetic_lsst_frame([], bands=LSST_BANDS, index=pd.Index([], dtype=np.int64, name="eid"))
    out_empty = expand_object_state(f_empty)
    assert "object_state" not in f_empty.columns
    assert len(out_empty) == 0 and out_empty.index.equals(f_empty.index)

    # (b) Populated frame with 0 alerts (forced-only rows + empty lightcurve)
    f_zero = _make_synthetic_lsst_frame(
        [
            {"lightcurve": []},
            {"lightcurve": [{"mjd": 60000.0, "filter": "r", "obs_idx": 0, "detected": False}]},
        ],
        bands=LSST_BANDS,
        index=pd.Index([10, 20]),
    )
    out_zero = expand_object_state(f_zero)
    assert out_zero["object_state"].array.list_lengths.tolist() == [0, 0]

    # (c) Populated frame with leading/interior/trailing empties, null cells, duplicate index, out-of-order
    # alerts, band_updates, forced rows, and promoted alert with null obj_n_detections / band_flux_ndata
    dup_index = pd.Index([42, 7, 42, 100, 7, 1], name="custom")
    row1_lc = [
        # Out-of-order alerts + forced-only interleaved row
        {
            "mjd": 60400.0,
            "filter": "g",
            "obs_idx": 2,
            "detected": True,
            "obj_ra": 10.2,
            "obj_dec": 0.2,
            "obj_ra_err": 0.03,
            "obj_dec_err": 0.04,
            "obj_n_detections": 2,
            "band_flux_mean": 300.0,
            "band_flux_mean_err": 15.0,
            "band_flux_ndata": 1,
            "band_flux_sigma": np.nan,
            "band_flux_min": 300.0,
            "band_flux_max": 300.0,
            "band_flux_max_slope": np.nan,
            "band_flux_err_mean": 15.0,
            "unused_blob": "ignored-2",
        },
        {
            "mjd": 60000.0,
            "filter": "r",
            "obs_idx": 0,
            "detected": True,
            "obj_ra": 10.0,
            "obj_dec": 0.0,
            "obj_ra_err": 0.05,
            "obj_dec_err": 0.06,
            "obj_n_detections": 1,
            "band_flux_mean": 100.0,
            "band_flux_mean_err": 10.0,
            "band_flux_ndata": 1,
            "band_flux_sigma": np.nan,
            "band_flux_min": 100.0,
            "band_flux_max": 100.0,
            "band_flux_max_slope": np.nan,
            "band_flux_err_mean": 10.0,
            "unused_blob": "ignored-0",
        },
        {
            "mjd": 60010.0,
            "filter": "i",
            "obs_idx": 1,
            "detected": False,
            "unused_blob": "forced-1",
        },
        {
            "mjd": 60000.0,
            "filter": "r",
            "obs_idx": 1,
            "detected": True,
            "obj_ra": 10.1,
            "obj_dec": 0.1,
            "obj_ra_err": 0.04,
            "obj_dec_err": 0.05,
            "obj_n_detections": 2,
            "band_flux_mean": 150.0,
            "band_flux_mean_err": 7.0,
            "band_flux_ndata": 2,
            "band_flux_sigma": 70.71,
            "band_flux_min": 100.0,
            "band_flux_max": 200.0,
            "band_flux_max_slope": np.nan,
            "band_flux_err_mean": 10.0,
            "unused_blob": "ignored-1",
        },
    ]
    row1_bu = [
        # At obs_idx=2, r band aged completely out to empty state
        {
            "obs_idx": 2,
            "mjd": 60400.0,
            "filter": "r",
            "flux_mean": np.nan,
            "flux_mean_err": np.nan,
            "flux_ndata": 0,
            "flux_sigma": np.nan,
            "flux_min": np.nan,
            "flux_max": np.nan,
            "flux_max_slope": np.nan,
            "flux_err_mean": np.nan,
        },
    ]
    row4_lc = [
        # Unassociated promoted alert carrying pd.NA counts
        {
            "mjd": 60100.0,
            "filter": "u",
            "obs_idx": 5,
            "detected": True,
            "obj_ra": 20.0,
            "obj_dec": -5.0,
            "obj_ra_err": np.nan,
            "obj_dec_err": np.nan,
            "obj_n_detections": pd.NA,
            "band_flux_mean": np.nan,
            "band_flux_mean_err": np.nan,
            "band_flux_ndata": pd.NA,
            "band_flux_sigma": np.nan,
            "band_flux_min": np.nan,
            "band_flux_max": np.nan,
            "band_flux_max_slope": np.nan,
            "band_flux_err_mean": np.nan,
            "unused_blob": "promoted",
        }
    ]
    f_pop = _make_synthetic_lsst_frame(
        [
            {"lightcurve": []},  # 0: leading empty
            {"lightcurve": row1_lc, "band_updates": row1_bu},  # 1: 3 alerts + band_updates
            {"lightcurve": []},  # 2: interior null nested cell
            {
                "lightcurve": [{"mjd": 60050.0, "filter": "z", "obs_idx": 3, "detected": False}]
            },  # 3: forced only
            {"lightcurve": row4_lc},  # 4: promoted alert with null counts
            {"lightcurve": []},  # 5: trailing empty
        ],
        bands=LSST_BANDS,
        index=dup_index,
        null_lc_rows={2},
        null_bu_rows={2, 5},
        extra_lc_col=True,
    )
    out_pop = expand_object_state(f_pop)
    assert "object_state" not in f_pop.columns
    assert out_pop.index.equals(dup_index) and out_pop.index.name == "custom"

    # Exact PyArrow StructType parity across empty, zero-alert, and populated frames
    expected_cols = [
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
        *[f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS],
    ]
    assert len(expected_cols) == 58
    t_empty = out_empty["object_state"].dtype.pyarrow_dtype
    t_zero = out_zero["object_state"].dtype.pyarrow_dtype
    t_pop = out_pop["object_state"].dtype.pyarrow_dtype
    assert t_empty == t_zero == t_pop
    assert list(out_pop["object_state"].nest.columns) == expected_cols

    # Per-object alert counts align positionally across duplicate index labels
    assert out_pop["object_state"].array.list_lengths.tolist() == [0, 3, 0, 0, 1, 0]

    # Row 1: sorted by (mjd, obs_idx) == [(60000, 0), (60000, 1), (60400, 2)]
    st1 = out_pop["object_state"].iloc[1]
    assert st1["obs_idx"].tolist() == [0, 1, 2]
    assert st1["mjd"].tolist() == [60000.0, 60000.0, 60400.0]
    assert st1["filter"].tolist() == ["r", "r", "g"]
    assert st1["first_mjd"].tolist() == [60000.0, 60000.0, 60000.0]
    assert st1["last_mjd"].tolist() == [60000.0, 60000.0, 60400.0]
    assert st1["n_detections"].tolist() == [1, 2, 2]
    # Alert 0: r updated, g empty (ndata=0, float NaN)
    assert int(st1["r_flux_ndata"].iloc[0]) == 1 and float(st1["r_flux_mean"].iloc[0]) == 100.0
    assert int(st1["g_flux_ndata"].iloc[0]) == 0 and pd.isna(st1["g_flux_mean"].iloc[0])
    # Alert 1: r updated to 2 detections
    assert int(st1["r_flux_ndata"].iloc[1]) == 2 and float(st1["r_flux_mean"].iloc[1]) == 150.0
    # Alert 2: g updated AND band_updates aged r back to empty (ndata=0, float NaN)
    assert int(st1["g_flux_ndata"].iloc[2]) == 1 and float(st1["g_flux_mean"].iloc[2]) == 300.0
    assert int(st1["r_flux_ndata"].iloc[2]) == 0 and pd.isna(st1["r_flux_mean"].iloc[2])

    # Row 4: promoted alert propagates Arrow null for n_detections and u_flux_ndata
    st4 = out_pop["object_state"].iloc[4]
    assert len(st4) == 1
    assert pd.isna(st4["n_detections"].iloc[0])
    assert pd.isna(st4["u_flux_ndata"].iloc[0])
    assert int(st4["r_flux_ndata"].iloc[0]) == 0

    # Idempotent repeated calls & blinded (no truth column) equivalence
    def _to_pa(series: Any) -> pa.Array:
        arr = pa.array(series.array)
        return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr

    out_pop_again = expand_object_state(out_pop)
    arr1 = _to_pa(out_pop["object_state"])
    arr2 = _to_pa(out_pop_again["object_state"])
    assert arr1.equals(arr2)
    assert "truth" not in f_pop.columns
    # Explicit bands works even when top-level {b}_flux_* columns are dropped
    f_no_top = f_pop.drop(columns=[f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS])
    out_explicit = expand_object_state(f_no_top, bands=LSST_BANDS)
    arr3 = _to_pa(out_explicit["object_state"])
    assert arr1.equals(arr3)
