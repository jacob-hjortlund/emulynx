"""Unit and reconstruction tests for LSST per-band flux summaries and expand_object_state."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedDtype, NestedFrame

from emulynx.components import build_component_table
from emulynx.emulate import emulate_products
from emulynx.hats_io import _canonicalize_validated_arrays, _sky_to_unit_vectors_canon
from emulynx.pipeline_emulator import SceneExecutionResult
from emulynx.sampler import _sky_to_tangent_validated, _tangent_to_sky_validated
from emulynx.schema import _make_nested_series, assemble_region_output
from emulynx.surveys.lsst import BipartiteAssociation, LSSTAlertEmulator, ObjectUpdate, expand_object_state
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
from emulynx.workspace import VisitContext, Workspace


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


def _independent_oracle_position(
    ra: list[float], dec: list[float], re: list[float], de: list[float]
) -> tuple[float, float, float, float]:
    """Independent reference calculation of LSST MeanDiaPosition."""
    ra_c, dec_c = _canonicalize_validated_arrays(
        np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    )
    rev, dev = np.asarray(re, dtype=np.float64), np.asarray(de, dtype=np.float64)
    good = np.isfinite(rev) & (rev > 0.0) & np.isfinite(dev) & (dev > 0.0)
    n_good = int(np.count_nonzero(good))
    if n_good == 1:
        idx = int(np.flatnonzero(good)[0])
        return float(ra_c[idx]), float(dec_c[idx]), float(rev[idx]), float(dev[idx])
    ra_v, dec_v, rev_v, dev_v = ra_c[good], dec_c[good], rev[good], dev[good]
    s = _sky_to_unit_vectors_canon(ra_v, dec_v).sum(axis=0)
    r0a, d0a = _canonicalize_validated_arrays(
        np.array([math.degrees(math.atan2(s[1], s[0]))]),
        np.array([math.degrees(math.atan2(s[2], math.hypot(s[0], s[1])))]),
    )
    ra0, dec0 = float(r0a[0]), float(d0a[0])
    dx, dy = _sky_to_tangent_validated(ra_v, dec_v, np.full(n_good, ra0), np.full(n_good, dec0))
    w_ra, w_dec = 1.0 / (rev_v**2), 1.0 / (dev_v**2)
    mu_x = float(np.sum(w_ra * dx) / np.sum(w_ra))
    mu_y = float(np.sum(w_dec * dy) / np.sum(w_dec))
    ro, do = _canonicalize_validated_arrays(
        *_tangent_to_sky_validated(np.array([mu_x]), np.array([mu_y]), np.array([ra0]), np.array([dec0]))
    )
    chi2 = float(np.sum(((dx - mu_x) / rev_v) ** 2 + ((dy - mu_y) / dev_v) ** 2))
    scale = math.sqrt(max(1.0, chi2 / (2 * (n_good - 1))))
    return (
        float(ro[0]),
        float(do[0]),
        scale / math.sqrt(float(np.sum(w_ra))),
        scale / math.sqrt(float(np.sum(w_dec))),
    )


def _independent_oracle_band(
    fluxes: list[float], errs: list[float], mjds: list[float]
) -> dict[str, float | int]:
    """Independent pure-Python/NumPy reference oracle for the 8 per-band LSST metrics."""
    f_arr = np.asarray(fluxes, dtype=np.float64)
    e_arr = np.asarray(errs, dtype=np.float64)
    t_arr = np.asarray(mjds, dtype=np.float64)
    w_ok = np.isfinite(f_arr) & np.isfinite(e_arr) & (e_arr > 0.0)
    ndata = int(np.count_nonzero(w_ok))
    if ndata > 0:
        w = 1.0 / (e_arr[w_ok] ** 2)
        f_mean = float(np.sum(f_arr[w_ok] * w) / np.sum(w))
        f_mean_err = float(1.0 / math.sqrt(float(np.sum(w))))
    else:
        f_mean = f_mean_err = math.nan
    f_fin = f_arr[np.isfinite(f_arr)]
    e_fin = e_arr[np.isfinite(e_arr)]
    t_ok = np.isfinite(f_arr) & np.isfinite(t_arr)
    slopes: list[float] = []
    if int(np.count_nonzero(t_ok)) >= 2:
        pts = sorted(zip(t_arr[t_ok].tolist(), f_arr[t_ok].tolist(), strict=True), key=lambda p: p[0])
        for (t0, f0), (t1, f1) in zip(pts[:-1], pts[1:], strict=True):
            if t1 > t0:
                slopes.append((f1 - f0) / (t1 - t0))
    return {
        "flux_mean": f_mean,
        "flux_mean_err": f_mean_err,
        "flux_ndata": ndata,
        "flux_sigma": float(np.std(f_fin, ddof=1)) if f_fin.size >= 2 else math.nan,
        "flux_min": float(np.min(f_fin)) if f_fin.size >= 1 else math.nan,
        "flux_max": float(np.max(f_fin)) if f_fin.size >= 1 else math.nan,
        "flux_max_slope": max(slopes) if slopes else math.nan,
        "flux_err_mean": float(np.mean(e_fin)) if e_fin.size >= 1 else math.nan,
    }


def _assert_val_close_or_both_na(got: Any, exp: Any, *, rtol: float = 1e-12) -> None:
    """Assert two scalar metric values match within ``rtol`` or are both missing/NaN."""
    if pd.isna(exp):
        assert pd.isna(got), f"Expected NaN/NA, got {got!r}"
    else:
        assert not pd.isna(got), f"Expected {exp!r}, got NA"
        assert float(got) == pytest.approx(float(exp), rel=rtol, abs=1e-12)


def test_expand_object_state_scientific_and_snapshot_oracles(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """expand_object_state matches scientific oracle, bit-exact visit snapshots, and top-level columns."""
    # Multi-object, multi-band >720d timeline including equal-MJD visits, partial aging, and full blanking
    timeline = [
        # (obs_idx, mjd, band, [(ra, dec, re, de, flux, fluxerr), ...])
        (0, 60000.0, "u", [(180.0, 0.0, 0.05, 0.06, 120.0, 10.0), (180.004, 0.0, 0.04, 0.05, 220.0, 12.0)]),
        (1, 60000.0, "g", [(180.0 + 0.05 / 3600.0, 0.0, 0.06, 0.04, 180.0, 15.0)]),  # equal MJD!
        (2, 60015.0, "r", [(180.0 - 0.04 / 3600.0, 0.02 / 3600.0, 0.05, 0.05, 310.0, 20.0)]),
        (
            3,
            60080.0,
            "g",
            [
                (180.0 + 0.02 / 3600.0, -0.01 / 3600.0, 0.04, 0.07, 250.0, 12.0),
                (180.004 + 0.03 / 3600.0, 0.0, 0.05, 0.05, 190.0, 10.0),
            ],
        ),
        (4, 60370.0, "r", [(180.0 + 0.01 / 3600.0, 0.0, 0.03, 0.04, 290.0, 14.0)]),  # u(0) & g(0) age out!
        (5, 60450.0, "i", [(180.0, 0.01 / 3600.0, 0.05, 0.05, 410.0, 18.0)]),  # g(80) ages out -> g blanks!
        (
            6,
            60750.0,
            "z",
            [
                (180.0 - 0.02 / 3600.0, 0.0, 0.04, 0.04, 330.0, 16.0),
                (180.004, 0.01 / 3600.0, 0.06, 0.05, 260.0, 15.0),
            ],
        ),  # r(370) ages out for obj 0; u(0) & g(80) blank for obj 1!
    ]
    survey = make_survey_info(
        "lsst",
        times=[t[1] for t in timeline],
        filters=[t[2] for t in timeline],
        ra_center=180.0,
        dec_center=0.0,
    )
    nf_in = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 120.0, "u")]),
            comp_row(1, 180.004, 0.0, [obs_dict(0, 60000.0, 220.0, "u")]),
        ]
    )
    ct = build_component_table({"SNIa": nf_in}, survey_idx=0)
    work = make_workspace(survey_info=survey, components=ct, seed=71)
    assoc = BipartiteAssociation(radius=1.0)
    updater = ObjectUpdate(history_window=360.0)
    history = work._get_internal("history")

    # Capture per-(local_object_id) snapshot rows on every visit where that object had an alert
    snapshots_by_oid: dict[int, list[tuple[int, float, str, pd.Series]]] = {}
    for obs_idx, mjd, band, dets in timeline:
        visit = make_lsst_visit(obs_idx=obs_idx, mjd=mjd, band=band)
        work._clear_visit_products()
        work._set_visit(visit)
        work._products["detections"] = make_lsst_detections(
            [d[0] for d in dets],
            [d[1] for d in dets],
            obs_idx=obs_idx,
            ra_err=[d[2] for d in dets],
            dec_err=[d[3] for d in dets],
            flux=[d[4] for d in dets],
            fluxerr=[d[5] for d in dets],
            score=[0.95] * len(dets),
        )
        run_stage_in_workspace(work, assoc, 1)
        run_stage_in_workspace(work, updater, 2)
        det_out = work._get_internal("detections")
        obj_out = work._get_internal("objects")
        assert det_out is not None and obj_out is not None
        obj_by_oid = {int(r["local_object_id"]): r.copy() for _, r in obj_out.iterrows()}
        for oid in det_out["local_object_id"].tolist():
            snapshots_by_oid.setdefault(int(oid), []).append((obs_idx, mjd, band, obj_by_oid[int(oid)]))
        history._append_visit(visit, det_out, None, obj_out, scene_id=0)

    scene_res = SceneExecutionResult(
        scene_id=0,
        components=ct,
        objects=work._get_internal("objects"),
        history=history,
        detection_links=None,
        nested_rows=work._nested_rows_snapshot(),
        deferred_payloads=[],
    )
    frame, _ = assemble_region_output(
        [scene_res],
        declared_columns=updater.columns,
        obstable=survey.obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=2,
    )
    expanded = expand_object_state(frame)
    assert len(expanded) == 2

    dia_cols = [
        "ra",
        "dec",
        "ra_err",
        "dec_err",
        "n_detections",
        "first_mjd",
        "last_mjd",
        *[f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS],
    ]
    all_hist = history.detections

    # Build expected bit-exact Arrow array from captured snapshots and verify all 3 oracles
    ref_offsets = np.zeros(len(frame) + 1, dtype=np.int64)
    ref_rows: list[tuple[int, float, str, pd.Series]] = []
    for row_i in range(len(frame)):
        oid = row_i  # objects created in order 0, 1 and sorted ascending
        st = expanded["object_state"].iloc[row_i]
        snaps = snapshots_by_oid[oid]
        assert len(st) == len(snaps)
        ref_rows.extend(snaps)
        ref_offsets[row_i + 1] = ref_offsets[row_i] + len(snaps)

        # (a) Independent scientific oracle for every alert k
        oid_hist = all_hist.loc[all_hist["local_object_id"] == oid].reset_index(drop=True)
        for k in range(len(st)):
            prefix = oid_hist.iloc[: k + 1]
            cur_mjd = float(prefix["mjd"].iloc[-1])
            in_win = prefix.loc[prefix["mjd"] >= cur_mjd - 360.0]
            ora, odec, ore, ode = _independent_oracle_position(
                in_win["ra"].tolist(),
                in_win["dec"].tolist(),
                in_win["ra_err"].tolist(),
                in_win["dec_err"].tolist(),
            )
            assert int(st["n_detections"].iloc[k]) == len(in_win)
            assert float(st["first_mjd"].iloc[k]) == float(prefix["mjd"].min())
            assert float(st["last_mjd"].iloc[k]) == cur_mjd
            _assert_val_close_or_both_na(st["ra"].iloc[k], ora)
            _assert_val_close_or_both_na(st["dec"].iloc[k], odec)
            _assert_val_close_or_both_na(st["ra_err"].iloc[k], ore)
            _assert_val_close_or_both_na(st["dec_err"].iloc[k], ode)
            for b in LSST_BANDS:
                b_win = in_win.loc[in_win["filter"] == b]
                b_ora = _independent_oracle_band(
                    b_win["flux"].tolist(), b_win["fluxerr"].tolist(), b_win["mjd"].tolist()
                )
                assert int(st[f"{b}_flux_ndata"].iloc[k]) == int(b_ora["flux_ndata"])
                for m in BAND_FLUX_FLOAT_METRICS:
                    _assert_val_close_or_both_na(st[f"{b}_{m}"].iloc[k], b_ora[m])

        # (c) Final alert row equals top-level 55 DIAObject columns on frame
        for col in dia_cols:
            _assert_val_close_or_both_na(st[col].iloc[-1], frame[col].iloc[row_i], rtol=0.0)

    # (b) Bit-exact PyArrow Array.equals parity with captured per-visit work["objects"] snapshots
    ref_names = ["obs_idx", "mjd", "filter", *dia_cols]
    ref_arrays: list[pa.Array] = [
        pa.array([r[0] for r in ref_rows], type=pa.int64()),
        pa.array([r[1] for r in ref_rows], type=pa.float64(), from_pandas=True),
        pa.array([r[2] for r in ref_rows], type=pa.string()),
    ]
    for col in dia_cols:
        if col == "n_detections" or col.endswith("_flux_ndata"):
            ref_arrays.append(pa.array([int(r[3][col]) for r in ref_rows], type=pa.int64()))
        else:
            ref_arrays.append(
                pa.array([float(r[3][col]) for r in ref_rows], type=pa.float64(), from_pandas=True)
            )
    ref_series = _make_nested_series(
        ref_offsets, ref_arrays, ref_names, index=frame.index, name="object_state"
    )
    ref_pa = pa.array(ref_series.array)
    got_pa = pa.array(expanded["object_state"].array)
    if isinstance(ref_pa, pa.ChunkedArray):
        ref_pa = ref_pa.combine_chunks()
    if isinstance(got_pa, pa.ChunkedArray):
        got_pa = got_pa.combine_chunks()
    assert got_pa.equals(ref_pa)


def test_expand_object_state_e2e_blinded_borders_partitions_and_spawn_pool(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    spawn_pool: ProcessPoolExecutor,
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """E2E LSSTAlertEmulator + expand_object_state matches across blinding, partitions, and spawn_pool."""
    # Visits span 420 days so r(0) and g(10) age out on visit 3 (day 400, z), exercising real band_updates
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60050.0, 60400.0),
        filters=("r", "g", "i", "z"),
        rotation=(0.0, 15.0, 30.0, 45.0),
    )
    rng = np.random.default_rng(20261220)
    rows: list[dict[str, Any]] = []
    cid = 0
    # Border-straddling pair at (180 deg, 0 deg) + interior pairs + isolated sources
    for ra0, dec0 in ((180.0, -0.5 / 3600.0), (180.0 - 0.5 / 3600.0, 1.0)):
        for k, scale in enumerate((1.0, 0.5)):
            rows.append(
                comp_row(
                    cid,
                    ra0 + (k * 2.5) / 3600.0,
                    dec0,
                    [
                        obs_dict(0, 60000.0, 420.0 * scale, "r"),
                        obs_dict(1, 60010.0, 380.0 * scale, "g"),
                        obs_dict(2, 60050.0, 0.0, "i"),
                        obs_dict(3, 60400.0, 360.0 * scale, "z"),
                    ],
                )
            )
            cid += 1
    for _ in range(10):
        ra0, dec0 = float(rng.uniform(172.0, 188.0)), float(rng.uniform(-8.0, 8.0))
        rows.append(
            comp_row(
                cid,
                ra0,
                dec0,
                [
                    obs_dict(0, 60000.0, 350.0 + 3.0 * cid, "r"),
                    obs_dict(1, 60010.0, 310.0 + 3.0 * cid, "g"),
                    obs_dict(2, 60050.0, 0.0, "i"),
                    obs_dict(3, 60400.0, 330.0 + 3.0 * cid, "z"),
                ],
            )
        )
        cid += 1
    nf = make_nested_frame(rows)

    emu_coarse = LSSTAlertEmulator(max_rows_per_region=100_000, max_order=6)
    emu_fine = LSSTAlertEmulator(max_rows_per_region=4, max_order=6)

    out_coarse = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu_coarse}, rng=91, progress_bar=False
    )["lsst"]
    out_fine = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu_fine}, rng=91, progress_bar=False
    )["lsst"]
    out_pool = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu_fine},
        rng=91,
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]

    assert len(out_fine) == 12
    # Confirm real band_updates rows were emitted at visit 3 (r & g aged out)
    assert int(out_fine["band_updates"].array.list_lengths.sum()) == 2 * len(out_fine)

    exp_coarse = expand_object_state(out_coarse)
    exp_fine = expand_object_state(out_fine)
    exp_pool = expand_object_state(out_pool)
    exp_blinded = expand_object_state(out_fine.drop(columns=["truth"]))

    # Coarse vs fine partition parity and serial vs spawn_pool bit-identity
    assert_emulated_catalogs_equal(exp_coarse, exp_fine, ignore_object_id_and_order=True)
    assert_emulated_catalogs_equal(exp_fine, exp_pool)
    # Blinded frame produces bit-identical object_state
    assert_emulated_catalogs_equal(exp_fine.drop(columns=["truth"]), exp_blinded)

    # Final alert row of object_state matches top-level 55 DIAObject columns for every object
    dia_cols = [
        "ra",
        "dec",
        "ra_err",
        "dec_err",
        "n_detections",
        "first_mjd",
        "last_mjd",
        *[f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS],
    ]
    for i in range(len(exp_fine)):
        st = exp_fine["object_state"].iloc[i]
        assert len(st) == 3  # alerts at obs 0 (r), 1 (g), 3 (z); obs 2 (i) was forced-only
        for col in dia_cols:
            _assert_val_close_or_both_na(st[col].iloc[-1], exp_fine[col].iloc[i], rtol=0.0)
