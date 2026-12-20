"""Unit and acceptance-oracle tests for LSST core ObjectUpdate stage."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError, PipelineOrderError
from emulynx.hats_io import _canonicalize_validated_arrays, _sky_to_unit_vectors_canon
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import _sky_to_tangent_validated, _tangent_to_sky_validated
from emulynx.stages import CandidatesStage, DetectionStage, SceneStage
from emulynx.surveys.lsst import BipartiteAssociation, ObjectUpdate
from emulynx.surveys.lsst._common import _validate_history_window
from emulynx.surveys.lsst.summaries import (
    BAND_FLUX_FLOAT_METRICS,
    BAND_FLUX_METRICS,
    BAND_UPDATES_SUBCOLUMNS,
    LSST_BANDS,
    OBJECT_DELTA_DET_COLUMNS,
    _compute_band_summary,
)
from emulynx.workspace import VisitContext, Workspace


def _oracle_mean_position(
    ra: list[float],
    dec: list[float],
    ra_err: list[float] | None,
    dec_err: list[float] | None,
) -> tuple[float, float, float, float]:
    """Independent reference implementation of LSST MeanDiaPosition for multi-detection oracles."""
    ra_c, dec_c = _canonicalize_validated_arrays(
        np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    )
    s = _sky_to_unit_vectors_canon(ra_c, dec_c).sum(axis=0)
    r0a, d0a = _canonicalize_validated_arrays(
        np.array([math.degrees(math.atan2(s[1], s[0]))]),
        np.array([math.degrees(math.atan2(s[2], math.hypot(s[0], s[1])))]),
    )
    ra0, dec0 = float(r0a[0]), float(d0a[0])
    dx, dy = _sky_to_tangent_validated(ra_c, dec_c, np.full(len(ra_c), ra0), np.full(len(ra_c), dec0))
    if ra_err is None or dec_err is None:
        return (
            ra0,
            dec0,
            float(np.std(dx, ddof=1)) / math.sqrt(len(ra_c)),
            float(np.std(dy, ddof=1)) / math.sqrt(len(ra_c)),
        )
    rev, dev = np.asarray(ra_err, dtype=np.float64), np.asarray(dec_err, dtype=np.float64)
    w_ra, w_dec = 1.0 / (rev**2), 1.0 / (dev**2)
    mu_x = float(np.sum(w_ra * dx) / np.sum(w_ra))
    mu_y = float(np.sum(w_dec * dy) / np.sum(w_dec))
    ro, do = _canonicalize_validated_arrays(
        *_tangent_to_sky_validated(np.array([mu_x]), np.array([mu_y]), np.array([ra0]), np.array([dec0]))
    )
    chi2 = float(np.sum(((dx - mu_x) / rev) ** 2 + ((dy - mu_y) / dev) ** 2))
    scale = math.sqrt(max(1.0, chi2 / (2 * (len(ra_c) - 1))))
    return (
        float(ro[0]),
        float(do[0]),
        scale / math.sqrt(float(np.sum(w_ra))),
        scale / math.sqrt(float(np.sum(w_dec))),
    )


def test_object_update_constructor_validation() -> None:
    """ObjectUpdate validates history_window, exposes read-only property, and pickles cleanly."""
    assert ObjectUpdate().history_window == 360.0
    assert ObjectUpdate(0.0).history_window == 0.0
    assert ObjectUpdate(-0.0).history_window == 0.0
    assert ObjectUpdate(180).history_window == 180.0
    assert math.isinf(ObjectUpdate(math.inf).history_window)
    assert math.isinf(_validate_history_window(np.float64(np.inf)))

    stage = ObjectUpdate(120.0)
    with pytest.raises(AttributeError):
        stage.history_window = 10.0  # type: ignore[misc]

    for bad in (-1.0, -1e-9, float("nan"), -math.inf, True, False, np.bool_(True), "360", None):
        with pytest.raises(ValueError):
            ObjectUpdate(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _validate_history_window(bad)

    for w in (0.0, 360.0, math.inf):
        rt = pickle.loads(pickle.dumps(ObjectUpdate(w)))
        assert rt.history_window == w


def test_object_update_weighted_mean_and_chi2_inflation(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_sequence: Callable[..., tuple[pd.DataFrame, Workspace]],
) -> None:
    """ObjectUpdate matches exact inverse-variance weighted mean and chi2 inflation (<=1 vs >1)."""
    # (a) Consistent scatter: chi2 / dof <= 1 -> variance_scale == 1.0 (no deflation)
    ra_base, dec_base = 42.5, -18.25
    cos_d = math.cos(math.radians(dec_base))
    ra_a = [ra_base + dx / (3600.0 * cos_d) for dx in (-0.01, 0.02, -0.005)]
    dec_a = [dec_base + dy / 3600.0 for dy in (0.015, -0.01, 0.005)]
    re_a = [0.10, 0.20, 0.05]
    de_a = [0.15, 0.08, 0.12]
    exp_a = _oracle_mean_position(ra_a, dec_a, re_a, de_a)
    formal_ra_a = 1.0 / math.sqrt(sum(1.0 / (e * e) for e in re_a))
    formal_dec_a = 1.0 / math.sqrt(sum(1.0 / (e * e) for e in de_a))
    assert exp_a[2] == pytest.approx(formal_ra_a, rel=1e-12)
    assert exp_a[3] == pytest.approx(formal_dec_a, rel=1e-12)

    visits_a = [
        (
            i,
            60000.0 + i,
            make_lsst_detections(
                [ra_a[i]], [dec_a[i]], oids=[0], obs_idx=i, ra_err=[re_a[i]], dec_err=[de_a[i]]
            ),
        )
        for i in range(3)
    ]
    out_a, _ = run_update_sequence(
        ObjectUpdate(),
        visits_a,
        make_lsst_objects([0], [ra_a[0]], [dec_a[0]], ra_err=[re_a[0]], dec_err=[de_a[0]]),
    )
    assert int(out_a.loc[0, "n_detections"]) == 3
    assert float(out_a.loc[0, "ra"]) == pytest.approx(exp_a[0], rel=1e-12, abs=1e-12)
    assert float(out_a.loc[0, "dec"]) == pytest.approx(exp_a[1], rel=1e-12, abs=1e-12)
    assert float(out_a.loc[0, "ra_err"]) == pytest.approx(exp_a[2], rel=1e-12, abs=1e-12)
    assert float(out_a.loc[0, "dec_err"]) == pytest.approx(exp_a[3], rel=1e-12, abs=1e-12)

    # (b) Excess scatter: chi2 / dof > 1 -> inflated by sqrt(chi2 / (2 * (n_diag - 1)))
    ra_b = [ra_base + dx / (3600.0 * cos_d) for dx in (-0.60, 0.85, -0.15)]
    dec_b = [dec_base + dy / 3600.0 for dy in (0.75, -0.50, 0.20)]
    exp_b = _oracle_mean_position(ra_b, dec_b, re_a, de_a)
    assert exp_b[2] > formal_ra_a * 2.0 and exp_b[3] > formal_dec_a * 2.0

    visits_b = [
        (
            i,
            60000.0 + i,
            make_lsst_detections(
                [ra_b[i]], [dec_b[i]], oids=[0], obs_idx=i, ra_err=[re_a[i]], dec_err=[de_a[i]]
            ),
        )
        for i in range(3)
    ]
    out_b, _ = run_update_sequence(
        ObjectUpdate(),
        visits_b,
        make_lsst_objects([0], [ra_b[0]], [dec_b[0]], ra_err=[re_a[0]], dec_err=[de_a[0]]),
    )
    assert float(out_b.loc[0, "ra"]) == pytest.approx(exp_b[0], rel=1e-12, abs=1e-12)
    assert float(out_b.loc[0, "dec"]) == pytest.approx(exp_b[1], rel=1e-12, abs=1e-12)
    assert float(out_b.loc[0, "ra_err"]) == pytest.approx(exp_b[2], rel=1e-12, abs=1e-12)
    assert float(out_b.loc[0, "dec_err"]) == pytest.approx(exp_b[3], rel=1e-12, abs=1e-12)

    # (c) Independent closed-form chi2 oracle: 2 detections on equator separated by 0.4" in RA, sigma=0.05"
    # chi2 = (0.2/0.05)^2 + (0.2/0.05)^2 = 32.0, dof = 2, variance_scale = 16.0, error_scale = 4.0.
    # LSST MeanDiaPosition applies isotropic error_scale to both axes: 4.0 * 0.05 / sqrt(2).
    delta_arcsec = 0.4
    sigma_iso = 0.05
    expected_err = 4.0 * sigma_iso / math.sqrt(2.0)
    closed_visits = [
        (
            0,
            60000.0,
            make_lsst_detections([10.0], [0.0], oids=[0], obs_idx=0, ra_err=[sigma_iso], dec_err=[sigma_iso]),
        ),
        (
            1,
            60001.0,
            make_lsst_detections(
                [10.0 + delta_arcsec / 3600.0],
                [0.0],
                oids=[0],
                obs_idx=1,
                ra_err=[sigma_iso],
                dec_err=[sigma_iso],
            ),
        ),
    ]
    out_cf, _ = run_update_sequence(
        ObjectUpdate(), closed_visits, make_lsst_objects([0], [10.0], [0.0], default_err=np.nan)
    )
    assert float(out_cf.loc[0, "ra"]) == pytest.approx(10.0 + 0.5 * delta_arcsec / 3600.0, abs=1e-12)
    assert float(out_cf.loc[0, "dec"]) == pytest.approx(0.0, abs=1e-12)
    assert float(out_cf.loc[0, "ra_err"]) == pytest.approx(expected_err, rel=1e-12, abs=1e-12)
    assert float(out_cf.loc[0, "dec_err"]) == pytest.approx(expected_err, rel=1e-12, abs=1e-12)


def test_object_update_missing_error_modes(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_sequence: Callable[..., tuple[pd.DataFrame, Workspace]],
) -> None:
    """ObjectUpdate handles n_diag==1 pass-through, n_diag==0 (N=1 NaN & N>=2 SEM), and absent err cols."""
    # (a) n_diag == 1 alone (non-canonical RA wraps cleanly; canonical RA passes through with zero drift)
    out_wrap, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (
                0,
                60000.0,
                make_lsst_detections([372.5], [-10.5], oids=[0], obs_idx=0, ra_err=[0.07], dec_err=[0.09]),
            )
        ],
        make_lsst_objects([0], [12.5], [-10.5], default_err=np.nan),
    )
    assert float(out_wrap.loc[0, "ra"]) == 12.5
    assert float(out_wrap.loc[0, "dec"]) == -10.5
    assert float(out_wrap.loc[0, "ra_err"]) == 0.07
    assert float(out_wrap.loc[0, "dec_err"]) == 0.09

    out_exact, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (
                0,
                60000.0,
                make_lsst_detections(
                    [12.3456789012345], [-10.5], oids=[0], obs_idx=0, ra_err=[0.07], dec_err=[0.09]
                ),
            )
        ],
        make_lsst_objects([0], [12.3456789012345], [-10.5], default_err=np.nan),
    )
    assert float(out_exact.loc[0, "ra"]) == 12.3456789012345
    assert float(out_exact.loc[0, "dec"]) == -10.5

    # (a2) n_diag == 1 mixed with NaN, 0.0, negative, +inf, and half-valid errors
    mixed_visits = [
        (
            0,
            60000.0,
            make_lsst_detections([10.0], [1.0], oids=[0], obs_idx=0, ra_err=[float("nan")], dec_err=[0.05]),
        ),
        (1, 60001.0, make_lsst_detections([10.5], [1.5], oids=[0], obs_idx=1, ra_err=[0.0], dec_err=[0.05])),
        (
            2,
            60002.0,
            make_lsst_detections([12.345], [-10.5], oids=[0], obs_idx=2, ra_err=[0.07], dec_err=[0.09]),
        ),
        (
            3,
            60003.0,
            make_lsst_detections([11.0], [2.0], oids=[0], obs_idx=3, ra_err=[-0.02], dec_err=[0.05]),
        ),
        (
            4,
            60004.0,
            make_lsst_detections([11.5], [2.5], oids=[0], obs_idx=4, ra_err=[float("inf")], dec_err=[0.05]),
        ),
    ]
    out_mix, _ = run_update_sequence(
        ObjectUpdate(), mixed_visits, make_lsst_objects([0], [10.0], [1.0], default_err=np.nan)
    )
    assert int(out_mix.loc[0, "n_detections"]) == 5
    assert float(out_mix.loc[0, "ra"]) == 12.345 and float(out_mix.loc[0, "dec"]) == -10.5
    assert float(out_mix.loc[0, "ra_err"]) == 0.07 and float(out_mix.loc[0, "dec_err"]) == 0.09

    # (b) n_diag == 0 with N == 1 -> canonical (ra, dec) and (NaN, NaN)
    out_n0_1, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (
                0,
                60000.0,
                make_lsst_detections(
                    [360.0], [0.0], oids=[0], obs_idx=0, ra_err=[0.05], dec_err=[float("nan")]
                ),
            )
        ],
        make_lsst_objects([0], [0.0], [0.0], default_err=np.nan),
    )
    assert float(out_n0_1.loc[0, "ra"]) == 0.0 and float(out_n0_1.loc[0, "dec"]) == 0.0
    assert math.isnan(float(out_n0_1.loc[0, "ra_err"])) and math.isnan(float(out_n0_1.loc[0, "dec_err"]))

    # (c) n_diag == 0 with N >= 2 -> unweighted spherical mean + empirical SEM (std(ddof=1) / sqrt(N))
    ra_sem = [20.0, 20.0 + 0.3 / 3600.0, 20.0 - 0.15 / 3600.0]
    dec_sem = [0.0, 0.2 / 3600.0, -0.4 / 3600.0]
    exp_sem = _oracle_mean_position(ra_sem, dec_sem, None, None)
    sem_visits = [
        (
            i,
            60000.0 + i,
            make_lsst_detections(
                [ra_sem[i]], [dec_sem[i]], oids=[0], obs_idx=i, ra_err=[0.0], dec_err=[-1.0]
            ),
        )
        for i in range(3)
    ]
    out_sem, _ = run_update_sequence(
        ObjectUpdate(), sem_visits, make_lsst_objects([0], [ra_sem[0]], [dec_sem[0]], default_err=np.nan)
    )
    assert float(out_sem.loc[0, "ra"]) == pytest.approx(exp_sem[0], rel=1e-12, abs=1e-12)
    assert float(out_sem.loc[0, "dec"]) == pytest.approx(exp_sem[1], rel=1e-12, abs=1e-12)
    assert float(out_sem.loc[0, "ra_err"]) == pytest.approx(exp_sem[2], rel=1e-12, abs=1e-12)
    assert float(out_sem.loc[0, "dec_err"]) == pytest.approx(exp_sem[3], rel=1e-12, abs=1e-12)

    # Coincident positions with n_diag == 0 -> empirical SEM == 0.0
    coinc_visits = [
        (i, 60000.0 + i, make_lsst_detections([20.0], [5.0], oids=[0], obs_idx=i)) for i in range(3)
    ]
    out_coinc, _ = run_update_sequence(
        ObjectUpdate(), coinc_visits, make_lsst_objects([0], [20.0], [5.0], default_err=np.nan)
    )
    assert float(out_coinc.loc[0, "ra"]) == pytest.approx(20.0, abs=1e-12)
    assert float(out_coinc.loc[0, "dec"]) == pytest.approx(5.0, abs=1e-12)
    assert float(out_coinc.loc[0, "ra_err"]) == 0.0 and float(out_coinc.loc[0, "dec_err"]) == 0.0

    # (d) Absent ra_err/dec_err columns with N == 1 works cleanly
    out_noerr_1, _ = run_update_sequence(
        ObjectUpdate(),
        [(0, 60000.0, make_lsst_detections([30.0], [-5.0], oids=[0], obs_idx=0))],
        make_lsst_objects([0], [30.0], [-5.0], default_err=np.nan),
    )
    assert float(out_noerr_1.loc[0, "ra"]) == 30.0 and math.isnan(float(out_noerr_1.loc[0, "ra_err"]))


def test_object_update_excluded_bad_error_outlier_and_poles(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_sequence: Callable[..., tuple[pd.DataFrame, Workspace]],
) -> None:
    """Excluded >90-deg bad-error outliers leave n_diag>1 fits invariant, and seam/poles canonicalize."""
    # (a) Excluded bad-error outlier 100 deg away leaves n_diag==2 result bit-identical
    base_visits = [
        (0, 60000.0, make_lsst_detections([10.0], [0.0], oids=[0], obs_idx=0, ra_err=[0.05], dec_err=[0.06])),
        (
            1,
            60001.0,
            make_lsst_detections(
                [10.0 + 0.1 / 3600.0], [0.05 / 3600.0], oids=[0], obs_idx=1, ra_err=[0.08], dec_err=[0.04]
            ),
        ),
    ]
    base_out, _ = run_update_sequence(
        ObjectUpdate(), base_visits, make_lsst_objects([0], [10.0], [0.0], default_err=np.nan)
    )
    for bad_re, bad_de in ((float("nan"), 0.05), (0.05, 0.0), (0.05, -0.1)):
        pert_visits = [
            *base_visits,
            (
                2,
                60002.0,
                make_lsst_detections([110.0], [0.0], oids=[0], obs_idx=2, ra_err=[bad_re], dec_err=[bad_de]),
            ),
        ]
        pert_out, _ = run_update_sequence(
            ObjectUpdate(), pert_visits, make_lsst_objects([0], [10.0], [0.0], default_err=np.nan)
        )
        assert int(pert_out.loc[0, "n_detections"]) == 3
        for col in ("ra", "dec", "ra_err", "dec_err"):
            assert float(pert_out.loc[0, col]) == float(base_out.loc[0, col])

    # (b) RA 359.9999 / 0.0001 seam wraparound
    seam_visits = [
        (
            0,
            60000.0,
            make_lsst_detections([359.9999], [0.0], oids=[0], obs_idx=0, ra_err=[0.05], dec_err=[0.05]),
        ),
        (
            1,
            60001.0,
            make_lsst_detections([0.0001], [0.0], oids=[0], obs_idx=1, ra_err=[0.05], dec_err=[0.05]),
        ),
    ]
    seam_out, _ = run_update_sequence(
        ObjectUpdate(), seam_visits, make_lsst_objects([0], [359.9999], [0.0], default_err=np.nan)
    )
    assert float(seam_out.loc[0, "ra"]) == pytest.approx(0.0, abs=1e-12)
    assert float(seam_out.loc[0, "dec"]) == pytest.approx(0.0, abs=1e-12)

    # (c) Symmetric detections straddling exact north and south poles canonicalize ra == +0.0
    for pole_dec, ra_pair, err_pair in (
        (90.0, (0.0, 180.0), (0.05, 0.05)),
        (-90.0, (45.0, 225.0), (0.05, 0.05)),
        (90.0, (0.0, 180.0), (float("nan"), float("nan"))),
    ):
        d_near = 89.9999 if pole_dec > 0 else -89.9999
        pole_visits = [
            (
                0,
                60000.0,
                make_lsst_detections(
                    [ra_pair[0]], [d_near], oids=[0], obs_idx=0, ra_err=[err_pair[0]], dec_err=[err_pair[0]]
                ),
            ),
            (
                1,
                60001.0,
                make_lsst_detections(
                    [ra_pair[1]], [d_near], oids=[0], obs_idx=1, ra_err=[err_pair[1]], dec_err=[err_pair[1]]
                ),
            ),
        ]
        pole_out, _ = run_update_sequence(
            ObjectUpdate(), pole_visits, make_lsst_objects([0], [ra_pair[0]], [d_near], default_err=np.nan)
        )
        ra_val = float(pole_out.loc[0, "ra"])
        dec_val = float(pole_out.loc[0, "dec"])
        assert dec_val == pole_dec
        assert ra_val == 0.0 and math.copysign(1.0, ra_val) > 0.0


def test_object_update_sliding_window_first_last_mjd_and_untouched_objects(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_sequence: Callable[..., tuple[pd.DataFrame, Workspace]],
) -> None:
    """Sliding window trims n_detections & position while preserving all-time first_mjd and untouched rows."""
    objs_in = make_lsst_objects(
        [0, 1],
        [10.0010, 50.0],
        [0.0, -20.0],
        ra_err=[0.05, 0.04],
        dec_err=[0.05, 0.04],
        n_det=[2, 1],
        first_mjd=[0.0, 0.0],
        last_mjd=[100.0, 0.0],
        extra={"custom_tag": [101, 202]},
    )
    objs_snapshot = objs_in.copy(deep=True)
    visits = [
        (
            0,
            0.0,
            make_lsst_detections(
                [10.0010, 50.0],
                [0.0, -20.0],
                oids=[0, 1],
                obs_idx=0,
                ra_err=[0.05, 0.04],
                dec_err=[0.05, 0.04],
            ),
        ),
        (
            1,
            100.0,
            make_lsst_detections([10.0000], [0.0], oids=[0], obs_idx=1, ra_err=[0.05], dec_err=[0.05]),
        ),
        (
            2,
            400.0,
            make_lsst_detections([10.0002], [0.0], oids=[0], obs_idx=2, ra_err=[0.05], dec_err=[0.05]),
        ),
    ]

    # history_window=360.0 -> window [40.0, 400.0] contains {100.0, 400.0} only; first_mjd stays 0.0
    out_360, _ = run_update_sequence(ObjectUpdate(history_window=360.0), visits, objs_in)
    exp_360 = _oracle_mean_position([10.0000, 10.0002], [0.0, 0.0], [0.05, 0.05], [0.05, 0.05])
    assert int(out_360.loc[0, "n_detections"]) == 2
    assert float(out_360.loc[0, "first_mjd"]) == 0.0 and float(out_360.loc[0, "last_mjd"]) == 400.0
    assert float(out_360.loc[0, "ra"]) == pytest.approx(exp_360[0], rel=1e-12, abs=1e-12)
    assert float(out_360.loc[0, "ra_err"]) == pytest.approx(exp_360[2], rel=1e-12, abs=1e-12)

    # Object 1 (undetected at MJD 400) preserves all original columns and leaves new band columns uncorrupted
    orig_cols = list(objs_snapshot.columns)
    pd.testing.assert_series_equal(out_360[orig_cols].iloc[1], objs_snapshot.iloc[1], check_exact=True)
    for b in LSST_BANDS:
        assert pd.isna(out_360.loc[1, f"{b}_flux_ndata"])
        for m in BAND_FLUX_FLOAT_METRICS:
            assert math.isnan(float(out_360.loc[1, f"{b}_{m}"]))
    # Input objects DataFrame (including retained custom column) is isolated even under CoW=0
    out_360.loc[0, "ra"] = -999.0
    out_360.loc[0, "custom_tag"] = -777
    pd.testing.assert_frame_equal(objs_in, objs_snapshot, check_exact=True)

    # Single-object retained column isolation under CoW=0
    single_in = make_lsst_objects([0], [10.0], [0.0], default_err=np.nan, extra={"custom_tag": [55]})
    single_snap = single_in.copy(deep=True)
    single_out, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (
                0,
                60000.0,
                make_lsst_detections([10.0001], [0.0], oids=[0], obs_idx=0, ra_err=[0.05], dec_err=[0.05]),
            )
        ],
        single_in,
    )
    single_out.loc[0, "custom_tag"] = -123
    pd.testing.assert_frame_equal(single_in, single_snap, check_exact=True)

    # history_window=0.0 -> current epoch 400.0 only, while first_mjd stays 0.0
    out_0, _ = run_update_sequence(ObjectUpdate(history_window=0.0), visits, objs_snapshot.copy(deep=True))
    assert int(out_0.loc[0, "n_detections"]) == 1
    assert float(out_0.loc[0, "ra"]) == 10.0002
    assert float(out_0.loc[0, "first_mjd"]) == 0.0 and float(out_0.loc[0, "last_mjd"]) == 400.0

    # history_window=+inf -> all 3 epochs {0.0, 100.0, 400.0} included
    out_inf, _ = run_update_sequence(
        ObjectUpdate(history_window=math.inf), visits, objs_snapshot.copy(deep=True)
    )
    exp_inf = _oracle_mean_position([10.0010, 10.0000, 10.0002], [0.0, 0.0, 0.0], [0.05] * 3, [0.05] * 3)
    assert int(out_inf.loc[0, "n_detections"]) == 3
    assert float(out_inf.loc[0, "ra"]) == pytest.approx(exp_inf[0], rel=1e-12, abs=1e-12)
    assert float(out_inf.loc[0, "first_mjd"]) == 0.0 and float(out_inf.loc[0, "last_mjd"]) == 400.0

    # Duplicate objects["local_object_id"] raises ValueError
    dup_objs = make_lsst_objects([0, 0], [10.0, 10.0], [0.0, 0.0], default_err=np.nan)
    with pytest.raises(ValueError, match="unique"):
        run_update_sequence(
            ObjectUpdate(),
            [
                (
                    0,
                    60000.0,
                    make_lsst_detections([10.0], [0.0], oids=[0], obs_idx=0, ra_err=[0.05], dec_err=[0.05]),
                )
            ],
            dup_objs,
        )

    # Null and unmatched local_object_id rows in detections and history are skipped cleanly
    null_visits = [
        (
            0,
            60000.0,
            make_lsst_detections(
                [10.0, 11.0],
                [0.0, 0.0],
                oids=[pd.NA, 999],
                obs_idx=0,
                ra_err=[0.05, 0.05],
                dec_err=[0.05, 0.05],
            ),
        ),
        (
            1,
            60001.0,
            make_lsst_detections(
                [10.0, 11.0],
                [0.0, 0.0],
                oids=[pd.NA, 999],
                obs_idx=1,
                ra_err=[0.05, 0.05],
                dec_err=[0.05, 0.05],
            ),
        ),
    ]
    untouched_objs = make_lsst_objects([0], [10.0], [0.0], ra_err=[0.05], dec_err=[0.05])
    out_skip, _ = run_update_sequence(ObjectUpdate(), null_visits, untouched_objs)
    pd.testing.assert_frame_equal(out_skip, untouched_objs, check_exact=True)


def test_object_update_multi_object_scene_and_edge_cases(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_sequence: Callable[..., tuple[pd.DataFrame, Workspace]],
) -> None:
    """ObjectUpdate preserves >2**53 IDs, multi-object chronological scenes, unsorted objects, and Rule 6."""
    # (a) >2**53 int64 local_object_id across 5 chronological visits
    big_oid = (1 << 60) + 5
    raw_epochs = [
        (0, 60000.0, 123.4567, -12.3456, 0.04, 0.06),
        (1, 60005.0, 123.4568, -12.3455, 0.07, 0.05),
        (2, 60010.0, 123.4566, -12.3457, 0.05, 0.09),
        (3, 60015.0, 123.4569, -12.3454, 0.06, 0.04),
        (4, 60020.0, 123.45675, -12.34555, 0.03, 0.05),
    ]
    chrono = [
        (o, m, make_lsst_detections([r], [d], oids=[big_oid], obs_idx=o, ra_err=[re], dec_err=[de]))
        for o, m, r, d, re, de in raw_epochs
    ]
    out_big, _ = run_update_sequence(
        ObjectUpdate(),
        chrono,
        make_lsst_objects([big_oid], [raw_epochs[0][2]], [raw_epochs[0][3]], default_err=np.nan),
    )
    exp_big = _oracle_mean_position(
        [e[2] for e in raw_epochs],
        [e[3] for e in raw_epochs],
        [e[4] for e in raw_epochs],
        [e[5] for e in raw_epochs],
    )
    assert int(out_big.loc[0, "local_object_id"]) == big_oid
    assert int(out_big.loc[0, "n_detections"]) == 5
    assert float(out_big.loc[0, "ra"]) == pytest.approx(exp_big[0], rel=1e-12, abs=1e-12)
    assert float(out_big.loc[0, "dec"]) == pytest.approx(exp_big[1], rel=1e-12, abs=1e-12)

    # (a2) Chronological 2-object multi-object update + multi-object no-match/null-ID visit
    two_obj_chrono = [
        (
            0,
            60000.0,
            make_lsst_detections(
                [10.0, 20.0], [0.0, 1.0], oids=[0, 1], obs_idx=0, ra_err=[0.04, 0.05], dec_err=[0.06, 0.04]
            ),
        ),
        (
            1,
            60005.0,
            make_lsst_detections(
                [10.0002, 19.9999],
                [-0.00004, 0.99996],
                oids=[0, 1],
                obs_idx=1,
                ra_err=[0.05, 0.04],
                dec_err=[0.05, 0.05],
            ),
        ),
        (
            2,
            60010.0,
            make_lsst_detections(
                [10.00005, 20.00005],
                [0.00001, 1.00001],
                oids=[0, 1],
                obs_idx=2,
                ra_err=[0.03, 0.05],
                dec_err=[0.04, 0.06],
            ),
        ),
    ]
    two_init = make_lsst_objects([0, 1], [10.0, 20.0], [0.0, 1.0], default_err=np.nan)
    out_2c, _ = run_update_sequence(ObjectUpdate(), two_obj_chrono, two_init.copy(deep=True))
    assert out_2c["n_detections"].tolist() == [3, 3]
    assert out_2c["first_mjd"].tolist() == [60000.0, 60000.0]
    assert out_2c["last_mjd"].tolist() == [60010.0, 60010.0]

    out_2_nomatch, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (
                1,
                60005.0,
                make_lsst_detections(
                    [10.0, 20.0],
                    [0.0, 1.0],
                    oids=[pd.NA, 999],
                    obs_idx=1,
                    ra_err=[0.05, 0.05],
                    dec_err=[0.05, 0.05],
                ),
            )
        ],
        two_init.copy(deep=True),
    )
    pd.testing.assert_frame_equal(out_2_nomatch, two_init, check_exact=True)

    # Mixed matched + unmatched + duplicate IDs within one visit
    out_1_masked, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (
                0,
                60000.0,
                make_lsst_detections(
                    [10.0, 50.0],
                    [0.0, 0.0],
                    oids=[0, 99],
                    obs_idx=0,
                    ra_err=[0.05, 0.05],
                    dec_err=[0.05, 0.05],
                ),
            ),
            (
                1,
                60005.0,
                make_lsst_detections(
                    [50.0, 10.0001, 10.0002],
                    [0.0, 0.0, 0.0],
                    oids=[99, 0, 0],
                    obs_idx=1,
                    ra_err=[0.05, 0.06, 0.04],
                    dec_err=[0.05, 0.06, 0.04],
                ),
            ),
        ],
        make_lsst_objects([0], [10.0], [0.0], default_err=np.nan),
    )
    exp_1m = _oracle_mean_position(
        [10.0, 10.0001, 10.0002], [0.0, 0.0, 0.0], [0.05, 0.06, 0.04], [0.05, 0.06, 0.04]
    )
    assert int(out_1_masked.loc[0, "n_detections"]) == 3
    assert float(out_1_masked.loc[0, "ra"]) == pytest.approx(exp_1m[0], rel=1e-12, abs=1e-12)
    assert float(out_1_masked.loc[0, "ra_err"]) == pytest.approx(exp_1m[2], rel=1e-12, abs=1e-12)

    # All-NaN float64 local_object_id archived in history skips cleanly; non-null float still raises
    nan_oid_det = make_lsst_detections(
        [10.0], [0.0], oids=[np.nan], oid_dtype=np.float64, obs_idx=0, ra_err=[0.05], dec_err=[0.05]
    )
    out_nan_oid, _ = run_update_sequence(
        ObjectUpdate(),
        [
            (0, 60000.0, nan_oid_det),
            (
                1,
                60005.0,
                make_lsst_detections([10.0002], [0.0], oids=[0], obs_idx=1, ra_err=[0.06], dec_err=[0.07]),
            ),
        ],
        make_lsst_objects([0], [10.0002], [0.0], default_err=np.nan),
    )
    assert int(out_nan_oid.loc[0, "n_detections"]) == 1 and float(out_nan_oid.loc[0, "ra"]) == 10.0002

    bad_float_oid = nan_oid_det.copy()
    bad_float_oid["local_object_id"] = np.array([1.5], dtype=np.float64)
    with pytest.raises(ValueError, match="local_object_id"):
        run_update_sequence(
            ObjectUpdate(),
            [
                (0, 60000.0, bad_float_oid),
                (
                    1,
                    60005.0,
                    make_lsst_detections(
                        [10.0002], [0.0], oids=[0], obs_idx=1, ra_err=[0.06], dec_err=[0.07]
                    ),
                ),
            ],
            make_lsst_objects([0], [10.0002], [0.0], default_err=np.nan),
        )

    # PipelineEmulator Rule-6 build-time validation: accepts after association, rejects without provider
    emu_ok = PipelineEmulator(
        [SceneStage(), CandidatesStage(), DetectionStage(), BipartiteAssociation(), ObjectUpdate()],
        stamp_size=11,
    )
    assert emu_ok is not None
    with pytest.raises(PipelineOrderError, match="local_object_id"):
        PipelineEmulator([SceneStage(), CandidatesStage(), DetectionStage(), ObjectUpdate()], stamp_size=11)

    # (b) End-to-end 2-object scene with BipartiteAssociation + ObjectUpdate across 4 visits
    assoc = BipartiteAssociation(radius=1.0)
    updater = ObjectUpdate(history_window=360.0)
    work = make_workspace(survey_info=simple_survey_info, seed=31)
    history = work._get_internal("history")

    # Object 0 near (10.0, 0.0), Object 1 near (10.005, 0.0) (~18" apart)
    scene_visits = [
        (0, 60000.0, [10.0, 10.005], [0.0, 0.0], [0.05, 0.06], [0.05, 0.04]),
        (
            1,
            60010.0,
            [10.0 + 0.08 / 3600.0, 10.005 - 0.12 / 3600.0],
            [0.04 / 3600.0, -0.05 / 3600.0],
            [0.06, 0.05],
            [0.04, 0.07],
        ),
        (2, 60020.0, [10.0 - 0.05 / 3600.0], [-0.03 / 3600.0], [0.04], [0.06]),
        (
            3,
            60030.0,
            [10.0 + 0.02 / 3600.0, 10.005 + 0.15 / 3600.0],
            [0.01 / 3600.0, 0.10 / 3600.0],
            [0.05, 0.04],
            [0.05, 0.05],
        ),
    ]
    for obs_idx, mjd, ras, decs, res, des in scene_visits:
        visit = make_lsst_visit(obs_idx=obs_idx, mjd=mjd)
        work._clear_visit_products()
        work._set_visit(visit)
        work._products["detections"] = make_lsst_detections(
            ras, decs, obs_idx=obs_idx, ra_err=res, dec_err=des, score=[0.9] * len(ras)
        )
        run_stage_in_workspace(work, assoc, 1)
        run_stage_in_workspace(work, updater, 2)
        history._append_visit(
            visit, work._get_internal("detections"), None, work._get_internal("objects"), scene_id=0
        )

    final_objs = work._get_internal("objects")
    assert final_objs["local_object_id"].tolist() == [0, 1]
    assert final_objs["n_detections"].tolist() == [4, 3]
    assert final_objs["first_mjd"].tolist() == [60000.0, 60000.0]
    assert final_objs["last_mjd"].tolist() == [60030.0, 60030.0]

    exp0 = _oracle_mean_position(
        [10.0, 10.0 + 0.08 / 3600.0, 10.0 - 0.05 / 3600.0, 10.0 + 0.02 / 3600.0],
        [0.0, 0.04 / 3600.0, -0.03 / 3600.0, 0.01 / 3600.0],
        [0.05, 0.06, 0.04, 0.05],
        [0.05, 0.04, 0.06, 0.05],
    )
    exp1 = _oracle_mean_position(
        [10.005, 10.005 - 0.12 / 3600.0, 10.005 + 0.15 / 3600.0],
        [0.0, -0.05 / 3600.0, 0.10 / 3600.0],
        [0.06, 0.05, 0.04],
        [0.04, 0.07, 0.05],
    )
    for row_i, exp in ((0, exp0), (1, exp1)):
        assert float(final_objs.loc[row_i, "ra"]) == pytest.approx(exp[0], rel=1e-12, abs=1e-12)
        assert float(final_objs.loc[row_i, "dec"]) == pytest.approx(exp[1], rel=1e-12, abs=1e-12)
        assert float(final_objs.loc[row_i, "ra_err"]) == pytest.approx(exp[2], rel=1e-12, abs=1e-12)
        assert float(final_objs.loc[row_i, "dec_err"]) == pytest.approx(exp[3], rel=1e-12, abs=1e-12)

    # (c) Unsorted objects["local_object_id"], non-default detection index, and nullable Float64 errors
    unsorted_objs = make_lsst_objects(
        [5, 2], [20.0, 10.0], [0.0, 0.0], default_err=np.nan, extra={"custom_tag": [100, 200]}
    )
    det_nondef = make_lsst_detections(
        [99.0, 10.0001, 20.0002],
        [0.0, 0.0, 0.0],
        oids=[pd.NA, 2, 5],
        obs_idx=1,
        ra_err=pd.array([0.05, pd.NA, 0.08], dtype=pd.Float64Dtype()),
        dec_err=pd.array([0.05, 0.05, 0.06], dtype=pd.Float64Dtype()),
        index=[7, 13, 19],
    )
    out_unsorted, _ = run_update_sequence(ObjectUpdate(), [(1, 60005.0, det_nondef)], unsorted_objs)
    assert out_unsorted["local_object_id"].tolist() == [5, 2]
    assert out_unsorted["custom_tag"].tolist() == [100, 200]
    assert float(out_unsorted.loc[0, "ra"]) == pytest.approx(20.0002)
    assert float(out_unsorted.loc[0, "ra_err"]) == pytest.approx(0.08)
    assert float(out_unsorted.loc[1, "ra"]) == pytest.approx(10.0001)
    assert math.isnan(float(out_unsorted.loc[1, "ra_err"]))


def _concat_band_updates(work: Workspace) -> pd.DataFrame:
    """Concatenate nested ``band_updates`` chunks buffered on ``work``."""
    chunks = work._nested_rows_snapshot().get("band_updates", [])
    if not chunks:
        cols = ["local_object_id", *(c for c, _ in BAND_UPDATES_SUBCOLUMNS)]
        return pd.DataFrame({c: pd.Series([], dtype=object) for c in cols})
    return pd.concat(chunks, ignore_index=True)


def test_object_update_bands_validation_compatibility_and_columns(
    make_survey_info: Callable[..., SurveyInfo],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_visits: Callable[..., tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]],
) -> None:
    """ObjectUpdate validates bands, declares full columns, checks compatibility, and pickles cleanly."""
    default = ObjectUpdate()
    assert default.bands == LSST_BANDS
    assert len(default.columns) == 8 * 6 + 11 + 1
    with pytest.raises(AttributeError):
        default.bands = ("g", "r")  # type: ignore[misc]

    custom = ObjectUpdate(history_window=120.0, bands=("g", "r"))
    assert custom.bands == ("g", "r")
    assert len(custom.columns) == 8 * 2 + 11 + 1
    obj_specs = [c for c in custom.columns if c.row_kind == "object"]
    det_specs = [c for c in custom.columns if c.row_kind == "detection"]
    nest_specs = [c for c in custom.columns if c.row_kind == "nested"]
    assert [c.name for c in obj_specs] == [f"{b}_{m}" for b in ("g", "r") for m in BAND_FLUX_METRICS]
    assert [c.name for c in det_specs] == [name for name, _ in OBJECT_DELTA_DET_COLUMNS]
    assert len(nest_specs) == 1 and nest_specs[0].name == "band_updates"
    assert nest_specs[0].subcolumns == BAND_UPDATES_SUBCOLUMNS

    rt = pickle.loads(pickle.dumps(custom))
    assert rt.history_window == 120.0 and rt.bands == ("g", "r") and rt.columns == custom.columns

    for bad_bands in ((), [], ("r", "r"), "gr", [1, "r"]):
        with pytest.raises(ValueError):
            ObjectUpdate(bands=bad_bands)  # type: ignore[arg-type]

    # check_compatibility accepts subset filters and empty ObsTable, rejects unsupported filter
    ok_survey = make_survey_info("lsst", times=(60000.0, 60010.0), filters=("g", "r"))
    empty_survey = make_survey_info("lsst", n_visits=0)
    custom.check_compatibility(ok_survey)
    custom.check_compatibility(empty_survey)

    bad_survey = make_survey_info("lsst", times=(60000.0, 60010.0), filters=("g", "z"))
    with pytest.raises(CompatibilityError, match=r"z.*g.*r"):
        custom.check_compatibility(bad_survey)

    # Runtime visit filter outside configured bands raises ValueError
    det = make_lsst_detections([10.0], [0.0], oids=[0], obs_idx=0, flux=[100.0], fluxerr=[10.0])
    objs = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)
    with pytest.raises(ValueError, match="z"):
        run_update_visits(custom, [(0, 60000.0, "z", det)], objs)


def test_object_update_multi_band_lifecycle_and_aging(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_visits: Callable[..., tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]],
) -> None:
    """Full 6-band >720d lifecycle verifies 48 object cols, 11 deltas, band_updates order, and windows."""
    # Visit timeline for object 0:
    # v0: day 0, u (100 +/- 10)
    # v1: day 10, g (200 +/- 20)
    # v2: day 20, r (300 +/- 15)
    # v3: day 100, g (260 +/- 10)  -> partial aging target later
    # v4: day 380, r (340 +/- 10)  -> window [20, 380]: u(0) & g(10) age out simultaneously!
    #                                 u blanks completely; g ages partially (keeps day 100 only);
    #                                 r keeps day 20 & 380.
    # v5: day 420, r (380 +/- 12)  -> window [60, 420]: r(20) ages out (OWN band -> NO band_updates row!)
    # v6: day 750, i (500 +/- 25)  -> window [390, 750]: g(100) & r(380) age out (g blanks, r keeps 420)
    raw = [
        (0, 0.0, "u", 100.0, 10.0),
        (1, 10.0, "g", 200.0, 20.0),
        (2, 20.0, "r", 300.0, 15.0),
        (3, 100.0, "g", 260.0, 10.0),
        (4, 380.0, "r", 340.0, 10.0),
        (5, 420.0, "r", 380.0, 12.0),
        (6, 750.0, "i", 500.0, 25.0),
    ]
    visits = [
        (
            obs,
            mjd,
            band,
            make_lsst_detections(
                [10.0], [0.0], oids=[0], obs_idx=obs, ra_err=[0.05], dec_err=[0.05], flux=[f], fluxerr=[e]
            ),
        )
        for obs, mjd, band, f, e in raw
    ]
    objs_init = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)
    out_objs, work, snaps = run_update_visits(ObjectUpdate(history_window=360.0), visits, objs_init)
    assert out_objs is not None

    # All 48 top-level {band}_flux_* columns present with exact dtypes
    for b in LSST_BANDS:
        assert out_objs[f"{b}_flux_ndata"].dtype == pd.Int64Dtype()
        for m in BAND_FLUX_FLOAT_METRICS:
            assert out_objs[f"{b}_{m}"].dtype == np.float64

    # All 11 stage-added detection delta columns + framework obj_ra/obj_dec archived in history
    h_det = work._get_internal("history").detections
    for col_name, col_dt in OBJECT_DELTA_DET_COLUMNS:
        assert col_name in h_det.columns
        assert h_det[col_name].dtype == col_dt
    assert "obj_ra" in h_det.columns and "obj_dec" in h_det.columns

    # Check band_updates emissions:
    # - obs 4: u and g simultaneously aged out -> emitted in LSST_BANDS order ("u", then "g")
    # - obs 5: own band "r" aged out -> ZERO band_updates rows for obs 5!
    # - obs 6: g and r aged out -> emitted in LSST_BANDS order ("g", then "r")
    bu = _concat_band_updates(work)
    assert list(zip(bu["obs_idx"].tolist(), bu["filter"].tolist(), strict=True)) == [
        (4, "u"),
        (4, "g"),
        (6, "g"),
        (6, "r"),
    ]
    # Verify exact values at obs 4 (u blanked, g partially aged to day 100 only)
    assert int(bu.loc[0, "flux_ndata"]) == 0 and math.isnan(float(bu.loc[0, "flux_mean"]))
    assert int(bu.loc[1, "flux_ndata"]) == 1 and float(bu.loc[1, "flux_mean"]) == pytest.approx(260.0)
    assert math.isnan(float(bu.loc[1, "flux_sigma"]))
    # Verify obs 5 own-band aging reflected in detection deltas (r keeps only day 380 & 420)
    exp_r5 = _compute_band_summary(np.array([340.0, 380.0]), np.array([10.0, 12.0]), np.array([380.0, 420.0]))
    assert int(h_det.loc[5, "band_flux_ndata"]) == exp_r5[2]
    assert float(h_det.loc[5, "band_flux_mean"]) == pytest.approx(exp_r5[0], rel=1e-12)
    assert float(h_det.loc[5, "band_flux_max_slope"]) == pytest.approx((380.0 - 340.0) / 40.0, rel=1e-12)
    # Final object state at obs 6: r keeps only day 420, i has day 750, u/g/z/y are blank
    assert int(out_objs.loc[0, "r_flux_ndata"]) == 1 and float(out_objs.loc[0, "r_flux_mean"]) == 380.0
    assert int(out_objs.loc[0, "i_flux_ndata"]) == 1 and float(out_objs.loc[0, "i_flux_mean"]) == 500.0
    for blank_b in ("u", "g", "z", "y"):
        assert int(out_objs.loc[0, f"{blank_b}_flux_ndata"]) == 0
        assert math.isnan(float(out_objs.loc[0, f"{blank_b}_flux_mean"]))
    assert snaps[4] is not None and int(snaps[4].loc[0, "g_flux_ndata"]) == 1

    # Custom reversed band order emits simultaneous band_updates strictly in self.bands order
    rev_visits = [
        (
            obs,
            mjd,
            band,
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=obs,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[100.0],
                fluxerr=[10.0],
            ),
        )
        for obs, mjd, band in ((0, 0.0, "g"), (1, 10.0, "z"), (2, 400.0, "r"))
    ]
    _, work_rev, _ = run_update_visits(
        ObjectUpdate(history_window=360.0, bands=("z", "g", "r")), rev_visits, objs_init
    )
    bu_rev = _concat_band_updates(work_rev)
    assert bu_rev["filter"].tolist() == ["z", "g"]

    # history_window=0.0 ages out previous band at every advancing epoch; +inf never emits band_updates
    _, work_w0, _ = run_update_visits(ObjectUpdate(history_window=0.0), rev_visits, objs_init)
    bu_w0 = _concat_band_updates(work_w0)
    assert list(zip(bu_w0["obs_idx"].tolist(), bu_w0["filter"].tolist(), strict=True)) == [(1, "g"), (2, "z")]

    out_inf, work_inf, _ = run_update_visits(ObjectUpdate(history_window=math.inf), visits, objs_init)
    assert len(_concat_band_updates(work_inf)) == 0
    assert out_inf is not None and int(out_inf.loc[0, "n_detections"]) == 7
    assert int(out_inf.loc[0, "u_flux_ndata"]) == 1 and int(out_inf.loc[0, "g_flux_ndata"]) == 2
    assert int(out_inf.loc[0, "r_flux_ndata"]) == 3 and int(out_inf.loc[0, "i_flux_ndata"]) == 1


def test_object_update_band_blanking_no_duplicate_updates(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_visits: Callable[..., tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]],
) -> None:
    """Aged-out bands blank to ndata=0 + 7 NaNs once with zero duplicate band_updates on later visits."""
    visits = [
        (
            0,
            0.0,
            "g",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=0,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[150.0],
                fluxerr=[10.0],
            ),
        ),
        (
            1,
            100.0,
            "r",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=1,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[200.0],
                fluxerr=[10.0],
            ),
        ),
        (
            2,
            400.0,
            "r",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=2,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[220.0],
                fluxerr=[10.0],
            ),
        ),
        (
            3,
            410.0,
            "i",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=3,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[180.0],
                fluxerr=[10.0],
            ),
        ),
        (
            4,
            420.0,
            "z",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=4,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[190.0],
                fluxerr=[10.0],
            ),
        ),
    ]
    objs_init = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)
    out_objs, work, _ = run_update_visits(ObjectUpdate(history_window=360.0), visits, objs_init)
    assert out_objs is not None
    assert int(out_objs.loc[0, "g_flux_ndata"]) == 0
    for m in BAND_FLUX_FLOAT_METRICS:
        assert math.isnan(float(out_objs.loc[0, f"g_{m}"]))
    bu = _concat_band_updates(work)
    assert len(bu) == 1
    assert int(bu.loc[0, "obs_idx"]) == 2 and bu.loc[0, "filter"] == "g" and int(bu.loc[0, "flux_ndata"]) == 0
    for m in BAND_FLUX_FLOAT_METRICS:
        assert math.isnan(float(bu.loc[0, m]))

    # Mixed-validity band (ndata=0 with finite flux_min/max=100.0) still emits band_updates when aged out
    mixed_visits = [
        (
            0,
            0.0,
            "g",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=0,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[100.0],
                fluxerr=[np.nan],
            ),
        ),
        (
            1,
            400.0,
            "r",
            make_lsst_detections(
                [10.0],
                [0.0],
                oids=[0],
                obs_idx=1,
                ra_err=[0.05],
                dec_err=[0.05],
                flux=[200.0],
                fluxerr=[10.0],
            ),
        ),
    ]
    out_mix, work_mix, _ = run_update_visits(ObjectUpdate(history_window=360.0), mixed_visits, objs_init)
    assert out_mix is not None and math.isnan(float(out_mix.loc[0, "g_flux_min"]))
    bu_mix = _concat_band_updates(work_mix)
    assert (
        len(bu_mix) == 1 and bu_mix.loc[0, "filter"] == "g" and math.isnan(float(bu_mix.loc[0, "flux_min"]))
    )


def test_object_update_multi_object_spawn_and_multiyear_aging(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_visits: Callable[..., tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]],
) -> None:
    """Multi-object spawns with pd.NA ndata and multi-year no-aging/expiry-strip transitions stay exact."""

    # Visit 0 (day 0, r): Object 0 created
    # Visit 1 (day 50, g): Object 1 & Object 2 spawned via _safe_concat_frames (pd.NA in {b}_flux_ndata);
    #                      only Object 1 detected -> Object 0 untouched, Object 2 keeps pd.NA!
    # Visit 2 (day 365, u): Object 0 ages out day 0 r -> (0, 2, "r"); Object 2 initializes with 0 band_updates
    # Visit 3 (day 450, r): Object 0 no aging (Case B shortcut: h_cnt == prev_n_det == 1) -> 0 band_updates
    # Visit 4 (day 500, g): Object 0 no aging (Case B shortcut: h_cnt == prev_n_det == 2) -> 0 band_updates
    # Visit 5 (day 520, g): Object 0 no aging (Case B shortcut: h_cnt == prev_n_det == 3) -> 0 band_updates
    # Visit 6 (day 730, r): Object 0 window [370, 730] -> day 365 u ages out via Case C narrow expiry strip!
    # Visit 7 (day 1000, i): Object 0 window [640, 1000] -> day 450 r, 500 g, 520 g expire (g blanks, r=730)
    def _det(obs: int, oids: list[int], fluxes: list[float]) -> pd.DataFrame:
        n = len(oids)
        return make_lsst_detections(
            [10.0 + i for i in range(n)],
            [0.0] * n,
            oids=oids,
            obs_idx=obs,
            ra_err=[0.05] * n,
            dec_err=[0.05] * n,
            flux=fluxes,
            fluxerr=[10.0] * n,
        )

    visits = [
        (0, 0.0, "r", _det(0, [0], [100.0])),
        (1, 50.0, "g", _det(1, [1], [200.0])),
        (2, 365.0, "u", _det(2, [0, 2], [110.0, 300.0])),
        (3, 450.0, "r", _det(3, [0], [150.0])),
        (4, 500.0, "g", _det(4, [0], [210.0])),
        (5, 520.0, "g", _det(5, [0], [250.0])),
        (6, 730.0, "r", _det(6, [0], [180.0])),
        (7, 1000.0, "i", _det(7, [0], [400.0])),
    ]
    spawn_by_obs = {
        0: make_lsst_objects([0], [10.0], [0.0], default_err=0.05, mjd=0.0),
        1: make_lsst_objects([1, 2], [11.0, 12.0], [0.0, 0.0], default_err=0.05, mjd=50.0),
    }
    out_objs, work, snaps = run_update_visits(
        ObjectUpdate(history_window=360.0), visits, spawn_by_obs=spawn_by_obs
    )
    assert out_objs is not None

    # After Visit 1: Object 0 keeps r_flux_ndata==1, Object 1 has g_flux_ndata==1, Object 2 is pd.NA
    snap1 = snaps[1]
    assert snap1 is not None
    assert int(snap1.loc[0, "r_flux_ndata"]) == 1 and int(snap1.loc[0, "g_flux_ndata"]) == 0
    assert int(snap1.loc[1, "g_flux_ndata"]) == 1 and int(snap1.loc[1, "r_flux_ndata"]) == 0
    assert pd.isna(snap1.loc[2, "g_flux_ndata"]) and pd.isna(snap1.loc[2, "r_flux_ndata"])

    # After Visit 2: Object 2 initialized cleanly with u_flux_ndata==1 and others 0
    snap2 = snaps[2]
    assert snap2 is not None
    assert int(snap2.loc[2, "u_flux_ndata"]) == 1 and int(snap2.loc[2, "g_flux_ndata"]) == 0

    # Check exact band_updates sequence for Object 0 across the 1000-day baseline:
    # - obs 2 (day 365): day 0 r expired (365 - 360 = 5 > 0) -> (0, 2, "r")
    # - obs 3..5: ZERO band_updates (Case B no-aging shortcut across days 450, 500, 520)
    # - obs 6 (day 730): u (day 365) expired via narrow strip
    # - obs 7 (day 1000): g (days 500 & 520) blanked and r (day 450 expired, day 730 remains) updated
    bu = _concat_band_updates(work)
    assert list(
        zip(bu["local_object_id"].tolist(), bu["obs_idx"].tolist(), bu["filter"].tolist(), strict=True)
    ) == [
        (0, 2, "r"),
        (0, 6, "u"),
        (0, 7, "g"),
        (0, 7, "r"),
    ]
    assert int(bu.loc[0, "flux_ndata"]) == 0
    assert int(bu.loc[1, "flux_ndata"]) == 0
    assert int(bu.loc[2, "flux_ndata"]) == 0
    assert int(bu.loc[3, "flux_ndata"]) == 1 and float(bu.loc[3, "flux_mean"]) == pytest.approx(180.0)
    assert int(out_objs.loc[0, "n_detections"]) == 2
    assert float(out_objs.loc[0, "first_mjd"]) == 0.0 and float(out_objs.loc[0, "last_mjd"]) == 1000.0
    assert int(out_objs.loc[1, "g_flux_ndata"]) == 1 and int(out_objs.loc[2, "u_flux_ndata"]) == 1


def test_object_update_preserves_history_homogeneity(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Mixed empty/null-oid/unmatched/no-objects/matched visits keep SceneHistory homogeneous and isolated."""
    stage = ObjectUpdate(history_window=360.0)
    work = make_workspace(survey_info=simple_survey_info, seed=41)
    history = work._get_internal("history")
    objs = make_lsst_objects([0], [10.0], [0.0], default_err=0.05)

    # Visit 0: objects is None, non-empty detection
    v0 = make_lsst_visit(obs_idx=0, mjd=60000.0, band="r")
    det0 = make_lsst_detections(
        [10.0], [0.0], oids=[0], obs_idx=0, ra_err=[0.05], dec_err=[0.05], flux=[100.0], fluxerr=[10.0]
    )
    det0_snap = det0.copy(deep=True)
    work._set_visit(v0)
    work._products["objects"] = None
    work._products["detections"] = det0
    run_stage_in_workspace(work, stage, 1)
    out_det0 = work._get_internal("detections")
    assert out_det0 is not None and pd.isna(out_det0.loc[0, "obj_n_detections"])
    history._append_visit(
        v0, work._get_internal("detections"), None, work._get_internal("objects"), scene_id=0
    )
    out_det0.loc[0, "flux"] = -999.0
    pd.testing.assert_frame_equal(det0, det0_snap, check_exact=True)
    assert history._det_homogeneous is True

    # Visit 1: empty detections (len == 0)
    v1 = make_lsst_visit(obs_idx=1, mjd=60001.0, band="g")
    work._clear_visit_products()
    work._set_visit(v1)
    work._products["objects"] = objs
    work._products["detections"] = det0.iloc[:0].copy()
    run_stage_in_workspace(work, stage, 1)
    history._append_visit(
        v1, work._get_internal("detections"), None, work._get_internal("objects"), scene_id=0
    )
    assert history._det_homogeneous is True

    # Visit 2: all-null local_object_id detections
    v2 = make_lsst_visit(obs_idx=2, mjd=60002.0, band="r")
    det2 = make_lsst_detections(
        [10.0], [0.0], oids=[pd.NA], obs_idx=2, ra_err=[0.05], dec_err=[0.05], flux=[100.0], fluxerr=[10.0]
    )
    work._clear_visit_products()
    work._set_visit(v2)
    work._products["detections"] = det2
    run_stage_in_workspace(work, stage, 1)
    history._append_visit(
        v2, work._get_internal("detections"), None, work._get_internal("objects"), scene_id=0
    )
    assert history._det_homogeneous is True

    # Visit 3: unmatched local_object_id=999
    v3 = make_lsst_visit(obs_idx=3, mjd=60003.0, band="i")
    det3 = make_lsst_detections(
        [10.0], [0.0], oids=[999], obs_idx=3, ra_err=[0.05], dec_err=[0.05], flux=[100.0], fluxerr=[10.0]
    )
    work._clear_visit_products()
    work._set_visit(v3)
    work._products["detections"] = det3
    run_stage_in_workspace(work, stage, 1)
    history._append_visit(
        v3, work._get_internal("detections"), None, work._get_internal("objects"), scene_id=0
    )
    assert history._det_homogeneous is True

    # Visit 4: matched detection with non-default detections.index=[11, 27]
    v4 = make_lsst_visit(obs_idx=4, mjd=60004.0, band="r")
    det4 = make_lsst_detections(
        [99.0, 10.0],
        [0.0, 0.0],
        oids=[pd.NA, 0],
        obs_idx=4,
        ra_err=[0.05, 0.05],
        dec_err=[0.05, 0.05],
        flux=[50.0, 250.0],
        fluxerr=[5.0, 12.0],
        index=[11, 27],
    )
    det4_snap = det4.copy(deep=True)
    work._clear_visit_products()
    work._set_visit(v4)
    work._products["detections"] = det4
    run_stage_in_workspace(work, stage, 1)
    out_det4 = work._get_internal("detections")
    assert out_det4 is not None and list(out_det4.index) == [11, 27]
    assert pd.isna(out_det4.loc[11, "obj_n_detections"])
    # Visit 0 archived oid=0 (flux=100 +/- 10) + Visit 4 (flux=250 +/- 12) -> 2 in-window detections
    assert int(out_det4.loc[27, "obj_n_detections"]) == 2
    exp_r = _compute_band_summary(
        np.array([100.0, 250.0]), np.array([10.0, 12.0]), np.array([60000.0, 60004.0])
    )
    assert float(out_det4.loc[27, "band_flux_mean"]) == pytest.approx(exp_r[0], rel=1e-12)
    out_det4.loc[27, "flux"] = -123.0
    pd.testing.assert_frame_equal(det4, det4_snap, check_exact=True)
    history._append_visit(
        v4, work._get_internal("detections"), None, work._get_internal("objects"), scene_id=0
    )
    assert history._det_homogeneous is True


def test_object_update_minimal_pipeline_without_flux_columns(
    make_lsst_objects: Callable[..., pd.DataFrame],
    make_lsst_detections: Callable[..., pd.DataFrame],
    run_update_visits: Callable[..., tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]],
) -> None:
    """ObjectUpdate handles minimal pipelines lacking flux/fluxerr columns cleanly (ndata=0, NaN floats)."""
    visits = [
        (0, 60000.0, "r", make_lsst_detections([10.0], [0.0], oids=[0], obs_idx=0)),
        (1, 60010.0, "g", make_lsst_detections([10.0001], [0.0], oids=[0], obs_idx=1)),
    ]
    objs_init = make_lsst_objects([0], [10.0], [0.0], default_err=np.nan)
    out_objs, work, _ = run_update_visits(ObjectUpdate(), visits, objs_init)
    assert out_objs is not None
    assert int(out_objs.loc[0, "n_detections"]) == 2
    for b in LSST_BANDS:
        assert int(out_objs.loc[0, f"{b}_flux_ndata"]) == 0
        for m in BAND_FLUX_FLOAT_METRICS:
            assert math.isnan(float(out_objs.loc[0, f"{b}_{m}"]))
    h_det = work._get_internal("history").detections
    assert h_det["band_flux_ndata"].tolist() == [0, 0]
    assert bool(h_det["band_flux_mean"].isna().all())
