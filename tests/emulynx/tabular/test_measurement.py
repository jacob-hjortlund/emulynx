"""Unit, statistical oracle, and end-to-end integration tests for GaussianMeasurement."""

from __future__ import annotations

import math
import multiprocessing
import pickle
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.noise_models.base_noise_models import (
    ConstantFluxNoiseModel,
    FluxNoiseModel,
    PoissonFluxNoiseModel,
)
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray
from scipy.stats import ncx2

from emulynx.components import build_component_table
from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import partition_sky
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import (
    FWHM_TO_SIGMA,
    KeyedSampler,
    _resolve_tabular_draw_keys,
    assign_draw_slots,
    compute_psf_sigma,
)
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import decode_object_id
from emulynx.stages import CandidatesStage, DetectionStage, SceneStage, Stage
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianMeasurement
from emulynx.tabular import measurement as meas_mod
from emulynx.tabular._common import _eval_flux_map_derivatives
from emulynx.tabular.measurement import (
    _compute_adaptive_moments,
    _compute_aperture_flux,
    _compute_position_errors,
)
from emulynx.workspace import ColumnSpec, Workspace


class _UnitPoissonNoiseModel(FluxNoiseModel):
    """Exact toy Poisson noise model sigma_F(F) = sqrt(1 + F) for covariance cap tests."""

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return sqrt(1 + max(F, 0))."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.asarray(np.sqrt(1.0 + np.maximum(0.0, arr)), dtype=np.float64)


def _assert_science_equal(
    left: NestedFrame,
    right: NestedFrame,
    *,
    ignore_object_id_and_order: bool = False,
    ignore_truth_ids: bool = False,
) -> None:
    """Assert exact bit-identity of two emulated NestedFrames (optionally ignoring partition IDs/order)."""
    assert len(left) == len(right)
    if not ignore_object_id_and_order and not ignore_truth_ids:
        assert np.array_equal(left["object_id"].to_numpy(), right["object_id"].to_numpy())

    def _row_key(df: NestedFrame, idx: int) -> tuple[float, float, float, float, int]:
        return (
            float(df["first_mjd"].iloc[idx]),
            float(df["last_mjd"].iloc[idx]),
            float(df["ra"].iloc[idx]),
            float(df["dec"].iloc[idx]),
            int(df["n_detections"].iloc[idx]),
        )

    l_order = (
        sorted(range(len(left)), key=lambda i: _row_key(left, i))
        if ignore_object_id_and_order
        else list(range(len(left)))
    )
    r_order = (
        sorted(range(len(right)), key=lambda i: _row_key(right, i))
        if ignore_object_id_and_order
        else list(range(len(right)))
    )

    top_cols = [c for c in left.columns if c not in ("object_id", "lightcurve", "truth")]
    for li, ri in zip(l_order, r_order, strict=True):
        if not ignore_object_id_and_order and not ignore_truth_ids:
            assert int(left["object_id"].iloc[li]) == int(right["object_id"].iloc[ri])
        for col in top_cols:
            lv = left[col].iloc[li]
            rv = right[col].iloc[ri]
            if pd.isna(lv) and pd.isna(rv):
                continue
            assert lv == rv, f"Top-level mismatch in {col}: {lv} vs {rv}"

        lc_l = left["lightcurve"].iloc[li].reset_index(drop=True)
        lc_r = right["lightcurve"].iloc[ri].reset_index(drop=True)
        pd.testing.assert_frame_equal(lc_l, lc_r, check_exact=True, check_dtype=True)

        tr_l = left["truth"].iloc[li].reset_index(drop=True)
        tr_r = right["truth"].iloc[ri].reset_index(drop=True)
        if ignore_truth_ids:
            assert sorted(tr_l["class_label"].tolist()) == sorted(tr_r["class_label"].tolist())
            assert len(tr_l) == len(tr_r)
        else:
            pd.testing.assert_frame_equal(tr_l, tr_r, check_exact=True, check_dtype=True)


def test_measurement_constructor_and_compatibility(
    simple_survey_info: SurveyInfo,
    no_noise_survey_info: SurveyInfo,
) -> None:
    """GaussianMeasurement validates constructor parameters, compatibility, and stdlib pickling."""
    meas = GaussianMeasurement(aperture_radius=12.0, max_centroid_shift=5.0)
    restored = pickle.loads(pickle.dumps(meas))
    assert restored.aperture_radius == 12.0
    assert restored.max_centroid_shift == 5.0

    meas.check_compatibility(simple_survey_info)
    with pytest.raises(CompatibilityError, match="noise_model"):
        meas.check_compatibility(no_noise_survey_info)

    for bad in (True, False, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="aperture_radius"):
            GaussianMeasurement(aperture_radius=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_centroid_shift"):
            GaussianMeasurement(max_centroid_shift=bad)  # type: ignore[arg-type]


def test_measurement_cramer_rao_pull_and_control_variate_flux_bias_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """High-S/N isolated source has unit-variance position pulls and +sigma_F/snr flux bias."""
    n_trials = 5000
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    sigma_f_val = 10.0
    snr_true = 20.0
    flux_true = snr_true * sigma_f_val

    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(10.0))
    sampler = KeyedSampler(seed=202606, survey_name=info.survey_name, obstable=info.obstable)

    step = 20.0 * sigma
    n_side = 71
    gx = (np.arange(n_side, dtype=np.float64) - 35.0) * step
    gy = (np.arange(n_side, dtype=np.float64) - 35.0) * step
    xx, yy = np.meshgrid(gx, gy)
    xs = xx.ravel()[:n_trials]
    ys = yy.ravel()[:n_trials]
    ras, decs = sampler.tangent_to_sky(xs, ys, 0)

    # Evaluate all 5,000 isolated realizations in one scene (separated by 20*sigma -> independent).
    # Use deblend=True to skip unnecessary 5,000-source pixel-grid footprint merging (1 peak/source).
    specs = [(float(ras[i]), float(decs[i]), flux_true) for i in range(n_trials)]
    det_df = run_tabular_stages(
        info,
        specs,
        [GaussianCandidates(), GaussianDetection(deblend=True), GaussianMeasurement()],
        seed=202606,
    )
    assert len(det_df) == n_trials

    # Match each detection back to its true emitter by nearest tangent coordinate.
    cx, cy = sampler.sky_to_tangent(det_df["ra"].to_numpy(), det_df["dec"].to_numpy(), 0)
    idx_x = np.rint(cx / step).astype(np.int64) + 35
    idx_y = np.rint(cy / step).astype(np.int64) + 35
    true_x = (idx_x - 35) * step
    true_y = (idx_y - 35) * step

    pull_x = (cx - true_x) / det_df["ra_err"].to_numpy(dtype=np.float64)
    pull_y = (cy - true_y) / det_df["dec_err"].to_numpy(dtype=np.float64)
    assert 0.92 <= float(np.var(pull_x, ddof=1)) <= 1.08
    assert 0.92 <= float(np.var(pull_y, ddof=1)) <= 1.08

    # Paired control-variate flux bias: E[F(c) - (f_true + sigma_F * n(x_true))] == sigma_F / snr.
    n_true = sampler.noise_field_tangent(true_x, true_y, 0)
    paired_diff = det_df["flux"].to_numpy(dtype=np.float64) - (flux_true + sigma_f_val * n_true)
    expected_bias = sigma_f_val / snr_true
    assert abs(float(np.mean(paired_diff)) / expected_bias - 1.0) < 0.05


def test_measurement_toy_equal_pair_psf_flux_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """High-S/N equal-flux pair PSF flux matches 95%/71%/50% toy ratios across separations."""
    seeing = 0.8
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(1.0))
    sampler = KeyedSampler(seed=101, survey_name=info.survey_name, obstable=info.obstable)
    flux_each = 1e6
    total_flux = 2.0 * flux_each

    # 0.4 FWHM -> ~94.6% (95%), 1.0 FWHM -> ~70.7% (71%), 1.501 FWHM -> ~52.6%, 2.0 FWHM -> ~50.0%.
    cases = [
        (0.4, 0.946, 0.01, False),
        (1.0, 0.707, 0.01, False),
        (1.501, 0.526, 0.01, True),
        (2.0, 0.500, 0.005, True),
    ]
    for sep_fwhm, target_frac, tol, deblend in cases:
        sep = sep_fwhm * seeing
        ra_p, dec_p = sampler.tangent_to_sky(np.array([-0.5 * sep, 0.5 * sep]), np.zeros(2), 0)
        det = run_tabular_stages(
            info,
            [(float(ra_p[0]), float(dec_p[0]), flux_each), (float(ra_p[1]), float(dec_p[1]), flux_each)],
            [GaussianCandidates(), GaussianDetection(deblend=deblend), GaussianMeasurement()],
            seed=101,
        )
        frac = float(det["flux"].iloc[0]) / total_flux
        assert abs(frac - target_frac) < tol, f"sep={sep_fwhm} FWHM: got {frac:.4f}, expected {target_frac}"


def test_measurement_toy_and_asymmetric_adaptive_moments_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Adaptive moments match isolated, equal-pair 1.31/1.61/2.05x, and pixel-grid unequal-blend oracles."""
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(1e-3))
    sampler = KeyedSampler(seed=202, survey_name=info.survey_name, obstable=info.obstable)
    default_stages = [GaussianCandidates(), GaussianDetection(), GaussianMeasurement()]

    # 1. Isolated component returns M = sigma^2 * I and exact PSF moments.
    det_iso = run_tabular_stages(info, [(180.0, 0.0, 1e6)], default_stages, seed=202)
    assert len(det_iso) == 1
    assert math.isclose(float(det_iso["ixx_psf"].iloc[0]), sigma * sigma, rel_tol=1e-12)
    assert math.isclose(float(det_iso["iyy_psf"].iloc[0]), sigma * sigma, rel_tol=1e-12)
    assert float(det_iso["ixy_psf"].iloc[0]) == 0.0
    assert math.isclose(float(det_iso["ixx"].iloc[0]), sigma * sigma, rel_tol=1e-4)
    assert math.isclose(float(det_iso["iyy"].iloc[0]), sigma * sigma, rel_tol=1e-4)
    assert abs(float(det_iso["ixy"].iloc[0])) < 1e-4 * sigma * sigma

    # 2. Equal-flux pair toy ratios: (Mxx + Myy) / (2*sigma^2) = 1.31 / 1.61 / 2.05 at 0.6 / 0.8 / 1.0 FWHM.
    for sep_fwhm, expected_ratio in ((0.6, 1.31), (0.8, 1.61), (1.0, 2.05)):
        sep = sep_fwhm * seeing
        ra_p, dec_p = sampler.tangent_to_sky(np.array([-0.5 * sep, 0.5 * sep]), np.zeros(2), 0)
        det_pair = run_tabular_stages(
            info,
            [(float(ra_p[0]), float(dec_p[0]), 1e6), (float(ra_p[1]), float(dec_p[1]), 1e6)],
            default_stages,
            seed=202,
        )
        assert len(det_pair) == 1
        trace_ratio = (float(det_pair["ixx"].iloc[0]) + float(det_pair["iyy"].iloc[0])) / (
            2.0 * sigma * sigma
        )
        assert abs(trace_ratio - expected_ratio) < 0.01, f"sep={sep_fwhm} FWHM: got {trace_ratio:.4f}"

    # 3. Unequal-flux asymmetric blend checked against brute-force fine pixel-grid Gaussian-weighted moments.
    # Catches any sign error in d_k = u_k - c_w (symmetric pairs hide the sign!).
    ang = math.radians(30.0)
    sep_a = 1.6 * sigma
    comp_x = np.array([0.0, sep_a * math.cos(ang)], dtype=np.float64)
    comp_y = np.array([0.0, sep_a * math.sin(ang)], dtype=np.float64)
    comp_f = np.array([3000.0, 1000.0], dtype=np.float64)
    res = _compute_adaptive_moments(0.2 * sigma, 0.1 * sigma, comp_x, comp_y, comp_f, sigma)
    assert res is not None
    mxx_a, myy_a, mxy_a, _ = res

    # Independent pixel-grid Gaussian-weighted adaptive moments on 0.05*sigma grid.
    h = 0.05 * sigma
    g_ax = np.arange(-8.0 * sigma, 10.0 * sigma + 0.5 * h, h)
    gx, gy = np.meshgrid(g_ax, g_ax, indexing="ij")
    img = np.zeros_like(gx)
    for xk, yk, fk in zip(comp_x, comp_y, comp_f, strict=True):
        img += (fk / (2.0 * math.pi * sigma * sigma)) * np.exp(
            -((gx - xk) ** 2 + (gy - yk) ** 2) / (2 * sigma**2)
        )

    cw_x, cw_y = 0.2 * sigma, 0.1 * sigma
    w_xx, w_yy, w_xy = sigma * sigma, sigma * sigma, 0.0
    for _ in range(80):
        det_w = w_xx * w_yy - w_xy * w_xy
        inv_xx, inv_yy, inv_xy = w_yy / det_w, w_xx / det_w, -w_xy / det_w
        dx = gx - cw_x
        dy = gy - cw_y
        wt = img * np.exp(-0.5 * (inv_xx * dx * dx + 2.0 * inv_xy * dx * dy + inv_yy * dy * dy))
        ws = float(np.sum(wt))
        nx = float(np.sum(wt * gx)) / ws
        ny = float(np.sum(wt * gy)) / ws
        rx, ry = gx - nx, gy - ny
        # Second moment of (I * W) equals Sigma_w; adaptive Gaussian M satisfies M = 2 * Sigma_w.
        w_xx = 2.0 * float(np.sum(wt * rx * rx)) / ws
        w_yy = 2.0 * float(np.sum(wt * ry * ry)) / ws
        w_xy = 2.0 * float(np.sum(wt * rx * ry)) / ws
        cw_x, cw_y = nx, ny

    assert abs(mxx_a - w_xx) / (sigma * sigma) < 1e-4
    assert abs(myy_a - w_yy) / (sigma * sigma) < 1e-4
    assert abs(mxy_a - w_xy) / (sigma * sigma) < 1e-4


def test_measurement_fixed_position_aperture_and_poisson_cap_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixed-position aperture mean/variance/PSF covariance, direct/cKDTree parity, and Poisson cap."""
    n_trials = 4000
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    pixel_scale = 0.2
    ap_px = 6.0  # R = 1.2" (~3.5*sigma)
    r_arcsec = ap_px * pixel_scale
    sigma_f_val = 10.0
    flux_val = 250.0

    info = make_tabular_survey(
        seeing=seeing, pixel_scale=pixel_scale, noise_model=ConstantFluxNoiseModel(sigma_f_val)
    )
    sampler = KeyedSampler(seed=303, survey_name=info.survey_name, obstable=info.obstable)

    # Fixed-position unthresholded isolated measurements (skip detection climb/threshold selection).
    step = 20.0 * sigma
    n_side = 64
    gx = (np.arange(n_side, dtype=np.float64) - 32.0) * step
    gy = (np.arange(n_side, dtype=np.float64) - 32.0) * step
    xx, yy = np.meshgrid(gx, gy)
    xs = xx.ravel()[:n_trials]
    ys = yy.ravel()[:n_trials]
    ras, decs = sampler.tangent_to_sky(xs, ys, 0)

    class _FixedDetections(DetectionStage):
        def __init__(self, ra_arr: NDArray[np.float64], dec_arr: NDArray[np.float64]) -> None:
            self.ra_arr = ra_arr
            self.dec_arr = dec_arr

        def run(self, work: Workspace) -> None:
            n = self.ra_arr.size
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.zeros(n, dtype=np.int64),
                    "obs_idx": np.zeros(n, dtype=np.int64),
                    "ra": self.ra_arr.copy(),
                    "dec": self.dec_arr.copy(),
                    "snr": np.full(n, 25.0, dtype=np.float64),
                }
            )

    det = run_tabular_stages(
        info,
        [(float(ras[i]), float(decs[i]), flux_val) for i in range(n_trials)],
        [CandidatesStage(), _FixedDetections(ras, decs), GaussianMeasurement(aperture_radius=ap_px)],
        seed=303,
    )
    r_norm = r_arcsec / sigma
    a_corr = -math.expm1(-0.5 * r_norm * r_norm)
    expected_ap0 = flux_val * a_corr
    expected_ap_var = ((r_arcsec / (2.0 * sigma)) ** 2) * (sigma_f_val**2)

    ap_flux = det["ap_flux"].to_numpy(dtype=np.float64)
    psf_flux = det["flux"].to_numpy(dtype=np.float64)
    assert np.allclose(det["ap_fluxerr"].to_numpy(), math.sqrt(expected_ap_var), rtol=1e-12)
    assert abs(float(np.mean(ap_flux)) - expected_ap0) < 4.0 * math.sqrt(expected_ap_var / n_trials)
    assert abs(float(np.var(ap_flux, ddof=1)) / expected_ap_var - 1.0) < 0.06
    emp_cov = float(np.cov(psf_flux, ap_flux, ddof=1)[0, 1])
    assert abs(emp_cov / (a_corr * sigma_f_val**2) - 1.0) < 0.07

    # Direct vs cKDTree bit-identity straddling <= 64 / > 64 pairs (covering d=0, inner, mid, outer).
    rng_ap = np.random.default_rng(3031)
    for n_comp, n_det, r_test in ((1, 1, r_arcsec), (8, 8, 15.0 * sigma), (9, 8, r_arcsec)):
        cx_t = np.linspace(0.0, 25.0 * sigma, n_det, dtype=np.float64)
        cy_t = np.zeros(n_det, dtype=np.float64)
        comp_x_t = np.linspace(0.0, 30.0 * sigma, n_comp, dtype=np.float64)
        comp_y_t = np.zeros(n_comp, dtype=np.float64)
        comp_f_t = rng_ap.uniform(50.0, 500.0, size=n_comp)
        ferr_t = np.full(n_det, sigma_f_val, dtype=np.float64)
        n_t = rng_ap.standard_normal(n_det)
        xi_t = rng_ap.standard_normal(n_det)

        def _const_sf(x: Any) -> NDArray[np.float64]:
            return np.full(np.asarray(x, dtype=np.float64).shape, sigma_f_val, dtype=np.float64)

        monkeypatch.setattr(meas_mod, "_APERTURE_DIRECT_MAX_PAIRS", 10_000)
        ap_direct, err_direct = _compute_aperture_flux(
            cx_t,
            cy_t,
            comp_x_t,
            comp_y_t,
            comp_f_t,
            sigma=sigma,
            aperture_radius_arcsec=r_test,
            sigma_f=_const_sf,
            fluxerr=ferr_t,
            n_val=n_t,
            xi=xi_t,
        )
        monkeypatch.setattr(meas_mod, "_APERTURE_DIRECT_MAX_PAIRS", 0)
        ap_tree, err_tree = _compute_aperture_flux(
            cx_t,
            cy_t,
            comp_x_t,
            comp_y_t,
            comp_f_t,
            sigma=sigma,
            aperture_radius_arcsec=r_test,
            sigma_f=_const_sf,
            fluxerr=ferr_t,
            n_val=n_t,
            xi=xi_t,
        )
        assert np.array_equal(ap_direct, ap_tree)
        assert np.array_equal(err_direct, err_tree)
    monkeypatch.undo()

    # Multi-component analytical ncx2.cdf + Poisson source-photon variance term check.
    poisson_info = make_tabular_survey(
        seeing=seeing,
        pixel_scale=pixel_scale,
        noise_model=PoissonFluxNoiseModel(),
        include_poisson_cols=True,
    )
    p_sampler = KeyedSampler(seed=304, survey_name=poisson_info.survey_name, obstable=poisson_info.obstable)
    comp_x_b = np.array([0.0, 2.0 * sigma], dtype=np.float64)
    comp_y_b = np.array([0.0, 0.0], dtype=np.float64)
    comp_f_b = np.array([1000.0, 500.0], dtype=np.float64)
    ra_b, dec_b = p_sampler.tangent_to_sky(comp_x_b, comp_y_b, 0)
    ra_c, dec_c = p_sampler.tangent_to_sky(np.array([0.5 * sigma]), np.array([0.0]), 0)
    det_b = run_tabular_stages(
        poisson_info,
        [(float(ra_b[0]), float(dec_b[0]), 1000.0), (float(ra_b[1]), float(dec_b[1]), 500.0)],
        [CandidatesStage(), _FixedDetections(ra_c, dec_c), GaussianMeasurement(aperture_radius=ap_px)],
        seed=304,
    )
    d_norms = np.abs(0.5 * sigma - comp_x_b) / sigma
    f_ap0_ref = float(np.sum(comp_f_b * ncx2.cdf(r_norm * r_norm, 2.0, d_norms * d_norms)))
    nm_p = poisson_info.noise_model
    assert nm_p is not None
    sig0_p = float(
        nm_p.compute_flux_error(np.array([0.0]), obs_table=poisson_info.obstable, indices=np.array([0]))[0]
    )
    sig_ap_p = float(
        nm_p.compute_flux_error(
            np.array([f_ap0_ref]), obs_table=poisson_info.obstable, indices=np.array([0])
        )[0]
    )
    ref_ap_err = math.sqrt(((r_arcsec / (2.0 * sigma)) ** 2) * sig0_p**2 + (sig_ap_p**2 - sig0_p**2))
    assert math.isclose(float(det_b["ap_fluxerr"].iloc[0]), ref_ap_err, rel_tol=1e-10)

    # Off-center small-aperture Poisson cap regression (Codex finding #6):
    # sigma_F(F)^2 = 1 + F, f = 1000, offset 3*sigma, R = sigma -> a^2 * sigma_F^2 > sigma_ap^2.
    # Capping shared_std = min(a * fluxerr, ap_fluxerr) preserves exact Var(F_ap) == ap_fluxerr^2 (rho = 1).
    cap_info = make_tabular_survey(
        seeing=seeing, pixel_scale=pixel_scale, noise_model=_UnitPoissonNoiseModel()
    )
    cap_sampler = KeyedSampler(seed=305, survey_name=cap_info.survey_name, obstable=cap_info.obstable)
    n_cap = 3000
    xs_cap = xx.ravel()[:n_cap]
    ys_cap = yy.ravel()[:n_cap]
    ra_src, dec_src = cap_sampler.tangent_to_sky(xs_cap, ys_cap, 0)
    ra_off, dec_off = cap_sampler.tangent_to_sky(xs_cap + 3.0 * sigma, ys_cap, 0)
    det_cap = run_tabular_stages(
        cap_info,
        [(float(ra_src[i]), float(dec_src[i]), 1000.0) for i in range(n_cap)],
        [
            CandidatesStage(),
            _FixedDetections(ra_off, dec_off),
            GaussianMeasurement(aperture_radius=sigma / pixel_scale),
        ],
        seed=305,
    )
    ap_cap = det_cap["ap_flux"].to_numpy(dtype=np.float64)
    ap_err_cap = float(det_cap["ap_fluxerr"].iloc[0])
    psf_cap = det_cap["flux"].to_numpy(dtype=np.float64)
    assert abs(float(np.var(ap_cap, ddof=1)) / (ap_err_cap**2) - 1.0) < 0.07
    corr_cap = float(np.corrcoef(psf_cap, ap_cap)[0, 1])
    assert corr_cap > 0.9999


def test_measurement_fixed_position_moment_covariance_and_pd_nulling(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Moment noise matches exact Gaussian-fit covariance at nu=50 and nulls non-PD draws at S/N=5."""
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(10.0))
    sampler = KeyedSampler(seed=404, survey_name=info.survey_name, obstable=info.obstable)

    class _FixedDetections(DetectionStage):
        def __init__(self, ra_arr: NDArray[np.float64], dec_arr: NDArray[np.float64]) -> None:
            self.ra_arr = ra_arr
            self.dec_arr = dec_arr

        def run(self, work: Workspace) -> None:
            n = self.ra_arr.size
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.zeros(n, dtype=np.int64),
                    "obs_idx": np.zeros(n, dtype=np.int64),
                    "ra": self.ra_arr.copy(),
                    "dec": self.dec_arr.copy(),
                    "snr": np.full(n, 50.0, dtype=np.float64),
                }
            )

    step = 20.0 * sigma
    n_side = 64
    gx = (np.arange(n_side, dtype=np.float64) - 32.0) * step
    gy = (np.arange(n_side, dtype=np.float64) - 32.0) * step
    xx, yy = np.meshgrid(gx, gy)

    # 1. Isotropic K=1 at nu = 50 (N = 4000) and elongated K=2 rotated 35 deg (N = 3000).
    for is_elongated, n_trials in ((False, 4000), (True, 3000)):
        xs = xx.ravel()[:n_trials]
        ys = yy.ravel()[:n_trials]
        ra_c, dec_c = sampler.tangent_to_sky(xs, ys, 0)
        if not is_elongated:
            specs = [(float(ra_c[i]), float(dec_c[i]), 500.0) for i in range(n_trials)]
            res_ref = _compute_adaptive_moments(
                0.0, 0.0, np.array([0.0]), np.array([0.0]), np.array([500.0]), sigma
            )
        else:
            ang = math.radians(35.0)
            half_sep = 0.4 * seeing
            dx_off = half_sep * math.cos(ang)
            dy_off = half_sep * math.sin(ang)
            ra_1, dec_1 = sampler.tangent_to_sky(xs - dx_off, ys - dy_off, 0)
            ra_2, dec_2 = sampler.tangent_to_sky(xs + dx_off, ys + dy_off, 0)
            specs = [(float(ra_1[i]), float(dec_1[i]), 400.0) for i in range(n_trials)] + [
                (float(ra_2[i]), float(dec_2[i]), 400.0) for i in range(n_trials)
            ]
            res_ref = _compute_adaptive_moments(
                0.0,
                0.0,
                np.array([-dx_off, dx_off]),
                np.array([-dy_off, dy_off]),
                np.array([400.0, 400.0]),
                sigma,
            )
        assert res_ref is not None
        mxx, myy, mxy, f_m = res_ref
        det_m = mxx * myy - mxy * mxy
        nu = (f_m / 10.0) * (sigma / (det_m**0.25))
        expected_cov = (4.0 / (nu * nu)) * np.array(
            [
                [2.0 * mxx * mxx, 2.0 * mxy * mxy, 2.0 * mxx * mxy],
                [2.0 * mxy * mxy, 2.0 * myy * myy, 2.0 * myy * mxy],
                [2.0 * mxx * mxy, 2.0 * myy * mxy, mxx * myy + mxy * mxy],
            ],
            dtype=np.float64,
        )

        det = run_tabular_stages(
            info,
            specs,
            [CandidatesStage(), _FixedDetections(ra_c, dec_c), GaussianMeasurement()],
            seed=404,
        )
        m_samples = np.column_stack(
            [
                det["ixx"].to_numpy(dtype=np.float64),
                det["iyy"].to_numpy(dtype=np.float64),
                det["ixy"].to_numpy(dtype=np.float64),
            ]
        )
        assert bool(np.all(np.isfinite(m_samples)))
        emp_cov = np.cov(m_samples, rowvar=False, ddof=1)
        scale_cov = float(np.max(np.diag(expected_cov)))
        assert np.allclose(emp_cov, expected_cov, atol=0.08 * scale_cov, rtol=0.10)

    # 2. At S/N = 5 (N = 2000), non-PD null fraction is ~15% and nulls all 3 moment columns together.
    n_pd = 2000
    xs_pd = xx.ravel()[:n_pd]
    ys_pd = yy.ravel()[:n_pd]
    ra_pd, dec_pd = sampler.tangent_to_sky(xs_pd, ys_pd, 0)
    det_pd = run_tabular_stages(
        info,
        [(float(ra_pd[i]), float(dec_pd[i]), 50.0) for i in range(n_pd)],
        [CandidatesStage(), _FixedDetections(ra_pd, dec_pd), GaussianMeasurement()],
        seed=405,
    )
    na_xx = det_pd["ixx"].isna().to_numpy()
    na_yy = det_pd["iyy"].isna().to_numpy()
    na_xy = det_pd["ixy"].isna().to_numpy()
    assert np.array_equal(na_xx, na_yy)
    assert np.array_equal(na_xx, na_xy)
    null_frac = float(np.mean(na_xx))
    assert 0.10 <= null_frac <= 0.22
    assert bool(np.all(np.isfinite(det_pd["ixx_psf"].to_numpy())))
    assert bool(np.all(np.isfinite(det_pd["iyy_psf"].to_numpy())))
    assert bool(np.all(np.isfinite(det_pd["ixy_psf"].to_numpy())))


def test_measurement_singular_hessian_saturation() -> None:
    """Singular Hessians at inflection rings saturate cleanly per-axis without NaN or overflow."""
    sigma = 0.35
    flux = 1000.0
    fluxerr = 10.0
    max_shift = 1.0  # arcsec
    comp_x = np.array([0.0], dtype=np.float64)
    comp_y = np.array([0.0], dtype=np.float64)
    comp_f = np.array([flux], dtype=np.float64)

    # 1. Axis-aligned inflection at (sqrt(2)*sigma, 0): H_xx = 0, H_xy = 0,
    #    and H_yy = -f * exp(-1/2) / (2 * sigma^2).
    x_inf = math.sqrt(2.0) * sigma
    _, _, _, hxx, hyy, hxy = _eval_flux_map_derivatives(
        np.array([x_inf]), np.array([0.0]), comp_x, comp_y, comp_f, sigma
    )
    ra_err, dec_err = _compute_position_errors(
        hxx, hyy, hxy, np.array([fluxerr]), sigma=sigma, max_shift_arcsec=max_shift
    )
    assert float(ra_err[0]) == max_shift
    expected_dec_err = math.sqrt(2.0) * sigma / ((flux / fluxerr) * math.exp(-0.5))
    assert math.isclose(float(dec_err[0]), expected_dec_err, rel_tol=1e-12)

    # 2. 45-degree rotated inflection at (sigma, sigma): radial eigenvalue is 0
    #    with nonzero projection on both axes.
    _, _, _, hxx_r, hyy_r, hxy_r = _eval_flux_map_derivatives(
        np.array([sigma]), np.array([sigma]), comp_x, comp_y, comp_f, sigma
    )
    ra_err_r, dec_err_r = _compute_position_errors(
        hxx_r, hyy_r, hxy_r, np.array([fluxerr]), sigma=sigma, max_shift_arcsec=max_shift
    )
    assert float(ra_err_r[0]) == max_shift
    assert float(dec_err_r[0]) == max_shift


def test_measurement_extreme_offset_and_zero_flux_visit(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Extreme >50*sigma offsets and zero-flux visits saturate errors cleanly and preserve extra columns."""
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(10.0))
    sampler = KeyedSampler(seed=505, survey_name=info.survey_name, obstable=info.obstable)
    ra_far, dec_far = sampler.tangent_to_sky(np.array([80.0 * sigma]), np.array([0.0]), 0)

    class _CustomFarDetection(DetectionStage):
        columns = (ColumnSpec("custom_tag", "detection", str),)

        def run(self, work: Workspace) -> None:
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.array([0], dtype=np.int64),
                    "obs_idx": np.array([0], dtype=np.int64),
                    "ra": ra_far.copy(),
                    "dec": dec_far.copy(),
                    "snr": np.array([6.0], dtype=np.float64),
                    "custom_tag": pd.array(["far"], dtype=pd.StringDtype()),
                },
                index=[7],
            )

    # Case A: component present at origin, custom detection at 80*sigma (F_0 = 0, H_0 = 0).
    far_stages = [CandidatesStage(), _CustomFarDetection(), GaussianMeasurement()]
    det_far = run_tabular_stages(info, [(180.0, 0.0, 500.0)], far_stages, seed=505)
    # Case B: zero-flux visit with custom nonempty detection.
    det_zero = run_tabular_stages(info, [(180.0, 0.0, 0.0)], far_stages, seed=505)
    # Direct _compute_adaptive_moments guard: extreme offsets (50.1, 51, 54, 80*sigma) and a faint peak
    # 6*sigma from a 250x brighter neighbor must fail cleanly to None instead of walking onto another source.
    for offset_nsig in (50.1, 51.0, 54.0, 80.0):
        assert (
            _compute_adaptive_moments(
                offset_nsig * sigma,
                0.0,
                np.array([0.0], dtype=np.float64),
                np.array([0.0], dtype=np.float64),
                np.array([500.0], dtype=np.float64),
                sigma,
            )
            is None
        )
    assert (
        _compute_adaptive_moments(
            6.0 * sigma,
            0.0,
            np.array([0.0, 6.0 * sigma], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([10_000.0, 40.0], dtype=np.float64),
            sigma,
        )
        is None
    )

    for det in (det_far, det_zero):
        assert len(det) == 1
        assert list(det.index) == [0]
        assert det["custom_tag"].iloc[0] == "far"
        assert float(det["ra_err"].iloc[0]) == 5.0 * 0.2
        assert float(det["dec_err"].iloc[0]) == 5.0 * 0.2
        assert math.isfinite(float(det["ap_flux"].iloc[0]))
        assert math.isfinite(float(det["ap_fluxerr"].iloc[0]))
        assert np.isnan(float(det["ixx"].iloc[0]))
        assert np.isnan(float(det["iyy"].iloc[0]))
        assert np.isnan(float(det["ixy"].iloc[0]))
        assert math.isclose(float(det["ixx_psf"].iloc[0]), sigma * sigma, rel_tol=1e-12)


def test_measurement_custom_stage_draw_keys_and_minimal_base_interop(
    make_nested_frame: Callable[..., Any],
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Minimal base classes interoperate cleanly; custom draw keys are strictly validated and persisted."""
    info = make_tabular_survey(seeing=0.8, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(10.0))

    # 1. Minimal base-class pipeline builds and runs cleanly (0-row minimal detections get all 13+3 columns).
    class _MinimalEmptyDetection(DetectionStage):
        def run(self, work: Workspace) -> None:
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": pd.Series([], dtype=np.int64),
                    "obs_idx": pd.Series([], dtype=np.int64),
                    "ra": pd.Series([], dtype=np.float64),
                    "dec": pd.Series([], dtype=np.float64),
                    "snr": pd.Series([], dtype=np.float64),
                }
            )

    det_min = run_tabular_stages(
        info,
        [(180.0, 0.0, 100.0)],
        [CandidatesStage(), _MinimalEmptyDetection(), GaussianMeasurement()],
    )
    assert len(det_min) == 0
    for col in (
        "ra_err",
        "dec_err",
        "flux",
        "fluxerr",
        "snr",
        "ap_flux",
        "ap_fluxerr",
        "ixx",
        "iyy",
        "ixy",
        "ixx_psf",
        "iyy_psf",
        "ixy_psf",
        "_draw_cell_i",
        "_draw_cell_j",
        "_draw_slot",
    ):
        assert col in det_min.columns

    # Standard DetectionStage base class also builds and runs cleanly.
    det_base = run_tabular_stages(
        info,
        [(180.0, 0.0, 100.0)],
        [CandidatesStage(), DetectionStage(), GaussianMeasurement()],
    )
    assert len(det_base) == 0

    # 2. Keyless custom nonempty detections derive & persist _draw_cell_* onto detections.
    class _KeylessCustomDetection(DetectionStage):
        def run(self, work: Workspace) -> None:
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.array([0], dtype=np.int64),
                    "obs_idx": np.array([0], dtype=np.int64),
                    "ra": np.array([180.0], dtype=np.float64),
                    "dec": np.array([0.0], dtype=np.float64),
                    "snr": np.array([10.0], dtype=np.float64),
                }
            )

    det_keyless = run_tabular_stages(
        info,
        [(180.0, 0.0, 100.0)],
        [CandidatesStage(), _KeylessCustomDetection(), GaussianMeasurement()],
    )
    assert int(det_keyless["_draw_cell_i"].iloc[0]) == 0
    assert int(det_keyless["_draw_cell_j"].iloc[0]) == 0
    assert int(det_keyless["_draw_slot"].iloc[0]) == 0

    # 2b. Downstream stage explicitly declaring reads_columns for _draw_cell_* passes Rule 6 even after
    # a keyless custom DetectionStage (verifying GaussianMeasurement.provides_columns contract).
    seen_keys: list[tuple[int, int, int]] = []

    class _DownstreamKeyConsumer(Stage):
        scope = "visit"
        reads = ("detections",)
        writes = ()
        reads_columns = {"detections": ("_draw_cell_i", "_draw_cell_j", "_draw_slot")}

        def run(self, work: Workspace) -> None:
            df = work["detections"]
            assert df is not None and len(df) == 1
            seen_keys.append(
                (
                    int(df["_draw_cell_i"].iloc[0]),
                    int(df["_draw_cell_j"].iloc[0]),
                    int(df["_draw_slot"].iloc[0]),
                )
            )

    emu_consumer = PipelineEmulator(
        [
            SceneStage(),
            CandidatesStage(),
            _KeylessCustomDetection(),
            GaussianMeasurement(),
            _DownstreamKeyConsumer(),
        ],
        stamp_size=51,
    )
    emu_consumer.check_compatibility(info)
    ct_one = build_component_table(
        {
            "SN": make_nested_frame(
                [
                    {
                        "id": 0,
                        "ra": 180.0,
                        "dec": 0.0,
                        "lightcurve": [
                            {
                                "mjd": 60000.0,
                                "filter": "r",
                                "flux_perfect": 100.0,
                                "survey_idx": 0,
                                "obs_idx": 0,
                            }
                        ],
                    }
                ]
            )
        },
        survey_idx=0,
    )
    sampler_c = KeyedSampler(seed=17, survey_name=info.survey_name, obstable=info.obstable)
    emu_consumer.run_scene(ct_one, scene_id=0, region=(0, 0), survey_info=info, sampler=sampler_c)
    assert seen_keys == [(0, 0, 0)]

    # 3. Duplicate keyless coords, partial triplets, null keys, and duplicate
    #    explicit keys all raise ValueError.
    class _BadCustomDetection(DetectionStage):
        def __init__(self, frame: pd.DataFrame) -> None:
            self.frame = frame

        def run(self, work: Workspace) -> None:
            work["detections"] = self.frame.copy(deep=True)

    bad_frames = [
        # Duplicate keyless coords.
        pd.DataFrame(
            {
                "scene_id": [0, 0],
                "obs_idx": [0, 0],
                "ra": [180.0, 180.0],
                "dec": [0.0, 0.0],
                "snr": [10.0, 10.0],
            }
        ),
        # Partial draw-key triplet.
        pd.DataFrame(
            {"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0], "snr": [10.0], "_draw_cell_i": [0]}
        ),
        # Null draw key.
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "snr": [10.0],
                "_draw_cell_i": pd.Series([pd.NA], dtype=pd.Int64Dtype()),
                "_draw_cell_j": [0],
                "_draw_slot": [0],
            }
        ),
        # Duplicate explicit keys.
        pd.DataFrame(
            {
                "scene_id": [0, 0],
                "obs_idx": [0, 0],
                "ra": [180.0, 180.001],
                "dec": [0.0, 0.0],
                "snr": [10.0, 10.0],
                "_draw_cell_i": [0, 0],
                "_draw_cell_j": [0, 0],
                "_draw_slot": [0, 0],
            }
        ),
        # Negative draw slot.
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "snr": [10.0],
                "_draw_cell_i": [0],
                "_draw_cell_j": [0],
                "_draw_slot": [-1],
            }
        ),
        # Boolean ra (keyless and keyed).
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": pd.Series([True], dtype=np.bool_),
                "dec": [0.0],
                "snr": [10.0],
            }
        ),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": pd.Series([True], dtype=np.bool_),
                "dec": [0.0],
                "snr": [10.0],
                "_draw_cell_i": [0],
                "_draw_cell_j": [0],
                "_draw_slot": [0],
            }
        ),
        # Duplicate 'ra' column.
        pd.DataFrame(
            [[0, 0, 180.0, 180.0, 0.0, 10.0]],
            columns=["scene_id", "obs_idx", "ra", "ra", "dec", "snr"],
        ),
    ]
    for bad_df in bad_frames:
        with pytest.raises(ValueError):
            run_tabular_stages(
                info,
                [(180.0, 0.0, 100.0)],
                [CandidatesStage(), _BadCustomDetection(bad_df), GaussianMeasurement()],
            )

    # 4. Direct keyless _resolve_tabular_draw_keys(cx=None, cy=None) matches sky_to_cell + assign_draw_slots
    #    across negative cells and same-cell collisions, and validates coordinates/obstable/psf_sigma.
    sigma_v = float(compute_psf_sigma(info.obstable, np.array([0], dtype=np.int64))[0])
    tx = np.array([-2.1 * sigma_v, -2.05 * sigma_v, 1.4 * sigma_v], dtype=np.float64)
    ty = np.array([-1.1 * sigma_v, -1.08 * sigma_v, 0.9 * sigma_v], dtype=np.float64)
    ra_k, dec_k = sampler_c.tangent_to_sky(tx, ty, 0)
    keyless_df = pd.DataFrame({"ra": ra_k, "dec": dec_k})
    ci_r, cj_r, sl_r, derived = _resolve_tabular_draw_keys(
        keyless_df, sampler=sampler_c, obs_idx=0, psf_sigma=sigma_v
    )
    ci_ref, cj_ref = sampler_c.sky_to_cell(ra_k, dec_k, 0)
    cx_ref, cy_ref = sampler_c.sky_to_tangent(ra_k, dec_k, 0)
    sl_ref = assign_draw_slots(ci_ref, cj_ref, cx_ref, cy_ref)
    assert derived is True
    assert np.array_equal(ci_r, ci_ref)
    assert np.array_equal(cj_r, cj_ref)
    assert np.array_equal(sl_r, sl_ref)
    assert int(np.max(sl_r)) >= 1  # Confirms same-cell collision slot assignment.

    no_obs_sampler = KeyedSampler(seed=17, survey_name="meas_test")
    with pytest.raises(CompatibilityError, match="obstable"):
        _resolve_tabular_draw_keys(keyless_df, sampler=no_obs_sampler, obs_idx=0, psf_sigma=sigma_v)
    with pytest.raises(CompatibilityError, match="psf_sigma"):
        _resolve_tabular_draw_keys(keyless_df, sampler=sampler_c, obs_idx=0, psf_sigma=None)
    for bad_coord_df, err_pat in (
        (pd.DataFrame({"ra": [180.0]}), "ra"),
        (pd.DataFrame({"ra": [float("nan")], "dec": [0.0]}), "finite"),
        (pd.DataFrame({"ra": [180.0], "dec": [95.0]}), "90"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            _resolve_tabular_draw_keys(bad_coord_df, sampler=sampler_c, obs_idx=0, psf_sigma=sigma_v)


def test_end_to_end_diff_noise_factor_blinding_shuffle_and_hats_invariance(
    make_nested_frame: Callable[..., Any],
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """diff_noise_factor, blinding, shuffle bit-identity, executor parity, and HATS partitions hold."""
    # 1. Scalar & per-band diff_noise_factor propagation (Invariant 3).
    info_2band = make_tabular_survey(
        seeing=0.8,
        pixel_scale=0.2,
        noise_model=ConstantFluxNoiseModel(10.0),
        filters=("r", "g"),
        n_visits=2,
        survey_name="meas_test",
    )
    default_stages = [GaussianCandidates(), GaussianDetection(), GaussianMeasurement()]
    det_r = run_tabular_stages(
        info_2band,
        [(180.0, 0.0, 200.0)],
        default_stages,
        diff_noise_factor={"r": 1.4, "g": 0.8},
        obs_idx=0,
        seed=606,
    )
    det_g = run_tabular_stages(
        info_2band,
        [(180.0, 0.0, 200.0)],
        default_stages,
        diff_noise_factor={"r": 1.4, "g": 0.8},
        obs_idx=1,
        seed=606,
    )
    det_scalar = run_tabular_stages(
        info_2band,
        [(180.0, 0.0, 200.0)],
        default_stages,
        diff_noise_factor=1.5,
        obs_idx=0,
        seed=606,
    )
    assert math.isclose(float(det_r["fluxerr"].iloc[0]), 14.0, rel_tol=1e-12)
    assert math.isclose(float(det_g["fluxerr"].iloc[0]), 8.0, rel_tol=1e-12)
    assert math.isclose(float(det_scalar["fluxerr"].iloc[0]), 15.0, rel_tol=1e-12)

    # Verify diff_noise_factor propagates through GaussianCandidates (min_snr) and GaussianDetection:
    # At flux = 80, sigma_0 = 10 -> S = 8.0 with kappa = 1.0 (passes min_snr=6 & threshold=5) vs
    # S = 4.0 with kappa = 2.0 (dropped by min_snr=6 in Candidates and below threshold=7 in Detection).
    det_k1 = run_tabular_stages(
        info_2band,
        [(180.0, 0.0, 80.0)],
        [GaussianCandidates(min_snr=6.0), GaussianDetection(threshold=5.0), GaussianMeasurement()],
        diff_noise_factor=1.0,
        obs_idx=0,
        seed=606,
    )
    det_k2_cand = run_tabular_stages(
        info_2band,
        [(180.0, 0.0, 80.0)],
        [GaussianCandidates(min_snr=6.0), GaussianDetection(threshold=5.0), GaussianMeasurement()],
        diff_noise_factor=2.0,
        obs_idx=0,
        seed=606,
    )
    det_k2_det = run_tabular_stages(
        info_2band,
        [(180.0, 0.0, 80.0)],
        [GaussianCandidates(min_snr=None), GaussianDetection(threshold=7.0), GaussianMeasurement()],
        diff_noise_factor=2.0,
        obs_idx=0,
        seed=606,
    )
    assert len(det_k1) == 1
    assert len(det_k2_cand) == 0
    assert len(det_k2_det) == 0

    # 2. End-to-end multi-component sky with 3+ coincident and 3+ blended scenes across HEALPix borders.
    info = make_tabular_survey(
        seeing=0.8,
        pixel_scale=0.2,
        noise_model=ConstantFluxNoiseModel(10.0),
        filters=("r", "g"),
        n_visits=2,
        survey_name="meas_test",
    )
    # Place clusters across RA = 0/360 and near RA = 180 (within 10 deg of pointing at (180, 0))
    # plus a blended 3-component triple straddling a HEALPix order-3 pixel edge near (180.0, 0.0).
    rng_pos = np.random.default_rng(707)
    rows: list[dict[str, Any]] = []
    cid = 0
    # 3 coincident components at (181.0, 1.0).
    for f_val in (80.0, 90.0, 110.0):
        rows.append(
            {
                "id": cid,
                "ra": 181.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": f_val, "survey_idx": 0, "obs_idx": 0},
                    {
                        "mjd": 60001.0,
                        "filter": "g",
                        "flux_perfect": 0.8 * f_val,
                        "survey_idx": 0,
                        "obs_idx": 1,
                    },
                ],
            }
        )
        cid += 1
    # 3-component asymmetric blend (~0.7" / ~2*sigma) straddling the exact RA=180/Dec=0 HEALPix boundary.
    for dra, ddec, f_val in ((-0.0001, -0.0001, 180.0), (0.0001, 0.00005, 140.0), (0.0, 0.00018, 120.0)):
        rows.append(
            {
                "id": cid,
                "ra": 180.0 + dra,
                "dec": 0.0 + ddec,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": f_val, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": f_val, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        )
        cid += 1
    # 18 additional scattered scenes across a 12 deg patch so fine vs coarse HATS partitioning splits pixels.
    for _ in range(18):
        ra_s = float(180.0 + rng_pos.uniform(-6.0, 6.0))
        dec_s = float(rng_pos.uniform(-6.0, 6.0))
        rows.append(
            {
                "id": cid,
                "ra": ra_s,
                "dec": dec_s,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 250.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 200.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        )
        cid += 1

    nf_orig = make_nested_frame(rows)
    perm_idx = rng_pos.permutation(len(rows)).tolist()
    shuffled_rows = [dict(rows[i], id=new_i) for new_i, i in enumerate(perm_idx)]
    nf_shuf = make_nested_frame(shuffled_rows)

    emu_coarse = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
        ],
        stamp_size=51,
    )
    emu_fine = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=6),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
        ],
        stamp_size=51,
    )

    # Confirm the fine partition genuinely splits regions and replicates the border-straddling scene.
    ra_all = np.array([r["ra"] for r in rows], dtype=np.float64)
    dec_all = np.array([r["dec"] for r in rows], dtype=np.float64)
    scene_labels = FriendsOfFriendsScenes(interaction_radius=10.0).group(ra_all, dec_all)
    fine_part = partition_sky(ra_all, dec_all, scene_labels, max_rows_per_region=6, margin=10.0)
    scene_region_counts: dict[int, int] = {}
    for sids in fine_part.region_scene_ids.values():
        for sid in sids:
            scene_region_counts[int(sid)] = scene_region_counts.get(int(sid), 0) + 1
    assert any(cnt > 1 for cnt in scene_region_counts.values())

    out_coarse = emulate_products(
        {"SN": nf_orig}, [info], emulators={"meas_test": emu_coarse}, rng=1234, progress_bar=False
    )["meas_test"]
    out_fine = emulate_products(
        {"SN": nf_orig}, [info], emulators={"meas_test": emu_fine}, rng=1234, progress_bar=False
    )["meas_test"]
    out_shuf = emulate_products(
        {"SN": nf_shuf}, [info], emulators={"meas_test": emu_coarse}, rng=1234, progress_bar=False
    )["meas_test"]

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        out_par = emulate_products(
            {"SN": nf_orig},
            [info],
            emulators={"meas_test": emu_fine},
            rng=1234,
            executor=pool,
            progress_bar=False,
        )["meas_test"]

    assert len(out_coarse) >= 20

    # Blinding check: zero '_'-prefixed internal columns anywhere in top-level or nested lightcurve.
    assert not any(c.startswith("_") for c in out_coarse.columns)
    lc0 = out_coarse["lightcurve"].iloc[0]
    assert not any(c.startswith("_") for c in lc0.columns)

    # Verify coarse vs fine actually produced distinct HATS region partitions.
    coarse_regions = {decode_object_id(int(oid))[:2] for oid in out_coarse["object_id"].tolist()}
    fine_regions = {decode_object_id(int(oid))[:2] for oid in out_fine["object_id"].tolist()}
    assert len(fine_regions) > len(coarse_regions)

    # Exact bit-identity across serial vs spawn ProcessPoolExecutor (same partition).
    _assert_science_equal(out_fine, out_par, ignore_object_id_and_order=False)
    # Exact science bit-identity under shuffled input rows (including 3-coincident and 3-blended scenes).
    _assert_science_equal(out_coarse, out_shuf, ignore_object_id_and_order=False, ignore_truth_ids=True)
    # Exact science + truth equality across coarse vs fine HATS partitions (modulo object_id and row order).
    _assert_science_equal(out_coarse, out_fine, ignore_object_id_and_order=True)
