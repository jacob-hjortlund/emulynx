"""Unit, statistical oracle, and end-to-end integration tests for GaussianMeasurement."""

from __future__ import annotations

import datetime
import math
import pickle
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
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

from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import partition_sky
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import _TABULAR_DRAW_KEY_COLUMNS, FWHM_TO_SIGMA, KeyedSampler
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import decode_object_id
from emulynx.stages import CandidatesStage, DetectionStage, SceneStage, Stage
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianMeasurement
from emulynx.tabular import measurement as meas_mod
from emulynx.tabular._common import _eval_flux_map_derivatives
from emulynx.tabular.measurement import (
    _MEASUREMENT_FLOAT_COLUMNS,
    _compute_adaptive_moments,
    _compute_aperture_flux,
    _compute_position_errors,
    _merge_detection_columns,
)
from emulynx.workspace import ColumnSpec, VisitContext, Workspace

_MC_BATCH_SIZE: int = 200


class _UnitPoissonNoiseModel(FluxNoiseModel):
    """Exact toy Poisson noise model sigma_F(F) = sqrt(1 + F) for covariance cap tests."""

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return sqrt(1 + max(F, 0))."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.asarray(np.sqrt(1.0 + np.maximum(0.0, arr)), dtype=np.float64)


class _BatchFixedDetections(DetectionStage):
    """Keyless fixed-position detection stage emitting the active slice for each disjoint batch."""

    def __init__(
        self,
        batches: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
        *,
        snr: float = 25.0,
    ) -> None:
        self._batches = batches
        self._snr = snr
        self._idx = 0

    def select_batch(self, idx: int) -> None:
        """Select the active batch index."""
        self._idx = idx

    def run(self, work: Workspace) -> None:
        """Write fixed-position detections for the active batch."""
        ra_b, dec_b = self._batches[self._idx]
        n = ra_b.size
        work["detections"] = pd.DataFrame(
            {
                "scene_id": np.zeros(n, dtype=np.int64),
                "obs_idx": np.zeros(n, dtype=np.int64),
                "ra": ra_b.copy(),
                "dec": dec_b.copy(),
                "snr": np.full(n, self._snr, dtype=np.float64),
            }
        )


def _assert_unique_draw_keys(det_df: pd.DataFrame) -> None:
    """Assert ``(_draw_cell_i, _draw_cell_j, _draw_slot)`` tuples are globally unique across all rows."""
    keys = list(
        zip(
            det_df["_draw_cell_i"].to_numpy(dtype=np.int64).tolist(),
            det_df["_draw_cell_j"].to_numpy(dtype=np.int64).tolist(),
            det_df["_draw_slot"].to_numpy(dtype=np.int64).tolist(),
            strict=True,
        )
    )
    assert len(set(keys)) == len(det_df)


def _run_batched_tabular(
    info: SurveyInfo,
    make_tabular_components: Callable[..., Any],
    sampler: KeyedSampler,
    stages: Sequence[Stage],
    batch_specs: Sequence[Sequence[tuple[float, float, float]]],
    *,
    on_batch: Callable[[int], None] | None = None,
) -> pd.DataFrame:
    """Run disjoint scene batches through one compiled ``PipelineEmulator`` and verify unique keys."""
    captured: list[pd.DataFrame] = []

    class _CaptureDetections(Stage):
        scope = "visit"
        reads = ("detections",)
        writes = ()

        def run(self, work: Workspace) -> None:
            captured.append(work["detections"].copy(deep=True))

    emu = PipelineEmulator([SceneStage(), *stages, _CaptureDetections()], stamp_size=51)
    emu.check_compatibility(info)
    for b_idx, specs in enumerate(batch_specs):
        if on_batch is not None:
            on_batch(b_idx)
        ct = make_tabular_components(info, specs)
        emu.run_scene(ct, scene_id=0, region=(0, 0), survey_info=info, sampler=sampler)
    assert len(captured) == len(batch_specs)
    combined = pd.concat(captured, ignore_index=True)
    _assert_unique_draw_keys(combined)
    return combined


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
    make_isolated_tangent_grid: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]],
    make_tabular_components: Callable[..., Any],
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
    xs, ys = make_isolated_tangent_grid(n_trials, step, n_side=71)
    ras, decs = sampler.tangent_to_sky(xs, ys, 0)

    # Slice the 71x71 20*sigma-separated grid into 25 disjoint 200-source batches (exact same coords,
    # keyed draws, and N=5000; avoids O(N^2) distant-tail moment evaluation on isolated realizations).
    # Use deblend=True to skip unnecessary pixel-grid footprint merging (1 peak/source).
    all_specs = [(float(ras[i]), float(decs[i]), flux_true) for i in range(n_trials)]
    batches = [all_specs[s : s + _MC_BATCH_SIZE] for s in range(0, n_trials, _MC_BATCH_SIZE)]
    stages: list[Stage] = [GaussianCandidates(), GaussianDetection(deblend=True), GaussianMeasurement()]
    det_df = _run_batched_tabular(info, make_tabular_components, sampler, stages, batches)
    assert len(det_df) == n_trials

    # Full-scene vs 200-batch parity check on N=400: exact draw keys and rtol=1e-12 numerical agreement.
    det_full_400 = _run_batched_tabular(info, make_tabular_components, sampler, stages, [all_specs[:400]])
    key_cols = list(_TABULAR_DRAW_KEY_COLUMNS)
    full_s = det_full_400.sort_values(key_cols).reset_index(drop=True)
    batch_s = det_df.iloc[:400].sort_values(key_cols).reset_index(drop=True)
    for kcol in key_cols:
        assert np.array_equal(full_s[kcol].to_numpy(), batch_s[kcol].to_numpy())
    for col in ("ra", "dec", *_MEASUREMENT_FLOAT_COLUMNS):
        assert np.allclose(full_s[col].to_numpy(), batch_s[col].to_numpy(), rtol=1e-12, atol=1e-12)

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
    make_isolated_tangent_grid: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]],
    make_tabular_components: Callable[..., Any],
    make_fixed_detections: Callable[..., DetectionStage],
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

    # Fixed-position unthresholded isolated measurements sliced into disjoint 200-source batches.
    xs, ys = make_isolated_tangent_grid(n_trials, 20.0 * sigma, n_side=64)
    ras, decs = sampler.tangent_to_sky(xs, ys, 0)
    det_batches = [
        (ras[s : s + _MC_BATCH_SIZE], decs[s : s + _MC_BATCH_SIZE])
        for s in range(0, n_trials, _MC_BATCH_SIZE)
    ]
    comp_batches = [
        [(float(ras[i]), float(decs[i]), flux_val) for i in range(s, min(s + _MC_BATCH_SIZE, n_trials))]
        for s in range(0, n_trials, _MC_BATCH_SIZE)
    ]
    det_stage = _BatchFixedDetections(det_batches)
    det = _run_batched_tabular(
        info,
        make_tabular_components,
        sampler,
        [CandidatesStage(), det_stage, GaussianMeasurement(aperture_radius=ap_px)],
        comp_batches,
        on_batch=det_stage.select_batch,
    )
    assert len(det) == n_trials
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
        ap_args = (
            np.linspace(0.0, 25.0 * sigma, n_det, dtype=np.float64),
            np.zeros(n_det, dtype=np.float64),
            np.linspace(0.0, 30.0 * sigma, n_comp, dtype=np.float64),
            np.zeros(n_comp, dtype=np.float64),
            rng_ap.uniform(50.0, 500.0, size=n_comp),
        )
        ap_kw: dict[str, Any] = dict(
            sigma=sigma,
            aperture_radius_arcsec=r_test,
            sigma_f=lambda x: np.full(np.asarray(x, dtype=np.float64).shape, sigma_f_val, dtype=np.float64),
            fluxerr=np.full(n_det, sigma_f_val, dtype=np.float64),
            n_val=rng_ap.standard_normal(n_det),
            xi=rng_ap.standard_normal(n_det),
        )
        monkeypatch.setattr(meas_mod, "_APERTURE_DIRECT_MAX_PAIRS", 10_000)
        ap_direct, err_direct = _compute_aperture_flux(*ap_args, **ap_kw)
        monkeypatch.setattr(meas_mod, "_APERTURE_DIRECT_MAX_PAIRS", 0)
        ap_tree, err_tree = _compute_aperture_flux(*ap_args, **ap_kw)
        assert np.array_equal(ap_direct, ap_tree) and np.array_equal(err_direct, err_tree)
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
        [CandidatesStage(), make_fixed_detections(ra_c, dec_c), GaussianMeasurement(aperture_radius=ap_px)],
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
    xs_cap, ys_cap = xs[:n_cap], ys[:n_cap]
    ra_src, dec_src = cap_sampler.tangent_to_sky(xs_cap, ys_cap, 0)
    ra_off, dec_off = cap_sampler.tangent_to_sky(xs_cap + 3.0 * sigma, ys_cap, 0)
    cap_det_batches = [
        (ra_off[s : s + _MC_BATCH_SIZE], dec_off[s : s + _MC_BATCH_SIZE])
        for s in range(0, n_cap, _MC_BATCH_SIZE)
    ]
    cap_comp_batches = [
        [(float(ra_src[i]), float(dec_src[i]), 1000.0) for i in range(s, min(s + _MC_BATCH_SIZE, n_cap))]
        for s in range(0, n_cap, _MC_BATCH_SIZE)
    ]
    cap_det_stage = _BatchFixedDetections(cap_det_batches)
    det_cap = _run_batched_tabular(
        cap_info,
        make_tabular_components,
        cap_sampler,
        [CandidatesStage(), cap_det_stage, GaussianMeasurement(aperture_radius=sigma / pixel_scale)],
        cap_comp_batches,
        on_batch=cap_det_stage.select_batch,
    )
    assert len(det_cap) == n_cap
    ap_cap = det_cap["ap_flux"].to_numpy(dtype=np.float64)
    ap_err_cap = float(det_cap["ap_fluxerr"].iloc[0])
    psf_cap = det_cap["flux"].to_numpy(dtype=np.float64)
    assert abs(float(np.var(ap_cap, ddof=1)) / (ap_err_cap**2) - 1.0) < 0.07
    corr_cap = float(np.corrcoef(psf_cap, ap_cap)[0, 1])
    assert corr_cap > 0.9999


def test_measurement_fixed_position_moment_covariance_and_pd_nulling(
    make_tabular_survey: Callable[..., SurveyInfo],
    make_isolated_tangent_grid: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]],
    make_tabular_components: Callable[..., Any],
) -> None:
    """Moment noise matches exact Gaussian-fit covariance at nu=50 and nulls non-PD draws at S/N=5."""
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(10.0))
    sampler = KeyedSampler(seed=404, survey_name=info.survey_name, obstable=info.obstable)

    xs_grid, ys_grid = make_isolated_tangent_grid(4000, 20.0 * sigma, n_side=64)

    # 1. Isotropic K=1 at nu = 50 (N = 4000) and elongated K=2 rotated 35 deg (N = 3000).
    for is_elongated, n_trials in ((False, 4000), (True, 3000)):
        xs, ys = xs_grid[:n_trials], ys_grid[:n_trials]
        ra_c, dec_c = sampler.tangent_to_sky(xs, ys, 0)
        det_batches = [
            (ra_c[s : s + _MC_BATCH_SIZE], dec_c[s : s + _MC_BATCH_SIZE])
            for s in range(0, n_trials, _MC_BATCH_SIZE)
        ]
        if not is_elongated:
            comp_batches = [
                [
                    (float(ra_c[i]), float(dec_c[i]), 500.0)
                    for i in range(s, min(s + _MC_BATCH_SIZE, n_trials))
                ]
                for s in range(0, n_trials, _MC_BATCH_SIZE)
            ]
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
            pair1 = [(float(ra_1[i]), float(dec_1[i]), 400.0) for i in range(n_trials)]
            pair2 = [(float(ra_2[i]), float(dec_2[i]), 400.0) for i in range(n_trials)]
            # Keep both components of each elongated pair in the same batch as their center detection.
            comp_batches = [
                pair1[s : s + _MC_BATCH_SIZE] + pair2[s : s + _MC_BATCH_SIZE]
                for s in range(0, n_trials, _MC_BATCH_SIZE)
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

        det_stage = _BatchFixedDetections(det_batches, snr=50.0)
        det = _run_batched_tabular(
            info,
            make_tabular_components,
            sampler,
            [CandidatesStage(), det_stage, GaussianMeasurement()],
            comp_batches,
            on_batch=det_stage.select_batch,
        )
        assert len(det) == n_trials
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
    xs_pd, ys_pd = xs_grid[:n_pd], ys_grid[:n_pd]
    ra_pd, dec_pd = sampler.tangent_to_sky(xs_pd, ys_pd, 0)
    sampler_pd = KeyedSampler(seed=405, survey_name=info.survey_name, obstable=info.obstable)
    pd_det_batches = [
        (ra_pd[s : s + _MC_BATCH_SIZE], dec_pd[s : s + _MC_BATCH_SIZE])
        for s in range(0, n_pd, _MC_BATCH_SIZE)
    ]
    pd_comp_batches = [
        [(float(ra_pd[i]), float(dec_pd[i]), 50.0) for i in range(s, min(s + _MC_BATCH_SIZE, n_pd))]
        for s in range(0, n_pd, _MC_BATCH_SIZE)
    ]
    pd_det_stage = _BatchFixedDetections(pd_det_batches, snr=50.0)
    det_pd = _run_batched_tabular(
        info,
        make_tabular_components,
        sampler_pd,
        [CandidatesStage(), pd_det_stage, GaussianMeasurement()],
        pd_comp_batches,
        on_batch=pd_det_stage.select_batch,
    )
    assert len(det_pd) == n_pd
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
    # Walk-cap guard: faint peak 6*sigma from a 250x brighter neighbor fails cleanly to None.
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
    make_tabular_survey: Callable[..., SurveyInfo],
    make_tabular_components: Callable[..., Any],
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
    ct_one = make_tabular_components(info, [(180.0, 0.0, 100.0)])
    sampler_c = KeyedSampler(seed=17, survey_name=info.survey_name, obstable=info.obstable)
    emu_consumer.run_scene(ct_one, scene_id=0, region=(0, 0), survey_info=info, sampler=sampler_c)
    assert seen_keys == [(0, 0, 0)]

    # 3. Duplicate keyless coords, partial triplets, null/negative/duplicate explicit keys,
    #    and boolean coordinates all raise ValueError.
    class _BadCustomDetection(DetectionStage):
        def __init__(self, frame: pd.DataFrame) -> None:
            self.frame = frame

        def run(self, work: Workspace) -> None:
            work["detections"] = self.frame.copy(deep=True)

    def _det_frame(n: int = 1, **overrides: Any) -> pd.DataFrame:
        data: dict[str, Any] = {
            "scene_id": [0] * n,
            "obs_idx": [0] * n,
            "ra": [180.0 + 0.001 * i for i in range(n)],
            "dec": [0.0] * n,
            "snr": [10.0] * n,
        }
        data.update(overrides)
        return pd.DataFrame(data)

    bad_frames = [
        _det_frame(2, ra=[180.0, 180.0]),  # duplicate keyless coords
        _det_frame(1, _draw_cell_i=[0]),  # partial draw-key triplet
        _det_frame(
            1, _draw_cell_i=pd.Series([pd.NA], dtype=pd.Int64Dtype()), _draw_cell_j=[0], _draw_slot=[0]
        ),
        _det_frame(2, _draw_cell_i=[0, 0], _draw_cell_j=[0, 0], _draw_slot=[0, 0]),  # duplicate explicit keys
        _det_frame(1, _draw_cell_i=[0], _draw_cell_j=[0], _draw_slot=[-1]),  # negative slot
        _det_frame(1, ra=pd.Series([True], dtype=np.bool_)),  # boolean ra (keyless)
        _det_frame(
            1, ra=pd.Series([True], dtype=np.bool_), _draw_cell_i=[0], _draw_cell_j=[0], _draw_slot=[0]
        ),
    ]
    for bad_df in bad_frames:
        with pytest.raises(ValueError):
            run_tabular_stages(
                info,
                [(180.0, 0.0, 100.0)],
                [CandidatesStage(), _BadCustomDetection(bad_df), GaussianMeasurement()],
            )


def test_merge_detection_columns_and_none_detections(
    make_tabular_survey: Callable[..., SurveyInfo],
    make_tabular_components: Callable[..., Any],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Single-shot column merge strips non-canonical indexes, preserves extension dtypes, and handles None."""
    # 1. Non-canonical index=[7, 42] with NumPy (incl. read-only lone dtype), object (datetime/str+NA),
    # nullable, String, Arrow, and Categorical columns.
    ro_f32 = np.array([1.25, 2.5], dtype=np.float32)
    ro_f32.flags.writeable = False
    upstream = pd.DataFrame(
        {
            "scene_id": np.array([0, 0], dtype=np.int64),
            "ro_f32": pd.Series(ro_f32, index=[7, 42], copy=False),
            "dt_obj": pd.Series([datetime.datetime(2026, 1, 1), None], dtype=object, index=[7, 42]),
            "str_obj": pd.Series(["hello", pd.NA], dtype=object, index=[7, 42]),
            "snr": np.array([5.0, 6.0], dtype=np.float64),
            "null_i": pd.array([1, pd.NA], dtype=pd.Int64Dtype()),
            "str_s": pd.array(["a", "b"], dtype=pd.StringDtype()),
            "arr_s": pd.Series(
                pa.array(["x", None], type=pa.string()),
                dtype=pd.ArrowDtype(pa.string()),
                index=[7, 42],
            ),
            "cat_c": pd.Categorical(["r", "g"], categories=["g", "r"]),
            "flux": np.array([np.nan, np.nan], dtype=np.float64),
        },
        index=[7, 42],
        copy=False,
    )
    assert upstream["ro_f32"].to_numpy().flags.writeable is False
    with pd.option_context("future.infer_string", True):
        merged = _merge_detection_columns(
            upstream,
            {
                "_draw_cell_i": np.array([1, 2], dtype=np.int64),
                "snr": np.array([9.0, 10.0], dtype=np.float64),
                "flux": np.array([100.0, 200.0], dtype=np.float64),
                "ra_err": np.array([0.01, 0.02], dtype=np.float64),
            },
            2,
        )
    assert list(merged.index) == [0, 1] and merged.index.name is None
    # Overwritten columns stay in original upstream positions; genuinely new columns append in order.
    assert list(merged.columns) == [
        "scene_id",
        "ro_f32",
        "dt_obj",
        "str_obj",
        "snr",
        "null_i",
        "str_s",
        "arr_s",
        "cat_c",
        "flux",
        "_draw_cell_i",
        "ra_err",
    ]
    assert merged["snr"].tolist() == [9.0, 10.0]
    assert merged["flux"].tolist() == [100.0, 200.0]
    assert merged["dt_obj"].dtype == np.dtype(object)
    assert merged["dt_obj"].iloc[0] == datetime.datetime(2026, 1, 1) and merged["dt_obj"].iloc[1] is None
    assert merged["str_obj"].dtype == np.dtype(object)
    assert merged["str_obj"].iloc[0] == "hello" and pd.isna(merged["str_obj"].iloc[1])
    assert not np.shares_memory(merged["ro_f32"].to_numpy(), ro_f32)
    assert not np.shares_memory(merged["scene_id"].to_numpy(), upstream["scene_id"].to_numpy())
    assert merged["str_s"].tolist() == ["a", "b"]
    assert merged["arr_s"].iloc[0] == "x" and pd.isna(merged["arr_s"].iloc[1])
    assert merged["arr_s"].dtype == upstream["arr_s"].dtype
    assert merged["cat_c"].tolist() == ["r", "g"] and merged["cat_c"].dtype == upstream["cat_c"].dtype
    for ext_col in ("null_i", "str_s", "arr_s", "cat_c"):
        assert merged[ext_col].array is not upstream[ext_col].array

    # Mutating merged columns (NumPy, object, nullable, String, Arrow, Categorical) leaves upstream intact.
    merged.iloc[0, merged.columns.get_loc("scene_id")] = 99
    merged.iloc[0, merged.columns.get_loc("ro_f32")] = 9.5
    merged.iloc[0, merged.columns.get_loc("dt_obj")] = None
    merged.iloc[0, merged.columns.get_loc("str_obj")] = "mutated"
    merged.iloc[0, merged.columns.get_loc("null_i")] = 77
    merged.iloc[0, merged.columns.get_loc("str_s")] = "z"
    merged.iloc[0, merged.columns.get_loc("arr_s")] = "y"
    merged.iloc[0, merged.columns.get_loc("cat_c")] = "g"
    assert upstream["scene_id"].iloc[0] == 0
    assert float(upstream["ro_f32"].iloc[0]) == 1.25
    assert upstream["dt_obj"].iloc[0] == datetime.datetime(2026, 1, 1)
    assert upstream["str_obj"].iloc[0] == "hello"
    assert int(upstream["null_i"].iloc[0]) == 1
    assert upstream["str_s"].iloc[0] == "a"
    assert upstream["arr_s"].iloc[0] == "x"
    assert upstream["cat_c"].iloc[0] == "r"

    # 2. 0-row path preserves custom extension columns & exact order (_MEASUREMENT_FLOAT then _draw_cell_*).
    info = make_tabular_survey(seeing=0.8, pixel_scale=0.2, noise_model=ConstantFluxNoiseModel(10.0))
    sigma = 0.8 * FWHM_TO_SIGMA
    visit = VisitContext(
        obs_idx=0,
        mjd=60000.0,
        filter="r",
        pixel_scale=0.2,
        rotation=0.0,
        psf_sigma=sigma,
        sigma_f=lambda f: np.full(np.asarray(f, dtype=np.float64).shape, 10.0, dtype=np.float64),
    )
    ct = make_tabular_components(info, [(180.0, 0.0, 100.0)])
    work = make_workspace(survey_info=info, components=ct, visit=visit)

    class _WriteDet(DetectionStage):
        def __init__(self, val: pd.DataFrame | None) -> None:
            self._val = val

        def run(self, w: Workspace) -> None:
            w["detections"] = self._val

    empty_custom = upstream.iloc[:0].copy()
    empty_custom.index = pd.Index([], name="custom_idx")
    run_stage_in_workspace(work, _WriteDet(empty_custom), stage_idx=1)
    run_stage_in_workspace(work, GaussianMeasurement(), stage_idx=2)
    out_empty = work._products["detections"]
    assert len(out_empty) == 0 and isinstance(out_empty.index, pd.RangeIndex) and out_empty.index.name is None
    assert out_empty["arr_s"].dtype == upstream["arr_s"].dtype
    assert out_empty["cat_c"].dtype == upstream["cat_c"].dtype
    empty_flux = out_empty["flux"].to_numpy()
    empty_ci = out_empty["_draw_cell_i"].to_numpy()
    assert empty_flux is not meas_mod._EMPTY_F64_ARR
    assert empty_flux.__array_interface__["data"][0] != meas_mod._EMPTY_F64_ARR.__array_interface__["data"][0]
    assert empty_ci is not meas_mod._EMPTY_I64_ARR
    assert empty_ci.__array_interface__["data"][0] != meas_mod._EMPTY_I64_ARR.__array_interface__["data"][0]
    # Appended columns follow 0-row order: remaining measurement floats then tabular draw keys.
    new_in_empty = [c for c in out_empty.columns if c not in upstream.columns]
    expected_new_empty = [c for c in _MEASUREMENT_FLOAT_COLUMNS if c not in upstream.columns] + list(
        _TABULAR_DRAW_KEY_COLUMNS
    )
    assert new_in_empty == expected_new_empty

    # 3. detections is None writes canonical empty tabular detections frame.
    run_stage_in_workspace(work, _WriteDet(None), stage_idx=1)
    run_stage_in_workspace(work, GaussianMeasurement(), stage_idx=2)
    out_none = work._products["detections"]
    assert len(out_none) == 0
    for col in (*_MEASUREMENT_FLOAT_COLUMNS, *_TABULAR_DRAW_KEY_COLUMNS):
        assert col in out_none.columns


def test_end_to_end_diff_noise_factor_blinding_shuffle_and_hats_invariance(
    make_nested_frame: Callable[..., Any],
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
    spawn_pool: ProcessPoolExecutor,
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_catalog_blinded: Callable[[NestedFrame], None],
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

    out_par = emulate_products(
        {"SN": nf_orig},
        [info],
        emulators={"meas_test": emu_fine},
        rng=1234,
        executor=spawn_pool,
        progress_bar=False,
    )["meas_test"]

    assert len(out_coarse) >= 20

    # Blinding check: zero '_'-prefixed internal columns or truth leaks across top and nested tables.
    assert_catalog_blinded(out_coarse)

    # Verify coarse vs fine actually produced distinct HATS region partitions.
    coarse_regions = {decode_object_id(int(oid))[:2] for oid in out_coarse["object_id"].tolist()}
    fine_regions = {decode_object_id(int(oid))[:2] for oid in out_fine["object_id"].tolist()}
    assert len(fine_regions) > len(coarse_regions)

    # Exact bit-identity across serial vs spawn ProcessPoolExecutor (same partition).
    assert_emulated_catalogs_equal(out_fine, out_par, ignore_object_id_and_order=False)
    # Exact science bit-identity under shuffled input rows (including 3-coincident and 3-blended scenes).
    assert_emulated_catalogs_equal(
        out_coarse, out_shuf, ignore_object_id_and_order=False, ignore_truth_ids=True
    )
    # Exact science + truth equality across coarse vs fine HATS partitions (modulo object_id and row order).
    assert_emulated_catalogs_equal(out_coarse, out_fine, ignore_object_id_and_order=True)
