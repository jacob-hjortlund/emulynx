"""Tests for tabulated Kolmogorov and custom radial PSF profiles."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from scipy import integrate, special

from emulynx.images import (
    Gaussian,
    Kolmogorov,
    Moffat,
    PSFProfile,
    RadialPSF,
    RadialPSFModel,
    UsePSF,
    psf_to_fourier,
)
from emulynx.images._kolmogorov import KOLMOGOROV_C_A, _build_table, eval_kolmogorov, kolmogorov_u_hm
from emulynx.sampler import FWHM_TO_SIGMA, compute_psf_sigma
from emulynx.workspace import PSFGridSpec


def _kolmogorov_quad_oracle(u: float) -> float:
    """Integrate the exact normalized Kolmogorov Hankel transform on ``[0, 12]`` via ``quad``."""
    i0_exact = 0.6 * math.gamma(6.0 / 5.0)
    n_zeros = max(1, int(12.0 * u / math.pi) + 2)
    zeros = special.jn_zeros(0, n_zeros) / u
    pts = [0.0, *(float(z) for z in zeros if z < 12.0), 12.0]
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        val, _ = integrate.quad(
            lambda k, _u=u: k * float(special.j0(k * _u)) * math.exp(-(k ** (5.0 / 3.0))),
            a,
            b,
            epsabs=1e-17,
            epsrel=1e-13,
        )
        total += val
    return total / i0_exact


def test_kolmogorov_table_accuracy_positivity_monotonicity_and_splice() -> None:
    """Tabulated Kolmogorov engine matches quad oracle, stays positive/monotone, and splices cleanly."""
    expected_c_a = (10.0 * math.pi * (2.0 ** (6.0 / 5.0))) / (3.0 * math.gamma(6.0 / 5.0))
    assert float(KOLMOGOROV_C_A) == pytest.approx(expected_c_a, rel=1e-15, abs=0.0)
    assert float(eval_kolmogorov(0.0)) == pytest.approx(1.0, rel=0.0, abs=1e-15)
    assert float(eval_kolmogorov(kolmogorov_u_hm())) == pytest.approx(0.5, rel=0.0, abs=1e-12)

    # 1. Direct high-precision quad comparison at representative radii across [0.1, 60.0]
    probe_u = np.array([0.1, 1.0, 5.0, 20.0, 60.0], dtype=np.float64)
    oracle = np.array([_kolmogorov_quad_oracle(float(u)) for u in probe_u], dtype=np.float64)
    got_vec = eval_kolmogorov(probe_u)
    assert got_vec.dtype == np.float64
    assert got_vec.shape == probe_u.shape
    np.testing.assert_allclose(got_vec, oracle, rtol=1e-10, atol=0.0)
    for u_val, ref_val in zip(probe_u, oracle, strict=True):
        got_scalar = eval_kolmogorov(float(u_val))
        assert got_scalar.shape == ()
        assert got_scalar.dtype == np.float64
        assert float(got_scalar) == pytest.approx(float(ref_val), rel=1e-10, abs=0.0)

    # Shape preservation across 2D, 3D, empty, pure-tail, and mixed table/tail arrays
    mixed = np.array([[0.0, 1.5, 75.0], [80.0, 150.0, 300.0]], dtype=np.float64)
    got_mixed = eval_kolmogorov(mixed)
    assert got_mixed.shape == (2, 3)
    assert got_mixed.dtype == np.float64
    assert eval_kolmogorov(mixed.reshape(1, 2, 3)).shape == (1, 2, 3)
    assert eval_kolmogorov(np.empty((0, 4), dtype=np.float64)).shape == (0, 4)
    tail_arr = np.array([100.0, 200.0], dtype=np.float64)
    np.testing.assert_allclose(
        eval_kolmogorov(tail_arr),
        np.array([float(eval_kolmogorov(100.0)), float(eval_kolmogorov(200.0))]),
        rtol=0.0,
        atol=0.0,
    )

    # 2. Strict positivity and strict monotonicity on 10,000 points + all knot midpoints on [0, 75]
    spline, _, _ = _build_table()
    knots = spline.x
    assert knots.shape == (2048,)
    assert float(knots[0]) == 0.0
    assert float(knots[-1]) == 75.0
    midpoints = 0.5 * (knots[:-1] + knots[1:])
    dense_u = np.unique(np.concatenate([np.linspace(0.0, 75.0, 10_000, dtype=np.float64), midpoints]))
    dense_vals = eval_kolmogorov(dense_u)
    assert bool(np.all(dense_vals > 0.0))
    assert bool(np.all(np.diff(dense_vals) < 0.0))

    # 3. Exact C^0 continuity at u = 75.0 and asymptotic u^(-11/3) tail behavior
    f_at_75 = float(eval_kolmogorov(75.0))
    f_just_above = float(eval_kolmogorov(75.0 + 1e-9))
    assert f_just_above < f_at_75
    assert abs(f_just_above - f_at_75) / f_at_75 < 1e-10

    f_100 = float(eval_kolmogorov(100.0))
    f_200 = float(eval_kolmogorov(200.0))
    assert f_200 / f_100 == pytest.approx(2.0 ** (-11.0 / 3.0), rel=1e-14, abs=0.0)

    # Analytical Kolmogorov asymptotic expansion: f(u) ~ C_asymp * u^(-11/3) + C_2 * u^(-16/3).
    # At u = 75, the exact second term adds +5.27e-3 relative to leading-order C_asymp.
    i0_exact = 0.6 * math.gamma(6.0 / 5.0)
    c_asymp = (-(2.0 ** (8.0 / 3.0)) * math.gamma(11.0 / 6.0) / math.gamma(-5.0 / 6.0)) / i0_exact
    c_2 = (0.5 * (2.0 ** (13.0 / 3.0)) * math.gamma(8.0 / 3.0) / math.gamma(-5.0 / 3.0)) / i0_exact
    tail_coeff = f_200 * (200.0 ** (11.0 / 3.0))
    assert tail_coeff == pytest.approx(c_asymp, rel=6e-3, abs=0.0)
    two_term_at_75 = c_asymp * (75.0 ** (-11.0 / 3.0)) + c_2 * (75.0 ** (-16.0 / 3.0))
    assert f_at_75 == pytest.approx(two_term_at_75, rel=1e-4, abs=0.0)


@pytest.mark.parametrize("convolve_pixel", [False, True])
def test_kolmogorov_profile_area_fwhm_moments_and_fft(
    simple_obstable: ObsTable,
    seeing_only_obstable: ObsTable,
    simple_survey_info: SurveyInfo,
    make_workspace: Any,
    run_stage_in_workspace: Any,
    make_scene_grid: Callable[..., Any],
    assert_zero_shift_fft: Callable[..., None],
    convolve_pixel: bool,
) -> None:
    """Kolmogorov matches equal-area, FWHM, adaptive-moment, render, FFT, and pickle contracts."""
    profile = Kolmogorov()
    assert isinstance(profile, PSFProfile)

    # Equal-area, FWHM, and adaptive moments on psf_footprint-backed and seeing-only ObsTables
    model_fp = profile.bind(simple_obstable)
    assert isinstance(model_fp, RadialPSFModel)
    sigma_eq = float(compute_psf_sigma(simple_obstable, [0])[0])
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=[0])[0])
    assert model_fp.effective_area(0) == pytest.approx(expected_area, rel=1e-12, abs=0.0)
    assert model_fp.fwhm(0) / (sigma_eq / FWHM_TO_SIGMA) == pytest.approx(0.86, abs=0.02)
    ixx, iyy, ixy = model_fp.adaptive_moments(0)
    assert ixx == iyy and ixy == 0.0
    assert (2.0 * ixx) / (2.0 * sigma_eq**2) == pytest.approx(0.8206, abs=2e-3)

    model_seeing = profile.bind(seeing_only_obstable)
    sigma_eq_s = float(compute_psf_sigma(seeing_only_obstable, [0])[0])
    assert model_seeing.fwhm(0) / (sigma_eq_s / FWHM_TO_SIGMA) == pytest.approx(0.86, abs=0.02)
    ixx_s, iyy_s, ixy_s = model_seeing.adaptive_moments(0)
    assert ixx_s == iyy_s and ixy_s == 0.0
    assert (2.0 * ixx_s) / (2.0 * sigma_eq_s**2) == pytest.approx(0.8206, abs=2e-3)

    # Unit-sum symmetric render
    grid_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=convolve_pixel)
    img = model_fp.render(0, grid_spec)
    assert img.dtype == np.float64
    assert img.shape == (31, 31)
    assert float(img.min()) >= 0.0
    assert float(img.sum()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(img, img[::-1, :], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(img, img[:, ::-1], rtol=0.0, atol=1e-15)

    # Zero-shift FFT on standard and compact even SceneGrids
    for ny, nx, impulses in [
        (128, 128, ((64, 64), (41, 83))),
        (32, 32, ((16, 16), (11, 21))),
    ]:
        grid = make_scene_grid(ny, nx)
        psf_fft = psf_to_fourier(model_fp, 0, grid, convolve_pixel=convolve_pixel)
        assert_zero_shift_fft(psf_fft, grid, impulses)

    # Stdlib pickle round-trip of UsePSF(Kolmogorov()) and bound RadialPSFModel
    stage = UsePSF(profile)
    restored_stage = pickle.loads(pickle.dumps(stage))
    work = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work, restored_stage)
    restored_from_stage = work._get_internal("psf")
    assert isinstance(restored_from_stage, RadialPSFModel)
    restored_direct = pickle.loads(pickle.dumps(model_fp))
    np.testing.assert_array_equal(restored_from_stage.render(0, grid_spec), img)
    np.testing.assert_array_equal(restored_direct.render(0, grid_spec), img)


def _custom_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless unit-variance Gaussian radial profile."""
    return np.asarray(np.exp(-0.5 * u * u), dtype=np.float64)


def _custom_gaussian_scaled(u: np.ndarray) -> np.ndarray:
    """Evaluate unnormalized Gaussian radial profile with f(0) = 3.5."""
    return np.asarray(3.5 * np.exp(-0.5 * u * u), dtype=np.float64)


def _custom_moffat_25(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless Moffat(beta=2.5) radial profile."""
    return np.asarray(np.exp(-2.5 * np.log1p(u * u)), dtype=np.float64)


def _guarded_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate Gaussian while asserting inputs never exceed r_max=2.0."""
    u_arr = np.asarray(u, dtype=np.float64)
    assert bool(np.all(u_arr <= 2.0)), f"profile_fn evaluated beyond r_max=2.0: {u_arr.max()}"
    return np.asarray(np.exp(-0.5 * u_arr * u_arr), dtype=np.float64)


def _nonpositive_center_profile(u: np.ndarray) -> np.ndarray:
    """Return zero at u=0 and positive Gaussian values elsewhere."""
    return np.asarray(np.where(u == 0.0, 0.0, np.exp(-0.5 * u * u)), dtype=np.float64)


def _flat_profile(u: np.ndarray) -> np.ndarray:
    """Return a constant unit profile that never drops below half maximum."""
    return np.ones_like(u, dtype=np.float64)


def _slow_decay_profile(u: np.ndarray) -> np.ndarray:
    """Return a slowly decaying profile with f(25) > 0.5 * f(0)."""
    return np.asarray(1.0 / (1.0 + 0.01 * u), dtype=np.float64)


def _negative_tail_profile(u: np.ndarray) -> np.ndarray:
    """Return negative values for u > 1.0."""
    return np.asarray(np.where(u > 1.0, -1e-2, np.exp(-0.5 * u * u)), dtype=np.float64)


def _nan_profile(u: np.ndarray) -> np.ndarray:
    """Return NaN values for u > 1.0."""
    return np.asarray(np.where(u > 1.0, np.nan, np.exp(-0.5 * u * u)), dtype=np.float64)


@pytest.mark.parametrize(
    ("profile_fn", "ref_profile", "r_max"),
    [
        (_custom_gaussian, Gaussian(), 25.0),
        (_custom_gaussian_scaled, Gaussian(), 25.0),
        (_custom_moffat_25, Moffat(beta=2.5), 40.0),
    ],
)
@pytest.mark.parametrize("convolve_pixel", [False, True])
def test_radial_psf_matches_gaussian_and_moffat_oracles(
    simple_obstable: ObsTable,
    profile_fn: Any,
    ref_profile: PSFProfile,
    r_max: float,
    convolve_pixel: bool,
) -> None:
    """Custom RadialPSF matches Gaussian and Moffat(2.5) oracles within rtol=1e-4."""
    profile = RadialPSF(profile_fn, r_max=r_max)
    assert isinstance(profile, PSFProfile)
    model = profile.bind(simple_obstable)
    ref_model = ref_profile.bind(simple_obstable)
    assert isinstance(model, RadialPSFModel)

    assert model.effective_area(0) == pytest.approx(ref_model.effective_area(0), rel=1e-12, abs=0.0)
    assert model.fwhm(0) == pytest.approx(ref_model.fwhm(0), rel=1e-4, abs=0.0)
    got_m = model.adaptive_moments(0)
    ref_m = ref_model.adaptive_moments(0)
    assert got_m[0] == pytest.approx(ref_m[0], rel=1e-4, abs=0.0)
    assert got_m[1] == pytest.approx(ref_m[1], rel=1e-4, abs=0.0)
    assert got_m[2] == 0.0

    grid_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=convolve_pixel)
    np.testing.assert_allclose(
        model.render(0, grid_spec), ref_model.render(0, grid_spec), rtol=1e-4, atol=0.0
    )


def test_radial_psf_r_max_truncation_consistency_and_pickle(
    simple_obstable: ObsTable,
    simple_survey_info: SurveyInfo,
    make_workspace: Any,
    run_stage_in_workspace: Any,
) -> None:
    """RadialPSF truncates strictly at r_max without probing past it and round-trips via pickle."""
    truncated = RadialPSF(_guarded_gaussian, r_max=2.0)
    assert truncated.profile_fn is _guarded_gaussian
    assert truncated.r_max == 2.0
    model = truncated.bind(simple_obstable)
    s = model._scale(0)
    grid_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=False)
    step = grid_spec.pixel_scale / grid_spec.oversampling
    axis = (np.arange(31, dtype=np.float64) - 15.0) * step
    r_over_s = np.hypot(axis[:, None], axis[None, :]) / s
    assert bool(np.any(r_over_s > 2.0)) and bool(np.any(r_over_s <= 2.0))

    img = model.render(0, grid_spec)
    assert float(img.sum()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
    assert bool(np.all(img[r_over_s > 2.0] == 0.0))
    expected_raw = np.where(r_over_s <= 2.0, np.exp(-0.5 * r_over_s * r_over_s), 0.0)
    np.testing.assert_allclose(img, expected_raw / float(expected_raw.sum()), rtol=0.0, atol=1e-15)

    # Stdlib pickle round-trip of UsePSF(RadialPSF(...)) and bound model
    stage = UsePSF(RadialPSF(_custom_gaussian, r_max=15.0))
    restored_stage = pickle.loads(pickle.dumps(stage))
    work_orig = make_workspace(survey_info=simple_survey_info)
    work_restored = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work_orig, stage)
    run_stage_in_workspace(work_restored, restored_stage)
    orig_model = work_orig._get_internal("psf")
    restored_model = work_restored._get_internal("psf")
    direct_model = pickle.loads(pickle.dumps(orig_model))
    conv_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=True)
    expected_img = orig_model.render(0, conv_spec)
    np.testing.assert_array_equal(restored_model.render(0, conv_spec), expected_img)
    np.testing.assert_array_equal(direct_model.render(0, conv_spec), expected_img)


def test_radial_psf_validation_errors() -> None:
    """RadialPSF rejects non-callable profile_fn, invalid r_max, and unnormalizable profiles."""
    with pytest.raises(TypeError):
        RadialPSF("not_callable")  # type: ignore[arg-type]

    for bad_r_max in (0.0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            RadialPSF(_custom_gaussian, r_max=bad_r_max)

    for bad_fn in (
        _nonpositive_center_profile,
        _flat_profile,
        _slow_decay_profile,
        _negative_tail_profile,
        _nan_profile,
    ):
        with pytest.raises(ValueError):
            RadialPSF(bad_fn, r_max=25.0)
