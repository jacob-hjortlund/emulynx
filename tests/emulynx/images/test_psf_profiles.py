"""Tests for tabulated Kolmogorov and custom radial PSF profiles."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from scipy import integrate, special

from emulynx.images import Gaussian, Kolmogorov, Moffat, PSFProfile, RadialPSF, RadialPSFModel
from emulynx.images._kolmogorov import KOLMOGOROV_C_A, _build_table, eval_kolmogorov, kolmogorov_u_hm
from emulynx.images.psf import _TruncatedRadialEval
from emulynx.sampler import FWHM_TO_SIGMA, compute_psf_sigma
from emulynx.workspace import PSFGridSpec

from .conftest import eval_gaussian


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
    """Tabulated Kolmogorov engine matches quad oracles, stays positive/monotone, and splices cleanly."""
    i1, _ = integrate.quad(
        lambda u: u * float(eval_kolmogorov(u)), 0.0, math.inf, epsabs=0.0, epsrel=1e-10, limit=200
    )
    i2, _ = integrate.quad(
        lambda u: u * (float(eval_kolmogorov(u)) ** 2), 0.0, math.inf, epsabs=0.0, epsrel=1e-10, limit=200
    )
    assert float(KOLMOGOROV_C_A) == pytest.approx(2.0 * math.pi * (i1 * i1) / i2, rel=1e-5, abs=0.0)
    assert float(eval_kolmogorov(0.0)) == pytest.approx(1.0, rel=0.0, abs=1e-15)
    assert float(eval_kolmogorov(kolmogorov_u_hm())) == pytest.approx(0.5, rel=0.0, abs=1e-12)

    # 1. Direct high-precision quad comparison at representative radii across [0.1, 60.0]
    probe_u = np.array([0.1, 1.0, 5.0, 20.0, 60.0], dtype=np.float64)
    oracle = np.array([_kolmogorov_quad_oracle(float(u)) for u in probe_u], dtype=np.float64)
    got_vec = eval_kolmogorov(probe_u)
    assert got_vec.dtype == np.float64
    assert got_vec.shape == probe_u.shape
    np.testing.assert_allclose(got_vec, oracle, rtol=1e-10, atol=0.0)
    got_scalar = eval_kolmogorov(1.0)
    assert got_scalar.shape == ()
    assert got_scalar.dtype == np.float64
    assert float(got_scalar) == pytest.approx(float(oracle[1]), rel=1e-10, abs=0.0)

    # Shape preservation for a 2D mixed table/tail array
    mixed = np.array([[0.0, 1.5, 75.0], [80.0, 150.0, 300.0]], dtype=np.float64)
    got_mixed = eval_kolmogorov(mixed)
    assert got_mixed.shape == (2, 3)
    assert got_mixed.dtype == np.float64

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
    i0_exact = 0.6 * math.gamma(6.0 / 5.0)
    c_asymp = (-(2.0 ** (8.0 / 3.0)) * math.gamma(11.0 / 6.0) / math.gamma(-5.0 / 6.0)) / i0_exact
    c_2 = (0.5 * (2.0 ** (13.0 / 3.0)) * math.gamma(8.0 / 3.0) / math.gamma(-5.0 / 3.0)) / i0_exact
    tail_coeff = f_200 * (200.0 ** (11.0 / 3.0))
    assert tail_coeff == pytest.approx(c_asymp, rel=6e-3, abs=0.0)
    two_term_at_75 = c_asymp * (75.0 ** (-11.0 / 3.0)) + c_2 * (75.0 ** (-16.0 / 3.0))
    assert f_at_75 == pytest.approx(two_term_at_75, rel=1e-4, abs=0.0)


def test_kolmogorov_profile_area_fwhm_moments_and_render(simple_obstable: ObsTable) -> None:
    """Kolmogorov matches equal-area, tightened FWHM/moment ratios, and symmetric render contracts."""
    profile = Kolmogorov()
    assert isinstance(profile, PSFProfile)

    model = profile.bind(simple_obstable)
    assert isinstance(model, RadialPSFModel)
    sigma_eq = float(compute_psf_sigma(simple_obstable, [0])[0])
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=[0])[0])
    assert model.effective_area(0) == pytest.approx(expected_area, rel=1e-12, abs=0.0)
    assert model.fwhm(0) / (sigma_eq / FWHM_TO_SIGMA) == pytest.approx(0.85894, abs=1e-4)
    ixx, iyy, ixy = model.adaptive_moments(0)
    assert ixx == iyy and ixy == 0.0
    assert (2.0 * ixx) / (2.0 * sigma_eq**2) == pytest.approx(0.81884, abs=1e-4)

    for convolve_pixel in (False, True):
        grid_spec = PSFGridSpec(
            shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=convolve_pixel
        )
        img = model.render(0, grid_spec)
        assert img.dtype == np.float64
        assert img.shape == (31, 31)
        assert float(img.min()) >= 0.0
        assert float(img.sum()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
        np.testing.assert_allclose(img, img[::-1, :], rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(img, img[:, ::-1], rtol=0.0, atol=1e-15)


def _custom_gaussian_scaled(u: np.ndarray) -> np.ndarray:
    """Evaluate unnormalized Gaussian radial profile with f(0) = 3.5."""
    return np.asarray(3.5 * np.exp(-0.5 * u * u), dtype=np.float64)


def _custom_moffat_25(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless Moffat(beta=2.5) radial profile."""
    return np.asarray(np.exp(-2.5 * np.log1p(u * u)), dtype=np.float64)


def _guarded_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate Gaussian while asserting 1D inputs never exceed r_max=2.0."""
    u_arr = np.asarray(u, dtype=np.float64)
    assert u_arr.ndim == 1, f"profile_fn must receive 1D arrays, got ndim={u_arr.ndim}"
    assert bool(np.all(u_arr <= 2.0)), f"profile_fn evaluated beyond r_max=2.0: {u_arr.max()}"
    return np.asarray(np.exp(-0.5 * u_arr * u_arr), dtype=np.float64)


def _core_halo_profile(u: np.ndarray) -> np.ndarray:
    """Evaluate multiscale core+halo Gaussian profile with 3-decade scale separation."""
    return np.asarray(
        np.exp(-0.5 * (u / 0.003) ** 2) + 1e-5 * np.exp(-0.5 * (u / 5.0) ** 2),
        dtype=np.float64,
    )


def _ringed_profile(u: np.ndarray) -> np.ndarray:
    """Evaluate non-monotone Gaussian core plus secondary ring profile."""
    return np.asarray(
        np.exp(-0.5 * (u / 0.16) ** 2) + 0.55 * np.exp(-0.5 * ((u - 0.39) / 0.06) ** 2),
        dtype=np.float64,
    )


def _nonpositive_center_profile(u: np.ndarray) -> np.ndarray:
    """Return zero at u=0 and positive Gaussian values elsewhere."""
    return np.asarray(np.where(u == 0.0, 0.0, np.exp(-0.5 * u * u)), dtype=np.float64)


def _flat_profile(u: np.ndarray) -> np.ndarray:
    """Return a constant unit profile that never drops below half maximum."""
    return np.ones_like(u, dtype=np.float64)


def _negative_tail_profile(u: np.ndarray) -> np.ndarray:
    """Return negative values for u > 1.0."""
    return np.asarray(np.where(u > 1.0, -1e-2, np.exp(-0.5 * u * u)), dtype=np.float64)


def _nan_profile(u: np.ndarray) -> np.ndarray:
    """Return NaN values for u > 1.0."""
    return np.asarray(np.where(u > 1.0, np.nan, np.exp(-0.5 * u * u)), dtype=np.float64)


def _bad_shape_profile(u: np.ndarray) -> np.ndarray:
    """Return a mismatched 2D column shape for any 1D input array."""
    return np.asarray(np.exp(-0.5 * u * u)[:, None], dtype=np.float64)


def _squeezed_shape_profile(u: np.ndarray) -> np.ndarray:
    """Squeeze length-1 arrays to 0D to trigger evaluator shape mismatch."""
    return np.asarray(np.squeeze(np.exp(-0.5 * u * u)), dtype=np.float64)


@pytest.mark.parametrize(
    ("profile_fn", "ref_profile", "r_max"),
    [
        (eval_gaussian, Gaussian(), 25.0),
        (_custom_gaussian_scaled, Gaussian(), 25.0),
        (_custom_moffat_25, Moffat(beta=2.5), 40.0),
    ],
)
def test_radial_psf_matches_gaussian_and_moffat_oracles(
    simple_obstable: ObsTable,
    profile_fn: Any,
    ref_profile: PSFProfile,
    r_max: float,
) -> None:
    """Custom RadialPSF matches Gaussian and Moffat(2.5) oracles within rtol=1e-4."""
    profile = RadialPSF(profile_fn, r_max=r_max)
    assert isinstance(profile, PSFProfile)
    model = profile.bind(simple_obstable)
    ref_model = ref_profile.bind(simple_obstable)
    assert isinstance(model, RadialPSFModel)

    assert model.fwhm(0) == pytest.approx(ref_model.fwhm(0), rel=1e-4, abs=0.0)
    got_m = model.adaptive_moments(0)
    ref_m = ref_model.adaptive_moments(0)
    assert got_m[0] == pytest.approx(ref_m[0], rel=1e-4, abs=0.0)
    assert got_m[1] == pytest.approx(ref_m[1], rel=1e-4, abs=0.0)
    assert got_m[2] == 0.0

    for convolve_pixel in (False, True):
        grid_spec = PSFGridSpec(
            shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=convolve_pixel
        )
        np.testing.assert_allclose(
            model.render(0, grid_spec), ref_model.render(0, grid_spec), rtol=1e-4, atol=0.0
        )


def test_radial_psf_r_max_truncation_consistency(simple_obstable: ObsTable) -> None:
    """RadialPSF truncates strictly at r_max with exact c_A scaling for point and pixel-convolved renders."""
    r_cut = 2.0
    truncated = RadialPSF(_guarded_gaussian, r_max=r_cut)
    assert truncated.profile_fn is _guarded_gaussian
    assert truncated.r_max == r_cut
    model = truncated.bind(simple_obstable)
    s = model._scale(0)

    # Exact truncated-Gaussian c_A and scale radius relation
    sigma_eq = float(compute_psf_sigma(simple_obstable, [0])[0])
    expected_c_a = (
        4.0 * math.pi * ((1.0 - math.exp(-0.5 * r_cut * r_cut)) ** 2) / (1.0 - math.exp(-r_cut * r_cut))
    )
    assert truncated._c_a == pytest.approx(expected_c_a, rel=1e-11, abs=0.0)
    assert s == pytest.approx(sigma_eq * math.sqrt(4.0 * math.pi / expected_c_a), rel=1e-11, abs=0.0)

    # Point-sampled render: strictly zero outside r_max without probing > r_max
    point_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=False)
    step = point_spec.pixel_scale / point_spec.oversampling
    axis = (np.arange(31, dtype=np.float64) - 15.0) * step
    r_over_s = np.hypot(axis[:, None], axis[None, :]) / s
    assert bool(np.any(r_over_s > r_cut)) and bool(np.any(r_over_s <= r_cut))

    img = model.render(0, point_spec)
    assert float(img.sum()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
    assert bool(np.all(img[r_over_s > r_cut] == 0.0))
    expected_raw = np.where(r_over_s <= r_cut, np.exp(-0.5 * r_over_s * r_over_s), 0.0)
    np.testing.assert_allclose(img, expected_raw / float(expected_raw.sum()), rtol=0.0, atol=1e-15)

    # Pixel-convolved render spanning core boundary and all-outside far-wing pixel blocks
    conv_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=1, convolve_pixel=True)
    conv_axis = (np.arange(31, dtype=np.float64) - 15.0) * conv_spec.pixel_scale
    conv_r = np.hypot(conv_axis[:, None], conv_axis[None, :])
    core_radius = max(4.0 * s, 3.0 * model.fwhm(0)) + conv_spec.pixel_scale
    assert float(conv_r.max()) > core_radius
    conv_img = model.render(0, conv_spec)
    assert float(conv_img.sum()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
    strictly_outside = (conv_r - 0.5 * math.sqrt(2.0) * conv_spec.pixel_scale) > r_cut * s
    assert bool(np.any(strictly_outside))
    assert bool(np.all(conv_img[strictly_outside] == 0.0))

    # Direct all-outside evaluator call returns zeros without invoking profile_fn
    all_out = model._eval_fn(np.array([[2.5, 3.0], [4.0, 5.0]], dtype=np.float64))
    np.testing.assert_array_equal(all_out, np.zeros((2, 2), dtype=np.float64))


def test_radial_psf_multiscale_large_rmax_and_ringed_numerics() -> None:
    """RadialPSF solves u_hm, c_A, and c_M accurately on core+halo, large r_max, and ringed profiles."""
    # Multiscale core+halo at default r_max=25.0
    core_halo = RadialPSF(_core_halo_profile, r_max=25.0)
    assert core_halo._u_hm == pytest.approx(0.0035322555, rel=1e-6, abs=0.0)
    assert core_halo._c_a == pytest.approx(0.093632317136, rel=1e-7, abs=0.0)
    assert core_halo._c_m == pytest.approx(9.000360014012e-6, rel=1e-8, abs=0.0)

    # Large r_max=20000.0 Gaussian and Moffat(2.5)
    large_gauss = RadialPSF(eval_gaussian, r_max=20000.0)
    assert large_gauss._u_hm == pytest.approx(math.sqrt(2.0 * math.log(2.0)), rel=1e-10, abs=0.0)
    assert large_gauss._c_a == pytest.approx(4.0 * math.pi, rel=1e-7, abs=0.0)
    assert large_gauss._c_m == pytest.approx(1.0, rel=1e-8, abs=0.0)

    large_moffat = RadialPSF(_custom_moffat_25, r_max=20000.0)
    assert large_moffat._c_a == pytest.approx(math.pi * 4.0 / (1.5**2), rel=1e-5, abs=0.0)
    assert large_moffat._c_m == pytest.approx(0.311575169169, rel=1e-8, abs=0.0)

    # Ringed non-monotone PSF finds the same first half-maximum crossing across r_max=5 and 25
    ringed_5 = RadialPSF(_ringed_profile, r_max=5.0)
    ringed_25 = RadialPSF(_ringed_profile, r_max=25.0)
    assert ringed_5._u_hm == pytest.approx(0.18893036, rel=1e-6, abs=0.0)
    assert ringed_25._u_hm == pytest.approx(ringed_5._u_hm, rel=1e-10, abs=0.0)
    assert ringed_25._c_a == pytest.approx(ringed_5._c_a, rel=1e-8, abs=0.0)
    assert ringed_25._c_m == pytest.approx(ringed_5._c_m, rel=1e-8, abs=0.0)


def test_truncated_radial_eval_masks_and_validates() -> None:
    """_TruncatedRadialEval skips u > r_max and rejects negative or non-finite values inside r_max."""
    seen: list[np.ndarray] = []

    def _recording_profile(u: np.ndarray) -> np.ndarray:
        seen.append(u.copy())
        return np.asarray(2.0 * np.exp(-0.5 * u * u), dtype=np.float64)

    evaluator = _TruncatedRadialEval(_recording_profile, f0=2.0, r_max=2.0)

    mixed = np.array([[0.0, 2.0], [2.5, 4.0]], dtype=np.float64)
    got_mixed = evaluator(mixed)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.array([0.0, 2.0], dtype=np.float64))
    np.testing.assert_allclose(
        got_mixed,
        np.array([[1.0, math.exp(-2.0)], [0.0, 0.0]], dtype=np.float64),
        rtol=0.0,
        atol=1e-15,
    )

    outside = np.array([2.1, 3.0], dtype=np.float64)
    np.testing.assert_array_equal(evaluator(outside), np.zeros(2, dtype=np.float64))
    assert len(seen) == 1

    for bad_value in (-1e-3, math.nan, math.inf):

        def _bad_profile(u: np.ndarray, _v: float = bad_value) -> np.ndarray:
            return np.full_like(u, _v, dtype=np.float64)

        bad_eval = _TruncatedRadialEval(_bad_profile, f0=1.0, r_max=2.0)
        with pytest.raises(ValueError, match="finite non-negative"):
            bad_eval(np.array([0.5, 3.0], dtype=np.float64))


def test_radial_psf_validation_errors() -> None:
    """RadialPSF rejects non-callable profile_fn, invalid r_max, and unnormalizable profiles."""
    with pytest.raises(TypeError):
        RadialPSF("not_callable")  # type: ignore[arg-type]

    for bad_r_max in (0.0, -1.0, True):
        with pytest.raises(ValueError):
            RadialPSF(eval_gaussian, r_max=bad_r_max)

    for bad_fn in (
        _nonpositive_center_profile,
        _flat_profile,
        _negative_tail_profile,
        _nan_profile,
        _bad_shape_profile,
        _squeezed_shape_profile,
    ):
        with pytest.raises(ValueError):
            RadialPSF(bad_fn, r_max=25.0)
