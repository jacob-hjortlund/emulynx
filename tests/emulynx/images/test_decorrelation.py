"""Tests for Fourier noise decorrelation and LSST estimateVariancePlane propagation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.signal import fftconvolve

from emulynx.images._diffim import SubtractResult, fit_alard_lupton_kernel, subtract_and_decorrelate
from emulynx.images.grid import DECORR_BORDER_PX, MAX_ALARD_LUPTON_HALF_WIDTH_PX

from .conftest import _render_gaussian_psf

_VALID_BORDER_PX: int = MAX_ALARD_LUPTON_HALF_WIDTH_PX + DECORR_BORDER_PX


def _reference_decorrelation_fft2(
    science_data: np.ndarray,
    warped_tmpl_data: np.ndarray,
    science_bg_var: float,
    tmpl_bg_var: float,
    kappa_eff: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Compute independent full-fft2 decorrelation image, Parseval weights, and background var."""
    ny, nx = science_data.shape
    nky, nkx = kappa_eff.shape
    fy = 2 * int(next_fast_len((ny + nky) // 2, real=True))
    fx = 2 * int(next_fast_len((nx + nkx) // 2, real=True))
    assert fy % 2 == 0 and fx % 2 == 0
    assert fy >= ny + nky - 1 and fx >= nx + nkx - 1

    raw_diff = science_data - fftconvolve(warped_tmpl_data, kappa_eff, mode="same")
    k_pad = np.zeros((fy, fx), dtype=np.float64)
    k_pad[:nky, :nkx] = kappa_eff
    k_pad = np.roll(k_pad, (-(nky // 2), -(nkx // 2)), axis=(0, 1))
    k_fft = np.fft.fft2(k_pad)
    k_abs2 = np.abs(k_fft) ** 2

    k_eff = float(np.sum(kappa_eff))
    num = science_bg_var + tmpl_bg_var * (k_eff * k_eff)
    phi = np.sqrt(num / (science_bg_var + tmpl_bg_var * k_abs2))

    raw_pad = np.zeros((fy, fx), dtype=np.float64)
    raw_pad[:ny, :nx] = raw_diff
    diff_ref = np.fft.ifft2(np.fft.fft2(raw_pad) * phi).real[:ny, :nx]
    w_s_ref = float(np.mean(phi * phi))
    w_t_ref = float(np.mean((phi * phi) * k_abs2))
    return diff_ref, w_s_ref, w_t_ref, float(num)


def _radial_psd_ratio(ensemble_crops: np.ndarray) -> float:
    """Compute ``max(radial_psd) / min(radial_psd)`` across radial annuli in ``[0, 0.5]`` cyc/px."""
    _, ny, nx = ensemble_crops.shape
    psd_2d = np.mean(np.abs(np.fft.fft2(ensemble_crops, axes=(-2, -1))) ** 2, axis=0) / float(ny * nx)
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    q = np.hypot(ky[:, None], kx[None, :])
    edges = (0.0, 0.05, 0.12, 0.22, 0.35, 0.50)
    means = [float(np.mean(psd_2d[(q >= edges[b]) & (q < edges[b + 1])])) for b in range(len(edges) - 1)]
    return max(means) / min(means)


def _lag1_autocorr(ensemble_crops: np.ndarray) -> float:
    """Estimate mean horizontal/vertical nearest-neighbor lag-1 correlation across an ensemble."""
    var = float(np.mean(ensemble_crops * ensemble_crops))
    cov_x = float(np.mean(ensemble_crops[:, :, :-1] * ensemble_crops[:, :, 1:]))
    cov_y = float(np.mean(ensemble_crops[:, :-1, :] * ensemble_crops[:, 1:, :]))
    return 0.5 * (cov_x + cov_y) / var


@pytest.mark.parametrize("do_decorrelation", [True, False])
@pytest.mark.parametrize("flux_scale", [1.0, 1.005])
def test_decorrelation_zero_template_variance_short_circuit(
    do_decorrelation: bool, flux_scale: float
) -> None:
    """Zero template variance short-circuits identically regardless of do_decorrelation."""
    rng = np.random.default_rng(101)
    sci = rng.normal(0.0, 10.0, size=(65, 67))
    sci_var = np.full((65, 67), 100.0, dtype=np.float64)
    sci_var[30:35, 31:36] += 450.0
    tmpl = rng.normal(0.0, 5.0, size=(65, 67))
    tmpl_var = np.zeros((65, 67), dtype=np.float64)
    kernel = fit_alard_lupton_kernel(_render_gaussian_psf(0.8), _render_gaussian_psf(1.1))

    sci_copy, sci_var_copy, tmpl_copy = sci.copy(), sci_var.copy(), tmpl.copy()
    res = subtract_and_decorrelate(
        sci,
        sci_var,
        100.0,
        tmpl,
        tmpl_var,
        0.0,
        kernel,
        flux_scale=flux_scale,
        do_decorrelation=do_decorrelation,
    )
    assert isinstance(res, SubtractResult)
    diff_data, diff_var, diff_bg_var = res.diff_data, res.diff_var, res.diff_bg_var

    raw_diff = sci - fftconvolve(tmpl, flux_scale * kernel, mode="same")
    assert diff_data.dtype == np.float64 and diff_data.flags.c_contiguous and not diff_data.flags.writeable
    assert diff_var.dtype == np.float64 and diff_var.flags.c_contiguous and not diff_var.flags.writeable
    assert not np.shares_memory(diff_var, sci_var)
    assert sci_var.flags.writeable
    assert isinstance(diff_bg_var, float) and diff_bg_var == 100.0
    np.testing.assert_array_equal(diff_var, sci_var)
    np.testing.assert_array_equal(diff_data, raw_diff)
    np.testing.assert_array_equal(sci, sci_copy)
    np.testing.assert_array_equal(sci_var, sci_var_copy)
    np.testing.assert_array_equal(tmpl, tmpl_copy)


def test_decorrelation_disabled_variance_propagation() -> None:
    """Disabled decorrelation propagates science_var + max(0, conv(tmpl_var, kappa_eff**2))."""
    rng = np.random.default_rng(202)
    ny, nx = 63, 66
    s, t, flux_scale = 100.0, 25.0, 1.01
    sci = rng.normal(0.0, math.sqrt(s), size=(ny, nx))
    sci_var = np.full((ny, nx), s, dtype=np.float64)
    sci_var[31, 33] += 800.0
    tmpl = rng.normal(0.0, math.sqrt(t), size=(ny, nx))
    # Include both localized spikes and exact-zero regions to exercise clamping of tiny FFT negatives.
    tmpl_var = np.zeros((ny, nx), dtype=np.float64)
    tmpl_var[20:45, 20:45] = t
    tmpl_var[31, 33] += 300.0
    kernel = fit_alard_lupton_kernel(_render_gaussian_psf(0.8), _render_gaussian_psf(1.1))

    res = subtract_and_decorrelate(
        sci,
        sci_var,
        s,
        tmpl,
        tmpl_var,
        t,
        kernel,
        flux_scale=flux_scale,
        do_decorrelation=False,
    )
    diff_data, diff_var, diff_bg_var = res.diff_data, res.diff_var, res.diff_bg_var

    kappa_eff = flux_scale * kernel
    k_sq = kappa_eff * kappa_eff
    expected_data = sci - fftconvolve(tmpl, kappa_eff, mode="same")
    expected_var = sci_var + np.maximum(0.0, fftconvolve(tmpl_var, k_sq, mode="same"))
    expected_bg = s + t * float(np.sum(k_sq))

    assert diff_data.dtype == np.float64 and diff_data.flags.c_contiguous and not diff_data.flags.writeable
    assert diff_var.dtype == np.float64 and diff_var.flags.c_contiguous and not diff_var.flags.writeable
    np.testing.assert_array_equal(diff_data, expected_data)
    np.testing.assert_allclose(diff_var, expected_var, rtol=1e-13, atol=1e-13)
    assert bool(np.all(diff_var >= sci_var))
    assert diff_bg_var == pytest.approx(expected_bg, rel=1e-13)


@pytest.mark.parametrize(
    ("shape", "seeing_t", "seeing_s", "flux_scale"),
    [
        ((61, 61), 0.8, 1.1, 1.005),
        ((64, 64), 0.8, 1.1, 0.995),
        ((61, 64), 1.0, 0.6, 1.005),
        ((64, 61), 0.8, 1.0, 1.0),
    ],
)
def test_decorrelation_parseval_identity_and_bright_source_variance(
    shape: tuple[int, int], seeing_t: float, seeing_s: float, flux_scale: float
) -> None:
    """Verify exact rfft2 Parseval weights, s + t*k_eff^2 flat background, and bright-source weights."""
    rng = np.random.default_rng(303)
    ny, nx = shape
    s, t = 85.0, 22.5
    sci = rng.normal(0.0, math.sqrt(s), size=shape)
    tmpl = rng.normal(0.0, math.sqrt(t), size=shape)
    sci_var_flat = np.full(shape, s, dtype=np.float64)
    tmpl_var_flat = np.full(shape, t, dtype=np.float64)
    kernel = fit_alard_lupton_kernel(_render_gaussian_psf(seeing_t), _render_gaussian_psf(seeing_s))
    kappa_eff = flux_scale * kernel

    # Pass read-only inputs (matching frozen ImagePlane arrays in production).
    for arr in (sci, tmpl, sci_var_flat, tmpl_var_flat):
        arr.flags.writeable = False

    res_flat = subtract_and_decorrelate(
        sci,
        sci_var_flat,
        s,
        tmpl,
        tmpl_var_flat,
        t,
        kernel,
        flux_scale=flux_scale,
        do_decorrelation=True,
    )
    diff_data, diff_var_flat, diff_bg_var = res_flat.diff_data, res_flat.diff_var, res_flat.diff_bg_var
    diff_ref, w_s_ref, w_t_ref, num_ref = _reference_decorrelation_fft2(sci, tmpl, s, t, kappa_eff)

    assert diff_data.dtype == np.float64 and diff_data.flags.c_contiguous and not diff_data.flags.writeable
    assert (
        diff_var_flat.dtype == np.float64
        and diff_var_flat.flags.c_contiguous
        and not diff_var_flat.flags.writeable
    )
    assert diff_bg_var == pytest.approx(num_ref, rel=1e-13)
    np.testing.assert_allclose(diff_var_flat, num_ref, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(diff_data, diff_ref, rtol=0.0, atol=1e-11)

    # Bright source on science_var isolates w_s; bright host on warped_tmpl_var isolates w_t.
    v_src = np.zeros(shape, dtype=np.float64)
    v_src[ny // 2 - 2 : ny // 2 + 3, nx // 2 - 2 : nx // 2 + 3] = 2500.0
    res_sci_src = subtract_and_decorrelate(
        sci, sci_var_flat + v_src, s, tmpl, tmpl_var_flat, t, kernel, flux_scale=flux_scale
    )
    diff_var_sci_src = res_sci_src.diff_var
    delta_sci = diff_var_sci_src - diff_bg_var
    assert bool(np.all(diff_var_sci_src > 0.0)) and bool(np.all(delta_sci >= -1e-10))
    w_s_obs = float(delta_sci[ny // 2, nx // 2]) / 2500.0
    assert w_s_obs > 0.0 and w_s_obs == pytest.approx(w_s_ref, rel=1e-13)
    np.testing.assert_allclose(delta_sci, w_s_ref * v_src, rtol=1e-12, atol=1e-10)

    res_tmpl_src = subtract_and_decorrelate(
        sci, sci_var_flat, s, tmpl, tmpl_var_flat + v_src, t, kernel, flux_scale=flux_scale
    )
    diff_var_tmpl_src = res_tmpl_src.diff_var
    delta_tmpl = diff_var_tmpl_src - diff_bg_var
    w_t_obs = float(delta_tmpl[ny // 2, nx // 2]) / 2500.0
    assert w_t_obs > 0.0 and w_t_obs == pytest.approx(w_t_ref, rel=1e-13)
    np.testing.assert_allclose(delta_tmpl, w_t_ref * v_src, rtol=1e-12, atol=1e-10)
    assert w_s_obs * s + w_t_obs * t == pytest.approx(num_ref, rel=1e-13)


def test_decorrelation_asymmetric_kernel_alignment_and_guards() -> None:
    """Verify exact alignment on asymmetric odd kernels and Dirac-delta identity."""
    rng = np.random.default_rng(404)
    shape = (53, 58)
    s, t = 64.0, 16.0
    sci = rng.normal(0.0, math.sqrt(s), size=shape)
    tmpl = rng.normal(0.0, math.sqrt(t), size=shape)
    sci_var = np.full(shape, s, dtype=np.float64)
    tmpl_var = np.full(shape, t, dtype=np.float64)

    # Strictly asymmetric 15x15 kernel catches any flip/transpose/roll-sign error.
    asym_kernel = rng.normal(0.0, 0.02, size=(15, 15))
    asym_kernel[7, 7] += 0.6
    asym_kernel[4, 10] += 0.4
    res_asym = subtract_and_decorrelate(sci, sci_var, s, tmpl, tmpl_var, t, asym_kernel, flux_scale=1.02)
    diff_asym, var_asym, bg_asym = res_asym.diff_data, res_asym.diff_var, res_asym.diff_bg_var
    ref_asym, _, _, num_asym = _reference_decorrelation_fft2(sci, tmpl, s, t, 1.02 * asym_kernel)
    np.testing.assert_allclose(diff_asym, ref_asym, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(var_asym, num_asym, rtol=1e-12, atol=0.0)
    assert bg_asym == pytest.approx(num_asym, rel=1e-13)

    # Dirac delta kernels (both 5x5 and 1x1 edge case) reduce to exact subtraction with variance s + t.
    for k_size in (5, 1):
        delta = np.zeros((k_size, k_size), dtype=np.float64)
        delta[k_size // 2, k_size // 2] = 1.0
        res_id = subtract_and_decorrelate(sci, sci_var, s, tmpl, tmpl_var, t, delta)
        diff_id, var_id, bg_id = res_id.diff_data, res_id.diff_var, res_id.diff_bg_var
        np.testing.assert_allclose(diff_id, sci - tmpl, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(var_id, s + t, rtol=1e-13, atol=0.0)
        assert bg_id == pytest.approx(s + t, rel=1e-13)


@pytest.mark.parametrize(
    ("seeing_t", "seeing_s", "s", "t", "min_raw_abs_corr", "min_raw_psd_ratio"),
    [
        # Nominal LSST convolution (0.8" -> 1.2", t/s = 0.25): PSD tilted by ~25%, var lifted 100.55 -> 125.
        (0.8, 1.2, 100.0, 25.0, 0.0, 1.18),
        # Template-dominated convolution: strong positive lag-1 correlation (> 0.08) collapses to ~0.
        (0.8, 1.0, 25.0, 100.0, 0.08, 3.0),
        # Sharpening (0.8" -> 0.7", t/s = 0.25): strong negative lag-1 (<-0.30) & ~17x excess var collapse.
        (0.8, 0.7, 100.0, 25.0, 0.30, 5.0),
    ],
)
def test_decorrelation_white_noise_psd_flattening(
    seeing_t: float,
    seeing_s: float,
    s: float,
    t: float,
    min_raw_abs_corr: float,
    min_raw_psd_ratio: float,
) -> None:
    """White-noise ensemble recovers diff_bg_var, flat radial PSD, and zero lag-1 correlation."""
    rng = np.random.default_rng(505)
    ny, nx, n_real = 128, 128, 48
    b = _VALID_BORDER_PX
    kernel = fit_alard_lupton_kernel(_render_gaussian_psf(seeing_t), _render_gaussian_psf(seeing_s))
    sci_var = np.full((ny, nx), s, dtype=np.float64)
    tmpl_var = np.full((ny, nx), t, dtype=np.float64)

    raw_crops = np.empty((n_real, ny - 2 * b, nx - 2 * b), dtype=np.float64)
    dec_crops = np.empty_like(raw_crops)
    diff_bg_var = 0.0
    for r in range(n_real):
        sci = rng.normal(0.0, math.sqrt(s), size=(ny, nx))
        tmpl = rng.normal(0.0, math.sqrt(t), size=(ny, nx))
        raw_res = subtract_and_decorrelate(sci, sci_var, s, tmpl, tmpl_var, t, kernel, do_decorrelation=False)
        dec_res = subtract_and_decorrelate(sci, sci_var, s, tmpl, tmpl_var, t, kernel, do_decorrelation=True)
        raw_d = raw_res.diff_data
        dec_d, diff_bg_var = dec_res.diff_data, dec_res.diff_bg_var
        raw_crops[r] = raw_d[b : ny - b, b : nx - b]
        dec_crops[r] = dec_d[b : ny - b, b : nx - b]

    expected_bg = s + t * (float(np.sum(kernel)) ** 2)
    assert diff_bg_var == pytest.approx(expected_bg, rel=1e-12)

    assert float(np.var(raw_crops)) == pytest.approx(s + t * float(np.sum(kernel * kernel)), rel=0.03)
    emp_dec_var = float(np.var(dec_crops))
    assert emp_dec_var == pytest.approx(diff_bg_var, rel=0.03)

    raw_corr = _lag1_autocorr(raw_crops)
    dec_corr = _lag1_autocorr(dec_crops)
    if min_raw_abs_corr > 0.0:
        assert abs(raw_corr) >= min_raw_abs_corr
    assert abs(dec_corr) < 0.02

    assert _radial_psd_ratio(raw_crops) > min_raw_psd_ratio
    assert _radial_psd_ratio(dec_crops) < 1.15


@pytest.mark.parametrize(("seeing_t", "seeing_s"), [(0.8, 1.0), (1.0, 0.6), (1.2, 0.6)])
def test_decorrelation_large_canvas_boundary_leakage_oracle(seeing_t: float, seeing_s: float) -> None:
    """Interior valid region agrees with +64 px padded canvas to < 0.01 sigma_diff."""
    rng = np.random.default_rng(606)
    pad_extra = 64
    ny_s, nx_s = 121, 121
    ny_l, nx_l = ny_s + 2 * pad_extra, nx_s + 2 * pad_extra
    s, t = 100.0, 25.0

    sci_l = rng.normal(0.0, math.sqrt(s), size=(ny_l, nx_l))
    tmpl_l = rng.normal(0.0, math.sqrt(t), size=(ny_l, nx_l))
    sci_s = sci_l[pad_extra : pad_extra + ny_s, pad_extra : pad_extra + nx_s]
    tmpl_s = tmpl_l[pad_extra : pad_extra + ny_s, pad_extra : pad_extra + nx_s]

    kernel = fit_alard_lupton_kernel(_render_gaussian_psf(seeing_t), _render_gaussian_psf(seeing_s))
    res_s = subtract_and_decorrelate(
        sci_s,
        np.full((ny_s, nx_s), s, dtype=np.float64),
        s,
        tmpl_s,
        np.full((ny_s, nx_s), t, dtype=np.float64),
        t,
        kernel,
        do_decorrelation=True,
    )
    diff_s, diff_bg_var = res_s.diff_data, res_s.diff_bg_var
    res_l = subtract_and_decorrelate(
        sci_l,
        np.full((ny_l, nx_l), s, dtype=np.float64),
        s,
        tmpl_l,
        np.full((ny_l, nx_l), t, dtype=np.float64),
        t,
        kernel,
        do_decorrelation=True,
    )
    diff_l = res_l.diff_data

    b = _VALID_BORDER_PX
    crop_s = diff_s[b : ny_s - b, b : nx_s - b]
    crop_l = diff_l[pad_extra + b : pad_extra + ny_s - b, pad_extra + b : pad_extra + nx_s - b]
    max_leakage_sigma = float(np.max(np.abs(crop_s - crop_l))) / math.sqrt(diff_bg_var)
    assert max_leakage_sigma < 0.01


@pytest.mark.parametrize(
    ("seeing_t", "seeing_s", "loss_lo", "loss_hi"),
    [
        (0.8, 0.7, 0.01, 0.04),
        (1.0, 0.6, 0.10, 0.30),
    ],
)
def test_decorrelation_sharper_than_template_flux_loss(
    seeing_t: float, seeing_s: float, loss_lo: float, loss_hi: float
) -> None:
    """Sharper-than-template decorrelation reproduces Master Spec 10.3 PSF-flux loss while conserving sum."""
    ny, nx = 121, 121
    cy, cx = ny // 2, nx // 2
    true_flux = 1000.0
    s, t = 100.0, 10.0

    t_psf, s_psf = _render_gaussian_psf(seeing_t), _render_gaussian_psf(seeing_s)
    kernel = fit_alard_lupton_kernel(t_psf, s_psf)
    h = s_psf.shape[0] // 2
    sci = np.zeros((ny, nx), dtype=np.float64)
    sci[cy - h : cy + h + 1, cx - h : cx + h + 1] = true_flux * s_psf
    tmpl = np.zeros((ny, nx), dtype=np.float64)
    sci_var = np.full((ny, nx), s, dtype=np.float64)
    tmpl_var = np.full((ny, nx), t, dtype=np.float64)
    psf_norm2 = float(np.sum(s_psf * s_psf))

    def _psf_flux(img: np.ndarray) -> float:
        return float(np.sum(img[cy - h : cy + h + 1, cx - h : cx + h + 1] * s_psf)) / psf_norm2

    res_dec = subtract_and_decorrelate(sci, sci_var, s, tmpl, tmpl_var, t, kernel, do_decorrelation=True)
    diff_dec = res_dec.diff_data
    flux_dec = _psf_flux(diff_dec)
    frac_loss = 1.0 - flux_dec / true_flux
    assert loss_lo <= frac_loss <= loss_hi
    assert float(np.sum(diff_dec)) == pytest.approx(true_flux, rel=1e-3)

    # Zero template variance or disabled decorrelation preserves 100% PSF-weighted flux.
    res_t0 = subtract_and_decorrelate(
        sci, sci_var, s, tmpl, np.zeros_like(tmpl_var), 0.0, kernel, do_decorrelation=True
    )
    res_off = subtract_and_decorrelate(sci, sci_var, s, tmpl, tmpl_var, t, kernel, do_decorrelation=False)
    assert _psf_flux(res_t0.diff_data) == pytest.approx(true_flux, rel=1e-3)
    assert _psf_flux(res_off.diff_data) == pytest.approx(true_flux, rel=1e-3)


def test_subtract_result_matched_template_direct_oracle_and_bit_identity() -> None:
    """SubtractResult exposes exact matched_template planes without pinning FFT buffers or altering diff."""
    rng = np.random.default_rng(707)
    ny, nx = 53, 58
    sci = rng.normal(0.0, 10.0, size=(ny, nx))
    tmpl = rng.normal(0.0, 5.0, size=(ny, nx))
    sci_var = np.full((ny, nx), 85.0, dtype=np.float64)
    sci_var[24:29, 26:31] += 320.0

    asym_kernel = rng.normal(0.0, 0.02, size=(15, 15))
    asym_kernel[7, 7] += 0.6
    asym_kernel[4, 10] += 0.4

    # t == 0.0: matched_var is exact 0.0 and matched_data / diff_data match fftconvolve bit-identically.
    tmpl_var_zero = np.zeros((ny, nx), dtype=np.float64)
    for do_dec in (False, True):
        flux_scale = 1.005
        kappa_eff = asym_kernel * flux_scale
        res0 = subtract_and_decorrelate(
            sci,
            sci_var,
            85.0,
            tmpl,
            tmpl_var_zero,
            0.0,
            asym_kernel,
            flux_scale=flux_scale,
            do_decorrelation=do_dec,
        )
        assert isinstance(res0, SubtractResult)
        for arr in (res0.matched_data, res0.matched_var):
            assert arr.dtype == np.float64 and arr.flags.c_contiguous and not arr.flags.writeable
            assert arr.base is None
        expected_m0 = np.ascontiguousarray(fftconvolve(tmpl, kappa_eff, mode="same"), dtype=np.float64)
        np.testing.assert_array_equal(res0.matched_data, expected_m0)
        np.testing.assert_array_equal(res0.matched_var, np.zeros((ny, nx), dtype=np.float64))
        assert isinstance(res0.matched_bg_var, float) and res0.matched_bg_var == 0.0
        np.testing.assert_array_equal(res0.diff_data, sci - res0.matched_data)

    # t > 0.0: spatially varying tmpl_var + asymmetric kernel, both decorrelation branches.
    s, t, flux_scale = 85.0, 22.5, 1.015
    tmpl_var = np.zeros((ny, nx), dtype=np.float64)
    tmpl_var[14:39, 16:43] = t
    tmpl_var[26, 29] += 600.0
    kappa_eff = asym_kernel * flux_scale
    k_sq = kappa_eff * kappa_eff
    expected_matched = fftconvolve(tmpl, kappa_eff, mode="same")
    expected_mvar = np.maximum(0.0, fftconvolve(tmpl_var, k_sq, mode="same"))
    expected_mbg = t * float(np.sum(k_sq))

    # Exact PR 13 FFT expressions for bit-identity verification.
    nky, nkx = kappa_eff.shape
    fy = 2 * int(next_fast_len((ny + nky) // 2, real=True))
    fx = 2 * int(next_fast_len((nx + nkx) // 2, real=True))
    k_pad = np.zeros((fy, fx), dtype=np.float64)
    k_pad[:nky, :nkx] = kappa_eff
    k_pad = np.roll(k_pad, (-(nky // 2), -(nkx // 2)), axis=(0, 1))
    k_fft = rfft2(k_pad)
    k_abs2 = k_fft.real * k_fft.real + k_fft.imag * k_fft.imag
    k_eff = float(np.sum(kappa_eff))
    num = s + t * (k_eff * k_eff)
    phi2 = num / (s + t * k_abs2)
    phi = np.sqrt(phi2)
    buf = np.zeros((fy, fx), dtype=np.float64)
    buf[:ny, :nx] = tmpl
    raw_diff = sci - irfft2(rfft2(buf) * k_fft, s=(fy, fx))[:ny, :nx]
    buf[:ny, :nx] = raw_diff
    pr13_dec_data = np.ascontiguousarray(irfft2(rfft2(buf) * phi, s=(fy, fx))[:ny, :nx], dtype=np.float64)
    mult = np.full(fx // 2 + 1, 2.0, dtype=np.float64)
    mult[0] = 1.0
    mult[-1] = 1.0
    norm = float(fy * fx)
    w_s = float(np.dot(np.sum(phi2, axis=0), mult)) / norm
    w_t = float(np.dot(np.sum(phi2 * k_abs2, axis=0), mult)) / norm
    pr13_dec_var = np.ascontiguousarray(w_s * sci_var + w_t * tmpl_var, dtype=np.float64)

    for do_dec in (False, True):
        res = subtract_and_decorrelate(
            sci,
            sci_var,
            s,
            tmpl,
            tmpl_var,
            t,
            asym_kernel,
            flux_scale=flux_scale,
            do_decorrelation=do_dec,
        )
        assert isinstance(res, SubtractResult)
        for arr in (res.matched_data, res.matched_var):
            assert arr.dtype == np.float64 and arr.flags.c_contiguous and not arr.flags.writeable
            assert arr.base is None
        np.testing.assert_allclose(res.matched_data, expected_matched, rtol=0.0, atol=1e-11)
        np.testing.assert_allclose(res.matched_var, expected_mvar, rtol=1e-13, atol=1e-13)
        assert isinstance(res.matched_bg_var, float)
        assert res.matched_bg_var == pytest.approx(expected_mbg, rel=1e-13)

        if not do_dec:
            exp_d = np.ascontiguousarray(sci - expected_matched, dtype=np.float64)
            exp_v = np.ascontiguousarray(sci_var + expected_mvar, dtype=np.float64)
            exp_bg = float(s + expected_mbg)
        else:
            exp_d, exp_v, exp_bg = pr13_dec_data, pr13_dec_var, float(num)
        np.testing.assert_array_equal(res.diff_data, exp_d)
        np.testing.assert_array_equal(res.diff_var, exp_v)
        assert res.diff_bg_var == exp_bg
