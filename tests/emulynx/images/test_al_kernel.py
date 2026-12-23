"""Tests for Alard-Lupton 27-basis dynamic sizing, renormalization, and SVD kernel fitting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from scipy.signal import fftconvolve

from emulynx import GaussianPSFModel
from emulynx.images._diffim import (
    _convolve_basis_batched,
    build_alard_lupton_basis,
    fit_alard_lupton_kernel,
    select_alard_lupton_basis_params,
)
from emulynx.images._moments import measure_adaptive_moments
from emulynx.images.psf import render_native_psf_stamp

from .conftest import DipolePSFModel, EllipticalPSFModel


def _make_psf_obstable(
    *, seeing: float = 0.8, rotation_deg: float = 0.0, pixel_scale: float = 0.2
) -> ObsTable:
    """Build a single-visit ObsTable with seeing, rotation, and pixel scale."""
    table = pd.DataFrame(
        {
            "ra": [180.0],
            "dec": [0.0],
            "time": [60000.0],
            "filter": ["r"],
            "seeing": [seeing],
            "rotation": [rotation_deg],
        }
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="al_kernel_test_survey")


def _render_gaussian_psf(seeing_arcsec: float, *, pixel_scale: float = 0.2) -> np.ndarray:
    """Render a native pixel-convolved circular Gaussian PSF stamp for ``seeing_arcsec``."""
    return render_native_psf_stamp(
        GaussianPSFModel(_make_psf_obstable(seeing=seeing_arcsec, pixel_scale=pixel_scale)),
        0,
        pixel_scale,
    )


def _center_pad(arr: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Zero-pad a 2D array centered on shape ``(ny, nx)``."""
    out = np.zeros((ny, nx), dtype=np.float64)
    j0, i0 = (ny - arr.shape[0]) // 2, (nx - arr.shape[1]) // 2
    out[j0 : j0 + arr.shape[0], i0 : i0 + arr.shape[1]] = arr
    return out


def _peak_fit_residual(template_psf: np.ndarray, science_psf: np.ndarray, kernel: np.ndarray) -> float:
    """Compute ``max(|conv(T, K) - S|) / max(|S|)`` on the full centered comparison grid."""
    conv_full = fftconvolve(template_psf, kernel, mode="full")
    ny = max(conv_full.shape[0], science_psf.shape[0])
    nx = max(conv_full.shape[1], science_psf.shape[1])
    ny += 0 if ny % 2 else 1
    nx += 0 if nx % 2 else 1
    diff = _center_pad(conv_full, ny, nx) - _center_pad(science_psf, ny, nx)
    return float(np.max(np.abs(diff)) / np.max(np.abs(science_psf)))


def test_select_alard_lupton_basis_params_lsst_exact() -> None:
    """Match LSST generateAlardLuptonBasisList and _calculateBasisSigmas verbatim."""
    # Equal width keeps sig_gauss and still applies odd/clamped kernel sizing.
    assert select_alard_lupton_basis_params(1.7, 1.7) == ((0.7, 1.5, 3.0), 21)
    assert select_alard_lupton_basis_params(1.7, 1.7, sig_gauss=(0.7, 1.5, 4.0)) == ((0.7, 1.5, 4.0), 25)

    # Normal convolution: sigma_k = sqrt(3.0^2 - 1.7^2), sig0 = max(0.7, sigma_k / 2), k = 29.
    sigma_k = math.sqrt(3.0**2 - 1.7**2)
    sig0_conv = max(0.7, sigma_k / 2.0)
    sigmas_conv, k_conv = select_alard_lupton_basis_params(1.7, 3.0)
    assert sigmas_conv == pytest.approx((sig0_conv, 2.0 * sig0_conv, 4.0 * sig0_conv), rel=1e-12)
    assert k_conv == 29

    # Small convolution floors sig0 at min_sig = 0.7; wide convolution clamps kernel_size == 35.
    sigmas_small, k_small = select_alard_lupton_basis_params(1.7, 1.8)
    assert sigmas_small == pytest.approx((0.7, 1.4, 2.8), rel=1e-12) and k_small == 21
    sigmas_wide, k_wide = select_alard_lupton_basis_params(1.5, 4.5)
    sig0_wide = math.sqrt(4.5**2 - 1.5**2) / 2.0
    assert sigmas_wide == pytest.approx((sig0_wide, 2.0 * sig0_wide, 4.0 * sig0_wide), rel=1e-12)
    assert k_wide == 35

    # Deconvolution uses min_sig_deconv = 0.4 (both active and floored regimes).
    sigmas_dec, k_dec = select_alard_lupton_basis_params(2.5, 1.5)
    assert sigmas_dec == pytest.approx((1.0, 2.0, 4.0), rel=1e-12) and k_dec == 25
    sigmas_dec_lo, k_dec_lo = select_alard_lupton_basis_params(1.7, 1.6)
    assert sigmas_dec_lo == pytest.approx((0.4, 0.8, 1.6), rel=1e-12) and k_dec_lo == 21

    # N_g == 1 returns (sigma_K,) without beta division; N_g == 2 divides by beta.
    sig_ng1, k_ng1 = select_alard_lupton_basis_params(1.7, 3.0, deg_gauss=(4,), sig_gauss=(1.5,))
    assert sig_ng1 == pytest.approx((sigma_k,), rel=1e-12) and k_ng1 == 21
    sig_ng1_fl, _ = select_alard_lupton_basis_params(1.7, 1.69, deg_gauss=(4,), sig_gauss=(1.5,))
    assert sig_ng1_fl == pytest.approx((0.4,), rel=1e-12)
    sig_ng2, k_ng2 = select_alard_lupton_basis_params(1.7, 3.0, deg_gauss=(4, 2), sig_gauss=(0.7, 1.5))
    assert sig_ng2 == pytest.approx((sig0_conv, 2.0 * sig0_conv), rel=1e-12) and k_ng2 == 21


@pytest.mark.parametrize(
    ("kernel_size", "basis_sigmas", "deg_gauss", "expected_count"),
    [
        (21, (0.7, 1.5, 3.0), (4, 2, 2), 27),
        (35, (1.2, 2.4, 4.8), (4, 2, 2), 27),
        (35, (0.4, 0.8, 1.6), (4, 2, 2), 27),
        (21, (1.5,), (2,), 6),
        (25, (0.8, 1.6), (3, 1), 13),
    ],
)
def test_build_alard_lupton_basis_renormalization_and_count(
    kernel_size: int, basis_sigmas: tuple[float, ...], deg_gauss: tuple[int, ...], expected_count: int
) -> None:
    """Verify basis count, read-only layout, basis 0 unit sum, and zero-sum unit-L2 modes."""
    basis = build_alard_lupton_basis(kernel_size, basis_sigmas, deg_gauss)
    assert basis.shape == (expected_count, kernel_size, kernel_size)
    assert basis.dtype == np.float64 and basis.flags.c_contiguous and not basis.flags.writeable
    assert bool(np.all(np.isfinite(basis)))

    h = kernel_size // 2
    assert float(np.sum(basis[0])) == pytest.approx(1.0, abs=1e-12)
    assert float(np.min(basis[0])) >= 0.0 and float(basis[0, h, h]) > 0.0
    assert np.unravel_index(int(np.argmax(basis[0])), basis[0].shape) == (h, h)

    for m in range(1, expected_count):
        assert abs(float(np.sum(basis[m]))) < 1e-12
        assert float(np.linalg.norm(basis[m])) == pytest.approx(1.0, abs=1e-12)

    # First-order odd monomials stay strictly antisymmetric (not contaminated by basis 0).
    if deg_gauss[0] >= 1:
        np.testing.assert_allclose(basis[1], -basis[1, ::-1, :], atol=1e-14)
        np.testing.assert_allclose(basis[2], -basis[2, :, ::-1], atol=1e-14)

    np.testing.assert_allclose(build_alard_lupton_basis(1, (1.0,), (0,)), np.ones((1, 1, 1)), atol=1e-15)


@pytest.mark.parametrize(
    ("t_shape", "k_size", "n_s"), [((25, 25), 35, 33), ((21, 21), 21, 21), ((23, 27), 25, 29)]
)
def test_convolve_basis_batched_matches_scipy_fftconvolve(
    t_shape: tuple[int, int], k_size: int, n_s: int
) -> None:
    """Verify batched FFT linear convolution matches scipy.signal.fftconvolve to 1e-13."""
    rng = np.random.default_rng(12345)
    t_arr = rng.normal(size=t_shape)
    basis = rng.normal(size=(9, k_size, k_size))
    fit_size = max(max(t_shape) + k_size - 1, n_s)
    fit_size += 0 if fit_size % 2 else 1

    conv_all = _convolve_basis_batched(t_arr, basis, fit_size)
    assert conv_all.shape == (9, fit_size, fit_size)
    t_pad = _center_pad(t_arr, fit_size, fit_size)
    for m in range(basis.shape[0]):
        np.testing.assert_allclose(
            conv_all[m], fftconvolve(t_pad, basis[m], mode="same"), atol=1e-13, rtol=0.0
        )
        ref_full = _center_pad(fftconvolve(t_arr, basis[m], mode="full"), fit_size, fit_size)
        np.testing.assert_allclose(conv_all[m], ref_full, atol=1e-13, rtol=0.0)


@pytest.mark.parametrize(("seeing_t", "seeing_s"), [(0.8, 0.8), (0.8, 1.0), (0.8, 1.5)])
def test_fit_alard_lupton_kernel_convolution_oracles(seeing_t: float, seeing_s: float) -> None:
    """Normal convolution matches science PSF to <0.05% peak residual with well-conditioned kernel."""
    t_psf, s_psf = _render_gaussian_psf(seeing_t), _render_gaussian_psf(seeing_s)
    kernel = fit_alard_lupton_kernel(t_psf, s_psf)
    assert kernel.ndim == 2 and kernel.shape[0] == kernel.shape[1] and kernel.shape[0] % 2 == 1
    assert 21 <= kernel.shape[0] <= 35
    assert kernel.dtype == np.float64 and kernel.flags.c_contiguous and not kernel.flags.writeable
    assert bool(np.all(np.isfinite(kernel)))
    assert abs(float(np.sum(kernel)) - 1.0) < 1e-3
    assert _peak_fit_residual(t_psf, s_psf, kernel) < 5e-4
    assert float(np.linalg.norm(kernel)) < 1.5


@pytest.mark.parametrize(("seeing_t", "seeing_s"), [(0.8, 0.7), (1.0, 0.6)])
def test_fit_alard_lupton_kernel_sharpening_oracles(seeing_t: float, seeing_s: float) -> None:
    """Realistic sharpening stays finite with sum in [0.95, 1.05] and peak residual < 5%."""
    t_psf, s_psf = _render_gaussian_psf(seeing_t), _render_gaussian_psf(seeing_s)
    kernel = fit_alard_lupton_kernel(t_psf, s_psf)
    assert kernel.dtype == np.float64 and not kernel.flags.writeable and bool(np.all(np.isfinite(kernel)))
    assert 0.95 <= float(np.sum(kernel)) <= 1.05
    assert _peak_fit_residual(t_psf, s_psf, kernel) < 0.05


def test_fit_alard_lupton_kernel_compact_dipole_and_mismatched_sizes() -> None:
    """Compact 25x25 dipole stamps with negative wings and mismatched sizes stay stable at k=35."""
    pixel_scale = 0.2
    obs = _make_psf_obstable(rotation_deg=25.0, pixel_scale=pixel_scale)
    t_stamp = render_native_psf_stamp(
        DipolePSFModel(obs, sigma_arcsec=0.30, lobe_offset_arcsec=0.35, fixed_half_width=12), 0, pixel_scale
    )
    s_stamp = render_native_psf_stamp(
        DipolePSFModel(
            obs,
            sigma_arcsec=0.80,
            lobe_offset_arcsec=0.45,
            lobe_amp=0.20,
            neg_ring_amp=0.03,
            fixed_half_width=16,
        ),
        0,
        pixel_scale,
    )
    assert t_stamp.shape == (25, 25) and s_stamp.shape == (33, 33)
    assert float(t_stamp.min()) < 0.0 and float(s_stamp.min()) < 0.0

    kernel = fit_alard_lupton_kernel(t_stamp, s_stamp)
    assert kernel.shape == (35, 35) and not kernel.flags.writeable and bool(np.all(np.isfinite(kernel)))
    assert abs(float(np.sum(kernel)) - 1.0) < 2e-2
    assert _peak_fit_residual(t_stamp, s_stamp, kernel) < 1e-2

    # Signed negative wings are preserved (unclipped differs from clipped template).
    t_clipped = np.maximum(t_stamp, 0.0)
    t_clipped /= float(np.sum(t_clipped))
    kernel_clipped = fit_alard_lupton_kernel(t_clipped, s_stamp)
    assert float(np.max(np.abs(kernel - kernel_clipped))) / float(np.max(np.abs(kernel))) > 1e-2

    # Noisy compact 25x25 empirical stamps forced to kernel_size=35 stay strongly overdetermined.
    rng = np.random.default_rng(7)
    s_compact = render_native_psf_stamp(
        DipolePSFModel(obs, sigma_arcsec=0.42, lobe_offset_arcsec=0.35, fixed_half_width=12), 0, pixel_scale
    )
    t_noisy = t_stamp + rng.normal(0.0, 2e-4, size=t_stamp.shape)
    t_noisy /= float(np.sum(t_noisy))
    s_noisy = s_compact + rng.normal(0.0, 2e-4, size=s_compact.shape)
    s_noisy /= float(np.sum(s_noisy))

    kernel_noisy = fit_alard_lupton_kernel(t_noisy, s_noisy, kernel_size_min=35, kernel_size_max=35)
    assert kernel_noisy.shape == (35, 35) and bool(np.all(np.isfinite(kernel_noisy)))
    assert 0.95 <= float(np.sum(kernel_noisy)) <= 1.05
    assert _peak_fit_residual(t_noisy, s_noisy, kernel_noisy) < 2e-2


def test_fit_alard_lupton_kernel_anisotropic_elliptical() -> None:
    """Recover rotated anisotropic kernel matching north-up template to 30-deg elliptical PSF."""
    pixel_scale = 0.2
    t_stamp = render_native_psf_stamp(
        EllipticalPSFModel(
            _make_psf_obstable(rotation_deg=0.0, pixel_scale=pixel_scale),
            sigma_x_arcsec=0.30,
            sigma_y_arcsec=0.33,
            fixed_half_width=14,
        ),
        0,
        pixel_scale,
    )
    s_stamp = render_native_psf_stamp(
        EllipticalPSFModel(
            _make_psf_obstable(rotation_deg=30.0, pixel_scale=pixel_scale),
            sigma_x_arcsec=0.42,
            sigma_y_arcsec=0.48,
            fixed_half_width=16,
        ),
        0,
        pixel_scale,
    )
    kernel = fit_alard_lupton_kernel(t_stamp, s_stamp)
    assert bool(np.all(np.isfinite(kernel)))
    assert abs(float(np.sum(kernel)) - 1.0) < 1e-3
    assert _peak_fit_residual(t_stamp, s_stamp, kernel) < 1e-3

    _, _, _, _, k_xy = measure_adaptive_moments(kernel)
    _, _, _, _, s_xy = measure_adaptive_moments(s_stamp)
    assert k_xy * s_xy > 0.0 and abs(k_xy) > 0.3


def test_alard_lupton_validation_errors() -> None:
    """Reject invalid sigmas, basis configs, even kernel sizes, duplicates, and bad PSF stamps."""
    for kwargs in [
        {"sigma_t": 0.0, "sigma_s": 1.5},
        {"sigma_t": 1.5, "sigma_s": float("nan")},
        {"sigma_t": True, "sigma_s": 1.5},
        {"sigma_t": 1.5, "sigma_s": 2.0, "deg_gauss": (), "sig_gauss": ()},
        {"sigma_t": 1.5, "sigma_s": 2.0, "deg_gauss": (4, 2), "sig_gauss": (0.7,)},
        {"sigma_t": 1.5, "sigma_s": 2.0, "gauss_beta": 1.0},
        {"sigma_t": 1.5, "sigma_s": 2.0, "kernel_size_min": 20},
        {"sigma_t": 1.5, "sigma_s": 2.0, "kernel_size_min": 25, "kernel_size_max": 21},
    ]:
        with pytest.raises(ValueError):
            select_alard_lupton_basis_params(**kwargs)  # type: ignore[arg-type]

    for args in [(20, (0.7, 1.5), (4, 2)), (21, (1.0, 1.0), (2, 2)), (1, (1.0,), (1,))]:
        with pytest.raises(ValueError):
            build_alard_lupton_basis(*args)

    valid = _render_gaussian_psf(0.8)
    for bad in [
        np.ones(9, dtype=np.float64),
        np.array([[1.0, np.nan], [0.0, 0.0]], dtype=np.float64),
        np.empty((0, 5), dtype=np.float64),
    ]:
        with pytest.raises(ValueError):
            fit_alard_lupton_kernel(bad, valid)
        with pytest.raises(ValueError):
            fit_alard_lupton_kernel(valid, bad)
