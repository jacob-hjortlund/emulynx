"""Alard-Lupton dynamic 27-basis PSF matching kernel engine and padded SVD fitter."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft2, next_fast_len, rfft2

from ._moments import measure_psf_trace_sigma

__all__ = [
    "build_alard_lupton_basis",
    "fit_alard_lupton_kernel",
    "select_alard_lupton_basis_params",
]

_FLOAT32_EPS: float = float(np.finfo(np.float32).eps)
_SVD_RCOND: float = 1e-12


def _calculate_basis_sigmas(
    hi_sigma: float, lo_sigma: float, min_sig: float, gauss_beta: float, n_gauss: int
) -> tuple[float, ...]:
    """Compute geometric Alard-Lupton basis sigmas matching LSST ``_calculateBasisSigmas``."""
    sigma_k = max(min_sig, math.sqrt(hi_sigma * hi_sigma - lo_sigma * lo_sigma))
    sigmas = [max(min_sig, sigma_k / gauss_beta)] if n_gauss > 1 else [sigma_k]
    for _ in range(1, n_gauss):
        sigmas.append(sigmas[-1] * gauss_beta)
    return tuple(sigmas)


def _convolve_basis_batched(
    template_psf: NDArray[np.float64], basis: NDArray[np.float64], fit_size: int
) -> NDArray[np.float64]:
    """Convolve centered odd ``template_psf`` with all basis kernels via one alias-free batched FFT."""
    n_basis, kernel_size, _ = basis.shape
    h = kernel_size // 2
    # fit_size >= n_t + kernel_size - 1 ensures j0, i0 >= h, keeping linear support inside [0, fit_size).
    fft_n = int(next_fast_len(fit_size, real=True))

    t_in = np.zeros((fft_n, fft_n), dtype=np.float64)
    nt_y, nt_x = template_psf.shape
    j0, i0 = (fit_size - nt_y) // 2, (fit_size - nt_x) // 2
    t_in[j0 : j0 + nt_y, i0 : i0 + nt_x] = template_psf

    b_in = np.zeros((n_basis, fft_n, fft_n), dtype=np.float64)
    b_in[:, : h + 1, : h + 1] = basis[:, h:, h:]
    b_in[:, : h + 1, -h:] = basis[:, h:, :h]
    b_in[:, -h:, : h + 1] = basis[:, :h, h:]
    b_in[:, -h:, -h:] = basis[:, :h, :h]

    prod = rfft2(b_in, axes=(-2, -1))
    prod *= rfft2(t_in)[None, :, :]
    conv = irfft2(prod, s=(fft_n, fft_n), axes=(-2, -1))[:, :fit_size, :fit_size]
    return np.asarray(conv, dtype=np.float64)


def select_alard_lupton_basis_params(
    sigma_t: float,
    sigma_s: float,
    *,
    deg_gauss: tuple[int, ...] = (4, 2, 2),
    sig_gauss: tuple[float, ...] = (0.7, 1.5, 3.0),
    gauss_beta: float = 2.0,
    min_sig: float = 0.7,
    min_sig_deconv: float = 0.4,
    fwhm_scaling: float = 6.0,
    kernel_size_min: int = 21,
    kernel_size_max: int = 35,
) -> tuple[tuple[float, ...], int]:
    """Select dynamic Alard-Lupton Gaussian sigmas and odd kernel width matching LSST ``ip_diffim``.

    Follows LSST ``generateAlardLuptonBasisList`` and ``_calculateBasisSigmas``: equal
    widths keep ``sig_gauss``; convolution (``sigma_s > sigma_t``) and deconvolution
    (``sigma_s < sigma_t``) compute ``sigma_k = max(min_sig_eff, sqrt(|sigma_s^2 - sigma_t^2|))``
    and geometric widths scaled by ``gauss_beta``; kernel width is
    ``odd(int(fwhm_scaling * basis_sigmas[-1]))`` clamped to ``[kernel_size_min, kernel_size_max]``.

    Callers are responsible for passing validated configuration parameters (strictly
    positive finite sigmas, matching non-empty ``deg_gauss`` / ``sig_gauss``,
    ``gauss_beta > 1`` when ``len(deg_gauss) > 1``, and odd
    ``kernel_size_max >= kernel_size_min >= 3``).

    Parameters
    ----------
    sigma_t : float
        Template PSF trace-radius sigma [px] (> 0, finite).
    sigma_s : float
        Science PSF trace-radius sigma [px] (> 0, finite).
    deg_gauss : tuple of int, default (4, 2, 2)
        Polynomial modification degree per Gaussian basis component.
    sig_gauss : tuple of float, default (0.7, 1.5, 3.0)
        Fallback strictly positive Gaussian sigmas [px] when ``sigma_s == sigma_t``.
    gauss_beta : float, default 2.0
        Geometric ratio between consecutive dynamic sigmas (> 1 for ``len > 1``).
    min_sig : float, default 0.7
        Minimum Gaussian sigma [px] for normal convolution (``sigma_s > sigma_t``).
    min_sig_deconv : float, default 0.4
        Minimum Gaussian sigma [px] for deconvolution (``sigma_s < sigma_t``).
    fwhm_scaling : float, default 6.0
        Multiplier on the widest basis sigma determining odd kernel width.
    kernel_size_min : int, default 21
        Minimum odd kernel stamp width [px] (>= 3).
    kernel_size_max : int, default 35
        Maximum odd kernel stamp width [px] (>= ``kernel_size_min``).

    Returns
    -------
    tuple[tuple[float, ...], int]
        ``(basis_sigmas, kernel_size)`` with Gaussian sigmas [px] and odd kernel width [px].
    """
    n_gauss = len(deg_gauss)
    if sigma_s == sigma_t:
        basis_sigmas = sig_gauss
    elif sigma_s > sigma_t:
        basis_sigmas = _calculate_basis_sigmas(sigma_s, sigma_t, min_sig, gauss_beta, n_gauss)
    else:
        basis_sigmas = _calculate_basis_sigmas(sigma_t, sigma_s, min_sig_deconv, gauss_beta, n_gauss)

    raw_size = int(fwhm_scaling * basis_sigmas[-1])
    raw_size += 0 if raw_size % 2 else 1
    return basis_sigmas, min(kernel_size_max, max(raw_size, kernel_size_min))


def build_alard_lupton_basis(
    kernel_size: int,
    basis_sigmas: tuple[float, ...],
    deg_gauss: tuple[int, ...],
) -> NDArray[np.float64]:
    """Build the renormalized Alard-Lupton Gaussian-polynomial basis cube.

    Evaluates Gaussians modulated by monomials ``uy**(order - p) * ux**p`` on ``[-1, 1]``
    and spans the identical subspace as LSST ``renormalizeKernelList``: basis 0 has unit
    sum, every subsequent mode ``m >= 1`` whose sum exceeds the scale-invariant threshold
    ``float32.eps * ||raw||_2`` is zero-sum orthogonalized against basis 0 (matching LSST
    on all default-reachable ``(sigma, kernel_size)`` while preserving strict zero-sum on
    extreme narrow-sigma/wide-kernel pairs), and every ``m >= 1`` is scaled to unit L2 norm.

    Callers supply odd ``kernel_size >= 3`` and matching non-empty tuples of strictly
    positive distinct ``basis_sigmas`` and non-negative ``deg_gauss``.

    Parameters
    ----------
    kernel_size : int
        Odd square kernel stamp width [px] (>= 3).
    basis_sigmas : tuple of float
        Strictly positive finite distinct Gaussian sigmas [px], one per component.
    deg_gauss : tuple of int
        Non-negative polynomial degree per Gaussian component.

    Returns
    -------
    numpy.ndarray of float64
        Read-only C-contiguous array of shape ``(n_basis, kernel_size, kernel_size)``.
    """
    n_basis = sum((d + 1) * (d + 2) // 2 for d in deg_gauss)

    h = kernel_size // 2
    u = np.arange(-h, h + 1, dtype=np.float64)
    ux = u / h
    ux_pows = [ux**p for p in range(max(deg_gauss) + 1)]

    basis = np.empty((n_basis, kernel_size, kernel_size), dtype=np.float64)
    idx = 0
    for sig, deg in zip(basis_sigmas, deg_gauss, strict=True):
        g = np.exp(-0.5 * (u / sig) ** 2)
        g_pows = [g * ux_pows[p] for p in range(deg + 1)]
        for order in range(deg + 1):
            for p in range(order + 1):
                raw = np.outer(g_pows[order - p], g_pows[p])
                if idx == 0:
                    basis[0] = raw / float(np.sum(raw))
                else:
                    raw_norm = float(np.linalg.norm(raw))
                    s = float(np.sum(raw))
                    # Scale-invariant relative threshold preserves strict zero-sum across all (sigma, k)
                    # while matching LSST BasisLists.cc on all default-reachable configurations.
                    term = (raw / s - basis[0]) if abs(s) > _FLOAT32_EPS * raw_norm else raw
                    basis[idx] = term / float(np.linalg.norm(term))
                idx += 1

    basis.flags.writeable = False
    return basis


def fit_alard_lupton_kernel(
    template_psf_kernel: NDArray[np.float64],
    science_psf_kernel: NDArray[np.float64],
    *,
    deg_gauss: tuple[int, ...] = (4, 2, 2),
    sig_gauss: tuple[float, ...] = (0.7, 1.5, 3.0),
    gauss_beta: float = 2.0,
    min_sig: float = 0.7,
    min_sig_deconv: float = 0.4,
    fwhm_scaling: float = 6.0,
    kernel_size_min: int = 21,
    kernel_size_max: int = 35,
) -> NDArray[np.float64]:
    """Fit a spatially constant Alard-Lupton PSF-matching kernel via padded SVD least squares.

    Measures trace sigmas via :func:`~emulynx.images._moments.measure_psf_trace_sigma`
    (preserving signed negative PSF wings unclipped), convolves all dynamic basis kernels
    with odd-sized ``template_psf_kernel`` on odd ``fit_size = max(n_t + kernel_size - 1, n_s)``
    in one alias-free batched FFT, and solves ``min ||T * K - S||_2`` with
    ``np.linalg.lstsq(rcond=1e-12)`` leaving the kernel sum free to match LSST
    ``PsfMatchConfigAL``.

    Callers supply odd-sized 2D PSF kernels and validated Alard-Lupton hyperparameters
    (odd ``kernel_size_max >= kernel_size_min >= 3``, strictly positive sigmas).

    Parameters
    ----------
    template_psf_kernel : numpy.ndarray of float64
        Non-empty finite odd-sized 2D template PSF kernel (aligned to the science frame).
    science_psf_kernel : numpy.ndarray of float64
        Non-empty finite odd-sized 2D science PSF kernel.
    deg_gauss : tuple of int, default (4, 2, 2)
        Polynomial modification degree per Gaussian basis component.
    sig_gauss : tuple of float, default (0.7, 1.5, 3.0)
        Fallback strictly positive Gaussian sigmas [px] when template and science widths match.
    gauss_beta : float, default 2.0
        Geometric ratio between consecutive dynamic basis sigmas.
    min_sig : float, default 0.7
        Minimum Gaussian sigma [px] for normal convolution.
    min_sig_deconv : float, default 0.4
        Minimum Gaussian sigma [px] for deconvolution.
    fwhm_scaling : float, default 6.0
        Multiplier on the widest basis sigma determining odd kernel width.
    kernel_size_min : int, default 21
        Minimum odd kernel stamp width [px] (>= 3).
    kernel_size_max : int, default 35
        Maximum odd kernel stamp width [px] (>= ``kernel_size_min``).

    Returns
    -------
    numpy.ndarray of float64
        Read-only C-contiguous fitted matching kernel of shape ``(kernel_size, kernel_size)``.

    Raises
    ------
    ValueError
        If either PSF kernel is not a non-empty finite 2D array.
    """
    t_arr = np.asarray(template_psf_kernel, dtype=np.float64)
    s_arr = np.asarray(science_psf_kernel, dtype=np.float64)

    basis_sigmas, kernel_size = select_alard_lupton_basis_params(
        measure_psf_trace_sigma(t_arr),
        measure_psf_trace_sigma(s_arr),
        deg_gauss=deg_gauss,
        sig_gauss=sig_gauss,
        gauss_beta=gauss_beta,
        min_sig=min_sig,
        min_sig_deconv=min_sig_deconv,
        fwhm_scaling=fwhm_scaling,
        kernel_size_min=kernel_size_min,
        kernel_size_max=kernel_size_max,
    )
    basis = build_alard_lupton_basis(kernel_size, basis_sigmas, deg_gauss)

    fit_size = max(max(t_arr.shape) + kernel_size - 1, max(s_arr.shape))
    conv_all = _convolve_basis_batched(t_arr, basis, fit_size)
    s_pad = np.zeros((fit_size, fit_size), dtype=np.float64)
    ns_y, ns_x = s_arr.shape
    sj0, si0 = (fit_size - ns_y) // 2, (fit_size - ns_x) // 2
    s_pad[sj0 : sj0 + ns_y, si0 : si0 + ns_x] = s_arr

    coeffs, _, _, _ = np.linalg.lstsq(conv_all.reshape(basis.shape[0], -1).T, s_pad.ravel(), rcond=_SVD_RCOND)
    kernel = np.ascontiguousarray(np.tensordot(coeffs, basis, axes=(0, 0)), dtype=np.float64)
    kernel.flags.writeable = False
    return kernel
