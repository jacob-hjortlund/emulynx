"""Alard-Lupton PSF matching kernel engine, padded SVD fitter, and Fourier noise decorrelation."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.signal import fftconvolve

from ._moments import measure_psf_trace_sigma

__all__ = [
    "SubtractResult",
    "build_alard_lupton_basis",
    "fit_alard_lupton_kernel",
    "select_alard_lupton_basis_params",
    "subtract_and_decorrelate",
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


def _pad_center_origin(kernel: NDArray[np.float64], fy: int, fx: int) -> NDArray[np.float64]:
    """Place kernel center ``(nky // 2, nkx // 2)`` at ``(0, 0)`` in ``(..., fy, fx)``."""
    nky, nkx = kernel.shape[-2], kernel.shape[-1]
    hy, hx = nky // 2, nkx // 2
    sy, sx = nky - hy, nkx - hx
    padded = np.zeros((*kernel.shape[:-2], fy, fx), dtype=np.float64)
    padded[..., :sy, :sx] = kernel[..., hy:, hx:]
    padded[..., :sy, fx - hx :] = kernel[..., hy:, :hx]
    padded[..., fy - hy :, :sx] = kernel[..., :hy, hx:]
    padded[..., fy - hy :, fx - hx :] = kernel[..., :hy, :hx]
    return padded


def _convolve_basis_batched(
    template_psf: NDArray[np.float64], basis: NDArray[np.float64], fit_size: int
) -> NDArray[np.float64]:
    """Convolve centered odd ``template_psf`` with all basis kernels via one alias-free batched FFT."""
    # fit_size >= n_t + kernel_size - 1 ensures j0, i0 >= h, keeping linear support inside [0, fit_size).
    fft_n = int(next_fast_len(fit_size, real=True))

    t_in = np.zeros((fft_n, fft_n), dtype=np.float64)
    nt_y, nt_x = template_psf.shape
    j0, i0 = (fit_size - nt_y) // 2, (fit_size - nt_x) // 2
    t_in[j0 : j0 + nt_y, i0 : i0 + nt_x] = template_psf

    b_in = _pad_center_origin(basis, fft_n, fft_n)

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


class SubtractResult(NamedTuple):
    """Difference-image and PSF-matched template outputs from :func:`subtract_and_decorrelate`.

    Attributes
    ----------
    diff_data : numpy.ndarray of float64
        Read-only C-contiguous difference image ``(ny, nx)`` [nJy / pixel].
    diff_var : numpy.ndarray of float64
        Read-only C-contiguous difference variance plane ``(ny, nx)`` [(nJy / pixel)^2].
    diff_bg_var : float
        Analytical difference-image background variance [(nJy / pixel)^2].
    matched_data : numpy.ndarray of float64
        Read-only C-contiguous PSF-matched template image ``(ny, nx)`` [nJy / pixel],
        owning its own buffer without pinning any padded FFT workspace.
    matched_var : numpy.ndarray of float64
        Read-only C-contiguous PSF-matched template variance plane ``(ny, nx)``
        [(nJy / pixel)^2].
    matched_bg_var : float
        Analytical PSF-matched template background variance [(nJy / pixel)^2].
    """

    diff_data: NDArray[np.float64]
    diff_var: NDArray[np.float64]
    diff_bg_var: float
    matched_data: NDArray[np.float64]
    matched_var: NDArray[np.float64]
    matched_bg_var: float


def subtract_and_decorrelate(
    science_data: NDArray[np.float64],
    science_var: NDArray[np.float64],
    science_bg_var: float,
    warped_tmpl_data: NDArray[np.float64],
    warped_tmpl_var: NDArray[np.float64],
    tmpl_bg_var: float,
    kernel: NDArray[np.float64],
    *,
    flux_scale: float = 1.0,
    do_decorrelation: bool = True,
) -> SubtractResult:
    """Convolve template, subtract from science, and optionally apply LSST Fourier decorrelation.

    Forms the effective matching kernel ``kappa_eff = flux_scale * kernel`` with sum
    ``k_eff = sum(kappa_eff)``, PSF-matched template
    ``matched_data = conv(warped_tmpl_data, kappa_eff)`` with variance
    ``matched_var = max(0, conv(warped_tmpl_var, kappa_eff**2))`` and background variance
    ``matched_bg_var = tmpl_bg_var * sum(kappa_eff**2)`` (exact ``0.0`` when
    ``tmpl_bg_var <= 0.0``), and unmasked raw difference
    ``raw_diff = science_data - matched_data``:

    - When ``tmpl_bg_var <= 0.0`` (noiseless ``PerfectTemplates``), short-circuits
      difference variance to ``(science_var.copy(), science_bg_var)`` regardless of
      ``do_decorrelation``.
    - When ``do_decorrelation`` is ``False`` and ``tmpl_bg_var > 0.0``, propagates
      ``diff_var = science_var + matched_var`` and
      ``diff_bg_var = science_bg_var + matched_bg_var``.
    - When ``do_decorrelation`` is ``True`` and ``tmpl_bg_var > 0.0``, applies LSST's
      spatially constant Fourier whitening filter
      ``phi(q) = sqrt((s + t * k_eff**2) / (s + t * |kappa_hat(q)|**2))`` on an even
      alias-free fast FFT grid and propagates variance via LSST
      ``DecorrelateALKernelTask.estimateVariancePlane`` (``w_s * science_var + w_t * warped_tmpl_var``
      using exact even-``rfft2`` Parseval weights, satisfying ``w_s * s + w_t * t == s + t * k_eff**2``).

    Callers supply aligned 2D ``float64`` science/template image and variance planes and an
    odd-sized 2D matching kernel. Input arrays are never mutated.

    Parameters
    ----------
    science_data : numpy.ndarray of float64
        2D science image array ``(ny, nx)`` [nJy / pixel].
    science_var : numpy.ndarray of float64
        2D science variance plane ``(ny, nx)`` [(nJy / pixel)^2].
    science_bg_var : float
        Analytical science sky background variance [(nJy / pixel)^2] (``> 0`` when decorrelating).
    warped_tmpl_data : numpy.ndarray of float64
        2D template image warped onto the science grid ``(ny, nx)`` [nJy / pixel].
    warped_tmpl_var : numpy.ndarray of float64
        2D warped template variance plane ``(ny, nx)`` [(nJy / pixel)^2].
    tmpl_bg_var : float
        Analytical template background variance [(nJy / pixel)^2] (``0.0`` for noiseless templates).
    kernel : numpy.ndarray of float64
        Odd-sized 2D PSF-matching kernel (e.g., from :func:`fit_alard_lupton_kernel`).
    flux_scale : float, default 1.0
        Multiplicative photometric scale factor applied to ``kernel`` before subtraction.
    do_decorrelation : bool, default True
        Whether to apply Fourier noise decorrelation when ``tmpl_bg_var > 0.0``.

    Returns
    -------
    SubtractResult
        Named tuple containing read-only ``diff_data``, ``diff_var``, ``diff_bg_var``,
        ``matched_data``, ``matched_var``, and ``matched_bg_var``.
    """
    sci = np.asarray(science_data, dtype=np.float64)
    sci_var = np.asarray(science_var, dtype=np.float64)
    tmpl = np.asarray(warped_tmpl_data, dtype=np.float64)
    tmpl_var = np.asarray(warped_tmpl_var, dtype=np.float64)
    kappa_eff = np.asarray(kernel, dtype=np.float64) * float(flux_scale)
    s = float(science_bg_var)
    t = float(tmpl_bg_var)

    if t <= 0.0 or not do_decorrelation:
        matched_data = np.array(
            fftconvolve(tmpl, kappa_eff, mode="same"), dtype=np.float64, copy=True, order="C"
        )
        diff_data = np.ascontiguousarray(sci - matched_data, dtype=np.float64)
        if t <= 0.0:
            matched_var = np.zeros(tmpl_var.shape, dtype=np.float64)
            matched_bg_var = 0.0
            diff_var = np.array(sci_var, dtype=np.float64, copy=True, order="C")
            diff_bg_var = s
        else:
            k_sq = kappa_eff * kappa_eff
            matched_var = np.ascontiguousarray(
                np.maximum(0.0, fftconvolve(tmpl_var, k_sq, mode="same")),
                dtype=np.float64,
            )
            matched_bg_var = float(t * float(np.sum(k_sq)))
            diff_var = np.ascontiguousarray(sci_var + matched_var, dtype=np.float64)
            diff_bg_var = float(s + matched_bg_var)
        diff_data.flags.writeable = False
        diff_var.flags.writeable = False
        matched_data.flags.writeable = False
        matched_var.flags.writeable = False
        return SubtractResult(diff_data, diff_var, diff_bg_var, matched_data, matched_var, matched_bg_var)

    ny, nx = sci.shape
    nky, nkx = kappa_eff.shape
    fy = 2 * int(next_fast_len((ny + nky) // 2, real=True))
    fx = 2 * int(next_fast_len((nx + nkx) // 2, real=True))

    kappa_fft = rfft2(_pad_center_origin(kappa_eff, fy, fx))
    kappa_abs2 = kappa_fft.real * kappa_fft.real + kappa_fft.imag * kappa_fft.imag
    k_eff = float(np.sum(kappa_eff))
    num = s + t * (k_eff * k_eff)
    phi2 = num / (s + t * kappa_abs2)
    phi = np.sqrt(phi2)

    # Leave raw_diff unmasked before decorrelation to prevent sharp border ringing.
    buf = np.zeros((fy, fx), dtype=np.float64)
    buf[:ny, :nx] = tmpl
    conv_slice = irfft2(rfft2(buf) * kappa_fft, s=(fy, fx))[:ny, :nx]
    matched_data = np.array(conv_slice, dtype=np.float64, copy=True, order="C")
    raw_diff = sci - conv_slice
    buf[:ny, :nx] = raw_diff
    diff_data = np.ascontiguousarray(irfft2(rfft2(buf) * phi, s=(fy, fx))[:ny, :nx], dtype=np.float64)

    # Exact even-rfft2 Parseval weights matching LSST DecorrelateALKernelTask.estimateVariancePlane.
    mult = np.full(fx // 2 + 1, 2.0, dtype=np.float64)
    mult[0] = 1.0
    mult[-1] = 1.0
    norm = float(fy * fx)
    w_s = float(np.dot(np.sum(phi2, axis=0), mult)) / norm
    w_t = float(np.dot(np.sum(phi2 * kappa_abs2, axis=0), mult)) / norm
    diff_var = np.ascontiguousarray(w_s * sci_var + w_t * tmpl_var, dtype=np.float64)

    k_sq = kappa_eff * kappa_eff
    matched_var = np.ascontiguousarray(
        np.maximum(0.0, fftconvolve(tmpl_var, k_sq, mode="same")),
        dtype=np.float64,
    )
    matched_bg_var = float(t * float(np.sum(k_sq)))

    diff_data.flags.writeable = False
    diff_var.flags.writeable = False
    matched_data.flags.writeable = False
    matched_var.flags.writeable = False
    return SubtractResult(diff_data, diff_var, float(num), matched_data, matched_var, matched_bg_var)
