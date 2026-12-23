"""Alard-Lupton dynamic 27-basis PSF matching kernel engine and padded SVD fitter."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft2, next_fast_len, rfft2

from .._validation import require_float, require_int
from ._moments import measure_psf_trace_sigma

__all__ = [
    "build_alard_lupton_basis",
    "fit_alard_lupton_kernel",
    "select_alard_lupton_basis_params",
]

_FLOAT32_EPS: float = float(np.finfo(np.float32).eps)
_SVD_RCOND: float = 1e-12


def _require_odd_size(size: int, *, name: str) -> int:
    """Validate a strictly positive odd integer kernel size."""
    ival = require_int(size, name=name, min_val=1)
    if ival % 2 == 0:
        raise ValueError(f"{name} must be an odd integer, got {ival}.")
    return ival


def _validate_psf_kernel(kernel: NDArray[np.float64], *, name: str) -> NDArray[np.float64]:
    """Validate a non-empty finite 2D float64 PSF kernel array."""
    arr = np.asarray(kernel, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a non-empty finite 2D array, got shape {arr.shape}.")
    return arr


def _validate_deg_and_sigmas(
    deg_gauss: tuple[int, ...], sig_gauss: tuple[float, ...], *, sig_name: str
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Validate matching non-empty Gaussian degree and positive sigma tuples."""
    if not deg_gauss or len(sig_gauss) != len(deg_gauss):
        raise ValueError(f"{sig_name} and deg_gauss must be non-empty tuples of matching length.")
    degs = tuple(require_int(d, name=f"deg_gauss[{i}]", min_val=0) for i, d in enumerate(deg_gauss))
    sigs = tuple(
        require_float(s, name=f"{sig_name}[{i}]", min_val=0.0, strict_min=True)
        for i, s in enumerate(sig_gauss)
    )
    return degs, sigs


def _calculate_basis_sigmas(
    hi_sigma: float, lo_sigma: float, min_sig: float, gauss_beta: float, n_gauss: int
) -> tuple[float, ...]:
    """Compute geometric Alard-Lupton basis sigmas matching LSST ``_calculateBasisSigmas``."""
    sigma_k = max(min_sig, math.sqrt((hi_sigma - lo_sigma) * (hi_sigma + lo_sigma)))
    sigmas = [max(min_sig, sigma_k / gauss_beta)] if n_gauss > 1 else [sigma_k]
    for _ in range(1, n_gauss):
        sigmas.append(sigmas[-1] * gauss_beta)
    return tuple(sigmas)


def _convolve_basis_batched(
    template_psf: NDArray[np.float64], basis: NDArray[np.float64], fit_size: int
) -> NDArray[np.float64]:
    """Convolve centered ``template_psf`` with all basis kernels via one zero-aliased batched FFT."""
    n_basis, kernel_size, _ = basis.shape
    h = kernel_size // 2
    fft_n = int(next_fast_len(fit_size + kernel_size - 1, real=True))

    t_in = np.zeros((fft_n, fft_n), dtype=np.float64)
    nt_y, nt_x = template_psf.shape
    j0, i0 = (fit_size - nt_y) // 2, (fit_size - nt_x) // 2
    t_in[j0 : j0 + nt_y, i0 : i0 + nt_x] = template_psf

    b_in = np.zeros((n_basis, fft_n, fft_n), dtype=np.float64)
    if h == 0:
        b_in[:, 0, 0] = basis[:, 0, 0]
    else:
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

    Follows LSST ``generateAlardLuptonBasisList`` and ``_calculateBasisSigmas`` verbatim:
    equal widths keep ``sig_gauss``; convolution (``sigma_s > sigma_t``) and deconvolution
    (``sigma_s < sigma_t``) compute ``sigma_k = max(min_sig_eff, sqrt(|sigma_s^2 - sigma_t^2|))``
    and geometric widths scaled by ``gauss_beta``; kernel width is
    ``odd(int(fwhm_scaling * basis_sigmas[-1]))`` clamped to ``[kernel_size_min, kernel_size_max]``.

    Parameters
    ----------
    sigma_t : float
        Template PSF trace-radius sigma [px] (> 0, finite).
    sigma_s : float
        Science PSF trace-radius sigma [px] (> 0, finite).
    deg_gauss : tuple of int, default (4, 2, 2)
        Polynomial modification degree per Gaussian basis component.
    sig_gauss : tuple of float, default (0.7, 1.5, 3.0)
        Fallback Gaussian sigmas [px] when ``sigma_s == sigma_t``.
    gauss_beta : float, default 2.0
        Geometric ratio between consecutive dynamic sigmas (> 1 for ``len > 1``, else > 0).
    min_sig : float, default 0.7
        Minimum Gaussian sigma [px] for normal convolution (``sigma_s > sigma_t``).
    min_sig_deconv : float, default 0.4
        Minimum Gaussian sigma [px] for deconvolution (``sigma_s < sigma_t``).
    fwhm_scaling : float, default 6.0
        Multiplier on the widest basis sigma determining odd kernel width.
    kernel_size_min : int, default 21
        Minimum odd kernel stamp width [px] (>= 1).
    kernel_size_max : int, default 35
        Maximum odd kernel stamp width [px] (>= ``kernel_size_min``).

    Returns
    -------
    tuple[tuple[float, ...], int]
        ``(basis_sigmas, kernel_size)`` with Gaussian sigmas [px] and odd kernel width [px].

    Raises
    ------
    TypeError
        If ``deg_gauss`` entries or kernel size bounds are non-integer.
    ValueError
        If parameters are non-positive, non-finite, empty/mismatched, even, or inverted.
    """
    sig_t = require_float(sigma_t, name="sigma_t", min_val=0.0, strict_min=True)
    sig_s = require_float(sigma_s, name="sigma_s", min_val=0.0, strict_min=True)
    degs, fallback_sigs = _validate_deg_and_sigmas(deg_gauss, sig_gauss, sig_name="sig_gauss")
    n_gauss = len(degs)
    beta = require_float(gauss_beta, name="gauss_beta", min_val=1.0 if n_gauss > 1 else 0.0, strict_min=True)
    min_s = require_float(min_sig, name="min_sig", min_val=0.0, strict_min=True)
    min_s_deconv = require_float(min_sig_deconv, name="min_sig_deconv", min_val=0.0, strict_min=True)
    scaling = require_float(fwhm_scaling, name="fwhm_scaling", min_val=0.0, strict_min=True)
    k_min = _require_odd_size(kernel_size_min, name="kernel_size_min")
    k_max = _require_odd_size(kernel_size_max, name="kernel_size_max")
    if k_max < k_min:
        raise ValueError(f"kernel_size_max ({k_max}) must be >= kernel_size_min ({k_min}).")

    if sig_s == sig_t:
        basis_sigmas = fallback_sigs
    elif sig_s > sig_t:
        basis_sigmas = _calculate_basis_sigmas(sig_s, sig_t, min_s, beta, n_gauss)
    else:
        basis_sigmas = _calculate_basis_sigmas(sig_t, sig_s, min_s_deconv, beta, n_gauss)

    raw_size = int(scaling * basis_sigmas[-1])
    raw_size += 0 if raw_size % 2 else 1
    return basis_sigmas, min(k_max, max(raw_size, k_min))


def build_alard_lupton_basis(
    kernel_size: int,
    basis_sigmas: tuple[float, ...],
    deg_gauss: tuple[int, ...],
) -> NDArray[np.float64]:
    """Build the LSST-renormalized Alard-Lupton Gaussian-polynomial basis cube.

    Evaluates Gaussians modulated by monomials ``ux**p * uy**q`` on ``[-1, 1]`` and applies
    LSST ``renormalizeKernelList``: basis 0 has unit sum, every subsequent basis ``m >= 1``
    with non-negligible sum (relative ``float32.eps`` threshold) is zero-sum orthogonalized
    against basis 0, and every ``m >= 1`` is normalized to unit L2 norm.

    Parameters
    ----------
    kernel_size : int
        Odd square kernel stamp width [px] (>= 1).
    basis_sigmas : tuple of float
        Positive finite Gaussian sigmas [px], one per component.
    deg_gauss : tuple of int
        Non-negative polynomial degree per Gaussian component.

    Returns
    -------
    numpy.ndarray of float64
        Read-only C-contiguous array of shape ``(n_basis, kernel_size, kernel_size)``.

    Raises
    ------
    TypeError
        If ``kernel_size`` or ``deg_gauss`` entries are non-integer.
    ValueError
        If inputs are invalid/mismatched or any basis term has zero L2 norm.
    """
    k = _require_odd_size(kernel_size, name="kernel_size")
    degs, sigs = _validate_deg_and_sigmas(deg_gauss, basis_sigmas, sig_name="basis_sigmas")
    n_basis = sum((d + 1) * (d + 2) // 2 for d in degs)

    h = k // 2
    u = np.arange(-h, h + 1, dtype=np.float64)
    ux = u / h if h > 0 else np.zeros(1, dtype=np.float64)
    ux_pows = [ux**p for p in range(max(degs) + 1)]

    basis = np.empty((n_basis, k, k), dtype=np.float64)
    idx = 0
    for sig, deg in zip(sigs, degs, strict=True):
        g = np.exp(-0.5 * (u / sig) ** 2)
        g_pows = [g * ux_pows[p] for p in range(deg + 1)]
        for order in range(deg + 1):
            for p in range(order + 1):
                raw = np.outer(g_pows[order - p], g_pows[p])
                if idx == 0:
                    basis[0] = raw / float(np.sum(raw))
                else:
                    raw_norm = float(np.linalg.norm(raw))
                    if raw_norm == 0.0:
                        raise ValueError(f"Degenerate zero-norm AL basis term at index {idx}.")
                    s = float(np.sum(raw))
                    term = (raw / s - basis[0]) if abs(s) > _FLOAT32_EPS * raw_norm else raw
                    norm = float(np.linalg.norm(term))
                    if norm == 0.0:
                        raise ValueError(
                            f"Degenerate zero-norm AL basis term at index {idx} (duplicate sigma)."
                        )
                    basis[idx] = term / norm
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
    with ``template_psf_kernel`` on odd ``fit_size = max(n_t + kernel_size - 1, n_s)`` in
    one batched FFT, and solves ``min ||T * K - S||_2`` with ``np.linalg.lstsq(rcond=1e-12)``
    leaving the kernel sum free to match LSST ``PsfMatchConfigAL``.

    Parameters
    ----------
    template_psf_kernel : numpy.ndarray of float64
        Non-empty finite 2D template PSF kernel (aligned to the science frame).
    science_psf_kernel : numpy.ndarray of float64
        Non-empty finite 2D science PSF kernel.
    deg_gauss : tuple of int, default (4, 2, 2)
        Polynomial modification degree per Gaussian basis component.
    sig_gauss : tuple of float, default (0.7, 1.5, 3.0)
        Fallback Gaussian sigmas [px] when template and science widths match.
    gauss_beta : float, default 2.0
        Geometric ratio between consecutive dynamic basis sigmas.
    min_sig : float, default 0.7
        Minimum Gaussian sigma [px] for normal convolution.
    min_sig_deconv : float, default 0.4
        Minimum Gaussian sigma [px] for deconvolution.
    fwhm_scaling : float, default 6.0
        Multiplier on the widest basis sigma determining odd kernel width.
    kernel_size_min : int, default 21
        Minimum odd kernel stamp width [px] (>= 1).
    kernel_size_max : int, default 35
        Maximum odd kernel stamp width [px] (>= ``kernel_size_min``).

    Returns
    -------
    numpy.ndarray of float64
        Read-only C-contiguous fitted matching kernel of shape ``(kernel_size, kernel_size)``.

    Raises
    ------
    TypeError
        If integer basis parameters or kernel size bounds are non-integer.
    ValueError
        If either PSF kernel is invalid or any Alard-Lupton parameter is invalid.
    """
    t_arr = _validate_psf_kernel(template_psf_kernel, name="template_psf_kernel")
    s_arr = _validate_psf_kernel(science_psf_kernel, name="science_psf_kernel")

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
    fit_size += 0 if fit_size % 2 else 1

    conv_all = _convolve_basis_batched(t_arr, basis, fit_size)
    s_pad = np.zeros((fit_size, fit_size), dtype=np.float64)
    ns_y, ns_x = s_arr.shape
    sj0, si0 = (fit_size - ns_y) // 2, (fit_size - ns_x) // 2
    s_pad[sj0 : sj0 + ns_y, si0 : si0 + ns_x] = s_arr

    coeffs, _, _, _ = np.linalg.lstsq(conv_all.reshape(basis.shape[0], -1).T, s_pad.ravel(), rcond=_SVD_RCOND)
    kernel = np.ascontiguousarray(np.tensordot(coeffs, basis, axes=(0, 0)), dtype=np.float64)
    kernel.flags.writeable = False
    return kernel
