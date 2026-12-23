"""Faithful C++->Python port of LSST ``base_SdssCentroid`` and ``CentroidChecker``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ...images.grid import ImagePlane

__all__ = ["propagate_pixel_covariance_to_sky", "sdss_centroid_pixel"]

_AMPAST4: float = 1.33
_FLT_MIN: float = float(np.finfo(np.float32).tiny)
_NEAR_EDGE_SIGMA: float = 0.5


def _build_near_edge_kernel() -> NDArray[np.float64]:
    """Build read-only unit-sum 5x5 Gaussian fallback kernel (``sigma=0.5``) for ``NEAR_EDGE``."""
    u = np.arange(-2, 3, dtype=np.float64)
    g = np.exp(-0.5 * (u / _NEAR_EDGE_SIGMA) ** 2)
    kernel = np.outer(g, g)
    kernel /= float(np.sum(kernel))
    kernel.flags.writeable = False
    return np.asarray(kernel, dtype=np.float64)


_NEAR_EDGE_KERNEL: NDArray[np.float64] = _build_near_edge_kernel()
_NEAR_EDGE_KERNEL2: NDArray[np.float64] = _NEAR_EDGE_KERNEL * _NEAR_EDGE_KERNEL
_NEAR_EDGE_KERNEL2.flags.writeable = False


def _inter4(vm: float, v0: float, vp: float, is_negative: bool) -> float | None:
    """Evaluate 1D quartic peak offset on ``(-1, 0, +1)`` samples per ``SdssCentroid.cc:70-83``."""
    sp = v0 - vp
    sm = v0 - vm
    d2 = sp + sm
    s = 0.5 * (vp - vm)

    if (not is_negative and (d2 <= 0.0 or v0 <= 0.0)) or (is_negative and (d2 >= 0.0 or v0 >= 0.0)):
        return None

    cen = (s / d2) * (1.0 + _AMPAST4 * sp * sm / (d2 * v0))
    return cen if abs(cen) < 1.0 else None


def _astrom_errors(
    sky_var: float,
    source_var: float,
    a_s: float,
    s: float,
    d: float,
    sigma: float,
    quartic_bad: bool,
) -> float:
    """Compute 1D SDSS centroid uncertainty [binned px] per ``SdssCentroid.cc:89-126``."""
    k = 0.0 if quartic_bad else _AMPAST4
    sigma2 = sigma * sigma

    if abs(a_s) < _FLT_MIN or abs(d) < _FLT_MIN:
        return 1e3

    exp_1 = math.exp(-1.0 / sigma2)
    exp_q = math.exp(-1.0 / (4.0 * sigma2))
    exp_t = math.exp(-1.0 / (3.0 * sigma2))
    s_var = sky_var / (8.0 * math.pi * sigma2) * (1.0 - exp_1)
    d_var = sky_var / (2.0 * math.pi * sigma2) * (3.0 - 4.0 * exp_q + exp_1)
    s_var += source_var / (12.0 * math.pi * sigma2) * (exp_t - exp_1)
    d_var += source_var / (3.0 * math.pi * sigma2) * (2.0 - 3.0 * exp_t + exp_1)

    d2 = d * d
    s_term = 1.0 / d + k / (4.0 * a_s) * (1.0 - 12.0 * s * s / d2)
    d_term = s / d2 - k / (4.0 * a_s) * 8.0 * s * s / (d2 * d)
    x_var = s_var * (s_term * s_term) + d_var * (d_term * d_term)
    return math.sqrt(x_var) if x_var >= 0.0 else np.nan


def _smooth_and_bin_patch(
    data_v: NDArray[np.float64],
    var_v: NDArray[np.float64],
    px: int,
    py: int,
    kernel: NDArray[np.float64],
    kernel2: NDArray[np.float64],
    smoothing_sigma: float,
    bin_x: int,
    bin_y: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Mean-bin and correlate the central 3x3 patch around ``(px, py)`` per ``SdssCentroid.cc:242-282``."""
    vh, vw = data_v.shape
    kh, kw = kernel.shape
    x0 = px - bin_x * (2 + kw // 2)
    y0 = py - bin_y * (2 + kh // 2)
    bw = bin_x * (kw + 4)
    bh = bin_y * (kh + 4)
    if x0 < 0 or y0 < 0 or x0 + bw > vw or y0 + bh > vh:
        return None

    sub_d = data_v[y0 : y0 + bh, x0 : x0 + bw]
    sub_v = var_v[y0 : y0 + bh, x0 : x0 + bw]
    if bin_x == 1 and bin_y == 1:
        binned_d, binned_v = sub_d, sub_v
    else:
        n_bin = float(bin_x * bin_y)
        binned_d = sub_d.reshape(kh + 4, bin_y, kw + 4, bin_x).mean(axis=(1, 3))
        binned_v = sub_v.reshape(kh + 4, bin_y, kw + 4, bin_x).sum(axis=(1, 3)) / (n_bin * n_bin)

    win_d = sliding_window_view(binned_d[1 : kh + 3, 1 : kw + 3], (kh, kw))
    win_v = sliding_window_view(binned_v[1 : kh + 3, 1 : kw + 3], (kh, kw))
    im3 = np.einsum("ijab,ab->ij", win_d, kernel)
    var3 = np.einsum("ijab,ab->ij", win_v, kernel2)
    var3 *= bin_x * bin_y * (4.0 * math.pi * smoothing_sigma * smoothing_sigma)
    return (im3, var3)


def _measure_centroid_impl(
    im3: NDArray[np.float64],
    var3: NDArray[np.float64],
    smoothing_sigma: float,
    is_negative: bool,
) -> tuple[float, float, float, float, float, float] | None:
    """Compute refined 2D offset, errors, and sizes on a 3x3 patch per ``SdssCentroid.cc:134-240``."""
    v00 = float(im3[1, 1])
    vm0, vp0 = float(im3[1, 0]), float(im3[1, 2])
    v0m, v0p = float(im3[0, 1]), float(im3[2, 1])
    d2x = 2.0 * v00 - vm0 - vp0
    d2y = 2.0 * v00 - v0m - v0p
    sx = 0.5 * (vp0 - vm0)
    sy = 0.5 * (v0p - v0m)

    if d2x == 0.0 or d2y == 0.0:
        return None
    if (not is_negative and (d2x < 0.0 or d2y < 0.0)) or (is_negative and (d2x > 0.0 or d2y > 0.0)):
        return None

    dx0 = sx / d2x
    dy0 = sy / d2y
    if not (abs(dx0) <= 10.0 and abs(dy0) <= 10.0):
        return None

    vpk = v00 + 0.5 * (sx * dx0 + sy * dy0)
    m0x = _inter4(float(im3[0, 0]), v0m, float(im3[0, 2]), is_negative)
    m1x = _inter4(vm0, v00, vp0, is_negative)
    m2x = _inter4(float(im3[2, 0]), v0p, float(im3[2, 2]), is_negative)
    m0y = _inter4(float(im3[0, 0]), vm0, float(im3[2, 0]), is_negative)
    m1y = _inter4(v0m, v00, v0p, is_negative)
    m2y = _inter4(float(im3[0, 2]), vp0, float(im3[2, 2]), is_negative)

    if m0x is None or m1x is None or m2x is None or m0y is None or m1y is None or m2y is None:
        quartic_bad = True
        xc, yc = dx0, dy0
        sigma_x2 = vpk / d2x
        sigma_y2 = vpk / d2y
    else:
        quartic_bad = False
        smx = 0.5 * (m2x - m0x)
        smy = 0.5 * (m2y - m0y)
        dm2x = m1x - 0.5 * (m0x + m2x)
        dm2y = m1y - 0.5 * (m0y + m2y)
        dx = m1x + dy0 * (smx - dy0 * dm2x)
        dy = m1y + dx0 * (smy - dx0 * dm2y)
        xc = m1x + dy * (smx - dy * dm2x)
        yc = m1y + dx * (smy - dx * dm2y)
        sigma_x2 = vpk / d2x - (1.0 + 6.0 * dx0 * dx0) / 4.0
        sigma_y2 = vpk / d2y - (1.0 + 6.0 * dy0 * dy0) / 4.0

    s2 = smoothing_sigma * smoothing_sigma
    tau_x2 = sigma_x2 - s2
    tau_y2 = sigma_y2 - s2
    if tau_x2 <= s2:
        tau_x2 = s2
    if tau_y2 <= s2:
        tau_y2 = s2

    source_var = float(var3[1, 1])
    sky_var = (
        float(var3[0, 0])
        + float(var3[0, 1])
        + float(var3[0, 2])
        + float(var3[1, 0])
        + float(var3[1, 2])
        + float(var3[2, 0])
        + float(var3[2, 1])
        + float(var3[2, 2])
    ) / 8.0
    dxc = _astrom_errors(sky_var, source_var, vpk, sx, d2x, smoothing_sigma, quartic_bad)
    dyc = _astrom_errors(sky_var, source_var, vpk, sy, d2y, smoothing_sigma, quartic_bad)
    return (xc, yc, dxc, dyc, tau_x2, tau_y2)


def _check_centroid_reset(
    x_c: float,
    y_c: float,
    peak_i: int,
    peak_j: int,
    *,
    max_shift: float,
    origin_i: int,
    origin_j: int,
    fp_bounds_global: tuple[int, int, int, int] | None,
) -> tuple[float, float]:
    """Apply ``CentroidChecker`` shift and footprint bounds, resetting to peak on violation."""
    reset = max_shift > 0.0 and math.hypot(x_c - peak_i, y_c - peak_j) > max_shift
    if not reset and fp_bounds_global is not None:
        fp_min_i, fp_max_i, fp_min_j, fp_max_j = fp_bounds_global
        x_lo = fp_min_i - origin_i - 0.5
        x_hi = fp_max_i - origin_i + 0.5
        y_lo = fp_min_j - origin_j - 0.5
        y_hi = fp_max_j - origin_j + 0.5
        reset = not (x_lo <= x_c <= x_hi and y_lo <= y_c <= y_hi)
    if reset:
        return (float(peak_i), float(peak_j))
    return (x_c, y_c)


def _refine_binned_centroid(
    data_v: NDArray[np.float64],
    var_v: NDArray[np.float64],
    px: int,
    py: int,
    kernel: NDArray[np.float64],
    smoothing_sigma: float,
    *,
    is_negative: bool,
    binmax: int,
    wfac: float,
) -> tuple[float, float, float, float] | None:
    """Run iterative binning and ``NEAR_EDGE`` fallback per ``SdssCentroid.cc:331-407``."""
    bin_x, bin_y = 1, 1
    xc, yc, dxc, dyc = 0.0, 0.0, 0.0, 0.0
    stop_binning = False
    binsize = 1
    kernel2 = kernel * kernel

    while binsize <= binmax:
        patch = _smooth_and_bin_patch(data_v, var_v, px, py, kernel, kernel2, smoothing_sigma, bin_x, bin_y)
        if patch is None:
            kernel = _NEAR_EDGE_KERNEL
            kernel2 = _NEAR_EDGE_KERNEL2
            smoothing_sigma = _NEAR_EDGE_SIGMA
            stop_binning = True
            patch = _smooth_and_bin_patch(
                data_v, var_v, px, py, kernel, kernel2, smoothing_sigma, bin_x, bin_y
            )
            if patch is None:
                return None

        im3, var3 = patch
        meas = _measure_centroid_impl(im3, var3, smoothing_sigma, is_negative)
        if meas is None:
            return None
        xc, yc, dxc, dyc, size_x2, size_y2 = meas

        if binsize > 1:
            xc = (xc + 0.5) * bin_x - 0.5
            dxc *= bin_x
            size_x2 *= bin_x * bin_x
            yc = (yc + 0.5) * bin_y - 0.5
            dyc *= bin_y
            size_y2 *= bin_y * bin_y

        xc += px
        yc += py
        if stop_binning:
            break

        fac = wfac * (1.0 + smoothing_sigma * smoothing_sigma)
        fac_x2 = fac * bin_x * bin_x
        fac_y2 = fac * bin_y * bin_y
        dx2 = (xc - px) ** 2
        dy2 = (yc - py) ** 2
        if size_x2 < fac_x2 and dx2 < fac_x2 and size_y2 < fac_y2 and dy2 < fac_y2:
            break

        if size_x2 >= fac_x2 or dx2 >= fac_x2:
            bin_x *= 2
        if size_y2 >= fac_y2 or dy2 >= fac_y2:
            bin_y *= 2
        binsize *= 2

    return (xc, yc, dxc, dyc)


def sdss_centroid_pixel(
    plane: ImagePlane,
    peak_i: int,
    peak_j: int,
    *,
    psf_kernel: NDArray[np.float64],
    psf_sigma_px: float,
    is_negative: bool = False,
    max_shift: float = 5.0,
    binmax: int = 16,
    wfac: float = 1.5,
    fp_bounds_global: tuple[int, int, int, int] | None = None,
) -> tuple[float, float, float, float]:
    """Refine a pixel-domain peak centroid via LSST ``base_SdssCentroid``.

    Faithfully ports ``lsst::meas::base::SdssCentroidAlgorithm``
    (``SdssCentroid.cc``) and ``CentroidChecker`` (``CentroidUtilities.cc``),
    operating strictly inside ``plane.valid_slices``. Starting from unbinned
    pixels (``bin_x = bin_y = 1``), the algorithm correlates with ``psf_kernel``
    (matching ``afw::math::convolve`` and falling back to a centered 5x5
    ``sigma=0.5`` Gaussian on ``NEAR_EDGE``), performs signed quadratic
    curvature checks and coupled 2D quartic stripe refinement (falling back to
    quadratic on stripe failure), computes per-axis uncertainties via
    ``astrom_errors``, and independently doubles ``bin_x`` / ``bin_y`` while
    widths or shifts exceed the ``wfac`` criterion up to ``binmax``.

    Parameters
    ----------
    plane : ImagePlane
        Target image plane with ``data`` [nJy / px] and non-``None``
        ``variance`` [(nJy / px)^2].
    peak_i, peak_j : int
        Initial 0-based image-local column (``peak_i``) and row (``peak_j``)
        peak pixel indices [px].
    psf_kernel : numpy.ndarray of float64
        Odd-sized centered 2D unit-sum local PSF kernel cross-correlated with
        the image (matching ``afw::math::convolve``).
    psf_sigma_px : float
        Strictly positive finite PSF determinant radius [px] used for variance
        rescaling (``4 * pi * sigma**2``) and error estimation.
    is_negative : bool, default False
        Set ``True`` for negative-flux difference-image detections so curvature
        and quartic stripe checks invert polarity while preserving exact signed
        ``vpk`` / ``d`` terms in ``astrom_errors``.
    max_shift : float, default 5.0
        Maximum allowed radial shift from ``(peak_i, peak_j)`` [px] before
        ``CentroidChecker`` resets ``(x_c, y_c)`` to peak while preserving
        ``(x_err, y_err)``. Set to ``0.0`` to disable the shift cap.
    binmax : int, default 16
        Maximum allowed power-of-two binning factor (``>= 1``).
    wfac : float, default 1.5
        Strictly positive binning threshold multiplier on
        ``1 + smoothing_sigma**2``.
    fp_bounds_global : tuple of (int, int, int, int) or None, optional
        Optional inclusive visit-pointing global footprint bounding box
        ``(fp_min_i, fp_max_i, fp_min_j, fp_max_j)`` [px]. When provided, a
        refined centroid falling outside
        ``[fp_min_i - origin_i - 0.5, fp_max_i - origin_i + 0.5]`` x
        ``[fp_min_j - origin_j - 0.5, fp_max_j - origin_j + 0.5]`` resets
        ``(x_c, y_c)`` to peak while leaving ``(x_err, y_err)`` untouched.

    Returns
    -------
    tuple[float, float, float, float]
        Image-local refined centroid and 1-sigma uncertainties
        ``(x_c, y_c, x_err, y_err)`` [px]. On fatal ``EDGE``,
        ``NO_SECOND_DERIVATIVE``, or ``NOT_AT_MAXIMUM`` failures, returns
        ``(float(peak_i), float(peak_j), nan, nan)``.

    Raises
    ------
    ValueError
        If ``plane.variance`` is ``None``.

    Notes
    -----
    ``psf_kernel`` is cross-correlated (unflipped) with the image, matching
    LSST ``afw::math::convolve`` so an asymmetric PSF produces a strictly even
    autocorrelation peaked at the true source center. Non-finite quadratic
    steps (``NaN``) fail the step-size check and are treated as fatal
    (returning the peak pixel coordinates and ``(nan, nan)`` uncertainties)
    rather than propagating ``NaN`` coordinates.
    """
    if plane.variance is None:
        raise ValueError("sdss_centroid_pixel requires plane.variance to be set.")

    vj, vi = plane.valid_slices
    j0, j1 = vj.start, vj.stop
    i0, i1 = vi.start, vi.stop
    vh, vw = j1 - j0, i1 - i0
    px, py = peak_i - i0, peak_j - j0
    if not (0 <= px < vw and 0 <= py < vh):
        return (float(peak_i), float(peak_j), np.nan, np.nan)

    refined = _refine_binned_centroid(
        plane.data[vj, vi],
        plane.variance[vj, vi],
        px,
        py,
        psf_kernel,
        psf_sigma_px,
        is_negative=is_negative,
        binmax=binmax,
        wfac=wfac,
    )
    if refined is None:
        return (float(peak_i), float(peak_j), np.nan, np.nan)
    xc, yc, dxc, dyc = refined

    x_c, y_c = _check_centroid_reset(
        xc + i0,
        yc + j0,
        peak_i,
        peak_j,
        max_shift=max_shift,
        origin_i=plane.origin_i,
        origin_j=plane.origin_j,
        fp_bounds_global=fp_bounds_global,
    )
    x_err = abs(dxc) if math.isfinite(dxc) else np.nan
    y_err = abs(dyc) if math.isfinite(dyc) else np.nan
    return (x_c, y_c, x_err, y_err)


def propagate_pixel_covariance_to_sky(
    plane: ImagePlane,
    x_c: float,
    y_c: float,
    x_err: float,
    y_err: float,
) -> tuple[float, float, float, float, float]:
    """Propagate diagonal pixel centroid errors to local tangent-plane sky covariance.

    Maps image-local coordinates ``(x_c, y_c)`` to celestial ``(ra, dec)`` via
    ``plane.pixel_to_sky`` and transforms diagonal pixel variances
    ``diag(x_err**2, y_err**2)`` through the local gnomonic (TAN) Jacobian
    ``J = 3600.0 * plane.local_tan_cd(x_c, y_c)`` [arcsec / px] so that
    ``ra_err = sigma(dRA * cos(Dec))``, ``dec_err = sigma(dDec)``, and
    ``ra_dec_cov = Cov(dRA * cos(Dec), dDec)``.

    Parameters
    ----------
    plane : ImagePlane
        Target image plane supplying ``pixel_to_sky`` and ``local_tan_cd``.
    x_c, y_c : float
        Image-local column (``x_c``) and row (``y_c``) centroid coordinates [px].
    x_err, y_err : float
        1-sigma pixel centroid uncertainties along column and row axes [px].

    Returns
    -------
    tuple[float, float, float, float, float]
        ``(ra, dec, ra_err, dec_err, ra_dec_cov)`` in units of
        ``(deg, deg, arcsec, arcsec, arcsec^2)``. If either ``x_err`` or
        ``y_err`` is non-finite (``NaN`` or ``±inf``), returns finite
        ``(ra, dec)`` with ``(nan, nan, nan)`` uncertainties and covariance.

    Raises
    ------
    ValueError
        If ``(x_c, y_c)`` is invalid or maps to a celestial pole where
        ``plane.local_tan_cd`` is undefined (when pixel errors are finite).
    """
    x_c_f, y_c_f = float(x_c), float(y_c)
    ra_a, dec_a = plane.pixel_to_sky(x_c_f, y_c_f)
    ra, dec = float(ra_a), float(dec_a)
    if not (math.isfinite(x_err) and math.isfinite(y_err)):
        return (ra, dec, np.nan, np.nan, np.nan)
    ((cd00, cd01), (cd10, cd11)) = plane.local_tan_cd(x_c_f, y_c_f).tolist()
    j00, j01 = 3600.0 * cd00, 3600.0 * cd01
    j10, j11 = 3600.0 * cd10, 3600.0 * cd11
    vx = float(x_err) * float(x_err)
    vy = float(y_err) * float(y_err)
    ra_err = math.sqrt(j00 * j00 * vx + j01 * j01 * vy)
    dec_err = math.sqrt(j10 * j10 * vx + j11 * j11 * vy)
    ra_dec_cov = j00 * j10 * vx + j01 * j11 * vy
    return (ra, dec, ra_err, dec_err, ra_dec_cov)
