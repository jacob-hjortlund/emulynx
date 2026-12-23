"""Unit and reference-fidelity tests for LSST ``base_SdssCentroid`` port (``_centroid.py``)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import emulynx.surveys.lsst._centroid as centroid_mod
from emulynx.images.grid import ImagePlane
from emulynx.surveys.lsst._centroid import (
    _AMPAST4,
    _FLT_MIN,
    _NEAR_EDGE_KERNEL,
    _astrom_errors,
    _inter4,
    _measure_centroid_impl,
    _smooth_and_bin_patch,
    propagate_pixel_covariance_to_sky,
    sdss_centroid_pixel,
)


def _gaussian_kernel(half_width: int, sigma_px: float) -> NDArray[np.float64]:
    """Return a unit-sum odd circular Gaussian kernel of size ``(2 * half_width + 1)``."""
    u = np.arange(-half_width, half_width + 1, dtype=np.float64)
    g = np.exp(-0.5 * (u / sigma_px) ** 2)
    kernel = np.outer(g, g)
    kernel /= float(np.sum(kernel))
    return np.asarray(kernel, dtype=np.float64)


def _gaussian_image(
    ny: int,
    nx: int,
    *,
    cx: float,
    cy: float,
    flux: float,
    sigma_x: float,
    sigma_y: float | None = None,
) -> NDArray[np.float64]:
    """Evaluate a 2D separable Gaussian image with total flux approximately ``flux``."""
    sy = sigma_x if sigma_y is None else sigma_y
    dx = np.arange(nx, dtype=np.float64)[None, :] - cx
    dy = np.arange(ny, dtype=np.float64)[:, None] - cy
    prof = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sy) ** 2))
    return np.asarray(flux * prof / (2.0 * math.pi * sigma_x * sy), dtype=np.float64)


def _make_plane(
    data: NDArray[np.float64],
    variance: NDArray[np.float64] | None,
    *,
    dec0: float = 0.0,
    rotation: float = 0.0,
    valid_bounds: tuple[int, int, int, int] | None = None,
    origin_i: int = 0,
    origin_j: int = 0,
) -> ImagePlane:
    """Build a minimal ``ImagePlane`` for centroid tests."""
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=180.0,
        dec0=dec0,
        rotation=rotation,
        pixel_scale=0.2,
        origin_i=origin_i,
        origin_j=origin_j,
        valid_bounds=valid_bounds,
    )


def _ref_inter4(vm: float, v0: float, vp: float, negative: bool) -> float | None:
    """Independent verbatim transcription of ``SdssCentroid.cc:70-83``."""
    sp = v0 - vp
    sm = v0 - vm
    d2 = sp + sm
    s = 0.5 * (vp - vm)
    if (not negative and (d2 <= 0.0 or v0 <= 0.0)) or (negative and (d2 >= 0.0 or v0 >= 0.0)):
        return None
    cen = s / d2 * (1.0 + 1.33 * sp * sm / (d2 * v0))
    return cen if abs(cen) < 1.0 else None


def _ref_astrom_errors(
    sky_var: float,
    source_var: float,
    a_s: float,
    s: float,
    d: float,
    sigma: float,
    quartic_bad: bool,
) -> float:
    """Independent verbatim transcription of smoothed ``SdssCentroid.cc:89-126``."""
    k = 0.0 if quartic_bad else 1.33
    sigma2 = sigma * sigma
    if abs(a_s) < float(np.finfo(np.float32).tiny) or abs(d) < float(np.finfo(np.float32).tiny):
        return 1e3
    s_var = sky_var / (8.0 * math.pi * sigma2) * (1.0 - math.exp(-1.0 / sigma2))
    d_var = (
        sky_var
        / (2.0 * math.pi * sigma2)
        * (3.0 - 4.0 * math.exp(-1.0 / (4.0 * sigma2)) + math.exp(-1.0 / sigma2))
    )
    s_var += (
        source_var / (12.0 * math.pi * sigma2) * (math.exp(-1.0 / (3.0 * sigma2)) - math.exp(-1.0 / sigma2))
    )
    d_var += (
        source_var
        / (3.0 * math.pi * sigma2)
        * (2.0 - 3.0 * math.exp(-1.0 / (3.0 * sigma2)) + math.exp(-1.0 / sigma2))
    )
    x_var = (
        s_var * (1.0 / d + k / (4.0 * a_s) * (1.0 - 12.0 * s * s / (d * d))) ** 2
        + d_var * (s / (d * d) - k / (4.0 * a_s) * 8.0 * s * s / (d * d * d)) ** 2
    )
    return math.sqrt(x_var) if x_var >= 0.0 else math.nan


@pytest.mark.parametrize(
    ("flux", "sigma_x", "sigma_y", "is_negative"),
    [
        (1000.0, 1.5, 1.5, False),
        (-1000.0, 1.5, 1.5, True),
        (1000.0, 1.9, 1.3, False),
        (-1000.0, 1.3, 1.9, True),
    ],
)
def test_sdss_centroid_subpixel_positive_and_negative_accuracy(
    flux: float,
    sigma_x: float,
    sigma_y: float,
    is_negative: bool,
) -> None:
    """Verify +/- subpixel accuracy on circular/elliptical sources and valid_bounds invariance."""
    cx, cy = 30.35, 29.72
    psf_sigma = 1.5
    kernel = _gaussian_kernel(7, psf_sigma)
    data = _gaussian_image(64, 64, cx=cx, cy=cy, flux=flux, sigma_x=sigma_x, sigma_y=sigma_y)
    var = np.full_like(data, 4.0) + np.abs(data)
    plane = _make_plane(data, var)

    x_c, y_c, x_err, y_err = sdss_centroid_pixel(
        plane,
        30,
        30,
        psf_kernel=kernel,
        psf_sigma_px=psf_sigma,
        is_negative=is_negative,
    )
    assert abs(x_c - cx) < 0.02
    assert abs(y_c - cy) < 0.02
    assert math.isfinite(x_err) and x_err > 0.0
    assert math.isfinite(y_err) and y_err > 0.0

    # Verify valid_bounds offset shift/restore invariance with NaN guard border.
    j0, i0 = 9, 13
    pad_data = np.full((64 + 18, 64 + 24), np.nan, dtype=np.float64)
    pad_var = np.full_like(pad_data, np.nan)
    pad_data[j0 : j0 + 64, i0 : i0 + 64] = data
    pad_var[j0 : j0 + 64, i0 : i0 + 64] = var
    shifted_plane = _make_plane(
        pad_data,
        pad_var,
        valid_bounds=(j0, j0 + 64, i0, i0 + 64),
        origin_i=-50,
        origin_j=25,
    )
    sx_c, sy_c, sx_err, sy_err = sdss_centroid_pixel(
        shifted_plane,
        30 + i0,
        30 + j0,
        psf_kernel=kernel,
        psf_sigma_px=psf_sigma,
        is_negative=is_negative,
    )
    assert sx_c - i0 == pytest.approx(x_c, abs=1e-12)
    assert sy_c - j0 == pytest.approx(y_c, abs=1e-12)
    assert sx_err == pytest.approx(x_err, abs=1e-12)
    assert sy_err == pytest.approx(y_err, abs=1e-12)


def test_sdss_centroid_reference_parity_positive_negative_and_guards() -> None:
    """Pin Review Focus #2: SdssCentroid.cc:70-126 +/- parity, dVar sign, and 1e3/NaN guards."""
    # Off-center synthetic 3x3 smoothed patch (sx != 0, sy != 0) to exercise signed dVar term.
    yy, xx = np.mgrid[-1:2, -1:2].astype(np.float64)
    im3_pos = 120.0 * np.exp(-0.5 * (((xx - 0.27) / 1.45) ** 2 + ((yy + 0.19) / 1.35) ** 2))
    var3 = np.array(
        [
            [3.2, 3.8, 3.4],
            [3.6, 18.5, 4.1],
            [3.1, 3.5, 3.3],
        ],
        dtype=np.float64,
    )
    sigma = 1.35

    d2x = float(2.0 * im3_pos[1, 1] - im3_pos[1, 0] - im3_pos[1, 2])
    d2y = float(2.0 * im3_pos[1, 1] - im3_pos[0, 1] - im3_pos[2, 1])
    sx = float(0.5 * (im3_pos[1, 2] - im3_pos[1, 0]))
    sy = float(0.5 * (im3_pos[2, 1] - im3_pos[0, 1]))
    vpk = float(im3_pos[1, 1] + 0.5 * (sx * (sx / d2x) + sy * (sy / d2y)))
    sky_var = float((np.sum(var3) - var3[1, 1]) / 8.0)
    source_var = float(var3[1, 1])

    res_pos = _measure_centroid_impl(im3_pos, var3, sigma, False)
    res_neg = _measure_centroid_impl(-im3_pos, var3, sigma, True)
    assert res_pos is not None and res_neg is not None

    ref_dxc_pos = _ref_astrom_errors(sky_var, source_var, vpk, sx, d2x, sigma, False)
    ref_dyc_pos = _ref_astrom_errors(sky_var, source_var, vpk, sy, d2y, sigma, False)
    ref_dxc_neg = _ref_astrom_errors(sky_var, source_var, -vpk, -sx, -d2x, sigma, False)
    ref_dyc_neg = _ref_astrom_errors(sky_var, source_var, -vpk, -sy, -d2y, sigma, False)
    assert _astrom_errors(sky_var, source_var, vpk, sx, d2x, sigma, False) == pytest.approx(
        ref_dxc_pos, rel=1e-12, abs=1e-12
    )
    assert _astrom_errors(sky_var, source_var, -vpk, -sx, -d2x, sigma, False) == pytest.approx(
        ref_dxc_neg, rel=1e-12, abs=1e-12
    )
    assert res_pos[2] == pytest.approx(ref_dxc_pos, rel=1e-12, abs=1e-12)
    assert res_pos[3] == pytest.approx(ref_dyc_pos, rel=1e-12, abs=1e-12)
    assert res_neg[2] == pytest.approx(ref_dxc_neg, rel=1e-12, abs=1e-12)
    assert res_neg[3] == pytest.approx(ref_dyc_neg, rel=1e-12, abs=1e-12)

    # Off-center positive vs negative errors must reflect the exact signed SdssCentroid.cc:123 dVar term.
    assert res_pos[0] == pytest.approx(res_neg[0], abs=1e-12)
    assert res_pos[1] == pytest.approx(res_neg[1], abs=1e-12)
    assert not math.isclose(res_pos[2], res_neg[2], rel_tol=1e-6, abs_tol=1e-12)
    assert not math.isclose(res_pos[3], res_neg[3], rel_tol=1e-6, abs_tol=1e-12)

    # Verify _inter4 matches reference directly for both signs and rejects wrong curvature/out-of-range.
    assert float(_AMPAST4) == 1.33
    row_pos = (float(im3_pos[1, 0]), float(im3_pos[1, 1]), float(im3_pos[1, 2]))
    assert _inter4(*row_pos, False) == pytest.approx(_ref_inter4(*row_pos, False), abs=1e-12)
    row_neg = (-row_pos[0], -row_pos[1], -row_pos[2])
    assert _inter4(*row_neg, True) == pytest.approx(_ref_inter4(*row_neg, True), abs=1e-12)
    assert _inter4(10.0, 5.0, 10.0, False) is None
    assert _inter4(-10.0, -5.0, -10.0, True) is None
    assert _inter4(0.0, 1.0, 1.99, False) is None  # |cen| >= 1

    # Verify LSST test_SdssCentroid.py::testNegative oracle (flux=-10000, noise=10, sigma=2.0 -> ~0.024).
    lsst_sigma = 2.0
    lsst_kernel = _gaussian_kernel(10, lsst_sigma)
    lsst_neg = _gaussian_image(60, 60, cx=30.1, cy=29.8, flux=-10_000.0, sigma_x=lsst_sigma)
    lsst_plane = _make_plane(lsst_neg, np.full_like(lsst_neg, 100.0))
    lx, ly, lxe, lye = sdss_centroid_pixel(
        lsst_plane, 30, 30, psf_kernel=lsst_kernel, psf_sigma_px=lsst_sigma, is_negative=True
    )
    assert lx == pytest.approx(30.1, abs=0.01)
    assert ly == pytest.approx(29.8, abs=0.01)
    assert lxe == pytest.approx(0.024, rel=0.02)
    assert lye == pytest.approx(0.024, rel=0.02)

    # Verify _astrom_errors 1e3 FLT_MIN guard and negative-variance NaN guard.
    assert _astrom_errors(3.5, 18.0, _FLT_MIN * 0.5, 1.0, 10.0, 1.5, False) == 1e3
    assert _astrom_errors(3.5, 18.0, 10.0, 1.0, _FLT_MIN * 0.5, 1.5, False) == 1e3
    assert math.isnan(_astrom_errors(-10.0, -10.0, 100.0, 5.0, 40.0, 1.5, False))


def test_sdss_centroid_asymmetric_kernel_convolution_flip() -> None:
    """Verify ``_smooth_and_bin_patch`` flips the kernel (convolution) and scales variance."""
    data = np.zeros((25, 25), dtype=np.float64)
    var = np.zeros((25, 25), dtype=np.float64)
    data[12, 12] = 10.0
    var[12, 12] = 7.0

    # Strictly asymmetric 5x5 kernel with distinct values around center (2, 2).
    kernel = np.zeros((5, 5), dtype=np.float64)
    kernel[2, 2] = 0.40
    kernel[2, 3] = 0.25  # +x wing
    kernel[2, 1] = 0.05  # -x wing
    kernel[3, 2] = 0.20  # +y wing
    kernel[1, 2] = 0.10  # -y wing

    sigma = 1.1
    out = _smooth_and_bin_patch(data, var, 12, 12, kernel, sigma, 1, 1)
    assert out is not None
    im3, var3 = out

    # Convolution of impulse at (12, 12) reproduces kernel[1:4, 1:4] directly (not flipped).
    expected_im3 = 10.0 * kernel[1:4, 1:4]
    n_eff = 4.0 * math.pi * sigma * sigma
    expected_var3 = 7.0 * (kernel[1:4, 1:4] ** 2) * n_eff
    np.testing.assert_allclose(im3, expected_im3, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(var3, expected_var3, rtol=1e-12, atol=1e-12)

    # Also verify non-trivial binning (bin_x=2, bin_y=1) scales variance by bin_x * bin_y * n_eff.
    const_d = np.full((30, 30), 3.0, dtype=np.float64)
    const_v = np.full((30, 30), 5.0, dtype=np.float64)
    out_bin = _smooth_and_bin_patch(const_d, const_v, 15, 15, kernel, sigma, 2, 1)
    assert out_bin is not None
    im3_b, var3_b = out_bin
    np.testing.assert_allclose(im3_b, 3.0 * float(np.sum(kernel)), rtol=1e-12, atol=1e-12)
    # Binned variance 5.0 / 2 convolved with k^2 and scaled by 2 * 1 * n_eff -> 5 * sum(k^2) * n_eff.
    np.testing.assert_allclose(var3_b, 5.0 * float(np.sum(kernel * kernel)) * n_eff, rtol=1e-12, atol=1e-12)


def test_sdss_centroid_independent_binx_biny_doubling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify anisotropic extended source doubles ``bin_y`` while keeping ``bin_x == 1`` and scales errors."""
    cx, cy = 70.32, 69.74
    psf_sigma = 1.2
    kernel = _gaussian_kernel(5, psf_sigma)
    data = _gaussian_image(140, 140, cx=cx, cy=cy, flux=50_000.0, sigma_x=1.5, sigma_y=6.0)
    var = np.full_like(data, 4.0) + 0.1 * np.abs(data)
    plane = _make_plane(data, var)

    bin_calls: list[tuple[int, int]] = []
    last_binned_err: list[tuple[float, float]] = []
    orig_smooth = centroid_mod._smooth_and_bin_patch
    orig_measure = centroid_mod._measure_centroid_impl

    def _spy_smooth(*args: Any, **kwargs: Any) -> Any:
        bin_x = int(args[6]) if len(args) > 6 else int(kwargs["bin_x"])
        bin_y = int(args[7]) if len(args) > 7 else int(kwargs["bin_y"])
        bin_calls.append((bin_x, bin_y))
        return orig_smooth(*args, **kwargs)

    def _spy_measure(*args: Any, **kwargs: Any) -> Any:
        res = orig_measure(*args, **kwargs)
        if res is not None:
            last_binned_err.append((res[2], res[3]))
        return res

    monkeypatch.setattr(centroid_mod, "_smooth_and_bin_patch", _spy_smooth)
    monkeypatch.setattr(centroid_mod, "_measure_centroid_impl", _spy_measure)

    x_c, y_c, x_err, y_err = sdss_centroid_pixel(
        plane,
        70,
        70,
        psf_kernel=kernel,
        psf_sigma_px=psf_sigma,
    )
    assert len(bin_calls) >= 2
    assert all(bx == 1 for bx, _ in bin_calls)
    assert bin_calls[0] == (1, 1)
    assert bin_calls[-1][1] >= 2
    assert abs(x_c - cx) < 0.15
    assert abs(y_c - cy) < 0.15
    assert math.isfinite(x_err) and x_err > 0.0
    assert math.isfinite(y_err) and y_err > 0.0

    final_bx, final_by = bin_calls[-1]
    raw_dxc, raw_dyc = last_binned_err[-1]
    assert x_err == pytest.approx(abs(raw_dxc) * final_bx, rel=1e-12, abs=1e-12)
    assert y_err == pytest.approx(abs(raw_dyc) * final_by, rel=1e-12, abs=1e-12)


def test_sdss_centroid_near_edge_quartic_fallback_and_fatal_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NEAR_EDGE fallback, fatal EDGE/NO_SECOND_DERIVATIVE/NOT_AT_MAXIMUM, and quartic fallback."""
    psf_sigma = 1.5
    kernel_15 = _gaussian_kernel(7, psf_sigma)  # 15x15 kernel requires 19x19 window at bin=1

    # 1. NEAR_EDGE fallback: source at distance 5 px from valid_slices border.
    j0, i0 = 8, 6
    cx_near, cy_near = i0 + 5.26, j0 + 25.78
    data_near = _gaussian_image(64, 64, cx=cx_near, cy=cy_near, flux=2000.0, sigma_x=1.5)
    var_near = np.full_like(data_near, 4.0)
    plane_near = _make_plane(data_near, var_near, valid_bounds=(j0, 58, i0, 58))

    seen_kernels: list[tuple[tuple[int, int], float]] = []
    orig_smooth = centroid_mod._smooth_and_bin_patch

    def _spy_near(*args: Any, **kwargs: Any) -> Any:
        kern = args[4]
        sig = float(args[5])
        seen_kernels.append((kern.shape, sig))
        return orig_smooth(*args, **kwargs)

    monkeypatch.setattr(centroid_mod, "_smooth_and_bin_patch", _spy_near)
    x_c, y_c, x_err, y_err = sdss_centroid_pixel(
        plane_near,
        i0 + 5,
        j0 + 26,
        psf_kernel=kernel_15,
        psf_sigma_px=psf_sigma,
    )
    monkeypatch.undo()
    assert seen_kernels == [((15, 15), psf_sigma), ((5, 5), 0.5)]
    assert _NEAR_EDGE_KERNEL.shape == (5, 5)
    assert float(np.sum(_NEAR_EDGE_KERNEL)) == pytest.approx(1.0, abs=1e-12)
    assert abs(x_c - cx_near) < 0.05
    assert abs(y_c - cy_near) < 0.05
    assert math.isfinite(x_err) and x_err > 0.0
    assert math.isfinite(y_err) and y_err > 0.0

    # 1b. NEAR_EDGE fallback triggered during binsize > 1 (15x15 fits at bin=1, overflows at bin_y=2 -> 5x5).
    ext_data = _gaussian_image(34, 34, cx=17.2, cy=17.3, flux=20_000.0, sigma_x=1.5, sigma_y=5.5)
    ext_plane = _make_plane(ext_data, np.full_like(ext_data, 4.0))
    bin_near_calls: list[tuple[tuple[int, int], float, int, int]] = []

    def _spy_bin_near(*args: Any, **kwargs: Any) -> Any:
        bin_near_calls.append((args[4].shape, float(args[5]), int(args[6]), int(args[7])))
        return orig_smooth(*args, **kwargs)

    monkeypatch.setattr(centroid_mod, "_smooth_and_bin_patch", _spy_bin_near)
    bx_c, by_c, bx_e, by_e = sdss_centroid_pixel(
        ext_plane, 17, 17, psf_kernel=kernel_15, psf_sigma_px=psf_sigma
    )
    monkeypatch.undo()
    assert bin_near_calls == [((15, 15), psf_sigma, 1, 1), ((15, 15), psf_sigma, 1, 2), ((5, 5), 0.5, 1, 2)]
    assert abs(bx_c - 17.2) < 0.15 and abs(by_c - 17.3) < 0.15
    assert math.isfinite(bx_e) and bx_e > 0.0 and math.isfinite(by_e) and by_e > 0.0

    # 2. Fatal EDGE: distance 3 px from valid_slices border (fails 9x9 window) & peak outside valid_slices.
    for peak_i, peak_j in ((i0 + 3, j0 + 26), (i0 - 1, j0 + 26), (58, j0 + 26)):
        ex, ey, e_xe, e_ye = sdss_centroid_pixel(
            plane_near,
            peak_i,
            peak_j,
            psf_kernel=kernel_15,
            psf_sigma_px=psf_sigma,
        )
        assert (ex, ey) == (float(peak_i), float(peak_j))
        assert math.isnan(e_xe) and math.isnan(e_ye)

    # 3. Fatal NO_SECOND_DERIVATIVE (flat image & |dx0| > 10) and NOT_AT_MAXIMUM (saddle / inverted sign).
    flat_plane = _make_plane(np.zeros((40, 40), dtype=np.float64), np.ones((40, 40), dtype=np.float64))
    fx, fy, fxe, fye = sdss_centroid_pixel(flat_plane, 20, 20, psf_kernel=kernel_15, psf_sigma_px=psf_sigma)
    assert (fx, fy) == (20.0, 20.0) and math.isnan(fxe) and math.isnan(fye)

    yy, xx = np.mgrid[:40, :40].astype(np.float64)
    saddle = ((xx - 20.0) ** 2 - (yy - 20.0) ** 2) * 10.0
    saddle_plane = _make_plane(saddle, np.ones((40, 40), dtype=np.float64))
    sx, sy, sxe, sye = sdss_centroid_pixel(saddle_plane, 20, 20, psf_kernel=kernel_15, psf_sigma_px=psf_sigma)
    assert (sx, sy) == (20.0, 20.0) and math.isnan(sxe) and math.isnan(sye)

    pos_data = _gaussian_image(40, 40, cx=20.2, cy=20.1, flux=1000.0, sigma_x=1.5)
    pos_plane = _make_plane(pos_data, np.full_like(pos_data, 4.0))
    ix, iy, ixe, iye = sdss_centroid_pixel(
        pos_plane, 20, 20, psf_kernel=kernel_15, psf_sigma_px=psf_sigma, is_negative=True
    )
    assert (ix, iy) == (20.0, 20.0) and math.isnan(ixe) and math.isnan(iye)

    # |dx0| > 10.0 guard in _measure_centroid_impl (d2x=0.5, sx=14.75 -> dx0=29.5; d2y=10.0, dy0=0.0).
    im3_huge_step = np.array(
        [
            [0.0, 5.0, 0.0],
            [-5.0, 10.0, 24.5],
            [0.0, 5.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert _measure_centroid_impl(im3_huge_step, np.ones((3, 3), dtype=np.float64), 1.0, False) is None

    # 4. Quartic -> quadratic fallback: valid central curvature (d2x > 0, d2y > 0) with negative outer stripe.
    im3_qbad = np.array(
        [
            [-1.0, -2.0, -1.0],
            [6.0, 10.0, 7.0],
            [3.0, 5.0, 4.0],
        ],
        dtype=np.float64,
    )
    var3_qbad = np.full((3, 3), 2.5, dtype=np.float64)
    q_res = _measure_centroid_impl(im3_qbad, var3_qbad, 1.0, False)
    assert q_res is not None
    # Quadratic estimate: sx = 0.5*(7-6) = 0.5, d2x = 20 - 13 = 7; sy = 0.5*(5-(-2)) = 3.5, d2y = 20 - 3 = 17.
    q_dx0, q_dy0 = 0.5 / 7.0, 3.5 / 17.0
    q_vpk = 10.0 + 0.5 * (0.5 * q_dx0 + 3.5 * q_dy0)
    assert q_res[0] == pytest.approx(q_dx0, abs=1e-12)
    assert q_res[1] == pytest.approx(q_dy0, abs=1e-12)
    assert q_res[2] == pytest.approx(_ref_astrom_errors(2.5, 2.5, q_vpk, 0.5, 7.0, 1.0, True), rel=1e-12)
    assert q_res[3] == pytest.approx(_ref_astrom_errors(2.5, 2.5, q_vpk, 3.5, 17.0, 1.0, True), rel=1e-12)
    assert not math.isclose(q_res[2], _ref_astrom_errors(2.5, 2.5, q_vpk, 0.5, 7.0, 1.0, False), rel_tol=1e-3)

    # End-to-end quartic fallback on a full plane with a negative stripe adjacent to a compact peak.
    delta_kernel = np.zeros((3, 3), dtype=np.float64)
    delta_kernel[1, 1] = 1.0
    q_img = np.zeros((25, 25), dtype=np.float64)
    q_img[11:14, 11:14] = im3_qbad
    q_plane = _make_plane(q_img, np.full((25, 25), 2.5, dtype=np.float64))
    qx, qy, qxe, qye = sdss_centroid_pixel(
        q_plane, 12, 12, psf_kernel=delta_kernel, psf_sigma_px=1.0, binmax=1
    )
    assert qx == pytest.approx(12.0 + 0.5 / 7.0, abs=1e-12)
    assert qy == pytest.approx(12.0 + 3.5 / 17.0, abs=1e-12)
    assert math.isfinite(qxe) and qxe > 0.0
    assert math.isfinite(qye) and qye > 0.0

    # 5. Missing variance raises ValueError.
    no_var_plane = _make_plane(pos_data, None)
    with pytest.raises(ValueError, match="variance"):
        sdss_centroid_pixel(no_var_plane, 20, 20, psf_kernel=kernel_15, psf_sigma_px=psf_sigma)


def test_sdss_centroid_checker_shift_and_footprint_bounds() -> None:
    """Verify CentroidChecker ``max_shift``, ``max_shift=0.0``, and non-zero-origin ``fp_bounds_global``."""
    psf_sigma = 1.8
    kernel = _gaussian_kernel(7, psf_sigma)
    # Place true source 1.15 px away from supplied peak (30, 30) so refinement shifts cleanly > 1.0 px.
    cx, cy = 31.15, 30.25
    origin_i, origin_j = -125, 47
    data = _gaussian_image(70, 70, cx=cx, cy=cy, flux=5000.0, sigma_x=2.0)
    var = np.full_like(data, 4.0)
    plane = _make_plane(data, var, origin_i=origin_i, origin_j=origin_j)

    # Baseline with generous max_shift: refined centroid moves toward (cx, cy).
    base_x, base_y, base_xe, base_ye = sdss_centroid_pixel(
        plane, 30, 30, psf_kernel=kernel, psf_sigma_px=psf_sigma, max_shift=5.0
    )
    shift = math.hypot(base_x - 30.0, base_y - 30.0)
    assert shift > 0.8
    assert abs(base_x - cx) < 0.1
    assert math.isfinite(base_xe) and base_xe > 0.0
    assert math.isfinite(base_ye) and base_ye > 0.0

    # Tight max_shift resets (x_c, y_c) to peak while leaving (x_err, y_err) untouched.
    rx, ry, rxe, rye = sdss_centroid_pixel(
        plane, 30, 30, psf_kernel=kernel, psf_sigma_px=psf_sigma, max_shift=0.5
    )
    assert (rx, ry) == (30.0, 30.0)
    assert rxe == pytest.approx(base_xe, abs=1e-12)
    assert rye == pytest.approx(base_ye, abs=1e-12)

    # max_shift=0.0 disables the shift cap completely.
    ux, uy, uxe, uye = sdss_centroid_pixel(
        plane, 30, 30, psf_kernel=kernel, psf_sigma_px=psf_sigma, max_shift=0.0
    )
    assert (ux, uy) == pytest.approx((base_x, base_y), abs=1e-12)
    assert (uxe, uye) == pytest.approx((base_xe, base_ye), abs=1e-12)

    # fp_bounds_global including refined centroid (in global visit-pointing coordinates) keeps refined result.
    inside_bounds = (29 + origin_i, 32 + origin_i, 29 + origin_j, 31 + origin_j)
    gx, gy, gxe, gye = sdss_centroid_pixel(
        plane,
        30,
        30,
        psf_kernel=kernel,
        psf_sigma_px=psf_sigma,
        max_shift=5.0,
        fp_bounds_global=inside_bounds,
    )
    assert (gx, gy) == pytest.approx((base_x, base_y), abs=1e-12)
    assert (gxe, gye) == pytest.approx((base_xe, base_ye), abs=1e-12)

    # fp_bounds_global excluding refined centroid (global [30+origin_i, 30+origin_i] => local [29.5, 30.5])
    # resets (x_c, y_c) to peak while leaving (x_err, y_err) untouched.
    outside_bounds = (30 + origin_i, 30 + origin_i, 30 + origin_j, 30 + origin_j)
    ox, oy, oxe, oye = sdss_centroid_pixel(
        plane,
        30,
        30,
        psf_kernel=kernel,
        psf_sigma_px=psf_sigma,
        max_shift=5.0,
        fp_bounds_global=outside_bounds,
    )
    assert (ox, oy) == (30.0, 30.0)
    assert oxe == pytest.approx(base_xe, abs=1e-12)
    assert oye == pytest.approx(base_ye, abs=1e-12)


@pytest.mark.parametrize("rotation", [0.0, 30.0, 45.0, 90.0])
def test_propagate_pixel_covariance_boresight_exact_rotation(rotation: float) -> None:
    """Verify exact boresight rotation identities, Cauchy-Schwarz, and isotropic zero covariance."""
    plane = _make_plane(np.zeros((4, 4), dtype=np.float64), None, rotation=rotation)
    ps = plane.pixel_scale
    theta = math.radians(rotation)
    sin_t, cos_t = math.sin(theta), math.cos(theta)
    x_err, y_err = 0.1, 0.3

    ra, dec, ra_err, dec_err, ra_dec_cov = propagate_pixel_covariance_to_sky(plane, 0.0, 0.0, x_err, y_err)
    assert ra == pytest.approx(180.0, abs=1e-12)
    assert dec == pytest.approx(0.0, abs=1e-12)
    assert ra_err == pytest.approx(ps * math.hypot(cos_t * x_err, sin_t * y_err), rel=1e-12, abs=1e-13)
    assert dec_err == pytest.approx(ps * math.hypot(sin_t * x_err, cos_t * y_err), rel=1e-12, abs=1e-13)
    assert ra_dec_cov == pytest.approx(
        ps * ps * sin_t * cos_t * (y_err * y_err - x_err * x_err),
        abs=1e-13,
    )
    assert abs(ra_dec_cov) < ra_err * dec_err

    _, _, ra_err_iso, dec_err_iso, cov_iso = propagate_pixel_covariance_to_sky(plane, 0.0, 0.0, 0.25, 0.25)
    assert ra_err_iso == pytest.approx(ps * 0.25, abs=1e-13)
    assert dec_err_iso == pytest.approx(ps * 0.25, abs=1e-13)
    assert cov_iso == pytest.approx(0.0, abs=1e-13)


def test_propagate_pixel_covariance_high_dec_and_off_boresight_jacobian() -> None:
    """Verify high-Dec off-boresight covariance matches finite-difference tangent-plane Jacobian."""
    plane = _make_plane(
        np.zeros((8, 8), dtype=np.float64),
        None,
        dec0=70.0,
        origin_i=250,
        origin_j=-180,
        rotation=37.0,
    )
    x_c, y_c = 3.4, 2.7
    x_err, y_err = 0.12, 0.29
    ra, dec, ra_err, dec_err, ra_dec_cov = propagate_pixel_covariance_to_sky(plane, x_c, y_c, x_err, y_err)
    assert abs(dec) >= 60.0

    h = 1e-3
    cos_dec = math.cos(math.radians(dec))

    def _fd_col(dx: float, dy: float) -> tuple[float, float]:
        ra_p, dec_p = plane.pixel_to_sky(x_c + dx, y_c + dy)
        ra_m, dec_m = plane.pixel_to_sky(x_c - dx, y_c - dy)
        d_ra_deg = ((float(ra_p) - float(ra_m) + 180.0) % 360.0) - 180.0
        d_dec_deg = float(dec_p) - float(dec_m)
        return (d_ra_deg * cos_dec * 3600.0 / (2.0 * h), d_dec_deg * 3600.0 / (2.0 * h))

    j00, j10 = _fd_col(h, 0.0)
    j01, j11 = _fd_col(0.0, h)
    jac_fd = np.array([[j00, j01], [j10, j11]], dtype=np.float64)
    cov_fd = jac_fd @ np.diag([x_err * x_err, y_err * y_err]) @ jac_fd.T

    assert ra_err == pytest.approx(math.sqrt(float(cov_fd[0, 0])), rel=1e-6)
    assert dec_err == pytest.approx(math.sqrt(float(cov_fd[1, 1])), rel=1e-6)
    assert ra_dec_cov == pytest.approx(float(cov_fd[0, 1]), rel=1e-6)
    # Confirm ra_err is sigma(dRA * cos(Dec)), not inflated by 1 / cos(Dec).
    assert ra_err < 0.5 * (math.hypot(j00 * x_err, j01 * y_err) / cos_dec)


@pytest.mark.parametrize(
    ("x_err", "y_err"),
    [(math.nan, 0.1), (0.1, math.nan), (math.inf, 0.1), (0.1, -math.inf)],
)
def test_propagate_pixel_covariance_nan_errors(x_err: float, y_err: float) -> None:
    """Verify non-finite pixel errors return finite sky coordinates and NaN covariance entries."""
    plane = _make_plane(np.zeros((6, 6), dtype=np.float64), None, rotation=22.0, origin_i=15, origin_j=-8)
    ref_ra, ref_dec = plane.pixel_to_sky(2.5, 3.25)
    ra, dec, ra_err, dec_err, ra_dec_cov = propagate_pixel_covariance_to_sky(plane, 2.5, 3.25, x_err, y_err)
    assert math.isfinite(ra) and math.isfinite(dec)
    assert ra == pytest.approx(float(ref_ra), abs=1e-12)
    assert dec == pytest.approx(float(ref_dec), abs=1e-12)
    assert math.isnan(ra_err) and math.isnan(dec_err) and math.isnan(ra_dec_cov)
