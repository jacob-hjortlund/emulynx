"""Tests for shared iterative Gaussian-weighted adaptive moments."""

from __future__ import annotations

import math

import numpy as np
import pytest

from emulynx import GaussianPSFModel, PSFGridSpec
from emulynx.images._moments import (
    _fallback_moments,
    detector_moments_to_sky,
    measure_adaptive_moments,
    measure_psf_trace_sigma,
    psf_det_sigma_px,
)

from .conftest import DipolePSFModel, EllipticalPSFModel, _make_seeing_obstable


def _gaussian_stamp(ny: int, nx: int, sigma_px: float, *, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """Render a unit-normalized circular Gaussian centered at ``(cx, cy)`` relative to stamp center."""
    x = np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1) - cx
    y = np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1) - cy
    arg = -0.5 * ((x[None, :] ** 2 + y[:, None] ** 2) / (sigma_px * sigma_px))
    img = np.exp(arg)
    return np.asarray(img / np.sum(img), dtype=np.float64)


@pytest.mark.parametrize("sigma_px", [0.9, 1.5, 3.0])
def test_adaptive_moments_circular_gaussian(sigma_px: float) -> None:
    """Recover centroid, second moments, and trace sigma for circular Gaussians."""
    stamp = _gaussian_stamp(35, 35, sigma_px)
    cx, cy, ixx, iyy, ixy = measure_adaptive_moments(stamp)
    # At sigma=0.9 px point-sampled, W*I has sigma_eff=0.64 px so the discrete fixed point
    # sits ~2.3% below 0.9**2 due to Nyquist aliasing (pixel-convolved sigma=0.9 is < 1%).
    rtol = 2.5e-2 if sigma_px < 1.5 else 1e-2
    expected_var = sigma_px * sigma_px

    assert abs(cx) < 1e-4
    assert abs(cy) < 1e-4
    assert ixx == pytest.approx(expected_var, rel=rtol)
    assert iyy == pytest.approx(expected_var, rel=rtol)
    assert abs(ixy) < 1e-4
    assert measure_psf_trace_sigma(stamp) == pytest.approx(sigma_px, rel=min(rtol, 1.5e-2))


def test_adaptive_moments_tight_convergence_and_max_shift_clamp() -> None:
    """Converge tightly before max_iter on sigma=3 px and clamp centroids exceeding max_shift."""
    stamp_3px = _gaussian_stamp(31, 31, 3.0)
    cx, cy, ixx, iyy, ixy = measure_adaptive_moments(stamp_3px)
    assert abs(cx) < 1e-10 and abs(cy) < 1e-10 and abs(ixy) < 1e-10
    assert ixx == pytest.approx(9.0, rel=1e-5)
    assert iyy == pytest.approx(9.0, rel=1e-5)
    assert measure_psf_trace_sigma(stamp_3px) == pytest.approx(3.0, rel=1e-5)

    shifted = _gaussian_stamp(35, 35, 2.0, cx=6.0, cy=-5.0)
    scx, scy, sixx, siyy, sixy = measure_adaptive_moments(shifted, max_shift=4.0)
    assert scx == pytest.approx(4.0, abs=1e-12)
    assert scy == pytest.approx(-4.0, abs=1e-12)
    assert all(math.isfinite(v) for v in (scx, scy, sixx, siyy, sixy))
    assert sixx > 0.0 and siyy > 0.0 and sixx * siyy > sixy * sixy


def test_adaptive_moments_elliptical_even_and_pixel_convolved() -> None:
    """Recover moments and trace sigma for a rotated elliptical Gaussian and an even-sized stamp."""
    pixel_scale = 0.2
    sigma_x_px, sigma_y_px, pa_deg = 1.2, 2.4, 37.0
    obs = _make_seeing_obstable(pixel_scale=pixel_scale, rotation_deg=pa_deg)
    model = EllipticalPSFModel(
        obs,
        sigma_x_arcsec=sigma_x_px * pixel_scale,
        sigma_y_arcsec=sigma_y_px * pixel_scale,
    )
    spec = PSFGridSpec(
        shape=(35, 35),
        pixel_scale=pixel_scale,
        oversampling=1,
        convolve_pixel=False,
        rotation=0.0,
    )
    stamp = model.render(0, spec)
    cx, cy, ixx, iyy, ixy = measure_adaptive_moments(stamp)
    exp_ixx, exp_iyy, exp_ixy = (m / (pixel_scale * pixel_scale) for m in model.adaptive_moments(0))
    exp_trace = math.sqrt(0.5 * (sigma_x_px**2 + sigma_y_px**2))

    assert abs(cx) < 1e-4
    assert abs(cy) < 1e-4
    assert ixx == pytest.approx(exp_ixx, rel=1e-2)
    assert iyy == pytest.approx(exp_iyy, rel=1e-2)
    assert ixy == pytest.approx(exp_ixy, rel=1e-2)
    assert measure_psf_trace_sigma(stamp) == pytest.approx(exp_trace, rel=1e-2)

    even_stamp = _gaussian_stamp(34, 34, 1.5)
    ecx, ecy, eixx, eiyy, eixy = measure_adaptive_moments(even_stamp)
    assert abs(ecx) < 1e-4
    assert abs(ecy) < 1e-4
    assert eixx == pytest.approx(2.25, rel=1e-2)
    assert eiyy == pytest.approx(2.25, rel=1e-2)
    assert abs(eixy) < 1e-4

    # Pixel-convolved sigma=0.9 px adds 1/12 px^2 variance and stays well within 1%.
    conv_model = EllipticalPSFModel(obs, sigma_x_arcsec=0.9 * pixel_scale, sigma_y_arcsec=0.9 * pixel_scale)
    conv_spec = PSFGridSpec(
        shape=(35, 35), pixel_scale=pixel_scale, oversampling=1, convolve_pixel=True, rotation=0.0
    )
    _, _, cixx, ciyy, cixy = measure_adaptive_moments(conv_model.render(0, conv_spec))
    expected_conv_var = 0.9 * 0.9 + 1.0 / 12.0
    assert cixx == pytest.approx(expected_conv_var, rel=1e-2)
    assert ciyy == pytest.approx(expected_conv_var, rel=1e-2)
    assert abs(cixy) < 1e-4


@pytest.mark.parametrize("kind", ["elliptical", "dipole"])
def test_adaptive_moments_subpixel_shift_and_dipole_invariance(kind: str) -> None:
    """Shift invariance holds for elliptical and odd-parity dipole PSFs with unclipped negative wings."""
    pixel_scale = 0.2
    shift_px = (0.7, -1.2)
    obs = _make_seeing_obstable(pixel_scale=pixel_scale, rotation_deg=37.0)
    if kind == "elliptical":
        model: EllipticalPSFModel | DipolePSFModel = EllipticalPSFModel(
            obs,
            sigma_x_arcsec=1.2 * pixel_scale,
            sigma_y_arcsec=2.4 * pixel_scale,
        )
    else:
        model = DipolePSFModel(
            obs,
            sigma_arcsec=0.35,
            lobe_offset_arcsec=0.45,
            lobe_amp=0.25,
            neg_ring_amp=0.04,
            fixed_half_width=17,
        )

    spec0 = PSFGridSpec(
        shape=(35, 35),
        pixel_scale=pixel_scale,
        oversampling=1,
        convolve_pixel=False,
        center_offset=(0.0, 0.0),
        rotation=0.0,
    )
    spec1 = PSFGridSpec(
        shape=(35, 35),
        pixel_scale=pixel_scale,
        oversampling=1,
        convolve_pixel=False,
        center_offset=(shift_px[0] * pixel_scale, shift_px[1] * pixel_scale),
        rotation=0.0,
    )
    stamp0 = model.render(0, spec0)
    stamp1 = model.render(0, spec1)
    cx0, cy0, ixx0, iyy0, ixy0 = measure_adaptive_moments(stamp0)
    cx1, cy1, ixx1, iyy1, ixy1 = measure_adaptive_moments(stamp1)
    trace0 = measure_psf_trace_sigma(stamp0)
    trace1 = measure_psf_trace_sigma(stamp1)

    assert cx1 - cx0 == pytest.approx(shift_px[0], abs=1e-2)
    assert cy1 - cy0 == pytest.approx(shift_px[1], abs=1e-2)
    assert ixx1 == pytest.approx(ixx0, rel=1e-2)
    assert iyy1 == pytest.approx(iyy0, rel=1e-2)
    assert ixy1 == pytest.approx(ixy0, rel=1e-2)
    assert trace1 == pytest.approx(trace0, rel=1e-2)

    if kind == "dipole":
        assert float(stamp0.min()) < 0.0
        assert float(stamp1.min()) < 0.0
        clipped_trace = measure_psf_trace_sigma(np.maximum(stamp0, 0.0))
        assert clipped_trace > trace0
        assert (clipped_trace - trace0) / trace0 > 1e-4


def test_adaptive_moments_effective_area_fallback() -> None:
    """Pathological, undersampled, and unconverged stamps return finite PD effective-area fallback."""
    zeros = np.zeros((15, 15), dtype=np.float64)
    assert measure_adaptive_moments(zeros) == (0.0, 0.0, 1.0, 1.0, 0.0)
    assert measure_psf_trace_sigma(zeros) == pytest.approx(1.0, rel=1e-12)

    delta = np.zeros((15, 15), dtype=np.float64)
    delta[7, 7] = 1.0
    delta_sig2 = max(1.0 / (4.0 * math.pi), 1e-4)
    delta_res = measure_adaptive_moments(delta)
    assert delta_res == pytest.approx((0.0, 0.0, delta_sig2, delta_sig2, 0.0), rel=1e-12)

    ridge = np.eye(15, dtype=np.float64)
    ridge_sig2 = max(15.0 / (4.0 * math.pi), 1e-4)
    ridge_res = measure_adaptive_moments(ridge)
    assert ridge_res == pytest.approx((0.0, 0.0, ridge_sig2, ridge_sig2, 0.0), rel=1e-12)

    # Undersampled pixel-integrated Gaussian (sigma=0.6 px) returns clean effective-area fallback (> 0.5 px).
    pixel_scale = 0.2
    under_model = EllipticalPSFModel(
        _make_seeing_obstable(pixel_scale=pixel_scale),
        sigma_x_arcsec=0.6 * pixel_scale,
        sigma_y_arcsec=0.6 * pixel_scale,
    )
    under_spec = PSFGridSpec(
        shape=(31, 31), pixel_scale=pixel_scale, oversampling=1, convolve_pixel=True, rotation=0.0
    )
    under_stamp = under_model.render(0, under_spec)
    under_res = measure_adaptive_moments(under_stamp)
    assert under_res == pytest.approx(_fallback_moments(under_stamp), rel=1e-12)
    assert measure_psf_trace_sigma(under_stamp) > 0.5

    # Exhausting max_iter without reaching tol falls back cleanly rather than returning unconverged state.
    unconv_stamp = _gaussian_stamp(31, 31, 2.0, cx=1.5, cy=-1.0)
    unconv_res = measure_adaptive_moments(unconv_stamp, max_iter=1)
    assert unconv_res == pytest.approx(_fallback_moments(unconv_stamp), rel=1e-12)

    for res in (delta_res, ridge_res, under_res, unconv_res):
        assert all(math.isfinite(v) for v in res)
        assert res[2] > 0.0 and res[3] > 0.0 and res[2] * res[3] > res[4] ** 2


@pytest.mark.parametrize(
    "bad_stamp",
    [
        np.ones(9, dtype=np.float64),
        np.empty((0, 5), dtype=np.float64),
        np.array([[1.0, np.nan], [0.0, 0.0]], dtype=np.float64),
    ],
)
def test_adaptive_moments_rejects_invalid_stamps(bad_stamp: np.ndarray) -> None:
    """Reject non-2D, empty, or NaN stamps with ValueError."""
    with pytest.raises(ValueError):
        measure_adaptive_moments(bad_stamp)


def test_adaptive_moments_fallback_on_failure_false_returns_nans() -> None:
    """Failure cases return 5 NaNs when fallback_on_failure=False and match PR 13 when True."""
    pixel_scale = 0.2
    under_model = EllipticalPSFModel(
        _make_seeing_obstable(pixel_scale=pixel_scale),
        sigma_x_arcsec=0.6 * pixel_scale,
        sigma_y_arcsec=0.6 * pixel_scale,
    )
    under_spec = PSFGridSpec(
        shape=(31, 31), pixel_scale=pixel_scale, oversampling=1, convolve_pixel=True, rotation=0.0
    )
    delta = np.zeros((15, 15), dtype=np.float64)
    delta[7, 7] = 1.0

    failing_cases: list[tuple[np.ndarray, int, float, bool]] = [
        (_gaussian_stamp(35, 35, 2.0, cx=6.0, cy=-5.0), 100, 4.0, True),
        (np.zeros((15, 15), dtype=np.float64), 100, 4.0, False),
        (delta, 100, 4.0, False),
        (np.eye(15, dtype=np.float64), 100, 4.0, False),
        (under_model.render(0, under_spec), 100, 4.0, False),
        (_gaussian_stamp(31, 31, 2.0, cx=1.5, cy=-1.0), 1, 4.0, False),
    ]
    for stamp, max_iter, max_shift, is_shift_clamped in failing_cases:
        res_nan = measure_adaptive_moments(
            stamp, max_iter=max_iter, max_shift=max_shift, fallback_on_failure=False
        )
        assert len(res_nan) == 5 and all(math.isnan(v) for v in res_nan)

        res_default = measure_adaptive_moments(stamp, max_iter=max_iter, max_shift=max_shift)
        res_true = measure_adaptive_moments(
            stamp, max_iter=max_iter, max_shift=max_shift, fallback_on_failure=True
        )
        assert res_true == res_default
        assert all(math.isfinite(v) for v in res_true)
        if is_shift_clamped:
            assert res_true[0] == pytest.approx(4.0, abs=1e-12)
            assert res_true[1] == pytest.approx(-4.0, abs=1e-12)
        else:
            assert res_true == pytest.approx(_fallback_moments(stamp), rel=1e-12)

    ellip_model = EllipticalPSFModel(
        _make_seeing_obstable(pixel_scale=pixel_scale, rotation_deg=37.0),
        sigma_x_arcsec=0.24,
        sigma_y_arcsec=0.48,
    )
    ellip_spec = PSFGridSpec(
        shape=(35, 35), pixel_scale=pixel_scale, oversampling=1, convolve_pixel=False, rotation=0.0
    )
    for good_stamp in (_gaussian_stamp(35, 35, 1.5), ellip_model.render(0, ellip_spec)):
        assert measure_adaptive_moments(good_stamp, fallback_on_failure=True) == measure_adaptive_moments(
            good_stamp, fallback_on_failure=False
        )


@pytest.mark.parametrize("rot_deg", [0.0, 37.0, 90.0])
def test_psf_det_sigma_px_circular_and_elliptical(rot_deg: float) -> None:
    """Determinant sigma in pixels matches sqrt(sigma_x * sigma_y) / pixel_scale across rotations."""
    pixel_scale = 0.2
    ellip = EllipticalPSFModel(
        _make_seeing_obstable(pixel_scale=pixel_scale, rotation_deg=rot_deg),
        sigma_x_arcsec=0.24,
        sigma_y_arcsec=0.48,
    )
    assert psf_det_sigma_px(ellip, 0, pixel_scale) == pytest.approx(
        math.sqrt(0.24 * 0.48) / pixel_scale, rel=1e-12
    )

    circ = GaussianPSFModel(_make_seeing_obstable(seeing=0.8, pixel_scale=pixel_scale, rotation_deg=rot_deg))
    expected_circ = (0.8 / (2.0 * math.sqrt(2.0 * math.log(2.0)))) / pixel_scale
    assert psf_det_sigma_px(circ, 0, pixel_scale) == pytest.approx(expected_circ, rel=1e-12)


@pytest.mark.parametrize("rot_deg", [0.0, 30.0, 37.0, 90.0, 135.0])
def test_detector_moments_to_sky_rotation_and_nan(rot_deg: float) -> None:
    """Rotated frame moments map back to celestial moments and non-finite inputs return NaNs."""
    pixel_scale = 0.2
    visit_pa = 37.0
    model = EllipticalPSFModel(
        _make_seeing_obstable(pixel_scale=pixel_scale, rotation_deg=visit_pa),
        sigma_x_arcsec=0.24,
        sigma_y_arcsec=0.48,
    )
    spec = PSFGridSpec(
        shape=(35, 35), pixel_scale=pixel_scale, oversampling=1, convolve_pixel=False, rotation=rot_deg
    )
    _, _, ixx_f, iyy_f, ixy_f = measure_adaptive_moments(model.render(0, spec))
    if rot_deg != visit_pa:
        assert abs(ixy_f) > 0.05

    got = detector_moments_to_sky(ixx_f, iyy_f, ixy_f, pixel_scale=pixel_scale, rotation_deg=rot_deg)
    assert got == pytest.approx(model.adaptive_moments(0), rel=1e-2)

    rad = math.radians(rot_deg)
    rot_inv = np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
    m_det = np.array([[ixx_f, ixy_f], [ixy_f, iyy_f]])
    m_sky = (pixel_scale * pixel_scale) * (rot_inv @ m_det @ rot_inv.T)
    assert got == pytest.approx(
        (float(m_sky[0, 0]), float(m_sky[1, 1]), float(m_sky[0, 1])), rel=1e-13, abs=1e-15
    )

    for bad in ((np.nan, 1.0, 0.0), (1.0, np.nan, 0.0), (1.0, 1.0, np.nan), (np.inf, 1.0, 0.0)):
        out = detector_moments_to_sky(*bad, pixel_scale=pixel_scale, rotation_deg=rot_deg)
        assert len(out) == 3 and all(math.isnan(v) for v in out)
