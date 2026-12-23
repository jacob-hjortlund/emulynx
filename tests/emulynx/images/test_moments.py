"""Tests for shared iterative Gaussian-weighted adaptive moments."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx import PSFGridSpec
from emulynx.images._moments import measure_adaptive_moments, measure_psf_trace_sigma

from .conftest import DipolePSFModel, EllipticalPSFModel


def _make_rotated_obstable(rotation_deg: float, *, pixel_scale: float = 0.2) -> ObsTable:
    """Build a single-visit ObsTable with the requested rotation and pixel scale."""
    table = pd.DataFrame(
        {
            "ra": [180.0],
            "dec": [0.0],
            "time": [60000.0],
            "filter": ["r"],
            "rotation": [rotation_deg],
        }
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="moments_test_survey")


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


def test_adaptive_moments_circular_and_elliptical_gaussian() -> None:
    """Recover moments and trace sigma for a rotated elliptical Gaussian and an even-sized stamp."""
    pixel_scale = 0.2
    sigma_x_px, sigma_y_px, pa_deg = 1.2, 2.4, 37.0
    obs = _make_rotated_obstable(pa_deg, pixel_scale=pixel_scale)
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
    obs = _make_rotated_obstable(37.0, pixel_scale=pixel_scale)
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
    """Pathological stamps return deterministic isotropic finite positive-definite fallback moments."""
    zeros = np.zeros((15, 15), dtype=np.float64)
    assert measure_adaptive_moments(zeros) == (0.0, 0.0, 1.0, 1.0, 0.0)
    assert measure_psf_trace_sigma(zeros) == pytest.approx(1.0, rel=1e-12)

    antisym = np.zeros((15, 15), dtype=np.float64)
    antisym[:, :7] = -1.0
    antisym[:, 8:] = 1.0
    assert measure_adaptive_moments(antisym) == (0.0, 0.0, 1.0, 1.0, 0.0)

    negative = -_gaussian_stamp(15, 15, 2.0)
    neg_s1 = float(np.sum(negative))
    neg_s2 = float(np.sum(negative * negative))
    neg_sig2 = max((neg_s1 * neg_s1 / neg_s2) / (4.0 * math.pi), 1e-4)
    neg_res = measure_adaptive_moments(negative)
    assert neg_res == pytest.approx((0.0, 0.0, neg_sig2, neg_sig2, 0.0), rel=1e-12)
    assert measure_psf_trace_sigma(negative) == pytest.approx(math.sqrt(neg_sig2), rel=1e-12)

    delta = np.zeros((15, 15), dtype=np.float64)
    delta[7, 7] = 1.0
    delta_sig2 = max(1.0 / (4.0 * math.pi), 1e-4)
    delta_res = measure_adaptive_moments(delta)
    assert delta_res == pytest.approx((0.0, 0.0, delta_sig2, delta_sig2, 0.0), rel=1e-12)

    ridge = np.eye(15, dtype=np.float64)
    ridge_sig2 = max(15.0 / (4.0 * math.pi), 1e-4)
    ridge_res = measure_adaptive_moments(ridge)
    assert ridge_res == pytest.approx((0.0, 0.0, ridge_sig2, ridge_sig2, 0.0), rel=1e-12)

    for res in (neg_res, delta_res, ridge_res):
        assert all(math.isfinite(v) for v in res)
        assert res[2] > 0.0 and res[3] > 0.0 and res[2] * res[3] > res[4] ** 2


@pytest.mark.parametrize(
    "bad_stamp",
    [
        np.ones(9, dtype=np.float64),
        np.empty((0, 5), dtype=np.float64),
        np.array([[1.0, np.nan], [0.0, 0.0]], dtype=np.float64),
        np.array([[1.0, np.inf], [0.0, 0.0]], dtype=np.float64),
    ],
)
def test_adaptive_moments_rejects_invalid_stamps(bad_stamp: np.ndarray) -> None:
    """Reject non-2D, empty, or non-finite stamps with ValueError."""
    with pytest.raises(ValueError):
        measure_adaptive_moments(bad_stamp)
