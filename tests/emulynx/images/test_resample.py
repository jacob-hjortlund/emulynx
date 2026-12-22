"""Unit tests for the 2D separable Lanczos3 image and variance resampler."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from emulynx.images._resample import (
    LANCZOS3_BORDER_PX,
    lanczos3_resample,
    lanczos3_resample_with_variance,
)


def _reference_lanczos3_point(
    image: NDArray[np.float64],
    variance: NDArray[np.float64],
    j: float,
    i: float,
) -> tuple[float, float]:
    """Evaluate exact zero-padded Lanczos3 image and normalized-L3^2 variance at one point."""
    ny, nx = image.shape
    j0 = math.floor(j)
    i0 = math.floor(i)
    fy = j - j0
    fx = i - i0

    wy = np.array(
        [
            float(np.sinc(fy - d) * np.sinc((fy - d) / 3.0)) if abs(fy - d) < 3.0 else 0.0
            for d in range(-2, 4)
        ],
        dtype=np.float64,
    )
    wx = np.array(
        [
            float(np.sinc(fx - d) * np.sinc((fx - d) / 3.0)) if abs(fx - d) < 3.0 else 0.0
            for d in range(-2, 4)
        ],
        dtype=np.float64,
    )
    wy /= wy.sum()
    wx /= wx.sum()
    wy_var = (wy * wy) / np.sum(wy * wy)
    wx_var = (wx * wx) / np.sum(wx * wx)

    img_val = 0.0
    var_val = 0.0
    for a, dy in enumerate(range(-2, 4)):
        jj = j0 + dy
        if jj < 0 or jj >= ny:
            continue
        for b, dx in enumerate(range(-2, 4)):
            ii = i0 + dx
            if ii < 0 or ii >= nx:
                continue
            img_val += float(wy[a] * wx[b] * image[jj, ii])
            var_val += float(wy_var[a] * wx_var[b] * variance[jj, ii])
    return img_val, var_val


def _rotated_grid(
    ny: int,
    nx: int,
    angle_deg: float,
    *,
    center: tuple[float, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build inverse-sampled (j, i) coordinates rotating an image by angle_deg."""
    cy, cx = ((ny - 1) / 2.0, (nx - 1) / 2.0) if center is None else center
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    dy = yy - cy
    dx = xx - cx
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    # Inverse rotation maps output pixel (dy, dx) back to input coordinates.
    j_coords = cy + dy * cos_t - dx * sin_t
    i_coords = cx + dy * sin_t + dx * cos_t
    return j_coords, i_coords


def test_lanczos3_integer_identity() -> None:
    """Resampling at integer coordinates is exact and preserves constant interiors."""
    rng = np.random.default_rng(1301)
    ny, nx = 21, 25
    image = rng.normal(loc=0.0, scale=10.0, size=(ny, nx))
    yy, xx = np.indices((ny, nx), dtype=np.float64)

    out = lanczos3_resample(image, yy, xx)
    assert out.flags.writeable is False
    np.testing.assert_allclose(out, image, atol=1e-13, rtol=0.0)

    # Bright 1e6 peak must have exact zero leakage onto adjacent zero pixels.
    peak = np.zeros((ny, nx), dtype=np.float64)
    peak[ny // 2, nx // 2] = 1e6
    out_peak = lanczos3_resample(peak, yy, xx)
    np.testing.assert_allclose(out_peak, peak, atol=1e-13, rtol=0.0)
    np.testing.assert_array_equal(out_peak[peak == 0.0], 0.0)

    # Sub-epsilon negative coordinates round frac to 1.0 (j0=-1, j - j0 == 1.0).
    peak_edge = np.zeros((ny, nx), dtype=np.float64)
    peak_edge[0, 0] = 1e6
    peak_edge[0, nx // 2] = 1e6
    j_edge = np.full(nx, -1e-17, dtype=np.float64)
    i_edge = np.arange(nx, dtype=np.float64)
    i_edge[0] = -1e-17
    out_edge = lanczos3_resample(peak_edge, j_edge, i_edge)
    np.testing.assert_array_equal(out_edge, peak_edge[0])

    const_val = -7.25
    const_img = np.full((25, 25), const_val, dtype=np.float64)
    j_frac = yy[4:-4, 4:-4] + 0.37
    i_frac = xx[4:-4, 4:-4] - 0.61
    out_const = lanczos3_resample(const_img, j_frac, i_frac)
    np.testing.assert_allclose(out_const, const_val, atol=1e-13, rtol=0.0)


@pytest.mark.parametrize(
    ("shift_yx", "angle_deg"),
    [
        ((0.37, -0.61), 0.0),
        ((0.0, 0.0), 35.0),
        ((0.37, -0.61), 35.0),
    ],
)
def test_lanczos3_flux_conservation_and_subpixel_shift(
    shift_yx: tuple[float, float],
    angle_deg: float,
) -> None:
    """Shifting and rotating a sigma=2 px Gaussian conserves flux and centroid."""
    ny, nx = 41, 41
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    src_y, src_x = cy + 3.0, cx - 2.0
    sigma = 2.0
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    image = 100.0 * np.exp(-0.5 * ((yy - src_y) ** 2 + (xx - src_x) ** 2) / sigma**2)
    src_flux = float(image.sum())

    dy_shift, dx_shift = shift_yx
    j_rot, i_rot = _rotated_grid(ny, nx, angle_deg, center=(cy, cx))
    j_coords = j_rot - dy_shift
    i_coords = i_rot - dx_shift

    out = lanczos3_resample(image, j_coords, i_coords)
    out_flux = float(out.sum())
    assert abs(out_flux - src_flux) / src_flux < 1e-4

    # Forward transform of (src_y + dy_shift, src_x + dx_shift) around (cy, cx).
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    sy = src_y + dy_shift - cy
    sx = src_x + dx_shift - cx
    exp_y = cy + sy * cos_t + sx * sin_t
    exp_x = cx - sy * sin_t + sx * cos_t

    got_y = float(np.sum(yy * out) / out_flux)
    got_x = float(np.sum(xx * out) / out_flux)
    assert math.hypot(got_y - exp_y, got_x - exp_x) < 0.025


def test_lanczos3_arbitrary_oob_zero_masking() -> None:
    """Far-OOB coordinates return exact 0.0 and partial edges match zero-padding."""
    rng = np.random.default_rng(1302)
    image = rng.normal(size=(15, 17))
    variance = rng.uniform(0.5, 5.0, size=image.shape)

    far_j = np.array([-50.3, 500.7, -3.5, 17.5, -10.0, 25.0], dtype=np.float64)
    far_i = np.array([4.2, 8.1, 8.1, 8.1, -10.0, 25.0], dtype=np.float64)
    img_oob, var_oob = lanczos3_resample_with_variance(image, variance, far_j, far_i)
    np.testing.assert_array_equal(img_oob, 0.0)
    np.testing.assert_array_equal(var_oob, 0.0)

    # 45-degree rotated corners extending well past the 3 px border evaluate to 0.0.
    j_rot, i_rot = _rotated_grid(image.shape[0], image.shape[1], 45.0)
    corner_mask = (
        (j_rot <= -3.0) | (j_rot >= image.shape[0] + 2.0) | (i_rot <= -3.0) | (i_rot >= image.shape[1] + 2.0)
    )
    assert bool(np.any(corner_mask))
    rot_img, rot_var = lanczos3_resample_with_variance(image, variance, j_rot, i_rot)
    assert bool(np.all(np.isfinite(rot_img)))
    assert bool(np.all(np.isfinite(rot_var)))
    np.testing.assert_array_equal(rot_img[corner_mask], 0.0)
    np.testing.assert_array_equal(rot_var[corner_mask], 0.0)

    # Partial-overlap edge pixels treat out-of-bounds taps strictly as 0.0.
    edge_j = np.array([-1.4, -0.3, 0.25, 14.3, 15.8, 0.4, 14.7], dtype=np.float64)
    edge_i = np.array([5.2, 5.2, -0.7, 16.4, 16.2, 17.6, -1.2], dtype=np.float64)
    edge_img, edge_var = lanczos3_resample_with_variance(image, variance, edge_j, edge_i)
    for k in range(edge_j.size):
        ref_img, ref_var = _reference_lanczos3_point(image, variance, float(edge_j[k]), float(edge_i[k]))
        np.testing.assert_allclose(edge_img[k], ref_img, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(edge_var[k], ref_var, atol=1e-13, rtol=1e-13)


def test_lanczos3_variance_non_negative_and_constant_background() -> None:
    """Variance stays non-negative near bright cores, preserves flat t, and matches reference."""
    rng = np.random.default_rng(1303)
    ny, nx = 31, 31
    image = rng.normal(scale=1.0, size=(ny, nx))
    variance = rng.uniform(0.1, 20.0, size=(ny, nx))

    yy, xx = np.indices((ny, nx), dtype=np.float64)
    j_frac = yy + 0.37
    i_frac = xx - 0.61
    img_only = lanczos3_resample(image, j_frac, i_frac)
    img_both, var_both = lanczos3_resample_with_variance(image, variance, j_frac, i_frac)
    assert img_both.flags.writeable is False
    assert var_both.flags.writeable is False
    np.testing.assert_array_equal(img_both, img_only)

    # Flat variance background preserves t identically across shifts and rotations.
    flat_t = 25.0
    flat_var = np.full((ny, nx), flat_t, dtype=np.float64)
    for j_coords, i_coords in (
        (yy + 0.37, xx - 0.61),
        (yy + 0.5, xx + 0.5),
        _rotated_grid(ny, nx, 35.0),
    ):
        _, warped_flat = lanczos3_resample_with_variance(image, flat_var, j_coords, i_coords)
        interior = (
            (j_coords >= LANCZOS3_BORDER_PX)
            & (j_coords <= ny - 1 - LANCZOS3_BORDER_PX)
            & (i_coords >= LANCZOS3_BORDER_PX)
            & (i_coords <= nx - 1 - LANCZOS3_BORDER_PX)
        )
        assert bool(np.any(interior))
        np.testing.assert_allclose(warped_flat[interior], flat_t, atol=1e-12, rtol=0.0)

    # Steep 1e6 core triggers negative image ringing while variance remains >= 0 everywhere.
    bright = np.zeros((ny, nx), dtype=np.float64)
    bright[ny // 2, nx // 2] = 1e6
    bright_var = bright + 10.0
    w_bright, w_bright_var = lanczos3_resample_with_variance(bright, bright_var, yy + 0.5, xx + 0.5)
    assert float(w_bright.min()) < 0.0
    assert bool(np.all(w_bright_var >= 0.0))

    # Zero variance stays identically zero everywhere.
    _, w_zero_var = lanczos3_resample_with_variance(bright, np.zeros_like(bright), yy + 0.5, xx + 0.5)
    np.testing.assert_array_equal(w_zero_var, 0.0)

    # Randomized 2D grid agrees with explicit double sum over normalized L3^2 weights.
    pts_j = rng.uniform(-2.0, ny + 1.0, size=(4, 6))
    pts_i = rng.uniform(-2.0, nx + 1.0, size=(4, 6))
    got_img, got_var = lanczos3_resample_with_variance(image, variance, pts_j, pts_i)
    for idx in np.ndindex(pts_j.shape):
        ref_img, ref_var = _reference_lanczos3_point(image, variance, float(pts_j[idx]), float(pts_i[idx]))
        np.testing.assert_allclose(got_img[idx], ref_img, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(got_var[idx], ref_var, atol=1e-13, rtol=1e-13)


def test_lanczos3_empty_and_shape_validation() -> None:
    """Empty images return zero arrays; mismatched shapes raise ValueError."""
    j_pts = np.array([[0.5, 1.5]], dtype=np.float64)
    i_pts = np.array([[0.5, 1.5]], dtype=np.float64)

    empty_img = np.zeros((0, 5), dtype=np.float64)
    res_img, res_var = lanczos3_resample_with_variance(empty_img, empty_img, j_pts, i_pts)
    assert res_img.shape == j_pts.shape
    assert res_var.shape == j_pts.shape
    assert res_img.flags.writeable is False
    assert res_var.flags.writeable is False
    np.testing.assert_array_equal(res_img, 0.0)
    np.testing.assert_array_equal(res_var, 0.0)

    img = np.ones((5, 5), dtype=np.float64)

    with pytest.raises(ValueError, match="2D"):
        lanczos3_resample(np.ones(5, dtype=np.float64), j_pts, i_pts)
    with pytest.raises(ValueError, match="shape"):
        lanczos3_resample(img, j_pts, np.array([0.5], dtype=np.float64))
    with pytest.raises(ValueError, match="variance"):
        lanczos3_resample_with_variance(img, np.ones((4, 5), dtype=np.float64), j_pts, i_pts)
