"""Unit tests for ``emulynx.surveys.lsst.pixel_measurement`` helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from emulynx.surveys.lsst.pixel_measurement import (
    _compute_bbox_size,
    _empty_pixel_measurement_frame,
    _measure_object_moments_sky,
    _resolve_initial_peaks_and_polarity,
)
from emulynx.workspace import _DETECTION_FLOAT_COLUMNS

_EXPECTED_MEAS_DTYPES: dict[str, Any] = {
    **dict.fromkeys(_DETECTION_FLOAT_COLUMNS, np.dtype(np.float64)),
    "bbox_size": pd.Int32Dtype(),
    "psf_chi2": np.dtype(np.float64),
    "psf_ndata": pd.Int32Dtype(),
    "science_flux": np.dtype(np.float64),
    "science_fluxerr": np.dtype(np.float64),
    "template_flux": np.dtype(np.float64),
    "template_fluxerr": np.dtype(np.float64),
    "ra_dec_cov": np.dtype(np.float64),
    "_centroid_x_g": np.dtype(np.float64),
    "_centroid_y_g": np.dtype(np.float64),
}


def _gaussian_kernel(sigma_x: float, sigma_y: float, half_width: int = 5) -> np.ndarray:
    """Build a unit-sum odd 2D Gaussian array on ``[-half_width, half_width]^2``."""
    u = np.arange(-half_width, half_width + 1, dtype=np.float64)
    g = np.exp(-0.5 * ((u[None, :] / sigma_x) ** 2 + (u[:, None] / sigma_y) ** 2))
    return np.asarray(g / float(np.sum(g)), dtype=np.float64)


@pytest.mark.parametrize(
    ("x_g", "y_g", "fp_bounds", "expected"),
    [
        (15.0, 15.0, (10, 20, 10, 20), 10),
        (11.0, 15.0, (10, 20, 10, 20), 18),
        (11.3, 15.0, (10, 20, 10, 20), 18),
        (-5.0, 15.0, (10, 20, 10, 20), 22),
        (10.0, 5.0, (10, 20, 5, 10), 20),
        (10.0, 20.0, (10, 20, 5, 10), 22),
    ],
)
def test_compute_bbox_size_exact_lsst_formula(
    x_g: float,
    y_g: float,
    fp_bounds: tuple[int, int, int, int],
    expected: int,
) -> None:
    """Verify exact ``TransformDiaSourceCatalogTask.computeBBoxSizes`` formula and clamping."""
    fp_min_i, fp_max_i, fp_min_j, fp_max_j = fp_bounds
    got = _compute_bbox_size(x_g, y_g, fp_min_i, fp_max_i, fp_min_j, fp_max_j)
    assert type(got) is int
    assert got == expected


def test_measure_object_moments_sky_edge_and_negation(
    make_lsst_plane: Callable[..., Any],
) -> None:
    """Check celestial moment recovery, bit-identical negation, and ``valid_slices`` border exits."""
    ny, nx = 41, 41
    cx, cy = 20.0, 20.0
    sig_x, sig_y = 2.0, 1.2
    rotation = 30.0
    pixel_scale = 0.2
    yy, xx = np.mgrid[0:ny, 0:nx]
    pos_data = 100.0 * np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2))
    pos_plane = make_lsst_plane(pos_data, np.ones_like(pos_data), rotation=rotation, pixel_scale=pixel_scale)
    neg_plane = make_lsst_plane(-pos_data, np.ones_like(pos_data), rotation=rotation, pixel_scale=pixel_scale)

    ixx, iyy, ixy = _measure_object_moments_sky(
        pos_plane, cx, cy, half_width=7, psf_sigma_px=1.5, negate=False
    )
    rad = math.radians(rotation)
    c, s = math.cos(rad), math.sin(rad)
    ps2 = pixel_scale * pixel_scale
    exp_ixx = ps2 * (c * c * sig_x**2 + s * s * sig_y**2)
    exp_iyy = ps2 * (s * s * sig_x**2 + c * c * sig_y**2)
    exp_ixy = ps2 * (c * s * (sig_y**2 - sig_x**2))
    assert math.isclose(ixx, exp_ixx, rel_tol=1e-3)
    assert math.isclose(iyy, exp_iyy, rel_tol=1e-3)
    assert math.isclose(ixy, exp_ixy, rel_tol=1e-3)

    # Identical negative source with negate=True yields bit-identical celestial moments.
    neg_moments = _measure_object_moments_sky(neg_plane, cx, cy, half_width=7, psf_sigma_px=1.5, negate=True)
    assert neg_moments == (ixx, iyy, ixy)

    # Sources within 1 px of valid_slices border have h_mom < 2 -> (NaN, NaN, NaN).
    vb = (3, 37, 4, 38)
    edge_plane = make_lsst_plane(pos_data, np.ones_like(pos_data), valid_bounds=vb, pixel_scale=pixel_scale)
    for bx, by in ((5.0, 20.0), (36.0, 20.0), (20.0, 4.0), (20.0, 35.0)):
        m = _measure_object_moments_sky(edge_plane, bx, by, half_width=7, psf_sigma_px=1.5, negate=False)
        assert all(math.isnan(v) for v in m)

    # Exactly 2 px from valid_slices border gives a 5x5 cutout (h_mom == 2) and succeeds for a compact PSF.
    tight = 100.0 * np.exp(-0.5 * (((xx - 6.0) / 0.8) ** 2 + ((yy - 20.0) / 0.8) ** 2))
    tight_plane = make_lsst_plane(tight, np.ones_like(tight), valid_bounds=vb, pixel_scale=pixel_scale)
    m_ok = _measure_object_moments_sky(tight_plane, 6.0, 20.0, half_width=7, psf_sigma_px=0.8, negate=False)
    assert all(math.isfinite(v) for v in m_ok)


def test_resolve_initial_peaks_and_polarity_fallback(
    make_lsst_plane: Callable[..., Any],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Test fast-path origin shift, CoW isolation, PSF-correlated polarity fallback, and cross-corr."""
    ny, nx = 41, 41
    origin_i, origin_j = 100, 200
    psf_kernel = _gaussian_kernel(1.5, 1.5, half_width=4)
    yy, xx = np.mgrid[0:ny, 0:nx]

    # Fast path: internal columns present -> shifted by (-origin_i, -origin_j) directly.
    plane = make_lsst_plane(
        np.zeros((ny, nx), dtype=np.float64),
        np.ones((ny, nx), dtype=np.float64),
        origin_i=origin_i,
        origin_j=origin_j,
        rotation=25.0,
    )
    dets_fast = make_lsst_detections(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        extra={
            "_peak_px_i": np.array([110, 125], dtype=np.int64),
            "_peak_px_j": np.array([212, 230], dtype=np.int64),
            "_peak_is_negative": np.array([False, True], dtype=np.bool_),
        },
    )
    peak_i, peak_j, is_neg = _resolve_initial_peaks_and_polarity(dets_fast, plane, psf_kernel)
    np.testing.assert_array_equal(peak_i, np.array([10, 25], dtype=np.int64))
    np.testing.assert_array_equal(peak_j, np.array([12, 30], dtype=np.int64))
    np.testing.assert_array_equal(is_neg, np.array([False, True], dtype=np.bool_))
    is_neg[0] = True
    assert bool(dets_fast["_peak_is_negative"].iloc[0]) is False

    # Review Focus #2: negative Gaussian with a positive single-pixel spike at its center, plus
    # a clean positive Gaussian, with internal columns omitted (minimal DetectionStage fallback).
    data = -100.0 * np.exp(-0.5 * (((xx - 12.0) / 1.5) ** 2 + ((yy - 14.0) / 1.5) ** 2))
    data[14, 12] = 50.0  # Naive data[peak_j, peak_i] < 0 would wrongly return False!
    data += 100.0 * np.exp(-0.5 * (((xx - 28.0) / 1.5) ** 2 + ((yy - 26.0) / 1.5) ** 2))
    plane_fb = make_lsst_plane(data, np.ones_like(data), origin_i=origin_i, origin_j=origin_j, rotation=25.0)
    ra_fb, dec_fb = plane_fb.pixel_to_sky(np.array([12.1, 27.9]), np.array([13.8, 26.2]))
    dets_fb = make_lsst_detections(ra=ra_fb.tolist(), dec=dec_fb.tolist())
    assert data[14, 12] > 0.0
    pi_fb, pj_fb, neg_fb = _resolve_initial_peaks_and_polarity(dets_fb, plane_fb, psf_kernel)
    np.testing.assert_array_equal(pi_fb, np.array([12, 28], dtype=np.int64))
    np.testing.assert_array_equal(pj_fb, np.array([14, 26], dtype=np.int64))
    np.testing.assert_array_equal(neg_fb, np.array([True, False], dtype=np.bool_))

    # Asymmetric odd kernel checks unflipped cross-correlation, clipping, and off-valid fallback.
    asym_k = np.zeros((5, 5), dtype=np.float64)
    asym_k[2 + 1, 2 + 2] = 1.0  # Offset (+2, +1) from kernel center (2, 2).
    asym_data = np.zeros((ny, nx), dtype=np.float64)
    asym_data[10 + 1, 10 + 2] = 10.0  # Matches unflipped cross-correlation -> positive.
    asym_data[10 - 1, 10 - 2] = -100.0  # Would dominate if kernel were flipped (convolution)!
    asym_data[4 + 1, 3 + 2] = -10.0  # Clipped near valid_slices=(4, 20, 3, 20) -> negative.
    vb_plane = make_lsst_plane(asym_data, np.ones_like(asym_data), valid_bounds=(4, 20, 3, 20))
    ra_a, dec_a = vb_plane.pixel_to_sky(np.array([10.0, 3.0, 35.0]), np.array([10.0, 4.0, 35.0]))
    dets_a = make_lsst_detections(ra=ra_a.tolist(), dec=dec_a.tolist())
    _, _, neg_a = _resolve_initial_peaks_and_polarity(dets_a, vb_plane, asym_k)
    np.testing.assert_array_equal(neg_a, np.array([False, True, False], dtype=np.bool_))


def test_empty_pixel_measurement_frame_schema_and_isolation(
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Verify 0-row schema, dtype enforcement, column preservation, and CoW independence."""
    empty_in = make_lsst_detections(
        ra=[],
        dec=[],
        oids=[],
        snr=[],
        extra={
            "extra_obj": pd.Series([], dtype=object),
            "extra_str": pd.Series([], dtype=pd.StringDtype()),
        },
    )
    out_empty = _empty_pixel_measurement_frame(empty_in)
    assert len(out_empty) == 0
    pd.testing.assert_index_equal(out_empty.index, pd.RangeIndex(0), exact=True)
    for col, dtype in _EXPECTED_MEAS_DTYPES.items():
        assert col in out_empty.columns
        assert out_empty[col].dtype == dtype
    assert out_empty["scene_id"].dtype == np.dtype(np.int64)
    assert out_empty["obs_idx"].dtype == np.dtype(np.int64)
    assert out_empty["local_object_id"].dtype == pd.Int64Dtype()
    assert out_empty["extra_obj"].dtype == np.dtype(object)
    assert out_empty["extra_str"].dtype == pd.StringDtype()

    # Non-empty input with non-default index and mismatched declared dtypes still yields a 0-row frame.
    nonempty_in = pd.DataFrame(
        {
            "scene_id": np.array([1, 2], dtype=np.int64),
            "obs_idx": np.array([3, 3], dtype=np.int64),
            "ra": np.array([180.0, 180.1], dtype=np.float32),
            "bbox_size": np.array([10.0, 12.0], dtype=np.float64),
            "_peak_px_i": np.array([5, 6], dtype=np.int64),
            "tag": pd.Series(["a", "b"], index=[5, 9], dtype=object),
        },
        index=[5, 9],
    )
    out1 = _empty_pixel_measurement_frame(nonempty_in)
    out2 = _empty_pixel_measurement_frame(nonempty_in)
    assert len(out1) == 0
    pd.testing.assert_index_equal(out1.index, pd.RangeIndex(0), exact=True)
    for col, dtype in _EXPECTED_MEAS_DTYPES.items():
        assert col in out1.columns
        assert out1[col].dtype == dtype
    assert out1["scene_id"].dtype == np.dtype(np.int64)
    assert out1["_peak_px_i"].dtype == np.dtype(np.int64)
    assert out1["tag"].dtype == np.dtype(object)
    assert list(nonempty_in.index) == [5, 9]
    assert nonempty_in["ra"].dtype == np.dtype(np.float32)

    # Mutating out1 must not affect out2 or nonempty_in.
    out1.loc[0, "flux"] = 42.0
    out1["extra_col"] = 1
    assert len(out2) == 0
    assert "extra_col" not in out2.columns
    assert len(nonempty_in) == 2
