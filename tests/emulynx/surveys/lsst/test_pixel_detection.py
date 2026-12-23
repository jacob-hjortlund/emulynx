"""Unit tests for LSST pixel detection smoothing, peaks, footprint merging, and ``PixelDetection``."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _psf_fixtures import EllipticalPSFModel, NoisyEstimatedPSFModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from scipy import ndimage

from emulynx import GaussianPSFModel, VisitContext
from emulynx._disjoint_set import _DisjointSet
from emulynx.images._moments import psf_det_sigma_px
from emulynx.images.grid import ImagePlane
from emulynx.sampler import compute_psf_sigma
from emulynx.stages import Stage
from emulynx.surveys.lsst import PixelDetection, ReliabilityStep
from emulynx.surveys.lsst.pixel_detection import (
    _extract_polarity_peaks,
    _grow_and_merge_footprints,
    _smooth_difference_interior,
)
from emulynx.tabular._common import _DisjointSet as _TabularDisjointSet
from emulynx.vetting import VettingStage
from emulynx.workspace import Workspace, empty_candidates_frame, empty_detections_frame


def _make_plane(
    data: np.ndarray,
    variance: np.ndarray | None,
    *,
    valid_bounds: tuple[int, int, int, int] | None = None,
    origin_i: int = 0,
    origin_j: int = 0,
) -> ImagePlane:
    """Build a minimal north-up ``ImagePlane`` for pixel-detection unit tests."""
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=180.0,
        dec0=0.0,
        rotation=0.0,
        pixel_scale=0.2,
        origin_i=origin_i,
        origin_j=origin_j,
        valid_bounds=valid_bounds,
    )


def _disk_area(r: int) -> int:
    """Return exact pixel count of integer circular disk ``dy**2 + dx**2 <= r**2``."""
    d = np.arange(-r, r + 1, dtype=np.int64)
    return int(np.count_nonzero(d[:, None] ** 2 + d[None, :] ** 2 <= r * r))


def test_disjoint_set_shared_module_and_reexport() -> None:
    """Verify ``_DisjointSet`` lives in ``emulynx._disjoint_set`` and re-exports cleanly."""
    assert _DisjointSet is _TabularDisjointSet
    dsu = _DisjointSet(4)
    assert dsu.union(3, 1) == 1
    assert dsu.union(2, 3) == 1
    assert dsu.find(3) == 1
    assert dsu.find(2) == 1
    start = dsu.add_labels(2)
    assert start == 4
    assert dsu.groups() == {0: [0], 1: [1, 2, 3], 4: [4], 5: [5]}


@pytest.mark.parametrize(
    ("sigma_px", "valid_bounds"),
    [
        (1.0, None),
        (1.5, (3, 31, 4, 36)),
        (2.25, (2, 42, 5, 47)),
        (0.05, None),
        (0.05, (2, 10, 3, 12)),
    ],
)
def test_smooth_difference_interior_kernel_width_and_valid_shrink(
    sigma_px: float,
    valid_bounds: tuple[int, int, int, int] | None,
) -> None:
    """Verify odd kernel width, interior shrinking, valid-region isolation, and variance scaling."""
    k_size = (int(sigma_px * 7.0 + 0.5) // 2) * 2 + 1
    assert k_size % 2 == 1
    pad = k_size // 2

    ny, nx = 46, 52
    # Fill border outside valid_bounds with NaN to ensure zero contamination.
    data = np.full((ny, nx), np.nan, dtype=np.float64)
    var = np.full((ny, nx), np.nan, dtype=np.float64)
    j0, j1, i0, i1 = (0, ny, 0, nx) if valid_bounds is None else valid_bounds
    vh, vw = j1 - j0, i1 - i0

    const_val = 12.5
    const_var = 6.25
    data[j0:j1, i0:i1] = const_val
    var[j0:j1, i0:i1] = const_var

    plane = _make_plane(data, var, valid_bounds=valid_bounds, origin_i=-10, origin_j=7)
    res = _smooth_difference_interior(plane, sigma_px)
    assert res is not None
    smooth_data, sig_map, i_det0, j_det0 = res

    assert smooth_data.shape == (vh - 2 * pad, vw - 2 * pad)
    assert sig_map.shape == smooth_data.shape
    assert (i_det0, j_det0) == (i0 + pad, j0 + pad)

    u = np.arange(-pad, pad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (u / sigma_px) ** 2)
    g /= float(np.sum(g))
    expected_smooth_var = const_var * float(np.sum(g * g)) ** 2
    expected_sig = const_val / math.sqrt(expected_smooth_var)

    np.testing.assert_allclose(smooth_data, const_val, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sig_map, expected_sig, rtol=1e-13, atol=1e-13)


def test_smooth_difference_interior_too_small_zero_var_and_white_noise() -> None:
    """Verify None when valid region <= 2*pad, warning-free zero variance, and unit noise variance."""
    sigma_px = 1.5
    k_size = (int(sigma_px * 7.0 + 0.5) // 2) * 2 + 1
    pad = k_size // 2  # 5

    # Exactly 2*pad along height or width returns None; 2*pad + 1 returns (1, 1).
    for shape in ((2 * pad, 2 * pad + 3), (2 * pad + 3, 2 * pad), (2 * pad - 1, 2 * pad - 1)):
        plane = _make_plane(np.ones(shape, dtype=np.float64), np.ones(shape, dtype=np.float64))
        assert _smooth_difference_interior(plane, sigma_px) is None

    min_plane = _make_plane(
        np.full((2 * pad + 1, 2 * pad + 1), 3.0, dtype=np.float64),
        np.full((2 * pad + 1, 2 * pad + 1), 4.0, dtype=np.float64),
    )
    min_res = _smooth_difference_interior(min_plane, sigma_px)
    assert min_res is not None
    assert min_res[0].shape == (1, 1)
    assert (min_res[2], min_res[3]) == (pad, pad)

    # Empty valid_bounds returns None even when pad == 0 (tiny sigma_px).
    empty_vb_plane = _make_plane(
        np.ones((10, 10), dtype=np.float64),
        np.ones((10, 10), dtype=np.float64),
        valid_bounds=(4, 4, 4, 4),
    )
    assert _smooth_difference_interior(empty_vb_plane, 0.05) is None

    # Point-impulse response matches exact separable 2D outer-product Gaussian kernel (g and g**2).
    imp_data = np.zeros((25, 25), dtype=np.float64)
    imp_var = np.full((25, 25), 2.0, dtype=np.float64)
    imp_data[12, 12] = 10.0
    imp_var[12, 12] = 6.0  # +4.0 variance impulse on top of 2.0 background
    imp_res = _smooth_difference_interior(_make_plane(imp_data, imp_var), sigma_px)
    assert imp_res is not None
    u = np.arange(-pad, pad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (u / sigma_px) ** 2)
    g /= float(np.sum(g))
    g2d = np.outer(g, g)
    c = 12 - pad  # center in shrunk interior
    expected_data_patch = 10.0 * g2d
    expected_var_patch = 2.0 * float(np.sum(g * g)) ** 2 + 4.0 * (g2d * g2d)
    np.testing.assert_allclose(
        imp_res[0][c - pad : c + pad + 1, c - pad : c + pad + 1], expected_data_patch, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        imp_res[1][c - pad : c + pad + 1, c - pad : c + pad + 1],
        expected_data_patch / np.sqrt(expected_var_patch),
        rtol=1e-13,
        atol=1e-14,
    )

    # Zero variance yields S == 0.0 everywhere without division RuntimeWarnings.
    zero_var_plane = _make_plane(
        np.full((20, 22), 5.0, dtype=np.float64),
        np.zeros((20, 22), dtype=np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        zv_res = _smooth_difference_interior(zero_var_plane, sigma_px)
    assert zv_res is not None
    np.testing.assert_array_equal(zv_res[1], np.zeros_like(zv_res[1]))

    # Missing variance raises ValueError.
    no_var_plane = _make_plane(np.ones((20, 20), dtype=np.float64), None)
    with pytest.raises(ValueError, match="variance"):
        _smooth_difference_interior(no_var_plane, sigma_px)

    # White-noise plane: independent stride-(k_size) samples of S have unit variance.
    rng = np.random.default_rng(42)
    s_var = 9.0
    n_blocks = 20
    side = n_blocks * k_size
    noise_data = rng.normal(0.0, math.sqrt(s_var), size=(side, side))
    noise_var = np.full((side, side), s_var, dtype=np.float64)
    noise_res = _smooth_difference_interior(_make_plane(noise_data, noise_var), sigma_px)
    assert noise_res is not None
    sig_map = noise_res[1]
    indep_samples = sig_map[::k_size, ::k_size].ravel()
    assert indep_samples.size >= 361
    assert float(np.var(indep_samples, ddof=1)) == pytest.approx(1.0, rel=0.15)


def test_extract_polarity_peaks_extrema_plateau_and_island_fallback() -> None:
    """Verify 8-connected bipolar extrema, plateau tie-breaking, and island max fallback."""
    # 1. Empty mask returns no peaks.
    zeros = np.zeros((8, 8), dtype=np.float64)
    assert _extract_polarity_peaks(zeros, zeros, np.zeros((8, 8), dtype=np.bool_), is_negative=False) == []

    # 2. Positive & negative 8-connected extrema (including a border peak) preserve positive sig.
    smooth = np.zeros((15, 16), dtype=np.float64)
    smooth[3, 4] = 10.0
    smooth[3, 5] = 8.0
    smooth[0, 15] = 7.0  # border peak
    smooth[11, 12] = -14.0
    smooth[10, 12] = -9.0
    sig = smooth / 1.0  # unit smoothed std
    sig_abs = np.abs(sig)

    pos_peaks = _extract_polarity_peaks(smooth, sig_abs, sig >= 5.0, is_negative=False)
    assert sorted(pos_peaks) == [(0, 15, 7.0, False), (3, 4, 10.0, False)]

    neg_peaks = _extract_polarity_peaks(-smooth, sig_abs, (-sig) >= 5.0, is_negative=True)
    assert neg_peaks == [(11, 12, 14.0, True)]

    # 3. Flat 2x2 plateau AND diagonally connected L-plateau each emit 1 lexicographically smallest (j, i).
    plat_val = np.zeros((12, 12), dtype=np.float64)
    plat_val[2:4, 3:5] = 9.0  # 2x2 plateau -> smallest (j, i) = (2, 3)
    plat_val[7, 8] = 8.0
    plat_val[8, 7] = 8.0
    plat_val[8, 8] = 8.0  # 8-connected plateau -> smallest (j, i) = (7, 8)
    plat_sig = np.abs(plat_val)
    plat_peaks = _extract_polarity_peaks(plat_val, plat_sig, plat_sig >= 5.0, is_negative=False)
    assert sorted(plat_peaks) == [(2, 3, 9.0, False), (7, 8, 8.0, False)]

    # 4. Island fallback alongside a normal island + multi-peak single island (dumbbell).
    fb_val = np.zeros((11, 11), dtype=np.float64)
    fb_val[4, 2] = 6.0
    fb_val[4, 3] = 8.0
    fb_val[4, 4] = 12.0  # outside thresh_mask (e.g., high local variance), suppresses (4, 3)
    fb_val[8, 2] = 9.0  # normal island with two local maxima connected by a saddle at (8, 3)
    fb_val[8, 3] = 6.5
    fb_val[8, 4] = 10.0
    fb_sig = np.zeros((11, 11), dtype=np.float64)
    fb_sig[4, 2] = 5.5
    fb_sig[4, 3] = 6.2
    fb_sig[4, 4] = 2.0  # below threshold
    fb_sig[8, 2] = 9.0
    fb_sig[8, 3] = 6.5
    fb_sig[8, 4] = 10.0
    fb_mask = fb_sig >= 5.0
    fb_peaks = _extract_polarity_peaks(fb_val, fb_sig, fb_mask, is_negative=False)
    assert sorted(fb_peaks) == [(4, 3, 6.2, False), (8, 2, 9.0, False), (8, 4, 10.0, False)]

    # Tie inside a fallback island breaks deterministically by lexicographic (j, i).
    tie_val = np.zeros((7, 7), dtype=np.float64)
    tie_val[3, 2] = 7.0
    tie_val[3, 3] = 7.0
    tie_val[2, 3] = 15.0  # outside mask, suppresses both (3, 2) and (3, 3)
    tie_sig = np.zeros((7, 7), dtype=np.float64)
    tie_sig[3, 2] = 5.1
    tie_sig[3, 3] = 5.9
    tie_mask = tie_sig >= 5.0
    assert _extract_polarity_peaks(tie_val, tie_sig, tie_mask, is_negative=True) == [(3, 2, 5.1, True)]


def test_grow_and_merge_footprints_exact_overlap_only() -> None:
    """Verify disk growth, non-merging on side/diagonal touch, exact overlap merge, and transitive chain."""
    # 1. Disk stencil area and bbox for n_grow = int(2.4 * sigma_px + 0.5).
    for sigma_px in (0.0, 0.5, 1.0, 1.5):
        n_grow = int(2.4 * sigma_px + 0.5)
        pos = np.zeros((21, 21), dtype=np.bool_)
        neg = np.zeros((21, 21), dtype=np.bool_)
        pos[10, 10] = True
        res = _grow_and_merge_footprints(pos, neg, [(10, 10, 8.0, False)], [], n_grow)
        assert len(res.merged) == 1
        assert res.neg_roots == [-1]
        root = res.pos_roots[int(res.pos_lbl[10, 10])]
        fp = res.merged[root]
        assert fp.area == _disk_area(n_grow)
        assert (fp.min_i, fp.max_i, fp.min_j, fp.max_j) == (
            10 - n_grow,
            10 + n_grow,
            10 - n_grow,
            10 + n_grow,
        )
        assert fp.peaks == ((10, 10, 8.0, False),)

    # 2. Side-touching opposite-sign grown masks (dx = 1, 0 overlapping pixels) stay separate.
    pos_side = np.zeros((15, 15), dtype=np.bool_)
    neg_side = np.zeros((15, 15), dtype=np.bool_)
    pos_side[7, 5] = True  # grown (r=1) spans i in [4, 6]
    neg_side[7, 8] = True  # grown (r=1) spans i in [7, 9] -> side-touching at i=6|7
    res_side = _grow_and_merge_footprints(
        pos_side, neg_side, [(7, 5, 7.0, False)], [(7, 8, 6.0, True)], n_grow=1
    )
    assert len(res_side.merged) == 2
    rp_s = res_side.pos_roots[int(res_side.pos_lbl[7, 5])]
    rn_s = res_side.neg_roots[int(res_side.neg_lbl[7, 8])]
    assert rp_s != rn_s
    assert res_side.merged[rp_s].area == 5
    assert res_side.merged[rn_s].area == 5

    # 3. Diagonally-touching opposite-sign grown masks (dx = 1, dy = 1, 0 overlap) stay separate.
    pos_diag = np.zeros((15, 15), dtype=np.bool_)
    neg_diag = np.zeros((15, 15), dtype=np.bool_)
    pos_diag[5, 5] = True  # n_grow = 0 -> single pixel (5, 5)
    neg_diag[6, 6] = True  # diagonally touching (6, 6), zero shared pixels
    res_diag = _grow_and_merge_footprints(
        pos_diag, neg_diag, [(5, 5, 9.0, False)], [(6, 6, 8.0, True)], n_grow=0
    )
    assert len(res_diag.merged) == 2
    assert res_diag.pos_roots[int(res_diag.pos_lbl[5, 5])] != res_diag.neg_roots[int(res_diag.neg_lbl[6, 6])]

    # 4. Exactly 1 overlapping pixel merges into 1 component with exact union area & bbox.
    pos_ov1 = np.zeros((15, 15), dtype=np.bool_)
    neg_ov1 = np.zeros((15, 15), dtype=np.bool_)
    pos_ov1[7, 5] = True  # r=1 disk covers (7, 6)
    neg_ov1[7, 7] = True  # r=1 disk covers (7, 6) -> exactly 1 shared pixel!
    res_ov1 = _grow_and_merge_footprints(
        pos_ov1, neg_ov1, [(7, 5, 9.5, False)], [(7, 7, 8.5, True)], n_grow=1
    )
    assert len(res_ov1.merged) == 1
    rp_1 = res_ov1.pos_roots[int(res_ov1.pos_lbl[7, 5])]
    rn_1 = res_ov1.neg_roots[int(res_ov1.neg_lbl[7, 7])]
    assert rp_1 == rn_1
    fp_1 = res_ov1.merged[rp_1]
    assert fp_1.area == 5 + 5 - 1
    assert (fp_1.min_i, fp_1.max_i, fp_1.min_j, fp_1.max_j) == (4, 8, 6, 8)
    assert set(fp_1.peaks) == {(7, 5, 9.5, False), (7, 7, 8.5, True)}

    # 5. Transitive chain: pos1 overlaps neg1 overlaps pos2 overlaps neg2 (all non-adjacent disjoint).
    n_grow = 2
    pos_ch = np.zeros((25, 40), dtype=np.bool_)
    neg_ch = np.zeros((25, 40), dtype=np.bool_)
    pos_ch[12, 8] = True  # disk i in [6, 10]
    neg_ch[12, 12] = True  # disk i in [10, 14] (overlaps pos1 at (12, 10))
    pos_ch[12, 16] = True  # disk i in [14, 18] (overlaps neg1 at (12, 14))
    neg_ch[12, 20] = True  # disk i in [18, 22] (overlaps pos2 at (12, 18))
    res_ch = _grow_and_merge_footprints(
        pos_ch,
        neg_ch,
        [(12, 8, 11.0, False), (12, 16, 9.0, False)],
        [(12, 12, 10.0, True), (12, 20, 8.0, True)],
        n_grow=n_grow,
    )
    assert len(res_ch.merged) == 1
    r1 = res_ch.pos_roots[int(res_ch.pos_lbl[12, 8])]
    r2 = res_ch.pos_roots[int(res_ch.pos_lbl[12, 16])]
    rn1 = res_ch.neg_roots[int(res_ch.neg_lbl[12, 12])]
    rn2 = res_ch.neg_roots[int(res_ch.neg_lbl[12, 20])]
    assert r1 == r2 == rn1 == rn2
    union_mask = (res_ch.pos_lbl > 0) | (res_ch.neg_lbl > 0)
    jj, ii = np.nonzero(union_mask)
    fp_ch = res_ch.merged[r1]
    assert fp_ch.area == int(np.count_nonzero(union_mask)) == 4 * _disk_area(n_grow) - 3
    assert (fp_ch.min_i, fp_ch.max_i, fp_ch.min_j, fp_ch.max_j) == (
        int(ii.min()),
        int(ii.max()),
        int(jj.min()),
        int(jj.max()),
    )
    assert set(fp_ch.peaks) == {
        (12, 8, 11.0, False),
        (12, 12, 10.0, True),
        (12, 16, 9.0, False),
        (12, 20, 8.0, True),
    }

    # 6. Same-sign growth merges two initially separate positive islands into 1 component with both peaks.
    pos_same = np.zeros((15, 20), dtype=np.bool_)
    neg_same = np.zeros((15, 20), dtype=np.bool_)
    pos_same[7, 6] = True
    pos_same[7, 9] = True
    res_same = _grow_and_merge_footprints(
        pos_same, neg_same, [(7, 6, 9.0, False), (7, 9, 8.0, False)], [], n_grow=2
    )
    assert len(res_same.merged) == 1
    r_same = res_same.pos_roots[int(res_same.pos_lbl[7, 6])]
    assert r_same == res_same.pos_roots[int(res_same.pos_lbl[7, 9])]
    assert res_same.merged[r_same].area == int(np.count_nonzero(res_same.pos_lbl > 0))
    assert set(res_same.merged[r_same].peaks) == {(7, 6, 9.0, False), (7, 9, 8.0, False)}


def test_grow_and_merge_footprints_empty_polarities_and_mixed_components() -> None:
    """Verify P == 0, N == 0, P == N == 0, and mixed isolated + multi-overlap footprints."""
    empty = np.zeros((10, 12), dtype=np.bool_)

    # P == 0 and N == 0
    res_empty = _grow_and_merge_footprints(empty, empty, [], [], n_grow=2)
    assert res_empty.pos_lbl.dtype == np.int32
    assert res_empty.neg_lbl.dtype == np.int32
    assert res_empty.pos_roots == [-1]
    assert res_empty.neg_roots == [-1]
    assert res_empty.merged == {}

    # P == 0, N > 0
    neg_only = np.zeros((10, 12), dtype=np.bool_)
    neg_only[4, 5] = True
    res_neg = _grow_and_merge_footprints(empty, neg_only, [], [(4, 5, 6.5, True)], n_grow=1)
    assert res_neg.pos_roots == [-1]
    assert len(res_neg.merged) == 1
    rn = res_neg.neg_roots[int(res_neg.neg_lbl[4, 5])]
    assert res_neg.merged[rn].area == 5
    assert res_neg.merged[rn].peaks == ((4, 5, 6.5, True),)

    # Mixed: one multi-pixel overlap pair (r=3) + one isolated pos + one isolated neg.
    n_grow = 3
    pos = np.zeros((30, 30), dtype=np.bool_)
    neg = np.zeros((30, 30), dtype=np.bool_)
    pos[6, 6] = True
    neg[6, 9] = True  # multi-pixel overlap with pos[6, 6] at r=3
    pos[23, 6] = True  # isolated positive
    neg[23, 23] = True  # isolated negative
    res_mix = _grow_and_merge_footprints(
        pos,
        neg,
        [(6, 6, 12.0, False), (23, 6, 7.0, False)],
        [(6, 9, 10.0, True), (23, 23, 8.0, True)],
        n_grow=n_grow,
    )
    assert len(res_mix.merged) == 3

    d = np.arange(-n_grow, n_grow + 1, dtype=np.int64)
    disk = d[:, None] ** 2 + d[None, :] ** 2 <= n_grow * n_grow
    gp = ndimage.binary_dilation(pos, structure=disk)
    gn = ndimage.binary_dilation(neg, structure=disk)
    assert sum(fp.area for fp in res_mix.merged.values()) == int(np.count_nonzero(gp | gn))

    r_pair_p = res_mix.pos_roots[int(res_mix.pos_lbl[6, 6])]
    r_pair_n = res_mix.neg_roots[int(res_mix.neg_lbl[6, 9])]
    r_iso_p = res_mix.pos_roots[int(res_mix.pos_lbl[23, 6])]
    r_iso_n = res_mix.neg_roots[int(res_mix.neg_lbl[23, 23])]
    assert r_pair_p == r_pair_n
    assert len({r_pair_p, r_iso_p, r_iso_n}) == 3
    assert set(res_mix.merged[r_pair_p].peaks) == {(6, 6, 12.0, False), (6, 9, 10.0, True)}
    assert res_mix.merged[r_iso_p].area == _disk_area(n_grow)
    assert res_mix.merged[r_iso_n].area == _disk_area(n_grow)


_FP_COLS = ("_fp_min_i", "_fp_max_i", "_fp_min_j", "_fp_max_j")
_INTERNAL_DTYPES = {
    "_peak_px_i": np.dtype(np.int64),
    "_peak_px_j": np.dtype(np.int64),
    "_peak_is_negative": np.dtype(np.bool_),
    **dict.fromkeys(_FP_COLS, np.dtype(np.int64)),
}


def _put(work: Workspace, idx: int, name: str, val: Any) -> None:
    """Write ``val`` to ``work[name]`` in a write-only stage scope."""
    with work._stage_scope(idx, Stage(), reads=frozenset(), writes=frozenset({name}), nested_specs={}):
        work[name] = val


def _get(work: Workspace, name: str, idx: int = 4) -> Any:
    """Read ``work[name]`` in a read-only stage scope."""
    with work._stage_scope(idx, Stage(), reads=frozenset({name}), writes=frozenset(), nested_specs={}):
        return work[name]


def _make_cands(ra: list[float], dec: list[float]) -> pd.DataFrame:
    """Build a minimal canonical ``candidates`` frame."""
    z, n = np.zeros(len(ra), dtype=np.int64), len(ra)
    cols = {"scene_id": z, "obs_idx": z, "ra": np.asarray(ra, float), "dec": np.asarray(dec, float)}
    cols |= {"snr_perfect": np.full(n, 10.0), "_draw_cell_i": z, "_draw_cell_j": z}
    return pd.DataFrame(cols | {"_draw_slot": np.arange(n, dtype=np.int64)})


def _assert_empty_dets(df: pd.DataFrame) -> None:
    """Assert canonical empty ``detections`` schema, dtypes, and ``RangeIndex(0)``."""
    base = empty_detections_frame()
    assert tuple(df.columns) == tuple(base.columns) + tuple(_INTERNAL_DTYPES) and len(df) == 0
    pd.testing.assert_index_equal(df.index, pd.RangeIndex(0), exact=True)
    assert all(df[c].dtype == base[c].dtype for c in base.columns)
    assert all(df[c].dtype == dt for c, dt in _INTERNAL_DTYPES.items())


def _run_pd(
    work: Workspace,
    stage: PixelDetection,
    run_stage: Callable[..., None],
    plane: ImagePlane | None,
    cands: pd.DataFrame,
    *,
    psf: Any = None,
    rot: float = 0.0,
) -> pd.DataFrame:
    """Run ``PixelDetection`` on ``work`` and return ``detections``."""
    work._set_visit(VisitContext(0, 60000.0, "r", 0.2, rot, None, None))
    if psf is not None:
        _put(work, 0, "psf", psf)
    _put(work, 1, "difference_image", plane)
    _put(work, 2, "candidates", cands)
    run_stage(work, stage, stage_idx=3)
    return _get(work, "detections")


def test_pixel_detection_config_validation_and_interaction_radius(
    make_lsst_survey: Callable[..., SurveyInfo],
) -> None:
    """Verify defaults, read-only properties, validation, and interaction radius."""
    st = PixelDetection()
    cfg = (st.detection_threshold, st.footprint_grow_nsigma, st.deblend, st.max_deblend_footprint_area)
    assert cfg == (5.0, 2.4, False, 10_000)
    assert st.params == {} and st.reads == ("candidates", "psf", "difference_image")
    assert st.writes == ("detections",)
    assert st.provides_columns == {"detections": ("scene_id", "obs_idx", "ra", "dec", "snr")}
    for attr in ("detection_threshold", "footprint_grow_nsigma", "deblend", "max_deblend_footprint_area"):
        with pytest.raises(AttributeError):
            setattr(st, attr, 1)
    bad_cases = (
        ("detection_threshold", (0.0, -1.0, np.nan, np.inf, True), ValueError),
        ("footprint_grow_nsigma", (-0.1, np.nan, False), ValueError),
        ("deblend", (1, "true", None), TypeError),
        ("max_deblend_footprint_area", (0, -5), ValueError),
        ("max_deblend_footprint_area", (True, 1.5), TypeError),
    )
    for name, bads, exc in bad_cases:
        for val in bads:
            with pytest.raises(exc):
                PixelDetection(**{name: val})  # type: ignore[arg-type]
    for info in (
        make_lsst_survey(filters=("r", "r"), seeing=[0.7, 1.1]),
        make_lsst_survey(filters=("r", "r"), psf_footprint=[25.0, 49.0]),
    ):
        exp = 4.8 * float(np.max(compute_psf_sigma(info.obstable, [0, 1])))
        assert st.required_interaction_radius(info) == pytest.approx(exp, rel=1e-12)
        assert PixelDetection(deblend=True).required_interaction_radius(info) == 0.0
        assert PixelDetection(footprint_grow_nsigma=0.0).required_interaction_radius(info) == 0.0
    assert st.required_interaction_radius(make_lsst_survey(filters=(), seeing=[])) == 0.0
    assert st.required_interaction_radius(make_lsst_survey(filters=("r",))) == 0.0


def test_pixel_detection_empty_candidates_and_none_diff_skip_on_demand(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Empty candidates, None diff, tiny valid region, and sub-threshold planes emit clean empties."""
    info, st = make_lsst_survey(filters=("r",), seeing=[0.8]), PixelDetection()

    class _SpyPSF(GaussianPSFModel):
        def __init__(self, obs: ObsTable, calls: list[str]) -> None:
            super().__init__(obs)
            self._calls = calls

        @property
        def estimated(self) -> GaussianPSFModel:
            self._calls.append("psf.estimated")
            return self

    dw = frozenset({"difference_image"})
    for cands, exp in ((empty_candidates_frame(), []), (_make_cands([180.0], [0.0]), ["difference_image"])):
        work = make_workspace(survey_info=info, stamp_size=51)
        calls: list[str] = []
        work._set_visit(VisitContext(0, 60000.0, "r", 0.2, 0.0, None, None))
        _put(work, 0, "psf", _SpyPSF(info.obstable, calls))

        class _DiffSpy(Stage):
            scope, on_demand, writes, log = "visit", True, ("difference_image",), calls

            def run(self, w: Workspace) -> None:
                self.log.append("difference_image")
                w["difference_image"] = None

        work._register_on_demand(
            "difference_image",
            stage_index=1,
            stage=_DiffSpy(),
            reads=frozenset(),
            writes=dw,
            nested_specs={},
            scope="visit",
        )
        _put(work, 2, "candidates", cands)
        run_stage_in_workspace(work, st, stage_idx=3)
        _assert_empty_dets(_get(work, "detections"))
        assert calls == exp
        det_rw = frozenset({"detections"})
        with work._stage_scope(5, Stage(), reads=det_rw, writes=det_rw, nested_specs={}):
            work["detections"].loc[0, "scene_id"], work["detections"]["extra"] = 99, 1.0
        run_stage_in_workspace(work, st, stage_idx=3)
        _assert_empty_dets(_get(work, "detections"))
        assert calls == exp

    work_m, spike = make_workspace(survey_info=info, stamp_size=51), np.zeros((45, 45))
    spike[22, 22] = 40.0
    for plane, cands in (
        (_make_plane(np.ones((6, 6)), np.ones((6, 6))), _make_cands([180.0], [0.0])),
        (_make_plane(np.zeros((45, 45)), np.ones((45, 45))), _make_cands([180.0], [0.0])),
        (_make_plane(spike, np.ones((45, 45))), _make_cands([np.nan, 180.0], [0.0, 95.0])),
    ):
        _assert_empty_dets(_run_pd(work_m, st, run_stage_in_workspace, plane, cands))


def test_pixel_detection_bipolar_candidate_filter_and_deblend(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Verify bipolar candidate filtering, vetting compatibility, deblend cap, and estimated PSF."""
    info, oi, oj, rot = make_lsst_survey(filters=("r",), seeing=[0.8]), -15, 20, 25.0
    data = np.zeros((70, 70))
    data[25, 22], data[46, 48], data[25, 50] = 60.0, -80.0, 75.0  # +cand, -cand, unseeded spike
    pl = ImagePlane(data, np.ones((70, 70)), 180.0, 0.0, rot, 0.2, oi, oj, valid_bounds=(2, 68, 2, 68))
    (rp, dp), (rn, dn) = pl.pixel_to_sky(22.0, 25.0), pl.pixel_to_sky(48.0, 46.0)
    work = make_workspace(survey_info=info, stamp_size=51, seed=7)
    cands = _make_cands([float(rp), float(rn)], [float(dp), float(dn)])
    dets = _run_pd(work, PixelDetection(), run_stage_in_workspace, pl, cands, rot=rot)
    assert len(dets) == 2 and list(dets["_peak_is_negative"]) == [False, True]
    assert np.all(dets["snr"].to_numpy(float) > 5.0)
    assert all(dets[c].dtype == dt for c, dt in _INTERNAL_DTYPES.items())
    pi, pj = dets["_peak_px_i"].to_numpy(np.int64), dets["_peak_px_j"].to_numpy(np.int64)
    np.testing.assert_array_equal(pi, [22 + oi, 48 + oi])
    np.testing.assert_array_equal(pj, [25 + oj, 46 + oj])
    assert np.all((dets["_fp_min_i"] <= pi) & (pi <= dets["_fp_max_i"]))
    assert np.all((dets["_fp_min_j"] <= pj) & (pj <= dets["_fp_max_j"]))
    era, edec = pl.pixel_to_sky((pi - oi).astype(float), (pj - oj).astype(float))
    np.testing.assert_allclose(dets["ra"], era, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(dets["dec"], edec, rtol=0.0, atol=1e-13)
    run_stage_in_workspace(work, VettingStage([ReliabilityStep()]), stage_idx=4)
    assert np.array_equal(_get(work, "detections", idx=5)["score"].to_numpy(float), [1.0, 1.0])

    # Overlapping peaks: deblend=False vs deblend=True vs max_deblend_footprint_area cap.
    blend = np.zeros((60, 60))
    blend[30, 26], blend[30, 34] = 45.0, 80.0
    bp = _make_plane(blend, np.ones((60, 60)), origin_i=-10, origin_j=5)
    bc = _make_cands(*([float(v)] for v in bp.pixel_to_sky(30.0, 30.0)))
    dm = _run_pd(work, PixelDetection(deblend=False), run_stage_in_workspace, bp, bc)
    dd = _run_pd(work, PixelDetection(deblend=True), run_stage_in_workspace, bp, bc)
    assert len(dm) == 1 and int(dm["_peak_px_i"].iloc[0]) == 24
    assert len(dd) == 2 and float(dd["snr"].iloc[0]) > float(dd["snr"].iloc[1])
    np.testing.assert_array_equal(dd["_peak_px_i"].to_numpy(), [24, 16])
    assert all(int(dd[c].iloc[0]) == int(dd[c].iloc[1]) for c in _FP_COLS)
    wi = int(dd["_fp_max_i"].iloc[0] - dd["_fp_min_i"].iloc[0] + 1)
    wj = int(dd["_fp_max_j"].iloc[0] - dd["_fp_min_j"].iloc[0] + 1)
    cap_st = PixelDetection(deblend=True, max_deblend_footprint_area=max(1, (wi * wj) // 4))
    dc = _run_pd(work, cap_st, run_stage_in_workspace, bp, bc)
    assert len(dc) == 1 and int(dc["_peak_px_i"].iloc[0]) == 24

    t_psf = GaussianPSFModel(info.obstable)
    e_psf = EllipticalPSFModel(info.obstable, sigma_x_arcsec=0.25, sigma_y_arcsec=0.90)
    se, st_ = psf_det_sigma_px(e_psf, 0, 0.2), psf_det_sigma_px(t_psf, 0, 0.2)
    an = np.zeros((70, 70))
    an[35, 35] = 100.0
    ap = _make_plane(an, np.ones((70, 70)))
    ac = _make_cands(*([float(v)] for v in ap.pixel_to_sky(35.0, 35.0)))
    psf = NoisyEstimatedPSFModel(t_psf, e_psf)
    da = _run_pd(work, PixelDetection(), run_stage_in_workspace, ap, ac, psf=psf)
    re, rt = _smooth_difference_interior(ap, se), _smooth_difference_interior(ap, st_)
    assert re is not None and rt is not None
    fe = _grow_and_merge_footprints(re[1] >= 5.0, (-re[1]) >= 5.0, [], [], int(2.4 * se + 0.5)).merged[0]
    ft = _grow_and_merge_footprints(rt[1] >= 5.0, (-rt[1]) >= 5.0, [], [], int(2.4 * st_ + 0.5)).merged[0]
    exp_box = (fe.min_i + re[2], fe.max_i + re[2], fe.min_j + re[3], fe.max_j + re[3])
    assert tuple(int(da[c].iloc[0]) for c in _FP_COLS) == exp_box
    assert (fe.max_i - fe.min_i) != (ft.max_i - ft.min_i)
