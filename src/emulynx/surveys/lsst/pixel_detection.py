"""LSST bipolar pixel-domain detection smoothing, peak finding, and footprint merging helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ..._disjoint_set import _DisjointSet

if TYPE_CHECKING:
    from ...images.grid import ImagePlane

_Peak = tuple[int, int, float, bool]

_STRUCT_8: NDArray[np.int8] = np.ones((3, 3), dtype=np.int8)
_STRUCT_8.flags.writeable = False


@dataclass(frozen=True, slots=True)
class _MergedFootprint:
    """Merged bipolar grown footprint with exact union area, inclusive bbox, and peaks."""

    area: int
    min_i: int
    max_i: int
    min_j: int
    max_j: int
    peaks: tuple[_Peak, ...]


class _FootprintMergeResult(NamedTuple):
    """Result of per-sign footprint growth and exact opposite-sign overlap merging."""

    pos_lbl: NDArray[np.int32]
    neg_lbl: NDArray[np.int32]
    pos_roots: list[int]
    neg_roots: list[int]
    merged: dict[int, _MergedFootprint]


def _smooth_difference_interior(
    plane: ImagePlane,
    sigma_px: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int] | None:
    """Smooth difference image and variance with a separable PSF Gaussian and shrink to full support."""
    if plane.variance is None:
        raise ValueError("difference_image plane must include a variance array for pixel detection.")

    vj, vi = plane.valid_slices
    j0, j1 = int(vj.start), int(vj.stop)
    i0, i1 = int(vi.start), int(vi.stop)
    vh, vw = j1 - j0, i1 - i0

    k_size = (int(sigma_px * 7.0 + 0.5) // 2) * 2 + 1
    pad = k_size // 2
    if vh <= 2 * pad or vw <= 2 * pad:
        return None

    u = np.arange(-pad, pad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (u / sigma_px) ** 2)
    g /= float(np.sum(g))
    g2 = g * g

    data_v = plane.data[vj, vi]
    var_v = plane.variance[vj, vi]
    smooth_full = ndimage.convolve1d(
        ndimage.convolve1d(data_v, g, axis=1, mode="constant"),
        g,
        axis=0,
        mode="constant",
    )
    var_full = ndimage.convolve1d(
        ndimage.convolve1d(var_v, g2, axis=1, mode="constant"),
        g2,
        axis=0,
        mode="constant",
    )

    smooth_data = np.ascontiguousarray(smooth_full[pad : vh - pad, pad : vw - pad], dtype=np.float64)
    smooth_var = var_full[pad : vh - pad, pad : vw - pad]
    sig_map = np.zeros_like(smooth_data)
    pos_var = smooth_var > 0.0
    np.divide(smooth_data, np.sqrt(np.maximum(smooth_var, 0.0)), out=sig_map, where=pos_var)
    return (smooth_data, sig_map, i0 + pad, j0 + pad)


def _extract_polarity_peaks(
    val: NDArray[np.float64],
    sig_abs: NDArray[np.float64],
    thresh_mask: NDArray[np.bool_],
    *,
    is_negative: bool,
) -> list[_Peak]:
    """Extract 8-connected smoothed-image extrema with plateau tie-breaking and island fallback."""
    if not bool(np.any(thresh_mask)):
        return []

    local_max = (val == ndimage.maximum_filter(val, size=3, mode="nearest")) & thresh_mask
    island_lbl, n_islands = ndimage.label(thresh_mask, structure=_STRUCT_8)
    has_peak = np.zeros(int(n_islands) + 1, dtype=np.bool_)
    peaks: list[_Peak] = []

    plateau_lbl, n_plateaus = ndimage.label(local_max, structure=_STRUCT_8)
    if n_plateaus > 0:
        plateau_slices = ndimage.find_objects(plateau_lbl)
        for k in range(1, int(n_plateaus) + 1):
            sl_j, sl_i = plateau_slices[k - 1]
            sub = plateau_lbl[sl_j, sl_i] == k
            dj, di = divmod(int(np.argmax(sub)), sub.shape[1])
            pj, pi = int(sl_j.start) + dj, int(sl_i.start) + di
            peaks.append((pj, pi, abs(float(sig_abs[pj, pi])), is_negative))
            has_peak[int(island_lbl[pj, pi])] = True

    if not bool(np.all(has_peak[1:])):
        island_slices = ndimage.find_objects(island_lbl)
        for k in range(1, int(n_islands) + 1):
            if has_peak[k]:
                continue
            sl_j, sl_i = island_slices[k - 1]
            masked_val = np.where(island_lbl[sl_j, sl_i] == k, val[sl_j, sl_i], -np.inf)
            dj, di = divmod(int(np.argmax(masked_val)), masked_val.shape[1])
            pj, pi = int(sl_j.start) + dj, int(sl_i.start) + di
            peaks.append((pj, pi, abs(float(sig_abs[pj, pi])), is_negative))

    return peaks


def _build_disk_stencil(n_grow: int) -> NDArray[np.bool_] | None:
    """Build the circular integer disk stencil ``dy**2 + dx**2 <= n_grow**2`` for dilation."""
    if n_grow <= 0:
        return None
    d = np.arange(-n_grow, n_grow + 1, dtype=np.int64)
    return np.asarray((d[:, None] ** 2 + d[None, :] ** 2) <= n_grow * n_grow, dtype=np.bool_)


def _grow_and_label_mask(
    mask: NDArray[np.bool_],
    disk: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.int32], int]:
    """Dilate one polarity mask with ``disk`` (if given) and label 8-connected components."""
    if not bool(np.any(mask)):
        return np.zeros(mask.shape, dtype=np.int32), 0
    grown = ndimage.binary_dilation(mask, structure=disk) if disk is not None else mask
    lbl, count = ndimage.label(grown, structure=_STRUCT_8)
    return np.asarray(lbl, dtype=np.int32), int(count)


def _accumulate_label_stats(
    lbl: NDArray[np.int32],
    count: int,
    roots: list[int],
    areas: dict[int, int],
    bboxes: dict[int, list[int]],
    overlap_counts: NDArray[np.intp] | None = None,
) -> None:
    """Accumulate per-root areas (minus optional overlaps) and inclusive bboxes for one polarity."""
    if count == 0:
        return
    counts = np.bincount(lbl.ravel(), minlength=count + 1)
    slices = ndimage.find_objects(lbl)
    for k in range(1, count + 1):
        root = roots[k]
        delta_area = int(counts[k]) - (int(overlap_counts[k]) if overlap_counts is not None else 0)
        areas[root] = areas.get(root, 0) + delta_area
        sl_j, sl_i = slices[k - 1]
        min_i, max_i = int(sl_i.start), int(sl_i.stop) - 1
        min_j, max_j = int(sl_j.start), int(sl_j.stop) - 1
        box = bboxes.get(root)
        if box is None:
            bboxes[root] = [min_i, max_i, min_j, max_j]
        else:
            if min_i < box[0]:
                box[0] = min_i
            if max_i > box[1]:
                box[1] = max_i
            if min_j < box[2]:
                box[2] = min_j
            if max_j > box[3]:
                box[3] = max_j


def _grow_and_merge_footprints(
    pos_thresh: NDArray[np.bool_],
    neg_thresh: NDArray[np.bool_],
    pos_peaks: Sequence[_Peak],
    neg_peaks: Sequence[_Peak],
    n_grow: int,
) -> _FootprintMergeResult:
    """Grow positive and negative masks independently and merge only on exact pixel overlap."""
    disk = _build_disk_stencil(n_grow)
    pos_lbl, n_pos = _grow_and_label_mask(pos_thresh, disk)
    neg_lbl, n_neg = _grow_and_label_mask(neg_thresh, disk)
    if n_pos == 0 and n_neg == 0:
        return _FootprintMergeResult(pos_lbl, neg_lbl, [-1], [-1], {})

    dsu = _DisjointSet(n_pos + n_neg)
    ov_pos_counts: NDArray[np.intp] | None = None
    if n_pos > 0 and n_neg > 0:
        ov = (pos_lbl > 0) & (neg_lbl > 0)
        if bool(np.any(ov)):
            ov_pos = pos_lbl[ov]
            ov_neg = neg_lbl[ov]
            stride = n_neg + 1
            pair_keys = np.unique(ov_pos.astype(np.int64) * np.int64(stride) + ov_neg.astype(np.int64))
            for key in pair_keys.tolist():
                p, n = divmod(key, stride)
                dsu.union(p - 1, n_pos + n - 1)
            ov_pos_counts = np.bincount(ov_pos, minlength=n_pos + 1)

    pos_roots = [-1] + [dsu.find(p - 1) for p in range(1, n_pos + 1)]
    neg_roots = [-1] + [dsu.find(n_pos + n - 1) for n in range(1, n_neg + 1)]

    areas: dict[int, int] = {}
    bboxes: dict[int, list[int]] = {}
    _accumulate_label_stats(pos_lbl, n_pos, pos_roots, areas, bboxes, overlap_counts=ov_pos_counts)
    _accumulate_label_stats(neg_lbl, n_neg, neg_roots, areas, bboxes)

    peaks_by_root: dict[int, list[_Peak]] = {root: [] for root in areas}
    for peak in pos_peaks:
        p = int(pos_lbl[peak[0], peak[1]])
        if p > 0:
            peaks_by_root[pos_roots[p]].append(peak)
    for peak in neg_peaks:
        n = int(neg_lbl[peak[0], peak[1]])
        if n > 0:
            peaks_by_root[neg_roots[n]].append(peak)

    merged = {
        root: _MergedFootprint(
            area=areas[root],
            min_i=bboxes[root][0],
            max_i=bboxes[root][1],
            min_j=bboxes[root][2],
            max_j=bboxes[root][3],
            peaks=tuple(peaks_by_root[root]),
        )
        for root in areas
    }
    return _FootprintMergeResult(pos_lbl, neg_lbl, pos_roots, neg_roots, merged)
