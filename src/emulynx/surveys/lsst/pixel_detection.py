"""LSST bipolar pixel-domain difference-image detection stage and helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import ndimage

from ..._disjoint_set import _DisjointSet
from ..._validation import require_bool, require_float, require_int
from ...images._moments import psf_det_sigma_px
from ...sampler import compute_psf_sigma
from ...stages import DetectionStage
from ...workspace import empty_detections_frame

if TYPE_CHECKING:
    from lightcurvelynx.survey_info import SurveyInfo

    from ...images.grid import ImagePlane
    from ...workspace import Workspace

__all__ = ["PixelDetection"]

_Peak = tuple[int, int, float, bool]

_STRUCT_8: NDArray[np.int8] = np.ones((3, 3), dtype=np.int8)
_STRUCT_8.flags.writeable = False

_EMPTY_PIXEL_DET_FRAME: pd.DataFrame = empty_detections_frame().assign(
    _peak_px_i=pd.Series([], dtype=np.int64),
    _peak_px_j=pd.Series([], dtype=np.int64),
    _peak_is_negative=pd.Series([], dtype=np.bool_),
    _fp_min_i=pd.Series([], dtype=np.int64),
    _fp_max_i=pd.Series([], dtype=np.int64),
    _fp_min_j=pd.Series([], dtype=np.int64),
    _fp_max_j=pd.Series([], dtype=np.int64),
)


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
    sig_map: NDArray[np.float64],
    thresh_mask: NDArray[np.bool_],
    *,
    is_negative: bool,
) -> list[_Peak]:
    """Extract 8-connected smoothed-image extrema with plateau tie-breaking and island fallback."""
    local_max = (val == ndimage.maximum_filter(val, size=3, mode="nearest")) & thresh_mask
    island_lbl, n_islands = ndimage.label(thresh_mask, structure=_STRUCT_8)
    has_peak = np.zeros(int(n_islands) + 1, dtype=np.bool_)
    peaks: list[_Peak] = []

    plateau_lbl, n_plateaus = ndimage.label(local_max, structure=_STRUCT_8)
    plateau_slices = ndimage.find_objects(plateau_lbl)
    for k in range(1, int(n_plateaus) + 1):
        sl_j, sl_i = plateau_slices[k - 1]
        sub = plateau_lbl[sl_j, sl_i] == k
        dj, di = divmod(int(np.argmax(sub)), sub.shape[1])
        pj, pi = int(sl_j.start) + dj, int(sl_i.start) + di
        peaks.append((pj, pi, abs(float(sig_map[pj, pi])), is_negative))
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
            peaks.append((pj, pi, abs(float(sig_map[pj, pi])), is_negative))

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
        peaks_by_root[pos_roots[p]].append(peak)
    for peak in neg_peaks:
        n = int(neg_lbl[peak[0], peak[1]])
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


def _select_emitted_detections(
    candidates: pd.DataFrame,
    diff_plane: ImagePlane,
    merge_res: _FootprintMergeResult,
    i_det0: int,
    j_det0: int,
    *,
    scene_id: int,
    obs_idx: int,
    deblend: bool,
    max_deblend_area: int,
) -> pd.DataFrame | None:
    """Filter merged footprints by candidate containment and emit canonical detection rows."""
    ra = candidates["ra"].to_numpy(dtype=np.float64, copy=False)
    dec = candidates["dec"].to_numpy(dtype=np.float64, copy=False)
    cx, cy = diff_plane.sky_to_pixel(ra, dec)
    det_h, det_w = merge_res.pos_lbl.shape
    ci = np.floor(cx + 0.5).astype(np.int64) - i_det0
    cj = np.floor(cy + 0.5).astype(np.int64) - j_det0
    in_det = (ci >= 0) & (ci < det_w) & (cj >= 0) & (cj < det_h)
    ci_in, cj_in = ci[in_det], cj[in_det]
    hit_roots: set[int] = set()
    for lbl, roots in (
        (merge_res.pos_lbl, merge_res.pos_roots),
        (merge_res.neg_lbl, merge_res.neg_roots),
    ):
        hits = lbl[cj_in, ci_in]
        for k in hits[hits > 0].tolist():
            hit_roots.add(roots[k])
    if not hit_roots:
        return None
    off_i, off_j = i_det0 + diff_plane.origin_i, j_det0 + diff_plane.origin_j
    rows: list[tuple[int, int, float, bool, int, int, int, int]] = []
    for root in sorted(hit_roots):
        fp = merge_res.merged[root]
        ordered = sorted(fp.peaks, key=lambda pk: (-pk[2], pk[0], pk[1]))
        chosen = ordered if (deblend and fp.area <= max_deblend_area) else ordered[:1]
        box = (fp.min_i + off_i, fp.max_i + off_i, fp.min_j + off_j, fp.max_j + off_j)
        rows.extend((pi, pj, sig, is_neg, *box) for pj, pi, sig, is_neg in chosen)
    n_det = len(rows)
    i_det = np.array([r[0] for r in rows], dtype=np.int64)
    j_det = np.array([r[1] for r in rows], dtype=np.int64)
    det_ra, det_dec = diff_plane.pixel_to_sky((i_det + i_det0).astype(float), (j_det + j_det0).astype(float))
    nan_c = np.full(n_det, np.nan, dtype=np.float64)
    populated: dict[str, object] = {
        "scene_id": np.full(n_det, scene_id, dtype=np.int64),
        "obs_idx": np.full(n_det, obs_idx, dtype=np.int64),
        "ra": det_ra,
        "dec": det_dec,
        "snr": np.array([r[2] for r in rows], dtype=np.float64),
        "local_object_id": pd.arrays.IntegerArray(
            np.zeros(n_det, np.int64), np.ones(n_det, np.bool_), copy=False
        ),
        "_peak_px_i": i_det + off_i,
        "_peak_px_j": j_det + off_j,
        "_peak_is_negative": np.array([r[3] for r in rows], dtype=np.bool_),
        **{
            c: np.array([r[4 + k] for r in rows], dtype=np.int64)
            for k, c in enumerate(("_fp_min_i", "_fp_max_i", "_fp_min_j", "_fp_max_j"))
        },
    }
    return pd.DataFrame({col: populated.get(col, nan_c) for col in _EMPTY_PIXEL_DET_FRAME.columns}, copy=True)


class PixelDetection(DetectionStage):
    """LSST bipolar pixel-domain difference-image detection stage.

    Parameters
    ----------
    detection_threshold : float, default 5.0
        Strictly positive finite significance threshold ``|S| >= threshold`` [sigma].
    footprint_grow_nsigma : float, default 2.4
        Non-negative finite isotropic growth multiplier [PSF sigma].
    deblend : bool, default False
        Emit all peaks in merged footprints with area ``<= max_deblend_footprint_area``;
        otherwise emit only the highest-``|S|`` peak per merged footprint.
    max_deblend_footprint_area : int, default 10_000
        Strictly positive merged-footprint area cap [px] for multi-peak emission.

    Raises
    ------
    TypeError
        If ``deblend`` is not a ``bool`` or ``max_deblend_footprint_area`` is not an ``int``
        (including ``bool``).
    ValueError
        If ``detection_threshold`` or ``footprint_grow_nsigma`` is non-finite, boolean, or
        outside its valid bounds, or if ``max_deblend_footprint_area < 1``.

    Notes
    -----
    Intentional emulation simplifications relative to a full LSST detection stack:

    - Only footprints containing a ``candidates`` entry are emitted (zero pure-noise detections).
    - ``snr`` reports positive ``|S|`` at the smoothed detection peak.
    - ``deblend=True`` emits all peaks of the merged footprint without heavy-footprint flux
      apportionment, applying ``max_deblend_footprint_area`` post-merge; per-peak polarity is
      recorded in ``_peak_is_negative``.
    - Footprint growth is clipped to the kernel-shrunk full-support interior; background
      re-subtraction and pixel/mask planes are omitted.
    - Internal ``_peak_px_i``, ``_peak_px_j``, and ``_fp_min_i.._fp_max_j`` columns are
      visit-pointing global ``int64`` coordinates with inclusive footprint bounds.
    """

    reads: tuple[str, ...] = ("candidates", "psf", "difference_image")
    writes: tuple[str, ...] = ("detections",)
    provides_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("scene_id", "obs_idx", "ra", "dec", "snr")
    }

    def __init__(
        self,
        *,
        detection_threshold: float = 5.0,
        footprint_grow_nsigma: float = 2.4,
        deblend: bool = False,
        max_deblend_footprint_area: int = 10_000,
    ) -> None:
        self._detection_threshold = require_float(
            detection_threshold, name="detection_threshold", min_val=0.0, strict_min=True
        )
        self._footprint_grow_nsigma = require_float(
            footprint_grow_nsigma, name="footprint_grow_nsigma", min_val=0.0
        )
        self._deblend = require_bool(deblend, name="deblend")
        self._max_deblend_footprint_area = require_int(
            max_deblend_footprint_area, name="max_deblend_footprint_area", min_val=1
        )

    @property
    def detection_threshold(self) -> float:
        """Return the bipolar detection significance threshold [sigma]."""
        return self._detection_threshold

    @property
    def footprint_grow_nsigma(self) -> float:
        """Return the isotropic footprint growth multiplier [PSF sigma]."""
        return self._footprint_grow_nsigma

    @property
    def deblend(self) -> bool:
        """Return whether multi-peak emission is enabled within the area cap."""
        return self._deblend

    @property
    def max_deblend_footprint_area(self) -> int:
        """Return the maximum merged-footprint area [px] eligible for deblending."""
        return self._max_deblend_footprint_area

    def required_interaction_radius(self, survey_info: SurveyInfo, *, stamp_size: int | None = None) -> float:
        """Return baseline footprint-merge interaction radius [arcsec] for ``survey_info``.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Unused square cutout width [px].

        Returns
        -------
        float
            ``2 * footprint_grow_nsigma * max(psf_sigma)`` [arcsec], or ``0.0`` when
            ``deblend=True``, growth is ``0.0``, empty, or seeing columns are absent.
        """
        _ = stamp_size
        obs = survey_info.obstable
        if (
            self._deblend
            or self._footprint_grow_nsigma == 0.0
            or len(obs) == 0
            or ("psf_footprint" not in obs and "seeing" not in obs)
        ):
            return 0.0
        return (
            2.0
            * self._footprint_grow_nsigma
            * float(np.max(compute_psf_sigma(obs, np.arange(len(obs), dtype=np.int64))))
        )

    def _detect_visit(self, work: Workspace) -> pd.DataFrame | None:
        """Run detection pipeline for one visit, returning ``None`` when no peaks are emitted."""
        candidates = work["candidates"]
        if len(candidates) == 0:
            return None
        diff_plane = work["difference_image"]
        if diff_plane is None:
            return None
        visit = work.visit
        assert visit is not None
        sigma_px = psf_det_sigma_px(work["psf"].estimated, visit.obs_idx, diff_plane.pixel_scale)
        smoothed = _smooth_difference_interior(diff_plane, sigma_px)
        if smoothed is None:
            return None
        smooth_data, sig_map, i_det0, j_det0 = smoothed
        pos_t, neg_t = sig_map >= self._detection_threshold, (-sig_map) >= self._detection_threshold
        has_p, has_n = bool(np.any(pos_t)), bool(np.any(neg_t))
        if not has_p and not has_n:
            return None
        pos_pk = _extract_polarity_peaks(smooth_data, sig_map, pos_t, is_negative=False) if has_p else []
        neg_pk = _extract_polarity_peaks(-smooth_data, sig_map, neg_t, is_negative=True) if has_n else []
        n_grow = int(self._footprint_grow_nsigma * sigma_px + 0.5)
        merge_res = _grow_and_merge_footprints(pos_t, neg_t, pos_pk, neg_pk, n_grow)
        return _select_emitted_detections(
            candidates,
            diff_plane,
            merge_res,
            i_det0,
            j_det0,
            scene_id=work.scene.scene_id,
            obs_idx=visit.obs_idx,
            deblend=self._deblend,
            max_deblend_area=self._max_deblend_footprint_area,
        )

    def run(self, work: Workspace) -> None:
        """Detect candidate-bearing bipolar footprints on ``work["difference_image"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``candidates``, ``psf``, and
            ``difference_image``.
        """
        out = self._detect_visit(work)
        work["detections"] = _EMPTY_PIXEL_DET_FRAME.copy(deep=True) if out is None else out
