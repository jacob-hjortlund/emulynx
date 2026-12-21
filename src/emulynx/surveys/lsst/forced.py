"""LSST per-visit forced-photometry target selection over a trailing sliding window."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import _not_in_sorted_int64, coerce_float64_array, require_float, require_int
from ...batch import BatchContext, BatchWorkspace
from ...hats_io import _canonicalize_1d_sky_coords
from ...stages import ForcedSelectionStage
from ...workspace import (
    ProductSpec,
    SceneHistory,
    Workspace,
    _extract_nonnull_int64,
    empty_forced_targets_frame,
)
from ._common import (
    _extract_history_oids,
    _fallback_non_chronological_scenes,
    _has_fresh_obj_coords,
    _map_oids_to_positions,
    _require_optional_frame,
    _require_visit_mjd,
    _score_pass_mask,
    _score_pass_mask_array,
    _screen_single_object_batch,
    _sorted_unique_object_ids,
    _validate_history_window,
)

__all__ = [
    "ForcedSelection",
]


def _extract_history_qualifying_oids(
    history: SceneHistory,
    *,
    min_mjd: float,
    visit_mjd: float,
    min_score: float,
) -> NDArray[np.int64] | None:
    """Return ``int64`` object IDs of qualifying archived in-window detections, or ``None`` if none."""
    if history.n_detections == 0:
        return None
    hist_cols = history.detection_column_arrays(
        ("local_object_id", "score"), min_mjd=min_mjd, max_mjd=visit_mjd
    )
    oid_entry = hist_cols.get("local_object_id")
    if oid_entry is None:
        return None
    score_entry = hist_cols.get("score")

    raw_oids, oid_valid = oid_entry
    score_vals, score_valid = (None, None) if score_entry is None else score_entry
    score_pass = _score_pass_mask_array(
        score_vals, score_valid, min_score=min_score, context="ForcedSelection", n_rows=raw_oids.shape[0]
    )
    valid_oids = _extract_history_oids(raw_oids, oid_valid)
    if valid_oids is None:
        return None
    sub_pass = score_pass if oid_valid is None else score_pass[oid_valid]
    if not bool(sub_pass.any()):
        return None
    return valid_oids if bool(sub_pass.all()) else valid_oids[sub_pass]


def _extract_current_qualifying_oids(
    detections: pd.DataFrame | None,
    *,
    min_score: float,
) -> NDArray[np.int64] | None:
    """Return ``int64`` object IDs of qualifying current-visit detections, or ``None`` if none."""
    if detections is None or len(detections) == 0 or "local_object_id" not in detections.columns:
        return None
    score_pass = _score_pass_mask(detections, min_score=min_score, context="ForcedSelection")
    cur_oids, valid_mask = _extract_nonnull_int64(
        detections["local_object_id"], name="detections.local_object_id"
    )
    if cur_oids.size == 0:
        return None
    sub_pass = score_pass if valid_mask is None else score_pass[valid_mask]
    if not bool(sub_pass.any()):
        return None
    return cur_oids if bool(sub_pass.all()) else cur_oids[sub_pass]


def _accumulate_oid_counts(
    counts: NDArray[np.int64],
    query_oids: NDArray[np.int64] | None,
    oids_sorted: NDArray[np.int64],
) -> None:
    """Increment ``counts`` at matching positions in strictly ascending ``oids_sorted``."""
    if query_oids is None or query_oids.size == 0:
        return
    pos = _map_oids_to_positions(query_oids, oids_sorted)
    matched = pos >= 0
    if bool(matched.any()):
        counts += np.bincount(pos[matched], minlength=oids_sorted.size)


def _prepare_forced_batch_inputs(
    batch: BatchWorkspace,
    objects: pd.DataFrame,
    detections: pd.DataFrame,
) -> (
    tuple[
        pd.DataFrame,
        pd.DataFrame,
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
    ]
    | None
):
    """Validate fast-path 1-object assumptions for ``ForcedSelection.run_batch``, pruning fallbacks."""
    for req_col in ("scene_id", "local_object_id", "ra", "dec"):
        if req_col not in objects.columns:
            raise ValueError(f"ForcedSelection requires column {req_col!r} on objects.")
    for req_col in ("scene_id", "obs_idx", "local_object_id"):
        if req_col not in detections.columns:
            raise ValueError(f"ForcedSelection requires column {req_col!r} on detections.")

    ctx = batch.context
    screen = _screen_single_object_batch(ctx, objects, detections, require_matching_scenes=False)
    det_sid, det_obs_pos, obj_sid = screen.det_sid, screen.det_obs_pos, screen.obj_sid
    o_ord, o_sids = screen.o_ord, screen.o_sids
    if screen.bad_parts:
        bad_sids = np.unique(np.concatenate(screen.bad_parts))
        batch.mark_fallback(bad_sids)
        rem_obj = _require_optional_frame(batch, "objects")
        rem_det = _require_optional_frame(batch, "detections")
        if rem_obj is None or len(rem_obj) == 0 or rem_det is None or len(rem_det) == 0:
            return None
        objects, detections = rem_obj, rem_det
        keep_d = _not_in_sorted_int64(det_sid, bad_sids)
        det_sid, det_obs_pos = det_sid[keep_d], det_obs_pos[keep_d]
        obj_sid = obj_sid[_not_in_sorted_int64(obj_sid, bad_sids)]
        o_ord = np.argsort(obj_sid, kind="mergesort").astype(np.int64, copy=False)
        o_sids = obj_sid[o_ord]

    s_slots = ctx._scene_slots(o_sids)
    return objects, detections, det_sid, det_obs_pos, s_slots, o_sids, o_ord


def _build_active_obs_slice(
    ctx: BatchContext,
    s_slots: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]] | None:
    """Compact chunk observations strictly to active object-bearing scene slots ``s_slots``."""
    obs_starts = ctx.scene_obs_offsets[s_slots]
    obs_counts = ctx.scene_obs_offsets[s_slots + 1] - obs_starts
    total_act = int(obs_counts.sum())
    if total_act == 0:
        return None
    n_obj = s_slots.shape[0]
    if n_obj == ctx.n_scenes and (n_obj <= 1 or bool(np.all(s_slots[1:] > s_slots[:-1]))):
        return obs_starts, obs_counts, ctx.scene_obs_offsets, np.arange(total_act, dtype=np.int64)
    act_offsets = np.empty(n_obj + 1, dtype=np.int64)
    act_offsets[0] = 0
    np.cumsum(obs_counts, out=act_offsets[1:])
    local_pos = np.arange(total_act, dtype=np.int64) - np.repeat(act_offsets[:-1], obs_counts)
    act_obs_pos = np.repeat(obs_starts, obs_counts) + local_pos
    return obs_starts, obs_counts, act_offsets, act_obs_pos


def _compute_windowed_qual_counts(
    act_offsets: NDArray[np.int64],
    obs_counts: NDArray[np.int64],
    act_scene_idx: NDArray[np.int64],
    n_obj: int,
    act_mjd: NDArray[np.float64],
    is_qual: NDArray[np.int64],
    history_window: float,
) -> NDArray[np.int64]:
    """Compute exact per-visit in-window qualifying detection counts across active object scenes."""
    global_cs = np.cumsum(is_qual, dtype=np.int64)
    prev_end = act_offsets[:-1] - 1
    scene_base = np.where(prev_end >= 0, global_cs[np.maximum(prev_end, 0)], 0)
    hi = global_cs - np.repeat(scene_base, obs_counts)
    if math.isinf(history_window):
        return np.asarray(hi, dtype=np.int64)

    qual_pos = np.flatnonzero(is_qual > 0)
    if qual_pos.size == 0:
        return np.asarray(hi, dtype=np.int64)
    p = np.searchsorted(qual_pos, act_offsets[:-1], side="left")
    first_q = qual_pos[np.minimum(p, qual_pos.size - 1)]
    has_q = (p < qual_pos.size) & (first_q < act_offsets[1:])
    last_vis_mjd = act_mjd[np.maximum(act_offsets[1:] - 1, 0)]
    needs_win = has_q & (act_mjd[first_q] < (last_vis_mjd - history_window))
    if not bool(np.any(needs_win)):
        return np.asarray(hi, dtype=np.int64)

    vis_mask = needs_win[act_scene_idx]
    vis_sid_idx = act_scene_idx[vis_mask]
    vis_thresh = act_mjd[vis_mask] - history_window
    q_mask = vis_mask & (is_qual > 0)
    qual_mjd = act_mjd[q_mask]
    qual_sid_idx = act_scene_idx[q_mask]

    q_counts = np.bincount(qual_sid_idx, minlength=n_obj)
    q_starts = np.empty(n_obj, dtype=np.int64)
    q_starts[0] = 0
    if n_obj > 1:
        np.cumsum(q_counts[:-1], out=q_starts[1:])

    uniq_t = np.unique(np.concatenate((qual_mjd, vis_thresh)))
    stride = int(uniq_t.size) + 1
    q_keys = qual_sid_idx * stride + np.searchsorted(uniq_t, qual_mjd)
    t_keys = vis_sid_idx * stride + np.searchsorted(uniq_t, vis_thresh)
    lo = np.searchsorted(q_keys, t_keys, side="left") - q_starts[vis_sid_idx]

    hi[vis_mask] -= lo
    return np.asarray(hi, dtype=np.int64)


def _resolve_forced_target_coords(
    batch: BatchWorkspace,
    objects: pd.DataFrame,
    detections: pd.DataFrame,
    o_ord: NDArray[np.int64],
    act_scene_idx: NDArray[np.int64],
    s_sids: NDArray[np.int64],
    sel_pos: NDArray[np.int64],
    ffill: NDArray[np.int64],
    act_to_det: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Resolve canonical running or stationary ``(obj_ra, obj_dec)`` for selected forced visits."""
    if _has_fresh_obj_coords(detections, batch):
        det_obj_ra = coerce_float64_array(detections["obj_ra"], name="detections.obj_ra")
        det_obj_dec = coerce_float64_array(detections["obj_dec"], name="detections.obj_dec")
        src_det = act_to_det[ffill[sel_pos]]
        return _canonicalize_1d_sky_coords(
            det_obj_ra[src_det], det_obj_dec[src_det], caller="ForcedSelection"
        )

    if batch._modified_stage_count("objects") != 1:
        batch.mark_fallback(np.unique(s_sids[act_scene_idx[sel_pos]]))
        return None

    obj_ra, obj_dec = _canonicalize_1d_sky_coords(objects["ra"], objects["dec"], caller="ForcedSelection")
    s_ra, s_dec = obj_ra[o_ord], obj_dec[o_ord]
    sel_scene = act_scene_idx[sel_pos]
    return s_ra[sel_scene], s_dec[sel_scene]


class ForcedSelection(ForcedSelectionStage):
    """LSST per-visit forced-photometry target selector mirroring ``diaPipe`` selection.

    Selects every catalog object with at least ``history_threshold`` qualifying
    (``score >= min_score``) detections inside the inclusive trailing window
    ``[visit.mjd - history_window, visit.mjd]`` [days] across both archived ``history``
    and current-visit ``detections``. Because current-visit detections are counted
    alongside archived history, forced photometry begins on the ``history_threshold``-th
    qualifying detection itself (visit 2 under LSST defaults), emitting each selected
    object's current post-update canonical sky coordinates ``(obj_ra, obj_dec)`` [deg].

    Parameters
    ----------
    history_threshold : int, default 2
        Minimum number of qualifying in-window detections required for an object to
        receive forced photometry in the current visit (``>= 1``).
    min_score : float, default 0.5
        Minimum finite detection ``score`` [dimensionless] required for a detection
        to count toward ``history_threshold``. When ``"score"`` is absent from a
        detection table or archived history, every row is treated as unvetted ``1.0``.
    history_window : float, default 360.0
        Trailing sliding window duration in days [d] (finite ``>= 0.0`` or ``+inf``
        for unbounded history). Detections older than ``visit.mjd - history_window``
        do not count toward eligibility.

    Raises
    ------
    ValueError
        If ``history_threshold`` is not an integer ``>= 1``, ``min_score`` is
        non-finite or boolean, or ``history_window`` is invalid (booleans rejected).

    Notes
    -----
    Null, ``NaN``, or non-finite ``score`` values fail the ``min_score`` cut, and
    boolean ``score`` columns raise ``ValueError``. Detection rows with null
    ``local_object_id`` are ignored. Selected targets are emitted in ascending
    ``local_object_id`` order with canonicalized ``(obj_ra, obj_dec)`` [deg].
    """

    reads: tuple[str, ...] = ("detections", "objects", "history")
    writes: tuple[str | ProductSpec, ...] = ("forced_targets",)
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("local_object_id",),
        "objects": ("local_object_id", "ra", "dec"),
    }

    def __init__(
        self,
        history_threshold: int = 2,
        min_score: float = 0.5,
        history_window: float = 360.0,
    ) -> None:
        self._history_threshold: int = require_int(
            history_threshold, name="history_threshold", min_val=1, exc_type=ValueError
        )
        self._min_score: float = require_float(min_score, name="min_score")
        self._history_window: float = _validate_history_window(history_window)

    @property
    def history_threshold(self) -> int:
        """Return the minimum number of qualifying in-window detections [count]."""
        return self._history_threshold

    @property
    def min_score(self) -> float:
        """Return the minimum finite detection ``score`` threshold [dimensionless]."""
        return self._min_score

    @property
    def history_window(self) -> float:
        """Return the trailing history window duration in days [d] (``+inf`` if unbounded)."""
        return self._history_window

    def run(self, work: Workspace) -> None:
        """Select eligible objects for forced photometry and write ``work["forced_targets"]``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections``, ``objects``,
            ``history``, and visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None``.
        TypeError
            If ``work["objects"]`` or ``work["detections"]`` is neither a
            ``pandas.DataFrame`` nor ``None``.
        ValueError
            If ``visit.mjd`` is non-finite, required object columns are missing,
            ``objects["local_object_id"]`` contains duplicates, coordinates or IDs
            are invalid, or ``score`` is boolean.
        """
        visit_mjd, visit_obs_idx = _require_visit_mjd(work, stage_name="ForcedSelection")
        objects = _require_optional_frame(work, "objects")
        if objects is None or len(objects) == 0:
            work["forced_targets"] = empty_forced_targets_frame()
            return
        detections = _require_optional_frame(work, "detections")

        oids_sorted, obj_order = _sorted_unique_object_ids(objects, caller="ForcedSelection")
        min_mjd = visit_mjd - self._history_window
        history: SceneHistory = work["history"]

        hist_oids = _extract_history_qualifying_oids(
            history, min_mjd=min_mjd, visit_mjd=visit_mjd, min_score=self._min_score
        )
        cur_oids = _extract_current_qualifying_oids(detections, min_score=self._min_score)
        if hist_oids is None and cur_oids is None:
            work["forced_targets"] = empty_forced_targets_frame()
            return

        counts = np.zeros(oids_sorted.size, dtype=np.int64)
        _accumulate_oid_counts(counts, hist_oids, oids_sorted)
        _accumulate_oid_counts(counts, cur_oids, oids_sorted)
        sel_idx = np.flatnonzero(counts >= self._history_threshold)
        if sel_idx.size == 0:
            work["forced_targets"] = empty_forced_targets_frame()
            return
        sel_oids = oids_sorted[sel_idx]
        sel_rows = sel_idx if obj_order is None else obj_order[sel_idx]
        sel_ra, sel_dec = _canonicalize_1d_sky_coords(
            objects["ra"].iloc[sel_rows], objects["dec"].iloc[sel_rows], caller="ForcedSelection"
        )

        n_sel = sel_oids.shape[0]
        work["forced_targets"] = pd.DataFrame(
            {
                "scene_id": np.full(n_sel, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n_sel, visit_obs_idx, dtype=np.int64),
                "local_object_id": sel_oids,
                "obj_ra": sel_ra,
                "obj_dec": sel_dec,
            }
        )

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Select eligible forced-photometry targets in batch across object-bearing 1-component scenes.

        Routes non-chronological scenes to loop fallback, skips undetected (``D = 0``) scenes in
        ``O(1)``, evaluates exact visit-position cumulative counts minus vectorized exact
        ``float64`` sliding-window expirations without falling back when forced baselines outlive
        :attr:`history_window`, forward-fills running post-update coordinates ``(obj_ra, obj_dec)``
        in ``O(N_active_obs)``, and writes ``batch["forced_targets"]`` in one shot.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene batch workspace for the active chunk.

        Raises
        ------
        TypeError
            If ``batch["objects"]`` or ``batch["detections"]`` is neither a DataFrame nor ``None``.
        ValueError
            If required columns are missing or numeric/score fields are invalid.
        """
        _fallback_non_chronological_scenes(batch)
        objects = _require_optional_frame(batch, "objects")
        detections = _require_optional_frame(batch, "detections")
        if (
            batch.active_scene_ids.size == 0
            or objects is None
            or len(objects) == 0
            or detections is None
            or len(detections) == 0
        ):
            batch["forced_targets"] = empty_forced_targets_frame()
            return

        prepared = _prepare_forced_batch_inputs(batch, objects, detections)
        if prepared is None:
            batch["forced_targets"] = empty_forced_targets_frame()
            return
        objects, detections, det_sid, det_obs_pos, s_slots, s_sids, o_ord = prepared

        ctx = batch.context
        sliced = _build_active_obs_slice(ctx, s_slots)
        if sliced is None:
            batch["forced_targets"] = empty_forced_targets_frame()
            return
        obs_starts, obs_counts, act_offsets, act_obs_pos = sliced
        n_obj = s_slots.shape[0]
        total_act = act_obs_pos.shape[0]

        act_mjd = ctx._obs_mjd_col[act_obs_pos]
        act_obs_idx = ctx._obs_idx_col[act_obs_pos]
        act_scene_idx = np.repeat(np.arange(n_obj, dtype=np.int64), obs_counts)

        det_si = np.searchsorted(s_sids, det_sid)
        in_objs = (det_si < n_obj) & (s_sids[np.minimum(det_si, n_obj - 1)] == det_sid)
        if not bool(np.any(in_objs)):
            batch["forced_targets"] = empty_forced_targets_frame()
            return
        det_rows_in = np.flatnonzero(in_objs)
        det_si_in = det_si[det_rows_in]
        det_act_pos = act_offsets[det_si_in] + (det_obs_pos[det_rows_in] - obs_starts[det_si_in])

        qual_all = _score_pass_mask(detections, min_score=self._min_score, context="ForcedSelection")
        is_qual = np.zeros(total_act, dtype=np.int64)
        is_qual[det_act_pos[qual_all[det_rows_in]]] = 1

        counts = _compute_windowed_qual_counts(
            act_offsets, obs_counts, act_scene_idx, n_obj, act_mjd, is_qual, self._history_window
        )

        det_marker = np.full(total_act, -1, dtype=np.int64)
        act_to_det = np.full(total_act, -1, dtype=np.int64)
        det_marker[det_act_pos] = det_act_pos
        act_to_det[det_act_pos] = det_rows_in
        ffill = np.maximum.accumulate(det_marker)
        row_scene_start = np.repeat(act_offsets[:-1], obs_counts)

        selected = (counts >= self._history_threshold) & (ffill >= row_scene_start)
        if not bool(np.any(selected)):
            batch["forced_targets"] = empty_forced_targets_frame()
            return

        sel_pos = np.flatnonzero(selected).astype(np.int64, copy=False)
        resolved = _resolve_forced_target_coords(
            batch, objects, detections, o_ord, act_scene_idx, s_sids, sel_pos, ffill, act_to_det
        )
        if resolved is None:
            batch["forced_targets"] = empty_forced_targets_frame()
            return
        sel_ra, sel_dec = resolved
        n_sel = sel_pos.shape[0]
        batch["forced_targets"] = pd.DataFrame(
            {
                "scene_id": s_sids[act_scene_idx[sel_pos]],
                "obs_idx": act_obs_idx[sel_pos],
                "local_object_id": np.zeros(n_sel, dtype=np.int64),
                "obj_ra": sel_ra,
                "obj_dec": sel_dec,
            }
        )
