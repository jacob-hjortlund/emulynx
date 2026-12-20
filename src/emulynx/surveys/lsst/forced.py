"""LSST per-visit forced-photometry target selection over a trailing sliding window."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import require_float, require_int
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
    _map_oids_to_positions,
    _require_optional_frame,
    _require_visit_mjd,
    _score_pass_mask,
    _score_pass_mask_array,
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
