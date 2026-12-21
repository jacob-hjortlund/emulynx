"""Shared internal validation, ID-mapping, score-gating, and window helpers for LSST stages."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import (
    coerce_float64_array,
    coerce_int64_array,
    require_float,
    series_to_int64,
)
from ...batch import BatchWorkspace
from ...exceptions import CompatibilityError
from ...workspace import Workspace


def _validate_history_window(value: Any) -> float:
    """Validate a trailing history window [days] accepting finite values ``>= 0.0`` or ``+inf``."""
    return require_float(value, name="history_window", min_val=0.0, allow_inf=True)


def _require_visit_mjd(work: Workspace, *, stage_name: str) -> tuple[float, int]:
    """Validate active ``work.visit`` with finite MJD and return ``(visit_mjd, obs_idx)``."""
    visit = work.visit
    if visit is None:
        raise CompatibilityError(f"{stage_name} requires an active visit context (work.visit is None).")
    return require_float(visit.mjd, name="visit.mjd"), visit.obs_idx


def _require_optional_frame(work: Workspace | BatchWorkspace, key: str) -> pd.DataFrame | None:
    """Read ``work[key]`` and verify it is a ``pandas.DataFrame`` or ``None``."""
    val = work[key]
    if val is not None and not isinstance(val, pd.DataFrame):
        raise TypeError(f"work[{key!r}] must be a pandas.DataFrame or None, got {type(val).__name__}.")
    return val


def _sorted_unique_object_ids(
    objects: pd.DataFrame,
    *,
    caller: str,
    required_cols: tuple[str, ...] = ("local_object_id", "ra", "dec"),
) -> tuple[NDArray[np.int64], NDArray[np.int64] | None]:
    """Validate required object columns and unique IDs, returning sorted IDs and optional sort order."""
    for req_col in required_cols:
        if req_col not in objects.columns:
            raise ValueError(f"{caller} requires column {req_col!r} on objects.")
    raw_oids = series_to_int64(objects["local_object_id"], name="objects.local_object_id")
    if raw_oids.size <= 1 or bool(np.all(raw_oids[1:] > raw_oids[:-1])):
        return raw_oids, None
    obj_order = np.argsort(raw_oids, kind="mergesort").astype(np.int64, copy=False)
    oids_sorted = raw_oids[obj_order]
    if bool(np.any(oids_sorted[1:] == oids_sorted[:-1])):
        raise ValueError("objects.local_object_id values must be unique.")
    return oids_sorted, obj_order


def _extract_history_oids(
    raw_oids: NDArray[Any], oid_valid: NDArray[np.bool_] | None
) -> NDArray[np.int64] | None:
    """Coerce non-null archived ``local_object_id`` values to ``int64``, or ``None`` if all null."""
    if raw_oids.dtype == np.bool_:
        raise ValueError("history.detections.local_object_id must be integer-valued, not bool.")
    if raw_oids.size == 0:
        return None
    if oid_valid is not None:
        if not bool(oid_valid.any()):
            return None
        sub = raw_oids[oid_valid]
    else:
        if raw_oids.dtype.kind == "f" and bool(np.all(np.isnan(raw_oids))):
            return None
        sub = raw_oids
    if sub.dtype == np.int64:
        return sub
    return coerce_int64_array(sub, name="history.detections.local_object_id", ndim=1, exc_type=ValueError)


def _map_oids_to_positions(query_oids: NDArray[np.int64], obj_ids: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return index in strictly ascending ``obj_ids`` for each entry in ``query_oids`` (``-1`` if absent)."""
    pos = np.searchsorted(obj_ids, query_oids)
    in_bounds = pos < obj_ids.size
    safe_pos = np.minimum(pos, obj_ids.size - 1)
    matched = in_bounds & (obj_ids[safe_pos] == query_oids)
    return np.asarray(np.where(matched, pos, -1), dtype=np.int64)


def _history_array_to_float64(
    vals: NDArray[Any],
    valid_mask: NDArray[np.bool_] | None,
    *,
    name: str,
) -> NDArray[np.float64]:
    """Convert an archived ``(values, valid_mask)`` pair to ``float64`` with ``NaN`` placeholders."""
    if vals.dtype == np.float64:
        return vals
    if valid_mask is None:
        return coerce_float64_array(vals, name=name)
    if vals.dtype == np.bool_:
        raise ValueError(f"{name} cannot contain booleans.")
    out = np.full(vals.shape[0], np.nan, dtype=np.float64)
    if bool(valid_mask.any()):
        out[valid_mask] = coerce_float64_array(vals[valid_mask], name=name)
    return out


def _score_pass_mask_array(
    values: NDArray[Any] | None,
    valid_mask: NDArray[np.bool_] | None,
    *,
    min_score: float,
    context: str,
    n_rows: int,
) -> NDArray[np.bool_]:
    """Return boolean mask of rows passing ``score >= min_score`` from raw array and validity mask."""
    if values is None:
        return np.full(n_rows, min_score <= 1.0, dtype=np.bool_)
    arr = _history_array_to_float64(values, valid_mask, name=f"{context}.score")
    passes = np.isfinite(arr) & (arr >= min_score)
    if valid_mask is not None:
        passes &= valid_mask
    return np.asarray(passes, dtype=np.bool_)


def _score_pass_mask(df: pd.DataFrame, *, min_score: float, context: str) -> NDArray[np.bool_]:
    """Return boolean mask of ``df`` rows passing ``score >= min_score`` (absent score treated as 1.0)."""
    n_rows = len(df)
    if "score" not in df.columns:
        return _score_pass_mask_array(None, None, min_score=min_score, context=context, n_rows=n_rows)
    arr = coerce_float64_array(df["score"], name=f"{context}.score")
    return _score_pass_mask_array(arr, None, min_score=min_score, context=context, n_rows=n_rows)


def _fallback_non_chronological_scenes(batch: BatchWorkspace) -> None:
    """Mark any non-chronological chunk scenes fallback in O(1) when all chunk scenes are sorted."""
    ctx = batch.context
    if not ctx._obs_is_chronological:
        batch.mark_fallback(ctx.scene_ids[~ctx._scene_is_chronological])


def _has_fresh_obj_coords(detections: pd.DataFrame, batch: BatchWorkspace) -> bool:
    """Return True if ``detections`` carries ``obj_ra``/``obj_dec`` at least as recent as ``objects``."""
    return (
        "obj_ra" in detections.columns
        and "obj_dec" in detections.columns
        and batch.last_modified_stage("detections") >= batch.last_modified_stage("objects")
    )


def _non_increasing_obs_scenes(
    det_sid: NDArray[np.int64],
    det_obs_pos: NDArray[np.int64],
) -> NDArray[np.int64] | None:
    """Return scene IDs with duplicate or out-of-order ``obs_pos`` rows, or ``None`` if increasing."""
    if det_obs_pos.size <= 1 or bool(np.all(det_obs_pos[1:] > det_obs_pos[:-1])):
        return None
    ord_s = np.argsort(det_sid, kind="mergesort")
    s_sid = det_sid[ord_s]
    s_pos = det_obs_pos[ord_s]
    non_inc = (s_sid[1:] == s_sid[:-1]) & (s_pos[1:] <= s_pos[:-1])
    return s_sid[1:][non_inc] if bool(np.any(non_inc)) else None
