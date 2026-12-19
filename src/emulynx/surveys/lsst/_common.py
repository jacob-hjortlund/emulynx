"""Shared internal validation, ID-mapping, and score-gating helpers for LSST alert stages."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import coerce_float64_array, require_float, series_to_int64
from ...exceptions import CompatibilityError
from ...workspace import Workspace


def _require_visit_mjd(work: Workspace, *, stage_name: str) -> tuple[float, int]:
    """Validate active ``work.visit`` with finite MJD and return ``(visit_mjd, obs_idx)``."""
    visit = work.visit
    if visit is None:
        raise CompatibilityError(f"{stage_name} requires an active visit context (work.visit is None).")
    return require_float(visit.mjd, name="visit.mjd"), visit.obs_idx


def _require_optional_frame(work: Workspace, key: str) -> pd.DataFrame | None:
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
    if values.dtype == object and valid_mask is not None:
        passes = np.zeros(n_rows, dtype=np.bool_)
        if bool(valid_mask.any()):
            sub = coerce_float64_array(values[valid_mask], name=f"{context}.score")
            passes[valid_mask] = np.isfinite(sub) & (sub >= min_score)
        return passes
    arr = values if values.dtype == np.float64 else coerce_float64_array(values, name=f"{context}.score")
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
