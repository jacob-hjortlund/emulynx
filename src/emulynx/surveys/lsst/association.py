"""LSST per-visit detection-to-object association stages on the celestial sphere."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.csgraph import maximum_bipartite_matching, min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from ..._validation import (
    _sorted_run_spans,
    coerce_float64_array,
    has_default_range_index,
    require_float,
    series_to_int64,
)
from ...batch import BatchContext, BatchWorkspace, _method_owner
from ...hats_io import (
    _canonicalize_1d_sky_coords,
    _chord_upper_bound,
    _sky_to_unit_vectors_canon,
    angular_separation_arcsec,
)
from ...sampler import _TABULAR_DRAW_KEY_COLUMNS, _sky_to_tangent_validated
from ...stages import AssociationStage
from ...vetting import _IMAGE_DRAW_KEY_COLS
from ...workspace import (
    ProductSpec,
    Workspace,
    _build_new_objects_frame,
    _replace_frame_columns,
    _safe_concat_frames,
    empty_objects_frame,
)
from ._common import (
    _fallback_non_chronological_scenes,
    _has_fresh_obj_coords,
    _non_increasing_obs_scenes,
    _require_optional_frame,
    _require_visit_mjd,
    _score_pass_mask,
    _sorted_unique_object_ids,
)

__all__ = [
    "BipartiteAssociation",
    "NearestNeighbourAssociation",
]

_BIPARTITE_MAX_RADIUS_ARCSEC: float = 89.999 * 3600.0
_DENSE_PAIR_LIMIT: int = 256


def _optional_float_col(df: pd.DataFrame, col: str, *, context: str) -> NDArray[np.float64] | None:
    """Coerce optional numeric column ``col`` from ``df`` to ``float64``, or return ``None`` if absent."""
    if col not in df.columns:
        return None
    return coerce_float64_array(df[col], name=f"{context}.{col}")


def _neg_finite_sort_key(df: pd.DataFrame, col: str, *, context: str) -> NDArray[np.float64]:
    """Return ``-value`` for finite entries and ``+inf`` for non-finite entries in ``df[col]``."""
    arr = coerce_float64_array(df[col], name=f"{context}.{col}")
    return np.asarray(np.where(np.isfinite(arr), -arr, np.inf), dtype=np.float64)


def _canonical_det_order(
    det_df: pd.DataFrame,
    det_ra: NDArray[np.float64],
    det_dec: NDArray[np.float64],
    *,
    context: str,
) -> NDArray[np.int64]:
    """Return canonical detection index ordering by ``(ra, dec)`` with deterministic coincident tie-breaks."""
    n_det = det_ra.shape[0]
    if n_det <= 1:
        return np.arange(n_det, dtype=np.int64)
    order = np.lexsort((det_dec, det_ra)).astype(np.int64, copy=False)
    s_ra = det_ra[order]
    s_dec = det_dec[order]
    if not bool(np.any((s_ra[1:] == s_ra[:-1]) & (s_dec[1:] == s_dec[:-1]))):
        return order

    keys: list[NDArray[np.int64] | NDArray[np.float64]] = []
    if "score" in det_df.columns:
        keys.append(_neg_finite_sort_key(det_df, "score", context=context))
    if "snr" in det_df.columns:
        keys.append(_neg_finite_sort_key(det_df, "snr", context=context))
    if all(col in det_df.columns for col in _TABULAR_DRAW_KEY_COLUMNS):
        for col in reversed(_TABULAR_DRAW_KEY_COLUMNS):
            keys.append(series_to_int64(det_df[col], name=f"{context}.{col}"))
    elif all(col in det_df.columns for col in _IMAGE_DRAW_KEY_COLS):
        for col in reversed(_IMAGE_DRAW_KEY_COLS):
            keys.append(series_to_int64(det_df[col], name=f"{context}.{col}"))
    keys.extend((det_dec, det_ra))
    return np.lexsort(tuple(keys)).astype(np.int64, copy=False)


def _prepare_existing_objects(
    objects: pd.DataFrame,
    *,
    caller: str,
) -> tuple[NDArray[np.int64] | None, NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate unique ``local_object_id`` and canonicalize ``(ra, dec)`` sorted by ascending object ID."""
    oids_sorted, obj_order = _sorted_unique_object_ids(objects, caller=caller)
    obj_ra, obj_dec = _canonicalize_1d_sky_coords(objects["ra"], objects["dec"], caller=caller)
    if obj_order is not None:
        obj_ra = obj_ra[obj_order]
        obj_dec = obj_dec[obj_order]
    return obj_order, oids_sorted, obj_ra, obj_dec


def _find_candidate_pairs(
    d_ra: NDArray[np.float64],
    d_dec: NDArray[np.float64],
    o_ra: NDArray[np.float64],
    o_dec: NDArray[np.float64],
    radius: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Return canonical ``(d_rank, o_rank, sep_arcsec)`` pairs with exact great-circle ``sep <= radius``."""
    n_det = d_ra.shape[0]
    n_obj = o_ra.shape[0]
    if n_det * n_obj <= _DENSE_PAIR_LIMIT:
        sep_mat = angular_separation_arcsec(d_ra[:, None], d_dec[:, None], o_ra[None, :], o_dec[None, :])
        d_idx, o_idx = np.nonzero(sep_mat <= radius)
        d_arr = np.asarray(d_idx, dtype=np.int64)
        o_arr = np.asarray(o_idx, dtype=np.int64)
        return d_arr, o_arr, np.asarray(sep_mat[d_arr, o_arr], dtype=np.float64)

    det_xyz = _sky_to_unit_vectors_canon(d_ra, d_dec)
    obj_xyz = _sky_to_unit_vectors_canon(o_ra, o_dec)
    cand_lists = cKDTree(obj_xyz).query_ball_point(det_xyz, r=_chord_upper_bound(radius), return_sorted=True)
    d_parts: list[NDArray[np.int64]] = []
    o_parts: list[NDArray[np.int64]] = []
    for d_rank, o_list in enumerate(cand_lists):
        if not o_list:
            continue
        o_sub = np.asarray(o_list, dtype=np.int64)
        d_parts.append(np.full(o_sub.size, d_rank, dtype=np.int64))
        o_parts.append(o_sub)
    if not d_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    cand_d = np.concatenate(d_parts)
    cand_o = np.concatenate(o_parts)
    seps = angular_separation_arcsec(d_ra[cand_d], d_dec[cand_d], o_ra[cand_o], o_dec[cand_o])
    keep = seps <= radius
    return cand_d[keep], cand_o[keep], seps[keep]


def _connected_components(
    cand_d: NDArray[np.int64],
    cand_o: NDArray[np.int64],
) -> list[tuple[list[int], list[int], list[int]]]:
    """Partition candidate edges into canonical ``(comp_d, comp_o, comp_edges)`` connected components."""
    d_list = cand_d.tolist()
    o_list = cand_o.tolist()
    d_adj: dict[int, list[int]] = {}
    o_adj: dict[int, list[int]] = {}
    for e_idx, (d_r, o_r) in enumerate(zip(d_list, o_list, strict=True)):
        d_adj.setdefault(d_r, []).append(e_idx)
        o_adj.setdefault(o_r, []).append(e_idx)

    visited_d: set[int] = set()
    visited_o: set[int] = set()
    components: list[tuple[list[int], list[int], list[int]]] = []
    for start_d in d_adj:
        if start_d in visited_d:
            continue
        comp_d: list[int] = []
        comp_o: list[int] = []
        comp_edges: list[int] = []
        queue_d = [start_d]
        visited_d.add(start_d)
        while queue_d:
            next_o: list[int] = []
            for d_node in queue_d:
                comp_d.append(d_node)
                for e_idx in d_adj[d_node]:
                    comp_edges.append(e_idx)
                    o_node = o_list[e_idx]
                    if o_node not in visited_o:
                        visited_o.add(o_node)
                        next_o.append(o_node)
            queue_d = []
            for o_node in next_o:
                comp_o.append(o_node)
                for e_idx in o_adj[o_node]:
                    d_node = d_list[e_idx]
                    if d_node not in visited_d:
                        visited_d.add(d_node)
                        queue_d.append(d_node)
        comp_d.sort()
        comp_o.sort()
        comp_edges.sort()
        components.append((comp_d, comp_o, comp_edges))
    return components


def _has_usable_errors(
    ra_err: NDArray[np.float64] | None,
    dec_err: NDArray[np.float64] | None,
    idx: NDArray[np.int64],
) -> bool:
    """Return True iff both error arrays exist and each has >= 1 finite positive entry in ``idx``."""
    if ra_err is None or dec_err is None:
        return False
    r_sub = ra_err[idx]
    d_sub = dec_err[idx]
    return bool(np.any(np.isfinite(r_sub) & (r_sub > 0.0))) and bool(
        np.any(np.isfinite(d_sub) & (d_sub > 0.0))
    )


def _sanitize_err(arr: NDArray[np.float64], fallback: float) -> NDArray[np.float64]:
    """Replace non-finite or non-positive position errors with ``fallback`` [arcsec]."""
    return np.asarray(np.where(np.isfinite(arr) & (arr > 0.0), arr, fallback), dtype=np.float64)


def _component_costs(
    comp_d: NDArray[np.int64],
    comp_o: NDArray[np.int64],
    edge_d: NDArray[np.int64],
    edge_o: NDArray[np.int64],
    edge_sep: NDArray[np.float64],
    *,
    d_ra: NDArray[np.float64],
    d_dec: NDArray[np.float64],
    o_ra: NDArray[np.float64],
    o_dec: NDArray[np.float64],
    d_ra_err: NDArray[np.float64] | None,
    d_dec_err: NDArray[np.float64] | None,
    o_ra_err: NDArray[np.float64] | None,
    o_dec_err: NDArray[np.float64] | None,
    floor: float,
    fallback: float,
) -> NDArray[np.float64]:
    """Compute per-component 2D Gaussian NLL costs (with usable errors) or angular separation [arcsec]."""
    if not (
        _has_usable_errors(d_ra_err, d_dec_err, comp_d) and _has_usable_errors(o_ra_err, o_dec_err, comp_o)
    ):
        return edge_sep
    assert d_ra_err is not None and d_dec_err is not None
    assert o_ra_err is not None and o_dec_err is not None
    dx, dy = _sky_to_tangent_validated(d_ra[edge_d], d_dec[edge_d], o_ra[edge_o], o_dec[edge_o])
    sigma_ra = np.maximum(
        np.hypot(_sanitize_err(d_ra_err[edge_d], fallback), _sanitize_err(o_ra_err[edge_o], fallback)), floor
    )
    sigma_dec = np.maximum(
        np.hypot(_sanitize_err(d_dec_err[edge_d], fallback), _sanitize_err(o_dec_err[edge_o], fallback)),
        floor,
    )
    costs = 0.5 * ((dx / sigma_ra) ** 2 + (dy / sigma_dec) ** 2) + np.log(sigma_ra) + np.log(sigma_dec)
    return np.asarray(costs, dtype=np.float64)


def _solve_exact_max_cardinality_bipartite(
    n_left: int,
    n_right: int,
    local_d: NDArray[np.int64],
    local_o: NDArray[np.int64],
    costs: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Solve exact max-cardinality-first min-weight bipartite matching with zero big-M penalties."""
    shifted = (costs - float(np.min(costs))) + 1.0
    biadj = csr_matrix((shifted, (local_d, local_o)), shape=(n_left, n_right))
    biadj.sort_indices()
    try:
        row_ind, col_ind = min_weight_full_bipartite_matching(biadj)
        return np.asarray(row_ind, dtype=np.int64), np.asarray(col_ind, dtype=np.int64)
    except ValueError:
        pass

    perm = maximum_bipartite_matching(biadj, perm_type="column")
    k_star = int(np.count_nonzero(perm >= 0))
    dummy_cols = csr_matrix(np.ones((n_left, n_left - k_star), dtype=np.float64))
    aug = hstack([biadj, dummy_cols], format="csr")
    aug.sort_indices()
    row_ind, col_ind = min_weight_full_bipartite_matching(aug)
    keep = col_ind < n_right
    return np.asarray(row_ind[keep], dtype=np.int64), np.asarray(col_ind[keep], dtype=np.int64)


def _check_and_order_batch_detections(
    batch: BatchWorkspace,
    detections: pd.DataFrame,
    *,
    stage_name: str,
) -> tuple[pd.DataFrame, NDArray[np.int64], NDArray[np.int64]] | None:
    """Enforce Condition 2 (strictly increasing per-scene ``obs_pos``) and return ordered detections."""
    for req_col in ("scene_id", "obs_idx", "ra", "dec"):
        if req_col not in detections.columns:
            raise ValueError(f"{stage_name} requires column {req_col!r} on detections.")
    ctx = batch.context
    det_sid = series_to_int64(detections["scene_id"], name=f"{stage_name}.detections.scene_id")
    det_obs_idx = series_to_int64(detections["obs_idx"], name=f"{stage_name}.detections.obs_idx")
    det_obs_pos = ctx._require_present_obs_positions(det_sid, det_obs_idx)

    if det_obs_pos.size <= 1 or bool(np.all(det_obs_pos[1:] > det_obs_pos[:-1])):
        return detections, det_sid, det_obs_pos

    bad_obs = _non_increasing_obs_scenes(det_sid, det_obs_pos)
    if bad_obs is not None:
        batch.mark_fallback(bad_obs)
        detections = _require_optional_frame(batch, "detections")  # type: ignore[assignment]
        if detections is None or len(detections) == 0:
            return None
        det_sid = series_to_int64(detections["scene_id"], name=f"{stage_name}.detections.scene_id")
        det_obs_idx = series_to_int64(detections["obs_idx"], name=f"{stage_name}.detections.obs_idx")
        det_obs_pos = ctx._require_present_obs_positions(det_sid, det_obs_idx)

    if det_obs_pos.size > 1 and not bool(np.all(det_obs_pos[1:] > det_obs_pos[:-1])):
        order = np.argsort(det_obs_pos, kind="mergesort")
        detections = detections.iloc[order].reset_index(drop=True)
        det_sid = det_sid[order]
        det_obs_pos = det_obs_pos[order]
    return detections, det_sid, det_obs_pos


def _build_associated_detections_frame(sub_det: pd.DataFrame) -> pd.DataFrame:
    """Build a fresh isolated detections DataFrame with ``local_object_id = 0`` (nullable Int64)."""
    n_keep = len(sub_det)
    oids_arr = pd.arrays.IntegerArray(
        np.zeros(n_keep, dtype=np.int64), np.zeros(n_keep, dtype=np.bool_), copy=False
    )
    return _replace_frame_columns(sub_det, {"local_object_id": oids_arr}, target_index=pd.RangeIndex(n_keep))


def _resolve_validate_prev_coords(
    batch: BatchWorkspace,
    det: pd.DataFrame,
    objs: pd.DataFrame | None,
    det_obs_pos: NDArray[np.int64],
    sub_pos: NDArray[np.int64],
    sub_sids: NDArray[np.int64],
    *,
    stage_name: str,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Resolve stationary or running prior object coords for ``k >= 1`` detections, or mark fallback."""
    if not batch.was_modified_after_self("objects"):
        if objs is None or len(objs) == 0 or not {"scene_id", "ra", "dec"}.issubset(objs.columns):
            batch.mark_fallback(np.unique(sub_sids))
            return None
        ctx = batch.context
        obj_slots = ctx._scene_slots(objs["scene_id"])
        obj_ra = coerce_float64_array(objs["ra"], name=f"{stage_name}.objects.ra")
        obj_dec = coerce_float64_array(objs["dec"], name=f"{stage_name}.objects.dec")
        slot_ra = np.full(ctx.n_scenes, np.nan, dtype=np.float64)
        slot_dec = np.full(ctx.n_scenes, np.nan, dtype=np.float64)
        slot_cnt = np.bincount(obj_slots, minlength=ctx.n_scenes)
        slot_ra[obj_slots] = obj_ra
        slot_dec[obj_slots] = obj_dec
        sub_slots = ctx._obs_scene_slots[det_obs_pos[sub_pos]]
        ok = slot_cnt[sub_slots] == 1
        if not bool(ok.all()):
            batch.mark_fallback(np.unique(sub_sids[~ok]))
            if not bool(ok.any()):
                return None
            sub_pos, sub_sids, sub_slots = sub_pos[ok], sub_sids[ok], sub_slots[ok]
        return sub_pos, sub_sids, slot_ra[sub_slots], slot_dec[sub_slots]

    if _has_fresh_obj_coords(det, batch):
        obj_ra_all = coerce_float64_array(det["obj_ra"], name=f"{stage_name}.detections.obj_ra")
        obj_dec_all = coerce_float64_array(det["obj_dec"], name=f"{stage_name}.detections.obj_dec")
        return sub_pos, sub_sids, obj_ra_all[sub_pos - 1], obj_dec_all[sub_pos - 1]

    batch.mark_fallback(np.unique(sub_sids))
    return None


class _BaseLSSTAssociation(AssociationStage):
    """Shared execution pipeline for LSST spherical detection-to-object association stages."""

    reads: tuple[str, ...] = ("detections", "objects")
    writes: tuple[str | ProductSpec, ...] = ("detections", "objects")
    reads_columns: Mapping[str, tuple[str, ...]] = {"detections": ("ra", "dec")}
    _uses_position_errors: bool = False
    _batch_guarded_methods: ClassVar[tuple[str, ...]] = (
        "run",
        "_match_pairs",
        "_match_against_objects",
        "_assign_and_filter_outputs",
    )

    def __init__(
        self,
        *,
        radius: float,
        new_object_min_score: float,
        max_radius: float | None = None,
    ) -> None:
        self._radius: float = require_float(
            radius, name="radius", min_val=0.0, strict_min=True, max_val=max_radius
        )
        self._new_object_min_score: float = require_float(new_object_min_score, name="new_object_min_score")

    @property
    def radius(self) -> float:
        """Return the maximum angular matching radius in arcseconds [arcsec]."""
        return self._radius

    @property
    def new_object_min_score(self) -> float:
        """Return the minimum ``score`` required for an unmatched detection to create a new object."""
        return self._new_object_min_score

    def required_interaction_radius(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
    ) -> float:
        """Return this association stage's matching radius [arcsec] for cross-stage scene validation.

        Parameters
        ----------
        survey_info : SurveyInfo
            Unused target survey metadata from the ``Stage`` protocol.
        stamp_size : int, optional
            Unused cutout width [px] from the ``Stage`` protocol.

        Returns
        -------
        float
            Configured matching radius ``radius`` in arcseconds [arcsec].
        """
        _ = (survey_info, stamp_size)
        return self._radius

    def _match_pairs(
        self,
        cand_d: NDArray[np.int64],
        cand_o: NDArray[np.int64],
        cand_sep: NDArray[np.float64],
        *,
        n_det: int,
        n_obj: int,
        d_ra: NDArray[np.float64],
        d_dec: NDArray[np.float64],
        o_ra: NDArray[np.float64],
        o_dec: NDArray[np.float64],
        d_ra_err: NDArray[np.float64] | None,
        d_dec_err: NDArray[np.float64] | None,
        o_ra_err: NDArray[np.float64] | None,
        o_dec_err: NDArray[np.float64] | None,
    ) -> NDArray[np.int64]:
        """Return canonical object index per detection (``-1`` if unmatched)."""
        raise NotImplementedError

    def _assign_and_filter_outputs(
        self,
        det_df: pd.DataFrame,
        objects: pd.DataFrame,
        *,
        det_order: NDArray[np.int64],
        matched_obj_pos: NDArray[np.int64],
        obj_oids_sorted: NDArray[np.int64],
        det_ra: NDArray[np.float64],
        det_dec: NDArray[np.float64],
        det_ra_err: NDArray[np.float64] | None,
        det_dec_err: NDArray[np.float64] | None,
        scene_id: int,
        visit_mjd: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Apply ``new_object_min_score`` gating and return updated ``(detections, objects)`` frames."""
        n_det = len(det_df)
        score_passes_orig = _score_pass_mask(
            det_df, min_score=self._new_object_min_score, context=type(self).__name__
        )
        matched_canon = matched_obj_pos >= 0
        unmatched_keep_canon = (~matched_canon) & score_passes_orig[det_order]
        n_new = int(np.count_nonzero(unmatched_keep_canon))

        assigned_oid_canon = np.full(n_det, -1, dtype=np.int64)
        if bool(matched_canon.any()):
            assigned_oid_canon[matched_canon] = obj_oids_sorted[matched_obj_pos[matched_canon]]
        new_oids: NDArray[np.int64] | None = None
        if n_new > 0:
            next_oid = int(obj_oids_sorted[-1]) + 1 if obj_oids_sorted.size > 0 else 0
            new_oids = np.arange(next_oid, next_oid + n_new, dtype=np.int64)
            assigned_oid_canon[unmatched_keep_canon] = new_oids

        keep_orig = np.empty(n_det, dtype=np.bool_)
        keep_orig[det_order] = matched_canon | unmatched_keep_canon
        oid_orig = np.empty(n_det, dtype=np.int64)
        oid_orig[det_order] = assigned_oid_canon

        if not bool(keep_orig.any()):
            out_det = det_df.take([]).reset_index(drop=True)
            out_det["local_object_id"] = pd.Series(pd.array([], dtype=pd.Int64Dtype()), index=out_det.index)
            return out_det, objects

        if bool(keep_orig.all()):
            out_det = det_df
            out_det["local_object_id"] = pd.Series(
                pd.array(oid_orig, dtype=pd.Int64Dtype()), index=out_det.index
            )
        else:
            keep_pos = np.flatnonzero(keep_orig)
            out_det = det_df.iloc[keep_pos].copy(deep=False)
            out_det.index = pd.RangeIndex(len(out_det))
            out_det["local_object_id"] = pd.Series(
                pd.array(oid_orig[keep_pos], dtype=pd.Int64Dtype()), index=out_det.index
            )

        if new_oids is None:
            return out_det, objects

        new_orig_pos = det_order[np.flatnonzero(unmatched_keep_canon)]
        new_objects = _build_new_objects_frame(
            scene_id=scene_id,
            new_oids=new_oids,
            ra=det_ra[new_orig_pos],
            dec=det_dec[new_orig_pos],
            ra_err=det_ra_err[new_orig_pos] if det_ra_err is not None else None,
            dec_err=det_dec_err[new_orig_pos] if det_dec_err is not None else None,
            visit_mjd=visit_mjd,
        )
        if (
            len(objects) == 0
            and objects.columns.equals(new_objects.columns)
            and objects.dtypes.equals(new_objects.dtypes)
        ):
            return out_det, new_objects
        return out_det, _safe_concat_frames([objects, new_objects])

    def _match_against_objects(
        self,
        objects: pd.DataFrame,
        *,
        det_ra: NDArray[np.float64],
        det_dec: NDArray[np.float64],
        det_order: NDArray[np.int64],
        det_ra_err: NDArray[np.float64] | None,
        det_dec_err: NDArray[np.float64] | None,
        stage_name: str,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Validate existing ``objects``, find candidate pairs, and return ``(oids_sorted, matched_pos)``."""
        obj_order, obj_oids_sorted, o_ra, o_dec = _prepare_existing_objects(objects, caller=stage_name)
        d_ra = det_ra[det_order]
        d_dec = det_dec[det_order]
        cand_d, cand_o, cand_sep = _find_candidate_pairs(d_ra, d_dec, o_ra, o_dec, self._radius)
        if cand_d.size <= 1:
            matched = np.full(det_ra.shape[0], -1, dtype=np.int64)
            if cand_d.size == 1:
                matched[int(cand_d[0])] = int(cand_o[0])
            return obj_oids_sorted, matched
        d_ra_err_ord = d_dec_err_ord = o_ra_err_ord = o_dec_err_ord = None
        if self._uses_position_errors:
            o_ra_err_raw = _optional_float_col(objects, "ra_err", context=f"{stage_name}.objects")
            o_dec_err_raw = _optional_float_col(objects, "dec_err", context=f"{stage_name}.objects")
            d_ra_err_ord = det_ra_err[det_order] if det_ra_err is not None else None
            d_dec_err_ord = det_dec_err[det_order] if det_dec_err is not None else None
            o_ra_err_ord = (
                None
                if o_ra_err_raw is None
                else (o_ra_err_raw if obj_order is None else o_ra_err_raw[obj_order])
            )
            o_dec_err_ord = (
                None
                if o_dec_err_raw is None
                else (o_dec_err_raw if obj_order is None else o_dec_err_raw[obj_order])
            )
        matched_obj_pos = self._match_pairs(
            cand_d,
            cand_o,
            cand_sep,
            n_det=det_ra.shape[0],
            n_obj=o_ra.shape[0],
            d_ra=d_ra,
            d_dec=d_dec,
            o_ra=o_ra,
            o_dec=o_dec,
            d_ra_err=d_ra_err_ord,
            d_dec_err=d_dec_err_ord,
            o_ra_err=o_ra_err_ord,
            o_dec_err=o_dec_err_ord,
        )
        return obj_oids_sorted, matched_obj_pos

    def run(self, work: Workspace) -> None:
        """Associate current-visit detections with existing objects and spawn new objects.

        Matched detections receive their existing ``local_object_id`` regardless of
        ``score``. Unmatched detections passing ``new_object_min_score`` spawn new
        rows appended to ``work["objects"]`` in ascending canonical detection order;
        unmatched detections failing the score cut are dropped from
        ``work["detections"]``. Existing object rows are not modified.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections``, ``objects``, and
            visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None``.
        TypeError
            If ``work["detections"]`` or ``work["objects"]`` is neither a
            ``pandas.DataFrame`` nor ``None``.
        ValueError
            If ``visit.mjd`` is non-finite, coordinates or numeric columns are
            invalid, ``score`` is boolean, or ``objects["local_object_id"]`` contains
            duplicates.
        """
        stage_name = type(self).__name__
        visit_mjd, _ = _require_visit_mjd(work, stage_name=stage_name)

        objects = _require_optional_frame(work, "objects")
        if objects is None:
            objects = empty_objects_frame()
        elif not has_default_range_index(objects.index):
            objects = objects.reset_index(drop=True)

        detections = _require_optional_frame(work, "detections")
        if detections is None or len(detections) == 0:
            work["objects"] = objects
            return

        det_df = (
            detections.copy(deep=False)
            if has_default_range_index(detections.index)
            else detections.reset_index(drop=True)
        )
        for req_col in ("ra", "dec"):
            if req_col not in det_df.columns:
                raise ValueError(f"{stage_name} requires column {req_col!r} on detections.")
        det_ra, det_dec = _canonicalize_1d_sky_coords(det_df["ra"], det_df["dec"], caller=stage_name)
        det_order = _canonical_det_order(det_df, det_ra, det_dec, context=stage_name)
        det_ra_err = _optional_float_col(det_df, "ra_err", context=f"{stage_name}.detections")
        det_dec_err = _optional_float_col(det_df, "dec_err", context=f"{stage_name}.detections")

        if len(objects) > 0:
            obj_oids_sorted, matched_obj_pos = self._match_against_objects(
                objects,
                det_ra=det_ra,
                det_dec=det_dec,
                det_order=det_order,
                det_ra_err=det_ra_err,
                det_dec_err=det_dec_err,
                stage_name=stage_name,
            )
        else:
            obj_oids_sorted = np.empty(0, dtype=np.int64)
            matched_obj_pos = np.full(det_ra.shape[0], -1, dtype=np.int64)

        out_det, out_objects = self._assign_and_filter_outputs(
            det_df,
            objects,
            det_order=det_order,
            matched_obj_pos=matched_obj_pos,
            obj_oids_sorted=obj_oids_sorted,
            det_ra=det_ra,
            det_dec=det_dec,
            det_ra_err=det_ra_err,
            det_dec_err=det_dec_err,
            scene_id=work.scene.scene_id,
            visit_mjd=visit_mjd,
        )
        work["detections"] = out_det
        work["objects"] = out_objects

    def can_run_batch(self, ctx: BatchContext) -> bool:
        """Return True for shipped NN/Bipartite associators without unguarded method overrides.

        Parameters
        ----------
        ctx : BatchContext
            Read-only batch execution context describing the active chunk and survey.

        Returns
        -------
        bool
            True if this stage is ``NearestNeighbourAssociation``, ``BipartiteAssociation``,
            or a subclass whose ``run_batch`` covers all overrides in ``_batch_guarded_methods``.
        """
        cls = type(self)
        batch_owner = _method_owner(cls, "run_batch")
        if batch_owner is _BaseLSSTAssociation:
            if _method_owner(cls, "_match_pairs") not in (NearestNeighbourAssociation, BipartiteAssociation):
                return False
            return all(
                (owner := _method_owner(cls, name)) is None or issubclass(batch_owner, owner)
                for name in cls._batch_guarded_methods
                if name != "_match_pairs"
            )
        return super().can_run_batch(ctx)

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Speculatively associate 1-component chunk detections to ``local_object_id = 0``.

        Trims leading detections failing ``new_object_min_score`` per scene, emits fresh
        ``detections`` with ``local_object_id = 0`` and 1-row-per-scene initial ``objects``,
        and routes non-chronological scenes or scenes with pre-existing ``objects`` (Condition 1)
        or duplicate/out-of-order visits (Condition 2) to canonical loop fallback.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene batch workspace for the active chunk.

        Raises
        ------
        TypeError
            If ``batch["objects"]`` or ``batch["detections"]`` is neither a DataFrame nor ``None``.
        ValueError
            If required columns are missing, any ``(scene_id, obs_idx)`` is absent from chunk
            observations, or coordinates, errors, or ``score`` are invalid.
        """
        stage_name = type(self).__name__
        _fallback_non_chronological_scenes(batch)
        if batch.active_scene_ids.size == 0:
            return
        objects = _require_optional_frame(batch, "objects")
        if objects is not None and len(objects) > 0:
            batch.mark_fallback(series_to_int64(objects["scene_id"], name=f"{stage_name}.objects.scene_id"))
            if batch.active_scene_ids.size == 0:
                return

        detections = _require_optional_frame(batch, "detections")
        if detections is None or len(detections) == 0:
            batch["objects"] = empty_objects_frame()
            return

        checked = _check_and_order_batch_detections(batch, detections, stage_name=stage_name)
        if checked is None:
            batch["objects"] = empty_objects_frame()
            return
        det_df, det_sid, det_obs_pos = checked

        det_ra, det_dec = _canonicalize_1d_sky_coords(det_df["ra"], det_df["dec"], caller=stage_name)
        det_ra_err = _optional_float_col(det_df, "ra_err", context=f"{stage_name}.detections")
        det_dec_err = _optional_float_col(det_df, "dec_err", context=f"{stage_name}.detections")
        score_pass = _score_pass_mask(det_df, min_score=self._new_object_min_score, context=stage_name)

        ctx = batch.context
        det_slots = ctx._obs_scene_slots[det_obs_pos]
        starts, stops = _sorted_run_spans(det_slots)
        pass_idx = np.flatnonzero(score_pass)
        if pass_idx.size == 0:
            out_det = det_df.take([]).reset_index(drop=True)
            out_det["local_object_id"] = pd.Series(pd.array([], dtype=pd.Int64Dtype()), index=out_det.index)
            batch["detections"] = out_det
            batch["objects"] = empty_objects_frame()
            return

        if bool(score_pass[starts].all()):
            first_qual_pos = starts
            sub_det = det_df
        else:
            p = np.searchsorted(pass_idx, starts, side="left")
            first_cand = pass_idx[np.minimum(p, pass_idx.size - 1)]
            has_qual = (p < pass_idx.size) & (first_cand < stops)
            first_qual_pos = first_cand[has_qual]
            row_grp = np.repeat(np.arange(starts.size, dtype=np.int64), stops - starts)
            grp_cutoff = np.where(has_qual, first_cand, stops)
            keep_mask = np.arange(len(det_df), dtype=np.int64) >= grp_cutoff[row_grp]
            sub_det = det_df.iloc[np.flatnonzero(keep_mask)]

        out_det = _build_associated_detections_frame(sub_det)
        out_objs = _build_new_objects_frame(
            scene_id=det_sid[first_qual_pos],
            new_oids=np.zeros(first_qual_pos.size, dtype=np.int64),
            ra=det_ra[first_qual_pos],
            dec=det_dec[first_qual_pos],
            ra_err=det_ra_err[first_qual_pos] if det_ra_err is not None else None,
            dec_err=det_dec_err[first_qual_pos] if det_dec_err is not None else None,
            visit_mjd=ctx._obs_mjd_col[det_obs_pos[first_qual_pos]],
        )
        batch["detections"] = out_det
        batch["objects"] = out_objs

    def validate_batch(self, batch: BatchWorkspace) -> None:
        """Verify speculative 1-object association against exact prior object positions.

        Marks any multi-detection scene as fallback if ``"objects"`` was modified after
        this stage without up-to-date running ``obj_ra``/``obj_dec`` (Condition 8), if prior
        coordinates are non-finite or out of range, or if any detection separation exceeds
        ``radius - max(1e-5, 1e-6 * radius)`` arcsec (Condition 4).

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded batch workspace in read-only validation scope.
        """
        stage_name = type(self).__name__
        det = _require_optional_frame(batch, "detections")
        objs = _require_optional_frame(batch, "objects")
        if det is None or len(det) == 0:
            return

        ctx = batch.context
        det_sid = series_to_int64(det["scene_id"], name=f"{stage_name}.detections.scene_id")
        det_obs_idx = series_to_int64(det["obs_idx"], name=f"{stage_name}.detections.obs_idx")
        det_obs_pos = ctx._require_present_obs_positions(det_sid, det_obs_idx)

        if det_obs_pos.size > 1 and not bool(np.all(det_obs_pos[1:] >= det_obs_pos[:-1])):
            order = np.argsort(det_obs_pos, kind="mergesort")
            det = det.iloc[order].reset_index(drop=True)
            det_sid = det_sid[order]
            det_obs_pos = det_obs_pos[order]

        det_slots = ctx._obs_scene_slots[det_obs_pos]
        starts, stops = _sorted_run_spans(det_slots)
        if not bool(np.any((stops - starts) >= 2)):
            return

        is_subseq = np.ones(len(det), dtype=np.bool_)
        is_subseq[starts] = False
        sub_pos = np.flatnonzero(is_subseq)
        sub_sids = det_sid[sub_pos]

        resolved = _resolve_validate_prev_coords(
            batch, det, objs, det_obs_pos, sub_pos, sub_sids, stage_name=stage_name
        )
        if resolved is None:
            return
        sub_pos, sub_sids, prev_ra, prev_dec = resolved

        sub_det_ra = coerce_float64_array(det["ra"], name=f"{stage_name}.detections.ra")[sub_pos]
        sub_det_dec = coerce_float64_array(det["dec"], name=f"{stage_name}.detections.dec")[sub_pos]
        finite_prev = np.isfinite(prev_ra) & np.isfinite(prev_dec) & (np.abs(prev_dec) <= 90.0)
        bad_parts: list[NDArray[np.int64]] = []
        if not bool(finite_prev.all()):
            bad_parts.append(sub_sids[~finite_prev])
        if bool(finite_prev.any()):
            tol = max(1e-5, 1e-6 * self._radius)
            seps = angular_separation_arcsec(
                sub_det_ra[finite_prev],
                sub_det_dec[finite_prev],
                prev_ra[finite_prev],
                prev_dec[finite_prev],
            )
            too_far = seps > self._radius - tol
            if bool(too_far.any()):
                bad_parts.append(sub_sids[finite_prev][too_far])
        if bad_parts:
            batch.mark_fallback(np.unique(np.concatenate(bad_parts)))


class NearestNeighbourAssociation(_BaseLSSTAssociation):
    """Per-visit greedy nearest-neighbour spherical association stage.

    Each detection selects its single closest existing object within ``radius``
    [arcsec] (breaking exact angular-separation ties by ascending
    ``local_object_id``). Offered ``(detection, object)`` pairs are accepted
    greedily in ascending ``(sep, canonical_det_rank, local_object_id)`` order,
    with at most one detection matched to each existing object.

    Parameters
    ----------
    radius : float, default 1.0
        Maximum great-circle matching radius in arcseconds [arcsec] (finite, ``> 0``).
    new_object_min_score : float, default 0.1
        Minimum ``score`` required for an unmatched detection to spawn a new catalog
        object. When ``"score"`` is absent from ``work["detections"]``, every row is
        treated as unvetted ``1.0``.

    Raises
    ------
    ValueError
        If ``radius`` is not a finite strictly positive float or
        ``new_object_min_score`` is not a finite float (booleans rejected).
    """

    def __init__(
        self,
        radius: float = 1.0,
        new_object_min_score: float = 0.1,
    ) -> None:
        super().__init__(radius=radius, new_object_min_score=new_object_min_score)

    def _match_pairs(
        self,
        cand_d: NDArray[np.int64],
        cand_o: NDArray[np.int64],
        cand_sep: NDArray[np.float64],
        *,
        n_det: int,
        n_obj: int,
        d_ra: NDArray[np.float64],
        d_dec: NDArray[np.float64],
        o_ra: NDArray[np.float64],
        o_dec: NDArray[np.float64],
        d_ra_err: NDArray[np.float64] | None,
        d_dec_err: NDArray[np.float64] | None,
        o_ra_err: NDArray[np.float64] | None,
        o_dec_err: NDArray[np.float64] | None,
    ) -> NDArray[np.int64]:
        """Greedily match each detection's closest object in ascending ``(sep, d_rank, o_rank)`` order."""
        _ = (d_ra, d_dec, o_ra, o_dec, d_ra_err, d_dec_err, o_ra_err, o_dec_err)
        matched = np.full(n_det, -1, dtype=np.int64)

        best_order = np.lexsort((cand_o, cand_sep, cand_d))
        sd = cand_d[best_order]
        so = cand_o[best_order]
        ss = cand_sep[best_order]

        first = np.empty(sd.size, dtype=np.bool_)
        first[0] = True
        first[1:] = sd[1:] != sd[:-1]
        offer_d = sd[first]
        offer_o = so[first]
        offer_sep = ss[first]

        offer_order = np.lexsort((offer_o, offer_d, offer_sep))
        used_obj = np.zeros(n_obj, dtype=np.bool_)
        for idx in offer_order.tolist():
            o_rank = int(offer_o[idx])
            if not used_obj[o_rank]:
                used_obj[o_rank] = True
                matched[int(offer_d[idx])] = o_rank
        return matched


class BipartiteAssociation(_BaseLSSTAssociation):
    """Per-visit LSST ``AssociationTask``-style exact maximum-cardinality bipartite association.

    Partitions candidate pairs within ``radius`` [arcsec] into connected components
    and solves each component independently using exact zero-big-M maximum-cardinality-first
    minimum-weight bipartite assignment. Within each connected component, when both
    detections and objects have at least one finite positive ``ra_err`` and at least
    one finite positive ``dec_err``, all candidate pairs in that component are scored
    by 2D Gaussian negative log-likelihood on the tangent plane (substituting
    ``position_sigma_fallback`` for missing/non-positive per-row errors and flooring
    combined uncertainties at ``position_sigma_floor``); otherwise all pairs in that
    component are scored by exact great-circle separation [arcsec].

    Parameters
    ----------
    radius : float, default 1.0
        Maximum great-circle matching radius in arcseconds [arcsec]
        (finite, ``0 < radius <= 89.999 * 3600``).
    position_sigma_floor : float, default 0.05
        Minimum combined astrometric uncertainty ``hypot(det_err, obj_err)`` in
        arcseconds [arcsec] (finite, ``> 0``).
    position_sigma_fallback : float, default 0.2
        Fallback per-row astrometric uncertainty in arcseconds [arcsec] used for
        individual missing, non-finite, or non-positive errors inside an NLL-scored
        component (finite, ``> 0``).
    new_object_min_score : float, default 0.1
        Minimum ``score`` required for an unmatched detection to spawn a new catalog
        object. When ``"score"`` is absent from ``work["detections"]``, every row is
        treated as unvetted ``1.0``.

    Raises
    ------
    ValueError
        If ``radius``, ``position_sigma_floor``, ``position_sigma_fallback``, or
        ``new_object_min_score`` is invalid (booleans rejected).

    Notes
    -----
    Intentional differences from LSST ``ap_association`` ``AssociationTask``:

    - The usable-error NLL-vs.-angular-distance switch is scoped per connected
      component rather than per detector visit so unrelated sky clusters never
      influence one another's scoring mode.
    - Exact zero-big-M maximum-cardinality-first assignment replaces additive
      ghost penalties, avoiding both lower-cardinality swaps and ``float64``
      precision loss under small uncertainty floors.
    - Offsets and uncertainties use on-sky arcsecond tangent-plane coordinates
      rather than unscaled degree differences.
    - Detections and objects are canonically ordered before matching for
      row-order-invariant tie-breaking.
    """

    _uses_position_errors: bool = True

    def __init__(
        self,
        radius: float = 1.0,
        position_sigma_floor: float = 0.05,
        position_sigma_fallback: float = 0.2,
        new_object_min_score: float = 0.1,
    ) -> None:
        super().__init__(
            radius=radius,
            new_object_min_score=new_object_min_score,
            max_radius=_BIPARTITE_MAX_RADIUS_ARCSEC,
        )
        self._position_sigma_floor: float = require_float(
            position_sigma_floor, name="position_sigma_floor", min_val=0.0, strict_min=True
        )
        self._position_sigma_fallback: float = require_float(
            position_sigma_fallback, name="position_sigma_fallback", min_val=0.0, strict_min=True
        )

    @property
    def position_sigma_floor(self) -> float:
        """Return the minimum combined astrometric uncertainty floor in arcseconds [arcsec]."""
        return self._position_sigma_floor

    @property
    def position_sigma_fallback(self) -> float:
        """Return the fallback per-row astrometric uncertainty in arcseconds [arcsec]."""
        return self._position_sigma_fallback

    def _match_pairs(
        self,
        cand_d: NDArray[np.int64],
        cand_o: NDArray[np.int64],
        cand_sep: NDArray[np.float64],
        *,
        n_det: int,
        n_obj: int,
        d_ra: NDArray[np.float64],
        d_dec: NDArray[np.float64],
        o_ra: NDArray[np.float64],
        o_dec: NDArray[np.float64],
        d_ra_err: NDArray[np.float64] | None,
        d_dec_err: NDArray[np.float64] | None,
        o_ra_err: NDArray[np.float64] | None,
        o_dec_err: NDArray[np.float64] | None,
    ) -> NDArray[np.int64]:
        """Solve per-component exact max-cardinality-first min-weight bipartite matching."""
        _ = n_obj
        matched = np.full(n_det, -1, dtype=np.int64)
        for comp_d, comp_o, comp_edges in _connected_components(cand_d, cand_o):
            n_left = len(comp_d)
            n_right = len(comp_o)
            if n_left == 1 and n_right == 1:
                matched[comp_d[0]] = comp_o[0]
                continue

            comp_d_arr = np.asarray(comp_d, dtype=np.int64)
            comp_o_arr = np.asarray(comp_o, dtype=np.int64)
            e_arr = np.asarray(comp_edges, dtype=np.int64)
            edge_d = cand_d[e_arr]
            edge_o = cand_o[e_arr]
            costs = _component_costs(
                comp_d_arr,
                comp_o_arr,
                edge_d,
                edge_o,
                cand_sep[e_arr],
                d_ra=d_ra,
                d_dec=d_dec,
                o_ra=o_ra,
                o_dec=o_dec,
                d_ra_err=d_ra_err,
                d_dec_err=d_dec_err,
                o_ra_err=o_ra_err,
                o_dec_err=o_dec_err,
                floor=self._position_sigma_floor,
                fallback=self._position_sigma_fallback,
            )
            if n_left == 1 or n_right == 1:
                best_pos = int(np.argmin(costs))
                matched[int(edge_d[best_pos])] = int(edge_o[best_pos])
                continue

            local_d = np.searchsorted(comp_d_arr, edge_d).astype(np.int64, copy=False)
            local_o = np.searchsorted(comp_o_arr, edge_o).astype(np.int64, copy=False)
            row_ind, col_ind = _solve_exact_max_cardinality_bipartite(
                n_left, n_right, local_d, local_o, costs
            )
            matched[comp_d_arr[row_ind]] = comp_o_arr[col_ind]
        return matched
