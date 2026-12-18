"""Canonical output schema assembly, rotated-stamp truth map, blinding, and deterministic ``object_id``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from lightcurvelynx.obstable.obs_table import ObsTable
from nested_pandas import NestedDtype, NestedFrame, NestedSeries
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    coerce_float64_array,
    is_missing_scalar,
    require_float,
    require_int,
    series_to_int64,
)
from .exceptions import RegionBorderError
from .hats_io import (
    _sky_to_unit_vectors_canon,
    angular_separation_arcsec,
    angular_separation_arcsec_unit,
    canonicalize_sky_coords,
    objects_in_region_mask,
    sky_to_unit_vectors,
)
from .pipeline_emulator import SceneExecutionResult
from .sampler import sky_to_tangent
from .workspace import (
    ColumnSpec,
    DetectionRowRef,
    ObjectRowRef,
    ResolvedPayload,
    _PendingPayload,
    coerce_column_to_dtype,
)

__all__ = [
    "LIGHTCURVE_CORE_COLUMNS",
    "OBJECT_CORE_COLUMNS",
    "OBJECT_ID_MAX_ORDER",
    "OBJECT_ID_ORDER_BITS",
    "OBJECT_ID_PIXEL_BITS",
    "OBJECT_ID_RANK_BITS",
    "TRUTH_CORE_COLUMNS",
    "assemble_region_output",
    "decode_object_id",
    "encode_object_id",
    "in_rotated_stamp",
]

OBJECT_ID_ORDER_BITS: int = 5
"""Bit width reserved for HEALPix order in ``object_id``."""

OBJECT_ID_PIXEL_BITS: int = 34
"""Bit width reserved for HEALPix pixel index in ``object_id`` (covers all orders <= 15)."""

OBJECT_ID_RANK_BITS: int = 24
"""Bit width reserved for in-region object rank in ``object_id`` (up to 16,777,215 objects/region)."""

OBJECT_ID_MAX_ORDER: int = 15
"""Maximum supported HEALPix order in ``encode_object_id`` (``12 * 4**15 < 2**34``)."""

_PIXEL_SHIFT: int = OBJECT_ID_RANK_BITS
_ORDER_SHIFT: int = OBJECT_ID_PIXEL_BITS + OBJECT_ID_RANK_BITS
_RANK_MASK: int = (1 << OBJECT_ID_RANK_BITS) - 1
_PIXEL_MASK: int = (1 << OBJECT_ID_PIXEL_BITS) - 1
_MAX_RANK: int = (1 << OBJECT_ID_RANK_BITS) - 1

OBJECT_CORE_COLUMNS: tuple[str, ...] = (
    "object_id",
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "n_detections",
    "first_mjd",
    "last_mjd",
)
"""Canonical top-level core columns on every output ``NestedFrame``."""

_LIGHTCURVE_DET_FLOAT_COLUMNS: tuple[str, ...] = (
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "flux",
    "fluxerr",
    "snr",
    "ap_flux",
    "ap_fluxerr",
    "ixx",
    "iyy",
    "ixy",
    "ixx_psf",
    "iyy_psf",
    "ixy_psf",
)

LIGHTCURVE_CORE_COLUMNS: tuple[str, ...] = (
    "mjd",
    "filter",
    "obs_idx",
    "detected",
    "obj_ra",
    "obj_dec",
    "forced_flux",
    "forced_fluxerr",
    *_LIGHTCURVE_DET_FLOAT_COLUMNS,
)
"""Canonical 23 core columns on every output nested ``lightcurve`` table."""

TRUTH_CORE_COLUMNS: tuple[str, ...] = (
    "truth_id",
    "class_label",
    "part",
    "row",
    "group_id",
)
"""Canonical 5 columns on every output nested ``truth`` table."""


def encode_object_id(order: int, pixel: int, rank: int) -> int:
    """Deterministically pack ``(healpix_order, healpix_pixel, in_region_rank)`` into ``int64``.

    Uses a 63-bit unsigned layout ``(order << 58) | (pixel << 24) | rank`` inside
    non-negative signed ``int64``.

    Parameters
    ----------
    order : int
        HEALPix order in ``[0, 15]``.
    pixel : int
        Nested HEALPix pixel index in ``[0, 12 * 4**order - 1]``.
    rank : int
        0-based deterministic object rank within the region in ``[0, 2**24 - 1]``.

    Returns
    -------
    int
        Non-negative signed 64-bit integer ``object_id``.

    Raises
    ------
    TypeError
        If any argument is a boolean or non-integer.
    ValueError
        If ``order``, ``pixel``, or ``rank`` lies outside its valid bit range.
    """
    o = require_int(order, name="order", min_val=0, max_val=OBJECT_ID_MAX_ORDER)
    max_pixel = 12 * (4**o) - 1
    p = require_int(pixel, name="pixel", min_val=0, max_val=max_pixel)
    r = require_int(rank, name="rank", min_val=0, max_val=_MAX_RANK)
    return (o << _ORDER_SHIFT) | (p << _PIXEL_SHIFT) | r


def decode_object_id(object_id: int) -> tuple[int, int, int]:
    """Decode a non-negative ``object_id`` back into ``(order, pixel, rank)``.

    Parameters
    ----------
    object_id : int
        Encoded non-negative ``int64`` object identifier produced by
        :func:`encode_object_id`.

    Returns
    -------
    order, pixel, rank : tuple of (int, int, int)
        Decoded HEALPix order, HEALPix pixel index, and 0-based in-region rank.

    Raises
    ------
    TypeError
        If ``object_id`` is a boolean or non-integer.
    ValueError
        If ``object_id`` is negative, exceeds 63 bits, or decodes to an invalid
        ``(order, pixel)`` pair.
    """
    oid = require_int(object_id, name="object_id", min_val=0, max_val=(1 << 63) - 1)
    order = oid >> _ORDER_SHIFT
    pixel = (oid >> _PIXEL_SHIFT) & _PIXEL_MASK
    rank = oid & _RANK_MASK
    if order > OBJECT_ID_MAX_ORDER:
        raise ValueError(f"Decoded order {order} exceeds OBJECT_ID_MAX_ORDER={OBJECT_ID_MAX_ORDER}.")
    max_pixel = 12 * (4**order) - 1
    if pixel > max_pixel:
        raise ValueError(f"Decoded pixel {pixel} exceeds maximum pixel {max_pixel} for order {order}.")
    return (order, pixel, rank)


def in_rotated_stamp(
    comp_ra: ArrayLike,
    comp_dec: ArrayLike,
    center_ra: float,
    center_dec: float,
    *,
    rotation_deg: float = 0.0,
    stamp_size: int,
    pixel_scale: float,
    pointing_ra: float | None = None,
    pointing_dec: float | None = None,
) -> NDArray[np.bool_]:
    """Return a boolean mask indicating which components lie inside a rotated visit stamp.

    When ``pointing_ra`` and ``pointing_dec`` are supplied, both the components and the
    stamp center are projected onto the visit pointing's gnomonic (TAN) tangent plane via
    :func:`emulynx.sampler.sky_to_tangent` and differenced before rotating by
    ``-rotation_deg`` into the visit pixel frame ``(u, v)``. When omitted, components are
    projected directly around ``(center_ra, center_dec)``.

    Parameters
    ----------
    comp_ra, comp_dec : array-like of float
        Component right ascension and declination in degrees [deg].
    center_ra, center_dec : float
        Stamp center sky coordinates in degrees [deg].
    rotation_deg : float, default 0.0
        Visit sky rotation angle in degrees [deg].
    stamp_size : int
        Square cutout width in pixels [px] (strictly positive integer).
    pixel_scale : float
        Detector pixel scale in arcseconds per pixel [arcsec / px] (> 0, finite).
    pointing_ra, pointing_dec : float, optional
        Visit pointing sky coordinates in degrees [deg]. Must be supplied together or
        both omitted.

    Returns
    -------
    numpy.ndarray of bool
        Boolean mask matching the NumPy broadcast shape of ``(comp_ra, comp_dec)``.

    Raises
    ------
    ValueError
        If only one of ``pointing_ra`` / ``pointing_dec`` is provided, or if
        ``stamp_size``, ``pixel_scale``, or ``rotation_deg`` is invalid.
    """
    if (pointing_ra is None) != (pointing_dec is None):
        raise ValueError("pointing_ra and pointing_dec must either both be provided or both be None.")
    s_size = require_int(stamp_size, name="stamp_size", min_val=1, type_exc=ValueError)
    ps = require_float(pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True)
    rot = require_float(rotation_deg, name="rotation_deg")
    c_ra = require_float(center_ra, name="center_ra")
    c_dec = require_float(center_dec, name="center_dec")

    ra_arr, dec_arr = np.broadcast_arrays(
        coerce_float64_array(comp_ra, name="comp_ra"),
        coerce_float64_array(comp_dec, name="comp_dec"),
    )
    if pointing_ra is not None and pointing_dec is not None:
        p_ra = require_float(pointing_ra, name="pointing_ra")
        p_dec = require_float(pointing_dec, name="pointing_dec")
        if ra_arr.size == 0:
            return np.empty(ra_arr.shape, dtype=np.bool_)
        xc, yc = sky_to_tangent(ra_arr, dec_arr, p_ra, p_dec)
        x0, y0 = sky_to_tangent(c_ra, c_dec, p_ra, p_dec)
        dx = xc - float(x0)
        dy = yc - float(y0)
    else:
        if ra_arr.size == 0:
            return np.empty(ra_arr.shape, dtype=np.bool_)
        dx, dy = sky_to_tangent(ra_arr, dec_arr, c_ra, c_dec)

    theta = math.radians(rot)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t

    half_width = 0.5 * s_size * ps
    return np.asarray((np.abs(u) <= half_width) & (np.abs(v) <= half_width), dtype=np.bool_)


def _pack_nested_series(
    per_obj_rows: Sequence[Sequence[Mapping[str, Any]]],
    col_specs: Sequence[tuple[str, Any]],
    *,
    index: pd.Index,
    name: str,
) -> NestedSeries:
    """Pack per-object row dicts into a ``NestedSeries`` preserving 0-row sub-tables."""
    offsets = np.empty(len(per_obj_rows) + 1, dtype=np.int64)
    offsets[0] = 0
    flat_rows: list[Mapping[str, Any]] = []
    for i, rows in enumerate(per_obj_rows):
        flat_rows.extend(rows)
        offsets[i + 1] = len(flat_rows)

    flat_index = pd.RangeIndex(len(flat_rows))
    list_arrays: list[pa.Array] = []
    col_names: list[str] = []
    for col_name, col_dtype in col_specs:
        typed_series = coerce_column_to_dtype(
            [r.get(col_name) for r in flat_rows],
            col_dtype,
            index=flat_index,
        )
        flat_pa = pa.array(typed_series, from_pandas=True)
        if isinstance(flat_pa, pa.ChunkedArray):
            flat_pa = flat_pa.combine_chunks()
        list_arrays.append(pa.LargeListArray.from_arrays(offsets, flat_pa))
        col_names.append(col_name)

    struct_arr = pa.StructArray.from_arrays(list_arrays, names=col_names)
    return NestedSeries(struct_arr, dtype=NestedDtype(struct_arr.type), index=index, name=name)


def _scalar_float_or_nan(row_map: dict[str, Any], key: str) -> float:
    """Extract a float value from a row dictionary, returning ``NaN`` if missing/null."""
    val = row_map.get(key)
    if val is None or is_missing_scalar(val):
        return float("nan")
    return float(val)


@dataclass
class _AssembledObject:
    """Intermediate per-object record accumulated across scenes prior to deterministic ranking."""

    scene_id: int
    scene_res_idx: int
    scene_min_truth_id: int
    local_object_id: int | None
    promoted_history_det_idx: int | None
    sort_key: tuple[float, int, float, float, float, float, int, int]
    top_values: dict[str, Any]
    lc_rows: list[dict[str, Any]]
    truth_rows: list[dict[str, Any]]
    nested_rows: dict[str, list[dict[str, Any]]]
    detected_by_obs: dict[int, bool]
    history_det_indices: list[int]


def _apply_detection_links(
    hist_det: pd.DataFrame,
    objects: pd.DataFrame | None,
    detection_links: pd.DataFrame | None,
) -> pd.DataFrame:
    """Apply optional multi-block ``detection_links`` without mutating ``history.detections``."""
    det_df = hist_det.copy(deep=False)
    det_df.index = pd.RangeIndex(len(det_df))
    if "local_object_id" not in det_df.columns:
        det_df["local_object_id"] = pd.Series([pd.NA] * len(det_df), dtype=pd.Int64Dtype())
    elif det_df["local_object_id"].dtype != pd.Int64Dtype():
        col = det_df["local_object_id"]
        if pd.api.types.is_bool_dtype(col.dtype):
            raise ValueError("detections.local_object_id must be integer-valued, not bool.")
        valid_mask = col.notna()
        out_arr = pd.array([pd.NA] * len(det_df), dtype=pd.Int64Dtype())
        if bool(valid_mask.any()):
            valid_vals = series_to_int64(col.loc[valid_mask], name="detections.local_object_id")
            out_arr[valid_mask.to_numpy(dtype=np.bool_)] = valid_vals
        det_df["local_object_id"] = pd.Series(out_arr, index=det_df.index)

    if detection_links is None or len(detection_links) == 0:
        return det_df

    links = detection_links.reset_index(drop=True)
    if "history_det_idx" not in links.columns or "local_object_id" not in links.columns:
        raise ValueError("detection_links must contain 'history_det_idx' and 'local_object_id' columns.")

    if objects is None or len(objects) == 0 or "local_object_id" not in objects.columns:
        raise ValueError("detection_links references local_object_id values but 'objects' is empty.")
    valid_oids = set(series_to_int64(objects["local_object_id"], name="objects.local_object_id").tolist())

    det_indices = series_to_int64(links["history_det_idx"], name="detection_links.history_det_idx")
    link_oids = series_to_int64(links["local_object_id"], name="detection_links.local_object_id")
    n_det = len(det_df)
    if det_indices.size > 0 and (int(np.min(det_indices)) < 0 or int(np.max(det_indices)) >= n_det):
        raise ValueError(f"detection_links.history_det_idx out of bounds for {n_det} archived detections.")
    if np.unique(det_indices).size != det_indices.size:
        raise ValueError("Duplicate history_det_idx entries found in detection_links.")

    unknown_oids = [int(oid) for oid in link_oids.tolist() if int(oid) not in valid_oids]
    if unknown_oids:
        raise ValueError(
            f"detection_links references unknown local_object_id values: {sorted(set(unknown_oids))}."
        )

    oid_arr = det_df["local_object_id"].array.copy()
    oid_arr[det_indices] = link_oids
    det_df["local_object_id"] = pd.Series(oid_arr, index=det_df.index)
    return det_df


def _build_lightcurve_rows_for_object(
    *,
    scene_id: int,
    local_object_id: int | None,
    det_rows: list[tuple[int, dict[str, Any]]],
    forced_rows: list[dict[str, Any]],
    obj_ra_default: float,
    obj_dec_default: float,
    lc_stage_cols: list[tuple[str, Any, bool, bool]],
) -> tuple[list[dict[str, Any]], dict[int, bool]]:
    """Merge detections and forced measurements by ``obs_idx`` into sorted ``lightcurve`` rows."""
    det_by_obs: dict[int, dict[str, Any]] = {}
    for _, row in det_rows:
        oidx = require_int(row["obs_idx"], name="detections.obs_idx", check_int64=True, type_exc=ValueError)
        if oidx in det_by_obs:
            raise ValueError(
                f"Duplicate (local_object_id, obs_idx) detection row in scene_id={scene_id} "
                f"for local_object_id={local_object_id}, obs_idx={oidx}."
            )
        det_by_obs[oidx] = row

    forced_by_obs: dict[int, dict[str, Any]] = {}
    for row in forced_rows:
        oidx = require_int(row["obs_idx"], name="forced.obs_idx", check_int64=True, type_exc=ValueError)
        if oidx in forced_by_obs:
            raise ValueError(
                f"Duplicate (local_object_id, obs_idx) forced row in scene_id={scene_id} "
                f"for local_object_id={local_object_id}, obs_idx={oidx}."
            )
        forced_by_obs[oidx] = row

    all_obs_ids = set(det_by_obs.keys()) | set(forced_by_obs.keys())
    merged_rows: list[dict[str, Any]] = []
    detected_by_obs: dict[int, bool] = {}

    for oidx in all_obs_ids:
        d_row = det_by_obs.get(oidx)
        f_row = forced_by_obs.get(oidx)
        is_det = d_row is not None
        detected_by_obs[oidx] = is_det

        src_meta = d_row if d_row is not None else f_row
        assert src_meta is not None
        mjd_val = float(src_meta["mjd"])
        filt_val = str(src_meta["filter"])

        # obj_ra/obj_dec priority (atomic coordinate pair): forced -> detection -> object default
        f_obj_ra = _scalar_float_or_nan(f_row, "obj_ra") if f_row is not None else float("nan")
        f_obj_dec = _scalar_float_or_nan(f_row, "obj_dec") if f_row is not None else float("nan")
        d_obj_ra = _scalar_float_or_nan(d_row, "obj_ra") if d_row is not None else float("nan")
        d_obj_dec = _scalar_float_or_nan(d_row, "obj_dec") if d_row is not None else float("nan")

        if math.isfinite(f_obj_ra) and math.isfinite(f_obj_dec):
            obj_ra, obj_dec = f_obj_ra, f_obj_dec
        elif math.isfinite(d_obj_ra) and math.isfinite(d_obj_dec):
            obj_ra, obj_dec = d_obj_ra, d_obj_dec
        else:
            obj_ra, obj_dec = obj_ra_default, obj_dec_default

        out_row: dict[str, Any] = {
            "mjd": mjd_val,
            "filter": filt_val,
            "obs_idx": oidx,
            "detected": is_det,
            "obj_ra": obj_ra,
            "obj_dec": obj_dec,
            "forced_flux": _scalar_float_or_nan(f_row, "forced_flux") if f_row is not None else float("nan"),
            "forced_fluxerr": (
                _scalar_float_or_nan(f_row, "forced_fluxerr") if f_row is not None else float("nan")
            ),
        }
        for col_name in _LIGHTCURVE_DET_FLOAT_COLUMNS:
            out_row[col_name] = _scalar_float_or_nan(d_row, col_name) if d_row is not None else float("nan")

        for col_name, _, has_det, has_forced in lc_stage_cols:
            if d_row is not None and has_det:
                out_row[col_name] = d_row.get(col_name, None)
            elif f_row is not None and has_forced:
                out_row[col_name] = f_row.get(col_name, None)
            else:
                out_row[col_name] = None

        merged_rows.append(out_row)

    merged_rows.sort(key=lambda r: (r["mjd"], r["obs_idx"]))
    return merged_rows, detected_by_obs


def _group_positive_obs_by_visit(
    obs_df: pd.DataFrame,
) -> dict[int, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]]:
    """Group positive-flux scene observations once per scene by ``obs_idx``."""
    if len(obs_df) == 0:
        return {}
    pos_obs = obs_df.loc[obs_df["flux_perfect"] > 0.0]
    if len(pos_obs) == 0:
        return {}
    obs_by_visit: dict[int, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = {}
    for oidx_val, grp in pos_obs.groupby("obs_idx", sort=False):
        obs_by_visit[int(oidx_val)] = (
            grp["truth_id"].to_numpy(dtype=np.int64),
            grp["ra"].to_numpy(dtype=np.float64),
            grp["dec"].to_numpy(dtype=np.float64),
        )
    return obs_by_visit


def _compute_truth_rows_for_object(
    *,
    lc_rows: list[dict[str, Any]],
    truth_row_by_id: Mapping[int, dict[str, Any]],
    obs_by_visit: Mapping[int, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]],
    visit_meta_cache: dict[int, tuple[float, float, float, float]],
    obstable: ObsTable,
    stamp_size: int,
) -> list[dict[str, Any]]:
    """Compute sorted ``truth`` rows for an object using unified rotated-stamp geometry."""
    if not truth_row_by_id or not obs_by_visit or not lc_rows:
        return []

    matched_truth_ids: set[int] = set()
    has_rot = "rotation" in obstable

    for row in lc_rows:
        oidx = int(row["obs_idx"])
        visit_entry = obs_by_visit.get(oidx)
        if visit_entry is None:
            continue
        det_ra = float(row["ra"])
        det_dec = float(row["dec"])
        if row["detected"] and math.isfinite(det_ra) and math.isfinite(det_dec):
            c_ra, c_dec = det_ra, det_dec
        else:
            c_ra, c_dec = float(row["obj_ra"]), float(row["obj_dec"])
        if not (math.isfinite(c_ra) and math.isfinite(c_dec)):
            continue

        meta = visit_meta_cache.get(oidx)
        if meta is None:
            idx_arr = np.array([oidx], dtype=np.int64)
            p_ra = float(obstable.get_value_per_row("ra", indices=idx_arr)[0])
            p_dec = float(obstable.get_value_per_row("dec", indices=idx_arr)[0])
            pix_scale = float(obstable.get_value_per_row("pixel_scale", indices=idx_arr)[0])
            rot_deg = (
                float(obstable.get_value_per_row("rotation", indices=idx_arr, default=0.0)[0])
                if has_rot
                else 0.0
            )
            meta = (p_ra, p_dec, pix_scale, rot_deg)
            visit_meta_cache[oidx] = meta
        p_ra, p_dec, pix_scale, rot_deg = meta

        tids, comp_ra, comp_dec = visit_entry
        mask = in_rotated_stamp(
            comp_ra,
            comp_dec,
            c_ra,
            c_dec,
            rotation_deg=rot_deg,
            stamp_size=stamp_size,
            pixel_scale=pix_scale,
            pointing_ra=p_ra,
            pointing_dec=p_dec,
        )
        if bool(np.any(mask)):
            matched_truth_ids.update(tids[mask].tolist())

    if not matched_truth_ids:
        return []

    return [truth_row_by_id[tid] for tid in sorted(matched_truth_ids) if tid in truth_row_by_id]


def _extract_sort_key(
    *,
    lc_rows: list[dict[str, Any]],
    top_values: dict[str, Any],
    scene_min_truth_id: int,
    local_key_tie: int,
) -> tuple[float, int, float, float, float, float, int, int]:
    """Compute the deterministic in-region ranking key for one catalog object."""
    obj_ra = float(top_values["ra"])
    obj_dec = float(top_values["dec"])
    det_rows = [r for r in lc_rows if r["detected"]]
    if det_rows:
        first = det_rows[0]  # lc_rows is already sorted by (mjd, obs_idx)
        f_mjd = float(first["mjd"])
        f_obs = int(first["obs_idx"])
        det_ra = float(first["ra"])
        det_dec = float(first["dec"])
        if math.isfinite(det_ra) and math.isfinite(det_dec):
            f_ra, f_dec = det_ra, det_dec
        else:
            f_ra, f_dec = float(first["obj_ra"]), float(first["obj_dec"])
    elif lc_rows:
        first = lc_rows[0]
        f_mjd = float(first["mjd"])
        f_obs = int(first["obs_idx"])
        f_ra = float(first["obj_ra"])
        f_dec = float(first["obj_dec"])
    else:
        raw_fmjd = float(top_values["first_mjd"])
        f_mjd = raw_fmjd if math.isfinite(raw_fmjd) else float("inf")
        f_obs = -1
        f_ra = obj_ra
        f_dec = obj_dec

    safe_f_ra = f_ra if math.isfinite(f_ra) else float("inf")
    safe_f_dec = f_dec if math.isfinite(f_dec) else float("inf")
    safe_o_ra = obj_ra if math.isfinite(obj_ra) else float("inf")
    safe_o_dec = obj_dec if math.isfinite(obj_dec) else float("inf")
    return (f_mjd, f_obs, safe_f_ra, safe_f_dec, safe_o_ra, safe_o_dec, scene_min_truth_id, local_key_tie)


def _validate_object_within_margin(
    *,
    scene_id: int,
    local_object_id: int | None,
    obj_ra: float,
    obj_dec: float,
    comp_ra_canon: NDArray[np.float64],
    comp_dec_canon: NDArray[np.float64],
    comp_xyz: NDArray[np.float64] | None,
    margin: float,
    margin_limit: float,
) -> None:
    """Validate that an assembled object has valid coordinates within ``margin`` of its scene."""
    if not (math.isfinite(obj_ra) and math.isfinite(obj_dec)):
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={local_object_id}) has non-finite "
            f"final coordinates (ra={obj_ra}, dec={obj_dec}) [deg] and cannot be assigned to a region."
        )
    if obj_dec < -90.0 or obj_dec > 90.0:
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={local_object_id}) has out-of-range "
            f"declination dec={obj_dec} deg (expected [-90, 90])."
        )
    if comp_ra_canon.size == 0:
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={local_object_id}) at "
            f"(ra={obj_ra}, dec={obj_dec}) belongs to a scene with zero components "
            f"(cannot satisfy margin={margin} arcsec)."
        )
    if margin == 0.0:
        # At zero margin, require exact canonicalized coordinate-pair equality against at least
        # one scene component so 1-ULP shifts across a HEALPix edge never round to d_min == 0.0
        # and silently drop during region containment filtering.
        obj_ra_c, obj_dec_c = canonicalize_sky_coords(obj_ra, obj_dec)
        exact_match = bool(np.any((comp_ra_canon == obj_ra_c) & (comp_dec_canon == obj_dec_c)))
        if not exact_match:
            d_min = float(
                np.min(angular_separation_arcsec(obj_ra_c, obj_dec_c, comp_ra_canon, comp_dec_canon))
            )
            raise RegionBorderError(
                f"Object (scene_id={scene_id}, local_object_id={local_object_id}) at "
                f"(ra={obj_ra:.17g}, dec={obj_dec:.17g}) does not match any scene component "
                f"under margin=0.0 arcsec (d_min={d_min:.6e} arcsec)."
            )
        return

    assert comp_xyz is not None
    obj_xyz = sky_to_unit_vectors(obj_ra, obj_dec)
    d_min = float(np.min(angular_separation_arcsec_unit(obj_xyz, comp_xyz)))
    if d_min > margin_limit:
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={local_object_id}) at "
            f"(ra={obj_ra:.6f}, dec={obj_dec:.6f}) lies {d_min:.6f} arcsec from all scene "
            f"components, exceeding margin={margin:.6f} arcsec."
        )


def assemble_region_output(
    scene_results: Sequence[SceneExecutionResult],
    *,
    declared_columns: Sequence[ColumnSpec],
    obstable: ObsTable,
    stamp_size: int,
    region: tuple[int, int],
    n_stages: int,
    margin: float | None = None,
) -> tuple[NestedFrame, list[list[ResolvedPayload]]]:
    """Assemble a region's canonical blinded-ready ``NestedFrame`` and resolved stage payloads.

    Parameters
    ----------
    scene_results : sequence of SceneExecutionResult
        Per-scene outputs produced by ``PipelineEmulator.run_scene``.
    declared_columns : sequence of ColumnSpec
        All resolved stage-added columns from ``PipelineEmulator.declared_columns``.
    obstable : ObsTable
        Survey observation table supplying visit pointings, ``pixel_scale``, and
        ``rotation`` for unified rotated-stamp truth membership.
    stamp_size : int
        Square cutout width in pixels [px].
    region : tuple of (int, int)
        ``(healpix_order, healpix_pixel)`` identifier used to encode ``object_id`` and
        filter surviving objects when ``margin`` is provided.
    n_stages : int
        Total number of stages in ``PipelineEmulator.stages`` (for indexing the returned
        per-stage ``ResolvedPayload`` buckets).
    margin : float, optional
        Sky border margin in arcseconds [arcsec]. When provided (not ``None``), every
        assembled object is validated to have finite ``(ra, dec)`` within ``margin`` of
        at least one component of its scene (raising :class:`~emulynx.RegionBorderError`
        otherwise), and only objects landing inside ``region`` (along with their
        deferred payloads) are retained. When ``None``, border validation and spatial
        filtering are skipped.

    Returns
    -------
    frame : NestedFrame
        Canonical output ``NestedFrame`` sorted by ascending ``object_id``, containing
        top-level object columns, nested ``lightcurve``, nested ``truth``, and any
        stage-declared nested tables (preserving exact schema even when 0 objects exist).
        Physical units: ``ra``/``dec``/``obj_ra``/``obj_dec`` in degrees [deg],
        ``ra_err``/``dec_err`` in on-sky arcseconds [arcsec],
        ``mjd``/``first_mjd``/``last_mjd`` in MJD [days], fluxes in nanojanskys [nJy],
        and second moments ``ixx``/``iyy``/``ixy``/``*_psf`` in arcsec^2.
    payloads_by_stage : list of list of ResolvedPayload
        Surviving deferred payloads bucketed by ``stage_index`` in ``0..n_stages-1``,
        sorted deterministically by ``(object_id, obs_idx, registration_seq)``.

    Raises
    ------
    ValueError
        If ``margin`` is invalid, ``detection_links`` is invalid, a forced row
        references an unknown ``local_object_id``, or duplicate
        ``(local_object_id, obs_idx)`` rows appear.
    RegionBorderError
        If ``margin`` is not ``None`` and any assembled object has non-finite or
        out-of-range coordinates, belongs to a 0-component scene, or lies farther than
        ``margin`` arcseconds from every component of its scene.
    """
    region_order, region_pixel = region
    margin_f: float | None = None
    margin_limit: float = 0.0
    if margin is not None:
        margin_f = require_float(margin, name="margin", min_val=0.0)
        margin_limit = 0.0 if margin_f == 0.0 else margin_f * (1.0 + 1e-9) + 1e-9

    # Partition declared stage-added ColumnSpecs by output level.
    obj_stage_cols: list[ColumnSpec] = [c for c in declared_columns if c.row_kind == "object"]
    nested_stage_cols: list[ColumnSpec] = [c for c in declared_columns if c.row_kind == "nested"]

    lc_col_order: list[str] = []
    lc_col_dtype: dict[str, Any] = {}
    lc_col_has_det: dict[str, bool] = {}
    lc_col_has_forced: dict[str, bool] = {}
    for col in declared_columns:
        if col.row_kind in ("detection", "forced"):
            if col.name not in lc_col_dtype:
                lc_col_order.append(col.name)
                lc_col_dtype[col.name] = col.dtype
                lc_col_has_det[col.name] = False
                lc_col_has_forced[col.name] = False
            if col.row_kind == "detection":
                lc_col_has_det[col.name] = True
            else:
                lc_col_has_forced[col.name] = True

    lc_stage_cols: list[tuple[str, Any, bool, bool]] = [
        (name, lc_col_dtype[name], lc_col_has_det[name], lc_col_has_forced[name]) for name in lc_col_order
    ]

    visit_meta_cache: dict[int, tuple[float, float, float, float]] = {}
    assembled_objects: list[_AssembledObject] = []
    scene_payload_records: list[tuple[int, list[_PendingPayload]]] = []

    for scene_pos, scene_res in enumerate(scene_results):
        hist_det = _apply_detection_links(
            scene_res.history._detections_view(),
            scene_res.objects,
            scene_res.detection_links,
        )
        hist_forced = scene_res.history._forced_view()

        # Group detections into associated (by local_object_id) and unassociated (for promotion).
        det_by_oid: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        unassociated_dets: list[tuple[int, dict[str, Any]]] = []
        if len(hist_det) > 0:
            det_records = hist_det.to_dict(orient="records")
            for h_idx, rec in enumerate(det_records):
                raw_oid = rec.get("local_object_id")
                if is_missing_scalar(raw_oid):
                    unassociated_dets.append((h_idx, rec))
                else:
                    det_oid = require_int(
                        raw_oid, name="detections.local_object_id", check_int64=True, type_exc=ValueError
                    )
                    det_by_oid.setdefault(det_oid, []).append((h_idx, rec))

        has_objects_or_unassoc = (scene_res.objects is not None and len(scene_res.objects) > 0) or len(
            unassociated_dets
        ) > 0
        comp_df = scene_res.components.components
        scene_min_tid = (
            int(comp_df["truth_id"].min()) if (has_objects_or_unassoc and len(comp_df) > 0) else -1
        )
        scene_comp_ra_c = np.empty(0, dtype=np.float64)
        scene_comp_dec_c = np.empty(0, dtype=np.float64)
        scene_comp_xyz: NDArray[np.float64] | None = None
        if has_objects_or_unassoc and margin_f is not None and len(comp_df) > 0:
            scene_comp_ra_c, scene_comp_dec_c = canonicalize_sky_coords(
                comp_df["ra"].to_numpy(dtype=np.float64),
                comp_df["dec"].to_numpy(dtype=np.float64),
            )
            if margin_f > 0.0:
                scene_comp_xyz = _sky_to_unit_vectors_canon(scene_comp_ra_c, scene_comp_dec_c)

        forced_by_oid: dict[int, list[dict[str, Any]]] = {}
        if len(hist_forced) > 0:
            for rec in hist_forced.to_dict(orient="records"):
                raw_oid = rec.get("local_object_id")
                if is_missing_scalar(raw_oid):
                    raise ValueError("Forced measurement row is missing 'local_object_id'.")
                forced_oid = require_int(
                    raw_oid, name="forced.local_object_id", check_int64=True, type_exc=ValueError
                )
                forced_by_oid.setdefault(forced_oid, []).append(rec)

        # Group stage-added nested rows by (table_name, local_object_id).
        nested_by_table_oid: dict[str, dict[int, list[dict[str, Any]]]] = {}
        for tbl_spec in nested_stage_cols:
            chunks = scene_res.nested_rows.get(tbl_spec.name, [])
            if not chunks:
                continue
            combined_tbl = pd.concat(chunks, ignore_index=True)
            tbl_map: dict[int, list[dict[str, Any]]] = {}
            sub_names = [sn for sn, _ in (tbl_spec.subcolumns or ())]
            for rec in combined_tbl.to_dict(orient="records"):
                oid_int = require_int(
                    rec["local_object_id"],
                    name=f"{tbl_spec.name}.local_object_id",
                    check_int64=True,
                    type_exc=ValueError,
                )
                tbl_map.setdefault(oid_int, []).append({sn: rec.get(sn) for sn in sub_names})
            nested_by_table_oid[tbl_spec.name] = tbl_map

        # 1. Assemble explicit associated objects from work["objects"].
        known_oids: set[int] = set()
        if scene_res.objects is not None and len(scene_res.objects) > 0:
            obj_df = scene_res.objects.reset_index(drop=True)
            for rec in obj_df.to_dict(orient="records"):
                oid = require_int(
                    rec["local_object_id"],
                    name="objects.local_object_id",
                    check_int64=True,
                    type_exc=ValueError,
                )
                if oid in known_oids:
                    raise ValueError(
                        f"Duplicate local_object_id={oid} in scene {scene_res.scene_id} objects."
                    )
                known_oids.add(oid)

                d_list = det_by_oid.get(oid, [])
                f_list = forced_by_oid.get(oid, [])
                obj_ra = _scalar_float_or_nan(rec, "ra")
                obj_dec = _scalar_float_or_nan(rec, "dec")
                if margin_f is not None:
                    _validate_object_within_margin(
                        scene_id=scene_res.scene_id,
                        local_object_id=oid,
                        obj_ra=obj_ra,
                        obj_dec=obj_dec,
                        comp_ra_canon=scene_comp_ra_c,
                        comp_dec_canon=scene_comp_dec_c,
                        comp_xyz=scene_comp_xyz,
                        margin=margin_f,
                        margin_limit=margin_limit,
                    )
                lc_rows, detected_by_obs = _build_lightcurve_rows_for_object(
                    scene_id=scene_res.scene_id,
                    local_object_id=oid,
                    det_rows=d_list,
                    forced_rows=f_list,
                    obj_ra_default=obj_ra,
                    obj_dec_default=obj_dec,
                    lc_stage_cols=lc_stage_cols,
                )

                # Fill missing n_detections / first_mjd / last_mjd when ObjectUpdateStage was omitted.
                det_mjds = [float(r["mjd"]) for r in lc_rows if r["detected"]]
                raw_ndet = rec.get("n_detections")
                n_det = (
                    len(det_mjds)
                    if is_missing_scalar(raw_ndet)
                    else require_int(
                        raw_ndet, name="objects.n_detections", check_int64=True, type_exc=ValueError
                    )
                )
                raw_fmjd = _scalar_float_or_nan(rec, "first_mjd")
                raw_lmjd = _scalar_float_or_nan(rec, "last_mjd")
                first_mjd = (
                    raw_fmjd if math.isfinite(raw_fmjd) else (min(det_mjds) if det_mjds else float("nan"))
                )
                last_mjd = (
                    raw_lmjd if math.isfinite(raw_lmjd) else (max(det_mjds) if det_mjds else float("nan"))
                )

                top_vals: dict[str, Any] = {
                    "ra": obj_ra,
                    "dec": obj_dec,
                    "ra_err": _scalar_float_or_nan(rec, "ra_err"),
                    "dec_err": _scalar_float_or_nan(rec, "dec_err"),
                    "n_detections": n_det,
                    "first_mjd": first_mjd,
                    "last_mjd": last_mjd,
                }
                for col in obj_stage_cols:
                    top_vals[col.name] = rec.get(col.name, None)

                obj_nested: dict[str, list[dict[str, Any]]] = {
                    tbl_spec.name: nested_by_table_oid.get(tbl_spec.name, {}).get(oid, [])
                    for tbl_spec in nested_stage_cols
                }
                sort_key = _extract_sort_key(
                    lc_rows=lc_rows,
                    top_values=top_vals,
                    scene_min_truth_id=scene_min_tid,
                    local_key_tie=oid,
                )
                assembled_objects.append(
                    _AssembledObject(
                        scene_id=scene_res.scene_id,
                        scene_res_idx=scene_pos,
                        scene_min_truth_id=scene_min_tid,
                        local_object_id=oid,
                        promoted_history_det_idx=None,
                        sort_key=sort_key,
                        top_values=top_vals,
                        lc_rows=lc_rows,
                        truth_rows=[],
                        nested_rows=obj_nested,
                        detected_by_obs=detected_by_obs,
                        history_det_indices=[h_idx for h_idx, _ in d_list],
                    )
                )

        # Verify no orphaned associated detections or forced rows reference unknown objects.
        unknown_forced_oids = sorted(set(forced_by_oid.keys()) - known_oids)
        if unknown_forced_oids:
            raise ValueError(
                f"Forced rows in scene {scene_res.scene_id} reference unknown local_object_id values: "
                f"{unknown_forced_oids}."
            )
        unknown_det_oids = sorted(set(det_by_oid.keys()) - known_oids)
        if unknown_det_oids:
            raise ValueError(
                f"Detection rows in scene {scene_res.scene_id} reference unknown local_object_id values: "
                f"{unknown_det_oids}."
            )

        # 2. Promote any unassociated detections (omitted AssociationStage) to single-row objects.
        for promo_ord, (h_idx, rec) in enumerate(unassociated_dets):
            det_ra = _scalar_float_or_nan(rec, "ra")
            det_dec = _scalar_float_or_nan(rec, "dec")
            if margin_f is not None:
                _validate_object_within_margin(
                    scene_id=scene_res.scene_id,
                    local_object_id=None,
                    obj_ra=det_ra,
                    obj_dec=det_dec,
                    comp_ra_canon=scene_comp_ra_c,
                    comp_dec_canon=scene_comp_dec_c,
                    comp_xyz=scene_comp_xyz,
                    margin=margin_f,
                    margin_limit=margin_limit,
                )
            mjd_val = float(rec["mjd"])
            lc_rows, detected_by_obs = _build_lightcurve_rows_for_object(
                scene_id=scene_res.scene_id,
                local_object_id=None,
                det_rows=[(h_idx, rec)],
                forced_rows=[],
                obj_ra_default=det_ra,
                obj_dec_default=det_dec,
                lc_stage_cols=lc_stage_cols,
            )
            top_vals = {
                "ra": det_ra,
                "dec": det_dec,
                "ra_err": _scalar_float_or_nan(rec, "ra_err"),
                "dec_err": _scalar_float_or_nan(rec, "dec_err"),
                "n_detections": 1,
                "first_mjd": mjd_val,
                "last_mjd": mjd_val,
            }
            for col in obj_stage_cols:
                top_vals[col.name] = None

            obj_nested = {tbl_spec.name: [] for tbl_spec in nested_stage_cols}
            sort_key = _extract_sort_key(
                lc_rows=lc_rows,
                top_values=top_vals,
                scene_min_truth_id=scene_min_tid,
                local_key_tie=-(promo_ord + 1),
            )
            assembled_objects.append(
                _AssembledObject(
                    scene_id=scene_res.scene_id,
                    scene_res_idx=scene_pos,
                    scene_min_truth_id=scene_min_tid,
                    local_object_id=None,
                    promoted_history_det_idx=h_idx,
                    sort_key=sort_key,
                    top_values=top_vals,
                    lc_rows=lc_rows,
                    truth_rows=[],
                    nested_rows=obj_nested,
                    detected_by_obs=detected_by_obs,
                    history_det_indices=[h_idx],
                )
            )

        scene_payload_records.append((scene_res.scene_id, list(scene_res.deferred_payloads)))

    # Apply region pixel containment filter before truth matching, ranking, and payload resolution.
    if margin_f is not None and assembled_objects:
        obj_ras = np.array([o.top_values["ra"] for o in assembled_objects], dtype=np.float64)
        obj_decs = np.array([o.top_values["dec"] for o in assembled_objects], dtype=np.float64)
        keep_mask = objects_in_region_mask(obj_ras, obj_decs, region)
        assembled_objects = [
            obj for obj, keep in zip(assembled_objects, keep_mask.tolist(), strict=True) if keep
        ]

    # Compute rotated-stamp truth rows lazily only for surviving in-region objects.
    scene_truth_cache: dict[
        int,
        tuple[
            dict[int, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]],
            dict[int, dict[str, Any]],
        ],
    ] = {}
    for obj in assembled_objects:
        ctx = scene_truth_cache.get(obj.scene_res_idx)
        if ctx is None:
            sr_comp = scene_results[obj.scene_res_idx].components
            c_df = sr_comp.components
            obs_map = _group_positive_obs_by_visit(sr_comp.observations)
            t_map: dict[int, dict[str, Any]] = {}
            if len(c_df) > 0:
                for tid, cls_lbl, part_v, row_v, gid in zip(
                    c_df["truth_id"].to_numpy(dtype=np.int64).tolist(),
                    c_df["class_label"].astype(str).tolist(),
                    c_df["part"].to_numpy(dtype=np.int64).tolist(),
                    c_df["row"].to_numpy(dtype=np.int64).tolist(),
                    c_df["group_id"].astype(str).tolist(),
                    strict=True,
                ):
                    t_map[tid] = {
                        "truth_id": tid,
                        "class_label": cls_lbl,
                        "part": part_v,
                        "row": row_v,
                        "group_id": gid,
                    }
            ctx = (obs_map, t_map)
            scene_truth_cache[obj.scene_res_idx] = ctx
        obs_by_visit, truth_row_by_id = ctx
        obj.truth_rows = _compute_truth_rows_for_object(
            lc_rows=obj.lc_rows,
            truth_row_by_id=truth_row_by_id,
            obs_by_visit=obs_by_visit,
            visit_meta_cache=visit_meta_cache,
            obstable=obstable,
            stamp_size=stamp_size,
        )

    # Deterministically rank all surviving region objects and assign encoded int64 object_ids.
    assembled_objects.sort(key=lambda item: item.sort_key)
    n_obj = len(assembled_objects)
    object_ids = [encode_object_id(region_order, region_pixel, rank) for rank in range(n_obj)]

    # Build lookup tables for deferred payload survival resolution.
    scene_oid_to_final: dict[tuple[int, int], tuple[int, dict[int, bool]]] = {}
    scene_hdet_to_final: dict[tuple[int, int], int] = {}
    for obj, final_oid in zip(assembled_objects, object_ids, strict=True):
        if obj.local_object_id is not None:
            scene_oid_to_final[(obj.scene_id, obj.local_object_id)] = (final_oid, obj.detected_by_obs)
        for h_idx in obj.history_det_indices:
            scene_hdet_to_final[(obj.scene_id, h_idx)] = final_oid

    payloads_by_stage: list[list[tuple[tuple[int, int, int], ResolvedPayload]]] = [
        [] for _ in range(n_stages)
    ]
    for scene_id, pending_list in scene_payload_records:
        for pending in pending_list:
            ref = pending.row_ref
            if isinstance(ref, DetectionRowRef):
                if pending.resolved_history_det_idx is None:
                    continue
                det_final_oid = scene_hdet_to_final.get((scene_id, pending.resolved_history_det_idx))
                if det_final_oid is None:
                    continue
                resolved = ResolvedPayload(
                    stage_key=pending.stage_key,
                    object_id=det_final_oid,
                    obs_idx=ref.obs_idx,
                    payload=pending.payload,
                )
                sort_t = (det_final_oid, ref.obs_idx, pending.registration_seq)
                payloads_by_stage[pending.stage_index].append((sort_t, resolved))
            elif isinstance(ref, ObjectRowRef):
                entry = scene_oid_to_final.get((scene_id, ref.local_object_id))
                if entry is None:
                    continue
                obj_final_oid, det_by_obs = entry
                if ref.obs_idx is not None:
                    if ref.obs_idx not in det_by_obs:
                        continue
                    if ref.skip_if_detected and det_by_obs[ref.obs_idx]:
                        continue
                resolved = ResolvedPayload(
                    stage_key=pending.stage_key,
                    object_id=obj_final_oid,
                    obs_idx=ref.obs_idx,
                    payload=pending.payload,
                )
                sort_t = (obj_final_oid, -1 if ref.obs_idx is None else ref.obs_idx, pending.registration_seq)
                payloads_by_stage[pending.stage_index].append((sort_t, resolved))

    final_payloads: list[list[ResolvedPayload]] = [
        [rp for _, rp in sorted(bucket, key=lambda pair: pair[0])] for bucket in payloads_by_stage
    ]

    # Build top-level NestedFrame with exact canonical + stage-added columns.
    top_index = pd.RangeIndex(n_obj)
    top_data: dict[str, pd.Series] = {
        "object_id": pd.Series(object_ids, dtype=np.int64, index=top_index),
        "ra": pd.Series([o.top_values["ra"] for o in assembled_objects], dtype=np.float64, index=top_index),
        "dec": pd.Series([o.top_values["dec"] for o in assembled_objects], dtype=np.float64, index=top_index),
        "ra_err": pd.Series(
            [o.top_values["ra_err"] for o in assembled_objects], dtype=np.float64, index=top_index
        ),
        "dec_err": pd.Series(
            [o.top_values["dec_err"] for o in assembled_objects], dtype=np.float64, index=top_index
        ),
        "n_detections": pd.Series(
            [o.top_values["n_detections"] for o in assembled_objects], dtype=np.int64, index=top_index
        ),
        "first_mjd": pd.Series(
            [o.top_values["first_mjd"] for o in assembled_objects], dtype=np.float64, index=top_index
        ),
        "last_mjd": pd.Series(
            [o.top_values["last_mjd"] for o in assembled_objects], dtype=np.float64, index=top_index
        ),
    }
    for col in obj_stage_cols:
        top_data[col.name] = coerce_column_to_dtype(
            [o.top_values[col.name] for o in assembled_objects],
            col.dtype,
            index=top_index,
        )

    nf = NestedFrame(top_data, index=top_index)

    # Attach nested lightcurve table (preserving 0-row sub-tables and exact schema).
    lc_col_specs: list[tuple[str, Any]] = [
        ("mjd", np.float64),
        ("filter", pd.StringDtype()),
        ("obs_idx", np.int64),
        ("detected", np.bool_),
        ("obj_ra", np.float64),
        ("obj_dec", np.float64),
        ("forced_flux", np.float64),
        ("forced_fluxerr", np.float64),
        *[(col_name, np.float64) for col_name in _LIGHTCURVE_DET_FLOAT_COLUMNS],
        *[(col_name, col_dtype) for col_name, col_dtype, _, _ in lc_stage_cols],
    ]
    nf["lightcurve"] = _pack_nested_series(
        [o.lc_rows for o in assembled_objects],
        lc_col_specs,
        index=top_index,
        name="lightcurve",
    )

    # Attach nested truth table (false positives receive a typed 0-row DataFrame, not None).
    truth_col_specs: list[tuple[str, Any]] = [
        ("truth_id", np.int64),
        ("class_label", pd.StringDtype()),
        ("part", np.int64),
        ("row", np.int64),
        ("group_id", pd.StringDtype()),
    ]
    nf["truth"] = _pack_nested_series(
        [o.truth_rows for o in assembled_objects],
        truth_col_specs,
        index=top_index,
        name="truth",
    )

    # Attach every declared stage-added nested table (preserving exact schema even if 0 rows).
    for tbl_spec in nested_stage_cols:
        sub_specs = list(tbl_spec.subcolumns or ())
        nf[tbl_spec.name] = _pack_nested_series(
            [o.nested_rows.get(tbl_spec.name, []) for o in assembled_objects],
            sub_specs,
            index=top_index,
            name=tbl_spec.name,
        )

    return nf, final_payloads
