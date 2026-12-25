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
    has_default_range_index,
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
)
from .pipeline_emulator import SceneExecutionResult
from .sampler import _sky_to_tangent_validated, rotate_tangent_to_frame
from .workspace import (
    _DETECTION_FLOAT_COLUMNS,
    _LIGHTCURVE_CORE_COLUMN_NAMES,
    _NUMPY_INT_TO_NULLABLE,
    _OBJECT_CORE_COLUMN_NAMES,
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

OBJECT_CORE_COLUMNS: tuple[str, ...] = _OBJECT_CORE_COLUMN_NAMES
"""Canonical top-level core columns on every output ``NestedFrame``."""

LIGHTCURVE_CORE_COLUMNS: tuple[str, ...] = _LIGHTCURVE_CORE_COLUMN_NAMES
"""Canonical 23 core columns on every output nested ``lightcurve`` table."""

TRUTH_CORE_COLUMNS: tuple[str, ...] = ("truth_id", "class_label", "part", "row", "group_id")
"""Canonical 5 columns on every output nested ``truth`` table."""

_EMPTY_F64: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_I64: NDArray[np.int64] = np.empty(0, dtype=np.int64)
_PANDAS_NULLABLE_DTYPES: frozenset[Any] = frozenset(
    {pd.BooleanDtype(), pd.Float32Dtype(), pd.Float64Dtype(), *_NUMPY_INT_TO_NULLABLE.values()}
)


def encode_object_id(order: int, pixel: int, rank: int) -> int:
    """Deterministically pack ``(healpix_order, healpix_pixel, in_region_rank)`` into ``int64``.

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
    """
    o = require_int(order, name="order", min_val=0, max_val=OBJECT_ID_MAX_ORDER)
    p = require_int(pixel, name="pixel", min_val=0, max_val=12 * (4**o) - 1)
    r = require_int(rank, name="rank", min_val=0, max_val=_MAX_RANK)
    return (o << _ORDER_SHIFT) | (p << _PIXEL_SHIFT) | r


def decode_object_id(object_id: int) -> tuple[int, int, int]:
    """Decode a non-negative ``object_id`` back into ``(order, pixel, rank)``.

    Parameters
    ----------
    object_id : int
        Encoded non-negative ``int64`` object identifier from :func:`encode_object_id`.

    Returns
    -------
    order, pixel, rank : tuple of (int, int, int)
        Decoded HEALPix order, HEALPix pixel index, and 0-based in-region rank.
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


def _in_rotated_stamp_validated(
    comp_ra: NDArray[np.float64],
    comp_dec: NDArray[np.float64],
    c_ra: float,
    c_dec: float,
    *,
    rot_deg: float,
    half_width: float,
    p_ra: float | None,
    p_dec: float | None,
) -> NDArray[np.bool_]:
    """Evaluate rotated-stamp containment on pre-validated ``float64`` coordinates."""
    if comp_ra.size == 0:
        return np.empty(comp_ra.shape, dtype=np.bool_)
    if p_ra is not None and p_dec is not None:
        pra, pdec = np.asarray(p_ra, dtype=np.float64), np.asarray(p_dec, dtype=np.float64)
        xc, yc = _sky_to_tangent_validated(comp_ra, comp_dec, pra, pdec)
        x0, y0 = _sky_to_tangent_validated(
            np.asarray(c_ra, dtype=np.float64), np.asarray(c_dec, dtype=np.float64), pra, pdec
        )
        dx, dy = xc - float(x0), yc - float(y0)
    else:
        dx, dy = _sky_to_tangent_validated(
            comp_ra, comp_dec, np.asarray(c_ra, dtype=np.float64), np.asarray(c_dec, dtype=np.float64)
        )
    u, v = rotate_tangent_to_frame(dx, dy, rot_deg)
    return np.asarray((np.abs(u) <= half_width) & (np.abs(v) <= half_width), dtype=np.bool_)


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

    Parameters
    ----------
    comp_ra, comp_dec : array-like of float
        Component right ascension and declination [deg].
    center_ra, center_dec : float
        Stamp center sky coordinates [deg].
    rotation_deg : float, default 0.0
        Visit sky rotation angle [deg] (East of North).
    stamp_size : int
        Square cutout width in pixels [px] (> 0).
    pixel_scale : float
        Detector pixel scale [arcsec / px] (> 0, finite).
    pointing_ra, pointing_dec : float, optional
        Visit pointing sky coordinates [deg]. Must be supplied together or both omitted.

    Returns
    -------
    numpy.ndarray of bool
        Boolean mask matching the NumPy broadcast shape of ``(comp_ra, comp_dec)``.
    """
    if (pointing_ra is None) != (pointing_dec is None):
        raise ValueError("pointing_ra and pointing_dec must either both be provided or both be None.")
    s_size = require_int(stamp_size, name="stamp_size", min_val=1, exc_type=ValueError)
    ps = require_float(pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True)
    rot = require_float(rotation_deg, name="rotation_deg")
    c_ra = require_float(center_ra, name="center_ra")
    c_dec = require_float(center_dec, name="center_dec")
    ra_arr, dec_arr = np.broadcast_arrays(
        coerce_float64_array(comp_ra, name="comp_ra"),
        coerce_float64_array(comp_dec, name="comp_dec"),
    )
    p_ra = require_float(pointing_ra, name="pointing_ra") if pointing_ra is not None else None
    p_dec = require_float(pointing_dec, name="pointing_dec") if pointing_dec is not None else None
    return _in_rotated_stamp_validated(
        ra_arr,
        dec_arr,
        c_ra,
        c_dec,
        rot_deg=rot,
        half_width=0.5 * s_size * ps,
        p_ra=p_ra,
        p_dec=p_dec,
    )


def _validate_nullable_int64_series(col: pd.Series, *, name: str) -> pd.Series:
    """Validate a nullable integer Series as ``pd.Int64Dtype()``, rejecting bool/float/overflow."""
    if col.dtype == pd.Int64Dtype():
        return col
    if pd.api.types.is_bool_dtype(col.dtype):
        raise ValueError(f"{name} must be integer-valued, not bool.")
    out = pd.array([pd.NA] * len(col), dtype=pd.Int64Dtype())
    valid = col.notna()
    if bool(valid.any()):
        out[valid.to_numpy(dtype=np.bool_)] = series_to_int64(col.loc[valid], name=name)
    return pd.Series(out, index=col.index)


def _to_pa_array(ser: pd.Series) -> pa.Array:
    """Convert a typed pandas Series to a contiguous ``pyarrow.Array``."""
    arr = pa.array(ser, from_pandas=True)
    return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr


def _series_to_pa_array(ser: pd.Series, col_dtype: Any) -> pa.Array:
    """Convert a coerced Series to ``pyarrow.Array``, normalizing float ``NaN`` to Arrow ``null``."""
    pa_type: pa.DataType | None = None
    np_dt: np.dtype[Any] | None = None
    if isinstance(col_dtype, pd.ArrowDtype) and pa.types.is_floating(col_dtype.pyarrow_dtype):
        pa_type = col_dtype.pyarrow_dtype
        np_dt = np.dtype(pa_type.to_pandas_dtype())
    elif isinstance(ser.dtype, pd.Float32Dtype | pd.Float64Dtype) or (
        isinstance(ser.dtype, np.dtype) and ser.dtype.kind == "f"
    ):
        np_dt = ser.dtype if isinstance(ser.dtype, np.dtype) else ser.dtype.numpy_dtype
        pa_type = pa.from_numpy_dtype(np_dt)
    if pa_type is not None and np_dt is not None:
        return pa.array(ser.to_numpy(dtype=np_dt, na_value=np.nan), type=pa_type, from_pandas=True)
    return _to_pa_array(ser)


def _make_nested_series(
    offsets: NDArray[np.int64], arrays: list[pa.Array], names: list[str], *, index: pd.Index, name: str
) -> NestedSeries:
    """Build a ``NestedSeries`` from shared ``offsets`` and parallel flat ``pyarrow.Array`` columns."""
    struct_arr = pa.StructArray.from_arrays(
        [pa.LargeListArray.from_arrays(offsets, arr) for arr in arrays], names=names
    )
    return NestedSeries(struct_arr, dtype=NestedDtype(struct_arr.type), index=index, name=name)


def _apply_detection_links(
    hist_det: pd.DataFrame, objects: pd.DataFrame | None, detection_links: pd.DataFrame | None
) -> pd.DataFrame:
    """Apply optional multi-block ``detection_links`` without mutating ``history.detections``."""
    no_links = detection_links is None or len(detection_links) == 0
    if (
        no_links
        and "local_object_id" in hist_det.columns
        and hist_det["local_object_id"].dtype == pd.Int64Dtype()
        and has_default_range_index(hist_det.index)
    ):
        return hist_det
    det_df = hist_det.copy(deep=False)
    det_df.index = pd.RangeIndex(len(det_df))
    det_df["local_object_id"] = (
        pd.Series([pd.NA] * len(det_df), dtype=pd.Int64Dtype())
        if "local_object_id" not in det_df.columns
        else _validate_nullable_int64_series(det_df["local_object_id"], name="detections.local_object_id")
    )
    if no_links:
        return det_df
    assert detection_links is not None
    links = (
        detection_links
        if has_default_range_index(detection_links.index)
        else detection_links.reset_index(drop=True)
    )
    if "history_det_idx" not in links.columns or "local_object_id" not in links.columns:
        raise ValueError("detection_links must contain 'history_det_idx' and 'local_object_id' columns.")
    if objects is None or len(objects) == 0 or "local_object_id" not in objects.columns:
        raise ValueError("detection_links references local_object_id values but 'objects' is empty.")

    valid_oids = set(series_to_int64(objects["local_object_id"], name="objects.local_object_id").tolist())
    det_indices = series_to_int64(links["history_det_idx"], name="detection_links.history_det_idx")
    link_oids = series_to_int64(links["local_object_id"], name="detection_links.local_object_id")
    n_det = len(det_df)
    if det_indices.size > 0 and (int(det_indices.min()) < 0 or int(det_indices.max()) >= n_det):
        raise ValueError(f"detection_links.history_det_idx out of bounds for {n_det} archived detections.")
    if np.unique(det_indices).size != det_indices.size:
        raise ValueError("Duplicate history_det_idx entries found in detection_links.")
    unknown_oids = sorted({int(oid) for oid in link_oids.tolist()} - valid_oids)
    if unknown_oids:
        raise ValueError(f"detection_links references unknown local_object_id values: {unknown_oids}.")

    oid_arr = det_df["local_object_id"].array.copy()
    oid_arr[det_indices] = link_oids
    det_df["local_object_id"] = pd.Series(oid_arr, index=det_df.index)
    return det_df


@dataclass(frozen=True)
class _SceneArrays:
    """Pre-extracted columnar arrays for one scene's detections or forced rows."""

    obs_idx: NDArray[np.int64]
    mjd: NDArray[np.float64]
    filt: NDArray[Any]
    obj_ra: NDArray[np.float64] | None
    obj_dec: NDArray[np.float64] | None
    floats: dict[str, NDArray[np.float64] | None]
    stage_cols: dict[str, pd.Series]


@dataclass(frozen=True)
class _ObjectLightcurve:
    """Sorted columnar lightcurve arrays for one object (``-1`` sentinel for absent rows)."""

    mjd: NDArray[np.float64]
    obs_idx: NDArray[np.int64]
    det_idx: NDArray[np.int64]
    forced_idx: NDArray[np.int64]
    obj_ra: NDArray[np.float64]
    obj_dec: NDArray[np.float64]


_EMPTY_OBJECT_LC = _ObjectLightcurve(_EMPTY_F64, _EMPTY_I64, _EMPTY_I64, _EMPTY_I64, _EMPTY_F64, _EMPTY_F64)


@dataclass(frozen=True)
class _SceneAssemblyCtx:
    """Shared per-scene read-only arrays and component references used while assembling objects."""

    scene_id: int
    det: _SceneArrays | None
    forced: _SceneArrays | None
    comp_df: pd.DataFrame
    obs_df: pd.DataFrame
    scene_min_tid: int
    stamp_size: int
    has_det_cutout_size: bool = False


@dataclass
class _AssembledObject:
    """Intermediate per-object record accumulated across scenes prior to deterministic ranking."""

    ctx: _SceneAssemblyCtx
    local_object_id: int | None
    sort_key: tuple[float, int, float, float, float, float, int, int]
    top_core: tuple[float, float, float, float, int, float, float]
    top_stage: list[Any]
    lc: _ObjectLightcurve
    truth_slice: tuple[pd.DataFrame, NDArray[np.int64]] | None
    nested_slices: dict[str, tuple[pd.DataFrame, NDArray[np.int64]]]
    detected_by_obs: dict[int, bool]
    history_det_indices: list[int]


def _extract_float64_columns(
    df: pd.DataFrame, col_names: Sequence[str], *, table_name: str
) -> dict[str, NDArray[np.float64]]:
    """Extract float64 arrays, batching native numeric columns and validating others."""
    df_cols = set(df.columns)
    present = [c for c in col_names if c in df_cols]
    if not present:
        return {}
    fast: list[str] = []
    out: dict[str, NDArray[np.float64]] = {}
    for c in present:
        dt = df[c].dtype
        if isinstance(dt, np.dtype) and dt.kind in ("f", "i", "u"):
            fast.append(c)
        else:
            out[c] = coerce_float64_array(df[c], name=f"{table_name}.{c}")
    if len(fast) == 1:
        c0 = fast[0]
        out[c0] = df[c0].to_numpy(dtype=np.float64, copy=False)
    elif fast:
        mat = df[fast].to_numpy(dtype=np.float64, copy=False)
        for i, c in enumerate(fast):
            out[c] = mat[:, i]
    return out


def _extract_scene_arrays(
    df: pd.DataFrame, float_cols: Sequence[str], stage_names: Sequence[str], *, table_name: str
) -> _SceneArrays | None:
    """Pre-extract typed column arrays for one scene's history detections or forced frame."""
    if len(df) == 0:
        return None
    df_cols = set(df.columns)
    by_col = _extract_float64_columns(df, ("mjd", "obj_ra", "obj_dec", *float_cols), table_name=table_name)
    return _SceneArrays(
        obs_idx=df["obs_idx"].to_numpy(dtype=np.int64, copy=False),
        mjd=by_col["mjd"],
        filt=df["filter"].astype(str).to_numpy(),
        obj_ra=by_col.get("obj_ra"),
        obj_dec=by_col.get("obj_dec"),
        floats={c: by_col.get(c) for c in float_cols},
        stage_cols={c: df[c] for c in stage_names if c in df_cols},
    )


def _group_int64_indices(oids: NDArray[np.int64]) -> dict[int, NDArray[np.int64]]:
    """Group row positions ``0..len(oids)-1`` by ascending ``int64`` key preserving order."""
    if oids.size == 0:
        return {}
    order = np.argsort(oids, kind="mergesort")
    uniq, starts = np.unique(oids[order], return_index=True)
    stops = np.empty_like(starts)
    stops[:-1], stops[-1] = starts[1:], oids.size
    return {
        int(u): order[int(s) : int(e)]
        for u, s, e in zip(uniq.tolist(), starts.tolist(), stops.tolist(), strict=True)
    }


def _populate_visit_meta_cache(
    obs_indices: Sequence[int],
    visit_meta_cache: dict[int, tuple[float, float, float, float]],
    obstable: ObsTable,
) -> None:
    """Batch-populate and validate ``visit_meta_cache`` for all uncached ``obs_idx`` values."""
    missing = [oidx for oidx in obs_indices if oidx not in visit_meta_cache]
    if not missing:
        return
    idx_arr = np.array(missing, dtype=np.int64)
    for col in ("ra", "dec", "pixel_scale", "rotation"):
        if col in obstable and isinstance(raw := obstable[col], Mapping):
            bands = (
                dict.fromkeys(obstable.get_value_per_row("filter", indices=idx_arr))
                if "filter" in obstable
                else raw
            )
            for band in bands:
                if band in raw:
                    require_float(raw[band], name=col)
    p_ra = coerce_float64_array(obstable.get_value_per_row("ra", indices=idx_arr), name="pointing_ra")
    p_dec = coerce_float64_array(obstable.get_value_per_row("dec", indices=idx_arr), name="pointing_dec")
    ps = coerce_float64_array(obstable.get_value_per_row("pixel_scale", indices=idx_arr), name="pixel_scale")
    rot = (
        coerce_float64_array(
            obstable.get_value_per_row("rotation", indices=idx_arr, default=0.0), name="rotation_deg"
        )
        if "rotation" in obstable
        else np.zeros(idx_arr.size, dtype=np.float64)
    )
    if not (
        bool(np.all(np.isfinite(p_ra)))
        and bool(np.all(np.isfinite(p_dec)))
        and bool(np.all((p_dec >= -90.0) & (p_dec <= 90.0)))
    ):
        raise ValueError("Visit pointing (ra, dec) must be finite with dec in [-90, 90] degrees.")
    if not (bool(np.all(np.isfinite(ps))) and bool(np.all(ps > 0.0))):
        raise ValueError("Visit pixel_scale must be finite and strictly positive.")
    if not bool(np.all(np.isfinite(rot))):
        raise ValueError("Visit rotation_deg must be finite.")
    for i, oidx in enumerate(missing):
        visit_meta_cache[oidx] = (float(p_ra[i]), float(p_dec[i]), float(ps[i]), float(rot[i]))


def _build_scene_obs_by_visit(
    obs_df: pd.DataFrame, comp_pos_by_tid: dict[int, int]
) -> tuple[dict[int, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]], int]:
    """Group positive-flux scene observations by ``obs_idx`` via NumPy and validate coordinates."""
    if len(obs_df) == 0 or not comp_pos_by_tid:
        return {}, 0
    keep = coerce_float64_array(obs_df["flux_perfect"], name="observations.flux_perfect") > 0.0
    if not bool(np.any(keep)):
        return {}, 0

    tids = series_to_int64(obs_df["truth_id"], name="observations.truth_id")
    obs_idx = series_to_int64(obs_df["obs_idx"], name="observations.obs_idx")
    comp_ra = coerce_float64_array(obs_df["ra"], name="observations.ra")
    comp_dec = coerce_float64_array(obs_df["dec"], name="observations.dec")
    if len(comp_pos_by_tid) == 1:
        keep = keep & (tids == next(iter(comp_pos_by_tid)))
    else:
        comp_tids = np.fromiter(comp_pos_by_tid.keys(), dtype=np.int64, count=len(comp_pos_by_tid))
        comp_tids.sort()
        idx_s = np.searchsorted(comp_tids, tids)
        keep = keep & (idx_s < comp_tids.size) & (comp_tids[np.minimum(idx_s, comp_tids.size - 1)] == tids)
    if not bool(np.any(keep)):
        return {}, 0
    if not bool(np.all(keep)):
        tids, obs_idx, comp_ra, comp_dec = tids[keep], obs_idx[keep], comp_ra[keep], comp_dec[keep]

    if not (
        bool(np.all(np.isfinite(comp_ra)))
        and bool(np.all(np.isfinite(comp_dec)))
        and bool(np.all((comp_dec >= -90.0) & (comp_dec <= 90.0)))
    ):
        raise ValueError("Scene component (ra, dec) coordinates must be finite with dec in [-90, 90].")

    reachable_count = 1 if len(comp_pos_by_tid) == 1 else int(np.unique(tids).size)
    n = obs_idx.size
    if n == 1 or bool(np.all(obs_idx[1:] > obs_idx[:-1])):
        return (
            {int(obs_idx[i]): (tids[i : i + 1], comp_ra[i : i + 1], comp_dec[i : i + 1]) for i in range(n)},
            reachable_count,
        )
    grouped = _group_int64_indices(obs_idx)
    return {o: (tids[pos], comp_ra[pos], comp_dec[pos]) for o, pos in grouped.items()}, reachable_count


def _index_rows_by_obs(
    obs_arr: NDArray[np.int64],
    indices: Sequence[int],
    scene_id: int,
    local_object_id: int | None,
    row_label: str,
) -> dict[int, int]:
    """Map unique ``obs_idx`` to row position, rejecting duplicate ``(local_object_id, obs_idx)``."""
    by_obs: dict[int, int] = {}
    for row_idx in indices:
        oidx = int(obs_arr[row_idx])
        if oidx in by_obs:
            raise ValueError(
                f"Duplicate (local_object_id, obs_idx) {row_label} row in scene_id={scene_id} "
                f"for local_object_id={local_object_id}, obs_idx={oidx}."
            )
        by_obs[oidx] = row_idx
    return by_obs


def _build_object_lightcurve_rows(
    ctx: _SceneAssemblyCtx,
    *,
    local_object_id: int | None,
    det_indices: list[int],
    forced_indices: list[int],
    obj_ra: float,
    obj_dec: float,
) -> tuple[_ObjectLightcurve, dict[int, bool]]:
    """Build sorted columnar lightcurve rows and ``detected_by_obs`` for one object."""
    det_by_obs = (
        _index_rows_by_obs(ctx.det.obs_idx, det_indices, ctx.scene_id, local_object_id, "detection")
        if ctx.det is not None
        else {}
    )
    forced_by_obs = (
        _index_rows_by_obs(ctx.forced.obs_idx, forced_indices, ctx.scene_id, local_object_id, "forced")
        if ctx.forced is not None
        else {}
    )
    if not det_by_obs and not forced_by_obs:
        return _EMPTY_OBJECT_LC, {}

    if not forced_by_obs:
        assert ctx.det is not None
        d_idx_arr = np.array(det_indices, dtype=np.int64)
        obs_arr, mjd_arr = ctx.det.obs_idx[d_idx_arr], ctx.det.mjd[d_idx_arr]
        f_idx_arr = np.full(d_idx_arr.size, -1, dtype=np.int64)
        has_d, has_f = np.ones(d_idx_arr.size, dtype=np.bool_), np.zeros(d_idx_arr.size, dtype=np.bool_)
        safe_d, safe_f = d_idx_arr, np.zeros(d_idx_arr.size, dtype=np.int64)
    else:
        all_obs = list(dict.fromkeys((*det_by_obs, *forced_by_obs)))
        obs_arr = np.array(all_obs, dtype=np.int64)
        d_idx_arr = np.array([det_by_obs.get(o, -1) for o in all_obs], dtype=np.int64)
        f_idx_arr = np.array([forced_by_obs.get(o, -1) for o in all_obs], dtype=np.int64)
        has_d, has_f = d_idx_arr >= 0, f_idx_arr >= 0
        safe_d, safe_f = np.maximum(d_idx_arr, 0), np.maximum(f_idx_arr, 0)
        if ctx.det is not None and ctx.forced is not None:
            mjd_arr = np.where(has_d, ctx.det.mjd[safe_d], ctx.forced.mjd[safe_f])
        elif ctx.det is not None:
            mjd_arr = ctx.det.mjd[safe_d]
        else:
            assert ctx.forced is not None
            mjd_arr = ctx.forced.mjd[safe_f]

    n_lc = obs_arr.size
    ora_arr, odec_arr = np.full(n_lc, obj_ra, dtype=np.float64), np.full(n_lc, obj_dec, dtype=np.float64)
    for table, has_t, safe_t in ((ctx.det, has_d, safe_d), (ctx.forced, has_f, safe_f)):
        if table is not None and table.obj_ra is not None and table.obj_dec is not None and bool(has_t.any()):
            t_ra, t_dec = table.obj_ra[safe_t], table.obj_dec[safe_t]
            t_ok = has_t & np.isfinite(t_ra) & np.isfinite(t_dec)
            ora_arr, odec_arr = np.where(t_ok, t_ra, ora_arr), np.where(t_ok, t_dec, odec_arr)

    if n_lc > 1 and not bool(
        np.all((mjd_arr[1:] > mjd_arr[:-1]) | ((mjd_arr[1:] == mjd_arr[:-1]) & (obs_arr[1:] > obs_arr[:-1])))
    ):
        order = np.lexsort((obs_arr, mjd_arr))
        mjd_arr, obs_arr = mjd_arr[order], obs_arr[order]
        d_idx_arr, f_idx_arr = d_idx_arr[order], f_idx_arr[order]
        ora_arr, odec_arr = ora_arr[order], odec_arr[order]

    det_map = (
        dict.fromkeys(obs_arr.tolist(), True)
        if not forced_by_obs
        else {int(o): bool(h) for o, h in zip(obs_arr.tolist(), (d_idx_arr >= 0).tolist(), strict=True)}
    )
    return _ObjectLightcurve(mjd_arr, obs_arr, d_idx_arr, f_idx_arr, ora_arr, odec_arr), det_map


def _det_forced_row_masks(
    lc: _ObjectLightcurve, has_det: bool, has_forced: bool
) -> tuple[NDArray[np.bool_] | None, NDArray[np.bool_] | None]:
    """Return ``(use_det, use_forced)`` boolean row masks enforcing detection-over-forced precedence."""
    use_det = (lc.det_idx >= 0) if has_det else None
    if not has_forced:
        return use_det, None
    use_for = (lc.forced_idx >= 0) if use_det is None else ((~use_det) & (lc.forced_idx >= 0))
    return use_det, use_for


def _resolve_row_truth_widths(
    ctx: _SceneAssemblyCtx,
    lc: _ObjectLightcurve,
    det_cs_arr: NDArray[np.float64] | None,
    for_cs_arr: NDArray[np.float64] | None,
) -> NDArray[np.float64] | None:
    """Resolve per-row truth width ``max(stamp_size, cutout_size)`` mirroring ``_lc_col_sources``."""
    if det_cs_arr is None and for_cs_arr is None:
        return None
    cs = np.full(lc.obs_idx.size, np.nan, dtype=np.float64)
    use_d, use_f = _det_forced_row_masks(lc, ctx.has_det_cutout_size, for_cs_arr is not None)
    if det_cs_arr is not None and use_d is not None and bool(np.any(use_d)):
        cs[use_d] = det_cs_arr[lc.det_idx[use_d]]
    if for_cs_arr is not None and use_f is not None and bool(np.any(use_f)):
        cs[use_f] = for_cs_arr[lc.forced_idx[use_f]]
    np.fmax(cs, float(ctx.stamp_size), out=cs)
    return cs


def _compute_truth_slice(
    ctx: _SceneAssemblyCtx,
    lc: _ObjectLightcurve,
    comp_pos_by_tid: dict[int, int],
    obs_by_visit: dict[int, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]],
    reachable_count: int,
    visit_meta_cache: dict[int, tuple[float, float, float, float]],
    det_cs_arr: NDArray[np.float64] | None,
    for_cs_arr: NDArray[np.float64] | None,
) -> tuple[pd.DataFrame, NDArray[np.int64]] | None:
    """Compute matched truth component positions across ``lc`` with validated early exit."""
    c_ra_arr, c_dec_arr = lc.obj_ra, lc.obj_dec
    if (
        ctx.det is not None
        and (det_ra := ctx.det.floats["ra"]) is not None
        and (det_dec := ctx.det.floats["dec"]) is not None
    ):
        has_d = lc.det_idx >= 0
        if bool(np.any(has_d)):
            safe_d = np.maximum(lc.det_idx, 0)
            dr, dd = det_ra[safe_d], det_dec[safe_d]
            use_d = has_d & np.isfinite(dr) & np.isfinite(dd)
            if bool(np.any(use_d)):
                c_ra_arr, c_dec_arr = np.where(use_d, dr, c_ra_arr), np.where(use_d, dd, c_dec_arr)

    finite_center = np.isfinite(c_ra_arr) & np.isfinite(c_dec_arr)
    if bool(np.any(finite_center & ((c_dec_arr < -90.0) | (c_dec_arr > 90.0)))):
        raise ValueError("sky_to_tangent dec coordinates must lie in [-90, 90] degrees.")
    if not comp_pos_by_tid or reachable_count == 0:
        return None

    matched_tids: set[int] = set()
    row_widths = _resolve_row_truth_widths(ctx, lc, det_cs_arr, for_cs_arr)
    half_width_factor = 0.5 * ctx.stamp_size
    obs_list = lc.obs_idx.tolist()
    for k in np.flatnonzero(finite_center).tolist():
        oidx = obs_list[k]
        if (visit_entry := obs_by_visit.get(oidx)) is None:
            continue
        tids, comp_ra, comp_dec = visit_entry
        if matched_tids:
            if tids.size == 1:
                if int(tids[0]) in matched_tids:
                    continue
            else:
                unmatched = [j for j, t in enumerate(tids.tolist()) if t not in matched_tids]
                if not unmatched:
                    continue
                if len(unmatched) < tids.size:
                    tids, comp_ra, comp_dec = tids[unmatched], comp_ra[unmatched], comp_dec[unmatched]

        p_ra, p_dec, pix_scale, rot_deg = visit_meta_cache[oidx]
        mask = _in_rotated_stamp_validated(
            comp_ra,
            comp_dec,
            float(c_ra_arr[k]),
            float(c_dec_arr[k]),
            rot_deg=rot_deg,
            half_width=(half_width_factor if row_widths is None else 0.5 * float(row_widths[k])) * pix_scale,
            p_ra=p_ra,
            p_dec=p_dec,
        )
        if bool(np.any(mask)):
            matched_tids.update(tids[mask].tolist())
            if len(matched_tids) == reachable_count:
                break

    if not matched_tids:
        return None
    return (ctx.comp_df, np.array([comp_pos_by_tid[tid] for tid in sorted(matched_tids)], dtype=np.int64))


def _validate_scene_objects_within_margin(
    scene_id: int,
    scene_objects: Sequence[_AssembledObject],
    comp_df: pd.DataFrame,
    margin: float,
    margin_limit: float,
) -> None:
    """Validate all assembled objects of one scene lie within ``margin`` of a scene component."""
    obj_ra = np.array([o.top_core[0] for o in scene_objects], dtype=np.float64)
    obj_dec = np.array([o.top_core[1] for o in scene_objects], dtype=np.float64)
    bad_finite = ~(np.isfinite(obj_ra) & np.isfinite(obj_dec))
    if bool(np.any(bad_finite)):
        i = int(np.flatnonzero(bad_finite)[0])
        o = scene_objects[i]
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={o.local_object_id}) has non-finite "
            f"final coordinates (ra={obj_ra[i]}, dec={obj_dec[i]}) [deg] and cannot be assigned to a region."
        )
    bad_dec = (obj_dec < -90.0) | (obj_dec > 90.0)
    if bool(np.any(bad_dec)):
        i = int(np.flatnonzero(bad_dec)[0])
        o = scene_objects[i]
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={o.local_object_id}) has out-of-range "
            f"declination dec={obj_dec[i]} deg (expected [-90, 90])."
        )
    if len(comp_df) == 0:
        o = scene_objects[0]
        raise RegionBorderError(
            f"Object (scene_id={scene_id}, local_object_id={o.local_object_id}) at "
            f"(ra={obj_ra[0]}, dec={obj_dec[0]}) belongs to a scene with zero components "
            f"(cannot satisfy margin={margin} arcsec)."
        )

    comp_ra_c, comp_dec_c = canonicalize_sky_coords(
        comp_df["ra"].to_numpy(dtype=np.float64),
        comp_df["dec"].to_numpy(dtype=np.float64),
    )
    obj_ra_c, obj_dec_c = canonicalize_sky_coords(obj_ra, obj_dec)
    if margin == 0.0:
        # At zero margin, require exact canonicalized coordinate-pair equality against at least
        # one scene component so 1-ULP shifts across a HEALPix edge never round to d_min == 0.0.
        comp_pairs = set(zip(comp_ra_c.tolist(), comp_dec_c.tolist(), strict=True))
        for i, (ra_v, dec_v) in enumerate(zip(obj_ra_c.tolist(), obj_dec_c.tolist(), strict=True)):
            if (ra_v, dec_v) not in comp_pairs:
                o = scene_objects[i]
                d_min = float(np.min(angular_separation_arcsec(ra_v, dec_v, comp_ra_c, comp_dec_c)))
                raise RegionBorderError(
                    f"Object (scene_id={scene_id}, local_object_id={o.local_object_id}) at "
                    f"(ra={obj_ra[i]:.17g}, dec={obj_dec[i]:.17g}) does not match any scene component "
                    f"under margin=0.0 arcsec (d_min={d_min:.6e} arcsec)."
                )
        return

    comp_xyz = _sky_to_unit_vectors_canon(comp_ra_c, comp_dec_c)
    obj_xyz = _sky_to_unit_vectors_canon(obj_ra_c, obj_dec_c)
    chunk = max(1, 16_384 // comp_xyz.shape[0])
    for start in range(0, obj_xyz.shape[0], chunk):
        seps = angular_separation_arcsec_unit(obj_xyz[start : start + chunk, None, :], comp_xyz[None, :, :])
        d_min_arr = np.min(seps, axis=1)
        bad = np.flatnonzero(d_min_arr > margin_limit)
        if bad.size > 0:
            i = start + int(bad[0])
            o = scene_objects[i]
            raise RegionBorderError(
                f"Object (scene_id={scene_id}, local_object_id={o.local_object_id}) at "
                f"(ra={obj_ra[i]:.6f}, dec={obj_dec[i]:.6f}) lies {float(d_min_arr[int(bad[0])]):.6f} arcsec "
                f"from all scene components, exceeding margin={margin:.6f} arcsec."
            )


def _filter_and_match_truth(
    assembled_objects: list[_AssembledObject],
    obstable: ObsTable,
    *,
    region: tuple[int, int],
    margin_f: float | None,
) -> list[_AssembledObject]:
    """Filter out-of-region objects when ``margin_f`` is set, sort, and match truth lazily."""
    if margin_f is not None and assembled_objects:
        obj_ras = np.array([o.top_core[0] for o in assembled_objects], dtype=np.float64)
        obj_decs = np.array([o.top_core[1] for o in assembled_objects], dtype=np.float64)
        keep_mask = objects_in_region_mask(obj_ras, obj_decs, region)
        assembled_objects = [
            obj for obj, keep in zip(assembled_objects, keep_mask.tolist(), strict=True) if keep
        ]
    assembled_objects.sort(key=lambda item: item.sort_key)
    _match_region_truth(assembled_objects, obstable)
    return assembled_objects


def _match_region_truth(assembled_objects: Sequence[_AssembledObject], obstable: ObsTable) -> None:
    """Lazily build per-scene truth geometry and compute truth slices for surviving objects."""
    visit_meta_cache: dict[int, tuple[float, float, float, float]] = {}
    scene_truth_cache: dict[
        int,
        tuple[
            dict[int, int],
            dict[int, Any],
            int,
            NDArray[np.float64] | None,
            NDArray[np.float64] | None,
        ],
    ] = {}
    for obj in assembled_objects:
        if obj.lc.obs_idx.size == 0:
            continue
        ctx = obj.ctx
        if (cached := scene_truth_cache.get(id(ctx))) is None:
            comp_pos = (
                {int(t): i for i, t in enumerate(ctx.comp_df["truth_id"].to_numpy(dtype=np.int64).tolist())}
                if len(ctx.comp_df) > 0
                else {}
            )
            obs_by_visit, reachable = _build_scene_obs_by_visit(ctx.obs_df, comp_pos) if comp_pos else ({}, 0)
            det_cs_arr: NDArray[np.float64] | None = None
            for_cs_arr: NDArray[np.float64] | None = None
            if reachable > 0:
                _populate_visit_meta_cache(list(obs_by_visit), visit_meta_cache, obstable)
                if ctx.det is not None and (det_ser := ctx.det.stage_cols.get("cutout_size")) is not None:
                    det_cs_arr = det_ser.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                if (
                    ctx.forced is not None
                    and (for_ser := ctx.forced.stage_cols.get("cutout_size")) is not None
                ):
                    for_cs_arr = for_ser.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            cached = (comp_pos, obs_by_visit, reachable, det_cs_arr, for_cs_arr)
            scene_truth_cache[id(ctx)] = cached
        comp_pos, obs_by_visit, reachable, det_cs_arr, for_cs_arr = cached
        obj.truth_slice = _compute_truth_slice(
            ctx, obj.lc, comp_pos, obs_by_visit, reachable, visit_meta_cache, det_cs_arr, for_cs_arr
        )


def _assemble_one_object(
    ctx: _SceneAssemblyCtx,
    local_object_id: int | None,
    local_key_tie: int,
    det_indices: list[int],
    forced_indices: list[int],
    raw_core: tuple[float, float, float, float, int | None, float, float],
    top_stage: list[Any],
    nested_slices: dict[str, tuple[pd.DataFrame, NDArray[np.int64]]],
) -> _AssembledObject:
    """Assemble one explicit or promoted-detection object record."""
    obj_ra, obj_dec, ra_err, dec_err, raw_n_det, raw_first_mjd, raw_last_mjd = raw_core
    lc, detected_by_obs = _build_object_lightcurve_rows(
        ctx,
        local_object_id=local_object_id,
        det_indices=det_indices,
        forced_indices=forced_indices,
        obj_ra=obj_ra,
        obj_dec=obj_dec,
    )
    nan = float("nan")
    has_d = lc.det_idx >= 0
    det_mjds = lc.mjd[has_d]
    n_det = int(det_mjds.size) if raw_n_det is None else raw_n_det
    first_mjd = (
        raw_first_mjd if math.isfinite(raw_first_mjd) else (float(det_mjds.min()) if det_mjds.size else nan)
    )
    last_mjd = (
        raw_last_mjd if math.isfinite(raw_last_mjd) else (float(det_mjds.max()) if det_mjds.size else nan)
    )
    if det_mjds.size > 0:
        k0 = int(np.flatnonzero(has_d)[0])
        f_mjd, f_obs, d_i = float(lc.mjd[k0]), int(lc.obs_idx[k0]), int(lc.det_idx[k0])
        f_ra, f_dec = float(lc.obj_ra[k0]), float(lc.obj_dec[k0])
        if (
            ctx.det is not None
            and (d_ra := ctx.det.floats["ra"]) is not None
            and (d_dec := ctx.det.floats["dec"]) is not None
        ):
            dr, dd = float(d_ra[d_i]), float(d_dec[d_i])
            if math.isfinite(dr) and math.isfinite(dd):
                f_ra, f_dec = dr, dd
    elif lc.obs_idx.size > 0:
        f_mjd, f_obs = float(lc.mjd[0]), int(lc.obs_idx[0])
        f_ra, f_dec = float(lc.obj_ra[0]), float(lc.obj_dec[0])
    else:
        f_mjd = first_mjd if math.isfinite(first_mjd) else float("inf")
        f_obs, f_ra, f_dec = -1, obj_ra, obj_dec

    sort_key = (
        f_mjd,
        f_obs,
        f_ra if math.isfinite(f_ra) else float("inf"),
        f_dec if math.isfinite(f_dec) else float("inf"),
        obj_ra if math.isfinite(obj_ra) else float("inf"),
        obj_dec if math.isfinite(obj_dec) else float("inf"),
        ctx.scene_min_tid,
        local_key_tie,
    )
    return _AssembledObject(
        ctx=ctx,
        local_object_id=local_object_id,
        sort_key=sort_key,
        top_core=(obj_ra, obj_dec, ra_err, dec_err, n_det, first_mjd, last_mjd),
        top_stage=top_stage,
        lc=lc,
        truth_slice=None,
        nested_slices=nested_slices,
        detected_by_obs=detected_by_obs,
        history_det_indices=det_indices,
    )


def _index_scene_nested_rows(
    scene_res: SceneExecutionResult, nested_stage_cols: Sequence[ColumnSpec]
) -> dict[str, tuple[pd.DataFrame, dict[int, NDArray[np.int64]]]]:
    """Combine and index stage-added nested row chunks by ``local_object_id`` for one scene."""
    nested_by_table: dict[str, tuple[pd.DataFrame, dict[int, NDArray[np.int64]]]] = {}
    for tbl_spec in nested_stage_cols:
        chunks = scene_res.nested_rows.get(tbl_spec.name, [])
        if not chunks:
            continue
        combined = (
            chunks[0].reset_index(drop=True) if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
        )
        n_oids = series_to_int64(combined["local_object_id"], name=f"{tbl_spec.name}.local_object_id")
        nested_by_table[tbl_spec.name] = (combined, _group_int64_indices(n_oids))
    return nested_by_table


def _group_detection_rows(hist_det: pd.DataFrame) -> tuple[dict[int, list[int]], list[int]]:
    """Group associated detection row positions by ``local_object_id`` and return unassociated indices."""
    det_by_oid: dict[int, list[int]] = {}
    if len(hist_det) == 0:
        return det_by_oid, []
    det_oid_arr = hist_det["local_object_id"].array
    na_mask = np.asarray(det_oid_arr.isna(), dtype=np.bool_)
    if not bool(na_mask.any()):
        oids_np = det_oid_arr.to_numpy(dtype=np.int64, copy=False)
        if oids_np.size > 0 and bool(np.all(oids_np == oids_np[0])):
            det_by_oid[int(oids_np[0])] = list(range(oids_np.size))
        else:
            for r_pos, oid in enumerate(oids_np.tolist()):
                det_by_oid.setdefault(oid, []).append(r_pos)
        return det_by_oid, []
    unassociated = np.flatnonzero(na_mask).tolist()
    assoc_rows = np.flatnonzero(~na_mask)
    if assoc_rows.size > 0:
        for r_pos, oid in zip(
            assoc_rows.tolist(),
            det_oid_arr[assoc_rows].to_numpy(dtype=np.int64, copy=False).tolist(),
            strict=True,
        ):
            det_by_oid.setdefault(oid, []).append(r_pos)
    return det_by_oid, unassociated


def _assemble_explicit_objects(
    ctx: _SceneAssemblyCtx,
    raw_objects: pd.DataFrame,
    obj_stage_cols: Sequence[ColumnSpec],
    det_by_oid: dict[int, list[int]],
    forced_by_oid: dict[int, list[int]],
    nested_by_table: dict[str, tuple[pd.DataFrame, dict[int, NDArray[np.int64]]]],
) -> tuple[list[_AssembledObject], set[int]]:
    """Assemble explicit ``objects`` rows for one scene and return ``(records, known_oids)``."""
    obj_df = raw_objects if has_default_range_index(raw_objects.index) else raw_objects.reset_index(drop=True)
    obj_oids = series_to_int64(obj_df["local_object_id"], name="objects.local_object_id")
    obj_cols = set(obj_df.columns)
    obj_ndet_np: NDArray[np.int64] | None = None
    obj_ndet_ser: pd.Series | None = None
    if "n_detections" in obj_cols:
        nd_col = obj_df["n_detections"]
        if nd_col.dtype == np.int64:
            obj_ndet_np = nd_col.to_numpy(copy=False)
        else:
            obj_ndet_ser = _validate_nullable_int64_series(nd_col, name="objects.n_detections")
    fmap = _extract_float64_columns(
        obj_df, ("ra", "dec", "ra_err", "dec_err", "first_mjd", "last_mjd"), table_name="objects"
    )
    fcols = [fmap.get(c) for c in ("ra", "dec", "ra_err", "dec_err", "first_mjd", "last_mjd")]
    stage_sers = [obj_df[c.name] if c.name in obj_cols else None for c in obj_stage_cols]
    nan = float("nan")
    known_oids: set[int] = set()
    records: list[_AssembledObject] = []
    for i, oid in enumerate(obj_oids.tolist()):
        if oid in known_oids:
            raise ValueError(f"Duplicate local_object_id={oid} in scene {ctx.scene_id} objects.")
        known_oids.add(oid)
        raw_nd = (
            int(obj_ndet_np[i])
            if obj_ndet_np is not None
            else (
                None if obj_ndet_ser is None or pd.isna(obj_ndet_ser.iloc[i]) else int(obj_ndet_ser.iloc[i])
            )
        )
        ra_v, dec_v, rae_v, dece_v, fmjd_v, lmjd_v = (float(a[i]) if a is not None else nan for a in fcols)
        raw_core = (ra_v, dec_v, rae_v, dece_v, raw_nd, fmjd_v, lmjd_v)
        nested = {tn: (cdf, gmap[oid]) for tn, (cdf, gmap) in nested_by_table.items() if oid in gmap}
        stage_row = [s.iloc[i] if s is not None else None for s in stage_sers]
        records.append(
            _assemble_one_object(
                ctx,
                oid,
                oid,
                det_by_oid.get(oid, []),
                forced_by_oid.get(oid, []),
                raw_core,
                stage_row,
                nested,
            )
        )
    return records, known_oids


def _assemble_scene_objects(
    scene_res: SceneExecutionResult,
    *,
    obj_stage_cols: Sequence[ColumnSpec],
    nested_stage_cols: Sequence[ColumnSpec],
    det_stage_names: Sequence[str],
    forced_stage_names: Sequence[str],
    stamp_size: int,
) -> list[_AssembledObject]:
    """Assemble all explicit and promoted objects for one ``SceneExecutionResult``."""
    hist_det = _apply_detection_links(
        scene_res.history._detections_view(), scene_res.objects, scene_res.detection_links
    )
    hist_forced = scene_res.history._forced_view()
    det_arrs = _extract_scene_arrays(
        hist_det, _DETECTION_FLOAT_COLUMNS, det_stage_names, table_name="detections"
    )
    det_by_oid, unassociated_det_idx = _group_detection_rows(hist_det)
    forced_arrs = _extract_scene_arrays(
        hist_forced, ("forced_flux", "forced_fluxerr"), forced_stage_names, table_name="forced"
    )
    forced_by_oid: dict[int, list[int]] = {}
    if len(hist_forced) > 0:
        if "local_object_id" not in hist_forced.columns:
            raise ValueError("Forced measurement row is missing 'local_object_id'.")
        for f_pos, oid in enumerate(
            series_to_int64(hist_forced["local_object_id"], name="forced.local_object_id").tolist()
        ):
            forced_by_oid.setdefault(oid, []).append(f_pos)

    comp_df = scene_res.components.components
    has_objs = scene_res.objects is not None and len(scene_res.objects) > 0
    ctx = _SceneAssemblyCtx(
        scene_id=scene_res.scene_id,
        det=det_arrs,
        forced=forced_arrs,
        comp_df=comp_df,
        obs_df=scene_res.components.observations,
        scene_min_tid=int(comp_df["truth_id"].min())
        if ((has_objs or unassociated_det_idx) and len(comp_df) > 0)
        else -1,
        stamp_size=stamp_size,
        has_det_cutout_size="cutout_size" in det_stage_names,
    )
    nested_by_table = _index_scene_nested_rows(scene_res, nested_stage_cols)
    if has_objs:
        assert scene_res.objects is not None
        scene_objects, known_oids = _assemble_explicit_objects(
            ctx, scene_res.objects, obj_stage_cols, det_by_oid, forced_by_oid, nested_by_table
        )
    else:
        scene_objects, known_oids = [], set()

    for label, table_map in (("Forced", forced_by_oid), ("Detection", det_by_oid)):
        if unknown := sorted(set(table_map) - known_oids):
            raise ValueError(
                f"{label} rows in scene {scene_res.scene_id} reference unknown "
                f"local_object_id values: {unknown}."
            )

    if unassociated_det_idx and det_arrs is not None:
        nan = float("nan")
        d_cols = [det_arrs.floats[c] for c in ("ra", "dec", "ra_err", "dec_err")]
        none_stage = [None] * len(obj_stage_cols)
        for promo_ord, h_idx in enumerate(unassociated_det_idx):
            mjd_v = float(det_arrs.mjd[h_idx])
            ra_v, dec_v, rae_v, dece_v = (float(a[h_idx]) if a is not None else nan for a in d_cols)
            raw_core = (ra_v, dec_v, rae_v, dece_v, 1, mjd_v, mjd_v)
            scene_objects.append(
                _assemble_one_object(ctx, None, -(promo_ord + 1), [h_idx], [], raw_core, none_stage, {})
            )
    return scene_objects


def _resolve_region_payloads(
    assembled_objects: Sequence[_AssembledObject],
    object_ids: Sequence[int],
    scene_payload_records: Sequence[tuple[int, list[_PendingPayload]]],
    *,
    n_stages: int,
) -> list[list[ResolvedPayload]]:
    """Filter and deterministically sort surviving deferred stage payloads for one region."""
    if not any(p for _, p in scene_payload_records):
        return [[] for _ in range(n_stages)]
    scene_oid_to_final: dict[tuple[int, int], tuple[int, dict[int, bool]]] = {}
    scene_hdet_to_final: dict[tuple[int, int], int] = {}
    for obj, final_oid in zip(assembled_objects, object_ids, strict=True):
        if obj.local_object_id is not None:
            scene_oid_to_final[(obj.ctx.scene_id, obj.local_object_id)] = (final_oid, obj.detected_by_obs)
        for h_idx in obj.history_det_indices:
            scene_hdet_to_final[(obj.ctx.scene_id, h_idx)] = final_oid

    payload_buckets: list[list[tuple[tuple[int, int, int], ResolvedPayload]]] = [[] for _ in range(n_stages)]
    for scene_id, pending_list in scene_payload_records:
        for pending in pending_list:
            ref = pending.row_ref
            final_oid_opt: int | None = None
            if isinstance(ref, DetectionRowRef):
                if pending.resolved_history_det_idx is not None:
                    final_oid_opt = scene_hdet_to_final.get((scene_id, pending.resolved_history_det_idx))
            elif isinstance(ref, ObjectRowRef):
                oid_entry = scene_oid_to_final.get((scene_id, ref.local_object_id))
                if oid_entry is not None:
                    cand_oid, det_by_obs = oid_entry
                    if ref.obs_idx is None or (
                        ref.obs_idx in det_by_obs and not (ref.skip_if_detected and det_by_obs[ref.obs_idx])
                    ):
                        final_oid_opt = cand_oid
            if final_oid_opt is None:
                continue
            sort_t = (final_oid_opt, -1 if ref.obs_idx is None else ref.obs_idx, pending.registration_seq)
            payload_buckets[pending.stage_index].append(
                (sort_t, ResolvedPayload(pending.stage_key, final_oid_opt, ref.obs_idx, pending.payload))
            )
    return [[rp for _, rp in sorted(b, key=lambda pair: pair[0])] for b in payload_buckets]


def _gather_core_float_array(
    nonempty_spans: Sequence[tuple[_AssembledObject, int, int]],
    total_lc: int,
    col: str,
    *,
    from_forced: bool,
) -> pa.Array:
    """Gather one core float lightcurve column into a PyArrow ``float64`` array."""
    out = np.full(total_lc, np.nan, dtype=np.float64)
    for obj, start, end in nonempty_spans:
        table = obj.ctx.forced if from_forced else obj.ctx.det
        src = table.floats[col] if table is not None else None
        if src is None:
            continue
        idx = obj.lc.forced_idx if from_forced else obj.lc.det_idx
        has_i = idx >= 0
        if bool(has_i.all()):
            out[start:end] = src[idx]
        elif bool(has_i.any()):
            out[start:end] = np.where(has_i, src[np.maximum(idx, 0)], np.nan)
    return pa.array(out, type=pa.float64(), from_pandas=True)


def _is_fast_gather_dtype(src_dt: Any) -> bool:
    """Return True if ``src_dt`` supports zero-loop homogeneous lightcurve gathering."""
    if isinstance(src_dt, np.dtype):
        return src_dt.kind in ("f", "i", "u", "b") and src_dt.byteorder in ("=", "|")
    if isinstance(src_dt, pd.ArrowDtype):
        return not pa.types.is_null(src_dt.pyarrow_dtype)
    return isinstance(src_dt, pd.StringDtype) or src_dt in _PANDAS_NULLABLE_DTYPES


def _missing_typed_series(n: int, dtype: Any) -> pd.Series:
    """Create an all-missing pandas Series of length ``n`` with exact dtype ``dtype``."""
    if isinstance(dtype, pd.ArrowDtype):
        return pd.Series(pa.nulls(n, type=dtype.pyarrow_dtype), dtype=dtype)
    if isinstance(dtype, np.dtype) and dtype.kind == "f":
        return pd.Series(np.full(n, np.nan, dtype=dtype), dtype=dtype)
    return pd.Series(pd.array([pd.NA] * n, dtype=dtype))


def _gather_stage_lc_column_scalar(
    nonempty_spans: Sequence[tuple[_AssembledObject, int, int]],
    col_name: str,
    col_dtype: Any,
    has_det: bool,
    has_forced: bool,
    flat_lc_idx: pd.RangeIndex,
) -> pa.Array:
    """Fallback per-row scalar gather for heterogeneous/object stage lightcurve columns."""
    vals: list[Any] = []
    for obj, _, _ in nonempty_spans:
        lc = obj.lc
        det_ser = obj.ctx.det.stage_cols.get(col_name) if (has_det and obj.ctx.det is not None) else None
        for_ser = (
            obj.ctx.forced.stage_cols.get(col_name) if (has_forced and obj.ctx.forced is not None) else None
        )
        for d_i, f_i in zip(lc.det_idx.tolist(), lc.forced_idx.tolist(), strict=True):
            if d_i >= 0 and has_det:
                vals.append(det_ser.iloc[d_i] if det_ser is not None else None)
            elif f_i >= 0 and has_forced:
                vals.append(for_ser.iloc[f_i] if for_ser is not None else None)
            else:
                vals.append(None)
    return _series_to_pa_array(coerce_column_to_dtype(vals, col_dtype, index=flat_lc_idx), col_dtype)


def _lc_col_sources(
    obj: _AssembledObject, col_name: str, has_det: bool, has_forced: bool
) -> list[tuple[pd.Series, NDArray[np.int64], NDArray[np.bool_]]]:
    """Return active ``(series, row_indices, lc_mask)`` sources for one object with ``det`` precedence."""
    lc = obj.lc
    use_det, use_for = _det_forced_row_masks(lc, has_det, has_forced)
    out: list[tuple[pd.Series, NDArray[np.int64], NDArray[np.bool_]]] = []
    for tbl, idx_arr, mask in ((obj.ctx.det, lc.det_idx, use_det), (obj.ctx.forced, lc.forced_idx, use_for)):
        if (
            tbl is not None
            and mask is not None
            and (ser := tbl.stage_cols.get(col_name)) is not None
            and bool(mask.any())
        ):
            out.append((ser, idx_arr, mask))
    return out


def _gather_stage_lc_column_homogeneous(
    nonempty_spans: Sequence[tuple[_AssembledObject, int, int]],
    per_obj: Sequence[list[tuple[pd.Series, NDArray[np.int64], NDArray[np.bool_]]]],
    *,
    col_dtype: Any,
    src_dt: Any,
    total_lc: int,
    any_missing: bool,
    flat_lc_idx: pd.RangeIndex,
) -> pa.Array:
    """Vectorized gather for homogeneous whitelisted stage lightcurve columns."""
    if isinstance(src_dt, np.dtype) and src_dt.kind == "f":
        out = np.full(total_lc, np.nan, dtype=src_dt)
        for (_, start, end), srcs in zip(nonempty_spans, per_obj, strict=True):
            for ser, idx_arr, mask in srcs:
                arr = ser.to_numpy(copy=False)
                if bool(mask.all()):
                    out[start:end] = arr[idx_arr]
                else:
                    out[start:end][mask] = arr[idx_arr[mask]]
        return _series_to_pa_array(
            coerce_column_to_dtype(
                pd.Series(out, dtype=src_dt, index=flat_lc_idx), col_dtype, index=flat_lc_idx
            ),
            col_dtype,
        )

    work_dt = (
        (pd.BooleanDtype() if src_dt == np.dtype(np.bool_) else _NUMPY_INT_TO_NULLABLE[src_dt])
        if (any_missing and isinstance(src_dt, np.dtype))
        else src_dt
    )
    is_np_work = isinstance(work_dt, np.dtype)
    parts: list[pd.Series] = []
    for (_, start, end), srcs in zip(nonempty_spans, per_obj, strict=True):
        n = end - start
        if not srcs:
            parts.append(_missing_typed_series(n, work_dt))
        elif len(srcs) == 1 and bool(srcs[0][2].all()):
            ser, idx_arr, _ = srcs[0]
            parts.append(
                ser.iloc[idx_arr]
                if ser.dtype == work_dt
                else pd.Series(pd.array(ser.to_numpy(copy=False)[idx_arr], dtype=work_dt))
            )
        else:
            part = (
                pd.Series(np.empty(n, dtype=work_dt), dtype=work_dt)
                if is_np_work
                else _missing_typed_series(n, work_dt)
            )
            for ser, idx_arr, mask in srcs:
                sub = (
                    ser.iloc[idx_arr[mask]]
                    if ser.dtype == work_dt
                    else pd.Series(pd.array(ser.to_numpy(copy=False)[idx_arr[mask]], dtype=work_dt))
                )
                part.iloc[mask] = sub.to_numpy(copy=False) if is_np_work else sub.array
            parts.append(part)

    combined = parts[0].reset_index(drop=True) if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    return _series_to_pa_array(coerce_column_to_dtype(combined, col_dtype, index=flat_lc_idx), col_dtype)


def _gather_stage_lc_column(
    nonempty_spans: Sequence[tuple[_AssembledObject, int, int]],
    total_lc: int,
    col_name: str,
    col_dtype: Any,
    has_det: bool,
    has_forced: bool,
    flat_lc_idx: pd.RangeIndex,
) -> pa.Array:
    """Gather one stage lightcurve column with ``det``-wins precedence and exact Arrow parity."""
    per_obj = [_lc_col_sources(obj, col_name, has_det, has_forced) for obj, _, _ in nonempty_spans]
    dtypes_seen = {ser.dtype for srcs in per_obj for ser, _, _ in srcs}
    if not dtypes_seen:
        if _is_fast_gather_dtype(col_dtype) and not (
            isinstance(col_dtype, np.dtype) and col_dtype.kind in ("i", "u", "b")
        ):
            return _series_to_pa_array(_missing_typed_series(total_lc, col_dtype), col_dtype)
        return _series_to_pa_array(
            coerce_column_to_dtype([None] * total_lc, col_dtype, index=flat_lc_idx), col_dtype
        )
    if len(dtypes_seen) == 1 and _is_fast_gather_dtype(src_dt := next(iter(dtypes_seen))):
        any_missing = any(
            sum(int(m.sum()) for _, _, m in srcs) < (end - start)
            for (_, start, end), srcs in zip(nonempty_spans, per_obj, strict=True)
        )
        return _gather_stage_lc_column_homogeneous(
            nonempty_spans,
            per_obj,
            col_dtype=col_dtype,
            src_dt=src_dt,
            total_lc=total_lc,
            any_missing=any_missing,
            flat_lc_idx=flat_lc_idx,
        )
    return _gather_stage_lc_column_scalar(
        nonempty_spans, col_name, col_dtype, has_det, has_forced, flat_lc_idx
    )


def _build_lightcurve_nested_series(
    assembled_objects: Sequence[_AssembledObject],
    lc_stage_cols: Sequence[tuple[str, Any, bool, bool]],
    *,
    top_index: pd.RangeIndex,
) -> NestedSeries:
    """Build the canonical nested ``lightcurve`` ``NestedSeries`` via vectorized gathers."""
    n_obj = len(assembled_objects)
    lc_offsets = np.zeros(n_obj + 1, dtype=np.int64)
    if n_obj > 0:
        np.cumsum([o.lc.obs_idx.size for o in assembled_objects], out=lc_offsets[1:])
    total_lc = int(lc_offsets[-1])
    lc_names = [*LIGHTCURVE_CORE_COLUMNS, *(n for n, _, _, _ in lc_stage_cols)]

    if total_lc == 0:
        ef = pa.array([], type=pa.float64())
        lc_arrays: list[pa.Array] = [
            ef,
            pa.array([], type=pa.string()),
            pa.array([], type=pa.int64()),
            pa.array([], type=pa.bool_()),
            *(ef for _ in range(len(LIGHTCURVE_CORE_COLUMNS) - 4)),
            *(_to_pa_array(coerce_column_to_dtype([], dt)) for _, dt, _, _ in lc_stage_cols),
        ]
        return _make_nested_series(lc_offsets, lc_arrays, lc_names, index=top_index, name="lightcurve")

    nonempty_spans = [
        (o, int(lc_offsets[i]), int(lc_offsets[i + 1]))
        for i, o in enumerate(assembled_objects)
        if lc_offsets[i] < lc_offsets[i + 1]
    ]
    nonempty_objs = [o for o, _, _ in nonempty_spans]
    filt_parts: list[NDArray[Any]] = []
    for obj in nonempty_objs:
        has_d = obj.lc.det_idx >= 0
        if bool(has_d.all()) and obj.ctx.det is not None:
            filt_parts.append(obj.ctx.det.filt[obj.lc.det_idx])
        elif not bool(has_d.any()) and obj.ctx.forced is not None:
            filt_parts.append(obj.ctx.forced.filt[obj.lc.forced_idx])
        else:
            assert obj.ctx.det is not None and obj.ctx.forced is not None
            filt_parts.append(
                np.where(
                    has_d,
                    obj.ctx.det.filt[np.maximum(obj.lc.det_idx, 0)],
                    obj.ctx.forced.filt[np.maximum(obj.lc.forced_idx, 0)],
                )
            )

    flat_lc_idx = pd.RangeIndex(total_lc)
    lc_arrays = [
        pa.array(np.concatenate([o.lc.mjd for o in nonempty_objs]), type=pa.float64(), from_pandas=True),
        pa.array(np.concatenate(filt_parts), type=pa.string()),
        pa.array(np.concatenate([o.lc.obs_idx for o in nonempty_objs]), type=pa.int64()),
        pa.array(np.concatenate([o.lc.det_idx >= 0 for o in nonempty_objs]), type=pa.bool_()),
        pa.array(np.concatenate([o.lc.obj_ra for o in nonempty_objs]), type=pa.float64(), from_pandas=True),
        pa.array(np.concatenate([o.lc.obj_dec for o in nonempty_objs]), type=pa.float64(), from_pandas=True),
        _gather_core_float_array(nonempty_spans, total_lc, "forced_flux", from_forced=True),
        _gather_core_float_array(nonempty_spans, total_lc, "forced_fluxerr", from_forced=True),
        *(
            _gather_core_float_array(nonempty_spans, total_lc, col, from_forced=False)
            for col in _DETECTION_FLOAT_COLUMNS
        ),
        *(
            _gather_stage_lc_column(
                nonempty_spans, total_lc, col_name, col_dtype, has_det, has_forced, flat_lc_idx
            )
            for col_name, col_dtype, has_det, has_forced in lc_stage_cols
        ),
    ]
    return _make_nested_series(lc_offsets, lc_arrays, lc_names, index=top_index, name="lightcurve")


def _concat_object_slices(
    slices: Sequence[tuple[pd.DataFrame, NDArray[np.int64]] | None],
) -> tuple[NDArray[np.int64], pd.DataFrame | None]:
    """Build Arrow list offsets and concatenate sliced per-object DataFrames once."""
    offsets = np.zeros(len(slices) + 1, dtype=np.int64)
    pieces: list[pd.DataFrame] = []
    for i, sl in enumerate(slices):
        if sl is not None:
            df, pos = sl
            pieces.append(df.iloc[pos])
            offsets[i + 1] = offsets[i] + pos.size
        else:
            offsets[i + 1] = offsets[i]
    if not pieces:
        return offsets, None
    return offsets, (pieces[0] if len(pieces) == 1 else pd.concat(pieces, ignore_index=True))


def _build_truth_and_stage_nested(
    nf: NestedFrame,
    assembled_objects: Sequence[_AssembledObject],
    nested_stage_cols: Sequence[ColumnSpec],
    *,
    top_index: pd.RangeIndex,
) -> None:
    """Attach the nested ``truth`` table and all stage-declared nested tables onto ``nf``."""
    truth_offsets, flat_truth = _concat_object_slices([o.truth_slice for o in assembled_objects])
    truth_spec = (
        ("truth_id", pa.int64()),
        ("class_label", pa.string()),
        ("part", pa.int64()),
        ("row", pa.int64()),
        ("group_id", pa.string()),
    )
    truth_arrays = [
        pa.array([], type=pt)
        if flat_truth is None
        else pa.array(
            flat_truth[c].to_numpy(dtype=np.int64)
            if pa.types.is_integer(pt)
            else flat_truth[c].astype(str).tolist(),
            type=pt,
        )
        for c, pt in truth_spec
    ]
    nf["truth"] = _make_nested_series(
        truth_offsets, truth_arrays, list(TRUTH_CORE_COLUMNS), index=top_index, name="truth"
    )

    for tbl_spec in nested_stage_cols:
        tname = tbl_spec.name
        tbl_offsets, flat_tbl = _concat_object_slices([o.nested_slices.get(tname) for o in assembled_objects])
        subcols = tbl_spec.subcolumns or ()
        tbl_arrays = [
            _series_to_pa_array(
                coerce_column_to_dtype([], sub_dt)
                if flat_tbl is None
                else (
                    flat_tbl[sn]
                    if flat_tbl[sn].dtype == sub_dt
                    else coerce_column_to_dtype(flat_tbl[sn], sub_dt)
                ),
                sub_dt,
            )
            for sn, sub_dt in subcols
        ]
        nf[tname] = _make_nested_series(
            tbl_offsets, tbl_arrays, [sn for sn, _ in subcols], index=top_index, name=tname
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
        Survey observation table supplying visit pointings, ``pixel_scale``, and ``rotation``.
    stamp_size : int
        Square cutout width in pixels [px]. Also sets the minimum ``truth`` containment
        width (rows with a larger ``cutout_size`` expand to that width).
    region : tuple of (int, int)
        ``(healpix_order, healpix_pixel)`` identifier used to encode ``object_id`` and
        filter surviving objects when ``margin`` is provided.
    n_stages : int
        Total number of stages in ``PipelineEmulator.stages``.
    margin : float, optional
        Sky border margin in arcseconds [arcsec]. When provided, validates every assembled
        object lies within ``margin`` of its scene (with ``margin * (1 + 1e-9) + 1e-9``
        arcsec floating-point rounding tolerance for ``margin > 0``, or exact canonicalized
        coordinate-pair equality at ``margin == 0.0``, raising
        :class:`~emulynx.RegionBorderError` otherwise) and retains only objects landing
        inside ``region`` and their payloads.

    Returns
    -------
    frame : NestedFrame
        Canonical output ``NestedFrame`` sorted by ascending ``object_id``, preserving
        exact schema across empty and non-empty regions.
    payloads_by_stage : list of list of ResolvedPayload
        Surviving deferred payloads bucketed by ``stage_index`` in ``0..n_stages-1``,
        sorted deterministically by ``(object_id, obs_idx, registration_seq)``.
    """
    s_size = require_int(stamp_size, name="stamp_size", min_val=1, exc_type=ValueError)
    region_order, region_pixel = region
    margin_f = require_float(margin, name="margin", min_val=0.0) if margin is not None else None
    margin_limit = 0.0 if (margin_f is None or margin_f == 0.0) else margin_f * (1.0 + 1e-9) + 1e-9
    obj_stage_cols = [c for c in declared_columns if c.row_kind == "object"]
    nested_stage_cols = [c for c in declared_columns if c.row_kind == "nested"]

    lc_col_meta: dict[str, list[Any]] = {}
    for col in declared_columns:
        if col.row_kind in ("detection", "forced"):
            entry = lc_col_meta.setdefault(col.name, [col.dtype, False, False])
            entry[1 if col.row_kind == "detection" else 2] = True
    lc_stage_cols = [(n, m[0], bool(m[1]), bool(m[2])) for n, m in lc_col_meta.items()]
    det_stage_names = [n for n, _, has_d, _ in lc_stage_cols if has_d]
    forced_stage_names = [n for n, _, _, has_f in lc_stage_cols if has_f]

    assembled_objects: list[_AssembledObject] = []
    scene_payload_records: list[tuple[int, list[_PendingPayload]]] = []
    for scene_res in scene_results:
        scene_objs = _assemble_scene_objects(
            scene_res,
            obj_stage_cols=obj_stage_cols,
            nested_stage_cols=nested_stage_cols,
            det_stage_names=det_stage_names,
            forced_stage_names=forced_stage_names,
            stamp_size=s_size,
        )
        if margin_f is not None and scene_objs:
            _validate_scene_objects_within_margin(
                scene_res.scene_id, scene_objs, scene_res.components.components, margin_f, margin_limit
            )
        assembled_objects.extend(scene_objs)
        scene_payload_records.append((scene_res.scene_id, list(scene_res.deferred_payloads)))

    assembled_objects = _filter_and_match_truth(assembled_objects, obstable, region=region, margin_f=margin_f)

    n_obj = len(assembled_objects)
    object_ids = [encode_object_id(region_order, region_pixel, rank) for rank in range(n_obj)]
    final_payloads = _resolve_region_payloads(
        assembled_objects, object_ids, scene_payload_records, n_stages=n_stages
    )

    top_index = pd.RangeIndex(n_obj)
    top_data: dict[str, pd.Series] = {
        "object_id": pd.Series(object_ids, dtype=np.int64, index=top_index),
        **{
            col: pd.Series(
                [o.top_core[i] for o in assembled_objects],
                dtype=np.int64 if col == "n_detections" else np.float64,
                index=top_index,
            )
            for i, col in enumerate(
                ("ra", "dec", "ra_err", "dec_err", "n_detections", "first_mjd", "last_mjd")
            )
        },
        **{
            col.name: coerce_column_to_dtype(
                [o.top_stage[ci] for o in assembled_objects], col.dtype, index=top_index
            )
            for ci, col in enumerate(obj_stage_cols)
        },
    }
    nf = NestedFrame(top_data, index=top_index)
    nf["lightcurve"] = _build_lightcurve_nested_series(assembled_objects, lc_stage_cols, top_index=top_index)
    _build_truth_and_stage_nested(nf, assembled_objects, nested_stage_cols, top_index=top_index)
    return nf, final_payloads
