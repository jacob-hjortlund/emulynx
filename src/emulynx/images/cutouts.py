"""Survey-neutral ``Cutouts`` post-association stage and cutout box/codec helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .._validation import (
    is_missing_scalar,
    require_bool,
    require_float,
    require_int,
    require_nonempty_str,
    series_to_int64,
)
from ..stages import ProductSpec, Stage
from ..workspace import (
    ColumnSpec,
    DetectionRowRef,
    ObjectRowRef,
    ResolvedPayload,
    _extract_nonnull_int64,
    _replace_frame_columns,
)
from ._stamp_format import (
    CompactStampPayload,
    compute_stamp_id,
    encode_flux_plane,
    encode_var_plane,
    write_region_stamps_and_psfs,
)
from .psf import render_native_psf_stamp, rotate_psf_kernel

if TYPE_CHECKING:
    from ..workspace import Workspace
    from .grid import ImagePlane

__all__ = ["Cutouts"]

_MAX_INT16_CUTOUT_SIZE: int = 32767
_BASE_READS = ("detections", "psf", "template", "science_image", "warped_template", "difference_image")
_DET_WRITES: tuple[str | ProductSpec, ...] = ("detections",)
_DET_AND_FORCED_WRITES: tuple[str | ProductSpec, ...] = ("detections", "forced")
_FORCED_READS_COLS: tuple[str, ...] = ("local_object_id", "obj_ra", "obj_dec")
_DET_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("stamp_id", "detection", pd.Int64Dtype()),
    ColumnSpec("cutout_size", "detection", pd.Int16Dtype()),
)
_FORCED_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("stamp_id", "forced", pd.Int64Dtype()),
    ColumnSpec("cutout_size", "forced", pd.Int16Dtype()),
)
_EMPTY_STAMP_ID: Any = pd.array([], dtype=pd.Int64Dtype())
_EMPTY_CUTOUT_SIZE: Any = pd.array([], dtype=pd.Int16Dtype())
_PSFProvider = Callable[[], tuple[int, bytes, int, bytes]]


def _resolve_cutout_size(raw_size: Any, *, min_cutout_size: int, max_cutout_size: int) -> int:
    """Clamp a finite cutout width to [min_cutout_size, max_cutout_size] without odd forcing."""
    if is_missing_scalar(raw_size):
        return min_cutout_size
    if isinstance(raw_size, bool | np.bool_) or not isinstance(
        raw_size, int | float | np.integer | np.floating
    ):
        raise TypeError(f"size_col values must be numeric, got {type(raw_size).__name__}.")
    if isinstance(raw_size, float | np.floating):
        fval = float(raw_size)
        if not math.isfinite(fval):
            return min_cutout_size
        size = round(fval)
    else:
        size = int(raw_size)
    return max(min_cutout_size, min(max_cutout_size, size))


def _require_cutout_int(val: Any, name: str) -> int:
    """Validate a square cutout width [pixels] in ``[1, 32767]``."""
    return require_int(val, name=name, min_val=1, max_val=_MAX_INT16_CUTOUT_SIZE)


def _encode_plane_pair(
    plane: ImagePlane, j_sl: slice, i_sl: slice, label: str, qdiv: float | None, compact_var: bool
) -> tuple[bytes, np.float32, bytes, np.float32]:
    """Encode a plane's flux and variance cutout slices as compact little-endian buffers."""
    if plane.variance is None:
        raise ValueError(f"{label} plane requires variance to be set.")
    bg = 0.0 if plane.bg_variance is None else plane.bg_variance
    fb, fs = encode_flux_plane(plane.data[j_sl, i_sl], bg_variance=bg, quantization_divisor=qdiv)
    vb, vs = encode_var_plane(plane.variance[j_sl, i_sl], bg_variance=bg, compact_variance=compact_var)
    return fb, fs, vb, vs


def _cutout_box_origin(x_c: float, y_c: float, w: int, diff_plane: ImagePlane) -> tuple[int, int] | None:
    """Return ``(i_min, j_min)`` if the centered box lies inside ``valid_slices``, else ``None``."""
    if not (math.isfinite(x_c) and math.isfinite(y_c)):
        return None
    half_w = 0.5 * w
    i0, j0 = math.floor(x_c - half_w + 1.0), math.floor(y_c - half_w + 1.0)
    r_sl, c_sl = diff_plane.valid_slices
    if i0 < c_sl.start or i0 + w > c_sl.stop or j0 < r_sl.start or j0 + w > r_sl.stop:
        return None
    return i0, j0


def _extract_compact_cutout(
    sci_plane: ImagePlane,
    tmpl_plane: ImagePlane,
    diff_plane: ImagePlane,
    *,
    x_c: float,
    y_c: float,
    cutout_size: int,
    stamp_id: int,
    obs_idx: int,
    is_detection: bool,
    science_psf_size: int,
    science_psf_bytes: bytes,
    template_psf_size: int,
    template_psf_bytes: bytes,
    quantization_divisor: float | None,
    compact_variance: bool,
) -> CompactStampPayload | None:
    """Slice, validate bounds, and encode a 3-plane cutout into a detached payload, or None."""
    x_cf, y_cf = float(x_c), float(y_c)
    origin = _cutout_box_origin(x_cf, y_cf, cutout_size, diff_plane)
    if origin is None:
        return None
    i_min, j_min = origin
    j_sl, i_sl = slice(j_min, j_min + cutout_size), slice(i_min, i_min + cutout_size)
    q, cv = quantization_divisor, compact_variance
    sci_enc = _encode_plane_pair(sci_plane, j_sl, i_sl, "science_image", q, cv)
    tmpl_enc = _encode_plane_pair(tmpl_plane, j_sl, i_sl, "warped_template", q, cv)
    diff_enc = _encode_plane_pair(diff_plane, j_sl, i_sl, "difference_image", q, cv)
    ra_arr, dec_arr = diff_plane.pixel_to_sky(x_cf, y_cf)
    cd = diff_plane.local_tan_cd(x_cf, y_cf)
    meta = (stamp_id, obs_idx, is_detection, cutout_size)
    enc = (*sci_enc, *tmpl_enc, *diff_enc)
    psfs = (science_psf_size, science_psf_bytes, template_psf_size, template_psf_bytes)
    wcs = (float(ra_arr.item()), float(dec_arr.item()), x_cf - i_min + 1.0, y_cf - j_min + 1.0)
    wcs_cd = (float(cd[0, 0]), float(cd[0, 1]), float(cd[1, 0]), float(cd[1, 1]))
    return CompactStampPayload(*meta, *enc, *psfs, *wcs, *wcs_cd, float(diff_plane.rotation))


def _attach_cutout_columns(
    df: pd.DataFrame,
    sids: NDArray[np.int64] | None = None,
    szs: NDArray[np.int16] | None = None,
    na_mask: NDArray[np.bool_] | None = None,
) -> pd.DataFrame:
    """Attach nullable ``stamp_id`` and ``cutout_size`` columns via one-shot isolated copy."""
    n = len(df)
    if n == 0:
        return _replace_frame_columns(df, {"stamp_id": _EMPTY_STAMP_ID, "cutout_size": _EMPTY_CUTOUT_SIZE})
    if sids is None or szs is None or na_mask is None:
        sids, szs, na_mask = np.zeros(n, np.int64), np.zeros(n, np.int16), np.ones(n, np.bool_)
    cols = {
        "stamp_id": pd.arrays.IntegerArray(sids, na_mask, copy=False),
        "cutout_size": pd.arrays.IntegerArray(szs, na_mask.copy(), copy=False),
    }
    return _replace_frame_columns(df, cols)


def _resolve_detection_centers(
    dets: pd.DataFrame, diff_plane: ImagePlane
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Resolve image-local and global pixel centers, preferring finite ``_centroid_*_g``."""
    n = len(dets)
    x_c, y_c, x_g, y_g = (np.full(n, np.nan, dtype=np.float64) for _ in range(4))
    origin_i, origin_j = diff_plane.origin_i, diff_plane.origin_j
    if "_centroid_x_g" in dets.columns and "_centroid_y_g" in dets.columns:
        cx_g = dets["_centroid_x_g"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        cy_g = dets["_centroid_y_g"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        has_cg = np.isfinite(cx_g) & np.isfinite(cy_g)
        x_g[has_cg], y_g[has_cg] = cx_g[has_cg], cy_g[has_cg]
        x_c[has_cg], y_c[has_cg] = cx_g[has_cg] - origin_i, cy_g[has_cg] - origin_j
        need_sky = ~has_cg
    else:
        need_sky = np.ones(n, dtype=np.bool_)
    if bool(np.any(need_sky)):
        ra = dets["ra"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        dec = dets["dec"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        sky_ok = need_sky & np.isfinite(ra) & np.isfinite(dec) & (dec >= -90.0) & (dec <= 90.0)
        if bool(np.any(sky_ok)):
            px, py = diff_plane.sky_to_pixel(ra[sky_ok], dec[sky_ok])
            x_c[sky_ok], y_c[sky_ok] = px, py
            x_g[sky_ok], y_g[sky_ok] = px + origin_i, py + origin_j
    return x_c, y_c, x_g, y_g


def _unshadowed_forced_rows(dets: pd.DataFrame, forced: pd.DataFrame) -> tuple[list[int], NDArray[np.int64]]:
    """Return positional indices and ``local_object_id`` values for unshadowed forced rows."""
    if len(forced) == 0:
        return [], np.empty(0, dtype=np.int64)
    forced_oids = series_to_int64(forced["local_object_id"], name="forced.local_object_id")
    if len(dets) == 0:
        return list(range(len(forced))), forced_oids
    det_oids, _ = _extract_nonnull_int64(dets["local_object_id"], name="detections.local_object_id")
    det_oid_set = set(det_oids.tolist())
    return [k for k, oid in enumerate(forced_oids.tolist()) if oid not in det_oid_set], forced_oids


class Cutouts(Stage):
    """Post-association stage extracting compact variable-size alert cutouts to Parquet.

    Writes ``stamp_id`` (``pd.Int64Dtype()``) and ``cutout_size`` (``pd.Int16Dtype()``)
    columns on ``detections`` (and optionally on unshadowed ``forced`` rows when
    ``include_forced=True``). Cutouts slice ``science_image``, un-matched
    ``warped_template``, and ``difference_image`` using ``floor(x_c - 0.5 * W + 1.0)``
    centering without odd-parity forcing and require ``output_path`` to be set.

    Parameters
    ----------
    min_cutout_size : int
        Minimum square cutout width [pixels] in ``[1, 32767]``.
    max_cutout_size : int
        Maximum square cutout width [pixels] in ``[min_cutout_size, 32767]``.
    size_col : str or None, default None
        Optional detection column supplying per-row cutout widths [pixels]. When
        ``None``, ``min_cutout_size`` must equal ``max_cutout_size``.
    include_forced : bool, default False
        When ``True``, also emit fixed-size cutouts for unshadowed ``forced`` rows.
    forced_cutout_size : int or None, default None
        Square cutout width [pixels] in ``[1, 32767]`` for opt-in forced rows;
        defaults to ``min_cutout_size`` when ``None``.
    quantization_divisor : float or None, default 16.0
        Divisor setting the ``int16`` flux quantization scale relative to background
        RMS (strictly positive finite). Pass ``None`` for lossless ``float32`` flux.
    compact_variance : bool, default True
        When ``True``, store variance planes as scaled ``float16``; when ``False``,
        store lossless ``float32`` variance.

    Raises
    ------
    TypeError
        If integer bounds, ``include_forced``, or ``compact_variance`` have wrong types.
    ValueError
        If size bounds, ``size_col``, or ``quantization_divisor`` violate their contracts.
    """

    requires_output_path: bool = True
    reads: tuple[str, ...] = _BASE_READS
    writes: tuple[str | ProductSpec, ...] = _DET_WRITES
    reads_columns: Mapping[str, tuple[str, ...]] = {}
    columns: tuple[ColumnSpec, ...] = _DET_COLUMNS

    def __init__(
        self,
        *,
        min_cutout_size: int,
        max_cutout_size: int,
        size_col: str | None = None,
        include_forced: bool = False,
        forced_cutout_size: int | None = None,
        quantization_divisor: float | None = 16.0,
        compact_variance: bool = True,
    ) -> None:
        min_sz = _require_cutout_int(min_cutout_size, "min_cutout_size")
        max_sz = _require_cutout_int(max_cutout_size, "max_cutout_size")
        if min_sz > max_sz:
            raise ValueError(f"min_cutout_size ({min_sz}) must be <= max_cutout_size ({max_sz}).")
        col_name = None if size_col is None else require_nonempty_str(size_col, name="size_col")
        if col_name is None and min_sz != max_sz:
            raise ValueError(
                f"min_cutout_size ({min_sz}) must equal max_cutout_size ({max_sz}) when size_col is None."
            )
        inc_forced = require_bool(include_forced, name="include_forced")
        forced_sz = (
            min_sz
            if forced_cutout_size is None
            else _require_cutout_int(forced_cutout_size, "forced_cutout_size")
        )
        quant_div = (
            None
            if quantization_divisor is None
            else require_float(
                quantization_divisor, name="quantization_divisor", min_val=0.0, strict_min=True
            )
        )
        compact_var = require_bool(compact_variance, name="compact_variance")

        self._min_cutout_size, self._max_cutout_size, self._size_col = min_sz, max_sz, col_name
        self._include_forced, self._forced_cutout_size = inc_forced, forced_sz
        self._quantization_divisor, self._compact_variance = quant_div, compact_var
        self._flux_dtype: str = "float32" if quant_div is None else "int16"
        self._var_dtype: str = "float16" if compact_var else "float32"

        self.reads = (*_BASE_READS, "forced") if inc_forced else _BASE_READS
        self.writes = _DET_AND_FORCED_WRITES if inc_forced else _DET_WRITES
        det_cols = tuple(
            dict.fromkeys(
                ([col_name] if col_name is not None else []) + (["local_object_id"] if inc_forced else [])
            )
        )
        self.reads_columns = {
            **({"detections": det_cols} if det_cols else {}),
            **({"forced": _FORCED_READS_COLS} if inc_forced else {}),
        }
        self.columns = (*_DET_COLUMNS, *_FORCED_COLUMNS) if inc_forced else _DET_COLUMNS

    @property
    def min_cutout_size(self) -> int:
        """Return minimum square cutout width [pixels]."""
        return self._min_cutout_size

    @property
    def max_cutout_size(self) -> int:
        """Return maximum square cutout width [pixels]."""
        return self._max_cutout_size

    @property
    def size_col(self) -> str | None:
        """Return detection column name supplying per-row cutout widths, or ``None``."""
        return self._size_col

    @property
    def include_forced(self) -> bool:
        """Return whether unshadowed ``forced`` rows receive cutouts."""
        return self._include_forced

    @property
    def forced_cutout_size(self) -> int:
        """Return fixed square cutout width [pixels] used for opt-in ``forced`` rows."""
        return self._forced_cutout_size

    @property
    def quantization_divisor(self) -> float | None:
        """Return ``int16`` flux quantization divisor, or ``None`` for ``float32`` flux."""
        return self._quantization_divisor

    @property
    def compact_variance(self) -> bool:
        """Return whether variance planes are stored as scaled ``float16``."""
        return self._compact_variance

    def required_image_cutout_size(self, *, stamp_size: int) -> int:
        """Return minimum square image cutout width [pixels] required by this stage.

        Parameters
        ----------
        stamp_size : int
            Square output stamp width [pixels] configured on ``PipelineEmulator``.

        Returns
        -------
        int
            ``max(max_cutout_size, forced_cutout_size)`` when ``include_forced=True``,
            otherwise ``max_cutout_size``.
        """
        _ = stamp_size
        return (
            max(self._max_cutout_size, self._forced_cutout_size)
            if self._include_forced
            else self._max_cutout_size
        )

    def _emit_cutouts(
        self,
        work: Workspace,
        df: pd.DataFrame,
        planes: tuple[ImagePlane, ImagePlane, ImagePlane],
        obs_idx: int,
        get_psfs: _PSFProvider,
        rows: Iterable[tuple[int, float, float, int]],
        id_ref_fn: Callable[[int], tuple[int, DetectionRowRef | ObjectRowRef]],
        is_detection: bool,
    ) -> pd.DataFrame:
        """Extract and defer interior cutouts for ``rows`` of ``df`` and attach columns."""
        n, diff_plane = len(df), planes[2]
        sids, szs, na_mask = np.zeros(n, np.int64), np.zeros(n, np.int16), np.ones(n, np.bool_)
        for k, xk, yk, w in rows:
            if _cutout_box_origin(xk, yk, w, diff_plane) is None:
                continue
            sid, row_ref = id_ref_fn(k)
            sci_sz, sci_b, tmpl_sz, tmpl_b = get_psfs()
            payload = _extract_compact_cutout(
                *planes,
                x_c=xk,
                y_c=yk,
                cutout_size=w,
                stamp_id=sid,
                obs_idx=obs_idx,
                is_detection=is_detection,
                science_psf_size=sci_sz,
                science_psf_bytes=sci_b,
                template_psf_size=tmpl_sz,
                template_psf_bytes=tmpl_b,
                quantization_divisor=self._quantization_divisor,
                compact_variance=self._compact_variance,
            )
            assert payload is not None
            sids[k], szs[k], na_mask[k] = sid, w, False
            work.defer_payload("stamps", row_ref, payload)
        return _attach_cutout_columns(df, sids, szs, na_mask)

    def _det_specs(
        self, dets: pd.DataFrame, diff_plane: ImagePlane, obs_idx: int
    ) -> tuple[list[tuple[int, float, float, int]], Callable[[int], tuple[int, DetectionRowRef]]]:
        """Build ``(row_idx, x_c, y_c, width)`` tuples and stamp-ID factory for ``dets``."""
        x_c, y_c, x_g, y_g = _resolve_detection_centers(dets, diff_plane)
        has_peaks = "_peak_px_i" in dets.columns and "_peak_px_j" in dets.columns
        peak_i = series_to_int64(dets["_peak_px_i"], name="_peak_px_i") if has_peaks else None
        peak_j = series_to_int64(dets["_peak_px_j"], name="_peak_px_j") if has_peaks else None
        min_sz, max_sz = self._min_cutout_size, self._max_cutout_size
        raw_sz = dets[self._size_col].tolist() if self._size_col is not None else None
        rows = [
            (
                k,
                float(x_c[k]),
                float(y_c[k]),
                min_sz
                if raw_sz is None
                else _resolve_cutout_size(raw_sz[k], min_cutout_size=min_sz, max_cutout_size=max_sz),
            )
            for k in range(len(dets))
        ]

        def _id_ref(k: int) -> tuple[int, DetectionRowRef]:
            pk = (int(peak_i[k]), int(peak_j[k])) if peak_i is not None and peak_j is not None else None
            gxy = None if pk is not None else (float(x_g[k]), float(y_g[k]))
            sid = compute_stamp_id(is_detection=True, obs_idx=obs_idx, peak_px=pk, global_xy=gxy)
            return sid, DetectionRowRef(obs_idx, column="stamp_id", value=sid)

        return rows, _id_ref

    def _forced_specs(
        self,
        forced: pd.DataFrame,
        unshadowed: list[int],
        forced_oids: NDArray[np.int64],
        diff_plane: ImagePlane,
        obs_idx: int,
    ) -> tuple[list[tuple[int, float, float, int]], Callable[[int], tuple[int, ObjectRowRef]]]:
        """Build projected ``(row_idx, x_c, y_c, width)`` tuples and stamp-ID factory for ``forced``."""
        f_ra = forced["obj_ra"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        f_dec = forced["obj_dec"].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        u_idx = np.asarray(unshadowed, dtype=np.intp)
        u_ra, u_dec = f_ra[u_idx], f_dec[u_idx]
        u_valid = np.isfinite(u_ra) & np.isfinite(u_dec) & (u_dec >= -90.0) & (u_dec <= 90.0)
        rows: list[tuple[int, float, float, int]] = []
        if bool(np.any(u_valid)):
            px, py = diff_plane.sky_to_pixel(u_ra[u_valid], u_dec[u_valid])
            rows = [
                (k, float(px[pos]), float(py[pos]), self._forced_cutout_size)
                for pos, k in enumerate(u_idx[u_valid].tolist())
            ]

        def _id_ref(k: int) -> tuple[int, ObjectRowRef]:
            sid = compute_stamp_id(
                is_detection=False, obs_idx=obs_idx, sky_deg=(float(f_ra[k]), float(f_dec[k]))
            )
            return sid, ObjectRowRef(int(forced_oids[k]), obs_idx=obs_idx, skip_if_detected=True)

        return rows, _id_ref

    def run(self, work: Workspace) -> None:
        """Extract and defer compact cutout payloads for surviving visit rows.

        Short-circuits without reading ``psf``, ``template``, or image planes when
        ``detections`` is empty and no unshadowed ``forced`` rows exist. Defers
        science and template PSF rendering until at least one interior cutout box
        survives on the visit, slicing un-matched ``warped_template`` alongside
        ``science_image`` and ``difference_image``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace mediating product reads/writes and deferred
            payloads.
        """
        dets = work["detections"]
        forced = work["forced"] if self._include_forced else None
        unshadowed, forced_oids = (
            _unshadowed_forced_rows(dets, forced) if forced is not None else ([], np.empty(0, dtype=np.int64))
        )
        sci_plane = tmpl_plane = diff_plane = None
        if len(dets) > 0 or unshadowed:
            sci_plane = work["science_image"]
            tmpl_plane = None if sci_plane is None else work["warped_template"]
            diff_plane = None if tmpl_plane is None else work["difference_image"]
        if sci_plane is None or tmpl_plane is None or diff_plane is None:
            work["detections"] = _attach_cutout_columns(dets)
            if forced is not None:
                work["forced"] = _attach_cutout_columns(forced)
            return

        visit = work.visit
        assert visit is not None
        obs_idx = visit.obs_idx
        psf_cache: tuple[int, bytes, int, bytes] | None = None

        def _get_psfs() -> tuple[int, bytes, int, bytes]:
            nonlocal psf_cache
            if psf_cache is None:
                rot = diff_plane.rotation
                sci = render_native_psf_stamp(
                    work["psf"].estimated, obs_idx, diff_plane.pixel_scale, rotation=rot
                )
                tp = work["template"].psf
                tmpl = tp.kernel if tp.is_isotropic else rotate_psf_kernel(tp.kernel, rot)
                s32, t32 = np.ascontiguousarray(sci, "<f4"), np.ascontiguousarray(tmpl, "<f4")
                psf_cache = (s32.shape[0], s32.tobytes(), t32.shape[0], t32.tobytes())
            return psf_cache

        planes = (sci_plane, tmpl_plane, diff_plane)
        if len(dets) == 0:
            work["detections"] = _attach_cutout_columns(dets)
        else:
            d_rows, d_fn = self._det_specs(dets, diff_plane, obs_idx)
            work["detections"] = self._emit_cutouts(
                work, dets, planes, obs_idx, _get_psfs, d_rows, d_fn, True
            )
        if forced is not None:
            if not unshadowed:
                work["forced"] = _attach_cutout_columns(forced)
            else:
                f_rows, f_fn = self._forced_specs(forced, unshadowed, forced_oids, diff_plane, obs_idx)
                work["forced"] = self._emit_cutouts(
                    work, forced, planes, obs_idx, _get_psfs, f_rows, f_fn, False
                )

    def finalize_region(
        self, payloads: Sequence[ResolvedPayload], *, stage_dir: Path | None, region: tuple[int, int]
    ) -> None:
        """Write surviving region cutouts and deduplicated PSFs to Zstd Parquet files.

        Parameters
        ----------
        payloads : sequence of ResolvedPayload
            Surviving post-filtering cutout payloads registered for ``region``.
        stage_dir : pathlib.Path or None
            Survey-scoped auxiliary directory receiving region Parquet outputs.
        region : tuple of (int, int)
            ``(healpix_order, healpix_pixel)`` identifier of the completed region.

        Raises
        ------
        ValueError
            If ``payloads`` is non-empty and ``stage_dir`` is ``None``.
        """
        if not payloads:
            return
        if stage_dir is None:
            raise ValueError("Cutouts.finalize_region requires a non-None stage_dir.")
        recs = [(rp.object_id, rp.payload) for rp in payloads]
        write_region_stamps_and_psfs(
            recs, stage_dir=stage_dir, region=region, flux_dtype=self._flux_dtype, var_dtype=self._var_dtype
        )
