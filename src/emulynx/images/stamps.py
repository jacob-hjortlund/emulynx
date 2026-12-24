"""Core-dependency alert cutout loader (``StampCutout``, ``StampCCDData``, ``load_stamps``).

Reads per-region Zstd Parquet cutouts and deduplicated PSFs written by
:class:`emulynx.images.Cutouts` without importing optional ``[images]`` packages or
eagerly loading ``astropy.nddata`` / ``astropy.wcs`` / ``astropy.io.fits``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, overload

import numpy as np
import pandas as pd
import pyarrow as pa
from nested_pandas import NestedDtype, NestedFrame
from numpy.typing import NDArray

from .._validation import _isin_sorted_int64, coerce_int64_array, normalize_path_arg
from ..emulate import _managed_survey_dirs, _validate_survey_dir_name
from ..schema import decode_object_id
from ._stamp_format import DecodedStampRecord, read_region_stamps

if TYPE_CHECKING:
    from astropy.nddata import CCDData

__all__ = ["StampCCDData", "StampCutout", "load_stamps"]

_EMPTY_I64: NDArray[np.int64] = np.empty(0, dtype=np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class StampCutout:
    """Decoded NumPy alert cutout with owned flux/variance planes and read-only PSFs/WCS.

    Uses identity equality (``eq=False``) so ndarray attributes never trigger NumPy
    ambiguous-truth errors. Flux planes are in ``nJy`` and variance planes in ``nJy**2``;
    sky coordinates and ``rotpa`` are in degrees, ``crpix_*`` are 1-based FITS pixels,
    and ``cd`` is in ``deg / px``.

    Attributes
    ----------
    stamp_id : int
        Deterministic 63-bit stamp identifier.
    object_id : int
        Encoded non-negative ``int64`` catalog object identifier.
    obs_idx : int
        0-based visit index into ``ObsTable``.
    is_detection : bool
        ``True`` for detection cutouts and ``False`` for opt-in forced-only cutouts.
    cutout_size : int
        Square cutout width ``W`` [pixels].
    science : numpy.ndarray of float32
        Owned ``(W, W)`` science flux cutout [nJy].
    science_var : numpy.ndarray of float32
        Owned ``(W, W)`` science variance cutout [nJy^2].
    template : numpy.ndarray of float32
        Owned ``(W, W)`` un-matched warped template flux cutout [nJy].
    template_var : numpy.ndarray of float32
        Owned ``(W, W)`` warped template variance cutout [nJy^2].
    difference : numpy.ndarray of float32
        Owned ``(W, W)`` difference flux cutout [nJy].
    difference_var : numpy.ndarray of float32
        Owned ``(W, W)`` difference variance cutout [nJy^2].
    science_psf : numpy.ndarray of float32
        Read-only ``(P_s, P_s)`` rendered science PSF stamp (also the difference PSF).
    template_psf : numpy.ndarray of float32
        Read-only ``(P_t, P_t)`` rendered template PSF stamp.
    ra : float
        Cutout center right ascension ``CRVAL1`` [deg].
    dec : float
        Cutout center declination ``CRVAL2`` [deg].
    crpix_x : float
        1-based FITS ``CRPIX1`` reference pixel coordinate along x [pixels].
    crpix_y : float
        1-based FITS ``CRPIX2`` reference pixel coordinate along y [pixels].
    cd : numpy.ndarray of float64
        Read-only ``(2, 2)`` local TAN WCS Jacobian ``[[CD1_1, CD1_2], [CD2_1, CD2_2]]``
        [deg / px].
    rotpa : float
        Focal-plane +Y position angle East of North [deg].
    """

    stamp_id: int
    object_id: int
    obs_idx: int
    is_detection: bool
    cutout_size: int
    science: NDArray[np.float32]
    science_var: NDArray[np.float32]
    template: NDArray[np.float32]
    template_var: NDArray[np.float32]
    difference: NDArray[np.float32]
    difference_var: NDArray[np.float32]
    science_psf: NDArray[np.float32]
    template_psf: NDArray[np.float32]
    ra: float
    dec: float
    crpix_x: float
    crpix_y: float
    cd: NDArray[np.float64]
    rotpa: float


class StampCCDData(NamedTuple):
    """Triplet of FITS-serializable ``astropy.nddata.CCDData`` cutouts for one stamp.

    Attributes
    ----------
    science : astropy.nddata.CCDData
        Science flux cutout [nJy] with ``VarianceUncertainty``, science PSF, and TAN WCS.
    template : astropy.nddata.CCDData
        Un-matched warped template cutout [nJy] with ``VarianceUncertainty``, template
        PSF, and TAN WCS.
    difference : astropy.nddata.CCDData
        Difference flux cutout [nJy] with ``VarianceUncertainty``, science PSF, and TAN
        WCS.
    """

    science: CCDData
    template: CCDData
    difference: CCDData


def _resolve_aux_dir(
    aux_dir: str | os.PathLike[str] | None,
    output_path: str | os.PathLike[str] | None,
    survey_name: str | None,
) -> Path:
    """Validate mutually exclusive stamp directory arguments and return the auxiliary Path."""
    if aux_dir is not None and output_path is not None:
        raise ValueError("Pass either 'aux_dir' or ('output_path', 'survey_name'), not both.")
    if aux_dir is not None:
        if survey_name is not None:
            raise ValueError("Do not pass 'survey_name' when 'aux_dir' is specified.")
        return normalize_path_arg(aux_dir, name="aux_dir")
    if output_path is not None:
        if survey_name is None:
            raise ValueError("survey_name is required when output_path is specified.")
        out_root = normalize_path_arg(output_path, name="output_path")
        return _managed_survey_dirs(out_root, _validate_survey_dir_name(survey_name))[1]
    raise ValueError("Must specify either 'aux_dir' or both 'output_path' and 'survey_name'.")


def _reject_float_dtype(dtype: Any, *, name: str) -> None:
    """Raise ``TypeError`` warning of >2**53 precision loss when ``dtype`` is floating-point."""
    is_float = (
        pa.types.is_floating(dtype) if isinstance(dtype, pa.DataType) else pd.api.types.is_float_dtype(dtype)
    )
    if is_float:
        raise TypeError(
            f"{name} has floating-point dtype {dtype!r}; integer IDs > 2**53 lose precision "
            "in float64 and must be stored as an integer dtype (e.g., int64 or nullable Int64)."
        )


def _extract_nested_pairs(
    parent_oids: NDArray[np.int64], lc_col: pd.Series
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Flatten only nested ``lightcurve.stamp_id`` and pair positionally with ``object_id``."""
    struct_type = lc_col.dtype.pyarrow_dtype
    field_idx = struct_type.get_field_index("stamp_id")
    if field_idx < 0:
        raise ValueError("catalog['lightcurve'] is missing required subcolumn 'stamp_id'.")
    sid_type = struct_type.field(field_idx).type.value_type
    _reject_float_dtype(sid_type, name="catalog.lightcurve.stamp_id")
    if pa.types.is_null(sid_type):
        return _EMPTY_I64, _EMPTY_I64
    if not pa.types.is_integer(sid_type):
        raise TypeError(f"catalog.lightcurve.stamp_id must have an integer dtype, got {sid_type}.")
    if parent_oids.size == 0:
        return _EMPTY_I64, _EMPTY_I64
    list_arr: pa.ChunkedArray = lc_col.array.list_array  # type: ignore[union-attr]
    pidx_parts: list[NDArray[np.intp]] = []
    sid_parts: list[NDArray[Any]] = []
    row_off = 0
    for chunk in list_arr.iterchunks():
        n_rows = len(chunk)
        if n_rows == 0 or chunk.null_count == n_rows:
            row_off += n_rows
            continue
        offsets = chunk.offsets.to_numpy(zero_copy_only=False)
        start, stop = int(offsets[0]), int(offsets[-1])
        if start == stop:
            row_off += n_rows
            continue
        lengths = np.diff(offsets)
        struct_slice = chunk.values.slice(start, stop - start)
        sid_arr = struct_slice.field("stamp_id")
        n_elem = len(sid_arr)
        if sid_arr.null_count == n_elem or struct_slice.null_count == n_elem:
            row_off += n_rows
            continue
        valid: NDArray[np.bool_] | None = None
        if sid_arr.null_count > 0:
            valid = sid_arr.is_valid().to_numpy(zero_copy_only=False)
        if struct_slice.null_count > 0:
            struct_valid = struct_slice.is_valid().to_numpy(zero_copy_only=False)
            valid = struct_valid if valid is None else (valid & struct_valid)
        if chunk.null_count > 0:
            parent_null = chunk.is_null().to_numpy(zero_copy_only=False)
            if bool((lengths[parent_null] > 0).any()):
                parent_valid = np.repeat(~parent_null, lengths)
                valid = parent_valid if valid is None else (valid & parent_valid)
        if valid is not None and not bool(valid.any()):
            row_off += n_rows
            continue
        pidx = np.repeat(np.arange(row_off, row_off + n_rows, dtype=np.intp), lengths)
        if valid is not None:
            pidx = pidx[valid]
            sid_arr = sid_arr.filter(pa.array(valid))
        pidx_parts.append(pidx)
        sid_parts.append(sid_arr.to_numpy(zero_copy_only=False))
        row_off += n_rows
    if not sid_parts:
        return _EMPTY_I64, _EMPTY_I64
    pidx_all = pidx_parts[0] if len(pidx_parts) == 1 else np.concatenate(pidx_parts)
    sids_raw = sid_parts[0] if len(sid_parts) == 1 else np.concatenate(sid_parts)
    sids = coerce_int64_array(sids_raw, name="catalog.lightcurve.stamp_id", ndim=1)
    return parent_oids[pidx_all], sids


def _extract_flat_pairs(
    parent_oids: NDArray[np.int64], sid_col: pd.Series
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Extract non-null ``(object_id, stamp_id)`` int64 pairs from a flat catalog DataFrame."""
    dt = sid_col.dtype
    _reject_float_dtype(dt, name="catalog.stamp_id")
    if isinstance(dt, pd.ArrowDtype) and pa.types.is_null(dt.pyarrow_dtype):
        return _EMPTY_I64, _EMPTY_I64
    valid_mask = sid_col.notna().to_numpy(dtype=np.bool_, copy=False)
    if bool(valid_mask.all()):
        valid_oids, valid_sids = parent_oids, sid_col
    else:
        valid_oids, valid_sids = parent_oids[valid_mask], sid_col.iloc[np.flatnonzero(valid_mask)]
    return valid_oids, coerce_int64_array(valid_sids, name="catalog.stamp_id", ndim=1)


def _extract_catalog_pairs(catalog: Any) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Extract ordered non-null ``(object_id, stamp_id)`` int64 arrays from nested or flat catalogs."""
    if not isinstance(catalog, pd.DataFrame):
        raise TypeError(f"catalog must be a pandas DataFrame or NestedFrame, got {type(catalog).__name__}.")
    if "object_id" not in catalog.columns:
        raise ValueError("catalog is missing required column 'object_id'.")
    oid_col = catalog["object_id"]
    _reject_float_dtype(oid_col.dtype, name="catalog.object_id")
    parent_oids = coerce_int64_array(oid_col, name="catalog.object_id", ndim=1)
    if "lightcurve" in catalog.columns and isinstance(catalog["lightcurve"].dtype, NestedDtype):
        return _extract_nested_pairs(parent_oids, catalog["lightcurve"])
    if "stamp_id" in catalog.columns:
        return _extract_flat_pairs(parent_oids, catalog["stamp_id"])
    raise ValueError("catalog must contain a nested 'lightcurve' column or a top-level 'stamp_id' column.")


def _select_ordered_pairs(
    oids: NDArray[np.int64], sids: NDArray[np.int64], req_sids: NDArray[np.int64] | None
) -> list[tuple[int, int]]:
    """Filter by ``req_sids``, reject cross-object ``stamp_id`` collisions, and deduplicate in order."""
    if req_sids is not None:
        if req_sids.size == 0:
            return []
        sorted_req = np.unique(req_sids)
        keep = _isin_sorted_int64(sids, sorted_req)
        if not bool(keep.all()):
            oids, sids = oids[keep], sids[keep]
        present = set(sids.tolist())
        if len(present) < sorted_req.size:
            missing = [int(s) for s in dict.fromkeys(req_sids.tolist()) if s not in present]
            suffix = "..." if len(missing) > 5 else ""
            raise KeyError(f"Requested stamp_id(s) not found in catalog: {missing[:5]}{suffix}.")
    seen_oid_by_sid: dict[int, int] = {}
    ordered: list[tuple[int, int]] = []
    for oid, sid in zip(oids.tolist(), sids.tolist(), strict=True):
        prev_oid = seen_oid_by_sid.get(sid)
        if prev_oid is None:
            seen_oid_by_sid[sid] = oid
            ordered.append((oid, sid))
        elif prev_oid != oid:
            raise ValueError(
                f"Ambiguous stamp_id={sid}: referenced by distinct object_ids {prev_oid} and {oid}."
            )
    return ordered


def _read_ordered_records(
    resolved_aux_dir: Path, ordered_pairs: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], DecodedStampRecord]:
    """Route ``ordered_pairs`` to HEALPix region Parquet files and verify every pair exists."""
    if not resolved_aux_dir.is_dir():
        raise FileNotFoundError(f"Stamp auxiliary directory not found: '{resolved_aux_dir}'.")
    oid_to_region: dict[int, tuple[int, int]] = {}
    region_oids: dict[tuple[int, int], list[int]] = {}
    region_pairs: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for oid, sid in ordered_pairs:
        reg = oid_to_region.get(oid)
        if reg is None:
            order, pixel, _ = decode_object_id(oid)
            reg = (order, pixel)
            oid_to_region[oid] = reg
            region_oids.setdefault(reg, []).append(oid)
        region_pairs.setdefault(reg, set()).add((oid, sid))
    records: dict[tuple[int, int], DecodedStampRecord] = {}
    for (order, pixel), pairs in region_pairs.items():
        records.update(
            read_region_stamps(
                resolved_aux_dir,
                order,
                pixel,
                object_ids=region_oids[(order, pixel)],
                requested_pairs=pairs,
            )
        )
    missing = [pair for pair in ordered_pairs if pair not in records]
    if missing:
        suffix = "..." if len(missing) > 5 else ""
        raise KeyError(
            "Requested (object_id, stamp_id) pair(s) not found in stamp Parquet files: "
            f"{missing[:5]}{suffix}."
        )
    return records


def _record_to_cutout(rec: DecodedStampRecord) -> StampCutout:
    """Wrap a decoded region stamp record into a public ``StampCutout`` dataclass."""
    return StampCutout(
        stamp_id=rec.stamp_id,
        object_id=rec.object_id,
        obs_idx=rec.obs_idx,
        is_detection=rec.is_detection,
        cutout_size=rec.cutout_size,
        science=rec.science,
        science_var=rec.science_var,
        template=rec.template,
        template_var=rec.template_var,
        difference=rec.difference,
        difference_var=rec.difference_var,
        science_psf=rec.science_psf,
        template_psf=rec.template_psf,
        ra=rec.ra,
        dec=rec.dec,
        crpix_x=rec.crpix_x,
        crpix_y=rec.crpix_y,
        cd=rec.cd,
        rotpa=rec.rotpa,
    )


def _record_to_ccddata(rec: DecodedStampRecord) -> StampCCDData:
    """Build three independent FITS-serializable ``CCDData`` planes for one decoded stamp."""
    from astropy import units as u
    from astropy.io import fits
    from astropy.nddata import CCDData, VarianceUncertainty
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crpix = [rec.crpix_x, rec.crpix_y]
    w.wcs.crval = [rec.ra, rec.dec]
    w.wcs.cd = rec.cd.copy()
    w.array_shape = (rec.cutout_size, rec.cutout_size)
    hdr = fits.Header()
    hdr["ROTPA"] = (float(rec.rotpa), "Pos angle in deg of focal plane +Y wrt North")

    def _plane(
        data: NDArray[np.float32],
        var: NDArray[np.float32],
        psf: NDArray[np.float32],
        *,
        copy_meta: bool,
    ) -> CCDData:
        return CCDData(
            data,
            unit=u.nJy,
            uncertainty=VarianceUncertainty(var, copy=False),
            wcs=w.deepcopy() if copy_meta else w,
            header=hdr.copy() if copy_meta else hdr,
            psf=psf.copy(),
            flags=None,
        )

    return StampCCDData(
        science=_plane(rec.science, rec.science_var, rec.science_psf, copy_meta=True),
        template=_plane(rec.template, rec.template_var, rec.template_psf, copy_meta=True),
        difference=_plane(rec.difference, rec.difference_var, rec.science_psf, copy_meta=False),
    )


@overload
def load_stamps(
    catalog: pd.DataFrame | NestedFrame,
    *,
    aux_dir: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    survey_name: str | None = None,
    format: Literal["numpy"] = "numpy",
    stamp_ids: Sequence[int] | NDArray[np.integer[Any]] | pd.Series | pd.Index | None = None,
) -> dict[int, StampCutout]: ...


@overload
def load_stamps(
    catalog: pd.DataFrame | NestedFrame,
    *,
    aux_dir: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    survey_name: str | None = None,
    format: Literal["ccddata"],
    stamp_ids: Sequence[int] | NDArray[np.integer[Any]] | pd.Series | pd.Index | None = None,
) -> dict[int, StampCCDData]: ...


def load_stamps(
    catalog: pd.DataFrame | NestedFrame,
    *,
    aux_dir: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    survey_name: str | None = None,
    format: Literal["numpy", "ccddata"] = "numpy",
    stamp_ids: Sequence[int] | NDArray[np.integer[Any]] | pd.Series | pd.Index | None = None,
) -> dict[int, StampCutout] | dict[int, StampCCDData]:
    """Load file-backed alert cutouts for catalog rows in input catalog non-null order.

    Accepts either an emulated ``NestedFrame`` (containing ``object_id`` and nested
    ``lightcurve.stamp_id``) or a flat ``pandas.DataFrame`` (containing ``object_id``
    and ``stamp_id``). Routes each ``object_id`` directly to its HEALPix region Parquet
    file via :func:`emulynx.schema.decode_object_id` and requires only core dependencies
    (zero optional ``[images]`` packages).

    Parameters
    ----------
    catalog : pandas.DataFrame or nested_pandas.NestedFrame
        Catalog table containing integer ``object_id`` and either a nested ``lightcurve``
        column with ``stamp_id`` or a top-level ``stamp_id`` column.
    aux_dir : str or os.PathLike, optional
        Direct path to the survey auxiliary stamp directory (e.g., ``<output_path>/<survey>_aux``).
        Mutually exclusive with ``output_path`` / ``survey_name``.
    output_path : str or os.PathLike, optional
        Root output directory passed to :func:`emulynx.emulate_products`. Requires
        ``survey_name`` and is mutually exclusive with ``aux_dir``.
    survey_name : str, optional
        Survey directory segment paired with ``output_path`` (resolves to
        ``<output_path>/<survey_name>_aux``).
    format : {'numpy', 'ccddata'}, default 'numpy'
        Output representation: ``'numpy'`` returns :class:`StampCutout` records;
        ``'ccddata'`` lazily imports ``astropy.nddata`` / ``wcs`` / ``io.fits`` and
        returns FITS-serializable :class:`StampCCDData` triplets.
    stamp_ids : sequence of int or 1D integer array-like, optional
        Optional subset of ``stamp_id`` values to load. Returned keys always preserve
        the input ``catalog`` non-null order regardless of ``stamp_ids`` order.

    Returns
    -------
    dict[int, StampCutout] or dict[int, StampCCDData]
        Insertion-ordered mapping keyed by ``stamp_id`` in input catalog non-null order.
        Returns ``{}`` cleanly when zero requested rows have a non-null ``stamp_id``,
        even if ``aux_dir`` does not exist on disk.

    Raises
    ------
    TypeError
        If ``catalog`` is not a DataFrame, ``stamp_ids`` is non-integral (e.g., bool or
        float), or ``object_id`` / ``stamp_id`` has a floating-point dtype (which corrupts
        ``> 2**53`` IDs).
    ValueError
        If directory arguments, ``survey_name``, ``format``, required columns, or
        ``object_id`` encodings are invalid, or if two distinct ``object_id`` values share
        a requested ``stamp_id``.
    KeyError
        If ``stamp_ids`` requests an ID absent from ``catalog``, or if any requested
        ``(object_id, stamp_id)`` pair is missing from its region Parquet file.
    FileNotFoundError
        If at least one non-null stamp is requested and ``aux_dir`` or a required region
        Parquet file does not exist.
    """
    resolved_aux_dir = _resolve_aux_dir(aux_dir, output_path, survey_name)
    if not isinstance(format, str) or format not in ("numpy", "ccddata"):
        raise ValueError(f"format must be 'numpy' or 'ccddata', got {format!r}.")
    req_sids = None if stamp_ids is None else coerce_int64_array(stamp_ids, name="stamp_ids", ndim=1)
    oids, sids = _extract_catalog_pairs(catalog)
    ordered_pairs = _select_ordered_pairs(oids, sids, req_sids)
    if not ordered_pairs:
        return {}
    records = _read_ordered_records(resolved_aux_dir, ordered_pairs)
    if format == "ccddata":
        return {sid: _record_to_ccddata(records[(oid, sid)]) for oid, sid in ordered_pairs}
    return {sid: _record_to_cutout(records[(oid, sid)]) for oid, sid in ordered_pairs}
