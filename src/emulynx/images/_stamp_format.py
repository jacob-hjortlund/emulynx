"""Deterministic ``stamp_id`` hashing, cutout codecs, and chunked Parquet storage.

Uses only stdlib, NumPy, PyArrow, and ``emulynx.hats_io`` so readers never import
optional ``[images]`` dependencies.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from ..hats_io import _write_parquet_batches_atomic, canonicalize_sky_coords

STAMPS_ROW_GROUP_SIZE: int = 256
_STAMP_ID_DOMAIN: bytes = b"emulynx.stamp_id"
_TAG_FORCED_SKY, _TAG_DET_PEAK_PX, _TAG_DET_GLOBAL_XY = 0, 1, 2
_GLOBAL_XY_SCALE: float = 1e6
_INT16_MAX_ABS, _FLOAT16_MAX_SAFE = 32767.0, 65000.0
_INT63_MASK: int = 0x7FFF_FFFF_FFFF_FFFF
_MAX_BINARY_BATCH_BYTES: int = 1 << 30

_PSFS_SCHEMA = pa.schema(
    [("psf_id", pa.int32()), ("psf_size", pa.int16()), ("psf_data", pa.list_(pa.float32()))]
)
_PLANE_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("science_flux", "science_flux_scale", True),
    ("science_var", "science_var_scale", False),
    ("template_flux", "template_flux_scale", True),
    ("template_var", "template_var_scale", False),
    ("diff_flux", "diff_flux_scale", True),
    ("diff_var", "diff_var_scale", False),
)
_STAMPS_FIELDS: tuple[pa.Field, ...] = (
    *(pa.field(n, pa.int64()) for n in ("object_id", "stamp_id", "obs_idx")),
    pa.field("is_detection", pa.bool_()),
    pa.field("cutout_size", pa.int16()),
    *(f for b, s, _ in _PLANE_SPECS for f in (pa.field(b, pa.binary()), pa.field(s, pa.float32()))),
    *(pa.field(n, pa.int32()) for n in ("science_psf_id", "template_psf_id")),
    *(
        pa.field(n, pa.float64())
        for n in ("ra", "dec", "crpix_x", "crpix_y", "cd1_1", "cd1_2", "cd2_1", "cd2_2", "rotpa")
    ),
)
_FIELD_ATTR_MAP: dict[str, str] = {"cd1_1": "cd11", "cd1_2": "cd12", "cd2_1": "cd21", "cd2_2": "cd22"}


@dataclass(frozen=True, slots=True)
class CompactStampPayload:
    """Compact encoded stamp payload queued per region before Parquet flushing.

    Planes and PSFs are little-endian buffers; sky coords/rotpa in deg, WCS pixels
    1-based FITS px, and CD entries in deg/px.
    """

    stamp_id: int
    obs_idx: int
    is_detection: bool
    cutout_size: int
    science_flux: bytes
    science_flux_scale: np.float32
    science_var: bytes
    science_var_scale: np.float32
    template_flux: bytes
    template_flux_scale: np.float32
    template_var: bytes
    template_var_scale: np.float32
    diff_flux: bytes
    diff_flux_scale: np.float32
    diff_var: bytes
    diff_var_scale: np.float32
    science_psf_size: int
    science_psf_bytes: bytes
    template_psf_size: int
    template_psf_bytes: bytes
    ra: float
    dec: float
    crpix_x: float
    crpix_y: float
    cd11: float
    cd12: float
    cd21: float
    cd22: float
    rotpa: float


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


def _checked_finite_minmax(arr: NDArray[np.float64], label: str) -> tuple[float, float]:
    """Return ``(min, max)`` after verifying ``arr`` contains only finite pixels."""
    min_v, max_v = float(np.min(arr)), float(np.max(arr))
    if not (math.isfinite(min_v) and math.isfinite(max_v)):
        raise ValueError(f"{label} encoding requires finite plane pixels.")
    return min_v, max_v


def _ceil_float32_scale(raw_scale: float, max_val: float, limit: float) -> np.float32:
    """Round positive scale up in float32, rejecting overflow to infinity."""
    with np.errstate(over="ignore"):
        scale = np.float32(raw_scale)
        if not math.isfinite(float(scale)):
            raise ValueError(f"Plane scale {raw_scale!r} overflows float32.")
        if scale == np.float32(0.0):
            scale = np.nextafter(np.float32(0.0), np.float32(np.inf))
        while max_val / float(scale) > limit:
            scale = np.nextafter(scale, np.float32(np.inf))
            if not math.isfinite(float(scale)):
                raise ValueError(f"Plane scale for max value {max_val!r} overflows float32.")
    return scale


def _decode_plane(
    raw_bytes: bytes, size: int, scale: float, dtype_label: str, *, is_flux: bool
) -> NDArray[np.float32]:
    """Decode a packed square cutout plane into an owned float32 array in one allocation."""
    compact, compact_dt, name = ("int16", "<i2", "flux_dtype") if is_flux else ("float16", "<f2", "var_dtype")
    if dtype_label not in (compact, "float32"):
        raise ValueError(f"Unsupported {name}: {dtype_label!r}. Expected {compact!r} or 'float32'.")
    dt = compact_dt if dtype_label == compact else "<f4"
    out = np.frombuffer(raw_bytes, dtype=dt).reshape(size, size).astype(np.float32, copy=True)
    if dt != "<f4":
        out *= np.float32(scale)
    return out


def compute_stamp_id(
    *,
    is_detection: bool,
    obs_idx: int,
    peak_px: tuple[int, int] | None = None,
    global_xy: tuple[float, float] | None = None,
    sky_deg: tuple[float, float] | None = None,
) -> int:
    """Compute a deterministic non-negative 63-bit ``stamp_id`` via BLAKE2b.

    Mode tags: ``1`` (detection ``peak_px``), ``2`` (detection ``global_xy`` rounded to
    ``1e-6`` px), and ``0`` (forced canonicalized ``sky_deg`` in deg).
    """
    if is_detection:
        if peak_px is not None:
            payload = struct.pack("<16sBqqq", _STAMP_ID_DOMAIN, _TAG_DET_PEAK_PX, obs_idx, *peak_px)
        elif global_xy is not None:
            gx, gy = round(global_xy[0] * _GLOBAL_XY_SCALE), round(global_xy[1] * _GLOBAL_XY_SCALE)
            payload = struct.pack("<16sBqqq", _STAMP_ID_DOMAIN, _TAG_DET_GLOBAL_XY, obs_idx, gx, gy)
        else:
            raise ValueError("Detection stamp_id requires peak_px or global_xy.")
    else:
        if sky_deg is None:
            raise ValueError("Forced stamp_id requires sky_deg.")
        ra_c, dec_c = canonicalize_sky_coords(sky_deg[0], sky_deg[1])
        payload = struct.pack(
            "<16sBqdd", _STAMP_ID_DOMAIN, _TAG_FORCED_SKY, obs_idx, float(ra_c.item()), float(dec_c.item())
        )
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int(struct.unpack("<Q", digest)[0] & _INT63_MASK)


def encode_flux_plane(
    plane_2d: NDArray[np.float64], *, bg_variance: float, quantization_divisor: float | None
) -> tuple[bytes, np.float32]:
    """Encode a 2D flux plane as little-endian ``int16`` or lossless ``float32``.

    Quantized mode requires finite pixels and raises ``ValueError`` on float32
    scale overflow. Returns ``(raw_bytes, scale)``.
    """
    if quantization_divisor is None:
        return (np.ascontiguousarray(plane_2d, dtype="<f4").tobytes(), np.float32(1.0))
    min_v, max_v = _checked_finite_minmax(plane_2d, "Quantized flux")
    max_abs = max(abs(min_v), abs(max_v))
    s_bg = math.sqrt(bg_variance) / quantization_divisor if bg_variance > 0.0 else 0.0
    raw = max(s_bg, max_abs / _INT16_MAX_ABS)
    if raw == 0.0:
        return (np.zeros(plane_2d.shape, dtype="<i2").tobytes(), np.float32(0.0))
    scale = _ceil_float32_scale(raw, max_abs, _INT16_MAX_ABS)
    encoded = np.clip(np.rint(plane_2d / float(scale)), -_INT16_MAX_ABS, _INT16_MAX_ABS).astype("<i2")
    return (encoded.tobytes(), scale)


def decode_flux_plane(raw_bytes: bytes, size: int, scale: float, flux_dtype: str) -> NDArray[np.float32]:
    """Decode a packed ``int16`` or ``float32`` flux buffer into an owned ``(size, size)`` array."""
    return _decode_plane(raw_bytes, size, scale, flux_dtype, is_flux=True)


def encode_var_plane(
    var_2d: NDArray[np.float64], *, bg_variance: float, compact_variance: bool
) -> tuple[bytes, np.float32]:
    """Encode a 2D variance plane as little-endian ``float16`` or ``float32``.

    Compact mode requires finite pixels, raises ``ValueError`` on float32 scale
    overflow, and underflows values ``< 3e-8 * scale`` to ``0.0`` in ``float16``.
    Returns ``(raw_bytes, scale)``.
    """
    if not compact_variance:
        return (np.ascontiguousarray(var_2d, dtype="<f4").tobytes(), np.float32(1.0))
    _, max_v = _checked_finite_minmax(var_2d, "Compact variance")
    raw = max(bg_variance, max_v / _FLOAT16_MAX_SAFE)
    if raw == 0.0:
        return (np.zeros(var_2d.shape, dtype="<f2").tobytes(), np.float32(0.0))
    scale = _ceil_float32_scale(raw, max_v, _FLOAT16_MAX_SAFE)
    return (np.clip(var_2d / float(scale), 0.0, _FLOAT16_MAX_SAFE).astype("<f2").tobytes(), scale)


def decode_var_plane(raw_bytes: bytes, size: int, scale: float, var_dtype: str) -> NDArray[np.float32]:
    """Decode a packed ``float16`` or ``float32`` variance buffer into an owned ``(size, size)`` array."""
    return _decode_plane(raw_bytes, size, scale, var_dtype, is_flux=False)


def _region_stamp_paths(stage_dir: Path, order: int, pixel: int) -> tuple[Path, Path]:
    """Return ``(psfs_path, stamps_path)`` for one HEALPix region inside ``stage_dir``."""
    prefix = f"region_{order}_{pixel}"
    return stage_dir / f"{prefix}_psfs.parquet", stage_dir / f"{prefix}_stamps.parquet"


def _build_psf_batch_and_ids(
    sorted_records: Sequence[tuple[int, CompactStampPayload]],
) -> tuple[pa.RecordBatch, dict[tuple[int, bytes], int]]:
    """Deduplicate ``(psf_size, psf_bytes)`` entries into a PSF RecordBatch and ID map."""
    psf_id_map: dict[tuple[int, bytes], int] = {}
    sizes: list[int] = []
    chunks: list[bytes] = []
    offsets: list[int] = [0]
    for _, p in sorted_records:
        for size, raw in (
            (p.science_psf_size, p.science_psf_bytes),
            (p.template_psf_size, p.template_psf_bytes),
        ):
            key = (size, raw)
            if key not in psf_id_map:
                psf_id_map[key] = len(sizes)
                sizes.append(size)
                chunks.append(raw)
                offsets.append(offsets[-1] + size * size)
    flat = np.frombuffer(b"".join(chunks), dtype="<f4")
    psf_data = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(flat, pa.float32()))
    arrays = [pa.array(range(len(sizes)), pa.int32()), pa.array(sizes, pa.int16()), psf_data]
    return pa.RecordBatch.from_arrays(arrays, schema=_PSFS_SCHEMA), psf_id_map


def _build_stamp_batch(
    chunk: Sequence[tuple[int, CompactStampPayload]],
    psf_id_map: dict[tuple[int, bytes], int],
    schema: pa.Schema,
) -> pa.RecordBatch:
    """Pack one chunk of ``(object_id, payload)`` pairs into a Parquet RecordBatch."""
    payloads = [p for _, p in chunk]
    arrays: list[pa.Array] = []
    for field in schema:
        name = field.name
        if name == "object_id":
            vals: list[Any] = [oid for oid, _ in chunk]
        elif name in ("science_psf_id", "template_psf_id"):
            pre = "science" if name.startswith("science") else "template"
            vals = [
                psf_id_map[(getattr(p, f"{pre}_psf_size"), getattr(p, f"{pre}_psf_bytes"))] for p in payloads
            ]
        else:
            vals = [getattr(p, _FIELD_ATTR_MAP.get(name, name)) for p in payloads]
        arrays.append(pa.array(vals, type=field.type))
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def _iter_stamp_batches(
    sorted_records: Sequence[tuple[int, CompactStampPayload]],
    psf_id_map: dict[tuple[int, bytes], int],
    schema: pa.Schema,
) -> Iterator[pa.RecordBatch]:
    """Yield row- and byte-bounded Parquet RecordBatches for sorted region records."""
    chunk: list[tuple[int, CompactStampPayload]] = []
    chunk_bytes = 0
    for oid, p in sorted_records:
        row_max = max(len(p.science_flux), len(p.science_var))
        if chunk and (len(chunk) == STAMPS_ROW_GROUP_SIZE or chunk_bytes + row_max > _MAX_BINARY_BATCH_BYTES):
            yield _build_stamp_batch(chunk, psf_id_map, schema)
            chunk, chunk_bytes = [], 0
        chunk.append((oid, p))
        chunk_bytes += row_max
    if chunk:
        yield _build_stamp_batch(chunk, psf_id_map, schema)


def write_region_stamps_and_psfs(
    records: Sequence[tuple[int, CompactStampPayload]],
    *,
    stage_dir: Path,
    region: tuple[int, int],
    flux_dtype: str,
    var_dtype: str,
) -> None:
    """Write deduplicated PSFs and chunked Zstd stamps for one HEALPix region.

    Sorts by ``(object_id, obs_idx, is_detection, stamp_id)`` and skips file creation
    for empty ``records``. Preserves ``psfs.parquet`` on failure if ``stamps.parquet``
    already exists so retries remain safe.
    """
    if not records:
        return
    psfs_path, stamps_path = _region_stamp_paths(stage_dir, *region)
    sorted_records = sorted(
        records, key=lambda it: (it[0], it[1].obs_idx, it[1].is_detection, it[1].stamp_id)
    )
    psf_batch, psf_id_map = _build_psf_batch_and_ids(sorted_records)
    meta = {
        b"emulynx.flux_dtype": flux_dtype.encode("ascii"),
        b"emulynx.var_dtype": var_dtype.encode("ascii"),
        b"emulynx.endianness": b"little",
    }
    stamps_schema = pa.schema(_STAMPS_FIELDS, metadata=meta)
    _write_parquet_batches_atomic(_PSFS_SCHEMA, (psf_batch,), psfs_path, tmp_dir=stage_dir)
    try:
        batches = _iter_stamp_batches(sorted_records, psf_id_map, stamps_schema)
        _write_parquet_batches_atomic(stamps_schema, batches, stamps_path, tmp_dir=stage_dir)
    except BaseException:
        if not stamps_path.exists():
            psfs_path.unlink(missing_ok=True)
        raise


def _read_stamp_metadata(schema: pa.Schema) -> tuple[str, str]:
    """Extract and validate flux/variance dtype labels from stamps schema metadata."""
    meta = schema.metadata or {}
    try:
        flux_dtype = meta[b"emulynx.flux_dtype"].decode("ascii")
        var_dtype = meta[b"emulynx.var_dtype"].decode("ascii")
        endianness = meta[b"emulynx.endianness"].decode("ascii")
    except KeyError as exc:
        raise ValueError(f"Missing required stamp Parquet metadata key: {exc.args[0]!r}.") from exc
    if endianness != "little":
        raise ValueError(f"Unsupported stamp endianness: {endianness!r}. Expected 'little'.")
    return flux_dtype, var_dtype


def _load_psf_map(psfs_path: Path) -> dict[int, NDArray[np.float32]]:
    """Read deduplicated PSFs from ``psfs_path`` into read-only owned float32 arrays."""
    tbl = pq.read_table(psfs_path)
    psf_data = tbl.column("psf_data").combine_chunks()
    offsets = psf_data.offsets.to_numpy(zero_copy_only=False)
    flat = psf_data.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=True)
    flat.flags.writeable = False
    ids, sizes = tbl.column("psf_id").to_pylist(), tbl.column("psf_size").to_pylist()
    return {
        pid: flat[int(offsets[i]) : int(offsets[i + 1])].reshape(sz, sz)
        for i, (pid, sz) in enumerate(zip(ids, sizes, strict=True))
    }


def _decode_matched_stamps(
    table: pa.Table,
    psfs_path: Path,
    flux_dtype: str,
    var_dtype: str,
    requested_pairs: set[tuple[int, int]],
) -> dict[tuple[int, int], StampCutout]:
    """Decode rows matching ``requested_pairs`` chunk-by-chunk, loading PSFs lazily on first match."""
    result: dict[tuple[int, int], StampCutout] = {}
    psf_map: dict[int, NDArray[np.float32]] | None = None
    for batch in table.to_batches():
        pairs = zip(batch.column("object_id").to_pylist(), batch.column("stamp_id").to_pylist(), strict=True)
        matched = [(i, oid, sid) for i, (oid, sid) in enumerate(pairs) if (oid, sid) in requested_pairs]
        if not matched:
            continue
        if psf_map is None:
            psf_map = _load_psf_map(psfs_path)
        cols = {name: batch.column(name).to_pylist() for name in batch.column_names}
        for i, oid, sid in matched:
            size = cols["cutout_size"][i]
            cd = np.array(
                [[cols["cd1_1"][i], cols["cd1_2"][i]], [cols["cd2_1"][i], cols["cd2_2"][i]]], dtype=np.float64
            )
            cd.flags.writeable = False
            planes = [
                _decode_plane(
                    cols[bcol][i], size, cols[scol][i], flux_dtype if is_f else var_dtype, is_flux=is_f
                )
                for bcol, scol, is_f in _PLANE_SPECS
            ]
            result[(oid, sid)] = StampCutout(
                stamp_id=sid,
                object_id=oid,
                obs_idx=cols["obs_idx"][i],
                is_detection=cols["is_detection"][i],
                cutout_size=size,
                science=planes[0],
                science_var=planes[1],
                template=planes[2],
                template_var=planes[3],
                difference=planes[4],
                difference_var=planes[5],
                science_psf=psf_map[cols["science_psf_id"][i]],
                template_psf=psf_map[cols["template_psf_id"][i]],
                ra=cols["ra"][i],
                dec=cols["dec"][i],
                crpix_x=cols["crpix_x"][i],
                crpix_y=cols["crpix_y"][i],
                cd=cd,
                rotpa=cols["rotpa"][i],
            )
    return result


def read_region_stamps(
    stage_dir: Path,
    order: int,
    pixel: int,
    *,
    object_ids: Sequence[int] | NDArray[np.int64],
    requested_pairs: set[tuple[int, int]],
) -> dict[tuple[int, int], StampCutout]:
    """Read and decode requested stamps for one HEALPix region keyed by ``(object_id, stamp_id)``.

    Pushes down both ``object_id`` and ``stamp_id`` filters and iterates Parquet batches
    without concatenating binary columns, returning ``{}`` when no exact pairs match.
    """
    if len(object_ids) == 0 or not requested_pairs:
        return {}
    psfs_path, stamps_path = _region_stamp_paths(stage_dir, order, pixel)
    filters = [
        ("object_id", "in", sorted({int(o) for o in object_ids})),
        ("stamp_id", "in", sorted({int(s) for _, s in requested_pairs})),
    ]
    table = pq.read_table(stamps_path, filters=filters)
    if table.num_rows == 0:
        return {}
    flux_dtype, var_dtype = _read_stamp_metadata(table.schema)
    return _decode_matched_stamps(table, psfs_path, flux_dtype, var_dtype, requested_pairs)
