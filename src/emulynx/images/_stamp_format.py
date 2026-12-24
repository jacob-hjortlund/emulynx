"""Deterministic ``stamp_id`` hashing, cutout codecs, and chunked Parquet storage.

This module intentionally depends only on the Python standard library, NumPy,
PyArrow, and ``emulynx.hats_io`` so stamp readers never import optional
``[images]`` dependencies.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from ..hats_io import _write_parquet_batches_atomic, canonicalize_sky_coords

__all__ = [
    "STAMPS_ROW_GROUP_SIZE",
    "CompactStampPayload",
    "DecodedStampRecord",
    "compute_stamp_id",
    "decode_flux_plane",
    "decode_var_plane",
    "encode_flux_plane",
    "encode_var_plane",
    "read_region_stamps",
    "write_region_stamps_and_psfs",
]

STAMPS_ROW_GROUP_SIZE: int = 256

_STAMP_ID_DOMAIN: bytes = b"emulynx.stamp_id"
_TAG_FORCED_SKY: int = 0
_TAG_DET_PEAK_PX: int = 1
_TAG_DET_GLOBAL_XY: int = 2
_GLOBAL_XY_SCALE: float = 1e6
_INT16_MAX_ABS: float = 32767.0
_FLOAT16_MAX_SAFE: float = 65000.0
_INT63_MASK: int = 0x7FFF_FFFF_FFFF_FFFF

_PSFS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("psf_id", pa.int32()),
        pa.field("psf_size", pa.int16()),
        pa.field("psf_data", pa.list_(pa.float32())),
    ]
)

_STAMPS_FIELDS: tuple[pa.Field, ...] = (
    pa.field("object_id", pa.int64()),
    pa.field("stamp_id", pa.int64()),
    pa.field("obs_idx", pa.int64()),
    pa.field("is_detection", pa.bool_()),
    pa.field("cutout_size", pa.int16()),
    pa.field("science_flux", pa.binary()),
    pa.field("science_flux_scale", pa.float32()),
    pa.field("science_var", pa.binary()),
    pa.field("science_var_scale", pa.float32()),
    pa.field("template_flux", pa.binary()),
    pa.field("template_flux_scale", pa.float32()),
    pa.field("template_var", pa.binary()),
    pa.field("template_var_scale", pa.float32()),
    pa.field("diff_flux", pa.binary()),
    pa.field("diff_flux_scale", pa.float32()),
    pa.field("diff_var", pa.binary()),
    pa.field("diff_var_scale", pa.float32()),
    pa.field("science_psf_id", pa.int32()),
    pa.field("template_psf_id", pa.int32()),
    pa.field("ra", pa.float64()),
    pa.field("dec", pa.float64()),
    pa.field("crpix_x", pa.float64()),
    pa.field("crpix_y", pa.float64()),
    pa.field("cd1_1", pa.float64()),
    pa.field("cd1_2", pa.float64()),
    pa.field("cd2_1", pa.float64()),
    pa.field("cd2_2", pa.float64()),
    pa.field("rotpa", pa.float64()),
)


@dataclass(frozen=True, slots=True)
class CompactStampPayload:
    """Compact encoded stamp payload queued per region before Parquet flushing.

    PSF arrays are stored as little-endian ``float32`` bytes so deferred
    payloads remain lightweight and hashable for deduplication.

    Attributes
    ----------
    stamp_id : int
        Deterministic non-negative 63-bit stamp identifier.
    obs_idx : int
        Visit index into the survey observation table.
    is_detection : bool
        ``True`` for detection cutouts, ``False`` for forced-photometry cutouts.
    cutout_size : int
        Side length ``W`` of the square cutout planes [px].
    science_flux, template_flux, diff_flux : bytes
        Row-major little-endian encoded flux buffers.
    science_flux_scale, template_flux_scale, diff_flux_scale : numpy.float32
        Multiplicative scale factors for the flux planes.
    science_var, template_var, diff_var : bytes
        Row-major little-endian encoded variance buffers.
    science_var_scale, template_var_scale, diff_var_scale : numpy.float32
        Multiplicative scale factors for the variance planes.
    science_psf_size, template_psf_size : int
        Side lengths of the square science and template PSF kernels [px].
    science_psf_bytes, template_psf_bytes : bytes
        Row-major little-endian ``float32`` PSF kernel buffers.
    ra, dec : float
        Cutout tangent-point sky coordinates [deg].
    crpix_x, crpix_y : float
        1-based FITS cutout WCS reference pixel coordinates [px].
    cd11, cd12, cd21, cd22 : float
        Cutout WCS CD matrix entries [deg / px].
    rotpa : float
        Visit position angle [deg].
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


@dataclass(frozen=True, slots=True)
class DecodedStampRecord:
    """Decoded cutout stamp with owned flux/variance planes and shared PSFs.

    Attributes
    ----------
    stamp_id : int
        Deterministic non-negative 63-bit stamp identifier.
    object_id : int
        Parent catalog object identifier.
    obs_idx : int
        Visit index into the survey observation table.
    is_detection : bool
        ``True`` for detection cutouts, ``False`` for forced-photometry cutouts.
    cutout_size : int
        Side length ``W`` of the square cutout planes [px].
    science, template, difference : numpy.ndarray of float32
        Owned ``(W, W)`` decoded flux cutouts in native flux units.
    science_var, template_var, difference_var : numpy.ndarray of float32
        Owned ``(W, W)`` decoded variance cutouts in squared flux units.
    science_psf, template_psf : numpy.ndarray of float32
        Read-only 2D PSF kernel arrays shared across records with the same PSF ID.
    ra, dec : float
        Cutout tangent-point sky coordinates [deg].
    crpix_x, crpix_y : float
        1-based FITS cutout WCS reference pixel coordinates [px].
    cd : numpy.ndarray of float64
        Read-only ``(2, 2)`` cutout WCS CD matrix ``[[cd1_1, cd1_2], [cd2_1, cd2_2]]``
        [deg / px].
    rotpa : float
        Visit position angle [deg].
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


def _ceil_float32_scale(raw_scale: float, max_val: float, limit: float) -> np.float32:
    """Round positive scale up in float32 so max_val / scale never exceeds limit."""
    scale = np.float32(raw_scale)
    if scale == np.float32(0.0):
        scale = np.nextafter(np.float32(0.0), np.float32(np.inf))
    while max_val / float(scale) > limit:
        scale = np.nextafter(scale, np.float32(np.inf))
    return scale


def compute_stamp_id(
    *,
    is_detection: bool,
    obs_idx: int,
    peak_px: tuple[int, int] | None = None,
    global_xy: tuple[float, float] | None = None,
    sky_deg: tuple[float, float] | None = None,
) -> int:
    """Compute a deterministic non-negative 63-bit ``stamp_id`` via BLAKE2b.

    Hashes a domain-separated binary key combining mode tag, visit index
    ``obs_idx``, and canonical position so detections and forced stamps never
    collide and identical sky positions map to the same ID.

    Parameters
    ----------
    is_detection : bool
        If ``True``, hash a detection key using ``peak_px`` (preferred, tag ``1``)
        or ``global_xy`` (fallback quantized at ``1e-6`` px, tag ``2``). If
        ``False``, hash a forced-photometry key using canonicalized ``sky_deg``
        (tag ``0``).
    obs_idx : int
        Visit index into the survey observation table.
    peak_px : tuple of (int, int) or None, optional
        Detection integer peak pixel ``(peak_i, peak_j)`` [px].
    global_xy : tuple of (float, float) or None, optional
        Fallback detection global scene coordinates ``(x_g, y_g)`` [px].
    sky_deg : tuple of (float, float) or None, optional
        Forced-photometry sky coordinates ``(ra, dec)`` [deg].

    Returns
    -------
    int
        Deterministic signed-``int64``-safe identifier in ``[0, 2**63 - 1]``.

    Raises
    ------
    ValueError
        If ``is_detection=True`` and both ``peak_px`` and ``global_xy`` are
        ``None``, if ``is_detection=False`` and ``sky_deg`` is ``None``, or if
        ``sky_deg`` fails canonicalization (non-finite or ``|dec| > 90`` deg).
    """
    if is_detection:
        if peak_px is not None:
            payload = struct.pack(
                "<16sBqqq", _STAMP_ID_DOMAIN, _TAG_DET_PEAK_PX, obs_idx, peak_px[0], peak_px[1]
            )
        elif global_xy is not None:
            payload = struct.pack(
                "<16sBqqq",
                _STAMP_ID_DOMAIN,
                _TAG_DET_GLOBAL_XY,
                obs_idx,
                round(global_xy[0] * _GLOBAL_XY_SCALE),
                round(global_xy[1] * _GLOBAL_XY_SCALE),
            )
        else:
            raise ValueError("Detection stamp_id requires peak_px or global_xy.")
    else:
        if sky_deg is None:
            raise ValueError("Forced stamp_id requires sky_deg.")
        ra_c, dec_c = canonicalize_sky_coords(sky_deg[0], sky_deg[1])
        payload = struct.pack(
            "<16sBqdd",
            _STAMP_ID_DOMAIN,
            _TAG_FORCED_SKY,
            obs_idx,
            float(ra_c.item()),
            float(dec_c.item()),
        )

    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int(struct.unpack("<Q", digest)[0] & _INT63_MASK)


def encode_flux_plane(
    plane_2d: NDArray[np.float64],
    *,
    bg_variance: float,
    quantization_divisor: float | None,
) -> tuple[bytes, np.float32]:
    """Encode a 2D flux cutout plane as little-endian ``int16`` or ``float32`` bytes.

    Parameters
    ----------
    plane_2d : numpy.ndarray of float64
        2D flux cutout image in native flux units.
    bg_variance : float
        Visit background pixel variance in squared flux units. Used to anchor
        the ``int16`` quantization step to background noise when positive.
    quantization_divisor : float or None
        Samples per background standard deviation for ``int16`` quantization.
        If ``None``, stores lossless little-endian ``float32`` with scale ``1.0``.

    Returns
    -------
    raw_bytes : bytes
        Row-major little-endian encoded pixel buffer (``<i2`` or ``<f4``).
    scale : numpy.float32
        Multiplicative scale factor stored with the plane (``0.0`` for an
        all-zero quantized plane with non-positive ``bg_variance``, ``1.0`` for
        ``float32`` planes).
    """
    if quantization_divisor is None:
        return (np.ascontiguousarray(plane_2d, dtype="<f4").tobytes(), np.float32(1.0))

    max_abs = float(np.max(np.abs(plane_2d)))
    s_bg = math.sqrt(bg_variance) / quantization_divisor if bg_variance > 0.0 else 0.0
    raw = max(s_bg, max_abs / _INT16_MAX_ABS)
    if raw == 0.0:
        return (np.zeros(plane_2d.shape, dtype="<i2").tobytes(), np.float32(0.0))

    scale = _ceil_float32_scale(raw, max_abs, _INT16_MAX_ABS)
    encoded = np.clip(np.rint(plane_2d / float(scale)), -_INT16_MAX_ABS, _INT16_MAX_ABS).astype("<i2")
    return (encoded.tobytes(), scale)


def decode_flux_plane(
    raw_bytes: bytes,
    size: int,
    scale: float,
    flux_dtype: str,
) -> NDArray[np.float32]:
    """Decode a packed flux cutout plane into an owned ``float32`` 2D array.

    Parameters
    ----------
    raw_bytes : bytes
        Row-major little-endian packed pixel buffer (``<i2`` or ``<f4``).
    size : int
        Side length of the square cutout plane [px].
    scale : float
        Multiplicative quantization scale applied when ``flux_dtype == "int16"``.
    flux_dtype : str
        Storage dtype label, either ``"int16"`` or ``"float32"``.

    Returns
    -------
    numpy.ndarray of float32
        Owned, writeable ``(size, size)`` flux array in native flux units.

    Raises
    ------
    ValueError
        If ``flux_dtype`` is not ``"int16"`` or ``"float32"``.
    """
    if flux_dtype == "int16":
        decoded = np.frombuffer(raw_bytes, dtype="<i2").reshape(size, size).astype(np.float32)
        return np.asarray(decoded * np.float32(scale), dtype=np.float32)
    if flux_dtype == "float32":
        return np.frombuffer(raw_bytes, dtype="<f4").reshape(size, size).astype(np.float32, copy=True)
    raise ValueError(f"Unsupported flux_dtype: {flux_dtype!r}. Expected 'int16' or 'float32'.")


def encode_var_plane(
    var_2d: NDArray[np.float64],
    *,
    bg_variance: float,
    compact_variance: bool,
) -> tuple[bytes, np.float32]:
    """Encode a 2D variance cutout plane as little-endian ``float16`` or ``float32`` bytes.

    Parameters
    ----------
    var_2d : numpy.ndarray of float64
        2D non-negative variance cutout plane in squared flux units.
    bg_variance : float
        Visit background pixel variance in squared flux units. Anchors the
        ``float16`` scale factor when positive.
    compact_variance : bool
        If ``True``, scales and packs as little-endian ``float16`` (``<= 65000``
        after scaling to avoid overflow). If ``False``, stores little-endian
        ``float32`` with scale ``1.0``.

    Returns
    -------
    raw_bytes : bytes
        Row-major little-endian encoded variance buffer (``<f2`` or ``<f4``).
    scale : numpy.float32
        Multiplicative scale factor stored with the plane (``0.0`` for an
        all-zero compact plane with non-positive ``bg_variance``, ``1.0`` for
        ``float32`` planes).
    """
    if not compact_variance:
        return (np.ascontiguousarray(var_2d, dtype="<f4").tobytes(), np.float32(1.0))

    max_v = float(np.max(var_2d))
    raw = max(max(bg_variance, 0.0), max_v / _FLOAT16_MAX_SAFE)
    if raw == 0.0:
        return (np.zeros(var_2d.shape, dtype="<f2").tobytes(), np.float32(0.0))

    scale = _ceil_float32_scale(raw, max_v, _FLOAT16_MAX_SAFE)
    encoded = np.clip(var_2d / float(scale), 0.0, _FLOAT16_MAX_SAFE).astype("<f2")
    return (encoded.tobytes(), scale)


def decode_var_plane(
    raw_bytes: bytes,
    size: int,
    scale: float,
    var_dtype: str,
) -> NDArray[np.float32]:
    """Decode a packed variance cutout plane into an owned ``float32`` 2D array.

    Parameters
    ----------
    raw_bytes : bytes
        Row-major little-endian packed variance buffer (``<f2`` or ``<f4``).
    size : int
        Side length of the square cutout plane [px].
    scale : float
        Multiplicative scale factor applied when ``var_dtype == "float16"``.
    var_dtype : str
        Storage dtype label, either ``"float16"`` or ``"float32"``.

    Returns
    -------
    numpy.ndarray of float32
        Owned, writeable ``(size, size)`` variance array in squared flux units.

    Raises
    ------
    ValueError
        If ``var_dtype`` is not ``"float16"`` or ``"float32"``.
    """
    if var_dtype == "float16":
        decoded = np.frombuffer(raw_bytes, dtype="<f2").reshape(size, size).astype(np.float32)
        return np.asarray(decoded * np.float32(scale), dtype=np.float32)
    if var_dtype == "float32":
        return np.frombuffer(raw_bytes, dtype="<f4").reshape(size, size).astype(np.float32, copy=True)
    raise ValueError(f"Unsupported var_dtype: {var_dtype!r}. Expected 'float16' or 'float32'.")


def _region_stamp_paths(stage_dir: Path, order: int, pixel: int) -> tuple[Path, Path]:
    """Return ``(psfs_path, stamps_path)`` for one HEALPix region inside ``stage_dir``."""
    prefix = f"region_{order}_{pixel}"
    return stage_dir / f"{prefix}_psfs.parquet", stage_dir / f"{prefix}_stamps.parquet"


def _build_psf_batch_and_ids(
    sorted_records: Sequence[tuple[int, CompactStampPayload]],
) -> tuple[pa.RecordBatch, dict[tuple[int, bytes], int]]:
    """Deduplicate ``(psf_size, psf_bytes)`` entries into a single PSF RecordBatch and ID map."""
    psf_id_map: dict[tuple[int, bytes], int] = {}
    sizes: list[int] = []
    chunks: list[bytes] = []
    offsets: list[int] = [0]

    for _, payload in sorted_records:
        for size, raw in (
            (payload.science_psf_size, payload.science_psf_bytes),
            (payload.template_psf_size, payload.template_psf_bytes),
        ):
            key = (size, raw)
            if key not in psf_id_map:
                psf_id_map[key] = len(sizes)
                sizes.append(size)
                chunks.append(raw)
                offsets.append(offsets[-1] + size * size)

    flat_values = np.frombuffer(b"".join(chunks), dtype="<f4")
    psf_data = pa.ListArray.from_arrays(
        pa.array(offsets, type=pa.int32()),
        pa.array(flat_values, type=pa.float32()),
        type=pa.list_(pa.float32()),
    )
    batch = pa.RecordBatch.from_arrays(
        [
            pa.array(range(len(sizes)), type=pa.int32()),
            pa.array(sizes, type=pa.int16()),
            psf_data,
        ],
        schema=_PSFS_SCHEMA,
    )
    return batch, psf_id_map


def _iter_stamp_batches(
    sorted_records: Sequence[tuple[int, CompactStampPayload]],
    psf_id_map: dict[tuple[int, bytes], int],
    schema: pa.Schema,
) -> Iterator[pa.RecordBatch]:
    """Yield bounded ``STAMPS_ROW_GROUP_SIZE``-row RecordBatches for sorted region records."""
    n = len(sorted_records)
    for start in range(0, n, STAMPS_ROW_GROUP_SIZE):
        chunk = sorted_records[start : start + STAMPS_ROW_GROUP_SIZE]
        k = len(chunk)
        arrays = [
            pa.array([oid for oid, _ in chunk], type=pa.int64()),
            pa.array([p.stamp_id for _, p in chunk], type=pa.int64()),
            pa.array([p.obs_idx for _, p in chunk], type=pa.int64()),
            pa.array([p.is_detection for _, p in chunk], type=pa.bool_()),
            pa.array([p.cutout_size for _, p in chunk], type=pa.int16()),
            pa.array([p.science_flux for _, p in chunk], type=pa.binary()),
            pa.array(
                np.fromiter((p.science_flux_scale for _, p in chunk), dtype=np.float32, count=k),
                type=pa.float32(),
            ),
            pa.array([p.science_var for _, p in chunk], type=pa.binary()),
            pa.array(
                np.fromiter((p.science_var_scale for _, p in chunk), dtype=np.float32, count=k),
                type=pa.float32(),
            ),
            pa.array([p.template_flux for _, p in chunk], type=pa.binary()),
            pa.array(
                np.fromiter((p.template_flux_scale for _, p in chunk), dtype=np.float32, count=k),
                type=pa.float32(),
            ),
            pa.array([p.template_var for _, p in chunk], type=pa.binary()),
            pa.array(
                np.fromiter((p.template_var_scale for _, p in chunk), dtype=np.float32, count=k),
                type=pa.float32(),
            ),
            pa.array([p.diff_flux for _, p in chunk], type=pa.binary()),
            pa.array(
                np.fromiter((p.diff_flux_scale for _, p in chunk), dtype=np.float32, count=k),
                type=pa.float32(),
            ),
            pa.array([p.diff_var for _, p in chunk], type=pa.binary()),
            pa.array(
                np.fromiter((p.diff_var_scale for _, p in chunk), dtype=np.float32, count=k),
                type=pa.float32(),
            ),
            pa.array(
                [psf_id_map[(p.science_psf_size, p.science_psf_bytes)] for _, p in chunk],
                type=pa.int32(),
            ),
            pa.array(
                [psf_id_map[(p.template_psf_size, p.template_psf_bytes)] for _, p in chunk],
                type=pa.int32(),
            ),
            pa.array([p.ra for _, p in chunk], type=pa.float64()),
            pa.array([p.dec for _, p in chunk], type=pa.float64()),
            pa.array([p.crpix_x for _, p in chunk], type=pa.float64()),
            pa.array([p.crpix_y for _, p in chunk], type=pa.float64()),
            pa.array([p.cd11 for _, p in chunk], type=pa.float64()),
            pa.array([p.cd12 for _, p in chunk], type=pa.float64()),
            pa.array([p.cd21 for _, p in chunk], type=pa.float64()),
            pa.array([p.cd22 for _, p in chunk], type=pa.float64()),
            pa.array([p.rotpa for _, p in chunk], type=pa.float64()),
        ]
        yield pa.RecordBatch.from_arrays(arrays, schema=schema)


def write_region_stamps_and_psfs(
    records: Sequence[tuple[int, CompactStampPayload]],
    *,
    stage_dir: Path,
    region: tuple[int, int],
    flux_dtype: str,
    var_dtype: str,
) -> None:
    """Write deduplicated PSFs and chunked Zstd stamps for one HEALPix region.

    Records are sorted by ``(object_id, obs_idx, is_detection, stamp_id)`` and
    streamed in ``STAMPS_ROW_GROUP_SIZE``-row batches via atomic temp-file
    replacement inside ``stage_dir``. If writing ``stamps.parquet`` fails, the
    newly created ``psfs.parquet`` is removed before re-raising. An empty
    ``records`` sequence returns immediately without creating any files.

    Parameters
    ----------
    records : sequence of (int, CompactStampPayload)
        Pairs of ``(object_id, payload)`` belonging to ``region``.
    stage_dir : pathlib.Path
        Output stage directory holding region stamp and PSF Parquet files.
    region : tuple of (int, int)
        Target ``(healpix_order, healpix_pixel)`` identifier.
    flux_dtype : str
        Flux storage dtype label written to Parquet schema metadata
        (``"int16"`` or ``"float32"``).
    var_dtype : str
        Variance storage dtype label written to Parquet schema metadata
        (``"float16"`` or ``"float32"``).
    """
    if not records:
        return

    order, pixel = region
    psfs_path, stamps_path = _region_stamp_paths(stage_dir, order, pixel)
    sorted_records = sorted(
        records,
        key=lambda item: (item[0], item[1].obs_idx, item[1].is_detection, item[1].stamp_id),
    )
    psf_batch, psf_id_map = _build_psf_batch_and_ids(sorted_records)
    stamps_schema = pa.schema(
        _STAMPS_FIELDS,
        metadata={
            b"emulynx.flux_dtype": flux_dtype.encode("ascii"),
            b"emulynx.var_dtype": var_dtype.encode("ascii"),
            b"emulynx.endianness": b"little",
        },
    )

    _write_parquet_batches_atomic(
        _PSFS_SCHEMA,
        (psf_batch,),
        psfs_path,
        tmp_dir=stage_dir,
        compression="zstd",
        compression_level=3,
    )
    try:
        _write_parquet_batches_atomic(
            stamps_schema,
            _iter_stamp_batches(sorted_records, psf_id_map, stamps_schema),
            stamps_path,
            tmp_dir=stage_dir,
            compression="zstd",
            compression_level=3,
        )
    except BaseException:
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
    psf_table = pq.read_table(psfs_path)
    psf_ids = psf_table.column("psf_id").to_pylist()
    psf_sizes = psf_table.column("psf_size").to_pylist()
    psf_data = psf_table.column("psf_data").combine_chunks()
    offsets = psf_data.offsets.to_numpy(zero_copy_only=False)
    flat_values = psf_data.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=True)

    psf_map: dict[int, NDArray[np.float32]] = {}
    for idx, (pid, size) in enumerate(zip(psf_ids, psf_sizes, strict=True)):
        arr = flat_values[int(offsets[idx]) : int(offsets[idx + 1])].reshape(int(size), int(size))
        arr.flags.writeable = False
        psf_map[int(pid)] = arr
    return psf_map


def _decode_matched_stamps(
    table: pa.Table,
    psf_map: dict[int, NDArray[np.float32]],
    flux_dtype: str,
    var_dtype: str,
) -> dict[tuple[int, int], DecodedStampRecord]:
    """Decode every row in ``table`` into a ``DecodedStampRecord`` keyed by ``(object_id, stamp_id)``."""
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    result: dict[tuple[int, int], DecodedStampRecord] = {}
    for i in range(table.num_rows):
        oid = int(cols["object_id"][i])
        sid = int(cols["stamp_id"][i])
        size = int(cols["cutout_size"][i])
        cd = np.array(
            [[cols["cd1_1"][i], cols["cd1_2"][i]], [cols["cd2_1"][i], cols["cd2_2"][i]]],
            dtype=np.float64,
        )
        cd.flags.writeable = False
        result[(oid, sid)] = DecodedStampRecord(
            stamp_id=sid,
            object_id=oid,
            obs_idx=int(cols["obs_idx"][i]),
            is_detection=bool(cols["is_detection"][i]),
            cutout_size=size,
            science=decode_flux_plane(
                cols["science_flux"][i], size, float(cols["science_flux_scale"][i]), flux_dtype
            ),
            science_var=decode_var_plane(
                cols["science_var"][i], size, float(cols["science_var_scale"][i]), var_dtype
            ),
            template=decode_flux_plane(
                cols["template_flux"][i], size, float(cols["template_flux_scale"][i]), flux_dtype
            ),
            template_var=decode_var_plane(
                cols["template_var"][i], size, float(cols["template_var_scale"][i]), var_dtype
            ),
            difference=decode_flux_plane(
                cols["diff_flux"][i], size, float(cols["diff_flux_scale"][i]), flux_dtype
            ),
            difference_var=decode_var_plane(
                cols["diff_var"][i], size, float(cols["diff_var_scale"][i]), var_dtype
            ),
            science_psf=psf_map[int(cols["science_psf_id"][i])],
            template_psf=psf_map[int(cols["template_psf_id"][i])],
            ra=float(cols["ra"][i]),
            dec=float(cols["dec"][i]),
            crpix_x=float(cols["crpix_x"][i]),
            crpix_y=float(cols["crpix_y"][i]),
            cd=cd,
            rotpa=float(cols["rotpa"][i]),
        )
    return result


def read_region_stamps(
    stage_dir: Path,
    order: int,
    pixel: int,
    *,
    object_ids: Sequence[int],
    requested_pairs: set[tuple[int, int]],
) -> dict[tuple[int, int], DecodedStampRecord]:
    """Read and decode requested cutout stamps for one HEALPix region.

    Filters ``region_{order}_{pixel}_stamps.parquet`` by ``object_ids``, matches
    ``(object_id, stamp_id)`` keys before extracting or decoding binary planes,
    and attaches shared read-only PSF arrays loaded from
    ``region_{order}_{pixel}_psfs.parquet``.

    Parameters
    ----------
    stage_dir : pathlib.Path
        Directory holding the region stamp and PSF Parquet files.
    order : int
        HEALPix order of the target region.
    pixel : int
        HEALPix pixel index of the target region.
    object_ids : sequence of int
        Parent catalog object IDs used for Parquet row-group pushdown.
    requested_pairs : set of (int, int)
        Exact ``(object_id, stamp_id)`` keys to decode and return.

    Returns
    -------
    dict of (int, int) to DecodedStampRecord
        Decoded stamp records keyed by ``(object_id, stamp_id)``. Returns an
        empty dict if ``object_ids`` or ``requested_pairs`` is empty or no rows
        match.

    Raises
    ------
    ValueError
        If required schema metadata is missing or declares an unsupported dtype
        or endianness.
    """
    if not object_ids or not requested_pairs:
        return {}

    psfs_path, stamps_path = _region_stamp_paths(stage_dir, order, pixel)
    table = pq.read_table(
        stamps_path,
        filters=[("object_id", "in", sorted(set(object_ids)))],
    )
    if table.num_rows == 0:
        return {}

    oids = table.column("object_id").to_pylist()
    sids = table.column("stamp_id").to_pylist()
    matched_indices = [
        idx
        for idx, (oid, sid) in enumerate(zip(oids, sids, strict=True))
        if (int(oid), int(sid)) in requested_pairs
    ]
    if not matched_indices:
        return {}

    if len(matched_indices) < table.num_rows:
        table = table.take(pa.array(matched_indices, type=pa.int64()))

    flux_dtype, var_dtype = _read_stamp_metadata(table.schema)
    psf_map = _load_psf_map(psfs_path)
    return _decode_matched_stamps(table, psf_map, flux_dtype, var_dtype)
