"""Deterministic ``stamp_id`` hashing and compact flux/variance cutout codecs.

This module intentionally depends only on the Python standard library, NumPy,
and ``emulynx.hats_io.canonicalize_sky_coords`` so stamp readers never import
optional ``[images]`` dependencies.
"""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np
from numpy.typing import NDArray

from ..hats_io import canonicalize_sky_coords

__all__ = [
    "compute_stamp_id",
    "decode_flux_plane",
    "decode_var_plane",
    "encode_flux_plane",
    "encode_var_plane",
]

_STAMP_ID_DOMAIN: bytes = b"emulynx.stamp_id"
_TAG_FORCED_SKY: int = 0
_TAG_DET_PEAK_PX: int = 1
_TAG_DET_GLOBAL_XY: int = 2
_GLOBAL_XY_SCALE: float = 1e6
_INT16_MAX_ABS: float = 32767.0
_FLOAT16_MAX_SAFE: float = 65000.0
_INT63_MASK: int = 0x7FFF_FFFF_FFFF_FFFF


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
