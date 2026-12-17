"""Stateless keyed random sampler, PSF width helper, and tangent-plane geometry."""

from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

__all__ = [
    "FWHM_TO_SIGMA",
    "LATTICE_SPACING_SIGMA",
    "NOISE_FIELD_DRAW_NAME",
    "RESERVED_DRAW_NAME_PREFIXES",
    "TAPER_INNER_SIGMA",
    "TAPER_OUTER_SIGMA",
    "KeyedSampler",
    "NoiseFieldSample",
    "assign_draw_slots",
    "check_psf_sigma_compatibility",
    "compute_psf_sigma",
    "seed_from_rng",
    "sky_to_tangent",
    "tangent_to_sky",
]

FWHM_TO_SIGMA: float = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
"""Exact Gaussian conversion factor from FWHM to standard deviation ``sigma``."""

LATTICE_SPACING_SIGMA: float = 0.75
"""Tangent-plane noise lattice spacing in units of PSF ``sigma``."""

TAPER_INNER_SIGMA: float = 4.0
"""Inner radius [units of ``sigma``] where the C2 cutoff taper begins."""

TAPER_OUTER_SIGMA: float = 5.0
"""Outer cutoff radius [units of ``sigma``] where the C2 taper reaches zero."""

RESERVED_DRAW_NAME_PREFIXES: tuple[str, ...] = ("emulynx.", "_")
"""Draw-name prefixes reserved for ``emulynx`` framework and shipped stages."""

NOISE_FIELD_DRAW_NAME: str = "emulynx.noise_field"
"""Reserved draw name used by the continuous tabular visit noise field."""

_ARCSEC_PER_RAD: float = 180.0 * 3600.0 / math.pi
_RAD_PER_ARCSEC: float = math.pi / (180.0 * 3600.0)
_COS_C_MIN: float = 1e-12

_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1
_UINT64_SIGN_BIT: np.uint64 = np.uint64(1 << 63)

_GOLDEN: np.uint64 = np.uint64(0x9E3779B97F4A7C15)
_MIX_MUL1: np.uint64 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_MUL2: np.uint64 = np.uint64(0x94D049BB133111EB)
_INV_2_52: float = math.ldexp(1.0, -52)
_INV_2_53: float = math.ldexp(1.0, -53)

# Exact split-domain integral normalization:
# I_w2 = pi * (1 - exp(-16)) + 2*pi * int_4^5 u * exp(-u^2) * t(u - 4)^2 du = 3.1415926253299133
# Z_0 = sqrt(I_w2) / 0.75 = 2.363271790578068
_NOISE_FIELD_NORM: float = 2.363271790578068
_NOISE_FIELD_CHUNK_SIZE: int = 1024
_MAX_LATTICE_COORD: float = 1e15


def _build_lattice_stencil() -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Build canonically sorted lattice offsets covering every point with ``r < 5 * sigma``.

    Returns
    -------
    di, dj : tuple of numpy.ndarray of int64
        1D arrays of equal length (169 offsets for ``LATTICE_SPACING_SIGMA = 0.75``
        and ``TAPER_OUTER_SIGMA = 5.0``) giving the integer lattice index offsets in
        canonical lexicographical ``(di, dj)`` order.
    """
    max_step = int(math.floor((TAPER_OUTER_SIGMA + 0.5 * LATTICE_SPACING_SIGMA) / LATTICE_SPACING_SIGMA))
    di_list: list[int] = []
    dj_list: list[int] = []
    for di in range(-max_step, max_step + 1):
        min_dx = max(0.0, abs(di) - 0.5) * LATTICE_SPACING_SIGMA
        for dj in range(-max_step, max_step + 1):
            min_dy = max(0.0, abs(dj) - 0.5) * LATTICE_SPACING_SIGMA
            if math.hypot(min_dx, min_dy) < TAPER_OUTER_SIGMA:
                di_list.append(di)
                dj_list.append(dj)
    return np.array(di_list, dtype=np.int64), np.array(dj_list, dtype=np.int64)


_STENCIL_DI, _STENCIL_DJ = _build_lattice_stencil()


@dataclass(frozen=True)
class NoiseFieldSample:
    """Continuous visit noise field value, gradient, and Hessian on the tangent plane.

    All arrays share the NumPy broadcast shape of the input query coordinates.

    Attributes
    ----------
    value : numpy.ndarray of float64
        Unit-variance noise field ``n(x, y)`` [dimensionless].
    dx, dy : numpy.ndarray of float64
        First spatial derivatives ``dn/dx``, ``dn/dy`` [arcsec^-1] (``+x`` East, ``+y`` North).
    dxx, dyy, dxy : numpy.ndarray of float64
        Second spatial derivatives ``d^2n/dx^2``, ``d^2n/dy^2``, ``d^2n/dxdy`` [arcsec^-2].
    """

    value: NDArray[np.float64]
    dx: NDArray[np.float64]
    dy: NDArray[np.float64]
    dxx: NDArray[np.float64]
    dyy: NDArray[np.float64]
    dxy: NDArray[np.float64]


def _taper_weights_and_derivatives(
    dx_tilde: NDArray[np.float64],
    dy_tilde: NDArray[np.float64],
    *,
    compute_derivatives: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Evaluate C2-tapered Gaussian PSF weights and dimensionless derivatives.

    Computes ``w(dx_tilde, dy_tilde) = exp(-r^2 / 2) * t(r)`` where ``t(r)`` is ``1``
    for ``r <= 4``, a quintic C2 Hermite smootherstep on ``(4, 5)``, and ``0`` for
    ``r >= 5``. All coordinates and outputs are dimensionless (in units of PSF
    ``sigma``).

    Parameters
    ----------
    dx_tilde, dy_tilde : numpy.ndarray of float64
        Dimensionless offsets ``(x - x_i) / sigma`` and ``(y - y_j) / sigma``
        [units of ``sigma``] with identical broadcastable shapes.
    compute_derivatives : bool
        If True, also compute first and second partial derivatives with respect to
        ``dx_tilde`` and ``dy_tilde``.

    Returns
    -------
    w : numpy.ndarray of float64
        Tapered Gaussian kernel weights [dimensionless].
    wx, wy : numpy.ndarray of float64 or None
        First dimensionless partial derivatives ``dw/dx_tilde``, ``dw/dy_tilde``,
        or ``None`` when ``compute_derivatives`` is False.
    wxx, wyy, wxy : numpy.ndarray of float64 or None
        Second dimensionless partial derivatives ``d^2w/dx_tilde^2``,
        ``d^2w/dy_tilde^2``, ``d^2w/(dx_tilde dy_tilde)``, or ``None`` when
        ``compute_derivatives`` is False.
    """
    r2 = dx_tilde * dx_tilde + dy_tilde * dy_tilde
    r = np.sqrt(r2)
    in_taper = (r > TAPER_INNER_SIGMA) & (r < TAPER_OUTER_SIGMA)
    has_taper = bool(np.any(in_taper))

    t = np.where(r <= TAPER_INNER_SIGMA, 1.0, 0.0)
    g = np.where(r < TAPER_OUTER_SIGMA, np.exp(-0.5 * r2), 0.0)

    if not compute_derivatives:
        if has_taper:
            s = r[in_taper] - TAPER_INNER_SIGMA
            s2 = s * s
            s3 = s2 * s
            t[in_taper] = 1.0 - 10.0 * s3 + 15.0 * s3 * s - 6.0 * s3 * s2
        return g * t, None, None, None, None, None

    tp = np.zeros_like(r)
    tpp = np.zeros_like(r)
    inv_r = np.zeros_like(r)
    if has_taper:
        r_taper = r[in_taper]
        s = r_taper - TAPER_INNER_SIGMA
        s2 = s * s
        s3 = s2 * s
        one_minus_s = 1.0 - s
        t[in_taper] = 1.0 - 10.0 * s3 + 15.0 * s3 * s - 6.0 * s3 * s2
        tp[in_taper] = -30.0 * s2 * (one_minus_s * one_minus_s)
        tpp[in_taper] = -60.0 * s * one_minus_s * (1.0 - 2.0 * s)
        inv_r[in_taper] = 1.0 / r_taper

    w = g * t
    inv_r2 = inv_r * inv_r
    coeff_a = g * (-t + tp * inv_r)
    coeff_b = g * (t + (-2.0 * r * tp + tpp - tp * inv_r) * inv_r2)

    wx = coeff_a * dx_tilde
    wy = coeff_a * dy_tilde
    wxx = coeff_a + coeff_b * (dx_tilde * dx_tilde)
    wyy = coeff_a + coeff_b * (dy_tilde * dy_tilde)
    wxy = coeff_b * (dx_tilde * dy_tilde)
    return w, wx, wy, wxx, wyy, wxy


def seed_from_rng(
    rng: int | np.integer[Any] | np.random.Generator | None = None,
) -> int:
    """Normalize an RNG or integer seed into a non-negative integer master seed.

    Parameters
    ----------
    rng : int, numpy.integer, numpy.random.Generator, or None, optional
        Source of randomness. Non-negative integers pass through idempotently;
        ``Generator`` instances draw one 64-bit unsigned integer; ``None`` draws
        a fresh 64-bit unsigned integer from OS entropy.

    Returns
    -------
    int
        Non-negative Python integer master seed.

    Raises
    ------
    TypeError
        If ``rng`` is a boolean or an unsupported type.
    ValueError
        If ``rng`` is a negative integer.
    """
    if rng is None:
        return int(np.random.default_rng().integers(0, 1 << 64, dtype=np.uint64))
    if isinstance(rng, np.random.Generator):
        return int(rng.integers(0, 1 << 64, dtype=np.uint64))
    if isinstance(rng, bool | np.bool_):
        raise TypeError("rng seed must be an integer, Generator, or None, not bool.")
    if isinstance(rng, int | np.integer):
        seed_int = int(rng)
        if seed_int < 0:
            raise ValueError(f"Master seed must be non-negative, got {seed_int}.")
        return seed_int
    raise TypeError(f"Unsupported rng type: {type(rng).__name__}.")


@functools.lru_cache(maxsize=1024)
def _header_hash(seed: int, survey_name: str, draw_name: str, n_coords: int) -> np.uint64:
    """Hash scalar stream metadata into a domain-separated 64-bit unsigned starting state.

    Uses length-prefixed UTF-8 BLAKE2b (8-byte little-endian digest) so distinct
    ``(seed, survey_name, draw_name, n_coords)`` tuples cannot collide by concatenation.

    Parameters
    ----------
    seed : int
        Non-negative integer master seed.
    survey_name : str
        Survey identifier mixed into the stream key.
    draw_name : str
        Draw stream identifier mixed into the stream key.
    n_coords : int
        Total number of integer coordinate arguments including ``obs_idx``.

    Returns
    -------
    numpy.uint64
        Domain-separated initial 64-bit hash state.
    """
    hasher = hashlib.blake2b(digest_size=8)
    for part in ("emulynx-keyed-sampler", str(seed), survey_name, draw_name, str(n_coords)):
        encoded = part.encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "little"))
        hasher.update(encoded)
    return np.uint64(int.from_bytes(hasher.digest(), "little"))


def _mix64_inplace(z: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Apply Stafford Mix13 (SplitMix64 finalizer) in place to a ``uint64`` array.

    Parameters
    ----------
    z : numpy.ndarray of uint64
        Mutable array of 64-bit unsigned states updated in place.

    Returns
    -------
    numpy.ndarray of uint64
        The mutated input array ``z`` after applying the bijective Mix13 finalizer.
    """
    z ^= z >> np.uint64(30)
    z *= _MIX_MUL1
    z ^= z >> np.uint64(27)
    z *= _MIX_MUL2
    z ^= z >> np.uint64(31)
    return z


def _mix64_scalar(z: np.uint64) -> np.uint64:
    """Apply Stafford Mix13 (SplitMix64 finalizer) to a scalar ``uint64`` value.

    Parameters
    ----------
    z : numpy.uint64
        Input 64-bit unsigned integer state.

    Returns
    -------
    numpy.uint64
        Mixed 64-bit unsigned integer state.
    """
    z = np.uint64(z ^ (z >> np.uint64(30))) * _MIX_MUL1
    z = np.uint64(z ^ (z >> np.uint64(27))) * _MIX_MUL2
    return np.uint64(z ^ (z >> np.uint64(31)))


def _u64_to_uniform(h: NDArray[np.uint64]) -> NDArray[np.float64]:
    """Map ``uint64`` hashes uniformly into ``float64`` ``[0.0, 1.0)`` using top 53 bits.

    Parameters
    ----------
    h : numpy.ndarray of uint64
        Array (including 0D arrays) of 64-bit unsigned hash values.

    Returns
    -------
    numpy.ndarray of float64
        Uniform draws in ``[0.0, 1.0)`` with the same shape as ``h``.
    """
    return np.asarray((h >> np.uint64(11)).astype(np.float64) * _INV_2_53, dtype=np.float64)


def _u64_to_normal(h: NDArray[np.uint64]) -> NDArray[np.float64]:
    """Map ``uint64`` hashes to finite symmetric standard normals using exact top 52 bits.

    Uses ``u = ((h >> 12) + 0.5) * 2^-52`` followed by ``scipy.special.ndtri(u)`` so
    extreme endpoints are finite and exact opposites (``+-8.209536151601387``).

    Parameters
    ----------
    h : numpy.ndarray of uint64
        Array (including 0D arrays) of 64-bit unsigned hash values.

    Returns
    -------
    numpy.ndarray of float64
        Standard normal draws ``N(0, 1)`` with the same shape as ``h``.
    """
    u = ((h >> np.uint64(12)).astype(np.float64) + 0.5) * _INV_2_52
    return np.asarray(ndtri(u), dtype=np.float64)


def _as_int64_array(value: ArrayLike, *, name: str) -> NDArray[np.int64]:
    """Validate and convert an integer scalar or array-like into a C-contiguous ``int64`` array.

    Parameters
    ----------
    value : array-like of int
        Integer scalar, sequence, or NumPy array (any endianness) whose elements lie in
        ``[-2**63, 2**63 - 1]``.
    name : str
        Argument name included in validation error messages.

    Returns
    -------
    numpy.ndarray of int64
        Native-endian, C-contiguous signed 64-bit integer array preserving input shape
        (0D for scalar inputs).

    Raises
    ------
    TypeError
        If ``value`` is a boolean or contains non-integer elements.
    OverflowError
        If any integer value falls outside the signed 64-bit range ``[-2**63, 2**63 - 1]``.
    """
    if isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be integer-valued, not bool.")
    if isinstance(value, int):
        if value < _INT64_MIN or value > _INT64_MAX:
            raise OverflowError(f"{name} value {value} is outside signed int64 range.")
        return np.asarray(value, dtype=np.int64)
    if isinstance(value, list | tuple) and len(value) == 0:
        return np.empty(0, dtype=np.int64)

    arr = np.asarray(value)
    if arr.dtype == np.bool_:
        raise TypeError(f"{name} must be integer-valued, not bool.")
    if arr.dtype == object:
        flat_vals = arr.ravel().tolist()
        for item in flat_vals:
            if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
                raise TypeError(f"{name} must contain only integers, got {type(item).__name__}.")
            ival = int(item)
            if ival < _INT64_MIN or ival > _INT64_MAX:
                raise OverflowError(f"{name} value {ival} is outside signed int64 range.")
        return np.array(arr, dtype=np.int64, order="C")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype, got {arr.dtype}.")
    if (
        arr.dtype.kind == "u"
        and arr.dtype.itemsize >= 8
        and arr.size > 0
        and bool(np.any(arr.astype(np.uint64, copy=False) >= _UINT64_SIGN_BIT))
    ):
        raise OverflowError(f"{name} contains unsigned integer values outside signed int64 range.")
    return np.array(arr, dtype=np.int64, order="C", copy=None)


def _validate_draw_name(draw_name: str, *, require_reserved: bool) -> None:
    """Validate public or package-internal draw names against reserved prefixes.

    Parameters
    ----------
    draw_name : str
        Non-empty draw identifier string.
    require_reserved : bool
        If True, require ``draw_name`` to begin with one of
        ``RESERVED_DRAW_NAME_PREFIXES`` (internal package draws). If False, reject
        reserved prefixes (public user stage draws).

    Raises
    ------
    ValueError
        If ``draw_name`` is empty/whitespace, non-string, or violates the prefix policy.
    """
    if not isinstance(draw_name, str) or not draw_name.strip():
        raise ValueError("draw_name must be a non-empty, non-whitespace string.")
    is_reserved = draw_name.startswith(RESERVED_DRAW_NAME_PREFIXES)
    if require_reserved and not is_reserved:
        raise ValueError(
            f"Internal draw_name {draw_name!r} must start with one of the reserved prefixes "
            f"{RESERVED_DRAW_NAME_PREFIXES}."
        )
    if not require_reserved and is_reserved:
        raise ValueError(f"draw_name {draw_name!r} uses a reserved prefix in {RESERVED_DRAW_NAME_PREFIXES}.")


def compute_psf_sigma(obstable: ObsTable, obs_idx: ArrayLike) -> NDArray[np.float64]:
    """Compute equal-effective-area Gaussian PSF width ``sigma`` [arcsec] for visits.

    Checks ``"psf_footprint" in obstable`` first (requiring ``"pixel_scale"``), then falls
    back to ``"seeing" * FWHM_TO_SIGMA``.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table.
    obs_idx : 1D array-like of int
        Row indices into ``obstable``.

    Returns
    -------
    numpy.ndarray of float64
        Gaussian PSF widths ``sigma`` in arcseconds (same length as ``obs_idx``).

    Raises
    ------
    TypeError
        If ``obs_idx`` contains booleans or non-integer values.
    OverflowError
        If ``obs_idx`` contains integers outside signed ``int64`` range.
    ValueError
        If ``obs_idx`` is not 1D or out of bounds ``[0, len(obstable))``, if ``obstable``
        lacks both ``('psf_footprint', 'pixel_scale')`` and ``'seeing'``, or if any
        retrieved PSF width metadata is non-finite or non-positive.
    """
    idx = _as_int64_array(obs_idx, name="obs_idx")
    if idx.ndim != 1:
        raise ValueError(f"obs_idx must be 1D, got shape {idx.shape}.")
    n_obs = len(obstable)
    if idx.size > 0 and (int(np.min(idx)) < 0 or int(np.max(idx)) >= n_obs):
        raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")

    has_footprint = "psf_footprint" in obstable
    has_pixel_scale = "pixel_scale" in obstable
    has_seeing = "seeing" in obstable

    if has_footprint:
        if not has_pixel_scale:
            raise ValueError(
                "ObsTable has 'psf_footprint' but is missing 'pixel_scale' needed to compute PSF sigma."
            )
        if idx.size == 0:
            return np.empty(0, dtype=np.float64)
        area = np.asarray(obstable.get_value_per_row("psf_footprint", indices=idx), dtype=np.float64)
        scale = np.asarray(obstable.get_value_per_row("pixel_scale", indices=idx), dtype=np.float64)
        if not (np.all(np.isfinite(area)) and np.all(np.isfinite(scale))):
            raise ValueError("ObsTable 'psf_footprint' and 'pixel_scale' values must be finite.")
        if not (np.all(area > 0.0) and np.all(scale > 0.0)):
            raise ValueError("ObsTable 'psf_footprint' and 'pixel_scale' values must be strictly positive.")
        return np.asarray(scale * np.sqrt(area / (4.0 * np.pi)), dtype=np.float64)

    if has_seeing:
        if idx.size == 0:
            return np.empty(0, dtype=np.float64)
        fwhm = np.asarray(obstable.get_value_per_row("seeing", indices=idx), dtype=np.float64)
        if not np.all(np.isfinite(fwhm)):
            raise ValueError("ObsTable 'seeing' values must be finite.")
        if not np.all(fwhm > 0.0):
            raise ValueError("ObsTable 'seeing' values must be strictly positive.")
        return np.asarray(fwhm * FWHM_TO_SIGMA, dtype=np.float64)

    raise ValueError(
        "ObsTable must provide either ('psf_footprint' and 'pixel_scale') or 'seeing' to compute PSF sigma."
    )


def check_psf_sigma_compatibility(obstable: ObsTable) -> None:
    """Verify that ``obstable`` provides valid PSF width metadata for all visits.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table to validate.

    Raises
    ------
    ValueError
        If ``obstable`` lacks required PSF metadata columns or contains non-finite
        or non-positive values in any visit.
    """
    all_idx = np.arange(len(obstable), dtype=np.int64)
    compute_psf_sigma(obstable, all_idx)


def sky_to_tangent(
    ra_deg: ArrayLike,
    dec_deg: ArrayLike,
    ra0_deg: ArrayLike,
    dec0_deg: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project sky coordinates onto the gnomonic (TAN) tangent plane.

    Parameters
    ----------
    ra_deg, dec_deg : array-like of float
        Target sky coordinates in degrees (``dec_deg`` in ``[-90, 90]``).
    ra0_deg, dec0_deg : array-like of float
        Tangent-point sky coordinates in degrees (``dec0_deg`` in ``[-90, 90]``).

    Returns
    -------
    x_arcsec, y_arcsec : tuple of numpy.ndarray of float64
        Tangent-plane offsets in arcseconds with ``+x`` East (+RA) and ``+y`` North (+Dec),
        matching the NumPy broadcast shape of all inputs.

    Raises
    ------
    ValueError
        If any coordinate is non-finite, any declination falls outside ``[-90, 90]`` deg,
        or any target lies at or beyond 90 degrees from the tangent pointing
        (``cos(c) <= 1e-12``).
    """
    ra, dec, ra0, dec0 = np.broadcast_arrays(
        np.asarray(ra_deg, dtype=np.float64),
        np.asarray(dec_deg, dtype=np.float64),
        np.asarray(ra0_deg, dtype=np.float64),
        np.asarray(dec0_deg, dtype=np.float64),
    )
    if not (
        np.all(np.isfinite(ra))
        and np.all(np.isfinite(dec))
        and np.all(np.isfinite(ra0))
        and np.all(np.isfinite(dec0))
    ):
        raise ValueError("sky_to_tangent coordinates must be finite.")
    if np.any((dec < -90.0) | (dec > 90.0)) or np.any((dec0 < -90.0) | (dec0 > 90.0)):
        raise ValueError("sky_to_tangent dec coordinates must lie in [-90, 90] degrees.")

    dra_deg = ra - ra0
    dra_deg = dra_deg - 360.0 * np.round(dra_deg / 360.0)
    dra_deg = np.where(dra_deg == 0.0, 0.0, dra_deg)

    da = np.deg2rad(dra_deg)
    d_rad = np.deg2rad(dec)
    d0_rad = np.deg2rad(dec0)

    sin_d, cos_d = np.sin(d_rad), np.cos(d_rad)
    sin_d0, cos_d0 = np.sin(d0_rad), np.cos(d0_rad)
    cos_da = np.cos(da)

    cos_c = sin_d0 * sin_d + cos_d0 * cos_d * cos_da
    if np.any(cos_c <= _COS_C_MIN):
        raise ValueError(
            "Target sky coordinate lies at or beyond 90 degrees from the tangent pointing (cos_c <= 1e-12)."
        )

    x = _ARCSEC_PER_RAD * (cos_d * np.sin(da)) / cos_c
    y = _ARCSEC_PER_RAD * (cos_d0 * sin_d - sin_d0 * cos_d * cos_da) / cos_c
    x = np.where(x == 0.0, 0.0, x)
    y = np.where(y == 0.0, 0.0, y)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def tangent_to_sky(
    x_arcsec: ArrayLike,
    y_arcsec: ArrayLike,
    ra0_deg: ArrayLike,
    dec0_deg: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert gnomonic (TAN) tangent-plane coordinates back to sky ``(ra, dec)`` [deg].

    Uses the branch-free ``atan2`` formulation for full precision near ``dec = +-90 deg``
    and wraps returned ``ra`` strictly into ``[0.0, 360.0)``.

    Parameters
    ----------
    x_arcsec, y_arcsec : array-like of float
        Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North).
    ra0_deg, dec0_deg : array-like of float
        Tangent-point sky coordinates in degrees (``dec0_deg`` in ``[-90, 90]``).

    Returns
    -------
    ra_deg, dec_deg : tuple of numpy.ndarray of float64
        Sky coordinates in degrees with ``ra_deg in [0.0, 360.0)`` and
        ``dec_deg in [-90.0, 90.0]``, matching the NumPy broadcast shape of all inputs.

    Raises
    ------
    ValueError
        If any input coordinate is non-finite or ``dec0_deg`` falls outside
        ``[-90, 90]`` deg.
    """
    x, y, ra0, dec0 = np.broadcast_arrays(
        np.asarray(x_arcsec, dtype=np.float64),
        np.asarray(y_arcsec, dtype=np.float64),
        np.asarray(ra0_deg, dtype=np.float64),
        np.asarray(dec0_deg, dtype=np.float64),
    )
    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(ra0))
        and np.all(np.isfinite(dec0))
    ):
        raise ValueError("tangent_to_sky coordinates must be finite.")
    if np.any((dec0 < -90.0) | (dec0 > 90.0)):
        raise ValueError("tangent_to_sky dec0 coordinates must lie in [-90, 90] degrees.")

    xi = x * _RAD_PER_ARCSEC
    eta = y * _RAD_PER_ARCSEC
    a0_rad = np.deg2rad(ra0)
    d0_rad = np.deg2rad(dec0)
    sin_d0, cos_d0 = np.sin(d0_rad), np.cos(d0_rad)

    num_dec = sin_d0 + eta * cos_d0
    denom_ra = cos_d0 - eta * sin_d0
    den_dec = np.hypot(xi, denom_ra)

    dec_out = np.rad2deg(np.arctan2(num_dec, den_dec))
    dec_out = np.clip(dec_out, -90.0, 90.0)

    ra_out = np.rad2deg(a0_rad + np.arctan2(xi, denom_ra)) % 360.0
    ra_out = np.where(ra_out >= 360.0, 0.0, ra_out)
    ra_out = np.where(ra_out == 0.0, 0.0, ra_out)
    return np.asarray(ra_out, dtype=np.float64), np.asarray(dec_out, dtype=np.float64)


def assign_draw_slots(
    cell_i: ArrayLike,
    cell_j: ArrayLike,
    x: ArrayLike,
    y: ArrayLike,
) -> NDArray[np.int64]:
    """Assign deterministic collision-disambiguation slot indices per lattice cell.

    Parameters
    ----------
    cell_i, cell_j : 1D array-like of int
        Lattice cell indices for each candidate peak in a visit.
    x, y : 1D array-like of float
        Tangent-plane coordinates in arcseconds for each candidate peak.

    Returns
    -------
    numpy.ndarray of int64
        Slot index per candidate (``0`` for non-colliding cells; ``0, 1, ...`` ordered
        by ascending ``(x, y)`` within each colliding cell, invariant to input order).

    Raises
    ------
    TypeError
        If ``cell_i`` or ``cell_j`` contains booleans or non-integer values.
    OverflowError
        If ``cell_i`` or ``cell_j`` contains integers outside signed ``int64`` range.
    ValueError
        If inputs are not all 1D with matching lengths, if ``x`` or ``y`` contains
        non-finite values, or if duplicate ``(cell_i, cell_j, x, y)`` tuples exist.
    """
    ci = _as_int64_array(cell_i, name="cell_i")
    cj = _as_int64_array(cell_j, name="cell_j")
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if ci.ndim != 1 or cj.ndim != 1 or x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("assign_draw_slots inputs must all be 1D.")
    n = ci.shape[0]
    if not (cj.shape[0] == n and x_arr.shape[0] == n and y_arr.shape[0] == n):
        raise ValueError("assign_draw_slots inputs must have identical lengths.")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("assign_draw_slots x and y coordinates must be finite.")

    # Lexicographical order by (cell_i, cell_j, x, y) so slot assignment is permutation-invariant.
    order = np.lexsort((y_arr, x_arr, cj, ci))
    ci_s = ci[order]
    cj_s = cj[order]
    x_s = x_arr[order]
    y_s = y_arr[order]

    same_cell = (ci_s[1:] == ci_s[:-1]) & (cj_s[1:] == cj_s[:-1])
    if bool(np.any(same_cell & (x_s[1:] == x_s[:-1]) & (y_s[1:] == y_s[:-1]))):
        raise ValueError("Duplicate (cell_i, cell_j, x, y) candidate coordinates detected.")

    slots_sorted = np.zeros(n, dtype=np.int64)
    if bool(np.any(same_cell)):
        # Compute 0-based position within each contiguous run of equal (cell_i, cell_j).
        run_starts = np.empty(n, dtype=np.bool_)
        run_starts[0] = True
        run_starts[1:] = ~same_cell
        run_ids = np.cumsum(run_starts) - 1
        start_positions = np.flatnonzero(run_starts)
        slots_sorted = np.arange(n, dtype=np.int64) - start_positions[run_ids]

    slots = np.empty(n, dtype=np.int64)
    slots[order] = slots_sorted
    return slots


class KeyedSampler:
    """Stateless, vectorized keyed random sampler and visit tangent-plane helper.

    Parameters
    ----------
    seed : int
        Non-negative integer master seed.
    survey_name : str
        Non-empty survey name mixed into all draw keys.
    obstable : ObsTable, optional
        Survey ``ObsTable`` providing visit pointings (``ra``, ``dec``) and PSF widths.
        Required for geometry and noise-field methods; optional for raw keyed draws.

    Raises
    ------
    TypeError
        If ``seed`` is a boolean or non-integer.
    ValueError
        If ``seed`` is negative or ``survey_name`` is empty/whitespace.
    """

    def __init__(
        self,
        seed: int,
        survey_name: str,
        obstable: ObsTable | None = None,
    ) -> None:
        if isinstance(seed, bool | np.bool_) or not isinstance(seed, int | np.integer):
            raise TypeError(f"seed must be a non-negative integer, got {type(seed).__name__}.")
        seed_int = int(seed)
        if seed_int < 0:
            raise ValueError(f"seed must be non-negative, got {seed_int}.")
        if not isinstance(survey_name, str) or not survey_name.strip():
            raise ValueError("survey_name must be a non-empty string.")
        self._seed: int = seed_int
        self._survey_name: str = survey_name
        self._obstable: ObsTable | None = obstable

    @classmethod
    def from_rng(
        cls,
        rng: int | np.integer[Any] | np.random.Generator | None,
        survey_name: str,
        obstable: ObsTable | None = None,
    ) -> KeyedSampler:
        """Construct a ``KeyedSampler`` by normalizing ``rng`` via :func:`seed_from_rng`.

        Parameters
        ----------
        rng : int, numpy.integer, numpy.random.Generator, or None
            Master seed source normalized with :func:`seed_from_rng`.
        survey_name : str
            Non-empty survey name mixed into all draw keys.
        obstable : ObsTable, optional
            Survey ``ObsTable`` providing visit pointings and PSF widths.

        Returns
        -------
        KeyedSampler
            New stateless sampler bound to the normalized seed and survey metadata.

        Raises
        ------
        TypeError
            If ``rng`` is a boolean or unsupported type.
        ValueError
            If ``rng`` is a negative integer or ``survey_name`` is empty/whitespace.
        """
        return cls(seed=seed_from_rng(rng), survey_name=survey_name, obstable=obstable)

    @property
    def seed(self) -> int:
        """Return the immutable non-negative integer master seed.

        Returns
        -------
        int
            Non-negative master seed mixed into all keyed draws.
        """
        return self._seed

    @property
    def survey_name(self) -> str:
        """Return the survey name mixed into all draw keys.

        Returns
        -------
        str
            Non-empty survey identifier string.
        """
        return self._survey_name

    @property
    def obstable(self) -> ObsTable | None:
        """Return the attached survey ``ObsTable``, if any.

        Returns
        -------
        ObsTable or None
            Attached observation table, or ``None`` if constructed without one.
        """
        return self._obstable

    def _require_obstable(self) -> ObsTable:
        """Return the attached ``ObsTable`` or raise if none was provided.

        Returns
        -------
        ObsTable
            Attached survey observation table.

        Raises
        ------
        ValueError
            If this sampler was initialized with ``obstable=None``.
        """
        if self._obstable is None:
            raise ValueError("KeyedSampler requires an ObsTable for geometry and noise-field operations.")
        return self._obstable

    def _hash_coords(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.uint64]:
        """Compute vectorized ``uint64`` hashes for ``(obs_idx, *coords)``.

        Parameters
        ----------
        draw_name : str
            Validated draw stream identifier mixed into the header hash.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Zero or more signed 64-bit integer coordinate arrays broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of uint64
            Deterministic 64-bit unsigned hashes with the NumPy broadcast shape
            (0D ``np.ndarray`` when all inputs are scalar).

        Raises
        ------
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integers.
        OverflowError
            If ``obs_idx`` or any coordinate contains integers outside signed ``int64`` range.
        ValueError
            If any ``obs_idx`` value is negative or inputs cannot be broadcast together.
        """
        obs_arr = _as_int64_array(obs_idx, name="obs_idx")
        if obs_arr.size > 0 and int(np.min(obs_arr)) < 0:
            raise ValueError("obs_idx values must be non-negative.")

        coord_arrays = [_as_int64_array(c, name=f"coord[{i}]") for i, c in enumerate(coords)]
        all_arrays = [obs_arr, *coord_arrays]
        n_coords = len(all_arrays)
        h0 = _header_hash(self._seed, self._survey_name, draw_name, n_coords)

        broadcasted = np.broadcast_arrays(*all_arrays)
        shape = broadcasted[0].shape

        with np.errstate(over="ignore"):
            if obs_arr.ndim == 0 and len(coord_arrays) > 0:
                obs_u64 = np.uint64(int(obs_arr.item()) & 0xFFFFFFFFFFFFFFFF)
                h_start = _mix64_scalar(np.uint64(h0 + obs_u64 * _GOLDEN + _GOLDEN))
                h = np.full(shape, h_start, dtype=np.uint64)
                rest = broadcasted[1:]
            else:
                h = np.full(shape, h0, dtype=np.uint64)
                rest = broadcasted

            for arr in rest:
                c_u64 = np.array(arr, dtype=np.int64, order="C", copy=None).view(np.uint64)
                h += c_u64 * _GOLDEN + _GOLDEN
                _mix64_inplace(h)

        return h

    def seeds(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.uint64]:
        """Draw deterministic vectorized ``uint64`` integer seeds for public user stages.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier not starting with a reserved prefix in
            ``RESERVED_DRAW_NAME_PREFIXES``.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of uint64
            Deterministic 64-bit unsigned integer seeds with the NumPy broadcast shape
            (0D ``np.ndarray`` when all inputs are scalar).

        Raises
        ------
        ValueError
            If ``draw_name`` is empty/whitespace or uses a reserved prefix, if any
            ``obs_idx`` is negative, or if coordinate shapes cannot broadcast.
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integer values.
        OverflowError
            If any integer coordinate lies outside signed ``int64`` range.
        """
        _validate_draw_name(draw_name, require_reserved=False)
        return self._hash_coords(draw_name, obs_idx, *coords)

    def uniform(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic vectorized ``Uniform[0, 1)`` floats for public user stages.

        Uses the top 53 bits of :meth:`seeds` mapped to ``[0.0, 1.0)`` with exact
        ``2^-53`` spacing.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier not starting with a reserved prefix in
            ``RESERVED_DRAW_NAME_PREFIXES``.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of float64
            Uniform random draws in ``[0.0, 1.0)`` with the NumPy broadcast shape
            (0D ``np.ndarray`` when all inputs are scalar).

        Raises
        ------
        ValueError
            If ``draw_name`` is invalid or reserved, if any ``obs_idx`` is negative,
            or if coordinate shapes cannot broadcast.
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integer values.
        OverflowError
            If any integer coordinate lies outside signed ``int64`` range.
        """
        return _u64_to_uniform(self.seeds(draw_name, obs_idx, *coords))

    def normal(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic vectorized ``Normal(0, 1)`` floats for public user stages.

        Maps the top 52 bits of :meth:`seeds` via ``ndtri((k + 0.5) * 2^-52)`` for
        exact symmetry and guaranteed finite values.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier not starting with a reserved prefix in
            ``RESERVED_DRAW_NAME_PREFIXES``.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of float64
            Standard normal draws ``N(0, 1)`` with the NumPy broadcast shape
            (0D ``np.ndarray`` when all inputs are scalar).

        Raises
        ------
        ValueError
            If ``draw_name`` is invalid or reserved, if any ``obs_idx`` is negative,
            or if coordinate shapes cannot broadcast.
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integer values.
        OverflowError
            If any integer coordinate lies outside signed ``int64`` range.
        """
        return _u64_to_normal(self.seeds(draw_name, obs_idx, *coords))

    def _seeds(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.uint64]:
        """Draw deterministic ``uint64`` seeds for package-internal reserved streams.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier starting with a prefix in
            ``RESERVED_DRAW_NAME_PREFIXES``.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of uint64
            Deterministic 64-bit unsigned integer seeds with the NumPy broadcast shape.

        Raises
        ------
        ValueError
            If ``draw_name`` does not use a reserved prefix, if any ``obs_idx`` is
            negative, or if coordinate shapes cannot broadcast.
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integer values.
        OverflowError
            If any integer coordinate lies outside signed ``int64`` range.
        """
        _validate_draw_name(draw_name, require_reserved=True)
        return self._hash_coords(draw_name, obs_idx, *coords)

    def _uniform(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic ``Uniform[0, 1)`` floats for package-internal reserved streams.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier starting with a prefix in
            ``RESERVED_DRAW_NAME_PREFIXES``.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of float64
            Uniform draws in ``[0.0, 1.0)`` with the NumPy broadcast shape.

        Raises
        ------
        ValueError
            If ``draw_name`` does not use a reserved prefix, if any ``obs_idx`` is
            negative, or if coordinate shapes cannot broadcast.
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integer values.
        OverflowError
            If any integer coordinate lies outside signed ``int64`` range.
        """
        return _u64_to_uniform(self._seeds(draw_name, obs_idx, *coords))

    def _normal(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic ``Normal(0, 1)`` floats for package-internal reserved streams.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier starting with a prefix in
            ``RESERVED_DRAW_NAME_PREFIXES``.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of float64
            Standard normal draws ``N(0, 1)`` with the NumPy broadcast shape.

        Raises
        ------
        ValueError
            If ``draw_name`` does not use a reserved prefix, if any ``obs_idx`` is
            negative, or if coordinate shapes cannot broadcast.
        TypeError
            If ``obs_idx`` or any coordinate contains booleans or non-integer values.
        OverflowError
            If any integer coordinate lies outside signed ``int64`` range.
        """
        return _u64_to_normal(self._seeds(draw_name, obs_idx, *coords))

    def _lookup_visit_pointings(
        self,
        obs_idx_arr: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Look up visit pointing ``(ra0, dec0)`` [deg] for an ``int64`` ``obs_idx`` array.

        Parameters
        ----------
        obs_idx_arr : numpy.ndarray of int64
            Visit row indices into the attached ``ObsTable``.

        Returns
        -------
        ra0, dec0 : tuple of numpy.ndarray of float64
            Visit pointing right ascension and declination in degrees matching
            ``obs_idx_arr.shape``.

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached or any index lies outside
            ``[0, len(obstable))``.
        """
        obstable = self._require_obstable()
        n_obs = len(obstable)
        flat = obs_idx_arr.ravel()
        if flat.size == 0:
            empty = np.empty(obs_idx_arr.shape, dtype=np.float64)
            return empty, empty.copy()
        if int(np.min(flat)) < 0 or int(np.max(flat)) >= n_obs:
            raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")

        first = int(flat[0])
        if bool(np.all(flat == first)):
            idx1 = np.array([first], dtype=np.int64)
            ra0_val = float(obstable.get_value_per_row("ra", indices=idx1)[0])
            dec0_val = float(obstable.get_value_per_row("dec", indices=idx1)[0])
            ra0 = np.full(obs_idx_arr.shape, ra0_val, dtype=np.float64)
            dec0 = np.full(obs_idx_arr.shape, dec0_val, dtype=np.float64)
            return ra0, dec0

        ra0 = np.asarray(obstable.get_value_per_row("ra", indices=flat), dtype=np.float64).reshape(
            obs_idx_arr.shape
        )
        dec0 = np.asarray(obstable.get_value_per_row("dec", indices=flat), dtype=np.float64).reshape(
            obs_idx_arr.shape
        )
        return ra0, dec0

    def _lookup_visit_sigma(self, obs_idx_arr: NDArray[np.int64]) -> NDArray[np.float64]:
        """Look up Gaussian PSF width ``sigma`` [arcsec] for an ``int64`` ``obs_idx`` array.

        Parameters
        ----------
        obs_idx_arr : numpy.ndarray of int64
            Visit row indices into the attached ``ObsTable``.

        Returns
        -------
        numpy.ndarray of float64
            Gaussian PSF standard deviation ``sigma`` in arcseconds matching
            ``obs_idx_arr.shape``.

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, any index is out of bounds, or PSF width
            metadata is missing/invalid.
        """
        obstable = self._require_obstable()
        flat = obs_idx_arr.ravel()
        if flat.size == 0:
            return np.empty(obs_idx_arr.shape, dtype=np.float64)
        first = int(flat[0])
        if bool(np.all(flat == first)):
            sigma_val = float(compute_psf_sigma(obstable, np.array([first], dtype=np.int64))[0])
            return np.full(obs_idx_arr.shape, sigma_val, dtype=np.float64)
        return compute_psf_sigma(obstable, flat).reshape(obs_idx_arr.shape)

    def sky_to_tangent(
        self,
        ra: ArrayLike,
        dec: ArrayLike,
        obs_idx: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Project sky coordinates onto the gnomonic (TAN) tangent plane of visit ``obs_idx``.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky right ascension and declination in degrees
            (``dec`` in ``[-90, 90]``), broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(ra, dec)``.

        Returns
        -------
        x, y : tuple of numpy.ndarray of float64
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North) with the
            NumPy broadcast shape (0D ``np.ndarray`` for scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, any ``obs_idx`` is out of bounds, any
            coordinate is non-finite or out of range, or a target lies at or beyond
            90 degrees from the visit pointing.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        obs_arr = _as_int64_array(obs_idx, name="obs_idx")
        ra_arr, dec_arr, obs_b = np.broadcast_arrays(
            np.asarray(ra, dtype=np.float64),
            np.asarray(dec, dtype=np.float64),
            obs_arr,
        )
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        return sky_to_tangent(ra_arr, dec_arr, ra0, dec0)

    def tangent_to_sky(
        self,
        x: ArrayLike,
        y: ArrayLike,
        obs_idx: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Invert tangent-plane offsets in visit ``obs_idx`` back to sky coordinates.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North),
            broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(x, y)``.

        Returns
        -------
        ra, dec : tuple of numpy.ndarray of float64
            Sky right ascension in ``[0.0, 360.0)`` deg and declination in
            ``[-90.0, 90.0]`` deg with the NumPy broadcast shape (0D ``np.ndarray``
            for scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, any ``obs_idx`` is out of bounds, or any
            coordinate is non-finite.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        obs_arr = _as_int64_array(obs_idx, name="obs_idx")
        x_arr, y_arr, obs_b = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            obs_arr,
        )
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        return tangent_to_sky(x_arr, y_arr, ra0, dec0)

    @staticmethod
    def _checked_lattice_indices(
        u_x: NDArray[np.float64],
        u_y: NDArray[np.float64],
        *,
        offset: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Convert dimensionless lattice coordinates to ``int64`` indices safely.

        Parameters
        ----------
        u_x, u_y : numpy.ndarray of float64
            Dimensionless lattice coordinates ``x / delta`` and ``y / delta``
            [lattice cells].
        offset : float
            Additive offset applied before flooring (``0.0`` for cell floor,
            ``0.5`` for nearest-lattice-point rounding).

        Returns
        -------
        idx_i, idx_j : tuple of numpy.ndarray of int64
            Integer lattice indices matching the input shape (0D ``np.ndarray``
            for 0D inputs).

        Raises
        ------
        ValueError
            If ``|u_x|`` or ``|u_y|`` exceeds ``_MAX_LATTICE_COORD`` (preventing
            ``int64`` overflow).
        """
        if np.any((np.abs(u_x) > _MAX_LATTICE_COORD) | (np.abs(u_y) > _MAX_LATTICE_COORD)):
            raise ValueError(
                "Lattice coordinates exceed safe int64 range; tangent offset is too large relative "
                "to PSF sigma."
            )
        idx_i = np.asarray(np.floor(u_x + offset), dtype=np.int64)
        idx_j = np.asarray(np.floor(u_y + offset), dtype=np.int64)
        return idx_i, idx_j

    def sky_to_cell(
        self,
        ra: ArrayLike,
        dec: ArrayLike,
        obs_idx: ArrayLike,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Map sky coordinates in visit ``obs_idx`` to ``0.75 * sigma`` lattice cell indices.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky right ascension and declination in degrees
            (``dec`` in ``[-90, 90]``), broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(ra, dec)``.

        Returns
        -------
        cell_i, cell_j : tuple of numpy.ndarray of int64
            Signed integer lattice cell indices ``floor(x / (0.75 * sigma))`` and
            ``floor(y / (0.75 * sigma))`` with the NumPy broadcast shape (0D
            ``np.ndarray`` for scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, any ``obs_idx`` is out of bounds, PSF width
            metadata is invalid, coordinates are invalid or beyond 90 deg from pointing,
            or lattice coordinates exceed safe ``int64`` range.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        obs_arr = _as_int64_array(obs_idx, name="obs_idx")
        ra_arr, dec_arr, obs_b = np.broadcast_arrays(
            np.asarray(ra, dtype=np.float64),
            np.asarray(dec, dtype=np.float64),
            obs_arr,
        )
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        x, y = sky_to_tangent(ra_arr, dec_arr, ra0, dec0)
        sigma = self._lookup_visit_sigma(obs_b)
        delta = LATTICE_SPACING_SIGMA * sigma
        return self._checked_lattice_indices(x / delta, y / delta, offset=0.0)

    def _eval_noise_field_chunk(
        self,
        x_chunk: NDArray[np.float64],
        y_chunk: NDArray[np.float64],
        sig: NDArray[np.float64],
        obs_chunk: NDArray[np.int64],
        *,
        compute_derivatives: bool,
        inv_norm: float,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]:
        """Evaluate one bounded-memory chunk of the tangent-plane noise field.

        Isolating chunk evaluation in its own scope ensures intermediate ``(chunk, 169)``
        stencil arrays are freed before the next chunk allocates.

        Parameters
        ----------
        x_chunk, y_chunk : numpy.ndarray of float64
            1D tangent-plane offsets in arcseconds for this chunk.
        sig : numpy.ndarray of float64
            1D Gaussian PSF widths ``sigma`` in arcseconds matching ``x_chunk``.
        obs_chunk : numpy.ndarray of int64
            1D visit indices matching ``x_chunk``.
        compute_derivatives : bool
            If True, compute analytical gradient and Hessian alongside field values.
        inv_norm : float
            Precomputed reciprocal normalization constant ``1.0 / _NOISE_FIELD_NORM``.

        Returns
        -------
        val : numpy.ndarray of float64
            1D noise field values [dimensionless].
        dx, dy : numpy.ndarray of float64 or None
            1D first spatial derivatives [arcsec^-1], or ``None`` when
            ``compute_derivatives`` is False.
        dxx, dyy, dxy : numpy.ndarray of float64 or None
            1D second spatial derivatives [arcsec^-2], or ``None`` when
            ``compute_derivatives`` is False.

        Raises
        ------
        ValueError
            If lattice coordinates exceed safe ``int64`` range.
        """
        xt = x_chunk / sig
        yt = y_chunk / sig
        ic, jc = self._checked_lattice_indices(
            xt / LATTICE_SPACING_SIGMA,
            yt / LATTICE_SPACING_SIGMA,
            offset=0.5,
        )
        ii = ic[:, None] + _STENCIL_DI[None, :]
        jj = jc[:, None] + _STENCIL_DJ[None, :]

        dx_tilde = xt[:, None] - ii.astype(np.float64) * LATTICE_SPACING_SIGMA
        dy_tilde = yt[:, None] - jj.astype(np.float64) * LATTICE_SPACING_SIGMA

        w, wx, wy, wxx, wyy, wxy = _taper_weights_and_derivatives(
            dx_tilde,
            dy_tilde,
            compute_derivatives=compute_derivatives,
        )

        first_obs = int(obs_chunk[0])
        obs_key: int | NDArray[np.int64] = (
            first_obs if bool(np.all(obs_chunk == first_obs)) else obs_chunk[:, None]
        )
        z = self._normal(NOISE_FIELD_DRAW_NAME, obs_key, ii, jj)

        val = np.sum(w * z, axis=-1) * inv_norm
        if not compute_derivatives:
            return val, None, None, None, None, None

        assert wx is not None and wy is not None and wxx is not None and wyy is not None and wxy is not None
        inv_sig_norm = inv_norm / sig
        inv_sig2_norm = inv_sig_norm / sig
        dx = np.sum(wx * z, axis=-1) * inv_sig_norm
        dy = np.sum(wy * z, axis=-1) * inv_sig_norm
        dxx = np.sum(wxx * z, axis=-1) * inv_sig2_norm
        dyy = np.sum(wyy * z, axis=-1) * inv_sig2_norm
        dxy = np.sum(wxy * z, axis=-1) * inv_sig2_norm
        return val, dx, dy, dxx, dyy, dxy

    def _eval_noise_field_tangent(
        self,
        x: ArrayLike,
        y: ArrayLike,
        obs_idx: ArrayLike,
        *,
        compute_derivatives: bool,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]:
        """Evaluate tangent-plane noise field (and optional derivatives) in bounded memory chunks.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North),
            broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(x, y)``.
        compute_derivatives : bool
            If True, also compute analytical first and second tangent-plane derivatives.

        Returns
        -------
        value : numpy.ndarray of float64
            Noise field values [dimensionless] with the broadcast shape.
        dx, dy : numpy.ndarray of float64 or None
            First spatial derivatives [arcsec^-1], or ``None`` when
            ``compute_derivatives`` is False.
        dxx, dyy, dxy : numpy.ndarray of float64 or None
            Second spatial derivatives [arcsec^-2], or ``None`` when
            ``compute_derivatives`` is False.

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, coordinates are non-finite, ``obs_idx`` is
            out of bounds, PSF width metadata is invalid, or lattice coordinates exceed
            safe ``int64`` range.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        self._require_obstable()
        obs_arr = _as_int64_array(obs_idx, name="obs_idx")
        x_arr, y_arr, obs_b = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            obs_arr,
        )
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("Noise-field tangent coordinates x and y must be finite.")

        shape = x_arr.shape
        n_pts = x_arr.size
        sigma_all = self._lookup_visit_sigma(obs_b).ravel()

        val_flat = np.empty(n_pts, dtype=np.float64)
        dx_flat = np.empty(n_pts, dtype=np.float64) if compute_derivatives else None
        dy_flat = np.empty(n_pts, dtype=np.float64) if compute_derivatives else None
        dxx_flat = np.empty(n_pts, dtype=np.float64) if compute_derivatives else None
        dyy_flat = np.empty(n_pts, dtype=np.float64) if compute_derivatives else None
        dxy_flat = np.empty(n_pts, dtype=np.float64) if compute_derivatives else None

        if n_pts == 0:
            if not compute_derivatives:
                return val_flat.reshape(shape), None, None, None, None, None
            assert (
                dx_flat is not None
                and dy_flat is not None
                and dxx_flat is not None
                and dyy_flat is not None
                and dxy_flat is not None
            )
            return (
                val_flat.reshape(shape),
                dx_flat.reshape(shape),
                dy_flat.reshape(shape),
                dxx_flat.reshape(shape),
                dyy_flat.reshape(shape),
                dxy_flat.reshape(shape),
            )

        x_flat = x_arr.ravel()
        y_flat = y_arr.ravel()
        obs_flat = obs_b.ravel()
        inv_norm = 1.0 / _NOISE_FIELD_NORM

        for start in range(0, n_pts, _NOISE_FIELD_CHUNK_SIZE):
            stop = min(start + _NOISE_FIELD_CHUNK_SIZE, n_pts)
            val_c, dx_c, dy_c, dxx_c, dyy_c, dxy_c = self._eval_noise_field_chunk(
                x_flat[start:stop],
                y_flat[start:stop],
                sigma_all[start:stop],
                obs_flat[start:stop],
                compute_derivatives=compute_derivatives,
                inv_norm=inv_norm,
            )
            val_flat[start:stop] = val_c
            if compute_derivatives:
                assert (
                    dx_c is not None
                    and dy_c is not None
                    and dxx_c is not None
                    and dyy_c is not None
                    and dxy_c is not None
                    and dx_flat is not None
                    and dy_flat is not None
                    and dxx_flat is not None
                    and dyy_flat is not None
                    and dxy_flat is not None
                )
                dx_flat[start:stop] = dx_c
                dy_flat[start:stop] = dy_c
                dxx_flat[start:stop] = dxx_c
                dyy_flat[start:stop] = dyy_c
                dxy_flat[start:stop] = dxy_c

        if not compute_derivatives:
            return val_flat.reshape(shape), None, None, None, None, None
        assert (
            dx_flat is not None
            and dy_flat is not None
            and dxx_flat is not None
            and dyy_flat is not None
            and dxy_flat is not None
        )
        return (
            val_flat.reshape(shape),
            dx_flat.reshape(shape),
            dy_flat.reshape(shape),
            dxx_flat.reshape(shape),
            dyy_flat.reshape(shape),
            dxy_flat.reshape(shape),
        )

    def noise_field_tangent(
        self,
        x: ArrayLike,
        y: ArrayLike,
        obs_idx: ArrayLike,
    ) -> NDArray[np.float64]:
        """Evaluate the continuous visit noise field ``n(x, y)`` on the tangent plane.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North),
            broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(x, y)``.

        Returns
        -------
        numpy.ndarray of float64
            Unit-variance Gaussian noise field ``n(x, y)`` [dimensionless] with the
            NumPy broadcast shape (0D ``np.ndarray`` for scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, ``x`` or ``y`` is non-finite, ``obs_idx`` is
            out of bounds, PSF width metadata is invalid, or lattice coordinates exceed
            safe ``int64`` range.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        val, *_ = self._eval_noise_field_tangent(x, y, obs_idx, compute_derivatives=False)
        return val

    def noise_field_tangent_derivatives(
        self,
        x: ArrayLike,
        y: ArrayLike,
        obs_idx: ArrayLike,
    ) -> NoiseFieldSample:
        """Evaluate the noise field, gradient, and Hessian on the tangent plane.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North),
            broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(x, y)``.

        Returns
        -------
        NoiseFieldSample
            Container holding ``value`` [dimensionless], first tangent-plane derivatives
            ``dx``, ``dy`` [arcsec^-1], and second tangent-plane derivatives ``dxx``,
            ``dyy``, ``dxy`` [arcsec^-2], each with the NumPy broadcast shape (0D
            ``np.ndarray`` for scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, ``x`` or ``y`` is non-finite, ``obs_idx`` is
            out of bounds, PSF width metadata is invalid, or lattice coordinates exceed
            safe ``int64`` range.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        val, dx, dy, dxx, dyy, dxy = self._eval_noise_field_tangent(
            x,
            y,
            obs_idx,
            compute_derivatives=True,
        )
        assert dx is not None and dy is not None and dxx is not None and dyy is not None and dxy is not None
        return NoiseFieldSample(value=val, dx=dx, dy=dy, dxx=dxx, dyy=dyy, dxy=dxy)

    def noise_field(
        self,
        ra: ArrayLike,
        dec: ArrayLike,
        obs_idx: ArrayLike,
    ) -> NDArray[np.float64]:
        """Evaluate the continuous visit noise field at sky coordinates ``(ra, dec)``.

        Projects ``(ra, dec)`` onto each visit's gnomonic (TAN) tangent plane via
        :meth:`sky_to_tangent` and delegates to :meth:`noise_field_tangent`.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky right ascension and declination in degrees
            (``dec`` in ``[-90, 90]``), broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(ra, dec)``.

        Returns
        -------
        numpy.ndarray of float64
            Unit-variance Gaussian noise field [dimensionless] with the NumPy broadcast
            shape (0D ``np.ndarray`` for scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, ``obs_idx`` is out of bounds, PSF width
            metadata is invalid, coordinates are non-finite or out of range, targets lie
            at or beyond 90 deg from pointing, or lattice coordinates exceed safe
            ``int64`` range.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        x, y = self.sky_to_tangent(ra, dec, obs_idx)
        return self.noise_field_tangent(x, y, obs_idx)

    def noise_field_derivatives(
        self,
        ra: ArrayLike,
        dec: ArrayLike,
        obs_idx: ArrayLike,
    ) -> NoiseFieldSample:
        """Evaluate the noise field, tangent-plane gradient, and Hessian at sky coordinates.

        Input query coordinates are given on the sky in degrees, while the returned
        derivatives are taken with respect to the visit's local tangent-plane axes
        ``(x, y)`` in arcseconds (``+x`` East, ``+y`` North).

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky right ascension and declination in degrees
            (``dec`` in ``[-90, 90]``), broadcast with ``obs_idx``.
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``, broadcast with ``(ra, dec)``.

        Returns
        -------
        NoiseFieldSample
            Container holding ``value`` [dimensionless], tangent-plane gradient ``dx``,
            ``dy`` [arcsec^-1], and tangent-plane Hessian ``dxx``, ``dyy``, ``dxy``
            [arcsec^-2], each with the NumPy broadcast shape (0D ``np.ndarray`` for
            scalar inputs).

        Raises
        ------
        ValueError
            If no ``ObsTable`` is attached, ``obs_idx`` is out of bounds, PSF width
            metadata is invalid, coordinates are non-finite or out of range, targets lie
            at or beyond 90 deg from pointing, or lattice coordinates exceed safe
            ``int64`` range.
        TypeError
            If ``obs_idx`` contains booleans or non-integer values.
        OverflowError
            If ``obs_idx`` contains integers outside signed ``int64`` range.
        """
        x, y = self.sky_to_tangent(ra, dec, obs_idx)
        return self.noise_field_tangent_derivatives(x, y, obs_idx)
