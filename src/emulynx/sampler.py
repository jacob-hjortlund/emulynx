"""Stateless keyed random sampler, PSF width helper, and tangent-plane geometry."""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from ._validation import (
    coerce_float64_array,
    coerce_int64_array,
    require_int,
    require_nonempty_str,
    series_to_int64,
)
from .exceptions import CompatibilityError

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
    """Build canonically sorted lattice offsets covering every point with ``r < 5 * sigma``."""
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


def _taper_weights(dx_tilde: NDArray[np.float64], dy_tilde: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate C2-tapered Gaussian PSF weights on dimensionless offsets."""
    r2 = dx_tilde * dx_tilde + dy_tilde * dy_tilde
    r = np.sqrt(r2)
    in_taper = (r > TAPER_INNER_SIGMA) & (r < TAPER_OUTER_SIGMA)
    t = np.where(r <= TAPER_INNER_SIGMA, 1.0, 0.0)
    g = np.where(r < TAPER_OUTER_SIGMA, np.exp(-0.5 * r2), 0.0)
    if bool(np.any(in_taper)):
        s = r[in_taper] - TAPER_INNER_SIGMA
        s2 = s * s
        s3 = s2 * s
        t[in_taper] = 1.0 - 10.0 * s3 + 15.0 * s3 * s - 6.0 * s3 * s2
    return np.asarray(g * t, dtype=np.float64)


def _taper_weights_and_derivatives(
    dx_tilde: NDArray[np.float64],
    dy_tilde: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate C2-tapered Gaussian PSF weights and dimensionless derivatives."""
    r2 = dx_tilde * dx_tilde + dy_tilde * dy_tilde
    r = np.sqrt(r2)
    in_taper = (r > TAPER_INNER_SIGMA) & (r < TAPER_OUTER_SIGMA)
    t = np.where(r <= TAPER_INNER_SIGMA, 1.0, 0.0)
    g = np.where(r < TAPER_OUTER_SIGMA, np.exp(-0.5 * r2), 0.0)
    tp = np.zeros_like(r)
    tpp = np.zeros_like(r)
    inv_r = np.zeros_like(r)
    if bool(np.any(in_taper)):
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
    return (
        w,
        coeff_a * dx_tilde,
        coeff_a * dy_tilde,
        coeff_a + coeff_b * (dx_tilde * dx_tilde),
        coeff_a + coeff_b * (dy_tilde * dy_tilde),
        coeff_b * (dx_tilde * dy_tilde),
    )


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
    return require_int(rng, name="rng", min_val=0)


@functools.lru_cache(maxsize=1024)
def _header_hash(seed: int, survey_name: str, draw_name: str, n_coords: int) -> np.uint64:
    """Hash scalar stream metadata into a domain-separated 64-bit unsigned starting state."""
    hasher = hashlib.blake2b(digest_size=8)
    for part in ("emulynx-keyed-sampler", str(seed), survey_name, draw_name, str(n_coords)):
        encoded = part.encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "little"))
        hasher.update(encoded)
    return np.uint64(int.from_bytes(hasher.digest(), "little"))


def _mix64_inplace(z: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Apply Stafford Mix13 (SplitMix64 finalizer) in place to a ``uint64`` array."""
    z ^= z >> np.uint64(30)
    z *= _MIX_MUL1
    z ^= z >> np.uint64(27)
    z *= _MIX_MUL2
    z ^= z >> np.uint64(31)
    return z


def _mix64_scalar(z: np.uint64) -> np.uint64:
    """Apply Stafford Mix13 (SplitMix64 finalizer) to a scalar ``uint64`` value."""
    z = np.uint64(z ^ (z >> np.uint64(30))) * _MIX_MUL1
    z = np.uint64(z ^ (z >> np.uint64(27))) * _MIX_MUL2
    return np.uint64(z ^ (z >> np.uint64(31)))


def _u64_to_uniform(h: NDArray[np.uint64]) -> NDArray[np.float64]:
    """Map ``uint64`` hashes uniformly into ``float64`` ``[0.0, 1.0)`` using top 53 bits."""
    return np.asarray((h >> np.uint64(11)).astype(np.float64) * _INV_2_53, dtype=np.float64)


def _u64_to_normal(h: NDArray[np.uint64]) -> NDArray[np.float64]:
    """Map ``uint64`` hashes to finite symmetric standard normals using exact top 52 bits."""
    u = ((h >> np.uint64(12)).astype(np.float64) + 0.5) * _INV_2_52
    return np.asarray(ndtri(u), dtype=np.float64)


def _validate_draw_name(draw_name: str, *, require_reserved: bool) -> None:
    """Validate public or package-internal draw names against reserved prefixes."""
    require_nonempty_str(draw_name, name="draw_name")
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
    idx = coerce_int64_array(obs_idx, name="obs_idx", ndim=1, null_exc=TypeError)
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
        area = coerce_float64_array(
            obstable.get_value_per_row("psf_footprint", indices=idx), name="psf_footprint"
        )
        scale = coerce_float64_array(
            obstable.get_value_per_row("pixel_scale", indices=idx), name="pixel_scale"
        )
        if not (np.all(np.isfinite(area)) and np.all(np.isfinite(scale))):
            raise ValueError("ObsTable 'psf_footprint' and 'pixel_scale' values must be finite.")
        if not (np.all(area > 0.0) and np.all(scale > 0.0)):
            raise ValueError("ObsTable 'psf_footprint' and 'pixel_scale' values must be strictly positive.")
        return np.asarray(scale * np.sqrt(area / (4.0 * np.pi)), dtype=np.float64)

    if has_seeing:
        if idx.size == 0:
            return np.empty(0, dtype=np.float64)
        fwhm = coerce_float64_array(obstable.get_value_per_row("seeing", indices=idx), name="seeing")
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
        coerce_float64_array(ra_deg, name="ra_deg"),
        coerce_float64_array(dec_deg, name="dec_deg"),
        coerce_float64_array(ra0_deg, name="ra0_deg"),
        coerce_float64_array(dec0_deg, name="dec0_deg"),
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
        coerce_float64_array(x_arcsec, name="x_arcsec"),
        coerce_float64_array(y_arcsec, name="y_arcsec"),
        coerce_float64_array(ra0_deg, name="ra0_deg"),
        coerce_float64_array(dec0_deg, name="dec0_deg"),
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
    ci = coerce_int64_array(cell_i, name="cell_i", ndim=1, null_exc=TypeError)
    cj = coerce_int64_array(cell_j, name="cell_j", ndim=1, null_exc=TypeError)
    x_arr = coerce_float64_array(x, name="x")
    y_arr = coerce_float64_array(y, name="y")

    if x_arr.ndim != 1 or y_arr.ndim != 1:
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
        self._seed: int = require_int(seed, name="seed", min_val=0)
        self._survey_name: str = require_nonempty_str(survey_name, name="survey_name")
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
        """Return the attached ``ObsTable`` or raise if none was provided."""
        if self._obstable is None:
            raise ValueError("KeyedSampler requires an ObsTable for geometry and noise-field operations.")
        return self._obstable

    def _hash_validated_coords(
        self,
        draw_name: str,
        obs_arr: NDArray[np.int64],
        coord_arrays: tuple[NDArray[np.int64], ...],
    ) -> NDArray[np.uint64]:
        """Compute vectorized ``uint64`` hashes for pre-validated ``int64`` coordinate arrays."""
        h0 = _header_hash(self._seed, self._survey_name, draw_name, 1 + len(coord_arrays))
        broadcasted = np.broadcast_arrays(obs_arr, *coord_arrays)
        shape = broadcasted[0].shape

        with np.errstate(over="ignore"):
            if obs_arr.ndim == 0 and coord_arrays:
                obs_u64 = np.uint64(int(obs_arr.item()) & 0xFFFFFFFFFFFFFFFF)
                h_start = _mix64_scalar(np.uint64(h0 + obs_u64 * _GOLDEN + _GOLDEN))
                h = np.full(shape, h_start, dtype=np.uint64)
                rest = broadcasted[1:]
            else:
                h = np.full(shape, h0, dtype=np.uint64)
                rest = broadcasted

            for arr in rest:
                c_u64 = np.ascontiguousarray(arr, dtype=np.int64).view(np.uint64)
                if arr.ndim == 0:
                    c_u64 = c_u64.reshape(())
                h += c_u64 * _GOLDEN + _GOLDEN
                _mix64_inplace(h)
        return h

    def _hash_coords(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.uint64]:
        """Validate ``(obs_idx, *coords)`` and compute vectorized ``uint64`` hashes."""
        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", allow_scalar=True, null_exc=TypeError)
        if obs_arr.size > 0 and int(np.min(obs_arr)) < 0:
            raise ValueError("obs_idx values must be non-negative.")
        coord_arrays = tuple(
            coerce_int64_array(c, name=f"coord[{i}]", allow_scalar=True, null_exc=TypeError)
            for i, c in enumerate(coords)
        )
        return self._hash_validated_coords(draw_name, obs_arr, coord_arrays)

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
        """Draw deterministic ``uint64`` seeds for package-internal reserved streams."""
        _validate_draw_name(draw_name, require_reserved=True)
        return self._hash_coords(draw_name, obs_idx, *coords)

    def _uniform(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic ``Uniform[0, 1)`` floats for package-internal reserved streams."""
        return _u64_to_uniform(self._seeds(draw_name, obs_idx, *coords))

    def _normal(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic ``Normal(0, 1)`` floats for package-internal reserved streams."""
        return _u64_to_normal(self._seeds(draw_name, obs_idx, *coords))

    def _lookup_visit_pointings(
        self,
        obs_idx_arr: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Look up visit pointing ``(ra0, dec0)`` [deg] for an ``int64`` ``obs_idx`` array."""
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
        """Look up Gaussian PSF width ``sigma`` [arcsec] for an ``int64`` ``obs_idx`` array."""
        obstable = self._require_obstable()
        flat = obs_idx_arr.ravel()
        if flat.size == 0:
            return np.empty(obs_idx_arr.shape, dtype=np.float64)
        first = int(flat[0])
        if bool(np.all(flat == first)):
            sigma_val = float(compute_psf_sigma(obstable, np.array([first], dtype=np.int64))[0])
            return np.full(obs_idx_arr.shape, sigma_val, dtype=np.float64)
        return compute_psf_sigma(obstable, flat).reshape(obs_idx_arr.shape)

    @staticmethod
    def _broadcast_visit_coords(
        c1: ArrayLike,
        c2: ArrayLike,
        obs_idx: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Validate ``obs_idx`` and broadcast ``(c1, c2, obs_idx)`` to a common shape."""
        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", allow_scalar=True, null_exc=TypeError)
        a1, a2, obs_b = np.broadcast_arrays(
            coerce_float64_array(c1, name="coord1"),
            coerce_float64_array(c2, name="coord2"),
            obs_arr,
        )
        return a1, a2, obs_b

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
        ra_arr, dec_arr, obs_b = self._broadcast_visit_coords(ra, dec, obs_idx)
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
        x_arr, y_arr, obs_b = self._broadcast_visit_coords(x, y, obs_idx)
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        return tangent_to_sky(x_arr, y_arr, ra0, dec0)

    @staticmethod
    def _checked_lattice_indices(
        u_x: NDArray[np.float64],
        u_y: NDArray[np.float64],
        *,
        offset: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Convert dimensionless lattice coordinates to ``int64`` indices safely."""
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
        ra_arr, dec_arr, obs_b = self._broadcast_visit_coords(ra, dec, obs_idx)
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        x, y = sky_to_tangent(ra_arr, dec_arr, ra0, dec0)
        sigma = self._lookup_visit_sigma(obs_b)
        delta = LATTICE_SPACING_SIGMA * sigma
        return self._checked_lattice_indices(x / delta, y / delta, offset=0.0)

    def _chunk_stencil_draws(
        self,
        x_chunk: NDArray[np.float64],
        y_chunk: NDArray[np.float64],
        sig: NDArray[np.float64],
        obs_chunk: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Build dimensionless stencil offsets and keyed normal draws for one chunk."""
        xt = x_chunk / sig
        yt = y_chunk / sig
        ic, jc = self._checked_lattice_indices(
            xt / LATTICE_SPACING_SIGMA, yt / LATTICE_SPACING_SIGMA, offset=0.5
        )
        ii = ic[:, None] + _STENCIL_DI[None, :]
        jj = jc[:, None] + _STENCIL_DJ[None, :]
        dx_tilde = xt[:, None] - ii.astype(np.float64) * LATTICE_SPACING_SIGMA
        dy_tilde = yt[:, None] - jj.astype(np.float64) * LATTICE_SPACING_SIGMA
        first_obs = int(obs_chunk[0])
        obs_key = (
            np.asarray(first_obs, dtype=np.int64)
            if bool(np.all(obs_chunk == first_obs))
            else np.ascontiguousarray(obs_chunk[:, None], dtype=np.int64)
        )
        z = _u64_to_normal(self._hash_validated_coords(NOISE_FIELD_DRAW_NAME, obs_key, (ii, jj)))
        return dx_tilde, dy_tilde, z

    def _eval_noise_field_value(
        self,
        x_arr: NDArray[np.float64],
        y_arr: NDArray[np.float64],
        obs_b: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """Evaluate tangent-plane noise field values in bounded memory chunks."""
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("Noise-field tangent coordinates x and y must be finite.")
        shape = x_arr.shape
        n_pts = x_arr.size
        sigma_all = self._lookup_visit_sigma(obs_b).ravel()
        val_flat = np.empty(n_pts, dtype=np.float64)
        if n_pts == 0:
            return val_flat.reshape(shape)
        x_flat, y_flat, obs_flat = x_arr.ravel(), y_arr.ravel(), obs_b.ravel()
        inv_norm = 1.0 / _NOISE_FIELD_NORM
        for start in range(0, n_pts, _NOISE_FIELD_CHUNK_SIZE):
            stop = min(start + _NOISE_FIELD_CHUNK_SIZE, n_pts)
            dx_t, dy_t, z = self._chunk_stencil_draws(
                x_flat[start:stop], y_flat[start:stop], sigma_all[start:stop], obs_flat[start:stop]
            )
            val_flat[start:stop] = np.sum(_taper_weights(dx_t, dy_t) * z, axis=-1) * inv_norm
        return val_flat.reshape(shape)

    def _eval_noise_field_sample(
        self,
        x_arr: NDArray[np.float64],
        y_arr: NDArray[np.float64],
        obs_b: NDArray[np.int64],
    ) -> NoiseFieldSample:
        """Evaluate tangent-plane noise field, gradient, and Hessian in bounded memory chunks."""
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("Noise-field tangent coordinates x and y must be finite.")
        shape = x_arr.shape
        n_pts = x_arr.size
        sigma_all = self._lookup_visit_sigma(obs_b).ravel()
        out = np.empty((6, n_pts), dtype=np.float64)
        if n_pts == 0:
            return NoiseFieldSample(*(out[k].reshape(shape) for k in range(6)))
        x_flat, y_flat, obs_flat = x_arr.ravel(), y_arr.ravel(), obs_b.ravel()
        inv_norm = 1.0 / _NOISE_FIELD_NORM
        for start in range(0, n_pts, _NOISE_FIELD_CHUNK_SIZE):
            stop = min(start + _NOISE_FIELD_CHUNK_SIZE, n_pts)
            sig_c = sigma_all[start:stop]
            dx_t, dy_t, z = self._chunk_stencil_draws(
                x_flat[start:stop], y_flat[start:stop], sig_c, obs_flat[start:stop]
            )
            w, wx, wy, wxx, wyy, wxy = _taper_weights_and_derivatives(dx_t, dy_t)
            inv_sig_norm = inv_norm / sig_c
            inv_sig2_norm = inv_sig_norm / sig_c
            out[0, start:stop] = np.sum(w * z, axis=-1) * inv_norm
            out[1, start:stop] = np.sum(wx * z, axis=-1) * inv_sig_norm
            out[2, start:stop] = np.sum(wy * z, axis=-1) * inv_sig_norm
            out[3, start:stop] = np.sum(wxx * z, axis=-1) * inv_sig2_norm
            out[4, start:stop] = np.sum(wyy * z, axis=-1) * inv_sig2_norm
            out[5, start:stop] = np.sum(wxy * z, axis=-1) * inv_sig2_norm
        return NoiseFieldSample(*(out[k].reshape(shape) for k in range(6)))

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
        self._require_obstable()
        x_arr, y_arr, obs_b = self._broadcast_visit_coords(x, y, obs_idx)
        return self._eval_noise_field_value(x_arr, y_arr, obs_b)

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
        self._require_obstable()
        x_arr, y_arr, obs_b = self._broadcast_visit_coords(x, y, obs_idx)
        return self._eval_noise_field_sample(x_arr, y_arr, obs_b)

    def noise_field(
        self,
        ra: ArrayLike,
        dec: ArrayLike,
        obs_idx: ArrayLike,
    ) -> NDArray[np.float64]:
        """Evaluate the continuous visit noise field at sky coordinates ``(ra, dec)``.

        Projects ``(ra, dec)`` onto each visit's gnomonic (TAN) tangent plane and
        evaluates the same continuous noise field as :meth:`noise_field_tangent`.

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
        ra_arr, dec_arr, obs_b = self._broadcast_visit_coords(ra, dec, obs_idx)
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        x, y = sky_to_tangent(ra_arr, dec_arr, ra0, dec0)
        return self._eval_noise_field_value(x, y, obs_b)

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
        ra_arr, dec_arr, obs_b = self._broadcast_visit_coords(ra, dec, obs_idx)
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        x, y = sky_to_tangent(ra_arr, dec_arr, ra0, dec0)
        return self._eval_noise_field_sample(x, y, obs_b)


_TABULAR_DRAW_KEY_COLUMNS: tuple[str, str, str] = ("_draw_cell_i", "_draw_cell_j", "_draw_slot")


def _extract_sky_coords(
    df: pd.DataFrame, *, context: str = "Detections"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and extract finite 1D ``(ra, dec)`` float64 arrays (``dec`` in ``[-90, 90]``)."""
    for col_name in ("ra", "dec"):
        if col_name not in df.columns:
            raise ValueError(f"{context} table must provide 'ra' and 'dec' columns.")
        if not isinstance(df[col_name], pd.Series):
            raise ValueError(f"{context} table contains duplicate {col_name!r} columns.")
    ra = coerce_float64_array(df["ra"], name=f"{context} column 'ra'")
    dec = coerce_float64_array(df["dec"], name=f"{context} column 'dec'")
    if ra.size > 0 and not (bool(np.all(np.isfinite(ra))) and bool(np.all(np.isfinite(dec)))):
        raise ValueError(f"{context} 'ra' and 'dec' values must be finite.")
    if dec.size > 0 and (bool(np.any(dec < -90.0)) or bool(np.any(dec > 90.0))):
        raise ValueError(f"{context} 'dec' values must lie in [-90, 90] deg.")
    return ra, dec


def _validate_unique_draw_keys(
    key_coords: Sequence[NDArray[np.int64]], *, label: str, context: str = "Detections"
) -> None:
    """Verify per-detection integer key tuples are unique within a single scene-visit."""
    if not key_coords or key_coords[0].size <= 1:
        return
    order = np.lexsort(tuple(reversed(key_coords)))
    same = np.ones(key_coords[0].size - 1, dtype=np.bool_)
    for coord in key_coords:
        sorted_c = coord[order]
        same &= sorted_c[1:] == sorted_c[:-1]
    if bool(np.any(same)):
        raise ValueError(f"{context} table contains duplicate {label} keys within a single visit.")


def _resolve_tabular_draw_keys(
    det_df: pd.DataFrame,
    *,
    sampler: KeyedSampler,
    obs_idx: int,
    psf_sigma: float | None,
    cx: NDArray[np.float64] | None = None,
    cy: NDArray[np.float64] | None = None,
    context: str = "Detections",
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], bool]:
    """Validate explicit tabular draw keys or derive canonical keys from tangent ``(cx, cy)``."""
    present = [col for col in _TABULAR_DRAW_KEY_COLUMNS if col in det_df.columns]
    if 0 < len(present) < len(_TABULAR_DRAW_KEY_COLUMNS):
        missing = [col for col in _TABULAR_DRAW_KEY_COLUMNS if col not in det_df.columns]
        raise ValueError(f"{context} table has partial tabular draw-key columns; missing {missing}.")

    if len(present) == len(_TABULAR_DRAW_KEY_COLUMNS):
        cols: list[NDArray[np.int64]] = []
        for col_name in _TABULAR_DRAW_KEY_COLUMNS:
            raw_col = det_df[col_name]
            if not isinstance(raw_col, pd.Series):
                raise ValueError(f"{context} table contains duplicate {col_name!r} columns.")
            cols.append(series_to_int64(raw_col, name=f"{context} draw-key column {col_name!r}"))
        cell_i, cell_j, slot = cols
        if slot.size > 0 and int(np.min(slot)) < 0:
            raise ValueError(f"{context} '_draw_slot' values must be non-negative.")
        _validate_unique_draw_keys(
            (cell_i, cell_j, slot),
            label="(_draw_cell_i, _draw_cell_j, _draw_slot)",
            context=context,
        )
        return cell_i, cell_j, slot, False

    if psf_sigma is None or not math.isfinite(psf_sigma) or psf_sigma <= 0.0:
        raise CompatibilityError(
            f"{context} keyless draw-key derivation requires finite positive visit.psf_sigma."
        )
    if cx is None or cy is None:
        if sampler.obstable is None:
            raise CompatibilityError(f"{context} keyless draw-key derivation requires sampler.obstable.")
        ra, dec = _extract_sky_coords(det_df, context=context)
        cx, cy = sampler.sky_to_tangent(ra, dec, obs_idx)

    delta = LATTICE_SPACING_SIGMA * psf_sigma
    cell_i, cell_j = KeyedSampler._checked_lattice_indices(cx / delta, cy / delta, offset=0.0)
    slot = assign_draw_slots(cell_i, cell_j, cx, cy)
    return cell_i, cell_j, slot, True
