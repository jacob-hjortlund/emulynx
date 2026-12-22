"""Stateless keyed random sampler, PSF width helper, and tangent-plane geometry."""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from ._validation import (
    INT64_MAX,
    INT64_MIN,
    _sorted_run_spans,
    coerce_float64_array,
    coerce_int64_array,
    is_missing_scalar,
    require_float,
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
    "rotate_tangent_to_frame",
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

_TAPER_INNER_SQ: float = TAPER_INNER_SIGMA * TAPER_INNER_SIGMA
_TAPER_OUTER_SQ: float = TAPER_OUTER_SIGMA * TAPER_OUTER_SIGMA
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
_NOISE_FIELD_CHUNK_SIZE: int = 512
_MAX_LATTICE_COORD: float = 1e15
_SAMPLER_CACHE_ATTRS: frozenset[str] = frozenset(
    {
        "_pointing_cache",
        "_sigma_cache",
        "_pointing_obs_idx",
        "_pointing_ra0",
        "_pointing_dec0",
        "_sigma_obs_idx",
        "_sigma_vals",
    }
)


def _probe_and_update_compact_cache(
    flat: NDArray[np.int64],
    cached_idx: NDArray[np.int64] | None,
    cached_vals: tuple[NDArray[np.float64] | None, ...],
    fetch_missing: Callable[[NDArray[np.int64]], tuple[NDArray[np.float64], ...]],
) -> tuple[NDArray[np.int64], tuple[NDArray[np.float64], ...], NDArray[np.intp]]:
    """Probe sorted queried-visit cache, fetching and merging only missing unique visits."""
    if cached_idx is None:
        uniq = np.unique(flat)
        new_vals = fetch_missing(uniq)
        return uniq, new_vals, np.searchsorted(uniq, flat)
    pos = np.searchsorted(cached_idx, flat)
    hit = (pos < cached_idx.size) & (cached_idx[np.minimum(pos, cached_idx.size - 1)] == flat)
    prev_vals = tuple(v for v in cached_vals if v is not None)
    if bool(np.all(hit)):
        return cached_idx, prev_vals, pos
    missing_u = np.unique(flat[~hit])
    new_vals = fetch_missing(missing_u)
    merged_idx = np.concatenate((cached_idx, missing_u))
    order = np.argsort(merged_idx)
    sorted_idx = merged_idx[order]
    sorted_vals = tuple(
        np.concatenate((old_v, new_v))[order] for old_v, new_v in zip(prev_vals, new_vals, strict=True)
    )
    return sorted_idx, sorted_vals, np.searchsorted(sorted_idx, flat)


def _fetch_validated_pointings(
    obstable: ObsTable, idx: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read and validate finite ``(ra, dec)`` [deg] pointings for queried visit indices."""
    ra0 = coerce_float64_array(obstable.get_value_per_row("ra", indices=idx), name="ra")
    dec0 = coerce_float64_array(obstable.get_value_per_row("dec", indices=idx), name="dec")
    if not (bool(np.all(np.isfinite(ra0))) and bool(np.all(np.isfinite(dec0)))):
        raise ValueError("ObsTable pointing (ra, dec) must be finite.")
    if bool(np.any((dec0 < -90.0) | (dec0 > 90.0))):
        raise ValueError("ObsTable pointing dec must lie in [-90, 90] degrees.")
    return ra0, dec0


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
    active = r2 < _TAPER_OUTER_SQ
    w = np.zeros_like(r2)
    if not bool(np.any(active)):
        return w
    r2_act = r2[active]
    w_act = np.exp(-0.5 * r2_act)
    in_taper = r2_act > _TAPER_INNER_SQ
    if bool(np.any(in_taper)):
        s = np.sqrt(r2_act[in_taper]) - TAPER_INNER_SIGMA
        s2 = s * s
        s3 = s2 * s
        w_act[in_taper] *= 1.0 - 10.0 * s3 + 15.0 * s3 * s - 6.0 * s3 * s2
    w[active] = w_act
    return w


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
    active = r2 < _TAPER_OUTER_SQ
    w = np.zeros_like(r2)
    coeff_a = np.zeros_like(r2)
    coeff_b = np.zeros_like(r2)
    if bool(np.any(active)):
        r2_act = r2[active]
        g_act = np.exp(-0.5 * r2_act)
        w_act = g_act.copy()
        ca_act = -g_act
        cb_act = g_act.copy()
        in_taper = r2_act > _TAPER_INNER_SQ
        if bool(np.any(in_taper)):
            g_t = g_act[in_taper]
            r_t = np.sqrt(r2_act[in_taper])
            s = r_t - TAPER_INNER_SIGMA
            s2 = s * s
            s3 = s2 * s
            oms = 1.0 - s
            t = 1.0 - 10.0 * s3 + 15.0 * s3 * s - 6.0 * s3 * s2
            tp = -30.0 * s2 * (oms * oms)
            tpp = -60.0 * s * oms * (1.0 - 2.0 * s)
            inv_r = 1.0 / r_t
            inv_r2 = inv_r * inv_r
            w_act[in_taper] = g_t * t
            ca_act[in_taper] = g_t * (-t + tp * inv_r)
            cb_act[in_taper] = g_t * (t + (-2.0 * r_t * tp + tpp - tp * inv_r) * inv_r2)
        w[active] = w_act
        coeff_a[active] = ca_act
        coeff_b[active] = cb_act
    return (
        w,
        coeff_a * dx_tilde,
        coeff_a * dy_tilde,
        coeff_a + coeff_b * (dx_tilde * dx_tilde),
        coeff_a + coeff_b * (dy_tilde * dy_tilde),
        coeff_b * (dx_tilde * dy_tilde),
    )


def seed_from_rng(rng: int | np.integer[Any] | np.random.Generator | None = None) -> int:
    """Normalize an RNG or integer seed into a non-negative integer master seed.

    Parameters
    ----------
    rng : int, numpy.integer, numpy.random.Generator, or None, optional
        Source of randomness. Non-negative integers pass through idempotently;
        ``Generator`` or ``None`` draws one 64-bit unsigned integer.

    Returns
    -------
    int
        Non-negative Python integer master seed.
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


def _lookup_series_mapping_floats(
    flt_raw: pd.Series,
    col_name: str,
    raw: Mapping[Any, Any],
    idx_arr: NDArray[np.int64] | None,
    *,
    min_val: float | None,
    strict_min: bool,
) -> NDArray[np.float64]:
    """Map a categorical or object/string filter ``Series`` to ``float64`` via a per-band LUT."""
    if idx_arr is not None and idx_arr.size == 1:
        band = flt_raw.iloc[int(idx_arr[0])]
        if is_missing_scalar(band):
            raise ValueError(f"ObsTable 'filter' contains missing value for per-band {col_name!r}.")
        if band not in raw:
            raise ValueError(f"ObsTable {col_name!r} mapping is missing filter {band!r}.")
        val = require_float(raw[band], name=f"{col_name}[{band!r}]", min_val=min_val, strict_min=strict_min)
        return np.array([val], dtype=np.float64)

    sliced = flt_raw if idx_arr is None else flt_raw.iloc[idx_arr]
    if isinstance(flt_raw.dtype, pd.CategoricalDtype):
        codes = sliced.cat.codes.to_numpy(copy=False)
        uniq_codes = np.unique(codes)
        if uniq_codes.size > 0 and int(uniq_codes[0]) < 0:
            raise ValueError(f"ObsTable 'filter' contains missing value for per-band {col_name!r}.")
        cats = flt_raw.cat.categories
        lut = np.empty(len(cats), dtype=np.float64)
        for c in uniq_codes.tolist():
            band = cats[c]
            if band not in raw:
                raise ValueError(f"ObsTable {col_name!r} mapping is missing filter {band!r}.")
            lut[c] = require_float(
                raw[band], name=f"{col_name}[{band!r}]", min_val=min_val, strict_min=strict_min
            )
        return np.asarray(lut[codes], dtype=np.float64)

    codes, uniques = pd.factorize(sliced, sort=False)
    if bool(np.any(codes < 0)):
        raise ValueError(f"ObsTable 'filter' contains missing value for per-band {col_name!r}.")
    lut = np.empty(len(uniques), dtype=np.float64)
    for i, band in enumerate(uniques.tolist()):
        if band not in raw:
            raise ValueError(f"ObsTable {col_name!r} mapping is missing filter {band!r}.")
        lut[i] = require_float(
            raw[band], name=f"{col_name}[{band!r}]", min_val=min_val, strict_min=strict_min
        )
    return np.asarray(lut[codes], dtype=np.float64)


def _read_obstable_mapping_floats(
    obstable: ObsTable,
    col_name: str,
    raw: Mapping[Any, Any],
    idx_arr: NDArray[np.int64] | None,
    n_obs: int,
    *,
    min_val: float | None,
    strict_min: bool,
) -> float | NDArray[np.float64]:
    """Resolve and validate per-band ``ObsTable`` mapping values for ``idx_arr`` or full table."""
    if n_obs == 0 or (idx_arr is not None and idx_arr.size == 0):
        if n_obs == 0:
            for band, bval in raw.items():
                require_float(bval, name=f"{col_name}[{band!r}]", min_val=min_val, strict_min=strict_min)
        return np.empty(0, dtype=np.float64)
    if "filter" not in obstable:
        raise ValueError(f"Cannot resolve per-band ObsTable {col_name!r}: 'filter' column is missing.")
    flt_raw = obstable["filter"]
    if isinstance(flt_raw, str):
        require_nonempty_str(flt_raw, name="ObsTable 'filter'")
        if flt_raw not in raw:
            raise ValueError(f"ObsTable {col_name!r} mapping is missing filter {flt_raw!r}.")
        val = require_float(
            raw[flt_raw], name=f"{col_name}[{flt_raw!r}]", min_val=min_val, strict_min=strict_min
        )
        return val if idx_arr is None else np.full(idx_arr.shape, val, dtype=np.float64)
    if not isinstance(flt_raw, pd.Series):
        raise TypeError(
            f"Cannot resolve per-band ObsTable {col_name!r}: 'filter' must be a string or Series, "
            f"got {type(flt_raw).__name__}."
        )
    return _lookup_series_mapping_floats(
        flt_raw, col_name, raw, idx_arr, min_val=min_val, strict_min=strict_min
    )


def _check_obs_idx_bounds(
    idx_arr: NDArray[np.int64],
    n_obs: int,
    *,
    exc_type: type[Exception] = IndexError,
) -> None:
    """Raise ``exc_type`` if any index in ``idx_arr`` falls outside ``[0, n_obs)``."""
    if idx_arr.size > 0 and (int(idx_arr.min()) < 0 or int(idx_arr.max()) >= n_obs):
        raise exc_type(f"obs_idx values must lie in [0, {n_obs}).")


@overload
def _resolve_obstable_column_values(
    obstable: ObsTable,
    col_name: str,
    idx_arr: NDArray[np.int64],
    *,
    min_val: float | None = ...,
    strict_min: bool = ...,
    default: float | None = ...,
) -> NDArray[np.float64]: ...


@overload
def _resolve_obstable_column_values(
    obstable: ObsTable,
    col_name: str,
    idx_arr: None,
    *,
    min_val: float | None = ...,
    strict_min: bool = ...,
    default: float | None = ...,
) -> float | NDArray[np.float64]: ...


def _resolve_obstable_column_values(
    obstable: ObsTable,
    col_name: str,
    idx_arr: NDArray[np.int64] | None,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    default: float | None = None,
) -> float | NDArray[np.float64]:
    """Resolve validated ``float64`` values for ``col_name`` as a scalar (full table) or 1D array."""
    n_obs = len(obstable)
    if col_name not in obstable:
        if default is None:
            raise KeyError(col_name)
        dval = require_float(default, name=f"{col_name} default", min_val=min_val, strict_min=strict_min)
        return dval if idx_arr is None else np.full(idx_arr.shape, dval, dtype=np.float64)
    raw = obstable[col_name]
    if isinstance(raw, Mapping):
        return _read_obstable_mapping_floats(
            obstable, col_name, raw, idx_arr, n_obs, min_val=min_val, strict_min=strict_min
        )
    if pd.api.types.is_scalar(raw):
        if idx_arr is not None and idx_arr.size == 0 and n_obs > 0:
            return np.empty(0, dtype=np.float64)
        val = require_float(raw, name=col_name, min_val=min_val, strict_min=strict_min)
        return val if idx_arr is None else np.full(idx_arr.shape, val, dtype=np.float64)
    if not isinstance(raw, pd.Series):
        raise TypeError(
            f"ObsTable {col_name!r} must be a Series, scalar, or Mapping, got {type(raw).__name__}."
        )
    if n_obs == 0 or (idx_arr is not None and idx_arr.size == 0):
        return np.empty(0, dtype=np.float64)
    raw_vals = raw if idx_arr is None else raw.iloc[idx_arr]
    arr = coerce_float64_array(raw_vals, name=col_name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"ObsTable '{col_name}' values must be finite.")
    if min_val is not None:
        if strict_min and not np.all(arr > min_val):
            msg = (
                f"ObsTable '{col_name}' values must be strictly positive."
                if min_val == 0.0
                else f"ObsTable '{col_name}' values must be > {min_val}."
            )
            raise ValueError(msg)
        if not strict_min and not np.all(arr >= min_val):
            raise ValueError(f"ObsTable '{col_name}' values must be >= {min_val}.")
    return arr


def _read_obstable_floats(
    obstable: ObsTable,
    col_name: str,
    idx: ArrayLike,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    default: float | None = None,
) -> NDArray[np.float64]:
    """Read and validate finite ``float64`` visit values for ``col_name``."""
    idx_arr = coerce_int64_array(idx, name="obs_idx", ndim=1)
    _check_obs_idx_bounds(idx_arr, len(obstable))
    return _resolve_obstable_column_values(
        obstable, col_name, idx_arr, min_val=min_val, strict_min=strict_min, default=default
    )


def _read_obstable_positive_floats(
    obstable: ObsTable, col_name: str, idx: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Read and validate strictly positive finite ``float64`` visit values for ``col_name``."""
    return _read_obstable_floats(obstable, col_name, idx, min_val=0.0, strict_min=True)


def _compute_psf_sigma_validated(obstable: ObsTable, idx: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute Gaussian PSF width ``sigma`` [arcsec] for pre-validated 1D ``int64`` indices."""
    _check_obs_idx_bounds(idx, len(obstable), exc_type=ValueError)
    if "psf_footprint" in obstable:
        if "pixel_scale" not in obstable:
            raise ValueError(
                "ObsTable has 'psf_footprint' but is missing 'pixel_scale' needed to compute PSF sigma."
            )
        area = _resolve_obstable_column_values(obstable, "psf_footprint", idx, min_val=0.0, strict_min=True)
        scale = _resolve_obstable_column_values(obstable, "pixel_scale", idx, min_val=0.0, strict_min=True)
        return np.asarray(scale * np.sqrt(area / (4.0 * np.pi)), dtype=np.float64)
    if "seeing" in obstable:
        fwhm = _resolve_obstable_column_values(obstable, "seeing", idx, min_val=0.0, strict_min=True)
        return np.asarray(fwhm * FWHM_TO_SIGMA, dtype=np.float64)
    raise ValueError(
        "ObsTable must provide either ('psf_footprint' and 'pixel_scale') or 'seeing' to compute PSF sigma."
    )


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
    """
    idx = coerce_int64_array(obs_idx, name="obs_idx", ndim=1)
    return _compute_psf_sigma_validated(obstable, idx)


def check_psf_sigma_compatibility(obstable: ObsTable) -> None:
    """Verify that ``obstable`` provides valid PSF width metadata for all visits.

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table to validate.
    """
    _compute_psf_sigma_validated(obstable, np.arange(len(obstable), dtype=np.int64))


def _sky_to_tangent_validated(
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    ra0: NDArray[np.float64],
    dec0: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project broadcast ``float64`` sky coordinates [deg] onto the TAN plane [arcsec]."""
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
    d_rad, d0_rad = np.deg2rad(dec), np.deg2rad(dec0)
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
        Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North), broadcast shape.
    """
    ra, dec, ra0, dec0 = np.broadcast_arrays(
        coerce_float64_array(ra_deg, name="ra_deg"),
        coerce_float64_array(dec_deg, name="dec_deg"),
        coerce_float64_array(ra0_deg, name="ra0_deg"),
        coerce_float64_array(dec0_deg, name="dec0_deg"),
    )
    return _sky_to_tangent_validated(ra, dec, ra0, dec0)


def _tangent_to_sky_validated(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    ra0: NDArray[np.float64],
    dec0: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert broadcast ``float64`` TAN offsets [arcsec] back to sky ``(ra, dec)`` [deg]."""
    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(ra0))
        and np.all(np.isfinite(dec0))
    ):
        raise ValueError("tangent_to_sky coordinates must be finite.")
    if np.any((dec0 < -90.0) | (dec0 > 90.0)):
        raise ValueError("tangent_to_sky dec0 coordinates must lie in [-90, 90] degrees.")

    xi, eta = x * _RAD_PER_ARCSEC, y * _RAD_PER_ARCSEC
    a0_rad, d0_rad = np.deg2rad(ra0), np.deg2rad(dec0)
    sin_d0, cos_d0 = np.sin(d0_rad), np.cos(d0_rad)

    num_dec = sin_d0 + eta * cos_d0
    denom_ra = cos_d0 - eta * sin_d0
    dec_out = np.clip(np.rad2deg(np.arctan2(num_dec, np.hypot(xi, denom_ra))), -90.0, 90.0)
    ra_out = np.rad2deg(a0_rad + np.arctan2(xi, denom_ra)) % 360.0
    ra_out = np.where((ra_out >= 360.0) | (ra_out == 0.0), 0.0, ra_out)
    return np.asarray(ra_out, dtype=np.float64), np.asarray(dec_out, dtype=np.float64)


def tangent_to_sky(
    x_arcsec: ArrayLike,
    y_arcsec: ArrayLike,
    ra0_deg: ArrayLike,
    dec0_deg: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert gnomonic (TAN) tangent-plane coordinates back to sky ``(ra, dec)`` [deg].

    Parameters
    ----------
    x_arcsec, y_arcsec : array-like of float
        Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North).
    ra0_deg, dec0_deg : array-like of float
        Tangent-point sky coordinates in degrees (``dec0_deg`` in ``[-90, 90]``).

    Returns
    -------
    ra_deg, dec_deg : tuple of numpy.ndarray of float64
        Sky coordinates in degrees (``ra_deg`` in ``[0, 360)``, ``dec_deg`` in ``[-90, 90]``).
    """
    x, y, ra0, dec0 = np.broadcast_arrays(
        coerce_float64_array(x_arcsec, name="x_arcsec"),
        coerce_float64_array(y_arcsec, name="y_arcsec"),
        coerce_float64_array(ra0_deg, name="ra0_deg"),
        coerce_float64_array(dec0_deg, name="dec0_deg"),
    )
    return _tangent_to_sky_validated(x, y, ra0, dec0)


def rotate_tangent_to_frame(
    x_east: ArrayLike,
    y_north: ArrayLike,
    rotation_deg: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rotate tangent-plane offsets ``(x_east, y_north)`` into a frame rotated East of North.

    Matches ``lightcurvelynx``'s ``DetectorFootprint.rotate_to_center`` sign convention:

    .. math::
        x_{\\mathrm{frame}} = x_{\\mathrm{east}} \\cos\\theta - y_{\\mathrm{north}} \\sin\\theta, \\quad
        y_{\\mathrm{frame}} = x_{\\mathrm{east}} \\sin\\theta + y_{\\mathrm{north}} \\cos\\theta.

    A positive ``rotation_deg`` rotates the frame's ``+y_frame`` axis East of North.
    Pass ``-rotation_deg`` to apply the exact inverse transformation back to the
    tangent plane.

    Parameters
    ----------
    x_east, y_north : array-like of float
        Tangent-plane offsets (``+x`` East, ``+y`` North), broadcast with ``rotation_deg``.
    rotation_deg : array-like of float
        East-of-North frame rotation angle in degrees [deg].

    Returns
    -------
    x_frame, y_frame : tuple of numpy.ndarray of float64
        Rotated frame coordinates with the NumPy broadcast shape of all inputs.
    """
    rot = np.asarray(rotation_deg, dtype=np.float64)
    if rot.ndim == 0 and float(rot) == 0.0:
        x_b, y_b = np.broadcast_arrays(
            np.asarray(x_east, dtype=np.float64),
            np.asarray(y_north, dtype=np.float64),
        )
        return x_b.copy(), y_b.copy()
    x_e = np.asarray(x_east, dtype=np.float64)
    y_n = np.asarray(y_north, dtype=np.float64)
    theta = np.deg2rad(rot)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    return (
        np.asarray(x_e * cos_t - y_n * sin_t, dtype=np.float64),
        np.asarray(x_e * sin_t + y_n * cos_t, dtype=np.float64),
    )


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
    """
    ci = coerce_int64_array(cell_i, name="cell_i", ndim=1)
    cj = coerce_int64_array(cell_j, name="cell_j", ndim=1)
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

    order = np.lexsort((y_arr, x_arr, cj, ci))
    ci_s, cj_s, x_s, y_s = ci[order], cj[order], x_arr[order], y_arr[order]
    same_cell = (ci_s[1:] == ci_s[:-1]) & (cj_s[1:] == cj_s[:-1])
    if bool(np.any(same_cell & (x_s[1:] == x_s[:-1]) & (y_s[1:] == y_s[:-1]))):
        raise ValueError("Duplicate (cell_i, cell_j, x, y) candidate coordinates detected.")

    slots_sorted = np.zeros(n, dtype=np.int64)
    if bool(np.any(same_cell)):
        run_starts = np.empty(n, dtype=np.bool_)
        run_starts[0] = True
        run_starts[1:] = ~same_cell
        run_ids = np.cumsum(run_starts) - 1
        slots_sorted = np.arange(n, dtype=np.int64) - np.flatnonzero(run_starts)[run_ids]

    slots = np.empty(n, dtype=np.int64)
    slots[order] = slots_sorted
    return slots


class KeyedSampler:
    """Stateless, vectorized keyed random sampler and visit tangent-plane helper.

    The attached ``ObsTable`` is treated as immutable after sampler construction;
    per-visit pointings and PSF widths are lazily validated and cached on demand.

    Parameters
    ----------
    seed : int
        Non-negative integer master seed.
    survey_name : str
        Non-empty survey name mixed into all draw keys.
    obstable : ObsTable, optional
        Survey ``ObsTable`` providing visit pointings (``ra``, ``dec``) and PSF widths.
        Treated as immutable after construction.
    """

    def __init__(self, seed: int, survey_name: str, obstable: ObsTable | None = None) -> None:
        self._seed: int = require_int(seed, name="seed", min_val=0)
        self._survey_name: str = require_nonempty_str(survey_name, name="survey_name")
        self._obstable: ObsTable | None = obstable
        self._init_caches()

    def _init_caches(self) -> None:
        """Initialize empty lazy single-visit and compact multi-visit caches."""
        self._pointing_cache: dict[int, tuple[float, float]] = {}
        self._sigma_cache: dict[int, float] = {}
        self._pointing_obs_idx: NDArray[np.int64] | None = None
        self._pointing_ra0: NDArray[np.float64] | None = None
        self._pointing_dec0: NDArray[np.float64] | None = None
        self._sigma_obs_idx: NDArray[np.int64] | None = None
        self._sigma_vals: NDArray[np.float64] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state excluding lazy per-visit caches."""
        return {k: v for k, v in self.__dict__.items() if k not in _SAMPLER_CACHE_ATTRS}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore sampler state and recreate empty lazy per-visit caches."""
        self.__dict__.update(state)
        self._init_caches()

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
        """
        return cls(seed=seed_from_rng(rng), survey_name=survey_name, obstable=obstable)

    @property
    def seed(self) -> int:
        """Return the immutable non-negative integer master seed."""
        return self._seed

    @property
    def survey_name(self) -> str:
        """Return the survey name mixed into all draw keys."""
        return self._survey_name

    @property
    def obstable(self) -> ObsTable | None:
        """Return the attached survey ``ObsTable``, if any."""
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
        with np.errstate(over="ignore"):
            if obs_arr.ndim == 0 and coord_arrays:
                first_shape = coord_arrays[0].shape
                if all(c.shape == first_shape for c in coord_arrays[1:]):
                    shape = first_shape
                    rest: tuple[NDArray[Any], ...] = coord_arrays
                else:
                    broadcasted = np.broadcast_arrays(obs_arr, *coord_arrays)
                    shape = broadcasted[0].shape
                    rest = broadcasted[1:]
                obs_u64 = np.uint64(int(obs_arr.item()) & 0xFFFFFFFFFFFFFFFF)
                h_start = _mix64_scalar(np.uint64(h0 + obs_u64 * _GOLDEN + _GOLDEN))
                h = np.full(shape, h_start, dtype=np.uint64)
            else:
                broadcasted = np.broadcast_arrays(obs_arr, *coord_arrays)
                shape = broadcasted[0].shape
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
        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", allow_scalar=True)
        if obs_arr.size > 0 and int(np.min(obs_arr)) < 0:
            raise ValueError("obs_idx values must be non-negative.")
        coord_arrays = tuple(
            coerce_int64_array(c, name=f"coord[{i}]", allow_scalar=True) for i, c in enumerate(coords)
        )
        return self._hash_validated_coords(draw_name, obs_arr, coord_arrays)

    def seeds(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.uint64]:
        """Draw deterministic vectorized ``uint64`` integer seeds for public user stages.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier not starting with a reserved prefix.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of uint64
            Deterministic 64-bit unsigned integer seeds with broadcast shape.
        """
        _validate_draw_name(draw_name, require_reserved=False)
        return self._hash_coords(draw_name, obs_idx, *coords)

    def uniform(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic vectorized ``Uniform[0, 1)`` floats for public user stages.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier not starting with a reserved prefix.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of float64
            Uniform draws in ``[0.0, 1.0)`` (top 53 bits) with broadcast shape.
        """
        return _u64_to_uniform(self.seeds(draw_name, obs_idx, *coords))

    def normal(self, draw_name: str, obs_idx: ArrayLike, *coords: ArrayLike) -> NDArray[np.float64]:
        """Draw deterministic vectorized ``Normal(0, 1)`` floats for public user stages.

        Parameters
        ----------
        draw_name : str
            Non-empty draw identifier not starting with a reserved prefix.
        obs_idx : array-like of int
            Non-negative visit indices broadcast with ``coords``.
        *coords : array-like of int
            Arbitrary signed ``int64`` coordinates broadcast with ``obs_idx``.

        Returns
        -------
        numpy.ndarray of float64
            Finite symmetric standard normal draws (top 52 bits) with broadcast shape.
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

    def _get_visit_pointing(self, obs_idx: int) -> tuple[float, float]:
        """Return cached validated ``(ra0, dec0)`` [deg] for one ``obs_idx``."""
        cached = self._pointing_cache.get(obs_idx)
        if cached is not None:
            return cached
        obstable = self._require_obstable()
        n_obs = len(obstable)
        if obs_idx < 0 or obs_idx >= n_obs:
            raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")
        idx = np.array([obs_idx], dtype=np.int64)
        ra0 = float(coerce_float64_array(obstable.get_value_per_row("ra", indices=idx), name="ra")[0])
        dec0 = float(coerce_float64_array(obstable.get_value_per_row("dec", indices=idx), name="dec")[0])
        if not (math.isfinite(ra0) and math.isfinite(dec0)):
            raise ValueError(f"ObsTable pointing (ra, dec) must be finite, got ({ra0}, {dec0}).")
        if dec0 < -90.0 or dec0 > 90.0:
            raise ValueError(f"ObsTable pointing dec must lie in [-90, 90] degrees, got {dec0}.")
        pointing = (ra0, dec0)
        self._pointing_cache[obs_idx] = pointing
        return pointing

    def _get_visit_sigma(self, obs_idx: int) -> float:
        """Return cached validated Gaussian PSF ``sigma`` [arcsec] for one ``obs_idx``."""
        cached = self._sigma_cache.get(obs_idx)
        if cached is not None:
            return cached
        obstable = self._require_obstable()
        n_obs = len(obstable)
        if obs_idx < 0 or obs_idx >= n_obs:
            raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")
        sig = float(_compute_psf_sigma_validated(obstable, np.array([obs_idx], dtype=np.int64))[0])
        self._sigma_cache[obs_idx] = sig
        return sig

    def _lookup_visit_arrays(
        self,
        obs_idx_arr: NDArray[np.int64],
        fetch_single: Callable[[int], tuple[float, ...]],
        fetch_multi: Callable[[ObsTable, NDArray[np.int64]], tuple[NDArray[np.float64], ...]],
        n_out: int,
    ) -> tuple[NDArray[np.float64], ...]:
        """Fetch per-visit float arrays with bounds validation and cached single-visit fast path."""
        obstable = self._require_obstable()
        flat = obs_idx_arr.ravel()
        shape = obs_idx_arr.shape
        if flat.size == 0:
            return tuple(np.empty(shape, dtype=np.float64) for _ in range(n_out))
        first = int(flat[0])
        if flat.size == 1 or bool(np.all(flat == first)):
            vals = fetch_single(first)
            return tuple(np.full(shape, v, dtype=np.float64) for v in vals)
        n_obs = len(obstable)
        if int(np.min(flat)) < 0 or int(np.max(flat)) >= n_obs:
            raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")
        return tuple(v.reshape(shape) for v in fetch_multi(obstable, flat))

    def _lookup_visit_pointings(
        self, obs_idx_arr: NDArray[np.int64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Look up visit pointing ``(ra0, dec0)`` [deg] for an ``int64`` ``obs_idx`` array."""

        def _fetch_multi(
            tbl: ObsTable, flat: NDArray[np.int64]
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            idx_new, vals_new, pos = _probe_and_update_compact_cache(
                flat,
                self._pointing_obs_idx,
                (self._pointing_ra0, self._pointing_dec0),
                lambda miss: _fetch_validated_pointings(tbl, miss),
            )
            self._pointing_obs_idx = idx_new
            self._pointing_ra0, self._pointing_dec0 = vals_new[0], vals_new[1]
            return self._pointing_ra0[pos], self._pointing_dec0[pos]

        ra0, dec0 = self._lookup_visit_arrays(obs_idx_arr, self._get_visit_pointing, _fetch_multi, 2)
        return ra0, dec0

    def _lookup_visit_sigma(self, obs_idx_arr: NDArray[np.int64]) -> NDArray[np.float64]:
        """Look up Gaussian PSF width ``sigma`` [arcsec] for an ``int64`` ``obs_idx`` array."""

        def _fetch_multi(tbl: ObsTable, flat: NDArray[np.int64]) -> tuple[NDArray[np.float64]]:
            idx_new, vals_new, pos = _probe_and_update_compact_cache(
                flat,
                self._sigma_obs_idx,
                (self._sigma_vals,),
                lambda miss: (_compute_psf_sigma_validated(tbl, miss),),
            )
            self._sigma_obs_idx = idx_new
            self._sigma_vals = vals_new[0]
            return (self._sigma_vals[pos],)

        return self._lookup_visit_arrays(
            obs_idx_arr,
            lambda oi: (self._get_visit_sigma(oi),),
            _fetch_multi,
            1,
        )[0]

    @staticmethod
    def _broadcast_visit_coords(
        c1: ArrayLike, c2: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Validate ``obs_idx`` and broadcast ``(c1, c2, obs_idx)`` to a common shape."""
        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", allow_scalar=True)
        a1, a2, obs_b = np.broadcast_arrays(
            coerce_float64_array(c1, name="coord1"),
            coerce_float64_array(c2, name="coord2"),
            obs_arr,
        )
        return a1, a2, obs_b

    def _project_sky(
        self, ra: ArrayLike, dec: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Broadcast ``(ra, dec, obs_idx)`` and project onto each visit's TAN plane [arcsec]."""
        ra_arr, dec_arr, obs_b = self._broadcast_visit_coords(ra, dec, obs_idx)
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        x, y = _sky_to_tangent_validated(ra_arr, dec_arr, ra0, dec0)
        return x, y, obs_b

    def sky_to_tangent(
        self, ra: ArrayLike, dec: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Project sky coordinates onto the gnomonic (TAN) tangent plane of visit ``obs_idx``.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky coordinates in degrees (``dec`` in ``[-90, 90]``).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        x, y : tuple of numpy.ndarray of float64
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North), broadcast shape.
        """
        x, y, _ = self._project_sky(ra, dec, obs_idx)
        return x, y

    def tangent_to_sky(
        self, x: ArrayLike, y: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Invert tangent-plane offsets in visit ``obs_idx`` back to sky coordinates.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        ra, dec : tuple of numpy.ndarray of float64
            Sky coordinates in degrees (``ra`` in ``[0, 360)``, ``dec`` in ``[-90, 90]``).
        """
        x_arr, y_arr, obs_b = self._broadcast_visit_coords(x, y, obs_idx)
        ra0, dec0 = self._lookup_visit_pointings(obs_b)
        return _tangent_to_sky_validated(x_arr, y_arr, ra0, dec0)

    @staticmethod
    def _checked_lattice_indices(
        u_x: NDArray[np.float64], u_y: NDArray[np.float64], *, offset: float
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Convert dimensionless lattice coordinates to ``int64`` indices safely."""
        if np.any((np.abs(u_x) > _MAX_LATTICE_COORD) | (np.abs(u_y) > _MAX_LATTICE_COORD)):
            raise ValueError(
                "Lattice coordinates exceed safe int64 range; tangent offset is too large relative "
                "to PSF sigma."
            )
        return (
            np.asarray(np.floor(u_x + offset), dtype=np.int64),
            np.asarray(np.floor(u_y + offset), dtype=np.int64),
        )

    def sky_to_cell(
        self, ra: ArrayLike, dec: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Map sky coordinates in visit ``obs_idx`` to ``0.75 * sigma`` lattice cell indices.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky coordinates in degrees (``dec`` in ``[-90, 90]``).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        cell_i, cell_j : tuple of numpy.ndarray of int64
            Signed integer lattice cell indices ``floor(x / (0.75 * sigma))`` and
            ``floor(y / (0.75 * sigma))``, broadcast shape.
        """
        x, y, obs_b = self._project_sky(ra, dec, obs_idx)
        delta = LATTICE_SPACING_SIGMA * self._lookup_visit_sigma(obs_b)
        return self._checked_lattice_indices(x / delta, y / delta, offset=0.0)

    def _chunk_stencil_draws(
        self,
        x_chunk: NDArray[np.float64],
        y_chunk: NDArray[np.float64],
        sig: NDArray[np.float64],
        obs_chunk: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Build dimensionless stencil offsets and keyed normal draws for one chunk."""
        xt, yt = x_chunk / sig, y_chunk / sig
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

    def _eval_noise_field(
        self,
        x_arr: NDArray[np.float64],
        y_arr: NDArray[np.float64],
        obs_b: NDArray[np.int64],
        *,
        derivatives: bool,
    ) -> NDArray[np.float64]:
        """Evaluate tangent-plane noise field (and optional gradient/Hessian) in chunks."""
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("Noise-field tangent coordinates x and y must be finite.")
        shape, n_pts = x_arr.shape, x_arr.size
        out_shape = (6, *shape) if derivatives else shape
        sigma_all = self._lookup_visit_sigma(obs_b).ravel()
        out = np.empty((6, n_pts) if derivatives else (n_pts,), dtype=np.float64)
        if n_pts == 0:
            return out.reshape(out_shape)
        x_flat, y_flat, obs_flat = x_arr.ravel(), y_arr.ravel(), obs_b.ravel()
        inv_norm = 1.0 / _NOISE_FIELD_NORM
        for start in range(0, n_pts, _NOISE_FIELD_CHUNK_SIZE):
            stop = min(start + _NOISE_FIELD_CHUNK_SIZE, n_pts)
            sig_c = sigma_all[start:stop]
            dx_t, dy_t, z = self._chunk_stencil_draws(
                x_flat[start:stop], y_flat[start:stop], sig_c, obs_flat[start:stop]
            )
            if not derivatives:
                out[start:stop] = np.sum(_taper_weights(dx_t, dy_t) * z, axis=-1) * inv_norm
            else:
                inv_sig = inv_norm / sig_c
                inv_sig2 = inv_sig / sig_c
                scales = (inv_norm, inv_sig, inv_sig, inv_sig2, inv_sig2, inv_sig2)
                for k, (w_k, sc) in enumerate(
                    zip(_taper_weights_and_derivatives(dx_t, dy_t), scales, strict=True)
                ):
                    out[k, start:stop] = np.sum(w_k * z, axis=-1) * sc
        return out.reshape(out_shape)

    def _eval_noise_field_scalar_derivatives(self, xf: float, yf: float, oi: int) -> NoiseFieldSample:
        """Evaluate scalar ``(x, y, obs_idx)`` noise field and derivatives on a 1D ``(169,)`` stencil."""
        sig = self._get_visit_sigma(oi)
        xt, yt = xf / sig, yf / sig
        ux, uy = xt / LATTICE_SPACING_SIGMA, yt / LATTICE_SPACING_SIGMA
        if abs(ux) > _MAX_LATTICE_COORD or abs(uy) > _MAX_LATTICE_COORD:
            raise ValueError(
                "Lattice coordinates exceed safe int64 range; tangent offset is too large relative "
                "to PSF sigma."
            )
        ii = int(math.floor(ux + 0.5)) + _STENCIL_DI
        jj = int(math.floor(uy + 0.5)) + _STENCIL_DJ
        dx_t = xt - ii.astype(np.float64) * LATTICE_SPACING_SIGMA
        dy_t = yt - jj.astype(np.float64) * LATTICE_SPACING_SIGMA
        z = _u64_to_normal(
            self._hash_validated_coords(NOISE_FIELD_DRAW_NAME, np.asarray(oi, dtype=np.int64), (ii, jj))
        )
        inv_norm = 1.0 / _NOISE_FIELD_NORM
        inv_sig = inv_norm / sig
        inv_sig2 = inv_sig / sig
        scales = (inv_norm, inv_sig, inv_sig, inv_sig2, inv_sig2, inv_sig2)
        return NoiseFieldSample(
            *(
                np.asarray(np.sum(w_k * z) * sc, dtype=np.float64)
                for w_k, sc in zip(_taper_weights_and_derivatives(dx_t, dy_t), scales, strict=True)
            )
        )

    def noise_field_tangent(self, x: ArrayLike, y: ArrayLike, obs_idx: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the continuous visit noise field ``n(x, y)`` on the tangent plane.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        numpy.ndarray of float64
            Unit-variance Gaussian noise field [dimensionless], broadcast shape.
        """
        self._require_obstable()
        x_arr, y_arr, obs_b = self._broadcast_visit_coords(x, y, obs_idx)
        return self._eval_noise_field(x_arr, y_arr, obs_b, derivatives=False)

    def noise_field_tangent_derivatives(
        self, x: ArrayLike, y: ArrayLike, obs_idx: ArrayLike
    ) -> NoiseFieldSample:
        """Evaluate the noise field, gradient, and Hessian on the tangent plane.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds (``+x`` East, ``+y`` North).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        NoiseFieldSample
            ``value`` [dimensionless], ``dx``/``dy`` [arcsec^-1], ``dxx``/``dyy``/``dxy``
            [arcsec^-2], each with broadcast shape (0D ``np.ndarray`` for scalar inputs).
        """
        if (
            isinstance(x, int | float | np.integer | np.floating)
            and isinstance(y, int | float | np.integer | np.floating)
            and isinstance(obs_idx, int | np.integer)
        ):
            self._require_obstable()
            xf = require_float(x, name="coord1")
            yf = require_float(y, name="coord2")
            oi = require_int(obs_idx, name="obs_idx")
            if oi < INT64_MIN or oi > INT64_MAX:
                raise OverflowError(f"obs_idx value {oi} is outside signed int64 range.")
            return self._eval_noise_field_scalar_derivatives(xf, yf, oi)
        self._require_obstable()
        x_arr, y_arr, obs_b = self._broadcast_visit_coords(x, y, obs_idx)
        out = self._eval_noise_field(x_arr, y_arr, obs_b, derivatives=True)
        return NoiseFieldSample(*(np.asarray(out[k], dtype=np.float64) for k in range(6)))

    def noise_field(self, ra: ArrayLike, dec: ArrayLike, obs_idx: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the continuous visit noise field at sky coordinates ``(ra, dec)``.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky coordinates in degrees (``dec`` in ``[-90, 90]``).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        numpy.ndarray of float64
            Unit-variance Gaussian noise field [dimensionless], broadcast shape.
        """
        x, y, obs_b = self._project_sky(ra, dec, obs_idx)
        return self._eval_noise_field(x, y, obs_b, derivatives=False)

    def noise_field_derivatives(self, ra: ArrayLike, dec: ArrayLike, obs_idx: ArrayLike) -> NoiseFieldSample:
        """Evaluate the noise field, tangent-plane gradient, and Hessian at sky coordinates.

        Parameters
        ----------
        ra, dec : array-like of float
            Target sky coordinates in degrees (``dec`` in ``[-90, 90]``).
        obs_idx : array-like of int
            Visit indices into the attached ``ObsTable``.

        Returns
        -------
        NoiseFieldSample
            ``value`` [dimensionless], tangent-plane ``dx``/``dy`` [arcsec^-1], and
            ``dxx``/``dyy``/``dxy`` [arcsec^-2], each with broadcast shape.
        """
        x, y, obs_b = self._project_sky(ra, dec, obs_idx)
        out = self._eval_noise_field(x, y, obs_b, derivatives=True)
        return NoiseFieldSample(*(np.asarray(out[k], dtype=np.float64) for k in range(6)))


_TABULAR_DRAW_KEY_COLUMNS: tuple[str, str, str] = ("_draw_cell_i", "_draw_cell_j", "_draw_slot")


def _extract_sky_coords(
    df: pd.DataFrame, *, context: str = "Detections"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and extract finite 1D ``(ra, dec)`` float64 arrays (``dec`` in ``[-90, 90]``)."""
    for col_name in ("ra", "dec"):
        if col_name not in df.columns:
            raise ValueError(f"{context} table must provide 'ra' and 'dec' columns.")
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


def _read_explicit_tabular_draw_keys(
    df: pd.DataFrame,
    *,
    allow_derive: bool,
    context: str,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]] | None:
    """Read and validate explicit draw-key columns, or return ``None`` when derivation is allowed."""
    present = [col for col in _TABULAR_DRAW_KEY_COLUMNS if col in df.columns]
    if 0 < len(present) < len(_TABULAR_DRAW_KEY_COLUMNS):
        missing = [col for col in _TABULAR_DRAW_KEY_COLUMNS if col not in df.columns]
        raise ValueError(f"{context} table has partial tabular draw-key columns; missing {missing}.")
    if not present:
        if not allow_derive:
            raise ValueError(
                f"{context} table is missing required tabular draw-key columns "
                f"{list(_TABULAR_DRAW_KEY_COLUMNS)}."
            )
        return None
    cell_i, cell_j, slot = (
        series_to_int64(df[col], name=f"{context} draw-key column {col!r}")
        for col in _TABULAR_DRAW_KEY_COLUMNS
    )
    if slot.size > 0 and int(np.min(slot)) < 0:
        raise ValueError(f"{context} '_draw_slot' values must be non-negative.")
    return cell_i, cell_j, slot


def _resolve_tabular_draw_keys(
    det_df: pd.DataFrame,
    *,
    sampler: KeyedSampler,
    obs_idx: int,
    psf_sigma: float | None,
    cx: NDArray[np.float64] | None = None,
    cy: NDArray[np.float64] | None = None,
    context: str = "Detections",
    allow_derive: bool = True,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], bool]:
    """Validate explicit tabular draw keys or derive canonical keys from tangent ``(cx, cy)``."""
    explicit = _read_explicit_tabular_draw_keys(det_df, allow_derive=allow_derive, context=context)
    if explicit is not None:
        cell_i, cell_j, slot = explicit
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


def _has_duplicate_scene_obs(
    scene_slots: NDArray[np.int64],
    obs_idx: NDArray[np.int64],
    obs_stride: int,
) -> bool:
    """Return True if any ``(scene_slot, obs_idx)`` pair appears more than once."""
    if obs_idx.size > 0 and (int(np.min(obs_idx)) < 0 or int(np.max(obs_idx)) >= obs_stride):
        raise ValueError(f"obs_idx values must lie in [0, {obs_stride}).")
    if scene_slots.shape[0] <= 1:
        return False
    keys = scene_slots * obs_stride + obs_idx
    if bool(np.all(keys[1:] > keys[:-1])):
        return False
    if bool(np.any(keys[1:] == keys[:-1])):
        return True
    sorted_keys = np.sort(keys)
    return bool(np.any(sorted_keys[1:] == sorted_keys[:-1]))


def _resolve_tabular_draw_keys_batch(
    df: pd.DataFrame,
    *,
    scene_slots: NDArray[np.int64],
    obs_idx: NDArray[np.int64],
    obs_stride: int,
    psf_sigma: NDArray[np.float64] | None,
    sampler: KeyedSampler,
    cx: NDArray[np.float64] | None = None,
    cy: NDArray[np.float64] | None = None,
    context: str = "Detections",
    allow_derive: bool = True,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], bool, bool]:
    """Validate or derive tabular draw keys per ``(scene_id, obs_idx)`` and report duplicates."""
    explicit = _read_explicit_tabular_draw_keys(df, allow_derive=allow_derive, context=context)
    has_dups = _has_duplicate_scene_obs(scene_slots, obs_idx, obs_stride)
    if explicit is not None:
        cell_i, cell_j, slot = explicit
        if has_dups:
            _validate_unique_draw_keys(
                (scene_slots, obs_idx, cell_i, cell_j, slot),
                label="(_draw_cell_i, _draw_cell_j, _draw_slot)",
                context=context,
            )
        return cell_i, cell_j, slot, False, has_dups

    if psf_sigma is None:
        raise CompatibilityError(
            f"{context} keyless draw-key derivation requires finite positive visit.psf_sigma."
        )
    if cx is None or cy is None:
        if sampler.obstable is None:
            raise CompatibilityError(f"{context} keyless draw-key derivation requires sampler.obstable.")
        ra, dec = _extract_sky_coords(df, context=context)
        cx, cy = sampler.sky_to_tangent(ra, dec, obs_idx)

    delta = LATTICE_SPACING_SIGMA * psf_sigma
    cell_i, cell_j = KeyedSampler._checked_lattice_indices(cx / delta, cy / delta, offset=0.0)
    if not has_dups:
        return cell_i, cell_j, np.zeros(cell_i.shape[0], dtype=np.int64), True, False

    keys = scene_slots * obs_stride + obs_idx
    if bool(np.all(keys[1:] >= keys[:-1])):
        order: NDArray[np.intp] | None = None
        s_keys = keys
    else:
        order = np.argsort(keys, kind="mergesort")
        s_keys = keys[order]
    starts, stops = _sorted_run_spans(s_keys)
    slot_out = np.zeros(cell_i.shape[0], dtype=np.int64)
    for st, en in zip(starts.tolist(), stops.tolist(), strict=True):
        if en - st > 1:
            if order is None:
                slot_out[st:en] = assign_draw_slots(cell_i[st:en], cell_j[st:en], cx[st:en], cy[st:en])
            else:
                g = order[st:en]
                slot_out[g] = assign_draw_slots(cell_i[g], cell_j[g], cx[g], cy[g])
    return cell_i, cell_j, slot_out, True, True
