"""HATS HEALPix region partitioning, empty margin pixels, and spherical border utilities.

This module is intentionally a strict leaf module (importing only ``emulynx._validation``)
so ``stages``, ``scenes``, ``schema``, and ``emulate`` can share its spherical geometry,
HEALPix order bounds, and partitioning primitives without circular imports.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import astropy.units as u
import cdshealpix
import hats.pixel_math as pm
import hats.pixel_math.healpix_shim as hp
import numpy as np
from astropy.coordinates import Latitude, Longitude
from numpy.typing import ArrayLike, NDArray

from ._validation import coerce_float64_array, coerce_int64_array, require_float, require_int

__all__ = [
    "DEFAULT_MAX_HATS_ORDER",
    "MAX_HATS_ORDER",
    "SkyPartition",
    "angular_separation_arcsec",
    "angular_separation_arcsec_unit",
    "canonicalize_sky_coords",
    "objects_in_region_mask",
    "partition_sky",
    "sky_to_unit_vectors",
]

DEFAULT_MAX_HATS_ORDER: int = 10
"""Default maximum HEALPix order for HATS region alignment."""

MAX_HATS_ORDER: int = 10
"""Hard upper cap on HEALPix order for dense HATS alignment histograms."""

_FULL_SKY_ARCSEC: float = 180.0 * 3600.0
_MAX_CDSHEALPIX_ORDER: int = 29
_STAGE2_BATCH_SIZE: int = 4096

# Scale-invariant analytic HEALPix bounds across all orders (0-29): worst-case distance
# from a sheared polar-cap seam cell to outside its 1-ring is >= 0.673 * resol (> 0.5),
# and worst-case center-to-vertex circumradius at the z=2/3 seam is <= 1.045 * resol (< 1.35).
_SAFE_PIXEL_WIDTH_FACTOR: float = 0.5
_SAFE_CIRCUMRADIUS_FACTOR: float = 1.35


def _canonicalize_validated_arrays(
    ra_arr: NDArray[np.float64],
    dec_arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate finite/range bounds and canonicalize already-coerced float64 arrays."""
    if ra_arr.size == 0:
        return np.empty(ra_arr.shape, dtype=np.float64), np.empty(dec_arr.shape, dtype=np.float64)

    if not (bool(np.all(np.isfinite(ra_arr))) and bool(np.all(np.isfinite(dec_arr)))):
        raise ValueError("Sky coordinates (ra, dec) must be finite [deg].")
    if bool(np.any((dec_arr < -90.0) | (dec_arr > 90.0))):
        raise ValueError("Declination dec must lie in [-90.0, 90.0] degrees.")

    ra_canon = np.mod(ra_arr, 360.0)
    # Normalize -0.0, float rounding to 360.0, and exact poles strictly to +0.0.
    ra_canon = np.where((ra_canon == 360.0) | (ra_canon == 0.0) | (np.abs(dec_arr) == 90.0), 0.0, ra_canon)
    dec_canon = np.where(dec_arr == 0.0, 0.0, dec_arr)
    return np.asarray(ra_canon, dtype=np.float64), np.asarray(dec_canon, dtype=np.float64)


def _canonicalize_1d_sky_coords(
    ra: ArrayLike,
    dec: ArrayLike,
    *,
    caller: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate equal-length 1D ``(ra, dec)`` arrays and return canonicalized float64 arrays."""
    ra_arr = coerce_float64_array(ra, name="ra")
    dec_arr = coerce_float64_array(dec, name="dec")
    if ra_arr.ndim != 1 or dec_arr.ndim != 1:
        raise ValueError(f"{caller} expects 1D ra and dec arrays.")
    if ra_arr.shape[0] != dec_arr.shape[0]:
        raise ValueError(f"{caller} ra and dec lengths must match ({ra_arr.shape[0]} vs {dec_arr.shape[0]}).")
    return _canonicalize_validated_arrays(ra_arr, dec_arr)


def canonicalize_sky_coords(
    ra: ArrayLike,
    dec: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and canonicalize sky coordinates ``(ra, dec)`` on the celestial sphere.

    Wraps right ascension into ``[0, 360)`` degrees (normalizing ``-0.0`` and
    ``360.0`` to ``+0.0``) and sets ``ra = 0.0`` at exact poles ``|dec| == 90``
    so physically identical positions always yield identical unit vectors, exact
    zero separation, and identical HEALPix pixel ownership.

    Parameters
    ----------
    ra, dec : array-like of float
        Right ascension and declination in degrees [deg]. Must be broadcastable,
        finite, and satisfy ``-90.0 <= dec <= 90.0``.

    Returns
    -------
    ra_canon, dec_canon : tuple of numpy.ndarray of float64
        Canonicalized broadcast coordinate arrays in degrees [deg].

    Raises
    ------
    ValueError
        If any coordinate is non-finite or any declination lies outside
        ``[-90, 90]`` degrees.
    """
    ra_arr, dec_arr = np.broadcast_arrays(
        coerce_float64_array(ra, name="ra"),
        coerce_float64_array(dec, name="dec"),
    )
    return _canonicalize_validated_arrays(ra_arr, dec_arr)


def _sin_cos_deg(deg: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute quarter-turn-reduced ``(sin(deg), cos(deg))`` exact at multiples of 90 deg."""
    quad = np.rint(deg / 90.0).astype(np.int64)
    rem_rad = np.radians(deg - 90.0 * quad)
    sr = np.sin(rem_rad)
    cr = np.cos(rem_rad)
    qm = quad & 3
    sin_v = np.where(qm == 0, sr, np.where(qm == 1, cr, np.where(qm == 2, -sr, -cr)))
    cos_v = np.where(qm == 0, cr, np.where(qm == 1, -sr, np.where(qm == 2, -cr, sr)))
    return np.asarray(sin_v, dtype=np.float64), np.asarray(cos_v, dtype=np.float64)


def _chord_upper_bound(radius_arcsec: float) -> float:
    """Return conservative 3D unit-sphere chord bound covering exact great-circle ``radius_arcsec``."""
    theta_rad = min(math.radians(radius_arcsec / 3600.0), math.pi)
    return 2.0 * math.sin(0.5 * theta_rad) * (1.0 + 1e-6) + 4e-15


def _sky_to_unit_vectors_canon(
    ra_c: NDArray[np.float64],
    dec_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert already-canonicalized ``(ra_c, dec_c)`` [deg] to 3D unit vectors on ``S^2``."""
    sin_ra, cos_ra = _sin_cos_deg(ra_c)
    sin_dec, cos_dec = _sin_cos_deg(dec_c)
    return np.stack((cos_dec * cos_ra, cos_dec * sin_ra, sin_dec), axis=-1)


def sky_to_unit_vectors(ra: ArrayLike, dec: ArrayLike) -> NDArray[np.float64]:
    """Convert canonicalized ``(ra, dec)`` coordinates [deg] to 3D unit vectors on ``S^2``.

    Parameters
    ----------
    ra, dec : array-like of float
        Right ascension and declination in degrees [deg].

    Returns
    -------
    numpy.ndarray of float64
        Unit-sphere Cartesian vectors ``(cos dec cos ra, cos dec sin ra, sin dec)``
        with shape ``(*broadcast_shape, 3)``.

    Raises
    ------
    ValueError
        If any coordinate is non-finite or ``dec`` lies outside ``[-90, 90]`` degrees.
    """
    ra_c, dec_c = canonicalize_sky_coords(ra, dec)
    return _sky_to_unit_vectors_canon(ra_c, dec_c)


def angular_separation_arcsec_unit(
    u1: NDArray[np.float64],
    u2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute exact great-circle separation in arcseconds between 3D unit vectors.

    Uses ``atan2(||u1 x u2||, u1 . u2)`` for full ``float64`` accuracy from zero
    separation through exact antipodes (``180 deg = 648000.0 arcsec``).

    Parameters
    ----------
    u1, u2 : numpy.ndarray of float64
        3D unit-vector arrays broadcastable along leading axes with final axis length 3.

    Returns
    -------
    numpy.ndarray of float64
        Great-circle angular separation in arcseconds [arcsec] in ``[0, 648000]``.
    """
    cross_norm = np.linalg.norm(np.cross(u1, u2), axis=-1)
    dot = np.sum(u1 * u2, axis=-1)
    return np.asarray(np.degrees(np.arctan2(cross_norm, dot)) * 3600.0, dtype=np.float64)


def angular_separation_arcsec(
    ra1: ArrayLike,
    dec1: ArrayLike,
    ra2: ArrayLike,
    dec2: ArrayLike,
) -> NDArray[np.float64]:
    """Compute great-circle separation in arcseconds between two sky coordinate arrays.

    Uses endpoint-ordered quarter-turn-reduced Vincenty trigonometry together with exact
    great-circle identities on shared meridians, opposite meridians, and the celestial
    equator so ``angular_separation_arcsec(A, B) == angular_separation_arcsec(B, A)``
    bit-for-bit from zero separation through exact antipodes.

    Parameters
    ----------
    ra1, dec1 : array-like of float
        First right ascension and declination in degrees [deg].
    ra2, dec2 : array-like of float
        Second right ascension and declination in degrees [deg].

    Returns
    -------
    numpy.ndarray of float64
        Broadcasted great-circle angular separation in arcseconds [arcsec].

    Raises
    ------
    ValueError
        If any coordinate is non-finite or any declination lies outside ``[-90, 90]`` deg.
    """
    r1, d1 = canonicalize_sky_coords(ra1, dec1)
    r2, d2 = canonicalize_sky_coords(ra2, dec2)
    r1_b, d1_b, r2_b, d2_b = np.broadcast_arrays(r1, d1, r2, d2)
    if r1_b.size == 0:
        return np.empty(r1_b.shape, dtype=np.float64)

    # Canonicalize endpoint order so (A, B) and (B, A) execute bit-identical floating-point ops.
    swap = (r1_b > r2_b) | ((r1_b == r2_b) & (d1_b > d2_b))
    ra_a = np.where(swap, r2_b, r1_b)
    dec_a = np.where(swap, d2_b, d1_b)
    ra_b = np.where(swap, r1_b, r2_b)
    dec_b = np.where(swap, d1_b, d2_b)

    # Subtract 360 first across the RA=0/360 seam to avoid precision loss near 360 deg.
    dra_raw = ra_b - ra_a
    dra = np.where(dra_raw > 180.0, (ra_b - 360.0) - ra_a, dra_raw)
    sdra, cdra = _sin_cos_deg(dra)
    sd1, cd1 = _sin_cos_deg(dec_a)
    sd2, cd2 = _sin_cos_deg(dec_b)
    t1 = cd2 * sdra
    t2 = cd1 * sd2 - sd1 * cd2 * cdra
    num = np.hypot(t1, t2)
    den = sd1 * sd2 + cd1 * cd2 * cdra
    sep = np.degrees(np.arctan2(num, den)) * 3600.0

    # Exact great-circle identities avoid float64 trig/pi rounding on meridians, poles, and equator.
    same_meridian = (dra == 0.0) | (np.abs(dec_a) == 90.0) | (np.abs(dec_b) == 90.0)
    sep = np.where(np.abs(dra) == 180.0, (180.0 - np.abs(dec_a + dec_b)) * 3600.0, sep)
    sep = np.where(same_meridian, np.abs(dec_b - dec_a) * 3600.0, sep)
    sep = np.where((dec_a == 0.0) & (dec_b == 0.0), np.abs(dra) * 3600.0, sep)
    return np.asarray(sep, dtype=np.float64)


def _radec_to_healpix_canon(
    order: int,
    ra_canon: NDArray[np.float64],
    dec_canon: NDArray[np.float64],
) -> NDArray[np.int64]:
    """Map canonicalized 1D ``(ra, dec)`` [deg] to nested HEALPix pixels using 1 thread."""
    if ra_canon.size == 0:
        return np.empty(0, dtype=np.int64)
    lon = Longitude(ra_canon, unit=u.deg)
    lat = Latitude(dec_canon, unit=u.deg)
    pix = cdshealpix.lonlat_to_healpix(lon, lat, order, num_threads=1)
    return np.asarray(pix, dtype=np.int64)


def objects_in_region_mask(
    ra: ArrayLike,
    dec: ArrayLike,
    region: tuple[int, int],
) -> NDArray[np.bool_]:
    """Return a boolean mask of which coordinates lie inside HEALPix ``region``.

    Coordinates are canonicalized via :func:`canonicalize_sky_coords` and mapped
    with single-threaded ``cdshealpix.lonlat_to_healpix(..., num_threads=1)`` so
    worker processes never spawn oversubscribed Rayon thread pools.

    Parameters
    ----------
    ra, dec : array-like of float
        1D right ascension and declination arrays in degrees [deg].
    region : tuple of (int, int)
        Target ``(healpix_order, healpix_pixel)`` identifier.

    Returns
    -------
    numpy.ndarray of bool
        1D boolean mask of length ``len(ra)`` where True marks objects inside ``region``.

    Raises
    ------
    ValueError
        If ``region`` has an invalid ``(order, pixel)`` pair, if ``ra``/``dec`` are
        not 1D arrays of equal length, or if any coordinate is non-finite / out of range.
    """
    if not isinstance(region, tuple) or len(region) != 2:
        raise ValueError(f"region must be a (order, pixel) 2-tuple, got {region!r}.")
    order = require_int(
        region[0], name="region order", min_val=0, max_val=_MAX_CDSHEALPIX_ORDER, exc_type=ValueError
    )
    max_pixel = 12 * (4**order) - 1
    pixel = require_int(region[1], name="region pixel", min_val=0, max_val=max_pixel, exc_type=ValueError)

    ra_c, dec_c = _canonicalize_1d_sky_coords(ra, dec, caller="objects_in_region_mask")
    if ra_c.size == 0:
        return np.empty(0, dtype=np.bool_)
    pix = _radec_to_healpix_canon(order, ra_c, dec_c)
    return np.asarray(pix == pixel, dtype=np.bool_)


@dataclass(frozen=True)
class SkyPartition:
    """HATS HEALPix region partition and whole-scene border membership map.

    Attributes
    ----------
    regions : tuple of (int, int)
        All active ``(healpix_order, healpix_pixel)`` regions (both populated and
        zero-component empty margin regions), sorted deterministically by
        ``(order, pixel)`` to match high-bit ``object_id`` ordering.
    effective_order : int
        HEALPix order in ``[lowest_order, max_order]`` at which
        ``hats.pixel_math.generate_alignment`` ran and empty margin regions are
        placed (``0`` when there are zero active components).
    region_scene_ids : Mapping[tuple[int, int], tuple[int, ...]]
        Mapping from each ``region`` in ``regions`` to the ascending tuple of unique
        integer scene IDs whose complete scenes must be evaluated in that region.
        Guaranteed conservative superset of all regions containing any sky point
        within ``margin`` of any component of each scene (zero false negatives).
    empty_margin_regions : frozenset of (int, int)
        Subset of ``regions`` containing zero active components prior to margin
        expansion (a guaranteed conservative superset of unoccupied
        ``effective_order`` pixels reachable within ``margin`` of any component,
        ensuring objects drifting across populated borders are never dropped).
    """

    regions: tuple[tuple[int, int], ...]
    effective_order: int
    region_scene_ids: Mapping[tuple[int, int], tuple[int, ...]]
    empty_margin_regions: frozenset[tuple[int, int]]


def _select_filter_order(m_safe_arcsec: float) -> int:
    """Return the finest HEALPix order in ``[0, 29]`` with safe cell width > ``m_safe_arcsec``."""
    m_safe_rad = math.radians(m_safe_arcsec / 3600.0)
    k_filter = -1
    for order in range(_MAX_CDSHEALPIX_ORDER + 1):
        if _SAFE_PIXEL_WIDTH_FACTOR * float(hp.order2resol(order, arcmin=False)) > m_safe_rad:
            k_filter = order
        else:
            break
    return k_filter


def _covering_pixels_batch(
    cand_u: NDArray[np.float64],
    cand_sids: NDArray[np.int64],
    r_safe_rad: float,
    effective_order: int,
    k_filter: int,
    boundary_nbs: NDArray[np.int64] | None,
) -> Iterator[NDArray[np.int64]]:
    """Yield per-chunk unique ``(effective_order_pixel, scene_id)`` pairs covering candidates."""
    n_cand = cand_u.shape[0]
    if n_cand == 0:
        return

    if k_filter >= 0:
        start_order = k_filter
        leaf_order = (
            min(_MAX_CDSHEALPIX_ORDER, k_filter + 3) if k_filter >= effective_order else effective_order
        )
    else:
        start_order = 0
        leaf_order = effective_order

    child_offsets = np.arange(4, dtype=np.int64)
    base_order0 = np.arange(12, dtype=np.int64)
    threshold_by_order = {
        order: r_safe_rad + _SAFE_CIRCUMRADIUS_FACTOR * float(hp.order2resol(order, arcmin=False))
        for order in range(start_order, leaf_order + 1)
    }

    for start in range(0, n_cand, _STAGE2_BATCH_SIZE):
        stop = min(start + _STAGE2_BATCH_SIZE, n_cand)
        b_u = cand_u[start:stop]
        b_sids = cand_sids[start:stop]
        b_size = stop - start

        if k_filter >= 0:
            assert boundary_nbs is not None
            b_nbs = boundary_nbs[start:stop]
            valid_rows, valid_cols = np.nonzero(b_nbs >= 0)
            owner_idx = np.asarray(valid_rows, dtype=np.int64)
            cands = np.asarray(b_nbs[valid_rows, valid_cols], dtype=np.int64)
        else:
            owner_idx = np.repeat(np.arange(b_size, dtype=np.int64), 12)
            cands = np.tile(base_order0, b_size)

        for order in range(start_order, leaf_order + 1):
            if cands.size == 0:
                break
            threshold = threshold_by_order[order]
            if threshold < math.pi:
                uniq_cands, inv_raw = np.unique(cands, return_inverse=True)
                inv = np.asarray(inv_raw, dtype=np.int64).reshape(-1)
                clon, clat = cdshealpix.healpix_to_lonlat(uniq_cands, order, num_threads=1)
                lon_rad = np.asarray(clon.rad, dtype=np.float64)
                lat_rad = np.asarray(clat.rad, dtype=np.float64)
                cos_lat = np.cos(lat_rad)
                uniq_cxyz = np.stack(
                    (cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad)),
                    axis=-1,
                )
                diff = uniq_cxyz[inv] - b_u[owner_idx]
                chord_sq_max = (2.0 * math.sin(0.5 * threshold)) ** 2
                keep = (diff * diff).sum(axis=-1) <= chord_sq_max
                cands = cands[keep]
                owner_idx = owner_idx[keep]
            if order < leaf_order and cands.size > 0:
                cands = (cands[:, None] * 4 + child_offsets[None, :]).ravel()
                owner_idx = np.repeat(owner_idx, 4)

        if cands.size > 0:
            if leaf_order > effective_order:
                cands = cands >> (2 * (leaf_order - effective_order))
            yield np.unique(np.column_stack((cands, b_sids[owner_idx])), axis=0)


@dataclass(frozen=True)
class _AlignmentResult:
    """Internal HATS alignment arrays shared between order selection and margin expansion."""

    effective_order: int
    pix_max: NDArray[np.int64]
    align_order: NDArray[np.int8]
    align_pixel: NDArray[np.int64]
    comp_reg_order: NDArray[np.int64]
    comp_reg_pixel: NDArray[np.int64]


def _select_effective_order_and_alignment(
    ra_c: NDArray[np.float64],
    dec_c: NDArray[np.float64],
    *,
    max_rows: int,
    lo_order: int,
    hi_order: int,
) -> _AlignmentResult:
    """Select the coarsest valid ``effective_order`` and compute HATS region alignment arrays."""
    pix_max = _radec_to_healpix_canon(hi_order, ra_c, dec_c)
    effective_order = -1
    comp_pix_eff = np.empty(0, dtype=np.int64)
    hist = np.empty(0, dtype=np.int64)
    worst_pix, worst_count = -1, 0

    for order in range(lo_order, hi_order + 1):
        pix_o = pix_max >> (2 * (hi_order - order))
        uniq_pix, counts = np.unique(pix_o, return_counts=True)
        max_idx = int(np.argmax(counts))
        max_cnt = int(counts[max_idx])
        if max_cnt <= max_rows:
            effective_order, comp_pix_eff = order, pix_o
            hist = pm.empty_histogram(effective_order)
            hist[uniq_pix] = counts.astype(np.int64)
            break
        if order == hi_order:
            worst_pix, worst_count = int(uniq_pix[max_idx]), max_cnt

    if effective_order < 0:
        raise ValueError(
            f"Single finest-order HEALPix pixel (order={hi_order}, pixel={worst_pix}) contains "
            f"{worst_count} active components, exceeding max_rows_per_region={max_rows}."
        )

    alignment = pm.generate_alignment(
        hist,
        highest_order=effective_order,
        lowest_order=lo_order,
        threshold=max_rows,
        drop_empty_siblings=False,
    )
    npix_eff = int(hp.order2npix(effective_order))
    align_order = np.full(npix_eff, -1, dtype=np.int8)
    align_pixel = np.full(npix_eff, -1, dtype=np.int64)
    for q, entry in enumerate(alignment):
        if entry is not None:
            align_order[q], align_pixel[q] = int(entry[0]), int(entry[1])

    return _AlignmentResult(
        effective_order=effective_order,
        pix_max=pix_max,
        align_order=align_order,
        align_pixel=align_pixel,
        comp_reg_order=align_order[comp_pix_eff].astype(np.int64),
        comp_reg_pixel=align_pixel[comp_pix_eff],
    )


def _resolve_margin_target(
    q: int, aligned: _AlignmentResult, empty_margin_regions: set[tuple[int, int]]
) -> tuple[int, int]:
    """Resolve effective-order pixel ``q`` to its aligned region or record an empty margin region."""
    ao = int(aligned.align_order[q])
    if ao >= 0:
        return (ao, int(aligned.align_pixel[q]))
    target = (aligned.effective_order, q)
    empty_margin_regions.add(target)
    return target


def _expand_margin_regions(
    ra_c: NDArray[np.float64],
    dec_c: NDArray[np.float64],
    labels_arr: NDArray[np.int64],
    aligned: _AlignmentResult,
    *,
    hi_order: int,
    margin_f: float,
    region_scene_sets: dict[tuple[int, int], set[int]],
) -> set[tuple[int, int]]:
    """Update ``region_scene_sets`` in place for ``margin_f > 0`` and return empty-margin regions."""
    empty_margin_regions: set[tuple[int, int]] = set()
    if margin_f >= _FULL_SKY_ARCSEC:
        all_scenes = {int(s) for s in np.unique(labels_arr).tolist()}
        for q in range(aligned.align_order.shape[0]):
            target = _resolve_margin_target(q, aligned, empty_margin_regions)
            region_scene_sets.setdefault(target, set()).update(all_scenes)
        return empty_margin_regions

    m_safe = min(margin_f * (1.0 + 1e-6) + 1e-6, _FULL_SKY_ARCSEC)
    r_safe_rad = math.radians(m_safe / 3600.0)
    k_filter = _select_filter_order(m_safe)

    # Stage 1: fast O(N) vectorized interior rejection using 1-ring neighbours at k_filter.
    boundary_nbs: NDArray[np.int64] | None = None
    if k_filter < 0:
        boundary_indices = np.arange(ra_c.shape[0], dtype=np.int64)
    else:
        k_pix = (
            aligned.pix_max >> (2 * (hi_order - k_filter))
            if k_filter <= hi_order
            else _radec_to_healpix_canon(k_filter, ra_c, dec_c)
        )
        all_nbs = np.asarray(cdshealpix.neighbours(k_pix, k_filter, num_threads=1), dtype=np.int64)
        deep_mask = aligned.comp_reg_order > k_filter
        shifts = 2 * np.maximum(k_filter - aligned.comp_reg_order, 0)[:, None]
        ancestors = np.maximum(all_nbs, 0) >> shifts
        interior = (~deep_mask) & np.all(
            (all_nbs < 0) | (ancestors == aligned.comp_reg_pixel[:, None]), axis=1
        )
        boundary_indices = np.flatnonzero(~interior)
        boundary_nbs = all_nbs[boundary_indices] if boundary_indices.size > 0 else None

    # Stage 2: batched zero-false-negative hierarchical circumradius search on candidates.
    if boundary_indices.size > 0:
        cand_u = _sky_to_unit_vectors_canon(ra_c[boundary_indices], dec_c[boundary_indices])
        for chunk_pairs in _covering_pixels_batch(
            cand_u=cand_u,
            cand_sids=labels_arr[boundary_indices],
            r_safe_rad=r_safe_rad,
            effective_order=aligned.effective_order,
            k_filter=k_filter,
            boundary_nbs=boundary_nbs,
        ):
            for q, sid in chunk_pairs.tolist():
                target = _resolve_margin_target(q, aligned, empty_margin_regions)
                region_scene_sets.setdefault(target, set()).add(sid)
    return empty_margin_regions


def partition_sky(
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    scene_labels: NDArray[np.int64],
    *,
    max_rows_per_region: int,
    margin: float,
    max_order: int = DEFAULT_MAX_HATS_ORDER,
    lowest_order: int = 0,
) -> SkyPartition:
    """Partition active sky components into disjoint HATS HEALPix regions with border scenes.

    Computes the coarsest HEALPix ``effective_order`` in ``[lowest_order, max_order]``
    where every pixel holds at most ``max_rows_per_region`` components, runs
    ``hats.pixel_math.generate_alignment(..., drop_empty_siblings=False)``, adds
    unoccupied ``effective_order`` pixels reachable within ``margin`` as empty margin
    regions via a zero-false-negative hierarchical circumradius search, and assigns
    every complete scene touching a region or its ``margin`` to that region.

    Parameters
    ----------
    ra, dec : numpy.ndarray of float64
        1D component sky coordinates in degrees [deg] of equal length ``N``.
    scene_labels : numpy.ndarray of int64
        1D integer scene label per component of length ``N``.
    max_rows_per_region : int
        Soft target maximum number of active components per populated HEALPix pixel
        (strictly positive integer).
    margin : float
        Sky border margin in arcseconds [arcsec] (finite, ``>= 0.0``).
    max_order : int, default 10
        Maximum HEALPix order in ``[0, MAX_HATS_ORDER]`` allowed for alignment.
    lowest_order : int, default 0
        Minimum HEALPix order in ``[0, max_order]`` allowed for alignment.

    Returns
    -------
    SkyPartition
        Disjoint sorted region partition, ``effective_order``, per-region complete
        scene lists, and empty margin region set.

    Raises
    ------
    TypeError
        If ``scene_labels`` is boolean or non-integer.
    ValueError
        If coordinate arrays are invalid, parameters are out of range, or a single
        ``max_order`` HEALPix pixel exceeds ``max_rows_per_region``.
    """
    max_rows = require_int(max_rows_per_region, name="max_rows_per_region", min_val=1, exc_type=ValueError)
    margin_f = require_float(margin, name="margin", min_val=0.0)
    hi_order = require_int(
        max_order, name="max_order", min_val=0, max_val=MAX_HATS_ORDER, exc_type=ValueError
    )
    lo_order = require_int(
        lowest_order, name="lowest_order", min_val=0, max_val=hi_order, exc_type=ValueError
    )

    labels_arr = coerce_int64_array(scene_labels, name="scene_labels", ndim=1)
    ra_c, dec_c = _canonicalize_1d_sky_coords(ra, dec, caller="partition_sky")
    n_comp = ra_c.shape[0]
    if n_comp != labels_arr.shape[0]:
        raise ValueError(
            f"partition_sky ra, dec, and scene_labels lengths must match ({n_comp} vs {labels_arr.shape[0]})."
        )
    if n_comp == 0:
        return SkyPartition(
            regions=(), effective_order=0, region_scene_ids={}, empty_margin_regions=frozenset()
        )

    aligned = _select_effective_order_and_alignment(
        ra_c, dec_c, max_rows=max_rows, lo_order=lo_order, hi_order=hi_order
    )

    # Assign every component's owning populated region to its complete scene.
    region_scene_sets: dict[tuple[int, int], set[int]] = {}
    triples = np.column_stack((aligned.comp_reg_order, aligned.comp_reg_pixel, labels_arr))
    for r_ord, r_pix, sid in np.unique(triples, axis=0).tolist():
        region_scene_sets.setdefault((int(r_ord), int(r_pix)), set()).add(int(sid))

    empty_margin_regions: set[tuple[int, int]] = set()
    if margin_f > 0.0:
        empty_margin_regions = _expand_margin_regions(
            ra_c,
            dec_c,
            labels_arr,
            aligned,
            hi_order=hi_order,
            margin_f=margin_f,
            region_scene_sets=region_scene_sets,
        )

    regions = tuple(sorted(region_scene_sets.keys()))
    region_scene_ids = {reg: tuple(sorted(region_scene_sets[reg])) for reg in regions}
    return SkyPartition(
        regions=regions,
        effective_order=aligned.effective_order,
        region_scene_ids=region_scene_ids,
        empty_margin_regions=frozenset(empty_margin_regions),
    )
