"""HATS HEALPix region partitioning, empty margin pixels, and spherical border utilities.

This module is intentionally a strict leaf module (importing only ``emulynx._validation``)
so ``stages``, ``scenes``, ``schema``, and ``emulate`` can share its spherical geometry,
HEALPix order bounds, and partitioning primitives without circular imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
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
    if ra_arr.size == 0:
        return np.empty(ra_arr.shape, dtype=np.float64), np.empty(dec_arr.shape, dtype=np.float64)

    if not (bool(np.all(np.isfinite(ra_arr))) and bool(np.all(np.isfinite(dec_arr)))):
        raise ValueError("Sky coordinates (ra, dec) must be finite [deg].")
    if bool(np.any((dec_arr < -90.0) | (dec_arr > 90.0))):
        raise ValueError("Declination dec must lie in [-90.0, 90.0] degrees.")

    ra_canon = np.mod(ra_arr, 360.0)
    # Normalize -0.0 or float rounding to 360.0 strictly to +0.0.
    ra_canon = np.where((ra_canon == 360.0) | (ra_canon == 0.0), 0.0, ra_canon)
    ra_canon = np.where(np.abs(dec_arr) == 90.0, 0.0, ra_canon)
    dec_canon = np.where(dec_arr == 0.0, 0.0, dec_arr)
    return np.asarray(ra_canon, dtype=np.float64), np.asarray(dec_canon, dtype=np.float64)


def _sky_to_unit_vectors_canon(
    ra_c: NDArray[np.float64],
    dec_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert already-canonicalized ``(ra_c, dec_c)`` [deg] to 3D unit vectors on ``S^2``."""
    ra_rad = np.radians(ra_c)
    dec_rad = np.radians(dec_c)
    cos_dec = np.cos(dec_rad)
    return np.stack(
        (cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad)),
        axis=-1,
    )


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
    sep = np.where(same_meridian, np.abs(dec_b - dec_a) * 3600.0, sep)
    sep = np.where(np.abs(dra) == 180.0, (180.0 - np.abs(dec_a + dec_b)) * 3600.0, sep)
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
        region[0], name="region order", min_val=0, max_val=_MAX_CDSHEALPIX_ORDER, type_exc=ValueError
    )
    max_pixel = 12 * (4**order) - 1
    pixel = require_int(region[1], name="region pixel", min_val=0, max_val=max_pixel, type_exc=ValueError)

    ra_arr = coerce_float64_array(ra, name="ra")
    dec_arr = coerce_float64_array(dec, name="dec")
    if ra_arr.ndim != 1 or dec_arr.ndim != 1:
        raise ValueError("objects_in_region_mask expects 1D ra and dec arrays.")
    if ra_arr.shape[0] != dec_arr.shape[0]:
        raise ValueError(
            f"objects_in_region_mask ra and dec lengths must match ({ra_arr.shape[0]} vs {dec_arr.shape[0]})."
        )
    if ra_arr.size == 0:
        return np.empty(0, dtype=np.bool_)

    ra_c, dec_c = canonicalize_sky_coords(ra_arr, dec_arr)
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
    k_filter = -1
    for order in range(_MAX_CDSHEALPIX_ORDER + 1):
        safe_width_arcsec = _SAFE_PIXEL_WIDTH_FACTOR * float(hp.order2resol(order, arcmin=True)) * 60.0
        if safe_width_arcsec > m_safe_arcsec:
            k_filter = order
        else:
            break
    return k_filter


def _stage1_interior_filter(
    k_filter: int,
    ra_c: NDArray[np.float64],
    dec_c: NDArray[np.float64],
    comp_reg_order: NDArray[np.int64],
    comp_reg_pixel: NDArray[np.int64],
    idx: NDArray[np.int64] | None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return ``(boundary_indices, boundary_nbs)`` for components failing 1-ring interior containment."""
    sub_ra = ra_c if idx is None else ra_c[idx]
    sub_dec = dec_c if idx is None else dec_c[idx]
    sub_ord = comp_reg_order if idx is None else comp_reg_order[idx]
    sub_pix_reg = comp_reg_pixel if idx is None else comp_reg_pixel[idx]
    sub_pix = _radec_to_healpix_canon(k_filter, sub_ra, sub_dec)
    nbs = np.asarray(cdshealpix.neighbours(sub_pix, k_filter, num_threads=1), dtype=np.int64)
    shifts = (2 * (k_filter - sub_ord))[:, None]
    ancestors = np.maximum(nbs, 0) >> shifts
    all_same = np.all((nbs < 0) | (ancestors == sub_pix_reg[:, None]), axis=1)
    fail_local = np.flatnonzero(~all_same)
    fail_idx = fail_local if idx is None else idx[fail_local]
    return fail_idx, nbs[fail_local]


def _covering_pixels_batch(
    cand_u: NDArray[np.float64],
    cand_sids: NDArray[np.int64],
    r_safe_rad: float,
    effective_order: int,
    k_filter: int,
    boundary_nbs: NDArray[np.int64] | None,
) -> NDArray[np.int64]:
    """Return unique ``(effective_order_pixel, scene_id)`` pairs covering a batch of candidates."""
    n_cand = cand_u.shape[0]
    if n_cand == 0:
        return np.empty((0, 2), dtype=np.int64)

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
    rmax_by_order = {
        order: _SAFE_CIRCUMRADIUS_FACTOR * math.radians(float(hp.order2resol(order, arcmin=True)) / 60.0)
        for order in range(start_order, leaf_order + 1)
    }
    pair_chunks: list[NDArray[np.int64]] = []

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
            cxyz = uniq_cxyz[inv]
            u_owners = b_u[owner_idx]
            cross_norm = np.linalg.norm(np.cross(cxyz, u_owners), axis=-1)
            dot = np.sum(cxyz * u_owners, axis=-1)
            dist_rad = np.arctan2(cross_norm, dot)

            keep = dist_rad <= r_safe_rad + rmax_by_order[order]
            cands = cands[keep]
            owner_idx = owner_idx[keep]
            if order < leaf_order and cands.size > 0:
                cands = (cands[:, None] * 4 + child_offsets[None, :]).ravel()
                owner_idx = np.repeat(owner_idx, 4)

        if cands.size > 0:
            if leaf_order > effective_order:
                cands = cands >> (2 * (leaf_order - effective_order))
            chunk_pairs = np.column_stack((cands, b_sids[owner_idx]))
            pair_chunks.append(np.unique(chunk_pairs, axis=0))

    if not pair_chunks:
        return np.empty((0, 2), dtype=np.int64)
    if len(pair_chunks) == 1:
        return pair_chunks[0]
    return np.unique(np.vstack(pair_chunks), axis=0)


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
    max_rows = require_int(max_rows_per_region, name="max_rows_per_region", min_val=1, type_exc=ValueError)
    margin_f = require_float(margin, name="margin", min_val=0.0)
    hi_order = require_int(
        max_order, name="max_order", min_val=0, max_val=MAX_HATS_ORDER, type_exc=ValueError
    )
    lo_order = require_int(
        lowest_order, name="lowest_order", min_val=0, max_val=hi_order, type_exc=ValueError
    )

    ra_arr = coerce_float64_array(ra, name="ra")
    dec_arr = coerce_float64_array(dec, name="dec")
    labels_arr = coerce_int64_array(scene_labels, name="scene_labels", ndim=1)
    if ra_arr.ndim != 1 or dec_arr.ndim != 1:
        raise ValueError("partition_sky expects 1D ra, dec, and scene_labels arrays.")
    if not (ra_arr.shape[0] == dec_arr.shape[0] == labels_arr.shape[0]):
        raise ValueError(
            "partition_sky ra, dec, and scene_labels lengths must match "
            f"({ra_arr.shape[0]}, {dec_arr.shape[0]}, {labels_arr.shape[0]})."
        )

    n_comp = ra_arr.shape[0]
    if n_comp == 0:
        return SkyPartition(
            regions=(),
            effective_order=0,
            region_scene_ids={},
            empty_margin_regions=frozenset(),
        )

    ra_c, dec_c = canonicalize_sky_coords(ra_arr, dec_arr)

    # 1. Single lonlat_to_healpix call at max_order; shift down to find coarsest effective_order.
    pix_max = _radec_to_healpix_canon(hi_order, ra_c, dec_c)
    effective_order = -1
    comp_pix_eff = np.empty(0, dtype=np.int64)
    hist = np.empty(0, dtype=np.int64)
    worst_pix = -1
    worst_count = 0

    for order in range(lo_order, hi_order + 1):
        pix_o = pix_max >> (2 * (hi_order - order))
        uniq_pix, counts = np.unique(pix_o, return_counts=True)
        max_idx = int(np.argmax(counts))
        max_cnt = int(counts[max_idx])
        if max_cnt <= max_rows:
            effective_order = order
            comp_pix_eff = pix_o
            hist = pm.empty_histogram(effective_order)
            hist[uniq_pix] = counts.astype(np.int64)
            break
        if order == hi_order:
            worst_pix = int(uniq_pix[max_idx])
            worst_count = max_cnt

    if effective_order < 0:
        raise ValueError(
            f"Single finest-order HEALPix pixel (order={hi_order}, pixel={worst_pix}) contains "
            f"{worst_count} active components, exceeding max_rows_per_region={max_rows}."
        )

    # 2. Run HATS generate_alignment at effective_order with explicit drop_empty_siblings=False.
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
            align_order[q] = int(entry[0])
            align_pixel[q] = int(entry[1])

    comp_reg_order = align_order[comp_pix_eff].astype(np.int64)
    comp_reg_pixel = align_pixel[comp_pix_eff]

    # 3. Assign every component's owning populated region to its complete scene.
    region_scene_sets: dict[tuple[int, int], set[int]] = {}
    triples = np.column_stack((comp_reg_order, comp_reg_pixel, labels_arr))
    uniq_triples = np.unique(triples, axis=0)
    for r_ord, r_pix, sid in uniq_triples.tolist():
        region_scene_sets.setdefault((int(r_ord), int(r_pix)), set()).add(int(sid))

    empty_margin_regions: set[tuple[int, int]] = set()

    # 4. Expand margins and add unoccupied effective_order margin pixels when margin > 0.
    if margin_f > 0.0:
        if margin_f >= _FULL_SKY_ARCSEC:
            all_scenes = {int(s) for s in np.unique(labels_arr).tolist()}
            for q in range(npix_eff):
                ao = int(align_order[q])
                if ao >= 0:
                    target_reg = (ao, int(align_pixel[q]))
                else:
                    target_reg = (effective_order, q)
                    empty_margin_regions.add(target_reg)
                region_scene_sets.setdefault(target_reg, set()).update(all_scenes)
        else:
            m_safe = min(margin_f * (1.0 + 1e-6) + 1e-6, _FULL_SKY_ARCSEC)
            r_safe_rad = math.radians(m_safe / 3600.0)
            k_filter = _select_filter_order(m_safe)

            # Stage 1: fast O(N) vectorized interior rejection using 1-ring neighbours at k_filter.
            boundary_nbs: NDArray[np.int64] | None = None
            if k_filter < 0:
                boundary_indices = np.arange(n_comp, dtype=np.int64)
            else:
                deep_mask = comp_reg_order > k_filter
                if not bool(np.any(deep_mask)):
                    boundary_indices, fail_nbs = _stage1_interior_filter(
                        k_filter, ra_c, dec_c, comp_reg_order, comp_reg_pixel, idx=None
                    )
                    boundary_nbs = fail_nbs if boundary_indices.size > 0 else None
                else:
                    check_idx = np.flatnonzero(~deep_mask)
                    deep_idx = np.flatnonzero(deep_mask)
                    idx_parts: list[NDArray[np.int64]] = []
                    nbs_parts: list[NDArray[np.int64]] = []
                    if check_idx.size > 0:
                        f_idx, f_nbs = _stage1_interior_filter(
                            k_filter, ra_c, dec_c, comp_reg_order, comp_reg_pixel, idx=check_idx
                        )
                        if f_idx.size > 0:
                            idx_parts.append(f_idx)
                            nbs_parts.append(f_nbs)
                    deep_pix = _radec_to_healpix_canon(k_filter, ra_c[deep_idx], dec_c[deep_idx])
                    deep_nbs = np.asarray(
                        cdshealpix.neighbours(deep_pix, k_filter, num_threads=1), dtype=np.int64
                    )
                    idx_parts.append(deep_idx)
                    nbs_parts.append(deep_nbs)
                    boundary_indices = np.concatenate(idx_parts)
                    boundary_nbs = np.vstack(nbs_parts)

            # Stage 2: batched zero-false-negative hierarchical circumradius search on candidates.
            if boundary_indices.size > 0:
                cand_u = _sky_to_unit_vectors_canon(ra_c[boundary_indices], dec_c[boundary_indices])
                touched_pairs = _covering_pixels_batch(
                    cand_u=cand_u,
                    cand_sids=labels_arr[boundary_indices],
                    r_safe_rad=r_safe_rad,
                    effective_order=effective_order,
                    k_filter=k_filter,
                    boundary_nbs=boundary_nbs,
                )
                for q, sid in touched_pairs.tolist():
                    ao = int(align_order[q])
                    if ao >= 0:
                        target_reg = (ao, int(align_pixel[q]))
                    else:
                        target_reg = (effective_order, q)
                        empty_margin_regions.add(target_reg)
                    region_scene_sets.setdefault(target_reg, set()).add(sid)

    regions = tuple(sorted(region_scene_sets.keys()))
    region_scene_ids: dict[tuple[int, int], tuple[int, ...]] = {
        reg: tuple(sorted(region_scene_sets[reg])) for reg in regions
    }
    return SkyPartition(
        regions=regions,
        effective_order=effective_order,
        region_scene_ids=region_scene_ids,
        empty_margin_regions=frozenset(empty_margin_regions),
    )
