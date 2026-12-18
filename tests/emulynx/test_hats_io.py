"""Unit and geometric regression tests for emulynx.hats_io."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import astropy.units as u
import cdshealpix
import hats.pixel_math as pm
import hats.pixel_math.healpix_shim as hp
import numpy as np
import pytest
from hats.pixel_math.healpix_pixel import HealpixPixel
from hats.pixel_tree.pixel_tree import PixelTree

from emulynx.hats_io import (
    DEFAULT_MAX_HATS_ORDER,
    MAX_HATS_ORDER,
    SkyPartition,
    angular_separation_arcsec,
    angular_separation_arcsec_unit,
    canonicalize_sky_coords,
    objects_in_region_mask,
    partition_sky,
    sky_to_unit_vectors,
)


def _assert_regions_disjoint(regions: tuple[tuple[int, int], ...]) -> None:
    """Assert pairwise disjointness via both HATS PixelTree and explicit ancestor checks."""
    if not regions:
        return
    hp_pixels = [HealpixPixel(order, pix) for order, pix in regions]
    tree = PixelTree.from_healpix(hp_pixels)
    assert len(tree.get_healpix_pixels()) == len(regions)

    region_set = set(regions)
    for order, pix in regions:
        for anc_order in range(order):
            anc_pix = pix >> (2 * (order - anc_order))
            assert (anc_order, anc_pix) not in region_set, (
                f"Overlapping ancestor {(anc_order, anc_pix)} found for {(order, pix)}."
            )


def _displace_on_sphere(
    ra_deg: float, dec_deg: float, offset_arcsec: np.ndarray, pos_angle_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Displace a point on S^2 along great circles by ``offset_arcsec`` at ``pos_angle_rad``."""
    u0 = sky_to_unit_vectors(ra_deg, dec_deg)
    # Build orthonormal tangent basis (e1, e2) at u0 (works cleanly even at exact poles).
    ref = np.array([0.0, 0.0, 1.0]) if abs(float(u0[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, u0)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u0, e1)

    rho = np.radians(offset_arcsec / 3600.0)
    tangent = np.cos(pos_angle_rad)[:, None] * e1[None, :] + np.sin(pos_angle_rad)[:, None] * e2[None, :]
    u = np.cos(rho)[:, None] * u0[None, :] + np.sin(rho)[:, None] * tangent
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    dec_out = np.degrees(np.arcsin(np.clip(u[:, 2], -1.0, 1.0)))
    ra_out = np.mod(np.degrees(np.arctan2(u[:, 1], u[:, 0])), 360.0)
    return ra_out, dec_out


def test_canonicalize_unit_vectors_and_separation() -> None:
    """Canonicalization aligns wrap/poles and atan2 separation is exact from 0 to 180 deg."""
    ra_c, dec_c = canonicalize_sky_coords(360.0, 10.0)
    assert float(ra_c) == 0.0 and float(dec_c) == 10.0

    ra_neg0, dec_neg0 = canonicalize_sky_coords(-0.0, 10.0)
    assert float(ra_neg0) == 0.0 and not math.copysign(1.0, float(ra_neg0)) < 0.0
    assert float(dec_neg0) == 10.0

    # Review Focus #2: exact poles map all RAs to canonical ra = 0.0.
    ra_np, dec_np = canonicalize_sky_coords(90.0, 90.0)
    assert float(ra_np) == 0.0 and float(dec_np) == 90.0
    ra_sp, dec_sp = canonicalize_sky_coords(270.0, -90.0)
    assert float(ra_sp) == 0.0 and float(dec_sp) == -90.0

    assert float(angular_separation_arcsec(0.0, 90.0, 90.0, 90.0)) == 0.0
    assert float(angular_separation_arcsec(0.0, 10.0, 360.0, 10.0)) == 0.0
    assert float(angular_separation_arcsec(0.0, 0.0, 10.0 / 3600.0, 0.0)) == 10.0
    assert float(angular_separation_arcsec(10.0, 0.0, 190.0, 0.0)) == 648000.0
    # Exact ordinary separations and rotated antipodes must not round below exact thresholds.
    assert float(angular_separation_arcsec(3.0, 0.0, 4.0, 0.0)) == 3600.0
    assert float(angular_separation_arcsec(120.0, 0.0, 121.0, 0.0)) == 3600.0
    assert float(angular_separation_arcsec(359.5, 0.0, 0.5, 0.0)) == 3600.0
    assert float(angular_separation_arcsec(10.0, 20.0, 10.0, 21.0)) == 3600.0
    assert float(angular_separation_arcsec(60.0, 0.0, 240.0, 0.0)) == 648000.0
    assert float(angular_separation_arcsec(10.0, 30.0, 190.0, -30.0)) == 648000.0
    assert float(angular_separation_arcsec(37.0, 45.0, 127.0, 0.0)) == 324000.0
    # Endpoint-ordered symmetry & exact RA-seam / polar meridian identities.
    sep_ab = float(angular_separation_arcsec(0.0, 10.0, 0.0014103251805848047, 10.00240562315311))
    sep_ba = float(angular_separation_arcsec(0.0014103251805848047, 10.00240562315311, 0.0, 10.0))
    assert sep_ab == sep_ba
    sep_seam_ab = float(angular_separation_arcsec(359.99998, 0.0, 0.00248, 0.0))
    sep_seam_ba = float(angular_separation_arcsec(0.00248, 0.0, 359.99998, 0.0))
    assert sep_seam_ab == sep_seam_ba and sep_seam_ab >= 9.0 and sep_seam_ab == pytest.approx(9.0, rel=1e-10)
    assert float(angular_separation_arcsec(0.0, 90.0, 4.0, 89.998046875)) == 7.03125
    assert float(angular_separation_arcsec(4.0, 89.998046875, 0.0, 90.0)) == 7.03125

    # Unit-vector helper matches angular_separation_arcsec.
    u1 = sky_to_unit_vectors(np.array([0.0, 359.999]), np.array([0.0, 0.0]))
    u2 = sky_to_unit_vectors(np.array([10.0 / 3600.0, 0.001]), np.array([0.0, 0.0]))
    seps = angular_separation_arcsec_unit(u1, u2)
    assert seps[0] == 10.0
    assert seps[1] == pytest.approx(7.2, rel=1e-12)

    for bad_ra, bad_dec in (
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (0.0, float("nan")),
        (0.0, 90.0001),
        (0.0, -90.0001),
    ):
        with pytest.raises(ValueError):
            canonicalize_sky_coords(bad_ra, bad_dec)


def test_objects_in_region_mask() -> None:
    """objects_in_region_mask handles empty arrays, RA wrap, canonical poles, and invalid regions."""
    empty_mask = objects_in_region_mask(np.array([]), np.array([]), (0, 0))
    assert empty_mask.dtype == np.bool_ and empty_mask.shape == (0,)

    # Negative and >360 RA wrap identically to canonical [0, 360).
    p_ref = int(hp.radec2pix(2, 0.0, 0.0)[0])
    mask_wrap = objects_in_region_mask(
        np.array([-360.0, 0.0, 360.0, 180.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        (2, p_ref),
    )
    assert mask_wrap.tolist() == [True, True, True, False]

    # Review Focus #2: exact poles at different RAs share the same canonical pixel.
    pole_pix = int(hp.radec2pix(0, 0.0, 90.0)[0])
    pole_mask = objects_in_region_mask(
        np.array([0.0, 90.0, 180.0, 270.0]),
        np.array([90.0, 90.0, 90.0, 90.0]),
        (0, pole_pix),
    )
    assert pole_mask.tolist() == [True, True, True, True]

    for bad_region in ((-1, 0), (30, 0), (0, -1), (0, 12), (True, 0)):  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            objects_in_region_mask(np.array([0.0]), np.array([0.0]), bad_region)  # type: ignore[arg-type]


def test_partition_sky_empty_and_adaptive_alignment_parity() -> None:
    """Empty inputs return empty partition; adaptive alignment matches direct order-max HATS alignment."""
    assert DEFAULT_MAX_HATS_ORDER == 10
    assert MAX_HATS_ORDER == 10

    empty_part = partition_sky(
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.int64),
        max_rows_per_region=100,
        margin=10.0,
    )
    assert empty_part == SkyPartition(
        regions=(),
        effective_order=0,
        region_scene_ids={},
        empty_margin_regions=frozenset(),
    )

    # Multi-cluster sky: verify populated regions match direct max_order generate_alignment verbatim.
    rng = np.random.default_rng(1234)
    ra = np.concatenate(
        [
            rng.uniform(10.0, 18.0, size=60),
            rng.uniform(180.0, 220.0, size=40),
            rng.uniform(350.0, 359.5, size=25),
        ]
    )
    dec = np.concatenate(
        [
            rng.uniform(-5.0, 5.0, size=60),
            rng.uniform(-30.0, 30.0, size=40),
            rng.uniform(10.0, 25.0, size=25),
        ]
    )
    scene_labels = np.arange(len(ra), dtype=np.int64)

    part = partition_sky(ra, dec, scene_labels, max_rows_per_region=15, margin=10.0, max_order=4)
    assert list(part.regions) == sorted(part.regions)
    _assert_regions_disjoint(part.regions)

    # Compare populated regions against direct full max_order=4 generate_alignment.
    hist_max = pm.empty_histogram(4)
    pix_max = hp.radec2pix(4, ra, dec)
    uniq, counts = np.unique(pix_max, return_counts=True)
    hist_max[uniq] = counts
    direct_align = pm.generate_alignment(
        hist_max, highest_order=4, lowest_order=0, threshold=15, drop_empty_siblings=False
    )
    expected_populated = {(int(entry[0]), int(entry[1])) for entry in direct_align if entry is not None}
    actual_populated = set(part.regions) - set(part.empty_margin_regions)
    assert actual_populated == expected_populated

    # Overflowing a single max_order pixel raises ValueError cleanly.
    dense_ra = np.full(10, 45.0, dtype=np.float64)
    dense_dec = np.full(10, 20.0, dtype=np.float64)
    with pytest.raises(ValueError, match="exceeding max_rows_per_region"):
        partition_sky(
            dense_ra,
            dense_dec,
            np.arange(10, dtype=np.int64),
            max_rows_per_region=5,
            margin=10.0,
            max_order=2,
        )


def test_partition_sky_empty_margin_regions_and_complete_scene_replication() -> None:
    """Empty margin regions cover near-edge borders tightly and complete scenes replicate cleanly."""
    dec_edge = math.degrees(math.asin(2.0 / 3.0))

    # 5" south of the order-0 cap edge (pixel 4) with margin=10" -> empty pixels 0 and 3 added.
    part_near = partition_sky(
        np.array([0.0]),
        np.array([dec_edge - 5.0 / 3600.0]),
        np.array([7], dtype=np.int64),
        max_rows_per_region=100,
        margin=10.0,
    )
    assert part_near.effective_order == 0
    assert (0, 4) in part_near.regions and (0, 4) not in part_near.empty_margin_regions
    assert (0, 0) in part_near.empty_margin_regions
    assert (0, 3) in part_near.empty_margin_regions
    for reg in ((0, 0), (0, 3), (0, 4)):
        assert part_near.region_scene_ids[reg] == (7,)
    _assert_regions_disjoint(part_near.regions)

    # 50" south of the same edge with margin=10" -> no spurious empty margin regions.
    part_far = partition_sky(
        np.array([0.0]),
        np.array([dec_edge - 50.0 / 3600.0]),
        np.array([7], dtype=np.int64),
        max_rows_per_region=100,
        margin=10.0,
    )
    assert part_far.regions == ((0, 4),)
    assert part_far.empty_margin_regions == frozenset()

    # Multi-component scene straddling pixels 4 and 0 with margin=0.0 replicates completely into both.
    part_zero = partition_sky(
        np.array([0.0, 0.0]),
        np.array([dec_edge - 5.0 / 3600.0, dec_edge + 5.0 / 3600.0]),
        np.array([3, 3], dtype=np.int64),
        max_rows_per_region=100,
        margin=0.0,
    )
    assert part_zero.empty_margin_regions == frozenset()
    assert set(part_zero.regions) == {(0, 0), (0, 4)}
    assert part_zero.region_scene_ids[(0, 0)] == (3,)
    assert part_zero.region_scene_ids[(0, 4)] == (3,)

    # Review Focus #2: exact pole at margin=0.0 owns (90, 90) via canonicalization.
    part_pole = partition_sky(
        np.array([0.0]),
        np.array([90.0]),
        np.array([0], dtype=np.int64),
        max_rows_per_region=100,
        margin=0.0,
    )
    assert len(part_pole.regions) == 1
    assert objects_in_region_mask(np.array([90.0]), np.array([90.0]), part_pole.regions[0]).tolist() == [True]

    # Full-sky margin >= 180 deg covers all order-0 pixels.
    part_full = partition_sky(
        np.array([10.0]),
        np.array([0.0]),
        np.array([5], dtype=np.int64),
        max_rows_per_region=100,
        margin=180.0 * 3600.0,
    )
    assert len(part_full.regions) == 12
    assert len(part_full.empty_margin_regions) == 11
    assert all(part_full.region_scene_ids[r] == (5,) for r in part_full.regions)


def test_partition_sky_zero_false_negative_curved_edges_and_bruteforce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hierarchical circumradius covering never misses reachable pixels (Review Focus #1)."""
    # Codex reproduced case 1: curved HEALPix edge at order 4, margin = 10 deg.
    part_c1 = partition_sky(
        np.array([211.953]),
        np.array([20.722]),
        np.array([0], dtype=np.int64),
        max_rows_per_region=100,
        margin=36000.0,
        lowest_order=4,
        max_order=4,
    )
    assert (4, 656) in part_c1.regions
    assert part_c1.region_scene_ids[(4, 656)] == (0,)
    _assert_regions_disjoint(part_c1.regions)

    # Codex reproduced case 2: order 0, margin = 140 deg.
    part_c2 = partition_sky(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0], dtype=np.int64),
        max_rows_per_region=100,
        margin=140.0 * 3600.0,
        lowest_order=0,
        max_order=0,
    )
    assert (0, 6) in part_c2.regions
    assert part_c2.region_scene_ids[(0, 6)] == (0,)

    # Randomized brute-force coverage verification: uniform-on-sphere + near-edge/pole/cap points
    # across margins straddling 0.5*resol(k) thresholds and large 30-90 deg margins (k_filter=-1).
    rng = np.random.default_rng(2026)
    dec_cap = math.degrees(math.asin(2.0 / 3.0))
    anchor_points = [
        (0.0, 0.0),
        (359.999, 0.0),
        (0.0, 90.0),
        (123.4, -89.995),
        (0.0, dec_cap),
        (90.0, -dec_cap),
        (211.953, 20.722),
        (45.0, 0.0),
        (14.358816976731843, 26.99697466930222),
    ]
    n_rand = 120
    rand_ra = rng.uniform(0.0, 360.0, size=n_rand)
    rand_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n_rand)))
    # Add near-edge points within 1e-4 deg of order-2 pixel boundaries.
    edge_v_lon, edge_v_lat = cdshealpix.vertices(
        np.arange(0, 192, 12, dtype=np.int64), depth=2, num_threads=1
    )
    edge_ra = (edge_v_lon.to_value(u.deg).ravel()[:16] + 1e-4) % 360.0
    edge_dec = np.clip(edge_v_lat.to_value(u.deg).ravel()[:16] - 1e-4, -90.0, 90.0)
    all_ra = np.concatenate([np.array([p[0] for p in anchor_points]), rand_ra, edge_ra])
    all_dec = np.concatenate([np.array([p[1] for p in anchor_points]), rand_dec, edge_dec])
    all_sids = np.arange(all_ra.size, dtype=np.int64)

    # Margin configs spanning sub-pixel thresholds, mixed-order Stage 1, and k_filter == -1 (30-90 deg).
    resol_ord4_arcsec = math.degrees(math.sqrt(math.pi / (3.0 * (4**4)))) * 3600.0
    margin_configs = (
        (10.0, 0, 4, 25, 16),
        (0.49 * resol_ord4_arcsec, 1, 4, 20, 16),
        (0.51 * resol_ord4_arcsec, 1, 4, 20, 16),
        (40.0 * 3600.0, 0, 2, 20, 16),
    )
    for margin_arcsec, lo, hi, max_rows, n_probe_comps in margin_configs:
        part = partition_sky(
            all_ra,
            all_dec,
            all_sids,
            max_rows_per_region=max_rows,
            margin=margin_arcsec,
            lowest_order=lo,
            max_order=hi,
        )
        _assert_regions_disjoint(part.regions)

        probe_indices = np.concatenate(
            [
                np.arange(len(anchor_points)),
                rng.choice(np.arange(len(anchor_points), all_ra.size), size=n_probe_comps, replace=False),
            ]
        )
        for comp_idx in probe_indices.tolist():
            c_ra = float(all_ra[comp_idx])
            c_dec = float(all_dec[comp_idx])
            offsets = np.concatenate(
                [
                    np.full(60, margin_arcsec),
                    rng.uniform(0.0, margin_arcsec, size=60),
                ]
            )
            angles = rng.uniform(0.0, 2.0 * math.pi, size=120)
            d_ra, d_dec = _displace_on_sphere(c_ra, c_dec, offsets, angles)

            hit_counts = np.zeros(len(d_ra), dtype=np.int64)
            for reg in part.regions:
                in_reg = objects_in_region_mask(d_ra, d_dec, reg)
                if bool(np.any(in_reg)):
                    assert comp_idx in part.region_scene_ids[reg], (
                        f"Region {reg} missed scene {comp_idx} for margin={margin_arcsec}."
                    )
                    hit_counts += in_reg.astype(np.int64)
            assert np.all(hit_counts == 1), (
                f"Displaced point around ({c_ra}, {c_dec}) with margin={margin_arcsec} "
                f"had hit_counts range [{hit_counts.min()}, {hit_counts.max()}]."
            )

    # Verify Stage 2 multi-batch merge produces an identical SkyPartition when chunked.
    import emulynx.hats_io as hats_io_mod

    ref_part = partition_sky(
        all_ra, all_dec, all_sids, max_rows_per_region=20, margin=40.0 * 3600.0, lowest_order=0, max_order=2
    )
    monkeypatch.setattr(hats_io_mod, "_STAGE2_BATCH_SIZE", 8)
    batched_part = partition_sky(
        all_ra, all_dec, all_sids, max_rows_per_region=20, margin=40.0 * 3600.0, lowest_order=0, max_order=2
    )
    assert batched_part == ref_part


def test_healpix_geometric_safety_constants_pinned() -> None:
    """Directly verify _SAFE_PIXEL_WIDTH_FACTOR and _SAFE_CIRCUMRADIUS_FACTOR at orders (0, 2, 4, 8)."""
    from emulynx.hats_io import (
        _SAFE_CIRCUMRADIUS_FACTOR,
        _SAFE_PIXEL_WIDTH_FACTOR,
    )

    dec_cap = math.degrees(math.asin(2.0 / 3.0))
    worst_cr_ratio = 0.0
    worst_width_ratio = float("inf")

    for order in (0, 2, 4, 8):
        resol_rad = math.sqrt(math.pi / (3.0 * (4**order)))
        resol_arcsec = math.degrees(resol_rad) * 3600.0
        if order <= 4:
            pix = np.arange(12 * (4**order), dtype=np.int64)
        else:
            nside = 1 << order
            probe_decs = np.concatenate(
                [
                    np.linspace(dec_cap, 89.999, 25),
                    np.array(
                        [
                            -90.0,
                            -dec_cap - 1e-4,
                            -dec_cap,
                            -dec_cap + 1e-4,
                            0.0,
                            dec_cap - 1e-4,
                            dec_cap,
                            dec_cap + 1e-4,
                            90.0 - 0.5 / nside,
                            90.0 - 2.0 / nside,
                            90.0,
                        ]
                    ),
                ]
            )
            ras_grid = np.concatenate([np.full(probe_decs.size, r0) for r0 in (0.0, 1e-4, 45.0, 90.0)])
            decs_grid = np.tile(probe_decs, 4)
            pix = np.unique(
                cdshealpix.lonlat_to_healpix(ras_grid * u.deg, decs_grid * u.deg, depth=order, num_threads=1)
            )

        c_lon, c_lat = cdshealpix.healpix_to_lonlat(pix, depth=order, num_threads=1)
        v_lon, v_lat = cdshealpix.vertices(pix, depth=order, num_threads=1)
        cr = angular_separation_arcsec(
            c_lon.to_value(u.deg)[:, None],
            c_lat.to_value(u.deg)[:, None],
            v_lon.to_value(u.deg),
            v_lat.to_value(u.deg),
        )
        worst_cr_ratio = max(worst_cr_ratio, float(np.max(cr)) / resol_arcsec)

        # Sample worst-case sheared pixels (seam/cap/polar subset for fast exhaustive check) for 1-ring width.
        width_pix = pix if order <= 2 else pix[:: max(1, pix.size // 40)]
        nbs1 = cdshealpix.neighbours(width_pix, depth=order, num_threads=1)
        for idx_p, p_val in enumerate(width_pix.tolist()):
            ring1 = {int(x) for x in nbs1[idx_p].tolist() if x >= 0} | {p_val}
            r1_arr = np.array(sorted(ring1), dtype=np.int64)
            nbs2 = cdshealpix.neighbours(r1_arr, depth=order, num_threads=1).ravel()
            ring2_only = np.array(sorted({int(x) for x in nbs2.tolist() if x >= 0} - ring1), dtype=np.int64)
            if ring2_only.size == 0:
                continue
            vp_lon, vp_lat = cdshealpix.vertices(
                np.array([p_val], dtype=np.int64), depth=order, num_threads=1
            )
            vp = sky_to_unit_vectors(vp_lon.to_value(u.deg)[0], vp_lat.to_value(u.deg)[0])
            v2_lon, v2_lat = cdshealpix.vertices(ring2_only, depth=order, num_threads=1)
            v2 = sky_to_unit_vectors(v2_lon.to_value(u.deg), v2_lat.to_value(u.deg))
            for ei in range(4):
                a_v = v2[:, ei, :]
                b_v = v2[:, (ei + 1) % 4, :]
                for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                    m_v = (1.0 - t) * a_v + t * b_v
                    m_v /= np.linalg.norm(m_v, axis=-1, keepdims=True)
                    d_ratio = (
                        float(np.min(angular_separation_arcsec_unit(vp[:, None, :], m_v[None, :, :])))
                        / resol_arcsec
                    )
                    worst_width_ratio = min(worst_width_ratio, d_ratio)

    assert worst_cr_ratio < _SAFE_CIRCUMRADIUS_FACTOR
    assert worst_cr_ratio > 1.0  # confirms worst-case polar/sheared cells were actually sampled
    assert worst_width_ratio > _SAFE_PIXEL_WIDTH_FACTOR
    assert worst_width_ratio < 0.72  # confirms sheared polar-cap seam cells were actually sampled


def test_hats_io_validation_and_leaf_import() -> None:
    """partition_sky validates arguments strictly and hats_io imports no other emulynx modules."""
    ra = np.array([10.0, 20.0])
    dec = np.array([0.0, 0.0])
    labels = np.array([0, 1], dtype=np.int64)

    with pytest.raises(ValueError, match="max_rows_per_region"):
        partition_sky(ra, dec, labels, max_rows_per_region=0, margin=10.0)
    with pytest.raises(ValueError, match="max_rows_per_region"):
        partition_sky(ra, dec, labels, max_rows_per_region=True, margin=10.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="margin"):
        partition_sky(ra, dec, labels, max_rows_per_region=10, margin=-1.0)
    with pytest.raises(ValueError, match="margin"):
        partition_sky(ra, dec, labels, max_rows_per_region=10, margin=float("nan"))
    with pytest.raises(ValueError, match="max_order"):
        partition_sky(ra, dec, labels, max_rows_per_region=10, margin=10.0, max_order=MAX_HATS_ORDER + 1)
    with pytest.raises(ValueError, match="lowest_order"):
        partition_sky(ra, dec, labels, max_rows_per_region=10, margin=10.0, lowest_order=3, max_order=2)
    with pytest.raises(ValueError, match="1D"):
        partition_sky(ra.reshape(1, 2), dec, labels, max_rows_per_region=10, margin=10.0)
    with pytest.raises(ValueError, match="match"):
        partition_sky(ra[:1], dec, labels, max_rows_per_region=10, margin=10.0)
    with pytest.raises(TypeError, match="integer"):
        partition_sky(ra, dec, np.array([True, False]), max_rows_per_region=10, margin=10.0)  # type: ignore[arg-type]

    # Verify hats_io.py imports no internal emulynx module other than pure leaf _validation.
    hats_io_path = Path(__file__).resolve().parents[2] / "src" / "emulynx" / "hats_io.py"
    tree = ast.parse(hats_io_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("emulynx")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                assert node.level == 1 and mod == "_validation"
            else:
                assert not mod.startswith("emulynx") or mod == "emulynx._validation"
