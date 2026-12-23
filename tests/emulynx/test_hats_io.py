"""Unit and geometric regression tests for emulynx.hats_io."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import astropy.units as u
import cdshealpix
import hats
import hats.pixel_math as pm
import hats.pixel_math.healpix_shim as hp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.coordinates import Latitude, Longitude
from hats.catalog import CatalogType
from hats.io import file_io, paths
from hats.io.skymap import read_skymap
from hats.io.validation import is_valid_catalog
from hats.pixel_math.healpix_pixel import HealpixPixel
from hats.pixel_tree.pixel_tree import PixelTree
from nested_pandas import NestedFrame
from numpy.typing import ArrayLike, NDArray

from emulynx.hats_io import (
    DEFAULT_HATS_SKYMAP_ORDER,
    DEFAULT_MAX_HATS_ORDER,
    HATS_SPATIAL_INDEX_COLUMN,
    HATS_SPATIAL_INDEX_ORDER,
    MAX_HATS_ORDER,
    RegionWriteResult,
    SkyPartition,
    _write_parquet_batches_atomic,
    angular_separation_arcsec,
    angular_separation_arcsec_unit,
    canonicalize_sky_coords,
    finalize_hats_catalog,
    objects_in_region_mask,
    partition_sky,
    sky_to_unit_vectors,
    write_empty_parquet_region,
    write_region_output,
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
    ra_deg: np.ndarray, dec_deg: np.ndarray, offset_arcsec: np.ndarray, pos_angle_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Displace ``(n,)`` points by ``(n, m)`` great-circle offsets/angles, returning ``(n, m)`` arrays."""
    u0 = sky_to_unit_vectors(ra_deg, dec_deg)
    # Build orthonormal tangent basis (e1, e2) at each u0 (works cleanly even at exact poles).
    ref = np.where(np.abs(u0[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    e1 = np.cross(ref, u0)
    e1 = e1 / np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(u0, e1)

    rho = np.radians(offset_arcsec / 3600.0)
    tangent = (
        np.cos(pos_angle_rad)[..., None] * e1[:, None, :] + np.sin(pos_angle_rad)[..., None] * e2[:, None, :]
    )
    u = np.cos(rho)[..., None] * u0[:, None, :] + np.sin(rho)[..., None] * tangent
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    dec_out = np.degrees(np.arcsin(np.clip(u[..., 2], -1.0, 1.0)))
    ra_out = np.mod(np.degrees(np.arctan2(u[..., 1], u[..., 0])), 360.0)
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

    # Unit-vector helper matches angular_separation_arcsec and is bit-exact for antipodes.
    u1 = sky_to_unit_vectors(np.array([0.0, 359.999]), np.array([0.0, 0.0]))
    u2 = sky_to_unit_vectors(np.array([10.0 / 3600.0, 0.001]), np.array([0.0, 0.0]))
    seps = angular_separation_arcsec_unit(u1, u2)
    assert seps[0] == 10.0
    assert seps[1] == pytest.approx(float(angular_separation_arcsec(359.999, 0.0, 0.001, 0.0)), rel=1e-14)
    assert seps[1] == pytest.approx(7.2, rel=1e-10)
    assert np.array_equal(sky_to_unit_vectors(10.0, 30.0), -sky_to_unit_vectors(190.0, -30.0))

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

        # Map each effective_order pixel to its unique owning region once per margin config.
        eff_to_reg: dict[int, tuple[int, int]] = {}
        for reg_ord, reg_pix in part.regions:
            shift = 2 * (part.effective_order - reg_ord)
            base = reg_pix << shift
            for q in range(base, base + (1 << shift)):
                eff_to_reg[q] = (reg_ord, reg_pix)

        probe_indices = np.concatenate(
            [
                np.arange(len(anchor_points)),
                rng.choice(np.arange(len(anchor_points), all_ra.size), size=n_probe_comps, replace=False),
            ]
        )
        # Draw per-probe offsets/angles in the exact original RNG order, then check in one batch.
        n_probes = probe_indices.size
        rand_offsets = np.empty((n_probes, 60), dtype=np.float64)
        angles = np.empty((n_probes, 120), dtype=np.float64)
        for p_idx in range(n_probes):
            rand_offsets[p_idx] = rng.uniform(0.0, margin_arcsec, size=60)
            angles[p_idx] = rng.uniform(0.0, 2.0 * math.pi, size=120)
        offsets = np.concatenate([np.full((n_probes, 60), margin_arcsec), rand_offsets], axis=1)
        d_ra, d_dec = _displace_on_sphere(all_ra[probe_indices], all_dec[probe_indices], offsets, angles)
        d_ra_c, d_dec_c = canonicalize_sky_coords(d_ra.ravel(), d_dec.ravel())
        pix_eff = np.asarray(
            cdshealpix.lonlat_to_healpix(
                Longitude(d_ra_c, unit=u.deg),
                Latitude(d_dec_c, unit=u.deg),
                part.effective_order,
                num_threads=1,
            ),
            dtype=np.int64,
        )
        probe_sids = np.repeat(probe_indices, 120)
        reg_scene_sets = {reg: set(sids) for reg, sids in part.region_scene_ids.items()}
        for q, comp_idx in np.unique(np.column_stack((pix_eff, probe_sids)), axis=0).tolist():
            assert q in eff_to_reg, (
                f"Displaced point around ({float(all_ra[comp_idx])}, {float(all_dec[comp_idx])}) "
                f"with margin={margin_arcsec} landed in uncovered pixel ({part.effective_order}, {q})."
            )
            reg = eff_to_reg[q]
            assert comp_idx in reg_scene_sets[reg], (
                f"Region {reg} missed scene {comp_idx} for margin={margin_arcsec}."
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


def _canon_healpix(ra: ArrayLike, dec: ArrayLike, order: int) -> NDArray[np.int64]:
    """Canonicalize ``(ra, dec)`` and compute nested HEALPix indices at ``order``."""
    ra_c, dec_c = canonicalize_sky_coords(ra, dec)
    return np.asarray(
        cdshealpix.lonlat_to_healpix(
            Longitude(ra_c, unit=u.deg), Latitude(dec_c, unit=u.deg), order, num_threads=1
        ),
        dtype=np.int64,
    )


def _make_writer_test_frame(
    mode: str,
    *,
    object_ids: list[int] | None = None,
    ras: list[float] | None = None,
    decs: list[float] | None = None,
) -> NestedFrame:
    """Build populated, all-null, or 0-row NestedFrames with diverse Arrow/pandas/nested dtypes."""
    cat_dt = pd.CategoricalDtype(categories=["sn", "agn"])
    stamp_dt = pd.ArrowDtype(pa.list_(pa.float32()))
    is_empty = mode == "empty"
    is_null = mode == "all_null"
    oids = [] if is_empty else (object_ids if object_ids is not None else [10, 20])
    ra_vals = [] if is_empty else (ras if ras is not None else [15.0, 25.0])
    dec_vals = [] if is_empty else (decs if decs is not None else [5.0, -5.0])
    n = len(oids)
    idx = list(range(n))

    opt_int: list[Any] = [pd.NA] * n if is_null else [100 + i for i in range(n)]
    opt_str: list[Any] = [pd.NA] * n if is_null else [f"obj_{i}" for i in range(n)]
    opt_bool: list[Any] = [pd.NA] * n if is_null else [i % 2 == 0 for i in range(n)]
    opt_cat: list[Any] = [pd.NA] * n if is_null else ["sn" if i % 2 == 0 else "agn" for i in range(n)]
    stamps: list[Any] = [None] * n if is_null else [[1.0, 2.0, 3.0] if i % 2 == 0 else None for i in range(n)]

    nf = NestedFrame(
        {
            "object_id": pd.Series(oids, dtype=np.int64, index=idx),
            "ra": pd.Series(ra_vals, dtype=np.float64, index=idx),
            "dec": pd.Series(dec_vals, dtype=np.float64, index=idx),
            "opt_int": pd.Series(opt_int, dtype=pd.Int64Dtype(), index=idx),
            "opt_str": pd.Series(opt_str, dtype=pd.StringDtype(), index=idx),
            "opt_bool": pd.Series(opt_bool, dtype=pd.BooleanDtype(), index=idx),
            "opt_cat": pd.Series(opt_cat, dtype=cat_dt, index=idx),
        },
        index=idx,
    )
    lc = pd.DataFrame(
        {
            "mjd": pd.Series([60000.0 + i for i in range(n)], dtype=np.float64, index=idx),
            "stamp": pd.Series(pa.array(stamps, type=pa.list_(pa.float32())), dtype=stamp_dt, index=idx),
        }
    )
    bu_idx = [] if (is_empty or is_null) else idx
    bu = pd.DataFrame(
        {
            "obs_idx": pd.Series(list(range(len(bu_idx))), dtype=pd.Int64Dtype(), index=bu_idx),
            "band": pd.Series(["r"] * len(bu_idx), dtype=pd.StringDtype(), index=bu_idx),
        }
    )
    truth = pd.DataFrame({"truth_id": pd.Series(list(range(n)), dtype=np.int64, index=idx)})
    return nf.join_nested(lc, "lightcurve").join_nested(bu, "band_updates").join_nested(truth, "truth")


def test_write_region_parquet_roundtrip_and_fixed_size_list_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assert_parquet_matches_frame: Callable[..., None],
) -> None:
    """Parquet writer handles schema alignment, atomic replace errors, and fixed_size_list nulls."""
    f_pop = _make_writer_test_frame("pop", object_ids=[1, 2], ras=[10.0, 11.0], decs=[0.0, 1.0])
    f_null = _make_writer_test_frame("all_null", object_ids=[3], ras=[20.0], decs=[-2.0])
    f_empty = _make_writer_test_frame("empty")

    survey_dir = tmp_path / "survey_parquet"
    res_skip = write_region_output(f_empty, region=(0, 2), survey_dir=survey_dir, output_format="parquet")
    assert res_skip == RegionWriteResult(
        region=(0, 2), path=None, n_rows=0, file_bytes=0, skymap_pixels=None, skymap_counts=None
    )
    assert not survey_dir.exists()

    res0 = write_region_output(f_pop, region=(0, 0), survey_dir=survey_dir, output_format="parquet")
    res1 = write_region_output(f_null, region=(0, 1), survey_dir=survey_dir, output_format="parquet")
    assert res0.path == survey_dir / "region_0_0.parquet" and res0.n_rows == 2
    assert res1.path == survey_dir / "region_0_1.parquet" and res1.n_rows == 1
    assert res0.file_bytes == res0.path.stat().st_size > 0
    assert res1.file_bytes == res1.path.stat().st_size > 0
    assert res0.skymap_pixels is None and res0.skymap_counts is None
    assert list((survey_dir / ".tmp_write").iterdir()) == []

    empty_dir = tmp_path / "survey_empty"
    p_empty = write_empty_parquet_region(f_empty, survey_dir=empty_dir)
    assert p_empty == empty_dir / "region_0_0.parquet" and p_empty.exists()
    assert not (empty_dir / ".tmp_write").exists()

    s0, s1, s_empty = pq.read_schema(res0.path), pq.read_schema(res1.path), pq.read_schema(p_empty)
    assert s0.equals(s1) and s0.equals(s_empty)
    assert_parquet_matches_frame([res0.path, res1.path], pd.concat([f_pop, f_null], ignore_index=True))
    assert_parquet_matches_frame([p_empty], f_empty)

    # Atomic replace failure cleans up temp file and preserves an existing committed file.
    orig_bytes = res0.path.read_bytes()

    def _fail_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    with monkeypatch.context() as mp:
        mp.setattr("emulynx.hats_io.os.replace", _fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            write_region_output(f_pop, region=(0, 0), survey_dir=survey_dir, output_format="parquet")
    assert res0.path.read_bytes() == orig_bytes
    assert list((survey_dir / ".tmp_write").iterdir()) == []

    # Nullable fixed_size_list rejected (top-level, nested, and null parent struct) without leaving dirs.
    fsl_type = pa.list_(pa.float32(), 2)
    base_fsl = NestedFrame(
        {
            "object_id": pd.Series([1, 2], dtype=np.int64),
            "ra": pd.Series([10.0, 20.0], dtype=np.float64),
            "dec": pd.Series([0.0, 0.0], dtype=np.float64),
        }
    )
    nf_top_bad = base_fsl.assign(
        bad_fsl=pd.Series(pa.array([[1.0, 2.0], None], type=fsl_type), dtype=pd.ArrowDtype(fsl_type))
    )
    bad_hats_dir = tmp_path / "bad_top_hats"
    with pytest.raises(ValueError, match="fixed_size_list"):
        write_region_output(nf_top_bad, region=(0, 0), survey_dir=bad_hats_dir, output_format="hats")
    assert not bad_hats_dir.exists()

    nf_nested_bad = base_fsl.join_nested(
        pd.DataFrame(
            {
                "mjd": pd.Series([60000.0, 60001.0], index=[0, 1]),
                "stamp_fsl": pd.Series(
                    pa.array([[1.0, 2.0], None], type=fsl_type), dtype=pd.ArrowDtype(fsl_type), index=[0, 1]
                ),
            }
        ),
        "lightcurve",
    )
    with pytest.raises(ValueError, match="fixed_size_list"):
        write_region_output(
            nf_nested_bad, region=(0, 0), survey_dir=tmp_path / "bad_nested", output_format="parquet"
        )

    struct_fsl_type = pa.struct([("vec", fsl_type)])
    nf_null_struct_bad = base_fsl.assign(
        wrapped=pd.Series(
            pa.array([{"vec": [1.0, 2.0]}, None], type=struct_fsl_type),
            dtype=pd.ArrowDtype(struct_fsl_type),
        )
    )
    with pytest.raises(ValueError, match="fixed_size_list"):
        write_region_output(
            nf_null_struct_bad, region=(0, 0), survey_dir=tmp_path / "bad_struct", output_format="parquet"
        )

    nf_fsl_ok = base_fsl.assign(
        ok_fsl=pd.Series(pa.array([[1.0, 2.0], [3.0, 4.0]], type=fsl_type), dtype=pd.ArrowDtype(fsl_type))
    )
    res_fsl_ok = write_region_output(
        nf_fsl_ok, region=(0, 0), survey_dir=tmp_path / "ok_fsl", output_format="parquet"
    )
    assert res_fsl_ok.path is not None and pq.read_table(res_fsl_ok.path).num_rows == 2


def test_hats_writer_spatial_index_skymaps_retry_remnants_and_empty_catalog(
    tmp_path: Path,
    assert_parquet_matches_frame: Callable[..., None],
) -> None:
    """HATS writer canonicalizes poles/wrap RA, sweeps .tmp_write/, writes valid skymaps & 0-row catalogs."""
    # Canonical owning order-0 pixel for North Pole (179, 90), South Pole (213, -90), and wrapped RA (360, 0).
    pole_pix = int(_canon_healpix(np.array([179.0]), np.array([90.0]), 0)[0])
    np_center_lon, np_center_lat = cdshealpix.healpix_to_lonlat(np.array([pole_pix]), 0, num_threads=1)
    f_reg_pole = _make_writer_test_frame(
        "pop",
        object_ids=[10, 11],
        ras=[179.0, float(np_center_lon.to_value(u.deg)[0])],
        decs=[90.0, float(np_center_lat.to_value(u.deg)[0])],
    )

    sp_pix = int(_canon_healpix(np.array([213.0]), np.array([-90.0]), 0)[0])
    f_reg_sp = _make_writer_test_frame("pop", object_ids=[15], ras=[213.0], decs=[-90.0])

    eq_pix = int(_canon_healpix(np.array([360.0]), np.array([0.0]), 1)[0])
    assert (eq_pix >> 2) not in (pole_pix, sp_pix)
    f_reg_eq = _make_writer_test_frame("all_null", object_ids=[20], ras=[360.0], decs=[0.0])
    f_empty = _make_writer_test_frame("empty")

    survey_dir = tmp_path / "lsst_hats"
    with pytest.raises(ValueError, match="skymap_order"):
        write_region_output(
            f_reg_pole, region=(0, pole_pix), survey_dir=survey_dir, output_format="hats", skymap_order=11
        )

    r_pole = write_region_output(
        f_reg_pole,
        region=(0, pole_pix),
        survey_dir=survey_dir,
        output_format="hats",
        skymap_order=DEFAULT_HATS_SKYMAP_ORDER,
    )
    r_sp = write_region_output(
        f_reg_sp,
        region=(0, sp_pix),
        survey_dir=survey_dir,
        output_format="hats",
        skymap_order=DEFAULT_HATS_SKYMAP_ORDER,
    )
    r_eq = write_region_output(
        f_reg_eq,
        region=(1, eq_pix),
        survey_dir=survey_dir,
        output_format="hats",
        skymap_order=DEFAULT_HATS_SKYMAP_ORDER,
    )
    r_zero = write_region_output(
        f_empty,
        region=(1, (eq_pix + 1) % 48),
        survey_dir=survey_dir,
        output_format="hats",
        skymap_order=DEFAULT_HATS_SKYMAP_ORDER,
    )
    assert r_pole.path is not None and r_sp.path is not None and r_eq.path is not None and r_zero.path is None

    # Mismatched skymap_order between write_region_output and finalize_hats_catalog is rejected.
    with pytest.raises(ValueError, match="skymap_order"):
        finalize_hats_catalog(
            survey_dir,
            [r_pole],
            catalog_name="lsst_hats",
            skymap_order=DEFAULT_HATS_SKYMAP_ORDER - 1,
        )
    with pytest.raises(ValueError, match="skymap_order"):
        finalize_hats_catalog(survey_dir, [r_pole], catalog_name="lsst_hats", skymap_order=MAX_HATS_ORDER + 1)

    # Review Focus #2: _healpix_29 degrades to owning (order, pixel) and preserves object_id order.
    for res, expected_oids in ((r_pole, [10, 11]), (r_sp, [15]), (r_eq, [20])):
        assert res.path is not None
        tbl = pq.ParquetFile(res.path).read()
        assert tbl["object_id"].to_pylist() == expected_oids
        hpx29 = tbl[HATS_SPATIAL_INDEX_COLUMN].to_numpy()
        order, pix = res.region
        assert np.all((hpx29 >> (2 * (29 - order))) == pix)
        if res is r_pole:
            # North Pole has higher _healpix_29 than pixel center, confirming object_id order is kept.
            assert int(hpx29[0]) > int(hpx29[1])

    # Review Focus #1: orphaned temp file in .tmp_write/ is swept before metadata discovery.
    orphan = survey_dir / ".tmp_write" / "orphan.tmp"
    orphan.write_bytes(b"truncated_not_parquet")
    out_dir = finalize_hats_catalog(
        survey_dir,
        [r_eq, r_zero, r_sp, r_pole],
        catalog_name="lsst_hats",
        skymap_order=DEFAULT_HATS_SKYMAP_ORDER,
        builder="emulynx test",
    )
    assert out_dir == survey_dir
    assert not (survey_dir / ".tmp_write").exists()
    assert is_valid_catalog(survey_dir, strict=True)

    cat = hats.read_hats(survey_dir)
    assert cat.moc is not None
    assert cat.catalog_info.catalog_type == CatalogType.OBJECT
    assert cat.catalog_info.total_rows == 4
    assert cat.catalog_info.healpix_column == HATS_SPATIAL_INDEX_COLUMN
    assert cat.catalog_info.healpix_order == HATS_SPATIAL_INDEX_ORDER

    all_ra = np.array([179.0, float(np_center_lon.to_value(u.deg)[0]), 213.0, 360.0])
    all_dec = np.array([90.0, float(np_center_lat.to_value(u.deg)[0]), -90.0, 0.0])
    expected_hpx_sky = _canon_healpix(all_ra, all_dec, DEFAULT_HATS_SKYMAP_ORDER)
    expected_hist = pm.empty_histogram(DEFAULT_HATS_SKYMAP_ORDER)
    uniq, cnts = np.unique(expected_hpx_sky, return_counts=True)
    expected_hist[uniq] = cnts

    pm_hist = file_io.read_fits_image(paths.get_point_map_file_pointer(survey_dir))
    sm_hist = read_skymap(cat, DEFAULT_HATS_SKYMAP_ORDER)
    assert np.array_equal(pm_hist, expected_hist)
    assert np.array_equal(sm_hist, expected_hist)
    assert cat.catalog_info.moc_sky_fraction == pytest.approx(float(np.mean(expected_hist > 0)))

    # Region order (0, pole_pix) < (0, sp_pix) < (1, eq_pix) matches combined frame order.
    combined = pd.concat([f_reg_pole, f_reg_sp, f_reg_eq], ignore_index=True)
    assert_parquet_matches_frame([r_pole.path, r_sp.path, r_eq.path], combined, is_hats=True)

    # 0-object HATS catalog passes strict validation and opens cleanly in LSDB.
    zero_dir = tmp_path / "lsst_zero"
    finalize_hats_catalog(
        zero_dir,
        [],
        catalog_name="lsst_zero",
        empty_frame=f_empty,
        skymap_order=DEFAULT_HATS_SKYMAP_ORDER,
        builder="emulynx test",
    )
    assert is_valid_catalog(zero_dir, strict=True)
    zcat = hats.read_hats(zero_dir)
    assert zcat.catalog_info.total_rows == 0
    assert zcat.catalog_info.moc_sky_fraction == 0.0
    assert int(np.sum(file_io.read_fits_image(paths.get_point_map_file_pointer(zero_dir)))) == 0

    # Zero lsdb runtime imports anywhere under src/emulynx/.
    src_root = Path(__file__).resolve().parents[2] / "src" / "emulynx"
    for py_file in src_root.rglob("*.py"):
        file_tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(file_tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("lsdb") for a in node.names), str(py_file)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("lsdb"), str(py_file)

    lsdb = pytest.importorskip("lsdb")
    lcat = lsdb.open_catalog(survey_dir)
    assert list(lcat.columns) == list(combined.columns)
    lcat_df = lcat.compute()
    assert lcat_df.index.name == HATS_SPATIAL_INDEX_COLUMN
    assert len(lcat_df) == 4

    lzero = lsdb.open_catalog(zero_dir)
    assert list(lzero.columns) == list(f_empty.columns)
    lzero_df = lzero.compute()
    assert lzero_df.index.name == HATS_SPATIAL_INDEX_COLUMN
    assert len(lzero_df) == 0


def test_write_parquet_batches_atomic_zstd_and_rollback(tmp_path: Path) -> None:
    """Chunked writer emits Zstd row groups with Arrow metadata and rolls back cleanly on error."""
    schema = pa.schema(
        [
            pa.field("stamp_id", pa.int64()),
            pa.field("payload", pa.binary()),
        ],
        metadata={b"k": b"v"},
    )
    batches = [
        pa.record_batch(
            {"stamp_id": [i * 2, i * 2 + 1], "payload": [f"a{i}".encode(), f"b{i}".encode()]},
            schema=schema,
        )
        for i in range(3)
    ]

    target = tmp_path / "out.parquet"
    n_bytes = _write_parquet_batches_atomic(schema, iter(batches), target, tmp_dir=tmp_path)
    assert n_bytes > 0 and n_bytes == target.stat().st_size
    assert list(tmp_path.glob("*.tmp.*")) == []

    pf = pq.ParquetFile(target)
    assert pf.metadata.num_row_groups == 3
    for rg_idx in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(rg_idx)
        for col_idx in range(rg.num_columns):
            assert rg.column(col_idx).compression == "ZSTD"
    assert pf.schema_arrow.metadata == {b"k": b"v"}
    assert pf.read().to_pydict() == {
        "stamp_id": [0, 1, 2, 3, 4, 5],
        "payload": [b"a0", b"b0", b"a1", b"b1", b"a2", b"b2"],
    }

    def _failing_batches() -> Iterator[pa.RecordBatch]:
        yield batches[0]
        raise RuntimeError("boom mid-stream")

    missing_target = tmp_path / "missing.parquet"
    with pytest.raises(RuntimeError, match="boom mid-stream"):
        _write_parquet_batches_atomic(schema, _failing_batches(), missing_target, tmp_dir=tmp_path)
    assert not missing_target.exists()
    assert list(tmp_path.glob("*.tmp.*")) == []

    orig_bytes = target.read_bytes()
    with pytest.raises(RuntimeError, match="boom mid-stream"):
        _write_parquet_batches_atomic(schema, _failing_batches(), target, tmp_dir=tmp_path)
    assert target.read_bytes() == orig_bytes
    assert list(tmp_path.glob("*.tmp.*")) == []
