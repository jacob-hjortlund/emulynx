"""Unit, statistical, geometry, and process-executor tests for emulynx.sampler."""

from __future__ import annotations

import math
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.obstable.opsim import OpSim
from scipy import stats

from emulynx.sampler import (
    FWHM_TO_SIGMA,
    LATTICE_SPACING_SIGMA,
    NOISE_FIELD_DRAW_NAME,
    RESERVED_DRAW_NAME_PREFIXES,
    TAPER_INNER_SIGMA,
    TAPER_OUTER_SIGMA,
    KeyedSampler,
    _u64_to_normal,
    assign_draw_slots,
    check_psf_sigma_compatibility,
    compute_psf_sigma,
    seed_from_rng,
    sky_to_tangent,
    tangent_to_sky,
)

ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Compute exact great-circle separation in arcseconds via haversine formula."""
    a1, d1, a2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    sin_d = math.sin(0.5 * (d2 - d1))
    sin_a = math.sin(0.5 * (a2 - a1))
    arg = min(1.0, math.sqrt(sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_a * sin_a))
    return 2.0 * ARCSEC_PER_RAD * math.asin(arg)


def _worker_eval_primitives(
    args: tuple[KeyedSampler, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Module-level worker for ProcessPoolExecutor pickling and parity tests."""
    sampler, obs, ii, jj, ra, dec = args
    s = sampler.seeds("worker.seeds", obs, ii, jj)
    u = sampler.uniform("worker.uniform", obs, ii, jj)
    n = sampler.normal("worker.normal", obs, ii, jj)
    ci, cj = sampler.sky_to_cell(ra, dec, obs)
    return s, u, n, ci, cj


def test_seed_from_rng_normalization_and_idempotence() -> None:
    """seed_from_rng normalizes ints, Generators, and None idempotently and rejects bad types."""
    assert seed_from_rng(0) == 0
    assert seed_from_rng(42) == 42
    assert seed_from_rng(np.int64(123456789)) == 123456789
    assert isinstance(seed_from_rng(np.uint64(99)), int)

    s_gen = seed_from_rng(np.random.default_rng(123))
    assert isinstance(s_gen, int)
    assert 0 <= s_gen < (1 << 64)
    assert seed_from_rng(s_gen) == s_gen
    assert s_gen == seed_from_rng(np.random.default_rng(123))

    s_none = seed_from_rng(None)
    assert isinstance(s_none, int)
    assert 0 <= s_none < (1 << 64)

    for bad in (True, False, np.bool_(True), 3.14, "42"):
        with pytest.raises(TypeError):
            seed_from_rng(bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        seed_from_rng(-1)


def test_psf_sigma_footprint_and_seeing_fallback(
    simple_obstable: ObsTable,
    seeing_only_obstable: ObsTable,
) -> None:
    """compute_psf_sigma matches psf_footprint, OpSim, and seeing fallback and validates errors."""
    assert math.isclose(
        FWHM_TO_SIGMA, 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0))), rel_tol=0.0, abs_tol=1e-16
    )
    assert LATTICE_SPACING_SIGMA == 0.75
    assert TAPER_INNER_SIGMA == 4.0
    assert TAPER_OUTER_SIGMA == 5.0
    assert RESERVED_DRAW_NAME_PREFIXES == ("emulynx.", "_")
    assert NOISE_FIELD_DRAW_NAME == "emulynx.noise_field"

    # psf_footprint + pixel_scale path
    idx = np.array([0, 2, 4], dtype=np.int64)
    sigma = compute_psf_sigma(simple_obstable, idx)
    expected = np.array([0.7, 0.6, 0.8]) * FWHM_TO_SIGMA
    np.testing.assert_allclose(sigma, expected, rtol=1e-14, atol=0.0)

    # seeing fallback path
    sigma_see = compute_psf_sigma(seeing_only_obstable, np.array([0, 1, 2]))
    np.testing.assert_allclose(sigma_see, np.array([0.7, 0.9, 1.2]) * FWHM_TO_SIGMA, rtol=1e-15, atol=0.0)

    # OpSim integration: psf_footprint derived by OpSim matches seeing * FWHM_TO_SIGMA to < 1e-14
    opsim = OpSim(
        {
            "fieldRA": [150.0, 151.0],
            "fieldDec": [-10.0, -11.0],
            "observationStartMJD": [60000.0, 60001.0],
            "filter": ["r", "i"],
            "seeingFwhmEff": [0.75, 1.05],
            "airmass": [1.1, 1.2],
            "visitExposureTime": [30.0, 30.0],
            "skyBrightness": [21.0, 20.5],
        }
    )
    sigma_opsim = compute_psf_sigma(opsim, np.array([0, 1]))
    np.testing.assert_allclose(sigma_opsim, np.array([0.75, 1.05]) * FWHM_TO_SIGMA, rtol=1e-14, atol=0.0)
    check_psf_sigma_compatibility(opsim)

    # Empty obs_idx returns empty float64
    empty = compute_psf_sigma(simple_obstable, np.array([], dtype=np.int64))
    assert empty.dtype == np.float64
    assert empty.shape == (0,)

    # Validation failures: missing both, psf_footprint without pixel_scale, bad values, bad obs_idx
    no_psf = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0]})
    with pytest.raises(ValueError, match="psf_footprint"):
        compute_psf_sigma(no_psf, np.array([0]))
    with pytest.raises(ValueError, match="psf_footprint"):
        check_psf_sigma_compatibility(no_psf)

    fp_no_scale = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0], "psf_footprint": [20.0]})
    with pytest.raises(ValueError, match="pixel_scale"):
        compute_psf_sigma(fp_no_scale, np.array([0]))
    with pytest.raises(ValueError, match="pixel_scale"):
        check_psf_sigma_compatibility(fp_no_scale)

    bad_seeing = ObsTable(
        {"ra": [0.0, 1.0], "dec": [0.0, 0.0], "time": [60000.0, 60001.0], "seeing": [0.7, 0.0]}
    )
    with pytest.raises(ValueError, match="positive"):
        check_psf_sigma_compatibility(bad_seeing)

    nan_seeing = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0], "seeing": [float("nan")]})
    with pytest.raises(ValueError, match="finite"):
        compute_psf_sigma(nan_seeing, np.array([0]))

    empty_valid = ObsTable(
        pd.DataFrame(
            {
                "ra": pd.Series([], dtype=float),
                "dec": pd.Series([], dtype=float),
                "time": pd.Series([], dtype=float),
                "seeing": pd.Series([], dtype=float),
            }
        )
    )
    check_psf_sigma_compatibility(empty_valid)

    with pytest.raises(ValueError):
        compute_psf_sigma(simple_obstable, np.array([-1]))
    with pytest.raises(ValueError):
        compute_psf_sigma(simple_obstable, np.array([len(simple_obstable)]))
    with pytest.raises(TypeError):
        compute_psf_sigma(simple_obstable, np.array([0.0]))
    with pytest.raises(TypeError):
        compute_psf_sigma(simple_obstable, np.array([True]))


def test_tan_projection_roundtrip_and_boundaries() -> None:
    """sky_to_tangent and tangent_to_sky round-trip to < 1e-9 arcsec with exact signs and bounds."""
    cases = [
        (180.0, 0.0, 180.0, 0.0),
        (180.5, -0.75, 180.0, 0.0),
        (0.02, -25.1, 359.95, -25.0),
        (359.98, 15.2, 0.05, 15.0),
        (120.0, 89.0, 120.0, 89.0),
        (125.0, 89.05, 120.0, 89.0),
        (235.0, -89.05, 240.0, -89.0),
        (359.9999, 89.0, 0.0, 89.0),
    ]
    for ra, dec, ra0, dec0 in cases:
        x, y = sky_to_tangent(ra, dec, ra0, dec0)
        ra2, dec2 = tangent_to_sky(x, y, ra0, dec0)
        assert 0.0 <= float(ra2) < 360.0
        assert -90.0 <= float(dec2) <= 90.0
        sep = _angular_sep_arcsec(ra, dec, float(ra2), float(dec2))
        assert sep < 1e-9, f"Round-trip failed for {(ra, dec, ra0, dec0)}: sep={sep}"

    # Tiny negative wraparound near ra0 = 0.0 must stay strictly < 360.0 (never 360.0)
    ra_wrap, _ = tangent_to_sky(-1e-12, 0.0, 0.0, 0.0)
    assert 0.0 <= float(ra_wrap) < 360.0
    ra_zero, dec_zero = tangent_to_sky(0.0, 0.0, 0.0, 0.0)
    assert float(ra_zero) == 0.0 and not math.copysign(1.0, float(ra_zero)) < 0.0
    assert float(dec_zero) == 0.0

    # Cardinal signs: +x East (+RA), +y North (+Dec)
    x_e, y_e = sky_to_tangent(180.01, 0.0, 180.0, 0.0)
    assert float(x_e) > 0.0 and abs(float(y_e)) < 1e-10
    x_n, y_n = sky_to_tangent(180.0, 0.01, 180.0, 0.0)
    assert abs(float(x_n)) < 1e-10 and float(y_n) > 0.0

    # Points at or beyond 90 deg from pointing (cos_c <= 1e-12) must raise ValueError
    with pytest.raises(ValueError, match="pointing"):
        sky_to_tangent(270.0, 0.0, 180.0, 0.0)
    with pytest.raises(ValueError, match="pointing"):
        sky_to_tangent(0.0, 0.0, 180.0, 0.0)
    with pytest.raises(ValueError, match="dec"):
        sky_to_tangent(0.0, 91.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        sky_to_tangent(float("nan"), 0.0, 0.0, 0.0)


def test_keyed_seeds_golden_vectors() -> None:
    """Pinned uint64 golden vectors guard against unintended hash/constant drift."""
    sampler = KeyedSampler(42, "lsst")
    assert int(sampler.seeds("user.test", 0)) == 0x9F992B39E4008591
    assert int(sampler.seeds("user.test", 0, 0)) == 0x7AF990AF127257DF
    assert int(sampler.seeds("user.test", 7, -5, 12)) == 0x7348936A3EB61B3D
    assert int(sampler.seeds("user.test", 7, 12, -5)) == 0x6A0671AD986BBCE3
    assert int(sampler._seeds("emulynx.noise_field", 0, 0, 0)) == 0x8AA98B903DFEBBAA


def test_keyed_primitives_determinism_shapes_and_validation() -> None:
    """Keyed primitives preserve broadcast shapes, handle strided arrays, and enforce validation."""
    sampler = KeyedSampler(42, "lsst")
    assert sampler.seed == 42
    assert sampler.survey_name == "lsst"
    assert sampler.obstable is None

    # Scalar vs 1D vs 2D vs empty bit-identity
    s_scalar = sampler.seeds("demo", 3, -4, 5)
    assert s_scalar.shape == ()
    assert s_scalar.dtype == np.uint64
    s_1d = sampler.seeds("demo", np.array([3, 3]), np.array([-4, 10]), np.array([5, -2]))
    assert s_1d.shape == (2,)
    assert s_1d[0] == s_scalar

    ii_2d = np.array([[-4, 1], [2, 3]], dtype=np.int64)
    jj_2d = np.array([[5, 6], [7, 8]], dtype=np.int64)
    n_2d = sampler.normal("demo", 3, ii_2d, jj_2d)
    assert n_2d.shape == (2, 2)
    assert n_2d[0, 0] == sampler.normal("demo", 3, -4, 5)

    empty = sampler.uniform("demo", np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert empty.shape == (0,)
    assert empty.dtype == np.float64

    # Must not raise under np.errstate(over="raise")
    with np.errstate(over="raise"):
        _ = sampler.normal("demo", 1, np.array([-100, 0, 100]), np.array([2**62, -(2**62), 7]))

    # Review Focus #2: strided / non-contiguous slices match contiguous copies bit-for-bit
    base = np.arange(-20, 20, dtype=np.int64)
    strided = base[::2]
    assert not strided.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        sampler.seeds("demo", 5, strided, strided[::-1]),
        sampler.seeds("demo", 5, np.ascontiguousarray(strided), np.ascontiguousarray(strided[::-1])),
    )

    # Review Focus #2: out-of-int64-range values raise instead of silently wrapping
    with pytest.raises((OverflowError, ValueError)):
        sampler.seeds("demo", 0, np.array([1 << 63], dtype=np.uint64))
    with pytest.raises((OverflowError, ValueError)):
        sampler.seeds("demo", 0, 1 << 63)

    # Type and sign validation
    with pytest.raises(TypeError):
        sampler.normal("demo", 0, 1.5)
    with pytest.raises(TypeError):
        sampler.normal("demo", True, 0)
    with pytest.raises(TypeError):
        sampler.normal("demo", 0, np.array([True, False]))
    with pytest.raises(ValueError):
        sampler.normal("demo", -1, 0)

    # Reserved prefix enforcement on public vs internal methods
    for bad_name in ("emulynx.noise_field", "emulynx.tabular.aperture", "_private", "", "   "):
        with pytest.raises(ValueError, match="draw_name"):
            sampler.seeds(bad_name, 0, 0)
        with pytest.raises(ValueError, match="draw_name"):
            sampler.uniform(bad_name, 0, 0)
        with pytest.raises(ValueError, match="draw_name"):
            sampler.normal(bad_name, 0, 0)

    for non_reserved in ("user.draw", "aperture"):
        with pytest.raises(ValueError, match="reserved"):
            sampler._seeds(non_reserved, 0, 0)
        with pytest.raises(ValueError, match="reserved"):
            sampler._uniform(non_reserved, 0, 0)
        with pytest.raises(ValueError, match="reserved"):
            sampler._normal(non_reserved, 0, 0)

    for empty_name in ("", "   "):
        with pytest.raises(ValueError, match="non-empty"):
            sampler._seeds(empty_name, 0, 0)

    # Constructor validation
    with pytest.raises(ValueError):
        KeyedSampler(42, "")
    with pytest.raises(TypeError):
        KeyedSampler(True, "lsst")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        KeyedSampler(-5, "lsst")


def test_keyed_primitives_distributions_and_extreme_endpoints() -> None:
    """52-bit normal endpoints are exact/finite/antisymmetric and streams are independent."""
    extremes = np.array([0, (1 << 63) - 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
    z_ext = _u64_to_normal(extremes)
    assert np.all(np.isfinite(z_ext))
    assert z_ext[0] == -z_ext[3]
    assert z_ext[1] == -z_ext[2]
    assert math.isclose(float(z_ext[3]), 8.2095361516013874, rel_tol=1e-14)
    assert math.isclose(float(z_ext[2]), 2.782916424671767e-16, rel_tol=1e-12)

    sampler = KeyedSampler.from_rng(np.random.default_rng(7), "lsst")
    idx = np.arange(50_000, dtype=np.int64)
    u = sampler.uniform("dist.u", idx)
    assert np.all((u >= 0.0) & (u < 1.0))

    z = sampler.normal("dist.z", idx)
    assert np.all(np.isfinite(z))
    assert abs(float(np.mean(z))) < 0.02
    assert abs(float(np.std(z)) - 1.0) < 0.02
    _, p_val = stats.kstest(z, "norm")
    assert p_val > 1e-3

    # 1D sequence lag-1 autocorrelation
    r_1d = float(np.corrcoef(z[:-1], z[1:])[0, 1])
    assert abs(r_1d) < 0.02

    # 2D grid lag-1 autocorrelation along both axes
    grid_i, grid_j = np.meshgrid(np.arange(-100, 100), np.arange(-100, 100), indexing="ij")
    z_grid = sampler.normal("dist.grid", 0, grid_i, grid_j)
    r_x = float(np.corrcoef(z_grid[:-1, :].ravel(), z_grid[1:, :].ravel())[0, 1])
    r_y = float(np.corrcoef(z_grid[:, :-1].ravel(), z_grid[:, 1:].ravel())[0, 1])
    assert abs(r_x) < 0.02
    assert abs(r_y) < 0.02

    # Domain separation across seed, survey, draw_name, obs_idx, swapped coords, arity
    s_other_seed = KeyedSampler(sampler.seed + 1, "lsst")
    s_other_survey = KeyedSampler(sampler.seed, "roman")
    assert sampler.seeds("a", 0, 1, 2) != s_other_seed.seeds("a", 0, 1, 2)
    assert sampler.seeds("a", 0, 1, 2) != s_other_survey.seeds("a", 0, 1, 2)
    assert sampler.seeds("a", 0, 1, 2) != sampler.seeds("b", 0, 1, 2)
    assert sampler.seeds("a", 0, 1, 2) != sampler.seeds("a", 1, 1, 2)
    assert sampler.seeds("a", 0, 1, 2) != sampler.seeds("a", 0, 2, 1)
    assert sampler.seeds("a", 0, 1) != sampler.seeds("a", 0, 1, 0)


def test_sky_to_cell_and_assign_draw_slots(simple_obstable: ObsTable) -> None:
    """sky_to_cell floors on 0.75*sigma lattice and assign_draw_slots disambiguates collisions."""
    no_obs_sampler = KeyedSampler(42, "lsst")
    with pytest.raises(ValueError, match="ObsTable"):
        no_obs_sampler.sky_to_tangent(180.0, 0.0, 0)
    with pytest.raises(ValueError, match="ObsTable"):
        no_obs_sampler.tangent_to_sky(0.0, 0.0, 0)
    with pytest.raises(ValueError, match="ObsTable"):
        no_obs_sampler.sky_to_cell(180.0, 0.0, 0)

    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0]))[0])
    delta0 = LATTICE_SPACING_SIGMA * sigma0

    # Near-bifurcation pair separated by 0.44*sigma landing inside the same 0.75*sigma cell
    x_pts = np.array([0.1 * delta0, 0.1 * delta0 + 0.44 * sigma0, -0.2 * delta0])
    y_pts = np.array([0.2 * delta0, 0.2 * delta0, -0.3 * delta0])
    ra_pts, dec_pts = sampler.tangent_to_sky(x_pts, y_pts, 0)
    ci, cj = sampler.sky_to_cell(ra_pts, dec_pts, 0)
    np.testing.assert_array_equal(ci, np.array([0, 0, -1], dtype=np.int64))
    np.testing.assert_array_equal(cj, np.array([0, 0, -1], dtype=np.int64))

    slots = assign_draw_slots(ci, cj, x_pts, y_pts)
    np.testing.assert_array_equal(slots, np.array([0, 1, 0], dtype=np.int64))

    # Reversed input order must assign the same slot to each physical peak
    perm = np.array([2, 1, 0])
    slots_perm = assign_draw_slots(ci[perm], cj[perm], x_pts[perm], y_pts[perm])
    np.testing.assert_array_equal(slots_perm, slots[perm])

    # Distinct slots yield distinct keyed draws for the colliding peaks
    draws = sampler.normal("test.slot", 0, ci, cj, slots)
    assert draws[0] != draws[1]

    # Empty input returns empty int64
    empty_slots = assign_draw_slots([], [], [], [])
    assert empty_slots.dtype == np.int64
    assert empty_slots.shape == (0,)

    # Exact duplicate (cell_i, cell_j, x, y) raises ValueError
    with pytest.raises(ValueError, match="Duplicate"):
        assign_draw_slots([0, 0], [0, 0], [1.0, 1.0], [2.0, 2.0])


def test_sampler_pickle_and_process_pool_parity(simple_obstable: ObsTable) -> None:
    """Pickling and ProcessPoolExecutor produce bit-identical keyed draws and cell lookups."""
    sampler = KeyedSampler(99, "lsst", obstable=simple_obstable)
    restored = pickle.loads(pickle.dumps(sampler))

    obs = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    ii = np.array([-3, 0, 7, -11, 42], dtype=np.int64)
    jj = np.array([5, -2, 8, 19, -1], dtype=np.int64)
    ra = np.array([180.01, 359.96, 0.04, 120.02, 239.98], dtype=np.float64)
    dec = np.array([0.01, -24.99, 15.01, 88.99, -88.99], dtype=np.float64)

    expected = _worker_eval_primitives((sampler, obs, ii, jj, ra, dec))
    from_pickle = _worker_eval_primitives((restored, obs, ii, jj, ra, dec))
    for exp_arr, got_arr in zip(expected, from_pickle, strict=True):
        np.testing.assert_array_equal(got_arr, exp_arr)

    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        worker_results = list(pool.map(_worker_eval_primitives, [(sampler, obs, ii, jj, ra, dec)] * 2))

    for res in worker_results:
        for exp_arr, got_arr in zip(expected, res, strict=True):
            np.testing.assert_array_equal(got_arr, exp_arr)
