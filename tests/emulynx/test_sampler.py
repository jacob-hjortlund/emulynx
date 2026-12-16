"""Unit, statistical, geometry, and process-executor tests for emulynx.sampler."""

from __future__ import annotations

import math
import multiprocessing
import pickle
import tracemalloc
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.obstable.opsim import OpSim
from scipy import integrate, stats

from emulynx.sampler import (
    _NOISE_FIELD_NORM,
    _STENCIL_DI,
    _STENCIL_DJ,
    FWHM_TO_SIGMA,
    LATTICE_SPACING_SIGMA,
    NOISE_FIELD_DRAW_NAME,
    RESERVED_DRAW_NAME_PREFIXES,
    TAPER_INNER_SIGMA,
    TAPER_OUTER_SIGMA,
    KeyedSampler,
    NoiseFieldSample,
    _taper_weights_and_derivatives,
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
    assert "psf_footprint" in opsim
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

    # Cardinal signs and exact absolute-scale oracle: +x East (+RA), +y North (+Dec)
    x_e0, y_e0 = sky_to_tangent(0.01, 0.0, 0.0, 0.0)
    expected_x_e = math.tan(math.radians(0.01)) * ARCSEC_PER_RAD
    assert abs(float(x_e0) - expected_x_e) < 1e-13 and abs(float(y_e0)) < 1e-12
    x_e, y_e = sky_to_tangent(180.01, 0.0, 180.0, 0.0)
    assert abs(float(x_e) - math.tan(math.radians(180.01 - 180.0)) * ARCSEC_PER_RAD) < 1e-13
    assert abs(float(y_e)) < 1e-10
    x_n, y_n = sky_to_tangent(180.0, 0.01, 180.0, 0.0)
    assert abs(float(x_n)) < 1e-10 and abs(float(y_n) - expected_x_e) < 1e-12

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


def _worker_eval_noise_field(
    args: tuple[KeyedSampler, np.ndarray, np.ndarray, np.ndarray],
) -> NoiseFieldSample:
    """Module-level worker for ProcessPoolExecutor noise-field parity tests."""
    sampler, ra, dec, obs = args
    return sampler.noise_field_derivatives(ra, dec, obs)


def test_noise_field_norm_constant_matches_split_quad() -> None:
    """Authoritative normalization constant matches exact split-domain quadrature."""

    def taper_integrand(u: float) -> float:
        s = u - TAPER_INNER_SIGMA
        t = 1.0 - 10.0 * s**3 + 15.0 * s**4 - 6.0 * s**5
        return 2.0 * math.pi * u * math.exp(-(u * u)) * t * t

    inner = math.pi * (1.0 - math.exp(-(TAPER_INNER_SIGMA**2)))
    outer, _ = integrate.quad(
        taper_integrand, TAPER_INNER_SIGMA, TAPER_OUTER_SIGMA, epsabs=1e-15, epsrel=1e-15
    )
    z0_quad = math.sqrt(inner + outer) / LATTICE_SPACING_SIGMA
    assert math.isclose(_NOISE_FIELD_NORM, z0_quad, rel_tol=1e-14, abs_tol=1e-15)
    assert math.isclose(_NOISE_FIELD_NORM, 2.363271790578068, rel_tol=0.0, abs_tol=1e-15)


def test_lattice_analytical_variance_and_curvature_oracles() -> None:
    """Exact 0.75*sigma lattice variance and curvature errors meet spec oracles across cell."""
    assert _STENCIL_DI.shape == (169,)
    assert _STENCIL_DJ.shape == (169,)

    gx = _STENCIL_DI.astype(np.float64) * LATTICE_SPACING_SIGMA
    gy = _STENCIL_DJ.astype(np.float64) * LATTICE_SPACING_SIGMA
    pts = np.linspace(-0.5 * LATTICE_SPACING_SIGMA, 0.5 * LATTICE_SPACING_SIGMA, 51)
    xx, yy = np.meshgrid(pts, pts, indexing="ij")
    dx = xx.ravel()[:, None] - gx[None, :]
    dy = yy.ravel()[:, None] - gy[None, :]

    w, wx, wy, wxx, wyy, wxy = _taper_weights_and_derivatives(dx, dy, compute_derivatives=True)
    assert wx is not None and wy is not None and wxx is not None and wyy is not None and wxy is not None

    inv_z2 = 1.0 / (_NOISE_FIELD_NORM * _NOISE_FIELD_NORM)
    var_n = np.sum(w * w, axis=-1) * inv_z2
    var_dx = np.sum(wx * wx, axis=-1) * inv_z2
    var_dy = np.sum(wy * wy, axis=-1) * inv_z2
    var_dxx = np.sum(wxx * wxx, axis=-1) * inv_z2
    var_dyy = np.sum(wyy * wyy, axis=-1) * inv_z2
    var_dxy = np.sum(wxy * wxy, axis=-1) * inv_z2

    assert float(np.max(np.abs(var_n - 1.0))) < 1e-7
    assert float(np.max(np.abs(var_dx - 0.5) / 0.5)) < 1e-5
    assert float(np.max(np.abs(var_dy - 0.5) / 0.5)) < 1e-5
    assert float(np.max(np.abs(var_dxx - 0.75) / 0.75)) < 3e-5
    assert float(np.max(np.abs(var_dyy - 0.75) / 0.75)) < 3e-5
    assert float(np.max(np.abs(var_dxy - 0.25) / 0.25)) < 1e-5


def test_lattice_analytical_correlation_oracle() -> None:
    """Exact 0.75*sigma lattice spatial correlation meets two-tier oracle vs exp(-d^2/4)."""
    ii, jj = np.meshgrid(np.arange(-18, 19), np.arange(-18, 19), indexing="ij")
    gx = ii.ravel().astype(np.float64) * LATTICE_SPACING_SIGMA
    gy = jj.ravel().astype(np.float64) * LATTICE_SPACING_SIGMA
    inv_z2 = 1.0 / (_NOISE_FIELD_NORM * _NOISE_FIELD_NORM)

    x0, y0 = 0.13, -0.21
    w0 = _taper_weights_and_derivatives(x0 - gx, y0 - gy, compute_derivatives=False)[0]
    var0 = float(np.sum(w0 * w0)) * inv_z2

    max_err_near = 0.0
    max_err_global = 0.0
    for d in np.linspace(0.0, 6.0, 61):
        ideal = math.exp(-0.25 * float(d) * float(d))
        for ang in (0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0):
            x1 = x0 + float(d) * math.cos(ang)
            y1 = y0 + float(d) * math.sin(ang)
            w1 = _taper_weights_and_derivatives(x1 - gx, y1 - gy, compute_derivatives=False)[0]
            var1 = float(np.sum(w1 * w1)) * inv_z2
            cov = float(np.sum(w0 * w1)) * inv_z2
            corr = cov / math.sqrt(var0 * var1)
            err = abs(corr - ideal)
            max_err_global = max(max_err_global, err)
            if d <= 2.0:
                max_err_near = max(max_err_near, err)

    assert max_err_near < 2e-6
    assert max_err_global < 3e-5


def test_noise_field_lossless_stencil_vs_bruteforce(simple_obstable: ObsTable) -> None:
    """169-offset stencil drops only identically zero weights and matches [-10, 10]^2."""
    kept = set(zip(_STENCIL_DI.tolist(), _STENCIL_DJ.tolist(), strict=True))
    dropped_di = []
    dropped_dj = []
    for di in range(-10, 11):
        for dj in range(-10, 11):
            if (di, dj) not in kept:
                dropped_di.append(di)
                dropped_dj.append(dj)

    pts = np.linspace(-0.5 * LATTICE_SPACING_SIGMA, 0.5 * LATTICE_SPACING_SIGMA, 15)
    xx, yy = np.meshgrid(pts, pts, indexing="ij")
    dx_drop = xx.ravel()[:, None] - np.array(dropped_di, dtype=np.float64)[None, :] * LATTICE_SPACING_SIGMA
    dy_drop = yy.ravel()[:, None] - np.array(dropped_dj, dtype=np.float64)[None, :] * LATTICE_SPACING_SIGMA
    w_drop = _taper_weights_and_derivatives(dx_drop, dy_drop, compute_derivatives=False)[0]
    assert np.all(w_drop == 0.0)

    sampler = KeyedSampler(17, "lsst", obstable=simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0]))[0])
    rng = np.random.default_rng(123)
    x_q = rng.uniform(-50.0, 50.0, size=20)
    y_q = rng.uniform(-50.0, 50.0, size=20)
    got = sampler.noise_field_tangent(x_q, y_q, 0)

    bf_di, bf_dj = np.meshgrid(np.arange(-10, 11), np.arange(-10, 11), indexing="ij")
    bf_di_flat = bf_di.ravel().astype(np.int64)
    bf_dj_flat = bf_dj.ravel().astype(np.int64)
    ref = np.empty_like(got)
    for k in range(len(x_q)):
        xt = x_q[k] / sigma0
        yt = y_q[k] / sigma0
        ic = int(math.floor(xt / LATTICE_SPACING_SIGMA + 0.5))
        jc = int(math.floor(yt / LATTICE_SPACING_SIGMA + 0.5))
        ii = ic + bf_di_flat
        jj = jc + bf_dj_flat
        w = _taper_weights_and_derivatives(
            xt - ii * LATTICE_SPACING_SIGMA,
            yt - jj * LATTICE_SPACING_SIGMA,
            compute_derivatives=False,
        )[0]
        z = sampler._normal(NOISE_FIELD_DRAW_NAME, 0, ii, jj)
        ref[k] = float(np.sum(w * z)) / _NOISE_FIELD_NORM

    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-14)


def test_noise_field_derivatives_finite_difference_and_c2_knots(simple_obstable: ObsTable) -> None:
    """Analytic gradient/Hessian match central finite differences and stay C2 across 4s and 5s."""
    sampler = KeyedSampler(55, "lsst", obstable=simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0]))[0])

    # Test interior points including large tangent offsets (thousands of arcsec)
    x_pts = np.array([0.11, -1.73, 2400.37, -3100.82], dtype=np.float64)
    y_pts = np.array([-0.29, 0.84, -1850.19, 2750.61], dtype=np.float64)
    sample = sampler.noise_field_tangent_derivatives(x_pts, y_pts, 0)

    h = 1e-5 * sigma0
    x_hi, x_lo = x_pts + h, x_pts - h
    y_hi, y_lo = y_pts + h, y_pts - h
    dx_fd = (sampler.noise_field_tangent(x_hi, y_pts, 0) - sampler.noise_field_tangent(x_lo, y_pts, 0)) / (
        x_hi - x_lo
    )
    dy_fd = (sampler.noise_field_tangent(x_pts, y_hi, 0) - sampler.noise_field_tangent(x_pts, y_lo, 0)) / (
        y_hi - y_lo
    )
    np.testing.assert_allclose(sample.dx, dx_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(sample.dy, dy_fd, rtol=1e-6, atol=1e-8)

    # Second derivatives verified via central differences of the analytic gradient
    sp_x = sampler.noise_field_tangent_derivatives(x_hi, y_pts, 0)
    sm_x = sampler.noise_field_tangent_derivatives(x_lo, y_pts, 0)
    sp_y = sampler.noise_field_tangent_derivatives(x_pts, y_hi, 0)
    sm_y = sampler.noise_field_tangent_derivatives(x_pts, y_lo, 0)
    dxx_fd = (sp_x.dx - sm_x.dx) / (x_hi - x_lo)
    dyy_fd = (sp_y.dy - sm_y.dy) / (y_hi - y_lo)
    dxy_fd = (sp_x.dy - sm_x.dy) / (x_hi - x_lo)
    np.testing.assert_allclose(sample.dxx, dxx_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(sample.dyy, dyy_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(sample.dxy, dxy_fd, rtol=1e-6, atol=1e-8)

    # C2 continuity across r = 4*sigma and r = 5*sigma from lattice point (0, 0)
    eps = 1e-6 * sigma0
    for r_knot in (TAPER_INNER_SIGMA * sigma0, TAPER_OUTER_SIGMA * sigma0):
        s_lo = sampler.noise_field_tangent_derivatives(r_knot - eps, 0.0, 0)
        s_hi = sampler.noise_field_tangent_derivatives(r_knot + eps, 0.0, 0)
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            v_lo = float(getattr(s_lo, field_name))
            v_hi = float(getattr(s_hi, field_name))
            assert abs(v_hi - v_lo) < 1e-4, f"Discontinuity in {field_name} across r={r_knot}: {v_hi - v_lo}"

    # Direct kernel C2 continuity normalized by Gaussian factor g(u) for full power at 5*sigma
    du = 1e-7
    for u_knot in (TAPER_INNER_SIGMA, TAPER_OUTER_SIGMA):
        g_knot = math.exp(-0.5 * u_knot * u_knot)
        lo = _taper_weights_and_derivatives(
            np.array([u_knot - du]), np.array([0.0]), compute_derivatives=True
        )
        hi = _taper_weights_and_derivatives(
            np.array([u_knot + du]), np.array([0.0]), compute_derivatives=True
        )
        for comp_lo, comp_hi in zip(lo, hi, strict=True):
            assert comp_lo is not None and comp_hi is not None
            assert abs(float(comp_hi[0]) - float(comp_lo[0])) / g_knot < 1e-4


def test_noise_field_empirical_monte_carlo_oracle() -> None:
    """Empirical variance, correlations, and derivative variances match continuous limits."""
    n_visits = 4_000
    sigma_target = 0.35
    seeing = sigma_target / FWHM_TO_SIGMA
    obstable = ObsTable(
        pd.DataFrame(
            {
                "ra": np.full(n_visits, 180.0),
                "dec": np.full(n_visits, 0.0),
                "time": 60000.0 + np.arange(n_visits, dtype=np.float64),
                "seeing": np.full(n_visits, seeing),
            }
        )
    )
    sampler = KeyedSampler(2026, "mc_survey", obstable=obstable)
    obs = np.arange(n_visits, dtype=np.int64)

    x0 = np.full(n_visits, 0.17)
    y0 = np.full(n_visits, -0.23)
    s0 = sampler.noise_field_tangent_derivatives(x0, y0, obs)

    assert abs(float(np.var(s0.value)) - 1.0) < 0.06
    expected_var_dx = 1.0 / (2.0 * sigma_target**2)
    expected_var_dxx = 3.0 / (4.0 * sigma_target**4)
    expected_var_dxy = 1.0 / (4.0 * sigma_target**4)
    assert abs(float(np.var(s0.dx)) - expected_var_dx) / expected_var_dx < 0.10
    assert abs(float(np.var(s0.dxx)) - expected_var_dxx) / expected_var_dxx < 0.10
    assert abs(float(np.var(s0.dxy)) - expected_var_dxy) / expected_var_dxy < 0.10

    for d_sigma in (0.5, 1.0, 2.0):
        n1 = sampler.noise_field_tangent(x0 + d_sigma * sigma_target, y0, obs)
        emp_corr = float(np.corrcoef(s0.value, n1)[0, 1])
        ideal_corr = math.exp(-0.25 * d_sigma * d_sigma)
        assert abs(emp_corr - ideal_corr) < 0.04


def test_noise_field_shapes_multi_visit_and_chunk_bit_identity(simple_obstable: ObsTable) -> None:
    """Noise field preserves 0D/2D/empty/multi-visit shapes and is bit-identical across chunks."""
    no_obs = KeyedSampler(42, "lsst")
    with pytest.raises(ValueError, match="ObsTable"):
        no_obs.noise_field(180.0, 0.0, 0)
    with pytest.raises(ValueError, match="ObsTable"):
        no_obs.noise_field_tangent(0.0, 0.0, 0)

    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)

    # 0D scalar
    v0 = sampler.noise_field_tangent(0.15, -0.25, 0)
    assert v0.shape == ()
    s0 = sampler.noise_field_tangent_derivatives(0.15, -0.25, 0)
    assert s0.value.shape == () and s0.dxy.shape == ()
    assert s0.value == v0

    # 2D grid + scalar obs_idx
    gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, 10), np.linspace(-2.0, 2.0, 12), indexing="ij")
    s_grid = sampler.noise_field_tangent_derivatives(gx, gy, 2)
    assert s_grid.value.shape == (10, 12)
    assert s_grid.dxx.shape == (10, 12)
    assert s_grid.value[3, 4] == sampler.noise_field_tangent(gx[3, 4], gy[3, 4], 2)

    # Empty array
    v_empty = sampler.noise_field_tangent(np.array([]), np.array([]), np.array([], dtype=np.int64))
    assert v_empty.shape == (0,) and v_empty.dtype == np.float64
    s_empty = sampler.noise_field_tangent_derivatives(
        np.array([]), np.array([]), np.array([], dtype=np.int64)
    )
    assert s_empty.value.shape == (0,) and s_empty.dxy.shape == (0,)

    # Mixed obs_idx with varying seeing sigma_k
    obs_mix = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    x_mix = np.array([0.1, -0.5, 1.2, -0.3, 0.7])
    y_mix = np.array([-0.2, 0.4, -0.8, 0.6, -0.1])
    s_mix = sampler.noise_field_tangent_derivatives(x_mix, y_mix, obs_mix)
    for k in range(5):
        sk = sampler.noise_field_tangent_derivatives(x_mix[k], y_mix[k], int(obs_mix[k]))
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            assert getattr(s_mix, field_name)[k] == getattr(sk, field_name)

    # 5,000 shuffled query points crossing chunk boundary match single-point and permuted batch bit-for-bit
    rng = np.random.default_rng(999)
    n_pts = 5_000
    x_big = rng.uniform(-100.0, 100.0, size=n_pts)
    y_big = rng.uniform(-100.0, 100.0, size=n_pts)
    obs_big = rng.integers(0, len(simple_obstable), size=n_pts, dtype=np.int64)
    s_big = sampler.noise_field_tangent_derivatives(x_big, y_big, obs_big)
    perm = rng.permutation(n_pts)
    inv_perm = np.argsort(perm)
    s_perm = sampler.noise_field_tangent_derivatives(x_big[perm], y_big[perm], obs_big[perm])
    for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
        np.testing.assert_array_equal(getattr(s_perm, field_name)[inv_perm], getattr(s_big, field_name))
    for idx_check in (0, 1023, 1024, 4095, 4096, 4999):
        s_one = sampler.noise_field_tangent_derivatives(
            x_big[idx_check], y_big[idx_check], int(obs_big[idx_check])
        )
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            assert getattr(s_big, field_name)[idx_check] == getattr(s_one, field_name)

    # Sky wrapper parity: vectorized mixed-visit sky calls match individual per-visit scalar calls
    ra_q = np.array([180.01, 359.96, 0.04, 120.02, 239.98])
    dec_q = np.array([0.01, -24.99, 15.01, 88.99, -88.99])
    nf_val = sampler.noise_field(ra_q, dec_q, obs_mix)
    nf_der = sampler.noise_field_derivatives(ra_q, dec_q, obs_mix)
    np.testing.assert_array_equal(nf_val, nf_der.value)
    ci_mix, cj_mix = sampler.sky_to_cell(ra_q, dec_q, obs_mix)
    for k in range(5):
        v_k = sampler.noise_field(float(ra_q[k]), float(dec_q[k]), int(obs_mix[k]))
        d_k = sampler.noise_field_derivatives(float(ra_q[k]), float(dec_q[k]), int(obs_mix[k]))
        ci_k, cj_k = sampler.sky_to_cell(float(ra_q[k]), float(dec_q[k]), int(obs_mix[k]))
        assert nf_val[k] == v_k
        assert ci_mix[k] == ci_k and cj_mix[k] == cj_k
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            assert getattr(nf_der, field_name)[k] == getattr(d_k, field_name)

    # 2D sky grid + scalar obs_idx shape check
    gra, gdec = np.meshgrid(np.linspace(179.99, 180.01, 4), np.linspace(-0.01, 0.01, 5), indexing="ij")
    assert sampler.noise_field(gra, gdec, 0).shape == (4, 5)
    assert sampler.noise_field_derivatives(gra, gdec, 0).dxy.shape == (4, 5)

    # ProcessPoolExecutor bit-identity
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        res_list = list(pool.map(_worker_eval_noise_field, [(sampler, ra_q, dec_q, obs_mix)] * 2))
    for worker_sample in res_list:
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            np.testing.assert_array_equal(getattr(worker_sample, field_name), getattr(nf_der, field_name))


def test_non_native_endian_uint64_overflow_and_parity() -> None:
    """Non-native-endian uint64 >= 2**63 raises OverflowError; valid big-endian matches native."""
    sampler = KeyedSampler(42, "lsst")
    for dtype_str in (">u8", "<u8"):
        with pytest.raises(OverflowError):
            sampler.seeds("endian.test", 0, np.array([1 << 63], dtype=dtype_str))
        valid_u = np.array([0, 7, (1 << 63) - 1], dtype=dtype_str)
        expected = sampler.seeds("endian.test", 0, np.array([0, 7, (1 << 63) - 1], dtype=np.int64))
        np.testing.assert_array_equal(sampler.seeds("endian.test", 0, valid_u), expected)

    strided_be = np.array([1, -5, 42, -99], dtype=">i8")[::2]
    np.testing.assert_array_equal(
        sampler.seeds("endian.test", 0, strided_be),
        sampler.seeds("endian.test", 0, np.array([1, 42], dtype=np.int64)),
    )


def test_scalar_outputs_are_0d_ndarrays(simple_obstable: ObsTable) -> None:
    """All keyed-draw, geometry, and noise-field methods return 0D np.ndarray for 0D inputs."""
    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)

    s0 = sampler.seeds("zero_d", 0)
    u0 = sampler.uniform("zero_d", 0)
    n0 = sampler.normal("zero_d", 0)
    for out in (s0, u0, n0):
        assert isinstance(out, np.ndarray) and out.shape == ()

    x0, y0 = sampler.sky_to_tangent(180.0, 0.0, 0)
    ra0, dec0 = sampler.tangent_to_sky(0.0, 0.0, 0)
    ci0, cj0 = sampler.sky_to_cell(180.0, 0.0, 0)
    for geom_out in (x0, y0, ra0, dec0, ci0, cj0):
        assert isinstance(geom_out, np.ndarray) and geom_out.shape == ()

    nf0 = sampler.noise_field(180.0, 0.0, 0)
    nfd0 = sampler.noise_field_derivatives(180.0, 0.0, 0)
    assert isinstance(nf0, np.ndarray) and nf0.shape == ()
    for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
        arr = getattr(nfd0, field_name)
        assert isinstance(arr, np.ndarray) and arr.shape == ()


def test_ra_wraparound_equivalent_angles_match_cell_and_tangent() -> None:
    """Equivalent RAs (0, 360, -360 deg) map identically to tangent offset 0 and lattice cell 0."""
    obstable = ObsTable(
        pd.DataFrame(
            {
                "ra": [0.0],
                "dec": [0.0],
                "time": [60000.0],
                "filter": ["r"],
                "seeing": [0.7],
            }
        ),
        survey_name="wrap_test",
    )
    sampler = KeyedSampler(42, "wrap_test", obstable=obstable)

    x, y = sky_to_tangent([0.0, 360.0, -360.0], [0.0, 0.0, 0.0], 0.0, 0.0)
    np.testing.assert_array_equal(x, np.array([0.0, 0.0, 0.0]))
    np.testing.assert_array_equal(y, np.array([0.0, 0.0, 0.0]))

    ci, cj = sampler.sky_to_cell([0.0, 360.0, -360.0], [0.0, 0.0, 0.0], 0)
    np.testing.assert_array_equal(ci, np.array([0, 0, 0], dtype=np.int64))
    np.testing.assert_array_equal(cj, np.array([0, 0, 0], dtype=np.int64))

    # Small offset precision near RA=180 deg is preserved without catastrophic cancellation
    x_tiny, _ = sky_to_tangent(180.0 + 1e-10, 0.0, 180.0, 0.0)
    expected_tiny = math.tan(math.radians((180.0 + 1e-10) - 180.0)) * ARCSEC_PER_RAD
    assert abs(float(x_tiny) - expected_tiny) < 1e-15


def test_lattice_coordinate_overflow_raises(simple_obstable: ObsTable) -> None:
    """Extreme tangent offsets that would overflow int64 lattice indices raise ValueError cleanly."""
    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    with pytest.raises(ValueError, match="Lattice coordinates"):
        sampler.noise_field_tangent(1e19, 0.0, 0)
    with pytest.raises(ValueError, match="Lattice coordinates"):
        sampler.noise_field_tangent_derivatives(0.0, -1e19, 0)


def test_noise_field_derivatives_peak_memory_below_50mb(simple_obstable: ObsTable) -> None:
    """Chunked derivative evaluation keeps temporary working memory strictly below 50 MB."""
    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    rng = np.random.default_rng(77)
    n_pts = 8_192
    x = rng.uniform(-50.0, 50.0, size=n_pts)
    y = rng.uniform(-50.0, 50.0, size=n_pts)

    tracemalloc.start()
    try:
        _ = sampler.noise_field_tangent_derivatives(x, y, 0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 50 * 1024 * 1024, f"Peak memory {peak_bytes / (1024**2):.1f} MB exceeded 50 MB"


def test_cross_stream_statistical_independence() -> None:
    """Distinct draw_name and obs_idx streams are statistically uncorrelated."""
    sampler = KeyedSampler(42, "lsst")
    idx = np.arange(50_000, dtype=np.int64)
    a = sampler.normal("stream.alpha", 0, idx)
    b = sampler.normal("stream.beta", 0, idx)
    c = sampler.normal("stream.alpha", 1, idx)
    assert abs(float(np.corrcoef(a, b)[0, 1])) < 0.02
    assert abs(float(np.corrcoef(a, c)[0, 1])) < 0.02
