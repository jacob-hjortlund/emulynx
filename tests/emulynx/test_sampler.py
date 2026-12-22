"""Unit, statistical, geometry, and process-executor tests for emulynx.sampler."""

from __future__ import annotations

import math
import pickle
import tracemalloc
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.obstable.opsim import OpSim
from scipy import integrate, stats

from emulynx.exceptions import CompatibilityError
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
    _read_obstable_floats,
    _resolve_tabular_draw_keys,
    _taper_weights,
    _taper_weights_and_derivatives,
    _u64_to_normal,
    assign_draw_slots,
    check_psf_sigma_compatibility,
    compute_psf_sigma,
    rotate_tangent_to_frame,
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


def _worker_eval_all(
    args: tuple[KeyedSampler, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, NoiseFieldSample]:
    """Module-level worker for ProcessPoolExecutor pickling and parity tests."""
    sampler, obs, ii, jj, ra, dec = args
    s = sampler.seeds("worker.seeds", obs, ii, jj)
    u = sampler.uniform("worker.uniform", obs, ii, jj)
    n = sampler.normal("worker.normal", obs, ii, jj)
    ci, cj = sampler.sky_to_cell(ra, dec, obs)
    nfd = sampler.noise_field_derivatives(ra, dec, obs)
    return s, u, n, ci, cj, nfd


def test_seed_from_rng_normalization_and_idempotence() -> None:
    """seed_from_rng normalizes ints, Generators, and None idempotently and rejects bad types."""
    assert seed_from_rng(0) == 0 and seed_from_rng(42) == 42
    assert seed_from_rng(np.int64(123456789)) == 123456789
    assert isinstance(seed_from_rng(np.uint64(99)), int)

    s_gen = seed_from_rng(np.random.default_rng(123))
    assert isinstance(s_gen, int) and 0 <= s_gen < (1 << 64)
    assert seed_from_rng(s_gen) == s_gen == seed_from_rng(np.random.default_rng(123))

    s_none = seed_from_rng(None)
    assert isinstance(s_none, int) and 0 <= s_none < (1 << 64)

    for bad in (True, False, np.bool_(True), 3.14, "42"):
        with pytest.raises(TypeError):
            seed_from_rng(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        seed_from_rng(-1)


def test_psf_sigma_footprint_and_seeing_fallback(
    simple_obstable: ObsTable, seeing_only_obstable: ObsTable
) -> None:
    """compute_psf_sigma matches psf_footprint, OpSim, and seeing fallback and validates errors."""
    assert math.isclose(
        FWHM_TO_SIGMA, 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0))), rel_tol=0.0, abs_tol=1e-16
    )
    assert (LATTICE_SPACING_SIGMA, TAPER_INNER_SIGMA, TAPER_OUTER_SIGMA) == (0.75, 4.0, 5.0)
    assert RESERVED_DRAW_NAME_PREFIXES == ("emulynx.", "_")
    assert NOISE_FIELD_DRAW_NAME == "emulynx.noise_field"

    sigma = compute_psf_sigma(simple_obstable, np.array([0, 2, 4], dtype=np.int64))
    np.testing.assert_allclose(sigma, np.array([0.7, 0.6, 0.8]) * FWHM_TO_SIGMA, rtol=1e-14, atol=0.0)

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
    np.testing.assert_allclose(
        compute_psf_sigma(opsim, np.array([0, 1])), np.array([0.75, 1.05]) * FWHM_TO_SIGMA, rtol=1e-14
    )
    check_psf_sigma_compatibility(opsim)

    empty = compute_psf_sigma(simple_obstable, np.array([], dtype=np.int64))
    assert empty.dtype == np.float64 and empty.shape == (0,)

    no_psf = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0]})
    fp_no_scale = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0], "psf_footprint": [20.0]})
    bad_seeing = ObsTable(
        {"ra": [0.0, 1.0], "dec": [0.0, 0.0], "time": [60000.0, 60001.0], "seeing": [0.7, 0.0]}
    )
    nan_seeing = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0], "seeing": [float("nan")]})
    bool_seeing = ObsTable({"ra": [0.0], "dec": [0.0], "time": [60000.0], "seeing": [True]})

    for tbl, pat in (
        (no_psf, "psf_footprint"),
        (fp_no_scale, "pixel_scale"),
        (bad_seeing, "positive"),
        (nan_seeing, "finite"),
        (bool_seeing, "seeing"),
    ):
        with pytest.raises(ValueError, match=pat):
            check_psf_sigma_compatibility(tbl)

    # Public sampler boolean checks (both array, scalar fast path, and ObsTable pointings)
    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    with pytest.raises(ValueError, match="coord"):
        sampler.noise_field_tangent([0.0, True], 0.0, 0)
    with pytest.raises(ValueError, match="coord"):
        sampler.noise_field_tangent_derivatives(True, 0.0, 0)
    with pytest.raises(TypeError, match="obs_idx"):
        sampler.noise_field_tangent_derivatives(0.0, 0.0, True)
    bool_ra_obs = ObsTable({"ra": [True], "dec": [0.0], "time": [60000.0], "seeing": [0.7]})
    with pytest.raises(ValueError, match="ra"):
        KeyedSampler(42, "lsst", obstable=bool_ra_obs).sky_to_tangent(0.0, 0.0, 0)

    empty_valid = ObsTable(
        pd.DataFrame({c: pd.Series([], dtype=float) for c in ("ra", "dec", "time", "seeing")})
    )
    check_psf_sigma_compatibility(empty_valid)

    for bad_idx, exc in (
        (np.array([-1]), ValueError),
        (np.array([len(simple_obstable)]), ValueError),
        (np.array([0.0]), TypeError),
        (np.array([True]), TypeError),
    ):
        with pytest.raises(exc):
            compute_psf_sigma(simple_obstable, bad_idx)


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
        assert 0.0 <= float(ra2) < 360.0 and -90.0 <= float(dec2) <= 90.0
        sep = _angular_sep_arcsec(ra, dec, float(ra2), float(dec2))
        assert sep < 1e-9, f"Round-trip failed for {(ra, dec, ra0, dec0)}: sep={sep}"

    ra_wrap, _ = tangent_to_sky(-1e-12, 0.0, 0.0, 0.0)
    assert 0.0 <= float(ra_wrap) < 360.0
    ra_zero, dec_zero = tangent_to_sky(0.0, 0.0, 0.0, 0.0)
    assert float(ra_zero) == 0.0 and not math.copysign(1.0, float(ra_zero)) < 0.0 and float(dec_zero) == 0.0

    # Equivalent RAs (0, 360, -360) and tiny offset near RA=180 deg without catastrophic cancellation
    x_eq, y_eq = sky_to_tangent([0.0, 360.0, -360.0], [0.0, 0.0, 0.0], 0.0, 0.0)
    np.testing.assert_array_equal(x_eq, np.zeros(3))
    np.testing.assert_array_equal(y_eq, np.zeros(3))
    x_tiny, _ = sky_to_tangent(180.0 + 1e-10, 0.0, 180.0, 0.0)
    assert abs(float(x_tiny) - math.tan(math.radians((180.0 + 1e-10) - 180.0)) * ARCSEC_PER_RAD) < 1e-15

    # Cardinal signs and exact absolute-scale oracle: +x East (+RA), +y North (+Dec)
    x_e0, y_e0 = sky_to_tangent(0.01, 0.0, 0.0, 0.0)
    expected_x_e = math.tan(math.radians(0.01)) * ARCSEC_PER_RAD
    assert abs(float(x_e0) - expected_x_e) < 1e-13 and abs(float(y_e0)) < 1e-12
    x_e, y_e = sky_to_tangent(180.01, 0.0, 180.0, 0.0)
    assert abs(float(x_e) - math.tan(math.radians(180.01 - 180.0)) * ARCSEC_PER_RAD) < 1e-13
    assert abs(float(y_e)) < 1e-10
    x_n, y_n = sky_to_tangent(180.0, 0.01, 180.0, 0.0)
    assert abs(float(x_n)) < 1e-10 and abs(float(y_n) - expected_x_e) < 1e-12

    for bad_args, pat in (
        ((270.0, 0.0, 180.0, 0.0), "pointing"),
        ((0.0, 0.0, 180.0, 0.0), "pointing"),
        ((0.0, 91.0, 0.0, 0.0), "dec"),
        ((float("nan"), 0.0, 0.0, 0.0), "finite"),
    ):
        with pytest.raises(ValueError, match=pat):
            sky_to_tangent(*bad_args)


def test_rotate_tangent_to_frame_east_of_north_and_broadcast() -> None:
    """rotate_tangent_to_frame applies East-of-North PA rotation, broadcasts, and inverts."""
    # +90 deg: +y_frame points East (+1, 0), so (1, 0) -> (0, 1) and (1, 1) -> (-1, 1)
    xf, yf = rotate_tangent_to_frame(np.array([1.0, 1.0]), np.array([0.0, 1.0]), 90.0)
    np.testing.assert_allclose(xf, [0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(yf, [1.0, 1.0], atol=1e-12)
    # Scalar 0 deg fast path returns broadcasted float64 arrays (not views of inputs)
    x_in = np.array([1.5, -2.5], dtype=np.float32)
    y_in = np.array([3.0], dtype=np.float32)
    xf0, yf0 = rotate_tangent_to_frame(x_in, y_in, 0.0)
    assert xf0.dtype == np.float64 and yf0.dtype == np.float64
    assert xf0.shape == (2,) and yf0.shape == (2,)
    np.testing.assert_array_equal(xf0, [1.5, -2.5])
    np.testing.assert_array_equal(yf0, [3.0, 3.0])
    # Asymmetric 30 deg & 60 deg vectorized rotation_deg array (never scalar truth-value ambiguity)
    ang = np.array([0.0, 30.0, 60.0])
    x_e = np.array([1.0, 2.0, -0.5])
    y_n = np.array([0.0, -1.5, 3.0])
    xf2, yf2 = rotate_tangent_to_frame(x_e, y_n, ang)
    rad = np.deg2rad(ang)
    np.testing.assert_allclose(xf2, x_e * np.cos(rad) - y_n * np.sin(rad))
    np.testing.assert_allclose(yf2, x_e * np.sin(rad) + y_n * np.cos(rad))
    # Exact inverse with -rotation_deg
    xe_back, yn_back = rotate_tangent_to_frame(xf2, yf2, -ang)
    np.testing.assert_allclose(xe_back, x_e, atol=1e-12)
    np.testing.assert_allclose(yn_back, y_n, atol=1e-12)
    # Broadcasted shape when rotation_deg has larger shape than (x_east, y_north)
    xf_b, yf_b = rotate_tangent_to_frame(
        np.array([[1.0], [2.0]]), np.array([0.0]), np.array([0.0, 90.0, 180.0])
    )
    assert xf_b.shape == (2, 3) and yf_b.shape == (2, 3)
    np.testing.assert_allclose(xf_b, [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0]], atol=1e-12)
    np.testing.assert_allclose(yf_b, [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]], atol=1e-12)


@pytest.mark.parametrize("rot_deg", [0.0, 30.0, 60.0, 90.0, -30.0])
def test_rotate_tangent_to_frame_matches_detector_footprint_rotate_to_center(rot_deg: float) -> None:
    """rotate_tangent_to_frame matches lightcurvelynx DetectorFootprint.rotate_to_center in arcsec."""
    from lightcurvelynx.astro_utils.detector_footprint import DetectorFootprint

    ra0, dec0 = 180.0, -25.0
    x_e = np.array([10.0, 0.0, 7.0, -12.5])
    y_n = np.array([0.0, 10.0, -5.0, 3.25])
    ra, dec = tangent_to_sky(x_e, y_n, ra0, dec0)
    lon_deg, lat_deg = DetectorFootprint.rotate_to_center(
        ra.copy(),
        dec.copy(),
        np.full_like(ra, ra0),
        np.full_like(dec, dec0),
        rotation=np.full_like(ra, rot_deg),
    )
    xf, yf = rotate_tangent_to_frame(x_e, y_n, rot_deg)
    np.testing.assert_allclose(xf, lon_deg * 3600.0, atol=1e-3)
    np.testing.assert_allclose(yf, lat_deg * 3600.0, atol=1e-3)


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
    assert sampler.seed == 42 and sampler.survey_name == "lsst" and sampler.obstable is None

    # 0D scalar outputs are always 0D np.ndarray; 1D/2D/empty shapes match bit-for-bit
    s_scalar = sampler.seeds("demo", 3, -4, 5)
    assert isinstance(s_scalar, np.ndarray) and s_scalar.shape == () and s_scalar.dtype == np.uint64
    assert isinstance(sampler.uniform("demo", 0), np.ndarray) and sampler.uniform("demo", 0).shape == ()
    assert isinstance(sampler.normal("demo", 0), np.ndarray) and sampler.normal("demo", 0).shape == ()
    s_1d = sampler.seeds("demo", np.array([3, 3]), np.array([-4, 10]), np.array([5, -2]))
    assert s_1d.shape == (2,) and s_1d[0] == s_scalar

    ii_2d = np.array([[-4, 1], [2, 3]], dtype=np.int64)
    jj_2d = np.array([[5, 6], [7, 8]], dtype=np.int64)
    n_2d = sampler.normal("demo", 3, ii_2d, jj_2d)
    assert n_2d.shape == (2, 2) and n_2d[0, 0] == sampler.normal("demo", 3, -4, 5)

    empty = sampler.uniform("demo", np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert empty.shape == (0,) and empty.dtype == np.float64

    with np.errstate(over="raise"):
        _ = sampler.normal("demo", 1, np.array([-100, 0, 100]), np.array([2**62, -(2**62), 7]))

    # Strided non-contiguous slices match contiguous copies bit-for-bit
    strided = np.arange(-20, 20, dtype=np.int64)[::2]
    assert not strided.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        sampler.seeds("demo", 5, strided, strided[::-1]),
        sampler.seeds("demo", 5, np.ascontiguousarray(strided), np.ascontiguousarray(strided[::-1])),
    )

    for bad_ovf in (np.array([1 << 63], dtype=np.uint64), 1 << 63):
        with pytest.raises((OverflowError, ValueError)):
            sampler.seeds("demo", 0, bad_ovf)

    for args, exc in (
        ((0, 1.5), TypeError),
        ((True, 0), TypeError),
        ((0, np.array([True, False])), TypeError),
        ((-1, 0), ValueError),
    ):
        with pytest.raises(exc):
            sampler.normal("demo", *args)

    # Reserved prefix enforcement on public vs internal methods
    for bad_name in ("emulynx.noise_field", "_private", "", "   "):
        with pytest.raises(ValueError, match="draw_name"):
            sampler.seeds(bad_name, 0, 0)
    with pytest.raises(ValueError, match="draw_name"):
        sampler.uniform("emulynx.x", 0, 0)
    with pytest.raises(ValueError, match="draw_name"):
        sampler.normal("_x", 0, 0)
    for non_res in ("user.draw", ""):
        with pytest.raises(ValueError):
            sampler._seeds(non_res, 0, 0)
    with pytest.raises(ValueError, match="reserved"):
        sampler._uniform("user.draw", 0, 0)
    with pytest.raises(ValueError, match="reserved"):
        sampler._normal("user.draw", 0, 0)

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
    assert z_ext[0] == -z_ext[3] and z_ext[1] == -z_ext[2]
    assert math.isclose(float(z_ext[3]), 8.2095361516013874, rel_tol=1e-14)
    assert math.isclose(float(z_ext[2]), 2.782916424671767e-16, rel_tol=1e-12)

    sampler = KeyedSampler.from_rng(np.random.default_rng(7), "lsst")
    idx = np.arange(50_000, dtype=np.int64)
    u = sampler.uniform("dist.u", idx)
    assert np.all((u >= 0.0) & (u < 1.0))

    z = sampler.normal("dist.z", idx)
    assert np.all(np.isfinite(z))
    assert abs(float(np.mean(z))) < 0.02 and abs(float(np.std(z)) - 1.0) < 0.02
    assert stats.kstest(z, "norm")[1] > 1e-3
    assert abs(float(np.corrcoef(z[:-1], z[1:])[0, 1])) < 0.02

    # Cross-stream statistical independence across draw_name and obs_idx
    z_other_name = sampler.normal("dist.z_beta", 0, idx)
    z_same0 = sampler.normal("dist.z_alpha", 0, idx)
    z_other_obs = sampler.normal("dist.z_alpha", 1, idx)
    assert abs(float(np.corrcoef(z_same0, z_other_name)[0, 1])) < 0.02
    assert abs(float(np.corrcoef(z_same0, z_other_obs)[0, 1])) < 0.02

    # 2D grid lag-1 autocorrelation along both axes
    grid_i, grid_j = np.meshgrid(np.arange(-100, 100), np.arange(-100, 100), indexing="ij")
    z_grid = sampler.normal("dist.grid", 0, grid_i, grid_j)
    assert abs(float(np.corrcoef(z_grid[:-1, :].ravel(), z_grid[1:, :].ravel())[0, 1])) < 0.02
    assert abs(float(np.corrcoef(z_grid[:, :-1].ravel(), z_grid[:, 1:].ravel())[0, 1])) < 0.02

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
    no_obs = KeyedSampler(42, "lsst")
    for fn, args in (
        (no_obs.sky_to_tangent, (180.0, 0.0, 0)),
        (no_obs.tangent_to_sky, (0.0, 0.0, 0)),
        (no_obs.sky_to_cell, (180.0, 0.0, 0)),
    ):
        with pytest.raises(ValueError, match="ObsTable"):
            fn(*args)

    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0]))[0])
    delta0 = LATTICE_SPACING_SIGMA * sigma0

    # Equivalent RAs map identically to cell 0; scalar geometry outputs are 0D ndarrays
    for g in (
        *sampler.sky_to_tangent(180.0, 0.0, 0),
        *sampler.tangent_to_sky(0.0, 0.0, 0),
        *sampler.sky_to_cell(180.0, 0.0, 0),
    ):
        assert isinstance(g, np.ndarray) and g.shape == ()
    ci_eq, cj_eq = sampler.sky_to_cell([180.0, 540.0, -180.0], [0.0, 0.0, 0.0], 0)
    np.testing.assert_array_equal(ci_eq, np.zeros(3, dtype=np.int64))
    np.testing.assert_array_equal(cj_eq, np.zeros(3, dtype=np.int64))

    # Near-bifurcation pair separated by 0.44*sigma landing inside the same 0.75*sigma cell
    x_pts = np.array([0.1 * delta0, 0.1 * delta0 + 0.44 * sigma0, -0.2 * delta0])
    y_pts = np.array([0.2 * delta0, 0.2 * delta0, -0.3 * delta0])
    ra_pts, dec_pts = sampler.tangent_to_sky(x_pts, y_pts, 0)
    ci, cj = sampler.sky_to_cell(ra_pts, dec_pts, 0)
    np.testing.assert_array_equal(ci, np.array([0, 0, -1], dtype=np.int64))
    np.testing.assert_array_equal(cj, np.array([0, 0, -1], dtype=np.int64))

    slots = assign_draw_slots(ci, cj, x_pts, y_pts)
    np.testing.assert_array_equal(slots, np.array([0, 1, 0], dtype=np.int64))
    perm = np.array([2, 1, 0])
    np.testing.assert_array_equal(
        assign_draw_slots(ci[perm], cj[perm], x_pts[perm], y_pts[perm]), slots[perm]
    )

    draws = sampler.normal("test.slot", 0, ci, cj, slots)
    assert draws[0] != draws[1]

    empty_slots = assign_draw_slots([], [], [], [])
    assert empty_slots.dtype == np.int64 and empty_slots.shape == (0,)
    with pytest.raises(ValueError, match="Duplicate"):
        assign_draw_slots([0, 0], [0, 0], [1.0, 1.0], [2.0, 2.0])


def test_sampler_pickle_and_process_pool_parity(
    simple_obstable: ObsTable, spawn_pool: ProcessPoolExecutor
) -> None:
    """Pickling excludes lazy caches and matches legacy state and spawn ProcessPoolExecutor."""
    sampler = KeyedSampler(99, "lsst", obstable=simple_obstable)
    # Warm both caches before pickling to verify caches are excluded from pickled state.
    _ = sampler.sky_to_tangent(180.01, 0.01, 0)
    _ = sampler.noise_field_tangent_derivatives(0.1, -0.2, 0)
    assert 0 in sampler._pointing_cache and 0 in sampler._sigma_cache
    state = sampler.__getstate__()
    assert "_pointing_cache" not in state and "_sigma_cache" not in state

    restored = pickle.loads(pickle.dumps(sampler))
    assert restored._pointing_cache == {} and restored._sigma_cache == {}

    legacy = KeyedSampler.__new__(KeyedSampler)
    legacy.__setstate__({"_seed": 99, "_survey_name": "lsst", "_obstable": simple_obstable})
    assert legacy._pointing_cache == {} and legacy._sigma_cache == {}

    obs = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    ii = np.array([-3, 0, 7, -11, 42], dtype=np.int64)
    jj = np.array([5, -2, 8, 19, -1], dtype=np.int64)
    ra = np.array([180.01, 359.96, 0.04, 120.02, 239.98], dtype=np.float64)
    dec = np.array([0.01, -24.99, 15.01, 88.99, -88.99], dtype=np.float64)

    expected = _worker_eval_all((sampler, obs, ii, jj, ra, dec))
    from_pickle = _worker_eval_all((restored, obs, ii, jj, ra, dec))
    from_legacy = _worker_eval_all((legacy, obs, ii, jj, ra, dec))
    worker_results = list(spawn_pool.map(_worker_eval_all, [(sampler, obs, ii, jj, ra, dec)] * 2))

    for res in (from_pickle, from_legacy, *worker_results):
        for exp_arr, got_arr in zip(expected[:5], res[:5], strict=True):
            np.testing.assert_array_equal(got_arr, exp_arr)
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            np.testing.assert_array_equal(getattr(res[5], field_name), getattr(expected[5], field_name))

    # Single-visit scalar calls repopulate caches on unpickled sampler and match bit-for-bit.
    exp_xy = sampler.sky_to_tangent(359.96, -24.99, 1)
    got_xy = restored.sky_to_tangent(359.96, -24.99, 1)
    np.testing.assert_array_equal(got_xy[0], exp_xy[0])
    np.testing.assert_array_equal(got_xy[1], exp_xy[1])
    exp_nf = sampler.noise_field_tangent_derivatives(0.15, -0.25, 1)
    got_nf = restored.noise_field_tangent_derivatives(0.15, -0.25, 1)
    assert 1 in restored._pointing_cache and 1 in restored._sigma_cache
    for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
        np.testing.assert_array_equal(getattr(got_nf, field_name), getattr(exp_nf, field_name))


class _StubObsTable:
    """Minimal ObsTable duck-type for testing lazy pointing/sigma cache validation."""

    def __init__(self, cols: dict[str, list[object]]) -> None:
        self._cols = cols

    def __len__(self) -> int:
        return len(next(iter(self._cols.values())))

    def __contains__(self, key: str) -> bool:
        return key in self._cols

    def __getitem__(self, key: str) -> pd.Series:
        return pd.Series(self._cols[key])

    def get_value_per_row(self, col: str, indices: np.ndarray) -> np.ndarray:
        """Return raw per-row values for the requested visit indices."""
        vals = self._cols[col]
        return np.asarray([vals[int(i)] for i in indices])


def test_sampler_lazy_cache_validation_and_non_poisoning() -> None:
    """Lazy cache ignores unqueried bad visits and never caches non-finite or bad-dec pointings."""
    real_obs = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0, 180.0],
                "dec": [0.0, 0.0],
                "time": [60000.0, 60001.0],
                "seeing": [0.8, -0.5],
            }
        )
    )
    real_sampler = KeyedSampler(42, "lsst", obstable=real_obs)
    assert np.isfinite(real_sampler.noise_field_tangent_derivatives(0.1, -0.2, 0).value)
    assert set(real_sampler._sigma_cache) == {0}
    for _ in range(2):
        with pytest.raises(ValueError, match="positive"):
            real_sampler.noise_field_tangent_derivatives(0.0, 0.0, 1)
    assert set(real_sampler._sigma_cache) == {0}

    stub_obs = _StubObsTable(
        {
            "ra": [180.0, 180.0, float("nan"), 180.0, 180.0],
            "dec": [0.0, 95.0, 0.0, None, 0.0],
            "seeing": [0.8, 0.8, 0.8, 0.8, -0.5],
        }
    )
    sampler = KeyedSampler(42, "lsst", obstable=stub_obs)  # type: ignore[arg-type]

    # Valid visit 0 succeeds despite invalid rows at visits 1..4.
    x0, y0 = sampler.sky_to_tangent(180.01, 0.01, 0)
    assert np.isfinite(x0) and np.isfinite(y0)
    s0 = sampler.noise_field_tangent_derivatives(0.1, -0.2, 0)
    assert np.isfinite(s0.value)
    assert set(sampler._pointing_cache) == {0} and set(sampler._sigma_cache) == {0}

    # Invalid visits raise on repeated queries without poisoning either cache.
    for _ in range(2):
        with pytest.raises(ValueError, match=r"dec.*\[-90, 90\]"):
            sampler.sky_to_tangent(180.0, 0.0, 1)
        with pytest.raises(ValueError, match=r"dec.*\[-90, 90\]"):
            sampler.tangent_to_sky(0.0, 0.0, 1)
        with pytest.raises(ValueError, match="finite"):
            sampler.sky_to_tangent(180.0, 0.0, 2)
        with pytest.raises(ValueError, match="finite"):
            sampler.sky_to_tangent(180.0, 0.0, 3)
        with pytest.raises(ValueError, match="positive"):
            sampler.noise_field_tangent_derivatives(0.0, 0.0, 4)
        with pytest.raises(ValueError, match="positive"):
            sampler.noise_field_tangent([0.0], [0.0], [4])
    assert set(sampler._pointing_cache) == {0} and set(sampler._sigma_cache) == {0}

    for bad_obs in (-1, len(stub_obs)):
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 5\)\."):
            sampler.sky_to_tangent(180.0, 0.0, bad_obs)
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 5\)\."):
            sampler.noise_field_tangent_derivatives(0.0, 0.0, bad_obs)
    assert set(sampler._pointing_cache) == {0} and set(sampler._sigma_cache) == {0}

    # Multi-visit bounds check in _lookup_visit_arrays rejects out-of-range mixed obs_idx.
    for bad in ([0, -1], [0, 5]):
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 5\)\."):
            sampler.sky_to_tangent([180.0, 180.0], [0.0, 0.0], bad)
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 5\)\."):
            sampler.noise_field_tangent([0.0, 0.0], [0.0, 0.0], bad)


def test_obstable_per_band_bool_and_lazy_filter_validation() -> None:
    """Per-band ObsTable dicts reject bools without caching and resolve requested filters lazily."""
    base_df = pd.DataFrame(
        {"ra": [180.0, 181.0], "dec": [0.0, 0.0], "time": [60000.0, 60001.0], "filter": ["r", "g"]}
    )

    for tbl, pat in (
        (ObsTable(base_df, seeing={"r": True, "g": 0.8}), "seeing"),
        (
            ObsTable(base_df, psf_footprint={"r": 25.0, "g": 25.0}, pixel_scale={"r": True, "g": 0.2}),
            "pixel_scale",
        ),
        (ObsTable(base_df, psf_footprint={"r": True, "g": 25.0}, pixel_scale=0.2), "psf_footprint"),
    ):
        sampler = KeyedSampler(42, "lsst", obstable=tbl)
        with pytest.raises(ValueError, match=pat):
            compute_psf_sigma(tbl, np.array([0], dtype=np.int64))
        with pytest.raises(ValueError, match=pat):
            sampler.noise_field_tangent(0.0, 0.0, 0)
        with pytest.raises(ValueError, match=pat):
            sampler.noise_field_tangent_derivatives(0.0, 0.0, 0)
        with pytest.raises(ValueError, match=pat):
            check_psf_sigma_compatibility(tbl)
        assert 0 not in sampler._sigma_cache

    # Incomplete per-band dict succeeds lazily on visit 0 ("r"), fails on visit 1 ("g") & full check.
    partial_tbl = ObsTable(base_df, seeing={"r": 0.8})
    partial_sampler = KeyedSampler(42, "lsst", obstable=partial_tbl)
    np.testing.assert_allclose(
        compute_psf_sigma(partial_tbl, np.array([0], dtype=np.int64)),
        np.array([0.8 * FWHM_TO_SIGMA]),
        rtol=1e-15,
    )
    assert np.isfinite(partial_sampler.noise_field_tangent(0.0, 0.0, 0))
    assert np.isfinite(partial_sampler.noise_field_tangent_derivatives(0.0, 0.0, 0).value)
    assert set(partial_sampler._sigma_cache) == {0}
    with pytest.raises(ValueError, match=r"missing filter 'g'"):
        compute_psf_sigma(partial_tbl, np.array([1], dtype=np.int64))
    with pytest.raises(ValueError, match=r"missing filter 'g'"):
        partial_sampler.noise_field_tangent(0.0, 0.0, 1)
    assert 1 not in partial_sampler._sigma_cache
    with pytest.raises(ValueError, match=r"missing filter 'g'"):
        check_psf_sigma_compatibility(partial_tbl)

    # Empty selection on a populated table stays lazy across scalar, dict, and column metadata.
    assert compute_psf_sigma(ObsTable(base_df, seeing=-0.8), np.array([], dtype=np.int64)).size == 0

    # Missing filter column with dict seeing raises ValueError cleanly.
    no_filter_tbl = ObsTable(
        pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0]}), seeing={"r": 0.8}
    )
    with pytest.raises(ValueError, match="filter"):
        compute_psf_sigma(no_filter_tbl, np.array([0], dtype=np.int64))

    # 0-row tables reject bool dict/scalar entries and accept valid dict/scalar entries.
    empty_df = pd.DataFrame({c: pd.Series([], dtype=float) for c in ("ra", "dec", "time")})
    for bad_empty in (ObsTable(empty_df, seeing={"r": True}), ObsTable(empty_df, seeing=True)):
        with pytest.raises(ValueError, match="seeing"):
            check_psf_sigma_compatibility(bad_empty)
    for ok_empty in (ObsTable(empty_df, seeing={"r": 0.8}), ObsTable(empty_df, seeing=0.8)):
        check_psf_sigma_compatibility(ok_empty)


def test_read_obstable_floats_sources_bounds_defaults_and_hazards(monkeypatch: pytest.MonkeyPatch) -> None:
    """_read_obstable_floats handles scalar/mapping/Series, bounds, defaults, empty idx, and bad values."""
    df = pd.DataFrame(
        {
            "ra": [10.0, 11.0, 12.0, 13.0],
            "dec": [0.0, 0.0, 0.0, 0.0],
            "time": [60000.0, 60001.0, 60002.0, 60003.0],
            "filter": ["r", "g", "r", "i"],
            "per_row": [0.0, 1.5, 2.5, -1e-9],
        }
    )
    obs = ObsTable(
        df,
        scalar_val=2.5,
        band_val={"r": 0.0, "g": 1.2, "i": 3.4},
        per_row={"r": True},  # Column must take precedence over survey_values.
        survey_name="test",
    )

    def _forbid_scan(*args: object, **kwargs: object) -> None:
        pytest.fail("get_value_per_row must not be called for Series or per-band Mapping columns")

    monkeypatch.setattr(obs, "get_value_per_row", _forbid_scan)

    # Scalar, per-band mapping (positional iloc without full scan), and per-row Series.
    np.testing.assert_array_equal(
        _read_obstable_floats(obs, "scalar_val", [2, 0]), np.array([2.5, 2.5], dtype=np.float64)
    )
    np.testing.assert_array_equal(
        _read_obstable_floats(obs, "band_val", [3, 0, 1], min_val=0.0, strict_min=False),
        np.array([3.4, 0.0, 1.2], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        _read_obstable_floats(obs, "per_row", [0, 2], min_val=0.0, strict_min=False),
        np.array([0.0, 2.5], dtype=np.float64),
    )
    # Scalar string filter with per-band mapping.
    obs_scalar_flt = ObsTable(df.iloc[:2].drop(columns=["filter"]), filter="r", band_val={"r": 4.2})
    np.testing.assert_array_equal(
        _read_obstable_floats(obs_scalar_flt, "band_val", [1, 0]), np.array([4.2, 4.2], dtype=np.float64)
    )

    # min_val / strict_min boundary enforcement.
    with pytest.raises(ValueError, match=">="):
        _read_obstable_floats(obs, "per_row", [0, 3], min_val=0.0, strict_min=False)
    with pytest.raises(ValueError, match="positive"):
        _read_obstable_floats(obs, "per_row", [0, 1], min_val=0.0, strict_min=True)
    with pytest.raises(ValueError, match="> 0.0"):
        _read_obstable_floats(obs, "band_val", [0], min_val=0.0, strict_min=True)

    # Bounds enforced even for scalar survey_values and missing column with default.
    for bad_idx in ([-1], [len(obs)], [0, len(obs)]):
        with pytest.raises(IndexError, match=r"obs_idx values must lie in \[0, 4\)\."):
            _read_obstable_floats(obs, "scalar_val", bad_idx)
        with pytest.raises(IndexError, match=r"obs_idx values must lie in \[0, 4\)\."):
            _read_obstable_floats(obs, "missing_col", bad_idx, default=0.0)

    # Missing column with/without default, and empty idx behavior.
    np.testing.assert_array_equal(
        _read_obstable_floats(obs, "missing_col", [0, 2], default=0.0), np.array([0.0, 0.0], dtype=np.float64)
    )
    with pytest.raises(KeyError, match="missing_col"):
        _read_obstable_floats(obs, "missing_col", [0])
    empty_idx = np.empty(0, dtype=np.int64)
    with pytest.raises(KeyError, match="missing_col"):
        _read_obstable_floats(obs, "missing_col", empty_idx)
    for col, kw in (("scalar_val", {}), ("band_val", {}), ("per_row", {}), ("missing_col", {"default": 1.0})):
        out = _read_obstable_floats(obs, col, empty_idx, **kw)  # type: ignore[arg-type]
        assert out.shape == (0,) and out.dtype == np.float64

    # Reject bool, NaN, inf, and pd.NA across Series, scalar, and mapping.
    bad_df = pd.DataFrame(
        {
            "ra": [10.0],
            "dec": [0.0],
            "time": [60000.0],
            "filter": ["r"],
            "c_bool": pd.Series([True], dtype=bool),
            "c_nan": pd.Series([float("nan")], dtype=np.float64),
            "c_inf": pd.Series([float("inf")], dtype=np.float64),
            "c_na": pd.Series([pd.NA], dtype=pd.Float64Dtype()),
        }
    )
    bad_obs = ObsTable(
        bad_df,
        s_bool=True,
        s_inf=float("inf"),
        s_na=pd.NA,
        m_bool={"r": False},
        m_inf={"r": float("-inf")},
    )
    for bad_col in (
        "c_bool",
        "c_nan",
        "c_inf",
        "c_na",
        "s_bool",
        "s_inf",
        "s_na",
        "m_bool",
        "m_inf",
    ):
        with pytest.raises((ValueError, TypeError)):
            _read_obstable_floats(bad_obs, bad_col, [0])


def test_read_obstable_floats_vectorized_mapping_categorical_and_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_read_obstable_floats vectorizes per-band lookup for categorical and object filter Series."""
    base = pd.DataFrame(
        {"ra": [10.0, 11.0, 12.0, 13.0], "dec": [0.0] * 4, "time": [60000.0 + i for i in range(4)]}
    )
    band_map = {"r": 1.5, "g": 2.5}  # Deliberately omits "i" (row 3) for selection-local check.

    def _forbid_scan(*args: object, **kwargs: object) -> None:
        pytest.fail("get_value_per_row must not be called")

    obs_cat = ObsTable(
        base.assign(filter=pd.Series(pd.Categorical(["r", "g", "r", "i"], categories=["u", "g", "r", "i"]))),
        band_val=band_map,
    )
    assert isinstance(obs_cat["filter"].dtype, pd.CategoricalDtype)
    obs_obj = ObsTable(base, band_val=band_map)
    obs_obj.add_column("filter", pd.Series(["r", "g", "r", "i"], dtype=object))
    assert obs_obj["filter"].dtype == object

    for obs in (obs_cat, obs_obj):
        monkeypatch.setattr(obs, "get_value_per_row", _forbid_scan)
        # Single-element fast path and multi-element vectorized LUT path ignore unselected "i".
        np.testing.assert_array_equal(_read_obstable_floats(obs, "band_val", [1]), np.array([2.5]))
        np.testing.assert_array_equal(
            _read_obstable_floats(obs, "band_val", [2, 1, 0, 2]), np.array([1.5, 2.5, 1.5, 1.5])
        )
        with pytest.raises(ValueError, match=r"missing filter 'i'"):
            _read_obstable_floats(obs, "band_val", [0, 3])

    # Missing filter value in categorical and object Series raises ValueError on multi-visit lookup.
    obs_cat_na = ObsTable(base.iloc[:2], band_val=band_map)
    obs_cat_na.add_column("filter", pd.Series(pd.Categorical(["r", None], categories=["r", "g"])))
    assert isinstance(obs_cat_na["filter"].dtype, pd.CategoricalDtype)
    obs_obj_na = ObsTable(base.iloc[:2], band_val=band_map)
    obs_obj_na.add_column("filter", pd.Series(["r", None], dtype=object))
    assert obs_obj_na["filter"].dtype == object
    for obs_na in (obs_cat_na, obs_obj_na):
        with pytest.raises(ValueError, match="missing value"):
            _read_obstable_floats(obs_na, "band_val", [0, 1])

    # Non-Series/non-str filter and unsupported column type raise TypeError (no fallback scan).
    class _BadTypeTable:
        def __len__(self) -> int:
            return 2

        def __contains__(self, key: str) -> bool:
            return key in {"filter", "band_val", "weird_col"}

        def __getitem__(self, key: str) -> object:
            return {"filter": 123, "band_val": band_map, "weird_col": [1.0, 2.0]}[key]

    bad_tbl = _BadTypeTable()
    with pytest.raises(TypeError, match="filter"):
        _read_obstable_floats(bad_tbl, "band_val", [0, 1])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="weird_col"):
        _read_obstable_floats(bad_tbl, "weird_col", [0, 1])  # type: ignore[arg-type]


def test_hash_validated_coords_equal_shape_fast_path_parity() -> None:
    """Equal-shape 0D-obs fast path in _hash_validated_coords matches broadcasted hashing."""
    sampler = KeyedSampler(2026, "lsst")
    obs_0d = np.asarray(7, dtype=np.int64)

    # 0D coords: compare against 1-element broadcasted path (else branch).
    c0_a, c0_b = np.asarray(-4, dtype=np.int64), np.asarray(19, dtype=np.int64)
    got_0d = sampler._hash_validated_coords("parity.0d", obs_0d, (c0_a, c0_b))
    ref_0d = sampler._hash_validated_coords(
        "parity.0d",
        np.array([7], dtype=np.int64),
        (np.array([-4], dtype=np.int64), np.array([19], dtype=np.int64)),
    )
    assert got_0d.shape == () and got_0d.dtype == np.uint64 and got_0d == ref_0d[0]

    # Empty 1D, 1D, 2D, and non-contiguous strided 1D/2D coords.
    strided_1d = np.arange(-20, 20, dtype=np.int64)[::2]
    strided_2d = np.arange(36, dtype=np.int64).reshape(6, 6)[::2, ::2]
    assert not strided_1d.flags.c_contiguous and not strided_2d.flags.c_contiguous
    cases: list[tuple[str, tuple[np.ndarray, ...]]] = [
        ("parity.empty", (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))),
        ("parity.1d", (np.arange(169, dtype=np.int64), np.arange(-84, 85, dtype=np.int64))),
        (
            "parity.2d",
            (
                np.arange(20, dtype=np.int64).reshape(4, 5),
                (np.arange(20, dtype=np.int64) - 10).reshape(4, 5),
            ),
        ),
        ("parity.strided1d", (strided_1d, strided_1d[::-1])),
        ("parity.strided2d", (strided_2d, strided_2d.T)),
    ]
    for name, coords in cases:
        got = sampler._hash_validated_coords(name, obs_0d, coords)
        ref = sampler._hash_validated_coords(name, np.full(coords[0].shape, 7, dtype=np.int64), coords)
        assert got.shape == coords[0].shape and got.dtype == np.uint64
        np.testing.assert_array_equal(got, ref)

    # 0D obs_idx with mismatched-shape coords falls back to np.broadcast_arrays cleanly.
    mixed_got = sampler.seeds("demo", 3, np.array([-4, 10]), 5)
    mixed_ref = sampler.seeds("demo", np.array([3, 3]), np.array([-4, 10]), np.array([5, 5]))
    np.testing.assert_array_equal(mixed_got, mixed_ref)
    a_col = np.arange(3, dtype=np.int64)[:, None]
    b_row = np.arange(4, dtype=np.int64)[None, :]
    grid_got = sampler.seeds("demo", 3, a_col, b_row)
    assert grid_got.shape == (3, 4)
    for i in range(3):
        for j in range(4):
            assert grid_got[i, j] == sampler.seeds("demo", 3, i, j)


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
    assert _STENCIL_DI.shape == (169,) and _STENCIL_DJ.shape == (169,)

    gx = _STENCIL_DI.astype(np.float64) * LATTICE_SPACING_SIGMA
    gy = _STENCIL_DJ.astype(np.float64) * LATTICE_SPACING_SIGMA
    pts = np.linspace(-0.5 * LATTICE_SPACING_SIGMA, 0.5 * LATTICE_SPACING_SIGMA, 51)
    xx, yy = np.meshgrid(pts, pts, indexing="ij")
    dx = xx.ravel()[:, None] - gx[None, :]
    dy = yy.ravel()[:, None] - gy[None, :]

    w, wx, wy, wxx, wyy, wxy = _taper_weights_and_derivatives(dx, dy)
    inv_z2 = 1.0 / (_NOISE_FIELD_NORM * _NOISE_FIELD_NORM)
    assert float(np.max(np.abs(np.sum(w * w, axis=-1) * inv_z2 - 1.0))) < 1e-7
    assert float(np.max(np.abs(np.sum(wx * wx, axis=-1) * inv_z2 - 0.5) / 0.5)) < 1e-5
    assert float(np.max(np.abs(np.sum(wy * wy, axis=-1) * inv_z2 - 0.5) / 0.5)) < 1e-5
    assert float(np.max(np.abs(np.sum(wxx * wxx, axis=-1) * inv_z2 - 0.75) / 0.75)) < 3e-5
    assert float(np.max(np.abs(np.sum(wyy * wyy, axis=-1) * inv_z2 - 0.75) / 0.75)) < 3e-5
    assert float(np.max(np.abs(np.sum(wxy * wxy, axis=-1) * inv_z2 - 0.25) / 0.25)) < 1e-5


def test_lattice_analytical_correlation_oracle() -> None:
    """Exact 0.75*sigma lattice spatial correlation meets two-tier oracle vs exp(-d^2/4)."""
    ii, jj = np.meshgrid(np.arange(-18, 19), np.arange(-18, 19), indexing="ij")
    gx = ii.ravel().astype(np.float64) * LATTICE_SPACING_SIGMA
    gy = jj.ravel().astype(np.float64) * LATTICE_SPACING_SIGMA
    inv_z2 = 1.0 / (_NOISE_FIELD_NORM * _NOISE_FIELD_NORM)

    x0, y0 = 0.13, -0.21
    w0 = _taper_weights(x0 - gx, y0 - gy)
    var0 = float(np.sum(w0 * w0)) * inv_z2

    max_err_near, max_err_global = 0.0, 0.0
    for d in np.linspace(0.0, 6.0, 61):
        ideal = math.exp(-0.25 * float(d) * float(d))
        for ang in (0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0):
            w1 = _taper_weights(x0 + float(d) * math.cos(ang) - gx, y0 + float(d) * math.sin(ang) - gy)
            var1 = float(np.sum(w1 * w1)) * inv_z2
            err = abs((float(np.sum(w0 * w1)) * inv_z2) / math.sqrt(var0 * var1) - ideal)
            max_err_global = max(max_err_global, err)
            if d <= 2.0:
                max_err_near = max(max_err_near, err)

    assert max_err_near < 2e-6 and max_err_global < 3e-5


def test_noise_field_lossless_stencil_vs_bruteforce(simple_obstable: ObsTable) -> None:
    """169-offset stencil drops only identically zero weights and matches [-10, 10]^2."""
    kept = set(zip(_STENCIL_DI.tolist(), _STENCIL_DJ.tolist(), strict=True))
    dropped = [(di, dj) for di in range(-10, 11) for dj in range(-10, 11) if (di, dj) not in kept]
    dropped_di = np.array([d[0] for d in dropped], dtype=np.float64)
    dropped_dj = np.array([d[1] for d in dropped], dtype=np.float64)

    pts = np.linspace(-0.5 * LATTICE_SPACING_SIGMA, 0.5 * LATTICE_SPACING_SIGMA, 15)
    xx, yy = np.meshgrid(pts, pts, indexing="ij")
    w_drop = _taper_weights(
        xx.ravel()[:, None] - dropped_di[None, :] * LATTICE_SPACING_SIGMA,
        yy.ravel()[:, None] - dropped_dj[None, :] * LATTICE_SPACING_SIGMA,
    )
    assert np.all(w_drop == 0.0)

    sampler = KeyedSampler(17, "lsst", obstable=simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0]))[0])
    rng = np.random.default_rng(123)
    x_q, y_q = rng.uniform(-50.0, 50.0, size=20), rng.uniform(-50.0, 50.0, size=20)
    got = sampler.noise_field_tangent(x_q, y_q, 0)

    bf_di, bf_dj = np.meshgrid(np.arange(-10, 11), np.arange(-10, 11), indexing="ij")
    bf_di_flat, bf_dj_flat = bf_di.ravel().astype(np.int64), bf_dj.ravel().astype(np.int64)
    ref = np.empty_like(got)
    for k in range(len(x_q)):
        xt, yt = x_q[k] / sigma0, y_q[k] / sigma0
        ii = int(math.floor(xt / LATTICE_SPACING_SIGMA + 0.5)) + bf_di_flat
        jj = int(math.floor(yt / LATTICE_SPACING_SIGMA + 0.5)) + bf_dj_flat
        w = _taper_weights(xt - ii * LATTICE_SPACING_SIGMA, yt - jj * LATTICE_SPACING_SIGMA)
        z = sampler._normal(NOISE_FIELD_DRAW_NAME, 0, ii, jj)
        ref[k] = float(np.sum(w * z)) / _NOISE_FIELD_NORM

    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-14)


def test_noise_field_derivatives_finite_difference_and_c2_knots(simple_obstable: ObsTable) -> None:
    """Analytic gradient/Hessian match central finite differences and stay C2 across 4s and 5s."""
    sampler = KeyedSampler(55, "lsst", obstable=simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0]))[0])

    x_pts = np.array([0.11, -1.73, 2400.37, -3100.82], dtype=np.float64)
    y_pts = np.array([-0.29, 0.84, -1850.19, 2750.61], dtype=np.float64)
    sample = sampler.noise_field_tangent_derivatives(x_pts, y_pts, 0)

    h = 1e-5 * sigma0
    x_hi, x_lo, y_hi, y_lo = x_pts + h, x_pts - h, y_pts + h, y_pts - h
    dx_fd = (sampler.noise_field_tangent(x_hi, y_pts, 0) - sampler.noise_field_tangent(x_lo, y_pts, 0)) / (
        x_hi - x_lo
    )
    dy_fd = (sampler.noise_field_tangent(x_pts, y_hi, 0) - sampler.noise_field_tangent(x_pts, y_lo, 0)) / (
        y_hi - y_lo
    )
    np.testing.assert_allclose(sample.dx, dx_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(sample.dy, dy_fd, rtol=1e-6, atol=1e-8)

    sp_x = sampler.noise_field_tangent_derivatives(x_hi, y_pts, 0)
    sm_x = sampler.noise_field_tangent_derivatives(x_lo, y_pts, 0)
    sp_y = sampler.noise_field_tangent_derivatives(x_pts, y_hi, 0)
    sm_y = sampler.noise_field_tangent_derivatives(x_pts, y_lo, 0)
    np.testing.assert_allclose(sample.dxx, (sp_x.dx - sm_x.dx) / (x_hi - x_lo), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(sample.dyy, (sp_y.dy - sm_y.dy) / (y_hi - y_lo), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(sample.dxy, (sp_x.dy - sm_x.dy) / (x_hi - x_lo), rtol=1e-6, atol=1e-8)

    eps = 1e-6 * sigma0
    for r_knot in (TAPER_INNER_SIGMA * sigma0, TAPER_OUTER_SIGMA * sigma0):
        s_lo = sampler.noise_field_tangent_derivatives(r_knot - eps, 0.0, 0)
        s_hi = sampler.noise_field_tangent_derivatives(r_knot + eps, 0.0, 0)
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            assert abs(float(getattr(s_hi, field_name)) - float(getattr(s_lo, field_name))) < 1e-4

    du = 1e-7
    for u_knot in (TAPER_INNER_SIGMA, TAPER_OUTER_SIGMA):
        g_knot = math.exp(-0.5 * u_knot * u_knot)
        lo = _taper_weights_and_derivatives(np.array([u_knot - du]), np.array([0.0]))
        hi = _taper_weights_and_derivatives(np.array([u_knot + du]), np.array([0.0]))
        for comp_lo, comp_hi in zip(lo, hi, strict=True):
            assert abs(float(comp_hi[0]) - float(comp_lo[0])) / g_knot < 1e-4


def test_noise_field_empirical_monte_carlo_oracle() -> None:
    """Empirical variance, correlations, and derivative variances match continuous limits."""
    n_visits, sigma_target = 4_000, 0.35
    obstable = ObsTable(
        pd.DataFrame(
            {
                "ra": np.full(n_visits, 180.0),
                "dec": np.full(n_visits, 0.0),
                "time": 60000.0 + np.arange(n_visits, dtype=np.float64),
                "seeing": np.full(n_visits, sigma_target / FWHM_TO_SIGMA),
            }
        )
    )
    sampler = KeyedSampler(2026, "mc_survey", obstable=obstable)
    obs = np.arange(n_visits, dtype=np.int64)
    x0, y0 = np.full(n_visits, 0.17), np.full(n_visits, -0.23)
    s0 = sampler.noise_field_tangent_derivatives(x0, y0, obs)

    assert abs(float(np.var(s0.value)) - 1.0) < 0.06
    for got_var, exp_var in (
        (float(np.var(s0.dx)), 1.0 / (2.0 * sigma_target**2)),
        (float(np.var(s0.dxx)), 3.0 / (4.0 * sigma_target**4)),
        (float(np.var(s0.dxy)), 1.0 / (4.0 * sigma_target**4)),
    ):
        assert abs(got_var - exp_var) / exp_var < 0.10

    for d_sigma in (0.5, 1.0, 2.0):
        n1 = sampler.noise_field_tangent(x0 + d_sigma * sigma_target, y0, obs)
        assert abs(float(np.corrcoef(s0.value, n1)[0, 1]) - math.exp(-0.25 * d_sigma * d_sigma)) < 0.04


def test_noise_field_shapes_scalar_fast_path_and_chunk_bit_identity(simple_obstable: ObsTable) -> None:
    """Noise field preserves 0D/2D/empty/multi-visit shapes and scalar-vs-array/chunk bit-identity."""
    no_obs = KeyedSampler(42, "lsst")
    for fn, args in ((no_obs.noise_field, (180.0, 0.0, 0)), (no_obs.noise_field_tangent, (0.0, 0.0, 0))):
        with pytest.raises(ValueError, match="ObsTable"):
            fn(*args)

    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)

    # 0D scalar fast path vs 1-element array bit-identity (both float and numpy scalars)
    v0 = sampler.noise_field_tangent(0.15, -0.25, 0)
    s0 = sampler.noise_field_tangent_derivatives(0.15, -0.25, 0)
    s0_arr = sampler.noise_field_tangent_derivatives(np.array([0.15]), np.array([-0.25]), np.array([0]))
    assert isinstance(v0, np.ndarray) and v0.shape == () and s0.value == v0
    for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
        arr_scalar = getattr(s0, field_name)
        assert isinstance(arr_scalar, np.ndarray) and arr_scalar.shape == ()
        assert arr_scalar == getattr(s0_arr, field_name)[0]
    nf0 = sampler.noise_field(180.0, 0.0, 0)
    nfd0 = sampler.noise_field_derivatives(180.0, 0.0, 0)
    assert isinstance(nf0, np.ndarray) and nf0.shape == ()
    for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
        arr_sky = getattr(nfd0, field_name)
        assert isinstance(arr_sky, np.ndarray) and arr_sky.shape == ()

    # 2D grid + scalar obs_idx & empty array
    gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, 10), np.linspace(-2.0, 2.0, 12), indexing="ij")
    s_grid = sampler.noise_field_tangent_derivatives(gx, gy, 2)
    assert s_grid.value.shape == (10, 12) and s_grid.dxx.shape == (10, 12)
    assert s_grid.value[3, 4] == sampler.noise_field_tangent(gx[3, 4], gy[3, 4], 2)

    empty_f, empty_i = np.array([]), np.array([], dtype=np.int64)
    v_empty = sampler.noise_field_tangent(empty_f, empty_f, empty_i)
    assert v_empty.shape == (0,) and v_empty.dtype == np.float64
    s_empty = sampler.noise_field_tangent_derivatives(empty_f, empty_f, empty_i)
    for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
        arr_empty = getattr(s_empty, field_name)
        assert arr_empty.shape == (0,) and arr_empty.dtype == np.float64

    # Mixed obs_idx with varying seeing sigma_k: scalar fast path matches vectorized batch bit-for-bit
    obs_mix = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    x_mix = np.array([0.1, -0.5, 1.2, -0.3, 0.7])
    y_mix = np.array([-0.2, 0.4, -0.8, 0.6, -0.1])
    s_mix = sampler.noise_field_tangent_derivatives(x_mix, y_mix, obs_mix)
    for k in range(5):
        sk_py = sampler.noise_field_tangent_derivatives(float(x_mix[k]), float(y_mix[k]), int(obs_mix[k]))
        sk_np = sampler.noise_field_tangent_derivatives(x_mix[k], y_mix[k], obs_mix[k])
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            assert getattr(s_mix, field_name)[k] == getattr(sk_py, field_name) == getattr(sk_np, field_name)

    # 5,000 shuffled query points crossing chunk boundary match single-point and permuted batch bit-for-bit
    rng = np.random.default_rng(999)
    n_pts = 5_000
    x_big, y_big = rng.uniform(-100.0, 100.0, size=n_pts), rng.uniform(-100.0, 100.0, size=n_pts)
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
        s_one_arr = sampler.noise_field_tangent_derivatives(
            np.array([x_big[idx_check]]), np.array([y_big[idx_check]]), np.array([obs_big[idx_check]])
        )
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            val_big = getattr(s_big, field_name)[idx_check]
            assert val_big == getattr(s_one, field_name) == getattr(s_one_arr, field_name)[0]

    # Sky wrapper parity + 2D sky grid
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
        assert nf_val[k] == v_k and ci_mix[k] == ci_k and cj_mix[k] == cj_k
        for field_name in ("value", "dx", "dy", "dxx", "dyy", "dxy"):
            assert getattr(nf_der, field_name)[k] == getattr(d_k, field_name)

    gra, gdec = np.meshgrid(np.linspace(179.99, 180.01, 4), np.linspace(-0.01, 0.01, 5), indexing="ij")
    assert sampler.noise_field(gra, gdec, 0).shape == (4, 5)
    assert sampler.noise_field_derivatives(gra, gdec, 0).dxy.shape == (4, 5)


def test_lattice_coordinate_overflow_raises(simple_obstable: ObsTable) -> None:
    """Extreme tangent offsets that would overflow int64 lattice indices raise ValueError cleanly."""
    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    with pytest.raises(ValueError, match="Lattice coordinates"):
        sampler.noise_field_tangent(1e19, 0.0, 0)
    with pytest.raises(ValueError, match="Lattice coordinates"):
        sampler.noise_field_tangent_derivatives(0.0, -1e19, 0)
    with pytest.raises(OverflowError):
        sampler.noise_field_tangent_derivatives(0.0, 0.0, 1 << 63)


def test_noise_field_derivatives_peak_memory_below_50mb(simple_obstable: ObsTable) -> None:
    """Chunked derivative evaluation keeps temporary working memory strictly below 50 MB."""
    sampler = KeyedSampler(42, "lsst", obstable=simple_obstable)
    rng = np.random.default_rng(77)
    x, y = rng.uniform(-50.0, 50.0, size=8_192), rng.uniform(-50.0, 50.0, size=8_192)

    tracemalloc.start()
    try:
        _ = sampler.noise_field_tangent_derivatives(x, y, 0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 50 * 1024 * 1024, f"Peak memory {peak_bytes / (1024**2):.1f} MB exceeded 50 MB"


def test_resolve_tabular_draw_keys(simple_obstable: ObsTable) -> None:
    """_resolve_tabular_draw_keys derives canonical keys and validates obstable, psf_sigma, and coords."""
    sampler = KeyedSampler(17, "meas_test", obstable=simple_obstable)
    sigma_v = float(compute_psf_sigma(simple_obstable, np.array([0], dtype=np.int64))[0])
    tx = np.array([-2.1 * sigma_v, -2.05 * sigma_v, 1.4 * sigma_v], dtype=np.float64)
    ty = np.array([-1.1 * sigma_v, -1.08 * sigma_v, 0.9 * sigma_v], dtype=np.float64)
    ra_k, dec_k = sampler.tangent_to_sky(tx, ty, 0)
    keyless_df = pd.DataFrame({"ra": ra_k, "dec": dec_k})

    ci, cj, sl, derived = _resolve_tabular_draw_keys(
        keyless_df, sampler=sampler, obs_idx=0, psf_sigma=sigma_v
    )
    ci_ref, cj_ref = sampler.sky_to_cell(ra_k, dec_k, 0)
    sl_ref = assign_draw_slots(ci_ref, cj_ref, *sampler.sky_to_tangent(ra_k, dec_k, 0))
    assert derived is True and int(np.max(sl)) >= 1
    assert np.array_equal(ci, ci_ref) and np.array_equal(cj, cj_ref) and np.array_equal(sl, sl_ref)

    with pytest.raises(ValueError, match="missing"):
        _resolve_tabular_draw_keys(
            keyless_df, sampler=sampler, obs_idx=0, psf_sigma=sigma_v, allow_derive=False
        )
    with pytest.raises(CompatibilityError, match="obstable"):
        _resolve_tabular_draw_keys(
            keyless_df, sampler=KeyedSampler(17, "meas_test"), obs_idx=0, psf_sigma=sigma_v
        )
    with pytest.raises(CompatibilityError, match="psf_sigma"):
        _resolve_tabular_draw_keys(keyless_df, sampler=sampler, obs_idx=0, psf_sigma=None)
    for bad_df, err_pat in (
        (pd.DataFrame({"ra": [180.0]}), "ra"),
        (pd.DataFrame({"ra": [float("nan")], "dec": [0.0]}), "finite"),
        (pd.DataFrame({"ra": [180.0], "dec": [95.0]}), "90"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            _resolve_tabular_draw_keys(bad_df, sampler=sampler, obs_idx=0, psf_sigma=sigma_v)


def _make_20_visit_obstable_with_bad_tail() -> ObsTable:
    """Build a 20-visit ObsTable with valid visits 0..9 and invalid dec/seeing on visits 10..19."""
    ra = np.linspace(180.0, 181.9, 20, dtype=np.float64)
    dec = np.concatenate([np.linspace(-2.0, 2.5, 10, dtype=np.float64), np.zeros(10, dtype=np.float64)])
    seeing = np.concatenate(
        [np.linspace(0.65, 1.1, 10, dtype=np.float64), np.full(10, -1.0, dtype=np.float64)]
    )
    table = pd.DataFrame(
        {
            "ra": ra,
            "dec": dec,
            "time": 60000.0 + np.arange(20, dtype=np.float64),
            "filter": ["r" if i % 2 == 0 else "g" for i in range(20)],
            "seeing": seeing,
        }
    )
    obstable = ObsTable(table, pixel_scale=0.2, survey_name="compact_cache_test")
    obstable._table.loc[10:, "dec"] = 999.0
    return obstable


def test_keyed_sampler_compact_cache_parity_and_untouched_rows() -> None:
    """Compact multi-visit cache matches single-visit calls, caches only queried rows, and skips bad tail."""
    obstable = _make_20_visit_obstable_with_bad_tail()
    sampler = KeyedSampler(123, "lsst", obstable=obstable)

    assert sampler._pointing_obs_idx is None
    assert sampler._pointing_ra0 is None
    assert sampler._pointing_dec0 is None
    assert sampler._sigma_obs_idx is None
    assert sampler._sigma_vals is None

    q1 = np.array([0, 3, 5, 3], dtype=np.int64)
    ra1 = np.array([180.01, 180.31, 180.51, 180.29], dtype=np.float64)
    dec1 = np.array([-1.99, -0.49, 0.51, -0.51], dtype=np.float64)

    q2 = np.array([2, 5, 7], dtype=np.int64)
    ra2 = np.array([180.21, 180.52, 180.71], dtype=np.float64)
    dec2 = np.array([-0.99, 0.52, 1.51], dtype=np.float64)

    q3_hit = np.array([7, 0, 2, 5], dtype=np.int64)
    ra3 = np.array([180.72, 180.02, 180.22, 180.53], dtype=np.float64)
    dec3 = np.array([1.52, -1.98, -0.98, 0.53], dtype=np.float64)

    for q_obs, q_ra, q_dec in ((q1, ra1, dec1), (q2, ra2, dec2), (q3_hit, ra3, dec3)):
        x_got, y_got = sampler.sky_to_tangent(q_ra, q_dec, q_obs)
        ra_rt, dec_rt = sampler.tangent_to_sky(x_got, y_got, q_obs)
        nf_got = sampler.noise_field_tangent(x_got, y_got, q_obs)

        fresh = KeyedSampler(123, "lsst", obstable=obstable)
        for k in range(q_obs.size):
            oi = int(q_obs[k])
            xk, yk = fresh.sky_to_tangent(float(q_ra[k]), float(q_dec[k]), oi)
            rak, deck = fresh.tangent_to_sky(float(x_got[k]), float(y_got[k]), oi)
            nfk = fresh.noise_field_tangent(float(x_got[k]), float(y_got[k]), oi)
            assert x_got[k] == xk and y_got[k] == yk
            assert ra_rt[k] == rak and dec_rt[k] == deck
            assert nf_got[k] == nfk

    expected_cached = np.array([0, 2, 3, 5, 7], dtype=np.int64)
    assert sampler._pointing_obs_idx is not None
    assert sampler._pointing_ra0 is not None
    assert sampler._pointing_dec0 is not None
    assert sampler._sigma_obs_idx is not None
    assert sampler._sigma_vals is not None
    np.testing.assert_array_equal(sampler._pointing_obs_idx, expected_cached)
    np.testing.assert_array_equal(sampler._sigma_obs_idx, expected_cached)
    assert sampler._pointing_ra0.shape == (5,)
    assert sampler._pointing_dec0.shape == (5,)
    assert sampler._sigma_vals.shape == (5,)

    # Invalid visits in tail raise without poisoning existing compact caches.
    with pytest.raises(ValueError, match="dec"):
        sampler.sky_to_tangent([180.0, 181.2], [-2.0, 0.0], [0, 12])
    with pytest.raises(ValueError, match="positive"):
        sampler.noise_field_tangent([0.0, 0.0], [0.0, 0.0], [0, 15])
    np.testing.assert_array_equal(sampler._pointing_obs_idx, expected_cached)
    np.testing.assert_array_equal(sampler._sigma_obs_idx, expected_cached)


def test_keyed_sampler_compact_cache_pickle_roundtrip() -> None:
    """Pickling excludes compact multi-visit cache arrays and preserves bit-identical queries."""
    obstable = _make_20_visit_obstable_with_bad_tail()
    sampler = KeyedSampler(77, "lsst", obstable=obstable)

    obs = np.array([1, 4, 6], dtype=np.int64)
    ra = np.array([180.11, 180.41, 180.61], dtype=np.float64)
    dec = np.array([-1.49, 0.01, 1.01], dtype=np.float64)
    x_exp, y_exp = sampler.sky_to_tangent(ra, dec, obs)
    nf_exp = sampler.noise_field_tangent(x_exp, y_exp, obs)

    assert sampler._pointing_obs_idx is not None and sampler._sigma_obs_idx is not None
    state = sampler.__getstate__()
    for attr in ("_pointing_obs_idx", "_pointing_ra0", "_pointing_dec0", "_sigma_obs_idx", "_sigma_vals"):
        assert attr not in state

    restored = pickle.loads(pickle.dumps(sampler))
    for attr in ("_pointing_obs_idx", "_pointing_ra0", "_pointing_dec0", "_sigma_obs_idx", "_sigma_vals"):
        assert getattr(restored, attr) is None

    x_got, y_got = restored.sky_to_tangent(ra, dec, obs)
    nf_got = restored.noise_field_tangent(x_got, y_got, obs)
    np.testing.assert_array_equal(x_got, x_exp)
    np.testing.assert_array_equal(y_got, y_exp)
    np.testing.assert_array_equal(nf_got, nf_exp)


def test_keyed_sampler_compact_cache_bounds_error() -> None:
    """Out-of-range multi-visit obs_idx raises ValueError cleanly without corrupting compact caches."""
    obstable = _make_20_visit_obstable_with_bad_tail()
    sampler = KeyedSampler(77, "lsst", obstable=obstable)

    # Warm valid visits first.
    _ = sampler.sky_to_tangent([180.0, 180.1], [-2.0, -1.5], [0, 1])
    _ = sampler.noise_field_tangent([0.0, 0.0], [0.0, 0.0], [0, 1])

    for bad_obs in ([-1, 0], [0, 20]):
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 20\)\."):
            sampler.sky_to_tangent([180.0, 180.0], [0.0, 0.0], bad_obs)
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 20\)\."):
            sampler.tangent_to_sky([0.0, 0.0], [0.0, 0.0], bad_obs)
        with pytest.raises(ValueError, match=r"obs_idx values must lie in \[0, 20\)\."):
            sampler.noise_field_tangent([0.0, 0.0], [0.0, 0.0], bad_obs)

    assert sampler._pointing_obs_idx is not None and sampler._sigma_obs_idx is not None
    np.testing.assert_array_equal(sampler._pointing_obs_idx, np.array([0, 1], dtype=np.int64))
    np.testing.assert_array_equal(sampler._sigma_obs_idx, np.array([0, 1], dtype=np.int64))
