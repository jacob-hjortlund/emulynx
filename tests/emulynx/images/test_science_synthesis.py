"""Unit tests for shared scene point-source indexing and oversampled science synthesis."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx import GaussianPSFModel
from emulynx.images import (
    SCIENCE_NOISE_STREAM,
    ImagePlane,
    SceneGrid,
    StaticLightPlane,
    draw_visit_pixel_noise,
    visit_background_variance,
)
from emulynx.images._scene_index import index_scene_point_sources
from emulynx.images._science import (
    _point_sources_to_rfft,
    build_science_image,
    synthesize_science_noiseless,
)
from emulynx.images.templates import _native_grid_layout
from emulynx.sampler import KeyedSampler, sky_to_tangent, tangent_to_sky

from .conftest import DipolePSFModel, FakeStaticLightPlane, _make_seeing_obstable


def _make_obs_frame(rows: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """Build an observations DataFrame from ``(obs_idx, ra, dec, flux_perfect)`` tuples."""
    if not rows:
        return pd.DataFrame(
            {
                "obs_idx": pd.Series(dtype=np.int64),
                "ra": pd.Series(dtype=np.float64),
                "dec": pd.Series(dtype=np.float64),
                "flux_perfect": pd.Series(dtype=np.float64),
            }
        )
    obs_idx, ra, dec, flux = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "obs_idx": np.array(obs_idx, dtype=np.int64),
            "ra": np.array(ra, dtype=np.float64),
            "dec": np.array(dec, dtype=np.float64),
            "flux_perfect": np.array(flux, dtype=np.float64),
        }
    )


def test_index_scene_point_sources_filters_positive_and_groups_stably(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Filters strictly to flux_perfect > 0.0 and groups unsorted multi-component rows stably."""
    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    ra_a, dec_a = tangent_to_sky(0.35, -0.25, grid.ra0, grid.dec0)
    ra_b, dec_b = tangent_to_sky(-0.60, 0.40, grid.ra0, grid.dec0)
    ra_c, dec_c = tangent_to_sky(0.15, 0.85, grid.ra0, grid.dec0)
    observations = _make_obs_frame(
        [
            (7, float(ra_a), float(dec_a), 120.0),
            (3, float(ra_b), float(dec_b), 0.0),
            (3, float(ra_c), float(dec_c), -15.0),
            (3, float(ra_a), float(dec_a), float("nan")),
            (2, float(ra_b), float(dec_b), 45.0),
            (7, float(ra_c), float(dec_c), 300.0),
            (2, float(ra_c), float(dec_c), 80.0),
            (7, float(ra_b), float(dec_b), 0.0),
            (7, float(ra_b), float(dec_b), 10.0),
        ]
    )

    indexed = index_scene_point_sources(observations, grid)
    assert list(indexed.keys()) == [2, 7]

    expected_by_obs = {
        2: ([float(ra_b), float(ra_c)], [float(dec_b), float(dec_c)], [45.0, 80.0]),
        7: (
            [float(ra_a), float(ra_c), float(ra_b)],
            [float(dec_a), float(dec_c), float(dec_b)],
            [120.0, 300.0, 10.0],
        ),
    }
    for obs_idx, (ras, decs, fluxes) in expected_by_obs.items():
        i_ov, j_ov, flux_arr = indexed[obs_idx]
        for arr in (i_ov, j_ov, flux_arr):
            assert arr.dtype == np.float64
            assert arr.flags.c_contiguous
            assert not arr.flags.writeable
        exp_i, exp_j = grid.sky_to_pixel(ras, decs)
        np.testing.assert_allclose(i_ov, exp_i, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(j_ov, exp_j, rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(flux_arr, fluxes)


def test_index_scene_point_sources_default_oversampled_and_native_covering(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Default mode matches oversampled SceneGrid coords; explicit native mode filters by covering."""
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=64,
        ny=64,
        origin_i=-31,
        origin_j=-30,
        pad_native_px=0,
    )
    layout = _native_grid_layout(grid)
    _, _, origin_i_nat, origin_j_nat, _, _ = layout

    ra_1, dec_1 = tangent_to_sky(0.7, -0.5, grid.ra0, grid.dec0)
    ra_2, dec_2 = tangent_to_sky(-0.9, 1.1, grid.ra0, grid.dec0)
    observations = _make_obs_frame(
        [
            (5, float(ra_1), float(dec_1), 500.0),
            (1, float(ra_2), float(dec_2), 250.0),
            (9, float(ra_1), float(dec_1), 999.0),
        ]
    )

    ov_indexed = index_scene_point_sources(observations, grid)
    assert list(ov_indexed.keys()) == [1, 5, 9]
    exp_i1_ov, exp_j1_ov = grid.sky_to_pixel(float(ra_1), float(dec_1))
    np.testing.assert_allclose(ov_indexed[5][0], [float(exp_i1_ov)], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ov_indexed[5][1], [float(exp_j1_ov)], rtol=0.0, atol=1e-12)

    covering = np.array([5, 1], dtype=np.int64)
    nat_indexed = index_scene_point_sources(
        observations,
        grid,
        pixel_scale=grid.native_pixel_scale,
        origin_i=origin_i_nat,
        origin_j=origin_j_nat,
        covering=covering,
    )
    assert list(nat_indexed.keys()) == [1, 5]
    for obs_idx, ra, dec, flux in (
        (1, float(ra_2), float(dec_2), 250.0),
        (5, float(ra_1), float(dec_1), 500.0),
    ):
        x_e, y_n = sky_to_tangent(ra, dec, grid.ra0, grid.dec0)
        exp_i = float(x_e) / grid.native_pixel_scale - origin_i_nat
        exp_j = float(y_n) / grid.native_pixel_scale - origin_j_nat
        i_nat, j_nat, flux_nat = nat_indexed[obs_idx]
        np.testing.assert_allclose(i_nat, [exp_i], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(j_nat, [exp_j], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(flux_nat, [flux])

    assert (
        index_scene_point_sources(
            observations,
            grid,
            pixel_scale=grid.native_pixel_scale,
            origin_i=origin_i_nat,
            origin_j=origin_j_nat,
            covering=np.array([42], dtype=np.int64),
        )
        == {}
    )
    assert index_scene_point_sources(observations, grid, covering=np.empty(0, dtype=np.int64)) == {}


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [(0, 180.0, 0.0, 0.0), (1, 180.0, 0.0, -5.0)],
    ],
    ids=["empty", "non_positive_fluxes"],
)
def test_index_scene_point_sources_empty_and_non_positive(
    make_scene_grid: Callable[..., SceneGrid],
    rows: list[tuple[int, float, float, float]],
) -> None:
    """Empty observations or non-positive fluxes return an empty dictionary."""
    grid = make_scene_grid(32, 32, oversampling=2, native_pixel_scale=0.2)
    assert index_scene_point_sources(_make_obs_frame(rows), grid) == {}


def _visit_scene_tangent_coords(
    *,
    ny: int,
    nx: int,
    ra0: float,
    dec0: float,
    rotation: float,
    pixel_scale: float,
    origin_i: int,
    origin_j: int,
) -> tuple[ImagePlane, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a reference visit ImagePlane and its ``(ii, jj, x_e_scene, y_n_scene)`` grids."""
    plane = ImagePlane(
        data=np.zeros((ny, nx), dtype=np.float64),
        variance=None,
        ra0=ra0,
        dec0=dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=origin_i,
        origin_j=origin_j,
    )
    ii, jj = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64), indexing="xy")
    x_e_scene, y_n_scene = plane.pixel_to_plane(ii, jj)
    return plane, ii, jj, x_e_scene, y_n_scene


def _make_science_noise_obstable(
    n_visits: int,
    *,
    seeing: float = 0.9,
    pixel_scale: float = 0.2,
    rotation: float = 0.0,
    zp: float = 2.0,
    sky_bg_e: float = 500.0,
    read_noise: float = 5.0,
    dark_current: float = 0.02,
    exptime: float = 30.0,
    nexposure: int = 2,
) -> ObsTable:
    """Build a uniform multi-visit ObsTable with full pixel-variance and PSF metadata."""
    df = pd.DataFrame(
        {
            "ra": np.full(n_visits, 180.0, dtype=np.float64),
            "dec": np.full(n_visits, 0.0, dtype=np.float64),
            "time": 60000.0 + np.arange(n_visits, dtype=np.float64),
            "filter": ["r"] * n_visits,
        }
    )
    return ObsTable(
        df,
        pixel_scale=pixel_scale,
        seeing=seeing,
        psf_footprint=GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2,
        rotation=rotation,
        zp=zp,
        sky_bg_e=sky_bg_e,
        read_noise=read_noise,
        dark_current=dark_current,
        exptime=exptime,
        nexposure=nexposure,
        zp_err_mag=0.0,
        survey_name="science_test_survey",
    )


@pytest.mark.parametrize("frac_pos", [(0.0, 0.0), (0.25, 0.5), (0.37, -0.61)])
@pytest.mark.parametrize("rotation", [0.0, 37.0, 90.0])
def test_synthesize_science_point_source_flux_and_centroid(
    make_scene_grid: Callable[..., SceneGrid],
    frac_pos: tuple[float, float],
    rotation: float,
) -> None:
    """Single point source conserves flux (<1e-4) and recovers x_true + err_sci centroid (<1e-3 px)."""
    pixel_scale = 0.2
    flux_true = 1000.0
    err_sci = (0.08, -0.05)
    grid = make_scene_grid(160, 160, oversampling=2, native_pixel_scale=pixel_scale)
    obstable = _make_seeing_obstable(seeing=0.9, pixel_scale=pixel_scale, rotation_deg=rotation)
    psf = GaussianPSFModel(obstable)

    plane, ii, jj, x_e_scene, y_n_scene = _visit_scene_tangent_coords(
        ny=45,
        nx=45,
        ra0=grid.ra0,
        dec0=grid.dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=-22,
        origin_j=-22,
    )

    x_true = frac_pos[0] * pixel_scale
    y_true = frac_pos[1] * pixel_scale
    i_src_ov = x_true / grid.pixel_scale - grid.origin_i
    j_src_ov = y_true / grid.pixel_scale - grid.origin_j
    visit_sources = (
        np.array([i_src_ov], dtype=np.float64),
        np.array([j_src_ov], dtype=np.float64),
        np.array([flux_true], dtype=np.float64),
    )

    img = synthesize_science_noiseless(grid, None, psf, 0, "r", visit_sources, x_e_scene, y_n_scene, err_sci)
    assert img.dtype == np.float64
    assert img.shape == (45, 45)

    total_flux = float(np.sum(img))
    assert abs(total_flux - flux_true) / flux_true < 1e-4

    i_cent = float(np.sum(img * ii) / total_flux)
    j_cent = float(np.sum(img * jj) / total_flux)
    i_exp, j_exp = plane.plane_to_pixel(x_true + err_sci[0], y_true + err_sci[1])
    assert abs(i_cent - float(i_exp)) < 1e-3
    assert abs(j_cent - float(j_exp)) < 1e-3


def test_synthesize_science_blend_superposition_non_mutation_and_empty(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Blended K=3 + static light obeys exact superposition, preserves read-only FFT, wings, and empty."""
    pixel_scale = 0.2
    rotation = 37.0
    err_sci = (0.06, -0.04)
    grid = make_scene_grid(160, 160, oversampling=2, native_pixel_scale=pixel_scale)
    obstable = _make_seeing_obstable(seeing=0.9, pixel_scale=pixel_scale, rotation_deg=rotation)
    psf = GaussianPSFModel(obstable)

    _, _, _, x_e_scene, y_n_scene = _visit_scene_tangent_coords(
        ny=45,
        nx=45,
        ra0=grid.ra0,
        dec0=grid.dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=-22,
        origin_j=-22,
    )

    # Empty fast path returns exact zeros matching x_e_scene shape.
    empty = synthesize_science_noiseless(grid, None, psf, 0, "r", None, x_e_scene, y_n_scene, err_sci)
    assert empty.dtype == np.float64
    assert empty.shape == x_e_scene.shape
    np.testing.assert_array_equal(empty, 0.0)
    empty_triples = (
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )
    zero_static = cast(
        StaticLightPlane, FakeStaticLightPlane(grid, {"r": np.zeros(grid.shape, dtype=np.float64)})
    )
    np.testing.assert_array_equal(
        synthesize_science_noiseless(
            grid, zero_static, psf, 0, "r", empty_triples, x_e_scene, y_n_scene, err_sci
        ),
        0.0,
    )

    # Build a smooth synthetic galaxy on the oversampled scene grid with read-only cached rfft2.
    gx, gy = np.meshgrid(
        (np.arange(grid.nx, dtype=np.float64) + grid.origin_i) * grid.pixel_scale,
        (np.arange(grid.ny, dtype=np.float64) + grid.origin_j) * grid.pixel_scale,
        indexing="xy",
    )
    gal_raw = np.exp(-0.5 * (((gx - 0.3) / 0.6) ** 2 + ((gy + 0.2) / 0.4) ** 2))
    gal_img = 5000.0 * gal_raw / float(np.sum(gal_raw))
    fake_static = FakeStaticLightPlane(grid, {"r": gal_img})
    static_fft = fake_static.fourier("r")
    static_fft.flags.writeable = False
    static_fft_before = static_fft.copy()
    static_light = cast(StaticLightPlane, fake_static)

    # Three blended point sources at fractional positions.
    src_specs = [(-0.75, 0.42, 420.0), (0.37, -0.61, 950.0), (1.12, 0.88, 280.0)]
    i_all = np.array([x / grid.pixel_scale - grid.origin_i for x, _, _ in src_specs], dtype=np.float64)
    j_all = np.array([y / grid.pixel_scale - grid.origin_j for _, y, _ in src_specs], dtype=np.float64)
    f_all = np.array([f for _, _, f in src_specs], dtype=np.float64)

    blended = synthesize_science_noiseless(
        grid, static_light, psf, 0, "r", (i_all, j_all, f_all), x_e_scene, y_n_scene, err_sci
    )
    assert static_fft.flags.writeable is False
    np.testing.assert_array_equal(fake_static.fourier("r"), static_fft_before)

    expected = synthesize_science_noiseless(
        grid, static_light, psf, 0, "r", None, x_e_scene, y_n_scene, err_sci
    )
    for k in range(len(src_specs)):
        single_src = (i_all[k : k + 1], j_all[k : k + 1], f_all[k : k + 1])
        expected = expected + synthesize_science_noiseless(
            grid, None, psf, 0, "r", single_src, x_e_scene, y_n_scene, err_sci
        )
    np.testing.assert_allclose(blended, expected, rtol=0.0, atol=1e-10)

    # Signed negative PSF wings must remain unclipped and detector dipole aligns with +j at 37 deg.
    dipole_psf = DipolePSFModel(obstable)
    center_src = (
        np.array([-float(grid.origin_i)], dtype=np.float64),
        np.array([-float(grid.origin_j)], dtype=np.float64),
        np.array([1000.0], dtype=np.float64),
    )
    dipole_img = synthesize_science_noiseless(
        grid, None, dipole_psf, 0, "r", center_src, x_e_scene, y_n_scene, (0.0, 0.0)
    )
    assert float(np.min(dipole_img)) < 0.0
    dipole_sum = float(np.sum(dipole_img))
    assert abs(dipole_sum - 1000.0) / 1000.0 < 1e-4
    ii_d, jj_d = np.meshgrid(np.arange(45, dtype=np.float64), np.arange(45, dtype=np.float64), indexing="xy")
    assert abs(float(np.sum(dipole_img * ii_d) / dipole_sum) - 22.0) < 1e-3
    assert float(np.sum(dipole_img * jj_d) / dipole_sum) - 22.0 > 0.4


def test_synthesize_science_real_nyquist_hermitian_symmetry(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Point-source phase ramps produce exact real Nyquist modes and full Hermitian round-trip."""
    ny, nx = 64, 64
    grid = make_scene_grid(ny, nx, oversampling=2, native_pixel_scale=0.2)
    flux = 100.0

    # Axis-aligned fractional impulses have exact zero imaginary part across their Nyquist row/col.
    ps_y = _point_sources_to_rfft(grid, (np.array([0.0]), np.array([0.37]), np.array([flux])))
    assert ps_y.dtype == np.complex128
    assert ps_y.shape == (ny, nx // 2 + 1)
    assert bool(np.all(ps_y[ny // 2, :].imag == 0.0))
    assert ps_y[ny // 2, 0].real == pytest.approx(flux * math.cos(math.pi * 0.37), abs=1e-14)

    ps_x = _point_sources_to_rfft(grid, (np.array([0.37]), np.array([0.0]), np.array([flux])))
    assert bool(np.all(ps_x[:, -1].imag == 0.0))
    assert ps_x[0, -1].real == pytest.approx(flux * math.cos(math.pi * 0.37), abs=1e-14)

    # General fractional impulse satisfies full 2D Hermitian symmetry and exact rfft2(irfft2) round-trip.
    i_ov, j_ov = 32.37, 31.61
    ps_gen = _point_sources_to_rfft(grid, (np.array([i_ov]), np.array([j_ov]), np.array([flux])))
    for ky_idx, kx_idx in ((0, 0), (ny // 2, 0), (0, -1), (ny // 2, -1)):
        assert ps_gen[ky_idx, kx_idx].imag == 0.0
    assert ps_gen[ny // 2, 0].real == pytest.approx(flux * math.cos(math.pi * j_ov), abs=1e-13)
    assert ps_gen[0, -1].real == pytest.approx(flux * math.cos(math.pi * i_ov), abs=1e-13)
    assert ps_gen[ny // 2, -1].real == pytest.approx(
        flux * math.cos(math.pi * j_ov) * math.cos(math.pi * i_ov), abs=1e-13
    )
    for col in (0, -1):
        np.testing.assert_allclose(
            ps_gen[1 : ny // 2, col],
            np.conj(ps_gen[ny - 1 : ny // 2 : -1, col]),
            rtol=0.0,
            atol=1e-13,
        )
    roundtrip = np.fft.rfft2(np.fft.irfft2(ps_gen, s=(ny, nx)))
    np.testing.assert_allclose(roundtrip, ps_gen, rtol=0.0, atol=1e-12)

    # Half-pixel centered impulse has zero half-pixel phase bias in real space.
    ps_half = _point_sources_to_rfft(grid, (np.array([32.5]), np.array([32.5]), np.array([1.0])))
    real_half = np.fft.irfft2(ps_half, s=(ny, nx))
    assert real_half[32, 32] == pytest.approx(real_half[33, 33], abs=1e-13)
    assert real_half[32, 33] == pytest.approx(real_half[33, 32], abs=1e-13)
    assert real_half[32, 32] == pytest.approx(real_half[32, 33], abs=1e-13)


@pytest.mark.parametrize("rotation", [0.0, 37.0])
def test_build_science_image_variance_and_noise_keys(rotation: float) -> None:
    """build_science_image sets variance, bg_variance, read-only C buffers, wings, and bit-exact noise."""
    pixel_scale = 0.2
    zp = 2.5
    obstable = _make_science_noise_obstable(
        2,
        seeing=0.9,
        pixel_scale=pixel_scale,
        rotation=rotation,
        zp=zp,
        sky_bg_e=400.0,
        read_noise=5.0,
        dark_current=0.02,
        exptime=30.0,
        nexposure=2,
    )
    sampler = KeyedSampler(seed=202612, survey_name="science_test_survey", obstable=obstable)

    # Non-square shape catches any (ny, nx) / (rel_i, rel_j) axis transposition bugs.
    ny, nx = 19, 23
    science_noiseless = np.zeros((ny, nx), dtype=np.float64)
    science_noiseless[9, 11] = 850.0
    science_noiseless[4, 7] = 120.0
    science_noiseless[0, 0] = -12.5
    science_noiseless[18, 22] = -0.75
    valid_bounds = (2, 17, 3, 20)

    sci = build_science_image(
        sampler,
        1,
        ra0=180.02,
        dec0=-0.015,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=-11,
        origin_j=-7,
        science_noiseless=science_noiseless,
        valid_bounds=valid_bounds,
    )

    bg_var = visit_background_variance(obstable, 1)
    assert isinstance(bg_var, float)
    assert sci.bg_variance == pytest.approx(bg_var, rel=1e-14, abs=0.0)
    assert sci.valid_bounds == valid_bounds
    assert sci.variance is not None
    expected_var = bg_var + np.maximum(science_noiseless, 0.0) * zp
    np.testing.assert_allclose(sci.variance, expected_var, rtol=1e-14, atol=0.0)
    assert sci.variance[0, 0] == pytest.approx(bg_var, rel=1e-14, abs=0.0)
    assert sci.variance[18, 22] == pytest.approx(bg_var, rel=1e-14, abs=0.0)

    for arr in (sci.data, sci.variance):
        assert arr.dtype == np.float64
        assert arr.flags.c_contiguous
        assert not arr.flags.writeable

    expected_unit = draw_visit_pixel_noise(sampler, 1, sci, stream=SCIENCE_NOISE_STREAM)
    expected_data = science_noiseless + np.sqrt(sci.variance) * expected_unit
    np.testing.assert_array_equal(sci.data, expected_data)
    recovered_unit = (sci.data - science_noiseless) / np.sqrt(sci.variance)
    np.testing.assert_allclose(recovered_unit, expected_unit, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("rotation", [0.0, 37.0])
def test_faint_source_poisson_flux_noise_model_parity_oracle(
    rotation: float,
) -> None:
    """Faint-source analytical and MC PSF-photometry std match PoissonFluxNoiseModel within 2%."""
    pixel_scale = 0.2
    seeing = 0.9
    flux_true = 10.0
    n_trials = 2500

    obstable = _make_science_noise_obstable(
        n_trials,
        seeing=seeing,
        pixel_scale=pixel_scale,
        rotation=rotation,
        zp=2.0,
        sky_bg_e=500.0,
        read_noise=5.0,
        dark_current=0.02,
        exptime=30.0,
        nexposure=2,
    )
    sampler = KeyedSampler(seed=42, survey_name="science_test_survey", obstable=obstable)
    psf = GaussianPSFModel(obstable)
    # Place scene off-boresight so rotation=0 and rotation=37 hit distinct noise lattices.
    grid = SceneGrid(
        ra0=180.05,
        dec0=0.03,
        native_pixel_scale=pixel_scale,
        oversampling=2,
        nx=128,
        ny=128,
        origin_i=-64,
        origin_j=-64,
        pad_native_px=0,
    )

    ny, nx = 27, 27
    origin_i, origin_j = -(nx // 2), -(ny // 2)
    _, _, _, x_e_scene, y_n_scene = _visit_scene_tangent_coords(
        ny=ny,
        nx=nx,
        ra0=grid.ra0,
        dec0=grid.dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=origin_i,
        origin_j=origin_j,
    )
    visit_sources = (
        np.array([-float(grid.origin_i)], dtype=np.float64),
        np.array([-float(grid.origin_j)], dtype=np.float64),
        np.array([flux_true], dtype=np.float64),
    )
    science_noiseless = synthesize_science_noiseless(
        grid, None, psf, 0, "r", visit_sources, x_e_scene, y_n_scene, (0.0, 0.0)
    )
    p_model = science_noiseless / flux_true
    assert float(np.sum(p_model)) == pytest.approx(1.0, rel=1e-4, abs=0.0)

    flux_hats = np.empty(n_trials, dtype=np.float64)
    analytic_std = 0.0
    for obs_idx in range(n_trials):
        sci = build_science_image(
            sampler,
            obs_idx,
            ra0=grid.ra0,
            dec0=grid.dec0,
            rotation=rotation,
            pixel_scale=pixel_scale,
            origin_i=origin_i,
            origin_j=origin_j,
            science_noiseless=science_noiseless,
        )
        assert sci.variance is not None
        weights = p_model / sci.variance
        denom = float(np.sum(p_model * weights))
        if obs_idx == 0:
            analytic_std = 1.0 / math.sqrt(denom)
        flux_hats[obs_idx] = float(np.sum(sci.data * weights)) / denom

    lcl_std = float(
        PoissonFluxNoiseModel().compute_flux_error(
            np.array([flux_true], dtype=np.float64),
            obs_table=obstable,
            indices=np.array([0], dtype=np.int64),
        )[0]
    )
    mc_std = float(np.std(flux_hats, ddof=1))
    assert analytic_std == pytest.approx(lcl_std, rel=0.02, abs=0.0)
    assert mc_std == pytest.approx(lcl_std, rel=0.02, abs=0.0)
    assert mc_std == pytest.approx(analytic_std, rel=0.03, abs=0.0)
    assert abs(float(np.mean(flux_hats)) - flux_true) < 4.0 * analytic_std / math.sqrt(n_trials)
