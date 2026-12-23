"""Unit tests for shared scene point-source indexing and oversampled science synthesis."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from emulynx.images import SceneGrid
from emulynx.images._scene_index import index_scene_point_sources
from emulynx.images.templates import _native_grid_layout
from emulynx.sampler import sky_to_tangent, tangent_to_sky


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
