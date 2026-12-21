"""Unit tests for ImagePlane, north-up SceneGrid, and memoized build_scene_grid."""

from __future__ import annotations

import gc
import itertools
import math
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import angular_separation_arcsec
from emulynx.images import ImagePlane, SceneGrid, build_scene_grid, compute_scene_reference
from emulynx.images import grid as grid_mod
from emulynx.sampler import compute_psf_sigma, sky_to_tangent


def _largest_prime_factor(n: int) -> int:
    largest = 1
    d = 2
    rem = n
    while d * d <= rem:
        while rem % d == 0:
            largest = d
            rem //= d
        d += 1
    return max(largest, rem)


def _make_obs_table(
    *,
    pixel_scale: Any = 0.2,
    include_pixel_scale: bool = True,
    filters: list[str] | None = None,
    include_filter: bool = True,
    seeing: list[float] | None = None,
    n_rows: int = 2,
    empty: bool = False,
) -> ObsTable:
    if empty:
        data: dict[str, Any] = {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "seeing": pd.Series([], dtype=np.float64),
        }
        if include_filter:
            data["filter"] = pd.Series([], dtype=object)
    else:
        data = {
            "ra": [180.0 + 0.01 * i for i in range(n_rows)],
            "dec": [0.0] * n_rows,
            "time": [60000.0 + i for i in range(n_rows)],
            "seeing": [0.8] * n_rows if seeing is None else seeing,
        }
        if include_filter:
            data["filter"] = (
                ["r" if i % 2 == 0 else "g" for i in range(n_rows)] if filters is None else filters
            )
    kwargs: dict[str, Any] = {"survey_name": "test_grid"}
    if include_pixel_scale:
        if isinstance(pixel_scale, list | np.ndarray):
            data["pixel_scale"] = pixel_scale
        else:
            kwargs["pixel_scale"] = pixel_scale
    return ObsTable(pd.DataFrame(data), **kwargs)


def test_image_plane_validation_wcs_and_subplane() -> None:
    """Verify ImagePlane 8-field contract, north-up WCS handedness, subplane shift, and guards."""
    assert tuple(f.name for f in fields(ImagePlane)) == (
        "data",
        "variance",
        "ra0",
        "dec0",
        "rotation",
        "pixel_scale",
        "origin_i",
        "origin_j",
    )

    ny, nx = 12, 14
    data = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx)
    var = data + 100.0
    plane = ImagePlane(
        data=data,
        variance=var,
        ra0=-1e-17,
        dec0=0.0,
        rotation=0.0,
        pixel_scale=0.2,
        origin_i=-7,
        origin_j=-6,
    )
    assert plane.ra0 == 0.0
    assert plane.dec0 == 0.0
    assert plane.shape == (ny, nx)

    plane_360 = ImagePlane(data, None, 360.0, 90.0, 0.0, 0.2, -7, -6)
    assert plane_360.ra0 == 0.0
    assert plane_360.dec0 == 90.0

    # Handedness: +i = +x = East (+RA at equator), +j = +y = North (+Dec).
    ra_c, dec_c = plane.pixel_to_sky(7.0, 6.0)
    ra_e, dec_e = plane.pixel_to_sky(8.0, 6.0)
    ra_n, dec_n = plane.pixel_to_sky(7.0, 7.0)
    assert float(ra_c) == 0.0 and float(dec_c) == 0.0
    assert 0.0 < float(ra_e) < 1.0 and abs(float(dec_e)) < 1e-12
    assert float(ra_n) == 0.0 and float(dec_n) > 0.0

    # Round-trip pixel -> plane -> pixel and pixel -> sky -> pixel to < 1e-11 arcsec.
    i_pts = np.array([0.0, 3.25, 7.0, 12.5])
    j_pts = np.array([0.0, 4.75, 6.0, 10.25])
    x_pts, y_pts = plane.pixel_to_plane(i_pts, j_pts)
    i_rt, j_rt = plane.plane_to_pixel(x_pts, y_pts)
    np.testing.assert_allclose(i_rt * plane.pixel_scale, i_pts * plane.pixel_scale, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(j_rt * plane.pixel_scale, j_pts * plane.pixel_scale, atol=1e-11, rtol=0.0)
    plane_rt = ImagePlane(data, None, 1.0, 0.0, 0.0, 0.2, -7, -6)
    ra_pts, dec_pts = plane_rt.pixel_to_sky(i_pts, j_pts)
    i_sky_rt, j_sky_rt = plane_rt.sky_to_pixel(ra_pts, dec_pts)
    np.testing.assert_allclose(
        i_sky_rt * plane_rt.pixel_scale, i_pts * plane_rt.pixel_scale, atol=1e-11, rtol=0.0
    )
    np.testing.assert_allclose(
        j_sky_rt * plane_rt.pixel_scale, j_pts * plane_rt.pixel_scale, atol=1e-11, rtol=0.0
    )
    # Near RA=0/360 seam, float64 ULP at 360 deg is ~2e-10 arcsec.
    ra_seam, dec_seam = plane.pixel_to_sky(i_pts, j_pts)
    i_seam_rt, j_seam_rt = plane.sky_to_pixel(ra_seam, dec_seam)
    np.testing.assert_allclose(i_seam_rt * plane.pixel_scale, i_pts * plane.pixel_scale, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(j_seam_rt * plane.pixel_scale, j_pts * plane.pixel_scale, atol=1e-11, rtol=0.0)

    # Non-zero rotation raises NotImplementedError on all 4 WCS methods.
    rot_plane = ImagePlane(data, None, 10.0, 20.0, 15.0, 0.2, -7, -6)
    for fn, args in (
        (rot_plane.pixel_to_plane, (1.0, 2.0)),
        (rot_plane.plane_to_pixel, (1.0, 2.0)),
        (rot_plane.sky_to_pixel, (10.0, 20.0)),
        (rot_plane.pixel_to_sky, (1.0, 2.0)),
    ):
        with pytest.raises(NotImplementedError):
            fn(*args)

    # subplane shifts origins so identical sky positions resolve to identical data values.
    sub = plane.subplane(j_slice=slice(4, 10), i_slice=slice(3, 9))
    assert sub.shape == (6, 6)
    assert sub.origin_i == plane.origin_i + 3
    assert sub.origin_j == plane.origin_j + 4
    np.testing.assert_array_equal(sub.data, data[4:10, 3:9])
    assert sub.variance is not None
    np.testing.assert_array_equal(sub.variance, var[4:10, 3:9])
    ra_t, dec_t = plane.pixel_to_sky(5, 7)
    si, sj = sub.sky_to_pixel(ra_t, dec_t)
    pi, pj = plane.sky_to_pixel(ra_t, dec_t)
    assert sub.data[round(float(sj)), round(float(si))] == plane.data[round(float(pj)), round(float(pi))]
    assert plane_360.subplane(j_slice=slice(0, 4), i_slice=slice(0, 4)).variance is None

    for j_slc, i_slc in (
        (slice(0, 6, 2), slice(0, 6)),
        (slice(0, 6), slice(0, 6, -1)),
        (slice(5, 5), slice(0, 6)),
        (slice(8, 3), slice(0, 6)),
        (slice(0, 6), slice(20, 25)),
    ):
        with pytest.raises(ValueError):
            plane.subplane(j_slice=j_slc, i_slice=i_slc)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"data": np.ones(4)}, ValueError),
        ({"data": np.empty((0, 4))}, ValueError),
        ({"variance": np.ones((3, 3))}, ValueError),
        ({"pixel_scale": 0.0}, ValueError),
        ({"pixel_scale": -0.2}, ValueError),
        ({"pixel_scale": math.nan}, ValueError),
        ({"pixel_scale": True}, ValueError),
        ({"rotation": math.inf}, ValueError),
        ({"dec0": 91.0}, ValueError),
        ({"origin_i": True}, TypeError),
        ({"origin_j": False}, TypeError),
    ],
)
def test_image_plane_rejects_invalid_inputs(kwargs: dict[str, Any], exc_type: type[Exception]) -> None:
    """Validate ImagePlane boundary guards on shapes, WCS scalars, and booleans."""
    params: dict[str, Any] = {
        "data": np.ones((4, 5)),
        "variance": None,
        "ra0": 10.0,
        "dec0": 20.0,
        "rotation": 0.0,
        "pixel_scale": 0.2,
        "origin_i": -2,
        "origin_j": -2,
    }
    params.update(kwargs)
    with pytest.raises(exc_type):
        ImagePlane(**params)


def test_compute_scene_reference_permutation_ra_wrap_and_poles() -> None:
    """Verify permutation invariance, RA=0/360 wrap, polar clustering, and antipode rejection."""
    with pytest.raises(ValueError, match="at least one"):
        compute_scene_reference([], [])
    with pytest.raises(ValueError, match="1D"):
        compute_scene_reference([[0.0]], [[0.0]])
    with pytest.raises(ValueError, match="lengths must match"):
        compute_scene_reference([0.0, 1.0], [0.0])

    assert compute_scene_reference([360.0], [-0.0]) == (0.0, 0.0)
    assert compute_scene_reference([45.0], [90.0]) == (0.0, 90.0)

    # RA=0/360 wraparound must center at ra0=0.0, never 180.0.
    ra_wrap, dec_wrap = compute_scene_reference([359.9, 0.1], [0.0, 0.0])
    assert ra_wrap == 0.0 and dec_wrap == 0.0

    # Polar cluster near dec = 89.99 deg stays compact around the pole.
    ra_pole = np.array([0.0, 120.0, 240.0])
    dec_pole = np.array([89.99, 89.985, 89.992])
    ra0_p, dec0_p = compute_scene_reference(ra_pole, dec_pole)
    assert dec0_p > 89.985
    seps_arcsec = angular_separation_arcsec(ra_pole, dec_pole, ra0_p, dec0_p)
    assert float(np.max(seps_arcsec)) < 60.0

    # All 6 permutations of 3 asymmetric points yield bit-identical (ra0, dec0).
    pts = [(359.8, 12.3), (0.4, 12.9), (0.1, 11.7)]
    results = {
        compute_scene_reference([p[0] for p in perm], [p[1] for p in perm])
        for perm in itertools.permutations(pts)
    }
    assert len(results) == 1

    # Antipodal pair has zero resultant vector and raises ValueError.
    with pytest.raises(ValueError, match="antipodal"):
        compute_scene_reference([0.0, 180.0], [0.0, 0.0])


def test_build_scene_grid_geometry_fft_smoothness_and_uniform_scale(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Verify SceneGrid centering, 5-smooth sizing, RA wrap, rotation safety, and scale checks."""
    with pytest.raises(ValueError, match="even"):
        SceneGrid(0.0, 0.0, 0.2, 2, 11, 12, -5, -6, 17)
    with pytest.raises(ValueError, match="oversampling"):
        SceneGrid(0.0, 0.0, 0.2, 0, 12, 12, -6, -6, 17)
    with pytest.raises(ValueError, match="pad_native_px"):
        SceneGrid(0.0, 0.0, 0.2, 2, 12, 12, -6, -6, -1)

    info = make_survey_info("lsst", pixel_scale=0.2, seeing=[0.7, 1.1])
    rows = [
        comp_row(row_id=0, ra=359.99, dec=0.01),
        comp_row(row_id=1, ra=0.01, dec=-0.01),
        comp_row(row_id=2, ra=0.005, dec=0.005),
    ]
    ct = build_component_table({"obj": make_nested_frame(rows)}, survey_idx=0)
    ct_rev = build_component_table({"obj": make_nested_frame(list(reversed(rows)))}, survey_idx=0)

    grid_none = build_scene_grid(ct, info, stamp_size=None)
    grid_rev = build_scene_grid(ct_rev, info, stamp_size=None)
    grid_63 = build_scene_grid(ct, info, stamp_size=63)
    assert grid_none == grid_rev
    assert grid_none.rotation == 0.0
    assert grid_none.pixel_scale == pytest.approx(0.1)
    assert grid_none.shape == (grid_none.ny, grid_none.nx)
    assert abs(grid_none.ra0) < 0.02 or abs(grid_none.ra0 - 360.0) < 0.02

    max_sigma = float(np.max(compute_psf_sigma(info.obstable, np.arange(len(info.obstable)))))
    x_c, y_c = sky_to_tangent(
        [r["ra"] for r in rows], [r["dec"] for r in rows], grid_none.ra0, grid_none.dec0
    )
    r_comp_px = float(np.max(np.hypot(x_c, y_c))) / 0.2
    psf_support_px = math.ceil(6.0 * max_sigma / 0.2)

    for g, stamp_half in ((grid_none, 0), (grid_63, 31)):
        assert g.nx == g.ny and g.nx % 2 == 0
        n_native = g.nx // 2
        assert n_native % 2 == 0
        assert _largest_prime_factor(n_native) <= 5
        assert g.origin_i == -(g.nx // 2) and g.origin_j == -(g.ny // 2)
        ox, oy = g.pixel_to_plane(g.nx // 2, g.ny // 2)
        assert float(ox) == 0.0 and float(oy) == 0.0
        assert g.pad_native_px == 17 + psf_support_px
        required_half = math.sqrt(2.0) * (r_comp_px + stamp_half + 17 + psf_support_px)
        assert n_native / 2 >= required_half
    assert grid_63.nx >= grid_none.nx

    empty_ct = build_component_table({"obj": make_nested_frame([])}, survey_idx=0)
    with pytest.raises(ValueError, match="non-empty"):
        build_scene_grid(empty_ct, info)
    with pytest.raises(TypeError):
        build_scene_grid(ct, info, stamp_size=False)
    with pytest.raises(ValueError):
        build_scene_grid(ct, info, stamp_size=0)

    # Valid uniform pixel_scale variants (scalar, per-band Mapping, per-row array).
    for ps in (0.2, {"r": 0.2, "g": 0.2}, [0.2, 0.2]):
        assert grid_mod.read_uniform_pixel_scale(_make_obs_table(pixel_scale=ps), survey_name="s") == 0.2

    # Invalid / non-uniform pixel_scale variants raise CompatibilityError.
    bad_tables = [
        _make_obs_table(include_pixel_scale=False),
        _make_obs_table(empty=True),
        _make_obs_table(pixel_scale=0.0),
        _make_obs_table(pixel_scale=-0.2),
        _make_obs_table(pixel_scale=math.nan),
        _make_obs_table(pixel_scale=True),
        _make_obs_table(pixel_scale={"r": 0.2, "g": 0.25}),
        _make_obs_table(pixel_scale={"r": 0.2}),
        _make_obs_table(pixel_scale={"r": 0.2, "g": 0.2}, include_filter=False),
        _make_obs_table(pixel_scale=[0.2, 0.21]),
        _make_obs_table(pixel_scale=[0.2, -0.2]),
    ]
    for bad in bad_tables:
        with pytest.raises(CompatibilityError):
            grid_mod.read_uniform_pixel_scale(bad, survey_name="bad_survey")


def test_build_scene_grid_memoizes_survey_summary(
    monkeypatch: pytest.MonkeyPatch,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Memoize survey summary and filters per ObsTable via WeakKeyDictionary without leaking."""
    info = make_survey_info("lsst", pixel_scale=0.2, seeing=[0.7, 0.9], filters=["r", "g"])
    ct1 = build_component_table({"obj": make_nested_frame([comp_row(0, 10.0, 0.0)])}, survey_idx=0)
    ct2 = build_component_table({"obj": make_nested_frame([comp_row(1, 20.0, 5.0)])}, survey_idx=0)

    calls = 0
    real_compute = grid_mod.compute_psf_sigma

    def spy_compute_psf_sigma(obstable: ObsTable, obs_idx: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_compute(obstable, obs_idx)

    monkeypatch.setattr(grid_mod, "compute_psf_sigma", spy_compute_psf_sigma)

    g1 = build_scene_grid(ct1, info)
    g2 = build_scene_grid(ct2, info)
    assert calls == 1
    assert g1.ra0 == 10.0 and g2.ra0 == 20.0

    # _survey_filter_names caches sorted unique filters and returns None when absent.
    assert grid_mod._survey_filter_names(info.obstable) == ("g", "r")
    assert grid_mod._survey_filter_names(info.obstable) == ("g", "r")
    no_flt = _make_obs_table(include_filter=False)
    assert grid_mod._survey_filter_names(no_flt) is None

    # WeakKeyDictionary releases entries once ObsTable is garbage-collected.
    before_grid = len(grid_mod._SURVEY_GRID_CACHE)
    before_flt = len(grid_mod._SURVEY_FILTER_CACHE)
    ephemeral_obs = _make_obs_table(pixel_scale=0.2, filters=["u", "i"])
    ephemeral_info = SurveyInfo(
        ephemeral_obs, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    build_scene_grid(ct1, ephemeral_info)
    assert grid_mod._survey_filter_names(ephemeral_obs) == ("i", "u")
    assert len(grid_mod._SURVEY_GRID_CACHE) == before_grid + 1
    assert len(grid_mod._SURVEY_FILTER_CACHE) == before_flt + 1
    del ephemeral_info, ephemeral_obs
    gc.collect()
    assert len(grid_mod._SURVEY_GRID_CACHE) == before_grid
    assert len(grid_mod._SURVEY_FILTER_CACHE) == before_flt
