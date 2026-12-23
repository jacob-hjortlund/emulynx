"""Unit tests for ImagePlane, north-up SceneGrid, and memoized build_scene_grid."""

from __future__ import annotations

import gc
import itertools
import math
import weakref
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import angular_separation_arcsec
from emulynx.images import (
    ImagePlane,
    SceneGrid,
    build_scene_grid,
    compute_scene_reference,
    draw_visit_pixel_noise,
    scene_grid_for,
    visit_plane_layout,
)
from emulynx.images import grid as grid_mod
from emulynx.images._resample import LANCZOS3_BORDER_PX
from emulynx.sampler import KeyedSampler, compute_psf_sigma, rotate_tangent_to_frame, sky_to_tangent
from emulynx.workspace import SceneContext, Workspace

from .conftest import EllipticalPSFModel


def _largest_prime_factor(n: int) -> int:
    largest, d, rem = 1, 2, n
    while d * d <= rem:
        while rem % d == 0:
            largest, rem = d, rem // d
        d += 1
    return max(largest, rem)


def _make_obs_table(
    *,
    pixel_scale: Any = 0.2,
    include_pixel_scale: bool = True,
    include_filter: bool = True,
    include_seeing: bool = True,
    n_rows: int = 2,
) -> ObsTable:
    data: dict[str, Any] = {
        "ra": [180.0 + 0.01 * i for i in range(n_rows)],
        "dec": [0.0] * n_rows,
        "time": [60000.0 + i for i in range(n_rows)],
    }
    if include_seeing:
        data["seeing"] = [0.8] * n_rows
    if include_filter:
        data["filter"] = ["r" if i % 2 == 0 else "g" for i in range(n_rows)]
    kwargs: dict[str, Any] = {"survey_name": "test_grid"}
    if include_pixel_scale:
        if isinstance(pixel_scale, list | np.ndarray):
            data["pixel_scale"] = pixel_scale
        else:
            kwargs["pixel_scale"] = pixel_scale
    return ObsTable(pd.DataFrame(data), **kwargs)


def test_image_plane_validation_wcs_and_subplane() -> None:
    """Verify ImagePlane 10-field contract, WCS handedness, subplane shift, and guards."""
    assert tuple(f.name for f in fields(ImagePlane)) == (
        "data",
        "variance",
        "ra0",
        "dec0",
        "rotation",
        "pixel_scale",
        "origin_i",
        "origin_j",
        "bg_variance",
        "valid_bounds",
    )
    data = np.arange(12 * 14, dtype=np.float64).reshape(12, 14)
    variance = data + 100.0
    plane = ImagePlane(data, variance, -1e-17, 0.0, 0.0, 0.2, -7, -6)
    assert (plane.ra0, plane.dec0, plane.shape) == (0.0, 0.0, (12, 14))
    plane_360 = ImagePlane(data, None, 360.0, 90.0, 0.0, 0.2, -7, -6)
    assert (plane_360.ra0, plane_360.dec0) == (0.0, 90.0)

    # Handedness: +i = +x = East (+RA at equator), +j = +y = North (+Dec).
    ra_c, dec_c = plane.pixel_to_sky(7.0, 6.0)
    ra_e, dec_e = plane.pixel_to_sky(8.0, 6.0)
    ra_n, dec_n = plane.pixel_to_sky(7.0, 7.0)
    assert float(ra_c) == 0.0 and float(dec_c) == 0.0
    assert 0.0 < float(ra_e) < 1.0 and abs(float(dec_e)) < 1e-12
    assert float(ra_n) == 0.0 and float(dec_n) > 0.0

    # Round-trip pixel <-> plane and pixel <-> sky (< 1e-11 arcsec away from 360 deg ULP seam).
    i_pts, j_pts = np.array([0.0, 3.25, 7.0, 12.5]), np.array([0.0, 4.75, 6.0, 10.25])
    i_rt, j_rt = plane.plane_to_pixel(*plane.pixel_to_plane(i_pts, j_pts))
    np.testing.assert_allclose(i_rt * 0.2, i_pts * 0.2, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(j_rt * 0.2, j_pts * 0.2, atol=1e-11, rtol=0.0)
    plane_rt = ImagePlane(data, None, 1.0, 0.0, 0.0, 0.2, -7, -6)
    i_s, j_s = plane_rt.sky_to_pixel(*plane_rt.pixel_to_sky(i_pts, j_pts))
    np.testing.assert_allclose(i_s * 0.2, i_pts * 0.2, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(j_s * 0.2, j_pts * 0.2, atol=1e-11, rtol=0.0)
    i_seam, j_seam = plane.sky_to_pixel(*plane.pixel_to_sky(i_pts, j_pts))
    np.testing.assert_allclose(i_seam * 0.2, i_pts * 0.2, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(j_seam * 0.2, j_pts * 0.2, atol=1e-11, rtol=0.0)

    sub = plane.subplane(j_slice=slice(4, 10), i_slice=slice(3, 9))
    assert (sub.shape, sub.origin_i, sub.origin_j) == ((6, 6), -4, -2)
    np.testing.assert_array_equal(sub.data, data[4:10, 3:9])
    assert sub.variance is not None
    np.testing.assert_array_equal(sub.variance, variance[4:10, 3:9])
    ra_t, dec_t = plane.pixel_to_sky(5, 7)
    si, sj = sub.sky_to_pixel(ra_t, dec_t)
    pi, pj = plane.sky_to_pixel(ra_t, dec_t)
    assert sub.data[round(float(sj)), round(float(si))] == plane.data[round(float(pj)), round(float(pi))]
    assert plane_360.subplane(j_slice=slice(0, 4), i_slice=slice(0, 4)).variance is None

    # Read-only views protect data/variance/subplane without mutating caller array flags.
    assert data.flags.writeable and variance.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        plane.data[0, 0] = -1.0
    assert plane.variance is not None
    with pytest.raises(ValueError, match="read-only"):
        plane.variance[0, 0] = -1.0
    with pytest.raises(ValueError, match="read-only"):
        sub.data[0, 0] = -1.0
    assert sub.variance is not None
    with pytest.raises(ValueError, match="read-only"):
        sub.variance[0, 0] = -1.0

    for j_slc, i_slc in (
        (slice(0, 6, 2), slice(0, 6)),
        (slice(0, 6), slice(0, 6, -1)),
        (slice(5, 5), slice(0, 6)),
        (slice(8, 3), slice(0, 6)),
        (slice(0, 6), slice(20, 25)),
    ):
        with pytest.raises(ValueError):
            plane.subplane(j_slice=j_slc, i_slice=i_slc)


@pytest.mark.parametrize("rotation", [0.0, 30.0, 60.0, 90.0, -37.5, 180.0])
def test_image_plane_rotated_wcs_roundtrip(rotation: float) -> None:
    """Verify rotated tangent-plane WCS round-trip, East-of-North sign, and subplane parity."""
    scale = 0.2
    origin_i, origin_j = -11, 3
    data = np.zeros((20, 18), dtype=np.float64)
    plane = ImagePlane(data, None, 1.0, 0.0, rotation, scale, origin_i, origin_j)
    i_pts = np.array([0.0, 3.25, 9.0, 16.5])
    j_pts = np.array([0.0, 5.75, 10.0, 18.25])

    x_e, y_n = plane.pixel_to_plane(i_pts, j_pts)
    x_exp, y_exp = rotate_tangent_to_frame((i_pts + origin_i) * scale, (j_pts + origin_j) * scale, -rotation)
    np.testing.assert_allclose(x_e, x_exp, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(y_n, y_exp, atol=1e-13, rtol=0.0)

    i_p, j_p = plane.plane_to_pixel(x_e, y_n)
    np.testing.assert_allclose(i_p, i_pts, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(j_p, j_pts, atol=1e-11, rtol=0.0)

    ra, dec = plane.pixel_to_sky(i_pts, j_pts)
    i_s, j_s = plane.sky_to_pixel(ra, dec)
    np.testing.assert_allclose(i_s, i_pts, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(j_s, j_pts, atol=1e-11, rtol=0.0)

    if rotation == 90.0:
        x0, y0 = plane.pixel_to_plane(11.0, -3.0)
        x_dj, y_dj = plane.pixel_to_plane(11.0, -2.0)
        x_di, y_di = plane.pixel_to_plane(12.0, -3.0)
        np.testing.assert_allclose([x0, y0], [0.0, 0.0], atol=1e-15, rtol=0.0)
        np.testing.assert_allclose([x_dj, y_dj], [scale, 0.0], atol=1e-15, rtol=0.0)
        np.testing.assert_allclose([x_di, y_di], [0.0, -scale], atol=1e-15, rtol=0.0)

    if rotation == 30.0:
        rot_hi = ImagePlane(data, None, 10.0, 20.0, rotation, scale, origin_i, origin_j)
        sub = rot_hi.subplane(j_slice=slice(4, 15), i_slice=slice(3, 12))
        si, sj = np.array([0.5, 4.25, 8.0]), np.array([1.0, 5.5, 10.25])
        ra_sub, dec_sub = sub.pixel_to_sky(si, sj)
        ra_ref, dec_ref = rot_hi.pixel_to_sky(si + 3.0, sj + 4.0)
        np.testing.assert_allclose(ra_sub, ra_ref, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(dec_sub, dec_ref, atol=1e-13, rtol=0.0)


def test_image_plane_bg_variance_and_valid_bounds() -> None:
    """Verify bg_variance and valid_bounds defaults, validation, valid_slices, and subplane clamping."""
    data = np.arange(12 * 14, dtype=np.float64).reshape(12, 14)
    default_plane = ImagePlane(data, None, 10.0, 20.0, 0.0, 0.2, -7, -6)
    assert default_plane.bg_variance is None
    assert default_plane.valid_bounds is None
    assert default_plane.valid_slices == (slice(0, 12), slice(0, 14))
    assert default_plane.subplane(j_slice=slice(2, 8), i_slice=slice(1, 9)).valid_bounds is None

    zero_bg = ImagePlane(data, None, 10.0, 20.0, 0.0, 0.2, -7, -6, bg_variance=0)
    assert zero_bg.bg_variance == 0.0 and isinstance(zero_bg.bg_variance, float)

    for bad_bg in (-0.1, math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValueError):
            ImagePlane(data, None, 10.0, 20.0, 0.0, 0.2, -7, -6, bg_variance=bad_bg)

    for bad_vb, exc_type in (
        ((0, 1, 2), ValueError),
        ((0, 1, 2, 3, 4), ValueError),
        ((False, 12, 0, 14), TypeError),
        ((0, 12, 0, True), TypeError),
        ((-1, 12, 0, 14), ValueError),
        ((0, 13, 0, 14), ValueError),
        ((0, 12, -1, 14), ValueError),
        ((0, 12, 0, 15), ValueError),
        ((5, 4, 0, 14), ValueError),
        ((0, 12, 8, 7), ValueError),
    ):
        with pytest.raises(exc_type):
            ImagePlane(data, None, 10.0, 20.0, 0.0, 0.2, -7, -6, valid_bounds=bad_vb)  # type: ignore[arg-type]

    bounded = ImagePlane(
        data, None, 10.0, 20.0, 0.0, 0.2, -7, -6, bg_variance=4.5, valid_bounds=(2, 10, 3, 11)
    )
    assert bounded.valid_slices == (slice(2, 10), slice(3, 11))

    partial = bounded.subplane(j_slice=slice(0, 6), i_slice=slice(5, 14))
    assert partial.valid_bounds == (2, 6, 0, 6)
    assert partial.valid_slices == (slice(2, 6), slice(0, 6))
    assert partial.bg_variance == 4.5
    np.testing.assert_array_equal(partial.data[partial.valid_slices], data[2:6, 5:11])

    inside = bounded.subplane(j_slice=slice(3, 9), i_slice=slice(4, 10))
    assert inside.valid_bounds is None
    assert inside.valid_slices == (slice(0, 6), slice(0, 6))
    assert inside.bg_variance == 4.5

    for j_slc, i_slc in (
        (slice(0, 2), slice(0, 6)),
        (slice(10, 12), slice(0, 6)),
        (slice(0, 12), slice(0, 3)),
        (slice(0, 12), slice(11, 14)),
    ):
        disjoint = bounded.subplane(j_slice=j_slc, i_slice=i_slc)
        assert disjoint.valid_bounds == (0, 0, 0, 0)
        assert disjoint.valid_slices == (slice(0, 0), slice(0, 0))
        assert disjoint.data[disjoint.valid_slices].size == 0
        assert disjoint.bg_variance == 4.5


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"data": np.ones(4)}, ValueError),
        ({"data": np.empty((0, 4))}, ValueError),
        ({"variance": np.ones((3, 3))}, ValueError),
        ({"pixel_scale": 0.0}, ValueError),
        ({"rotation": math.inf}, ValueError),
        ({"dec0": 91.0}, ValueError),
        ({"origin_i": True}, TypeError),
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
    for ra, dec, msg in (([], [], "at least one"), ([[0.0]], [[0.0]], "1D"), ([0.0, 1.0], [0.0], "lengths")):
        with pytest.raises(ValueError, match=msg):
            compute_scene_reference(ra, dec)
    assert compute_scene_reference([360.0], [-0.0]) == (0.0, 0.0)
    assert compute_scene_reference([45.0], [90.0]) == (0.0, 90.0)
    assert compute_scene_reference([359.9, 0.1], [0.0, 0.0]) == (0.0, 0.0)

    ra_pole, dec_pole = np.array([0.0, 120.0, 240.0]), np.array([89.99, 89.985, 89.992])
    ra0_p, dec0_p = compute_scene_reference(ra_pole, dec_pole)
    assert (
        dec0_p > 89.985 and float(np.max(angular_separation_arcsec(ra_pole, dec_pole, ra0_p, dec0_p))) < 60.0
    )

    pts = [(359.8, 12.3), (0.4, 12.9), (0.1, 11.7)]
    assert (
        len(
            {
                compute_scene_reference([p[0] for p in perm], [p[1] for p in perm])
                for perm in itertools.permutations(pts)
            }
        )
        == 1
    )
    with pytest.raises(ValueError, match="antipodal"):
        compute_scene_reference([0.0, 180.0], [0.0, 0.0])


def test_misaligned_series_indexes_rejected() -> None:
    """Reject pandas Series coordinate pairs with mismatched indexes."""
    a = pd.Series([1.0, 2.0], index=[0, 1])
    b = pd.Series([1.0, 2.0], index=[1, 0])
    plane = ImagePlane(np.ones((4, 4)), None, 10.0, 20.0, 0.0, 0.2, -2, -2)
    with pytest.raises(ValueError, match="identical indexes"):
        compute_scene_reference(a, b)
    with pytest.raises(ValueError, match="identical indexes"):
        plane.pixel_to_plane(a, b)
    with pytest.raises(ValueError, match="identical indexes"):
        plane.plane_to_pixel(a, b)
    with pytest.raises(ValueError, match="identical indexes"):
        plane.sky_to_pixel(a, b)


def test_build_scene_grid_geometry_fft_smoothness_and_uniform_scale(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Verify SceneGrid centering, 5-smooth sizing, RA wrap, polar scenes, and scale/PSF checks."""
    for bad_args, msg in (
        ((0.0, 0.0, 0.2, 2, 11, 12, -5, -6, 17), "even"),
        ((0.0, 0.0, 0.2, 0, 12, 12, -6, -6, 17), "oversampling"),
        ((0.0, 0.0, 0.2, 2, 12, 12, -6, -6, -1), "pad_native_px"),
    ):
        with pytest.raises(ValueError, match=msg):
            SceneGrid(*bad_args)

    info = make_survey_info("lsst", pixel_scale=0.2, seeing=[0.7, 1.1])
    rows = [comp_row(0, 359.99, 0.01), comp_row(1, 0.01, -0.01), comp_row(2, 0.005, 0.005)]
    ct = build_component_table({"obj": make_nested_frame(rows)}, survey_idx=0)
    ct_rev = build_component_table({"obj": make_nested_frame(list(reversed(rows)))}, survey_idx=0)
    grid_none, grid_rev = build_scene_grid(ct, info), build_scene_grid(ct_rev, info)
    grid_63 = build_scene_grid(ct, info, stamp_size=63)
    assert grid_none == grid_rev and grid_none.rotation == 0.0 and grid_none.pixel_scale == pytest.approx(0.1)
    assert grid_none.shape == (grid_none.ny, grid_none.nx)
    assert abs(grid_none.ra0) < 0.02 or abs(grid_none.ra0 - 360.0) < 0.02

    max_sigma = float(np.max(compute_psf_sigma(info.obstable, np.arange(len(info.obstable)))))
    psf_support_px = math.ceil(6.0 * max_sigma / 0.2)
    visit_border_px = grid_mod.MAX_ALARD_LUPTON_HALF_WIDTH_PX + grid_mod.DECORR_BORDER_PX
    assert visit_border_px == 25
    assert (grid_mod.CENTER_SLACK_PX, grid_mod.DECORR_BORDER_PX, grid_mod.ASTROMETRIC_MARGIN_PX) == (8, 8, 2)
    x_c, y_c = sky_to_tangent(
        [r["ra"] for r in rows], [r["dec"] for r in rows], grid_none.ra0, grid_none.dec0
    )
    r_comp_px = float(np.max(np.hypot(x_c, y_c))) / 0.2
    for g, cutout_size in ((grid_none, None), (grid_63, 63)):
        cutout_half_px = (
            math.ceil(cutout_size / 2) + 1 + grid_mod.CENTER_SLACK_PX if cutout_size is not None else 0
        )
        half_native = (
            math.ceil(math.sqrt(2.0) * (r_comp_px + cutout_half_px + visit_border_px + 1))
            + LANCZOS3_BORDER_PX
            + grid_mod.ASTROMETRIC_MARGIN_PX
            + psf_support_px
        )
        n_native = g.nx // 2
        assert g.nx == g.ny and g.nx % 2 == 0 and n_native % 2 == 0 and _largest_prime_factor(n_native) <= 5
        assert g.origin_i == -(g.nx // 2) and g.origin_j == -(g.ny // 2)
        ox, oy = g.pixel_to_plane(g.nx // 2, g.ny // 2)
        assert float(ox) == 0.0 and float(oy) == 0.0
        assert g.pad_native_px == half_native - math.ceil(math.sqrt(2.0) * r_comp_px)
        assert n_native / 2 >= half_native + 1
    assert grid_63.nx >= grid_none.nx

    # Polar scenes (dec = +/-89.99 deg) stay compact, centered, even 5-smooth, and permutation-invariant.
    for sign in (1.0, -1.0):
        p_rows = [
            comp_row(0, 0.0, sign * 89.99),
            comp_row(1, 120.0, sign * 89.985),
            comp_row(2, 240.0, sign * 89.992),
        ]
        p_fwd = build_scene_grid(
            build_component_table({"obj": make_nested_frame(p_rows)}, survey_idx=0), info
        )
        p_rev = build_scene_grid(
            build_component_table({"obj": make_nested_frame(list(reversed(p_rows)))}, survey_idx=0), info
        )
        p_native = p_fwd.nx // 2
        assert p_fwd == p_rev and p_fwd.origin_i == -(p_fwd.nx // 2) and p_fwd.origin_j == -(p_fwd.ny // 2)
        assert p_fwd.nx == p_fwd.ny and p_native % 2 == 0 and _largest_prime_factor(p_native) <= 5
        assert sign * p_fwd.dec0 > 89.985 and p_native < 2000

    empty_ct = build_component_table({"obj": make_nested_frame([])}, survey_idx=0)
    with pytest.raises(ValueError, match="at least one"):
        build_scene_grid(empty_ct, info)
    with pytest.raises(TypeError):
        build_scene_grid(ct, info, stamp_size=False)
    with pytest.raises(ValueError):
        build_scene_grid(ct, info, stamp_size=0)

    no_psf_obs = _make_obs_table(include_seeing=False)
    no_psf_info = SurveyInfo(no_psf_obs, passbands=None, noise_model=None, survey_name="none", validate=False)
    with pytest.raises(CompatibilityError, match="PSF metadata"):
        build_scene_grid(ct, no_psf_info)

    for ps in (0.2, {"r": 0.2, "g": 0.2}, [0.2, 0.2]):
        assert grid_mod.read_uniform_pixel_scale(_make_obs_table(pixel_scale=ps), survey_name="s") == 0.2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"include_pixel_scale": False}, "missing 'pixel_scale'"),
        ({"n_rows": 0}, "empty"),
        ({"pixel_scale": True}, "invalid 'pixel_scale'"),
        ({"pixel_scale": {"r": 0.2, "g": 0.25}}, "uniform"),
        ({"pixel_scale": {"r": 0.2}}, "missing filter"),
        ({"pixel_scale": {"r": True, "g": 0.2}}, "invalid 'pixel_scale'"),
        ({"pixel_scale": {"r": 0.2, "g": 0.2}, "include_filter": False}, "requires a 'filter' column"),
        ({"pixel_scale": [0.2, 0.21]}, "uniform"),
        ({"pixel_scale": [0.2, -0.2]}, "invalid 'pixel_scale'"),
    ],
)
def test_read_uniform_pixel_scale_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    """Reject missing, invalid, non-uniform, or unindexed pixel_scale specifications."""
    with pytest.raises(CompatibilityError, match=match):
        grid_mod.read_uniform_pixel_scale(_make_obs_table(**kwargs), survey_name="bad_survey")


def test_read_uniform_pixel_scale_edge_cases_and_type_error_wrapping(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Cover scalar filter, add_column filters, missing filter values, and TypeError survey values."""
    scalar_flt_df = pd.DataFrame({"ra": [0.0], "dec": [0.0], "time": [60000.0], "seeing": [0.8]})
    scalar_flt = ObsTable(scalar_flt_df, pixel_scale={"r": 0.2}, filter="r", survey_name="bad_flt")
    with pytest.raises(CompatibilityError, match="requires a 'filter' column"):
        grid_mod.read_uniform_pixel_scale(scalar_flt, survey_name="bad_flt")

    added_flt = _make_obs_table(pixel_scale={"r": 0.2, "g": 0.2}, include_filter=False)
    added_flt.add_column("filter", ["r", "g"])
    assert grid_mod.read_uniform_pixel_scale(added_flt, survey_name="added") == 0.2

    missing_flt = _make_obs_table(pixel_scale={"r": 0.2}, include_filter=False)
    missing_flt.add_column("filter", ["r", None])
    with pytest.raises(CompatibilityError, match="missing value"):
        grid_mod.read_uniform_pixel_scale(missing_flt, survey_name="missing_flt")

    base_df = pd.DataFrame({"ra": [0.0, 0.1], "dec": [0.0, 0.0], "time": [60000.0, 60001.0]})
    overwritten = ObsTable(base_df.assign(filter=["r", "r"]), pixel_scale={"r": 0.2, "g": 0.25})
    overwritten.add_column("filter", ["r", "g"], overwrite=True)
    with pytest.raises(CompatibilityError, match="uniform"):
        grid_mod.read_uniform_pixel_scale(overwritten, survey_name="overwritten")
    bad_ps = ObsTable(
        base_df.assign(seeing=[0.8, 0.8]), pixel_scale=np.array([0.2, 0.21]), survey_name="arr_ps"
    )
    with pytest.raises(CompatibilityError, match="invalid 'pixel_scale'"):
        grid_mod.read_uniform_pixel_scale(bad_ps, survey_name="arr_ps")

    bad_seeing = ObsTable(base_df, pixel_scale=0.2, seeing=np.array([0.8, 0.9]), survey_name="arr_seeing")
    bad_info = SurveyInfo(bad_seeing, passbands=None, noise_model=None, survey_name="none", validate=False)
    ct = build_component_table({"obj": make_nested_frame([comp_row(0, 0.0, 0.0)])}, survey_idx=0)
    with pytest.raises(CompatibilityError, match="PSF metadata"):
        build_scene_grid(ct, bad_info)


def test_build_scene_grid_memoizes_survey_summary(
    monkeypatch: pytest.MonkeyPatch,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Memoize survey summary per ObsTable, invalidate on length change, and release via weakref."""
    info = make_survey_info("lsst", pixel_scale=0.2, seeing=[0.7, 1.2], filters=["r", "g"])
    ct1 = build_component_table({"obj": make_nested_frame([comp_row(0, 10.0, 0.0)])}, survey_idx=0)
    ct2 = build_component_table({"obj": make_nested_frame([comp_row(1, 20.0, 5.0)])}, survey_idx=0)

    calls = 0
    real_compute = grid_mod.compute_psf_sigma

    def spy_compute_psf_sigma(obstable: ObsTable, obs_idx: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_compute(obstable, obs_idx)

    monkeypatch.setattr(grid_mod, "compute_psf_sigma", spy_compute_psf_sigma)
    grid_full = build_scene_grid(ct1, info)
    assert (grid_full.ra0, build_scene_grid(ct2, info).ra0, calls) == (10.0, 20.0, 1)

    info.obstable.filter_rows([0])
    grid_filtered = build_scene_grid(ct1, info)
    assert calls == 2
    assert grid_filtered.pad_native_px < grid_full.pad_native_px

    ephemeral_info = make_survey_info("lsst", pixel_scale=0.2, filters=["u", "i"])
    obs_ref = weakref.ref(ephemeral_info.obstable)
    build_scene_grid(ct1, ephemeral_info)
    assert obs_ref() in grid_mod._SURVEY_GRID_CACHE
    del ephemeral_info
    gc.collect()
    assert obs_ref() is None


@pytest.mark.parametrize("rotation", [0.0, 30.0, 90.0, -142.0])
def test_local_tan_cd_boresight_and_rotation(rotation: float) -> None:
    """Verify exact closed-form local_tan_cd at boresight, rotation sign, and subplane invariance."""
    scale = 0.2
    origin_i, origin_j = -7, 4
    data = np.zeros((12, 14), dtype=np.float64)
    plane = ImagePlane(data, None, 123.4, 25.0, rotation, scale, origin_i, origin_j)

    cd = plane.local_tan_cd(-origin_i, -origin_j)
    theta = math.radians(rotation)
    s_deg = scale / 3600.0
    expected = s_deg * np.array(
        [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    assert cd.shape == (2, 2) and cd.dtype == np.float64
    np.testing.assert_allclose(cd, expected, atol=1e-15, rtol=0.0)
    det = float(np.linalg.det(cd))
    assert det > 0.0 and math.isclose(det, s_deg**2, rel_tol=1e-14, abs_tol=0.0)

    sub = plane.subplane(j_slice=slice(4, 10), i_slice=slice(3, 11))
    np.testing.assert_allclose(
        sub.local_tan_cd(2.25, 1.5),
        plane.local_tan_cd(5.25, 5.5),
        atol=1e-15,
        rtol=0.0,
    )


@pytest.mark.parametrize("dec0", [0.0, 60.0, -60.0, 80.0, -80.0])
@pytest.mark.parametrize("rotation", [0.0, 35.0, -72.0])
def test_local_tan_cd_off_axis_high_dec_astropy_oracle(dec0: float, rotation: float) -> None:
    """Verify off-boresight local_tan_cd against Astropy TAN WCS, det(CD), and central finite diffs."""
    scale = 0.2
    s_deg = scale / 3600.0
    plane = ImagePlane(np.zeros((10, 10), dtype=np.float64), None, 359.9, dec0, rotation, scale, 22000, 22000)
    i_c, j_c = 5.0, 5.0

    cd = plane.local_tan_cd(i_c, j_c)
    x_e, y_n = plane.pixel_to_plane(i_c, j_c)
    rad_per_arcsec = math.pi / 648000.0
    rho = math.hypot(1.0, float(x_e) * rad_per_arcsec, float(y_n) * rad_per_arcsec)
    det = float(np.linalg.det(cd))
    assert det > 0.0 and math.isclose(det, s_deg**2 / (rho**3), rel_tol=1e-12, abs_tol=0.0)

    # FITS RA---TAN intermediate world +x is already East (+RA) and +y is North (+Dec),
    # matching ImagePlane's right-handed (+i = East, det(CD) > 0) convention directly.
    ra_c, dec_c = plane.pixel_to_sky(i_c, j_c)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [float(ra_c), float(dec_c)]
    wcs.wcs.crpix = [i_c + 1.0, j_c + 1.0]
    wcs.wcs.cd = cd

    corners_i = np.array([i_c - 51.0, i_c + 51.0, i_c - 51.0, i_c + 51.0], dtype=np.float64)
    corners_j = np.array([j_c - 51.0, j_c - 51.0, j_c + 51.0, j_c + 51.0], dtype=np.float64)
    ra_true, dec_true = plane.pixel_to_sky(corners_i, corners_j)
    ra_wcs, dec_wcs = wcs.all_pix2world(corners_i, corners_j, 0)
    max_sep = float(np.max(angular_separation_arcsec(ra_true, dec_true, ra_wcs, dec_wcs)))
    assert max_sep < 1e-3

    i_rt, j_rt = wcs.all_world2pix(ra_true, dec_true, 0)
    assert float(np.max(np.hypot(i_rt - corners_i, j_rt - corners_j))) * scale < 1e-3

    eps = 1.0
    xi_p, yi_p = sky_to_tangent(*plane.pixel_to_sky(i_c + eps, j_c), ra_c, dec_c)
    xi_m, yi_m = sky_to_tangent(*plane.pixel_to_sky(i_c - eps, j_c), ra_c, dec_c)
    xj_p, yj_p = sky_to_tangent(*plane.pixel_to_sky(i_c, j_c + eps), ra_c, dec_c)
    xj_m, yj_m = sky_to_tangent(*plane.pixel_to_sky(i_c, j_c - eps), ra_c, dec_c)
    cd_fd = (
        np.array(
            [
                [(float(xi_p) - float(xi_m)) / (2.0 * eps), (float(xj_p) - float(xj_m)) / (2.0 * eps)],
                [(float(yi_p) - float(yi_m)) / (2.0 * eps), (float(yj_p) - float(yj_m)) / (2.0 * eps)],
            ],
            dtype=np.float64,
        )
        / 3600.0
    )
    np.testing.assert_allclose(cd, cd_fd, rtol=1e-9, atol=1e-9 * s_deg)


def test_local_tan_cd_pole_and_invalid_inputs() -> None:
    """Reject celestial-pole singularities (boresight and off-axis) and invalid scalar inputs."""
    data = np.zeros((10, 10), dtype=np.float64)
    for pole_dec in (90.0, -90.0):
        pole_plane = ImagePlane(data, None, 0.0, pole_dec, 20.0, 0.2, -5, -4)
        with pytest.raises(ValueError, match="celestial poles"):
            pole_plane.local_tan_cd(5.0, 4.0)
        # Off-pole pixels on a pole-centered plane remain well-defined with det(CD) > 0.
        assert float(np.linalg.det(pole_plane.local_tan_cd(25.0, 14.0))) > 0.0

    for dec0, pole_dec, rot in ((80.0, 90.0, 35.0), (-80.0, -90.0, -40.0)):
        plane = ImagePlane(data, None, 12.3, dec0, rot, 0.2, -5, -5)
        i_pole, j_pole = plane.sky_to_pixel(0.0, pole_dec)
        with pytest.raises(ValueError, match="celestial poles"):
            plane.local_tan_cd(float(i_pole), float(j_pole))

    valid_plane = ImagePlane(data, None, 10.0, 20.0, 0.0, 0.2, -5, -5)
    for bad in (math.nan, math.inf, -math.inf, True, False, "1.0"):
        with pytest.raises((ValueError, TypeError)):
            valid_plane.local_tan_cd(bad, 0.0)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            valid_plane.local_tan_cd(0.0, bad)  # type: ignore[arg-type]


def test_build_scene_grid_cutout_size_and_extra_psf_support(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Validate mutual exclusion, cutout_size scaling, and extra_psf_support_px expansion."""
    info = make_survey_info("lsst", pixel_scale=0.2, seeing=[0.7, 1.1])
    ct = build_component_table({"obj": make_nested_frame([comp_row(0, 180.0, 0.0)])}, survey_idx=0)

    with pytest.raises(ValueError, match="at most one"):
        build_scene_grid(ct, info, stamp_size=51, image_cutout_size=51)

    grid_51 = build_scene_grid(ct, info, image_cutout_size=51)
    grid_102 = build_scene_grid(ct, info, image_cutout_size=102)
    assert grid_51 == build_scene_grid(ct, info, stamp_size=51)
    assert grid_102.nx > grid_51.nx
    assert grid_102.pad_native_px > grid_51.pad_native_px

    grid_extra = build_scene_grid(ct, info, image_cutout_size=51, extra_psf_support_px=40)
    max_sigma = float(np.max(compute_psf_sigma(info.obstable, np.arange(len(info.obstable)))))
    gauss_support = math.ceil(6.0 * max_sigma / 0.2)
    assert gauss_support < 40
    assert grid_extra.pad_native_px - grid_51.pad_native_px == 40 - gauss_support
    assert grid_extra.nx > grid_51.nx

    with pytest.raises(ValueError):
        build_scene_grid(ct, info, extra_psf_support_px=-1)
    with pytest.raises(TypeError):
        build_scene_grid(ct, info, extra_psf_support_px=True)


@pytest.mark.parametrize("image_cutout_size", [51, 102])
@pytest.mark.parametrize("psf_kind", ["gaussian", "elliptical"])
def test_scene_grid_for_uses_work_cutout_size_and_psf_support(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    image_cutout_size: int,
    psf_kind: str,
) -> None:
    """Verify scene_grid_for delegates work cutout size and PSF max support half-width."""
    info = make_survey_info("lsst", pixel_scale=0.2, seeing=[0.7, 1.0])
    ct = build_component_table(
        {"obj": make_nested_frame([comp_row(0, 180.0, 0.0), comp_row(1, 180.004, -0.003)])},
        survey_idx=0,
    )
    sampler = KeyedSampler(seed=7, survey_name=info.survey_name, obstable=info.obstable)
    psf_model = None if psf_kind == "gaussian" else EllipticalPSFModel(info.obstable, fixed_half_width=32)
    work = Workspace(
        components=ct,
        survey_info=info,
        sampler=sampler,
        stamp_size=51,
        image_cutout_size=image_cutout_size,
        scene=SceneContext(scene_id=0, region=(0, 0)),
        psf=psf_model,
    )
    with work._stage_scope(
        0, object(), reads=frozenset({"components", "psf"}), writes=frozenset(), nested_specs={}
    ):
        actual = scene_grid_for(work)
        expected_extra = work["psf"].max_native_support_half_width() or 0
    expected = build_scene_grid(
        ct, info, image_cutout_size=image_cutout_size, extra_psf_support_px=expected_extra
    )
    assert actual == expected


def _make_visit_info_and_sampler(
    ra: float, dec: float, *, pixel_scale: float = 0.2
) -> tuple[SurveyInfo, KeyedSampler]:
    """Build a single-visit SurveyInfo and KeyedSampler pointing at ``(ra, dec)``."""
    obs_df = pd.DataFrame(
        {
            "ra": [ra],
            "dec": [dec],
            "time": [60000.0],
            "filter": ["r"],
            "seeing": [0.8],
        }
    )
    info = SurveyInfo(
        ObsTable(obs_df, pixel_scale=pixel_scale, survey_name="none"),
        passbands=None,
        noise_model=None,
        survey_name="none",
        validate=False,
    )
    return info, KeyedSampler(seed=11, survey_name=info.survey_name, obstable=info.obstable)


@pytest.mark.parametrize("rotation", [0.0, 30.0, 45.0, 90.0, -125.0])
@pytest.mark.parametrize("image_cutout_size", [51, 102])
@pytest.mark.parametrize("filter_border_px", [17, 25])
def test_visit_plane_layout_containment_and_lattice_alignment(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    rotation: float,
    image_cutout_size: int,
    filter_border_px: int,
) -> None:
    """Verify rotated visit-plane containment in SceneGrid and cutout margins."""
    pixel_scale = 0.2
    info, sampler = _make_visit_info_and_sampler(180.0, 0.0, pixel_scale=pixel_scale)

    # Components placed ~1.5 deg off-boresight from the visit pointing (180.0, 0.0).
    ra_base, dec_base = 181.5, 0.0
    rows = [
        comp_row(0, ra_base, dec_base),
        comp_row(1, ra_base + 0.004, dec_base + 0.003),
        comp_row(2, ra_base - 0.003, dec_base - 0.005),
    ]
    ct = build_component_table({"obj": make_nested_frame(rows)}, survey_idx=0)
    comp_ra = ct.components["ra"].to_numpy(dtype=np.float64)
    comp_dec = ct.components["dec"].to_numpy(dtype=np.float64)

    ny, nx, origin_i, origin_j = visit_plane_layout(
        sampler,
        0,
        comp_ra,
        comp_dec,
        rotation=rotation,
        pixel_scale=pixel_scale,
        image_cutout_size=image_cutout_size,
        filter_border_px=filter_border_px,
    )
    assert all(isinstance(v, int) for v in (ny, nx, origin_i, origin_j))
    assert ny > 0 and nx > 0

    plane = ImagePlane(
        np.zeros((ny, nx), dtype=np.float64),
        None,
        180.0,
        0.0,
        rotation,
        pixel_scale,
        origin_i,
        origin_j,
        valid_bounds=(filter_border_px, ny - filter_border_px, filter_border_px, nx - filter_border_px),
    )
    grid = build_scene_grid(ct, info, image_cutout_size=image_cutout_size)

    # Every visit-plane corner maps strictly inside SceneGrid with >= LANCZOS3_BORDER_PX native px spare.
    corner_i = np.array([0.0, float(nx - 1), 0.0, float(nx - 1)], dtype=np.float64)
    corner_j = np.array([0.0, 0.0, float(ny - 1), float(ny - 1)], dtype=np.float64)
    c_ra, c_dec = plane.pixel_to_sky(corner_i, corner_j)
    gi, gj = grid.sky_to_pixel(c_ra, c_dec)
    border_os = LANCZOS3_BORDER_PX * grid.oversampling
    assert bool(np.all(gi >= border_os))
    assert bool(np.all(gi <= grid.nx - 1 - border_os))
    assert bool(np.all(gj >= border_os))
    assert bool(np.all(gj <= grid.ny - 1 - border_os))

    # Every component has >= ceil(cutout/2) + 1 + CENTER_SLACK_PX valid pixels on all 4 sides.
    assert plane.valid_bounds is not None
    j0_v, j1_v, i0_v, i1_v = plane.valid_bounds
    ci, cj = plane.sky_to_pixel(comp_ra, comp_dec)
    min_margin = math.ceil(image_cutout_size / 2) + 1 + grid_mod.CENTER_SLACK_PX
    assert bool(np.all(ci - i0_v >= min_margin))
    assert bool(np.all((i1_v - 1) - ci >= min_margin))
    assert bool(np.all(cj - j0_v >= min_margin))
    assert bool(np.all((j1_v - 1) - cj >= min_margin))


@pytest.mark.parametrize("rotation", [0.0, 35.0])
def test_visit_plane_layout_shared_noise_lattice_and_single_component(rotation: float) -> None:
    """Overlapping scenes share bit-identical visit pixel noise; K=1 scenes preserve margins."""
    pixel_scale, cutout_sz, border_px = 0.2, 51, 25
    _, sampler = _make_visit_info_and_sampler(180.0, 0.0, pixel_scale=pixel_scale)
    ra_base, dec_base = 181.5, 0.0
    ra_a, dec_a = np.array([ra_base, ra_base + 0.006]), np.array([dec_base, dec_base - 0.002])
    ra_b, dec_b = np.array([ra_base, ra_base - 0.005]), np.array([dec_base, dec_base + 0.004])

    def _plane(ra: np.ndarray, dec: np.ndarray) -> ImagePlane:
        ny, nx, oi, oj = visit_plane_layout(
            sampler,
            0,
            ra,
            dec,
            rotation=rotation,
            pixel_scale=pixel_scale,
            image_cutout_size=cutout_sz,
            filter_border_px=border_px,
        )
        return ImagePlane(
            np.zeros((ny, nx), dtype=np.float64),
            None,
            180.0,
            0.0,
            rotation,
            pixel_scale,
            oi,
            oj,
            valid_bounds=(border_px, ny - border_px, border_px, nx - border_px),
        )

    plane_a = _plane(ra_a, dec_a)
    plane_b = _plane(ra_b, dec_b)
    plane_k1 = _plane(np.array([ra_base]), np.array([dec_base]))
    assert (plane_a.origin_i, plane_a.origin_j) != (plane_b.origin_i, plane_b.origin_j)

    noise_a = draw_visit_pixel_noise(sampler, 0, plane_a)
    for other in (plane_b, plane_k1):
        i0 = max(plane_a.origin_i, other.origin_i)
        i1 = min(plane_a.origin_i + plane_a.shape[1], other.origin_i + other.shape[1])
        j0 = max(plane_a.origin_j, other.origin_j)
        j1 = min(plane_a.origin_j + plane_a.shape[0], other.origin_j + other.shape[0])
        assert i1 > i0 and j1 > j0
        noise_other = draw_visit_pixel_noise(sampler, 0, other)
        np.testing.assert_array_equal(
            noise_a[
                j0 - plane_a.origin_j : j1 - plane_a.origin_j, i0 - plane_a.origin_i : i1 - plane_a.origin_i
            ],
            noise_other[j0 - other.origin_j : j1 - other.origin_j, i0 - other.origin_i : i1 - other.origin_i],
        )

    assert plane_k1.valid_bounds is not None
    j0_v, j1_v, i0_v, i1_v = plane_k1.valid_bounds
    ci, cj = plane_k1.sky_to_pixel(ra_base, dec_base)
    min_margin = math.ceil(cutout_sz / 2) + 1 + grid_mod.CENTER_SLACK_PX
    assert float(ci) - i0_v >= min_margin and (i1_v - 1) - float(ci) >= min_margin
    assert float(cj) - j0_v >= min_margin and (j1_v - 1) - float(cj) >= min_margin


@pytest.mark.parametrize("pole_dec", [90.0, -90.0])
@pytest.mark.parametrize("rotation", [0.0, 35.0])
def test_visit_plane_layout_polar_pointing_preserves_ra0(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    pole_dec: float,
    rotation: float,
) -> None:
    """Polar visit pointings preserve non-zero ra0 so ImagePlane agrees with visit_plane_layout."""
    ra0, pixel_scale, cutout_sz, border_px = 90.0, 0.2, 51, 25
    info, sampler = _make_visit_info_and_sampler(ra0, pole_dec, pixel_scale=pixel_scale)
    comp_ra = np.array([ra0], dtype=np.float64)
    comp_dec = np.array([math.copysign(89.99, pole_dec)], dtype=np.float64)
    ct = build_component_table(
        {"obj": make_nested_frame([comp_row(0, float(comp_ra[0]), float(comp_dec[0]))])}, survey_idx=0
    )

    ny, nx, origin_i, origin_j = visit_plane_layout(
        sampler,
        0,
        comp_ra,
        comp_dec,
        rotation=rotation,
        pixel_scale=pixel_scale,
        image_cutout_size=cutout_sz,
        filter_border_px=border_px,
    )
    plane = ImagePlane(
        np.zeros((ny, nx), dtype=np.float64),
        None,
        ra0,
        pole_dec,
        rotation,
        pixel_scale,
        origin_i,
        origin_j,
        valid_bounds=(border_px, ny - border_px, border_px, nx - border_px),
    )
    assert (plane.ra0, plane.dec0) == (ra0, pole_dec)
    grid = build_scene_grid(ct, info, image_cutout_size=cutout_sz)
    assert plane.valid_bounds is not None
    j0_v, j1_v, i0_v, i1_v = plane.valid_bounds
    ci, cj = plane.sky_to_pixel(comp_ra, comp_dec)
    min_margin = math.ceil(cutout_sz / 2) + 1 + grid_mod.CENTER_SLACK_PX
    assert bool(np.all(ci - i0_v >= min_margin))
    assert bool(np.all((i1_v - 1) - ci >= min_margin))
    assert bool(np.all(cj - j0_v >= min_margin))
    assert bool(np.all((j1_v - 1) - cj >= min_margin))

    corner_i = np.array([0.0, float(nx - 1), 0.0, float(nx - 1)], dtype=np.float64)
    corner_j = np.array([0.0, 0.0, float(ny - 1), float(ny - 1)], dtype=np.float64)
    gi, gj = grid.sky_to_pixel(*plane.pixel_to_sky(corner_i, corner_j))
    border_os = LANCZOS3_BORDER_PX * grid.oversampling
    assert bool(np.all(gi >= border_os))
    assert bool(np.all(gi <= grid.nx - 1 - border_os))
    assert bool(np.all(gj >= border_os))
    assert bool(np.all(gj <= grid.ny - 1 - border_os))


def test_visit_plane_layout_validation() -> None:
    """Validate scalar/array guards, Series handling, obs_idx bounds, and post-pad lattice overflow."""
    pixel_scale = 0.2
    obs_df = pd.DataFrame(
        {
            "ra": [180.0, 180.5],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "filter": ["r", "r"],
            "seeing": [0.8, 0.8],
        }
    )
    info = SurveyInfo(
        ObsTable(obs_df, pixel_scale=pixel_scale, survey_name="none"),
        passbands=None,
        noise_model=None,
        survey_name="none",
        validate=False,
    )
    sampler = KeyedSampler(seed=11, survey_name=info.survey_name, obstable=info.obstable)
    comp_ra = np.array([180.01, 180.02], dtype=np.float64)
    comp_dec = np.array([0.0, 0.01], dtype=np.float64)
    base_kw: dict[str, Any] = {
        "rotation": 0.0,
        "pixel_scale": pixel_scale,
        "image_cutout_size": 51,
        "filter_border_px": 17,
    }

    for bad_kwargs, exc in (
        ({"image_cutout_size": 0}, ValueError),
        ({"image_cutout_size": True}, TypeError),
        ({"filter_border_px": -1}, ValueError),
        ({"pixel_scale": 0.0}, ValueError),
        ({"rotation": math.nan}, ValueError),
        ({"rotation": math.inf}, ValueError),
        ({"filter_border_px": int(grid_mod._MAX_LATTICE_COORD)}, ValueError),
    ):
        with pytest.raises(exc):
            visit_plane_layout(sampler, 0, comp_ra, comp_dec, **{**base_kw, **bad_kwargs})

    with pytest.raises(TypeError):
        visit_plane_layout(sampler, np.array([0, 1]), comp_ra, comp_dec, **base_kw)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        visit_plane_layout(sampler, 5, comp_ra, comp_dec, **base_kw)
    with pytest.raises(ValueError, match="at least one"):
        visit_plane_layout(
            sampler,
            0,
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            **base_kw,
        )

    ra_ser = pd.Series(comp_ra, index=[10, 20])
    dec_ser = pd.Series(comp_dec, index=[10, 20])
    assert visit_plane_layout(sampler, 0, ra_ser, dec_ser, **base_kw) == visit_plane_layout(
        sampler, 0, comp_ra, comp_dec, **base_kw
    )
    with pytest.raises(ValueError, match="identical indexes"):
        visit_plane_layout(sampler, 0, ra_ser, pd.Series(comp_dec, index=[20, 10]), **base_kw)
