"""Unit, statistical, and worker-invariance tests for emulynx.images.astrometry."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx.images import (
    DEFAULT_ASTROMETRIC_ERROR_ARCSEC,
    DEFAULT_DETECTOR_CELL_PX,
    FLUX_SCALE_STREAM,
    SCIENCE_NOISE_STREAM,
    TEMPLATE_NOISE_STREAM,
    detector_cell_indices,
    draw_astrometric_error,
    draw_flux_scale_error,
    rotate_tangent_to_frame,
)
from emulynx.images.astrometry import _EAST_STREAM, _NORTH_STREAM
from emulynx.sampler import KeyedSampler
from emulynx.sampler import rotate_tangent_to_frame as sampler_rotate_tangent_to_frame


def _make_astrometry_obstable(
    *,
    n_rows: int = 3,
    rotation: float | list[float] | None = 0.0,
    ra0: float = 180.0,
) -> ObsTable:
    """Build a compact ObsTable with configurable East-of-North rotation angles."""
    data: dict[str, Any] = {
        "ra": [ra0] * n_rows,
        "dec": [0.0] * n_rows,
        "time": [60000.0 + float(i) for i in range(n_rows)],
        "filter": ["r"] * n_rows,
    }
    if rotation is not None:
        data["rotation"] = [rotation] * n_rows if isinstance(rotation, int | float) else rotation
    return ObsTable(pd.DataFrame(data), survey_name="astrometry_test")


def _forbid_normal(*args: object, **kwargs: object) -> None:
    """Fail test if sampler._normal is invoked on a zero-error fast path."""
    pytest.fail("sampler._normal must not be called on a zero-error fast path")


def test_detector_cell_indices_boresight_centered_and_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """4000-px detector cells are boresight-centered with half-open lower seams."""
    assert DEFAULT_DETECTOR_CELL_PX == 4000
    assert DEFAULT_ASTROMETRIC_ERROR_ARCSEC == 0.010
    assert rotate_tangent_to_frame is sampler_rotate_tangent_to_frame

    pixel_scale = 0.2
    sampler = KeyedSampler(
        seed=11, survey_name="astrometry_test", obstable=_make_astrometry_obstable(ra0=0.0)
    )

    # Sky-projected probes strictly inside/outside +/-2000-px seams on both axes (libm-robust).
    px_offsets_x = np.array(
        [-100.0, 100.0, -1999.5, -2000.5, 1999.5, 2000.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    px_offsets_y = np.array(
        [100.0, -100.0, 0.0, 0.0, 0.0, 0.0, -1999.5, -2000.5, 1999.5, 2000.5], dtype=np.float64
    )
    ra_deg, dec_deg = sampler.tangent_to_sky(px_offsets_x * pixel_scale, px_offsets_y * pixel_scale, 0)

    cell_i, cell_j = detector_cell_indices(
        sampler,
        0,
        ra_deg,
        dec_deg,
        pixel_scale=pixel_scale,
        cell_size_px=DEFAULT_DETECTOR_CELL_PX,
    )
    assert cell_i.dtype == np.int64 and cell_j.dtype == np.int64
    assert cell_i.shape == (10,) and cell_j.shape == (10,)
    np.testing.assert_array_equal(cell_i, [0, 0, 0, -1, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(cell_j, [0, 0, 0, 0, 0, 0, 0, -1, 0, 1])

    # Scalar inputs return 0D int64 arrays.
    ci0, cj0 = detector_cell_indices(sampler, 0, 0.0, 0.0, pixel_scale=pixel_scale)
    assert ci0.dtype == np.int64 and ci0.shape == () and int(ci0.item()) == 0
    assert cj0.dtype == np.int64 and cj0.shape == () and int(cj0.item()) == 0

    # Controlled exact half-open lower seam check (-2000 -> 0, -2001 -> -1, +2000 -> 1) free of trig rounding.
    exact_x = np.array([-2000.0, -2001.0, 2000.0, 0.0, 0.0, 0.0], dtype=np.float64) * pixel_scale
    exact_y = np.array([0.0, 0.0, 0.0, -2000.0, -2001.0, 2000.0], dtype=np.float64) * pixel_scale
    monkeypatch.setattr(sampler, "sky_to_tangent", lambda *args, **kwargs: (exact_x, exact_y))
    seam_i, seam_j = detector_cell_indices(
        sampler, 0, np.zeros(6), np.zeros(6), pixel_scale=pixel_scale, cell_size_px=DEFAULT_DETECTOR_CELL_PX
    )
    np.testing.assert_array_equal(seam_i, [0, -1, 1, 0, 0, 0])
    np.testing.assert_array_equal(seam_j, [0, 0, 0, 0, -1, 1])


@pytest.mark.parametrize("rotation", [30.0, 60.0])
def test_detector_cell_indices_asymmetric_rotation(rotation: float) -> None:
    """Detector cells follow East-of-North rotation sign convention."""
    pixel_scale = 0.2
    sampler_rot = KeyedSampler(
        seed=17, survey_name="astrometry_test", obstable=_make_astrometry_obstable(rotation=rotation)
    )
    # Place targets so East-of-North rotation vs. opposite sign fall in distinct 4000-px cells.
    x_e_px = np.array([1500.0, -1500.0, 2200.0, 0.0], dtype=np.float64)
    y_n_px = np.array([2200.0, 2200.0, -1500.0, 3200.0], dtype=np.float64)
    ra_deg, dec_deg = sampler_rot.tangent_to_sky(x_e_px * pixel_scale, y_n_px * pixel_scale, 0)

    x_e, y_n = sampler_rot.sky_to_tangent(ra_deg, dec_deg, 0)
    x_d, y_d = rotate_tangent_to_frame(x_e, y_n, rotation)
    half = 0.5 * DEFAULT_DETECTOR_CELL_PX
    exp_i = np.floor((x_d / pixel_scale + half) / DEFAULT_DETECTOR_CELL_PX).astype(np.int64)
    exp_j = np.floor((y_d / pixel_scale + half) / DEFAULT_DETECTOR_CELL_PX).astype(np.int64)

    x_d_wrong, y_d_wrong = rotate_tangent_to_frame(x_e, y_n, -rotation)
    wrong_i = np.floor((x_d_wrong / pixel_scale + half) / DEFAULT_DETECTOR_CELL_PX).astype(np.int64)
    wrong_j = np.floor((y_d_wrong / pixel_scale + half) / DEFAULT_DETECTOR_CELL_PX).astype(np.int64)
    assert not (np.array_equal(exp_i, wrong_i) and np.array_equal(exp_j, wrong_j))

    got_i, got_j = detector_cell_indices(sampler_rot, 0, ra_deg, dec_deg, pixel_scale=pixel_scale)
    np.testing.assert_array_equal(got_i, exp_i)
    np.testing.assert_array_equal(got_j, exp_j)


def test_detector_cell_indices_missing_rotation_and_empty() -> None:
    """Missing rotation column defaults to 0.0 and empty inputs return empty int64 arrays."""
    pixel_scale = 0.2
    sampler_norot = KeyedSampler(
        seed=17, survey_name="astrometry_test", obstable=_make_astrometry_obstable(rotation=None)
    )
    sampler_zero = KeyedSampler(
        seed=17, survey_name="astrometry_test", obstable=_make_astrometry_obstable(rotation=0.0)
    )
    ra_deg, dec_deg = sampler_zero.tangent_to_sky(
        np.array([1500.0, -1500.0, 2200.0, 0.0]) * pixel_scale,
        np.array([2200.0, 2200.0, -1500.0, 3200.0]) * pixel_scale,
        0,
    )
    ci_miss, cj_miss = detector_cell_indices(sampler_norot, 0, ra_deg, dec_deg, pixel_scale=pixel_scale)
    ci_zero, cj_zero = detector_cell_indices(sampler_zero, 0, ra_deg, dec_deg, pixel_scale=pixel_scale)
    np.testing.assert_array_equal(ci_miss, ci_zero)
    np.testing.assert_array_equal(cj_miss, cj_zero)

    empty_i, empty_j = detector_cell_indices(sampler_zero, [], [], [], pixel_scale=pixel_scale)
    assert empty_i.dtype == np.int64 and empty_i.shape == (0,)
    assert empty_j.dtype == np.int64 and empty_j.shape == (0,)

    empty_si, empty_sj = detector_cell_indices(sampler_zero, 0, [], [], pixel_scale=pixel_scale)
    assert empty_si.dtype == np.int64 and empty_si.shape == (0,)
    assert empty_sj.dtype == np.int64 and empty_sj.shape == (0,)


def test_draw_astrometric_error_zero_and_statistical_scatter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero error returns exact zeros without RNG draws; 0.010\" gives uncorrelated Gaussian scatter."""
    pixel_scale = 0.2
    n_visits = 2000
    sampler = KeyedSampler(
        seed=23, survey_name="astrometry_test", obstable=_make_astrometry_obstable(n_rows=n_visits)
    )
    monkeypatch.setattr(sampler, "_normal", _forbid_normal)

    de_s, dn_s = draw_astrometric_error(
        sampler, 0, 180.0, 0.0, pixel_scale=pixel_scale, astrometric_error=0.0
    )
    assert type(de_s) is float and type(dn_s) is float
    assert (de_s, dn_s) == (0.0, 0.0)

    obs_vec = np.array([0, 1, 2], dtype=np.int64)
    ra_vec = np.array([180.0, 180.01, 179.99], dtype=np.float64)
    dec_vec = np.array([0.0, 0.01, -0.01], dtype=np.float64)
    de_v, dn_v = draw_astrometric_error(
        sampler, obs_vec, ra_vec, dec_vec, pixel_scale=pixel_scale, astrometric_error=0.0
    )
    assert isinstance(de_v, np.ndarray) and de_v.dtype == np.float64 and de_v.shape == (3,)
    assert isinstance(dn_v, np.ndarray) and dn_v.dtype == np.float64 and dn_v.shape == (3,)
    np.testing.assert_array_equal(de_v, np.zeros(3, dtype=np.float64))
    np.testing.assert_array_equal(dn_v, np.zeros(3, dtype=np.float64))

    monkeypatch.undo()
    all_obs = np.arange(n_visits, dtype=np.int64)
    ra_all = np.full(n_visits, 180.0, dtype=np.float64)
    dec_all = np.full(n_visits, 0.0, dtype=np.float64)
    de, dn = draw_astrometric_error(
        sampler,
        all_obs,
        ra_all,
        dec_all,
        pixel_scale=pixel_scale,
        astrometric_error=DEFAULT_ASTROMETRIC_ERROR_ARCSEC,
    )
    assert isinstance(de, np.ndarray) and isinstance(dn, np.ndarray)
    assert de.dtype == np.float64 and dn.dtype == np.float64
    assert de.shape == (n_visits,) and dn.shape == (n_visits,)
    assert (
        abs(float(np.std(de)) - DEFAULT_ASTROMETRIC_ERROR_ARCSEC) <= 0.10 * DEFAULT_ASTROMETRIC_ERROR_ARCSEC
    )
    assert (
        abs(float(np.std(dn)) - DEFAULT_ASTROMETRIC_ERROR_ARCSEC) <= 0.10 * DEFAULT_ASTROMETRIC_ERROR_ARCSEC
    )
    assert abs(float(np.corrcoef(de, dn)[0, 1])) < 0.08


def test_draw_astrometric_error_same_cell_shared_and_worker_invariance(
    spawn_pool: ProcessPoolExecutor,
) -> None:
    """Shared cells match identically; distinct cells/visits differ; vector and spawn_pool match scalar."""
    pixel_scale = 0.2
    sampler = KeyedSampler(
        seed=31,
        survey_name="astrometry_test",
        obstable=_make_astrometry_obstable(n_rows=3, rotation=[0.0, 30.0, 60.0]),
    )

    # Same cell (both inside cell (0, 0) for obs_idx=0).
    ra_pair, dec_pair = sampler.tangent_to_sky(np.array([-50.0, 150.0]) * pixel_scale, [0.0, 0.0], 0)
    a_e, a_n = draw_astrometric_error(
        sampler, 0, float(ra_pair[0]), float(dec_pair[0]), pixel_scale=pixel_scale
    )
    b_e, b_n = draw_astrometric_error(
        sampler, 0, float(ra_pair[1]), float(dec_pair[1]), pixel_scale=pixel_scale
    )
    assert type(a_e) is float and type(a_n) is float
    assert (a_e, a_n) == (b_e, b_n)

    # Adjacent cell (+2200 px -> cell_i=1) and different visit (obs_idx=1) differ.
    ra_adj, dec_adj = sampler.tangent_to_sky(2200.0 * pixel_scale, 0.0, 0)
    adj_e, adj_n = draw_astrometric_error(sampler, 0, float(ra_adj), float(dec_adj), pixel_scale=pixel_scale)
    assert (adj_e, adj_n) != (a_e, a_n)

    v1_e, v1_n = draw_astrometric_error(
        sampler, 1, float(ra_pair[0]), float(dec_pair[0]), pixel_scale=pixel_scale
    )
    assert (v1_e, v1_n) != (a_e, a_n)

    # Vector call matches scalar calls bit-for-bit and matches spawn_pool worker.
    obs_vec = np.array([0, 1, 2], dtype=np.int64)
    ra_vec = np.array([float(ra_pair[0]), float(ra_pair[0]), float(ra_adj)], dtype=np.float64)
    dec_vec = np.array([float(dec_pair[0]), float(dec_pair[0]), float(dec_adj)], dtype=np.float64)
    vec_e, vec_n = draw_astrometric_error(
        sampler, obs_vec, ra_vec, dec_vec, pixel_scale=pixel_scale, astrometric_error=0.010
    )
    assert isinstance(vec_e, np.ndarray) and isinstance(vec_n, np.ndarray)
    for k in range(3):
        se, sn = draw_astrometric_error(
            sampler,
            int(obs_vec[k]),
            float(ra_vec[k]),
            float(dec_vec[k]),
            pixel_scale=pixel_scale,
            astrometric_error=0.010,
        )
        assert vec_e[k] == se
        assert vec_n[k] == sn

    worker_e, worker_n = spawn_pool.submit(
        draw_astrometric_error,
        sampler,
        obs_vec,
        ra_vec,
        dec_vec,
        pixel_scale=pixel_scale,
        astrometric_error=0.010,
        cell_size_px=DEFAULT_DETECTOR_CELL_PX,
    ).result()
    np.testing.assert_array_equal(worker_e, vec_e)
    np.testing.assert_array_equal(worker_n, vec_n)

    # Mixed broadcast (a): vector obs_idx + scalar (ra0, dec0) matches CoaddTemplates shape.
    ra0, dec0 = float(ra_pair[0]), float(dec_pair[0])
    mv_e, mv_n = draw_astrometric_error(
        sampler, obs_vec, ra0, dec0, pixel_scale=pixel_scale, astrometric_error=0.010
    )
    assert isinstance(mv_e, np.ndarray) and isinstance(mv_n, np.ndarray)
    assert mv_e.shape == (3,) and mv_n.shape == (3,)
    assert mv_e.dtype == np.float64 and mv_n.dtype == np.float64
    for k in range(3):
        se, sn = draw_astrometric_error(
            sampler, int(obs_vec[k]), ra0, dec0, pixel_scale=pixel_scale, astrometric_error=0.010
        )
        assert mv_e[k] == se and mv_n[k] == sn

    # Mixed broadcast (b): scalar obs_idx + vector (ra, dec) shares same cell and splits adjacent cell.
    ra_sv = np.array([float(ra_pair[0]), float(ra_pair[1]), float(ra_adj)], dtype=np.float64)
    dec_sv = np.array([float(dec_pair[0]), float(dec_pair[1]), float(dec_adj)], dtype=np.float64)
    sv_e, sv_n = draw_astrometric_error(
        sampler, 0, ra_sv, dec_sv, pixel_scale=pixel_scale, astrometric_error=0.010
    )
    assert isinstance(sv_e, np.ndarray) and isinstance(sv_n, np.ndarray)
    assert sv_e.shape == (3,) and sv_n.shape == (3,)
    assert sv_e.dtype == np.float64 and sv_n.dtype == np.float64
    np.testing.assert_array_equal(sv_e, [a_e, b_e, adj_e])
    np.testing.assert_array_equal(sv_n, [a_n, b_n, adj_n])

    # Mixed broadcast (c): valid scalar obs_idx with empty coords returns empty float64 arrays.
    for err in (0.0, 0.010):
        ee, en = draw_astrometric_error(sampler, 0, [], [], pixel_scale=pixel_scale, astrometric_error=err)
        assert isinstance(ee, np.ndarray) and ee.dtype == np.float64 and ee.shape == (0,)
        assert isinstance(en, np.ndarray) and en.dtype == np.float64 and en.shape == (0,)

    # Mixed broadcast (d): 2D (M, 1) obs_idx vs (1, N) sky coords matches elementwise scalar draws.
    obs_col = obs_vec[:, None]
    ra_row, dec_row = ra_sv[None, :], dec_sv[None, :]
    grid_e, grid_n = draw_astrometric_error(
        sampler, obs_col, ra_row, dec_row, pixel_scale=pixel_scale, astrometric_error=0.010
    )
    assert isinstance(grid_e, np.ndarray) and isinstance(grid_n, np.ndarray)
    assert grid_e.shape == (3, 3) and grid_n.shape == (3, 3)
    for m in range(3):
        for n in range(3):
            se, sn = draw_astrometric_error(
                sampler, int(obs_vec[m]), float(ra_sv[n]), float(dec_sv[n]), pixel_scale=pixel_scale
            )
            assert grid_e[m, n] == se and grid_n[m, n] == sn


def test_astrometry_validation_and_overflow() -> None:
    """Rejects booleans, invalid scales/cell sizes/errors, non-finite coords, OOB visits, and overflow."""
    sampler = KeyedSampler(
        seed=41, survey_name="astrometry_test", obstable=_make_astrometry_obstable(n_rows=2)
    )
    no_obs = KeyedSampler(seed=41, survey_name="astrometry_test", obstable=None)

    with pytest.raises(ValueError, match="ObsTable"):
        detector_cell_indices(no_obs, 0, 180.0, 0.0, pixel_scale=0.2)

    for bad_scale in (0.0, -0.2, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            detector_cell_indices(sampler, 0, 180.0, 0.0, pixel_scale=bad_scale)  # type: ignore[arg-type]

    for bad_cell in (0, -10):
        with pytest.raises(ValueError):
            detector_cell_indices(sampler, 0, 180.0, 0.0, pixel_scale=0.2, cell_size_px=bad_cell)
    for bad_cell_type in (True, 4000.0):
        with pytest.raises(TypeError):
            detector_cell_indices(sampler, 0, 180.0, 0.0, pixel_scale=0.2, cell_size_px=bad_cell_type)  # type: ignore[arg-type]

    for bad_err in (-0.001, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            draw_astrometric_error(
                sampler,
                0,
                180.0,
                0.0,
                pixel_scale=0.2,
                astrometric_error=bad_err,  # type: ignore[arg-type]
            )

    for bad_coord in (np.nan, np.inf, -np.inf, True):
        with pytest.raises(ValueError):
            detector_cell_indices(sampler, 0, bad_coord, 0.0, pixel_scale=0.2)
        with pytest.raises(ValueError):
            draw_astrometric_error(sampler, 0, bad_coord, 0.0, pixel_scale=0.2, astrometric_error=0.0)

    for bad_dec in (-91.0, 91.0):
        with pytest.raises(ValueError):
            draw_astrometric_error(sampler, 0, 180.0, bad_dec, pixel_scale=0.2, astrometric_error=0.0)

    with pytest.raises(TypeError):
        detector_cell_indices(sampler, True, 180.0, 0.0, pixel_scale=0.2)

    for bad_oob in (-1, 2):
        with pytest.raises(IndexError):
            detector_cell_indices(sampler, bad_oob, 180.0, 0.0, pixel_scale=0.2)
        with pytest.raises(IndexError):
            detector_cell_indices(sampler, bad_oob, [], [], pixel_scale=0.2)
        with pytest.raises(IndexError):
            draw_astrometric_error(sampler, bad_oob, 180.0, 0.0, pixel_scale=0.2, astrometric_error=0.0)
        with pytest.raises(IndexError):
            draw_astrometric_error(sampler, bad_oob, [], [], pixel_scale=0.2, astrometric_error=0.0)
        with pytest.raises(IndexError):
            draw_astrometric_error(sampler, bad_oob, [], [], pixel_scale=0.2, astrometric_error=0.010)

    # Misaligned pandas Series indexes raise ValueError before array conversion.
    obs_s = pd.Series([0, 1], index=[0, 1], dtype=np.int64)
    ra_s = pd.Series([180.0, 180.01], index=[0, 1], dtype=np.float64)
    dec_rev = pd.Series([0.0, 0.0], index=[1, 0], dtype=np.float64)
    with pytest.raises(ValueError, match="indexes"):
        detector_cell_indices(sampler, obs_s, ra_s, dec_rev, pixel_scale=0.2)
    with pytest.raises(ValueError, match="indexes"):
        draw_astrometric_error(sampler, obs_s, 180.0, dec_rev, pixel_scale=0.2, astrometric_error=0.0)
    with pytest.raises(ValueError, match="indexes"):
        draw_astrometric_error(sampler, 0, ra_s, dec_rev, pixel_scale=0.2, astrometric_error=0.010)
    aligned_ci, aligned_cj = detector_cell_indices(
        sampler,
        pd.Series([0, 1], index=[10, 20]),
        pd.Series([180.0, 180.0], index=[10, 20]),
        pd.Series([0.0, 0.0], index=[10, 20]),
        pixel_scale=0.2,
    )
    np.testing.assert_array_equal(aligned_ci, [0, 0])
    np.testing.assert_array_equal(aligned_cj, [0, 0])

    with pytest.raises(ValueError, match="safe int64 range"):
        detector_cell_indices(sampler, 0, 180.0, 89.9999999999, pixel_scale=0.2)
    with pytest.raises(ValueError, match="safe int64 range"):
        draw_astrometric_error(sampler, 0, 180.0, 89.9999999999, pixel_scale=0.2, astrometric_error=0.010)


def test_draw_flux_scale_error_zero_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero flux_scale_error returns exact 1.0 without RNG draws while validating inputs."""
    assert FLUX_SCALE_STREAM == "emulynx.flux_scale_error"
    pixel_scale = 0.2
    sampler = KeyedSampler(
        seed=53, survey_name="astrometry_test", obstable=_make_astrometry_obstable(n_rows=2)
    )
    monkeypatch.setattr(sampler, "_normal", _forbid_normal)

    s_one = draw_flux_scale_error(sampler, 0, 180.0, 0.0, pixel_scale=pixel_scale, flux_scale_error=0.0)
    assert type(s_one) is float and s_one == 1.0

    obs_col = np.array([[0], [1]], dtype=np.int64)
    ra_row = np.array([[180.0, 180.01, 179.99]], dtype=np.float64)
    dec_row = np.array([[0.0, 0.01, -0.01]], dtype=np.float64)
    arr_ones = draw_flux_scale_error(
        sampler, obs_col, ra_row, dec_row, pixel_scale=pixel_scale, flux_scale_error=0.0
    )
    assert isinstance(arr_ones, np.ndarray) and arr_ones.dtype == np.float64 and arr_ones.shape == (2, 3)
    np.testing.assert_array_equal(arr_ones, np.ones((2, 3), dtype=np.float64))

    empty_ones = draw_flux_scale_error(sampler, 0, [], [], pixel_scale=pixel_scale, flux_scale_error=0.0)
    assert isinstance(empty_ones, np.ndarray) and empty_ones.dtype == np.float64 and empty_ones.shape == (0,)

    # Representative boundary validation still executes on the zero fast path; cell projection is skipped.
    with pytest.raises(IndexError):
        draw_flux_scale_error(sampler, 2, 180.0, 0.0, pixel_scale=pixel_scale, flux_scale_error=0.0)
    with pytest.raises(ValueError):
        draw_flux_scale_error(sampler, 0, 180.0, 91.0, pixel_scale=pixel_scale, flux_scale_error=0.0)
    assert (
        draw_flux_scale_error(sampler, 0, 180.0, 89.9999999999, pixel_scale=pixel_scale, flux_scale_error=0.0)
        == 1.0
    )

    monkeypatch.undo()
    with pytest.raises(ValueError, match="safe int64 range"):
        draw_flux_scale_error(
            sampler, 0, 180.0, 89.9999999999, pixel_scale=pixel_scale, flux_scale_error=0.005
        )
    for bad_err in (-0.001, np.nan, np.inf, -np.inf, True):
        with pytest.raises(ValueError):
            draw_flux_scale_error(
                sampler,
                0,
                180.0,
                0.0,
                pixel_scale=pixel_scale,
                flux_scale_error=bad_err,  # type: ignore[arg-type]
            )


def test_draw_flux_scale_error_cell_sharing_order_invariance_and_streams() -> None:
    """Flux scale is shared per cell, independent across cells/visits/order, and stream-isolated."""
    pixel_scale = 0.2
    sampler = KeyedSampler(
        seed=59,
        survey_name="astrometry_test",
        obstable=_make_astrometry_obstable(n_rows=3, rotation=[0.0, 30.0, 60.0]),
    )

    ra_pair, dec_pair = sampler.tangent_to_sky(np.array([-50.0, 150.0]) * pixel_scale, [0.0, 0.0], 0)
    ra_adj, dec_adj = sampler.tangent_to_sky(2200.0 * pixel_scale, 0.0, 0)

    s_a = draw_flux_scale_error(sampler, 0, float(ra_pair[0]), float(dec_pair[0]), pixel_scale=pixel_scale)
    s_b = draw_flux_scale_error(sampler, 0, float(ra_pair[1]), float(dec_pair[1]), pixel_scale=pixel_scale)
    assert type(s_a) is float and type(s_b) is float
    assert s_a == s_b

    s_adj = draw_flux_scale_error(sampler, 0, float(ra_adj), float(dec_adj), pixel_scale=pixel_scale)
    s_v1 = draw_flux_scale_error(sampler, 1, float(ra_pair[0]), float(dec_pair[0]), pixel_scale=pixel_scale)
    assert s_adj != s_a
    assert s_v1 != s_a

    # Reversed/repeated vector ordering matches scalar draws bit-for-bit.
    obs_vec = np.array([2, 0, 1, 0], dtype=np.int64)
    ra_vec = np.array(
        [float(ra_adj), float(ra_pair[1]), float(ra_pair[0]), float(ra_pair[0])], dtype=np.float64
    )
    dec_vec = np.array(
        [float(dec_adj), float(dec_pair[1]), float(dec_pair[0]), float(dec_pair[0])], dtype=np.float64
    )
    vec = draw_flux_scale_error(sampler, obs_vec, ra_vec, dec_vec, pixel_scale=pixel_scale)
    assert isinstance(vec, np.ndarray) and vec.dtype == np.float64 and vec.shape == (4,)
    assert vec[1] == s_a and vec[2] == s_v1 and vec[3] == s_a
    assert vec[0] == draw_flux_scale_error(sampler, 2, float(ra_adj), float(dec_adj), pixel_scale=pixel_scale)

    # Non-zero 2D mixed broadcast (2, 1) x (1, 3) matches scalar draws element-for-element.
    ra_key, dec_key = sampler.tangent_to_sky(2200.0 * pixel_scale, 6200.0 * pixel_scale, 0)
    obs_col = np.array([[0], [2]], dtype=np.int64)
    ra_row = np.array([[float(ra_pair[0]), float(ra_adj), float(ra_key)]], dtype=np.float64)
    dec_row = np.array([[float(dec_pair[0]), float(dec_adj), float(dec_key)]], dtype=np.float64)
    grid = draw_flux_scale_error(
        sampler, obs_col, ra_row, dec_row, pixel_scale=pixel_scale, flux_scale_error=0.005
    )
    assert isinstance(grid, np.ndarray) and grid.dtype == np.float64 and grid.shape == (2, 3)
    for m in range(2):
        for n in range(3):
            assert grid[m, n] == draw_flux_scale_error(
                sampler,
                int(obs_col[m, 0]),
                float(ra_row[0, n]),
                float(dec_row[0, n]),
                pixel_scale=pixel_scale,
                flux_scale_error=0.005,
            )

    # Empty array shape preserved even when flux_scale_error > 0.
    empty_res = draw_flux_scale_error(sampler, 0, [], [], pixel_scale=pixel_scale, flux_scale_error=0.005)
    assert isinstance(empty_res, np.ndarray) and empty_res.dtype == np.float64 and empty_res.shape == (0,)

    # End-to-end key-order (obs_idx, ci, cj) and stream isolation checks on distinct nonzero (ci, cj).
    other_streams = (_EAST_STREAM, _NORTH_STREAM, SCIENCE_NOISE_STREAM, TEMPLATE_NOISE_STREAM)
    assert FLUX_SCALE_STREAM not in other_streams
    for obs_k, px_x, px_y in ((0, 2200.0, 6200.0), (2, 6200.0, 6200.0)):
        ra_k, dec_k = sampler.tangent_to_sky(px_x * pixel_scale, px_y * pixel_scale, obs_k)
        ci_k, cj_k = detector_cell_indices(sampler, obs_k, float(ra_k), float(dec_k), pixel_scale=pixel_scale)
        ci_val, cj_val = int(ci_k.item()), int(cj_k.item())
        assert ci_val != 0 and cj_val != 0 and ci_val != cj_val
        got = draw_flux_scale_error(
            sampler, obs_k, float(ra_k), float(dec_k), pixel_scale=pixel_scale, flux_scale_error=0.005
        )
        z_flux = float(sampler._normal(FLUX_SCALE_STREAM, obs_k, ci_val, cj_val).item())
        assert got == 1.0 + 0.005 * z_flux
        z_swapped = float(sampler._normal(FLUX_SCALE_STREAM, obs_k, cj_val, ci_val).item())
        assert got != 1.0 + 0.005 * z_swapped
        for other in other_streams:
            assert got != 1.0 + 0.005 * float(sampler._normal(other, obs_k, ci_val, cj_val).item())


def test_draw_flux_scale_error_statistical_distribution() -> None:
    """Across 2,000 independent cells, mean is 1.0 +/- 0.001 and std matches 0.005 within 10%."""
    n_cells = 2000
    pixel_scale = 0.2
    sigma = 0.005
    sampler = KeyedSampler(
        seed=67, survey_name="astrometry_test", obstable=_make_astrometry_obstable(n_rows=n_cells)
    )
    obs_all = np.arange(n_cells, dtype=np.int64)
    ra_all = np.full(n_cells, 180.0, dtype=np.float64)
    dec_all = np.full(n_cells, 0.0, dtype=np.float64)

    scales = draw_flux_scale_error(
        sampler, obs_all, ra_all, dec_all, pixel_scale=pixel_scale, flux_scale_error=sigma
    )
    assert isinstance(scales, np.ndarray) and scales.dtype == np.float64 and scales.shape == (n_cells,)
    assert abs(float(np.mean(scales)) - 1.0) <= 0.001
    assert abs(float(np.std(scales)) - sigma) <= 0.10 * sigma
