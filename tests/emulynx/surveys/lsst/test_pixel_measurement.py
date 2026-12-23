"""Tests for ``emulynx.surveys.lsst.pixel_measurement`` stage and helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from _image_fixtures import make_gaussian_galaxy, read_product, write_product
from lightcurvelynx.survey_info import SurveyInfo

from emulynx import (
    PipelineEmulator,
    SceneStage,
    Stage,
    StaticLightStage,
    VisitContext,
    WorkspaceAccessError,
)
from emulynx.components import build_component_table
from emulynx.images import CoaddTemplates, PerfectTemplates, PixelForced
from emulynx.images.grid import ImagePlane, build_scene_grid
from emulynx.sampler import KeyedSampler, tangent_to_sky
from emulynx.schema import assemble_region_output
from emulynx.stages import CandidatesStage
from emulynx.surveys.lsst import (
    ForcedSelection,
    NearestNeighbourAssociation,
    ObjectUpdate,
    PixelDetection,
    PixelMeasurement,
    ScienceAndDifference,
)
from emulynx.surveys.lsst.pixel_measurement import (
    _compute_bbox_size,
    _empty_pixel_measurement_frame,
    _measure_object_moments_sky,
    _resolve_initial_peaks_and_polarity,
)
from emulynx.workspace import _DETECTION_FLOAT_COLUMNS, Workspace, empty_detections_frame

_EXPECTED_MEAS_DTYPES: dict[str, Any] = {
    **dict.fromkeys(_DETECTION_FLOAT_COLUMNS, np.dtype(np.float64)),
    "bbox_size": pd.Int32Dtype(),
    "psf_chi2": np.dtype(np.float64),
    "psf_ndata": pd.Int32Dtype(),
    "science_flux": np.dtype(np.float64),
    "science_fluxerr": np.dtype(np.float64),
    "template_flux": np.dtype(np.float64),
    "template_fluxerr": np.dtype(np.float64),
    "ra_dec_cov": np.dtype(np.float64),
    "_centroid_x_g": np.dtype(np.float64),
    "_centroid_y_g": np.dtype(np.float64),
}


def _gaussian_kernel(sigma_x: float, sigma_y: float, half_width: int = 5) -> np.ndarray:
    """Build a unit-sum odd 2D Gaussian array on ``[-half_width, half_width]^2``."""
    u = np.arange(-half_width, half_width + 1, dtype=np.float64)
    g = np.exp(-0.5 * ((u[None, :] / sigma_x) ** 2 + (u[:, None] / sigma_y) ** 2))
    return np.asarray(g / float(np.sum(g)), dtype=np.float64)


@pytest.mark.parametrize(
    ("x_g", "y_g", "fp_bounds", "expected"),
    [
        (15.0, 15.0, (10, 20, 10, 20), 10),
        (11.0, 15.0, (10, 20, 10, 20), 18),
        (11.3, 15.0, (10, 20, 10, 20), 18),
        (-5.0, 15.0, (10, 20, 10, 20), 22),
        (10.0, 5.0, (10, 20, 5, 10), 20),
        (10.0, 20.0, (10, 20, 5, 10), 22),
    ],
)
def test_compute_bbox_size_exact_lsst_formula(
    x_g: float,
    y_g: float,
    fp_bounds: tuple[int, int, int, int],
    expected: int,
) -> None:
    """Verify exact ``TransformDiaSourceCatalogTask.computeBBoxSizes`` formula and clamping."""
    fp_min_i, fp_max_i, fp_min_j, fp_max_j = fp_bounds
    got = _compute_bbox_size(x_g, y_g, fp_min_i, fp_max_i, fp_min_j, fp_max_j)
    assert type(got) is int
    assert got == expected


def test_measure_object_moments_sky_edge_and_negation(
    make_lsst_plane: Callable[..., Any],
) -> None:
    """Check celestial moment recovery, bit-identical negation, and ``valid_slices`` border exits."""
    ny, nx = 41, 41
    cx, cy = 20.0, 20.0
    sig_x, sig_y = 2.0, 1.2
    rotation = 30.0
    pixel_scale = 0.2
    yy, xx = np.mgrid[0:ny, 0:nx]
    pos_data = 100.0 * np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2))
    pos_plane = make_lsst_plane(pos_data, np.ones_like(pos_data), rotation=rotation, pixel_scale=pixel_scale)
    neg_plane = make_lsst_plane(-pos_data, np.ones_like(pos_data), rotation=rotation, pixel_scale=pixel_scale)

    ixx, iyy, ixy = _measure_object_moments_sky(
        pos_plane, cx, cy, half_width=7, psf_sigma_px=1.5, negate=False
    )
    rad = math.radians(rotation)
    c, s = math.cos(rad), math.sin(rad)
    ps2 = pixel_scale * pixel_scale
    exp_ixx = ps2 * (c * c * sig_x**2 + s * s * sig_y**2)
    exp_iyy = ps2 * (s * s * sig_x**2 + c * c * sig_y**2)
    exp_ixy = ps2 * (c * s * (sig_y**2 - sig_x**2))
    assert math.isclose(ixx, exp_ixx, rel_tol=1e-3)
    assert math.isclose(iyy, exp_iyy, rel_tol=1e-3)
    assert math.isclose(ixy, exp_ixy, rel_tol=1e-3)

    # Identical negative source with negate=True yields bit-identical celestial moments.
    neg_moments = _measure_object_moments_sky(neg_plane, cx, cy, half_width=7, psf_sigma_px=1.5, negate=True)
    assert neg_moments == (ixx, iyy, ixy)

    # Sources within 1 px of valid_slices border have h_mom < 2 -> (NaN, NaN, NaN), while
    # the same centered compact Gaussians succeed without valid_bounds restriction.
    vb = (3, 37, 4, 38)
    for bx, by in ((5.0, 20.0), (36.0, 20.0), (20.0, 4.0), (20.0, 35.0)):
        border_data = 100.0 * np.exp(-0.5 * (((xx - bx) / 0.8) ** 2 + ((yy - by) / 0.8) ** 2))
        full_border = make_lsst_plane(border_data, np.ones_like(border_data), pixel_scale=pixel_scale)
        clipped_border = make_lsst_plane(
            border_data, np.ones_like(border_data), valid_bounds=vb, pixel_scale=pixel_scale
        )
        m_unrestricted = _measure_object_moments_sky(
            full_border, bx, by, half_width=7, psf_sigma_px=0.8, negate=False
        )
        m_clipped = _measure_object_moments_sky(
            clipped_border, bx, by, half_width=7, psf_sigma_px=0.8, negate=False
        )
        assert all(math.isfinite(v) for v in m_unrestricted)
        assert all(math.isnan(v) for v in m_clipped)

    # Exactly 2 px from valid_slices border gives a 5x5 cutout (h_mom == 2) and succeeds for a compact PSF.
    tight = 100.0 * np.exp(-0.5 * (((xx - 6.0) / 0.8) ** 2 + ((yy - 20.0) / 0.8) ** 2))
    tight_plane = make_lsst_plane(tight, np.ones_like(tight), valid_bounds=vb, pixel_scale=pixel_scale)
    m_ok = _measure_object_moments_sky(tight_plane, 6.0, 20.0, half_width=7, psf_sigma_px=0.8, negate=False)
    assert all(math.isfinite(v) for v in m_ok)


def test_resolve_initial_peaks_and_polarity_fallback(
    make_lsst_plane: Callable[..., Any],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Test fast-path origin shift, CoW isolation, PSF-correlated polarity fallback, and cross-corr."""
    ny, nx = 41, 41
    origin_i, origin_j = 100, 200
    psf_kernel = _gaussian_kernel(1.5, 1.5, half_width=4)
    yy, xx = np.mgrid[0:ny, 0:nx]

    # Fast path: internal columns present -> shifted by (-origin_i, -origin_j) directly.
    plane = make_lsst_plane(
        np.zeros((ny, nx), dtype=np.float64),
        np.ones((ny, nx), dtype=np.float64),
        origin_i=origin_i,
        origin_j=origin_j,
        rotation=25.0,
    )
    dets_fast = make_lsst_detections(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        extra={
            "_peak_px_i": np.array([110, 125], dtype=np.int64),
            "_peak_px_j": np.array([212, 230], dtype=np.int64),
            "_peak_is_negative": np.array([False, True], dtype=np.bool_),
        },
    )
    peak_i, peak_j, is_neg = _resolve_initial_peaks_and_polarity(dets_fast, plane, psf_kernel)
    np.testing.assert_array_equal(peak_i, np.array([10, 25], dtype=np.int64))
    np.testing.assert_array_equal(peak_j, np.array([12, 30], dtype=np.int64))
    np.testing.assert_array_equal(is_neg, np.array([False, True], dtype=np.bool_))
    is_neg[0] = True
    assert bool(dets_fast["_peak_is_negative"].iloc[0]) is False

    # Review Focus #2: negative Gaussian with a positive single-pixel spike at its center, plus
    # a clean positive Gaussian, with internal columns omitted (minimal DetectionStage fallback).
    data = -100.0 * np.exp(-0.5 * (((xx - 12.0) / 1.5) ** 2 + ((yy - 14.0) / 1.5) ** 2))
    data[14, 12] = 50.0  # Naive data[peak_j, peak_i] < 0 would wrongly return False!
    data += 100.0 * np.exp(-0.5 * (((xx - 28.0) / 1.5) ** 2 + ((yy - 26.0) / 1.5) ** 2))
    plane_fb = make_lsst_plane(data, np.ones_like(data), origin_i=origin_i, origin_j=origin_j, rotation=25.0)
    ra_fb, dec_fb = plane_fb.pixel_to_sky(np.array([12.1, 27.9]), np.array([13.8, 26.2]))
    dets_fb = make_lsst_detections(ra=ra_fb.tolist(), dec=dec_fb.tolist())
    assert data[14, 12] > 0.0
    pi_fb, pj_fb, neg_fb = _resolve_initial_peaks_and_polarity(dets_fb, plane_fb, psf_kernel)
    np.testing.assert_array_equal(pi_fb, np.array([12, 28], dtype=np.int64))
    np.testing.assert_array_equal(pj_fb, np.array([14, 26], dtype=np.int64))
    np.testing.assert_array_equal(neg_fb, np.array([True, False], dtype=np.bool_))

    # Asymmetric odd kernel checks unflipped cross-correlation, clipping, and off-valid fallback.
    asym_k = np.zeros((5, 5), dtype=np.float64)
    asym_k[2 + 1, 2 + 2] = 1.0  # Offset (+2, +1) from kernel center (2, 2).
    asym_k[2, 2 - 1] = 1.0  # Offset (-1, 0) clips outside valid_slices at x=3.
    asym_data = np.zeros((ny, nx), dtype=np.float64)
    asym_data[10 + 1, 10 + 2] = 10.0  # Matches unflipped cross-correlation -> positive.
    asym_data[10 - 1, 10 - 2] = -100.0  # Would dominate if kernel were flipped (convolution)!
    asym_data[4 + 1, 3 + 2] = -10.0  # Valid pixel at border peak (3, 4) -> negative when clipped.
    asym_data[4, 2] = 500.0  # Outside valid_slices=(4, 20, 3, 20); would flip border peak to False.
    asym_data[35 + 1, 35 + 2] = -100.0  # Outside valid_slices; would flip off-valid peak to True.
    vb_plane = make_lsst_plane(asym_data, np.ones_like(asym_data), valid_bounds=(4, 20, 3, 20))
    ra_a, dec_a = vb_plane.pixel_to_sky(np.array([10.0, 3.0, 35.0]), np.array([10.0, 4.0, 35.0]))
    dets_a = make_lsst_detections(ra=ra_a.tolist(), dec=dec_a.tolist())
    _, _, neg_a = _resolve_initial_peaks_and_polarity(dets_a, vb_plane, asym_k)
    np.testing.assert_array_equal(neg_a, np.array([False, True, False], dtype=np.bool_))


def test_empty_pixel_measurement_frame_schema_and_isolation(
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Verify 0-row schema, dtype enforcement, column preservation, and CoW independence."""
    empty_in = make_lsst_detections(
        ra=[],
        dec=[],
        oids=[],
        snr=[],
        extra={
            "extra_obj": pd.Series([], dtype=object),
            "extra_str": pd.Series([], dtype=pd.StringDtype()),
        },
    )
    out_empty = _empty_pixel_measurement_frame(empty_in)
    assert len(out_empty) == 0
    pd.testing.assert_index_equal(out_empty.index, pd.RangeIndex(0), exact=True)
    for col, dtype in _EXPECTED_MEAS_DTYPES.items():
        assert col in out_empty.columns
        assert out_empty[col].dtype == dtype
    assert out_empty["scene_id"].dtype == np.dtype(np.int64)
    assert out_empty["obs_idx"].dtype == np.dtype(np.int64)
    assert out_empty["local_object_id"].dtype == pd.Int64Dtype()
    assert out_empty["extra_obj"].dtype == np.dtype(object)
    assert out_empty["extra_str"].dtype == pd.StringDtype()

    # Realistic non-empty input with non-default index still yields a 0-row RangeIndex frame.
    nonempty_in = make_lsst_detections(
        ra=[180.0, 180.1],
        dec=[0.0, 0.1],
        snr=[8.0, 12.0],
        extra={
            "_peak_px_i": np.array([5, 6], dtype=np.int64),
            "tag": pd.Series(["a", "b"], index=[5, 9], dtype=object),
        },
        index=[5, 9],
    )
    out1 = _empty_pixel_measurement_frame(nonempty_in)
    out2 = _empty_pixel_measurement_frame(nonempty_in)
    assert len(out1) == 0
    pd.testing.assert_index_equal(out1.index, pd.RangeIndex(0), exact=True)
    for col, dtype in _EXPECTED_MEAS_DTYPES.items():
        assert col in out1.columns
        assert out1[col].dtype == dtype
    assert out1["scene_id"].dtype == np.dtype(np.int64)
    assert out1["_peak_px_i"].dtype == np.dtype(np.int64)
    assert out1["tag"].dtype == np.dtype(object)
    assert list(nonempty_in.index) == [5, 9]

    # Mutating out1 must not affect out2 or nonempty_in.
    out1.loc[0, "flux"] = 42.0
    out1["extra_col"] = 1
    assert len(out2) == 0
    assert "extra_col" not in out2.columns
    assert len(nonempty_in) == 2


def _assert_empty_meas(df: pd.DataFrame) -> None:
    """Assert canonical empty measurement schema, exact dtypes, and ``RangeIndex(0)``."""
    assert len(df) == 0
    pd.testing.assert_index_equal(df.index, pd.RangeIndex(0), exact=True)
    for col, dtype in _EXPECTED_MEAS_DTYPES.items():
        assert col in df.columns
        assert df[col].dtype == dtype


def test_pixel_measurement_config_and_early_exits(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_lsst_detections: Callable[..., pd.DataFrame],
    make_lsst_visit: Callable[..., VisitContext],
    make_workspace: Callable[..., Workspace],
) -> None:
    """Verify defaults, validation, read-only properties, lazy short-circuits, and CoW isolation."""
    stage = PixelMeasurement()
    assert stage.max_centroid_shift == 5.0
    assert stage.aperture_radius == 12.0
    assert stage.params == {}
    assert stage.reads == ("detections", "psf", "difference_image", "science_image", "matched_template")
    assert stage.writes == ("detections",)
    assert stage.provides_columns == {
        "detections": (
            "ra",
            "dec",
            "ra_err",
            "dec_err",
            "flux",
            "fluxerr",
            "snr",
            "ap_flux",
            "ap_fluxerr",
            "ixx",
            "iyy",
            "ixy",
            "ixx_psf",
            "iyy_psf",
            "ixy_psf",
        )
    }
    assert [(spec.name, spec.row_kind, spec.dtype) for spec in stage.columns] == [
        ("bbox_size", "detection", pd.Int32Dtype()),
        ("psf_chi2", "detection", np.float64),
        ("psf_ndata", "detection", pd.Int32Dtype()),
        ("science_flux", "detection", np.float64),
        ("science_fluxerr", "detection", np.float64),
        ("template_flux", "detection", np.float64),
        ("template_fluxerr", "detection", np.float64),
        ("ra_dec_cov", "detection", np.float64),
    ]
    for attr in ("max_centroid_shift", "aperture_radius"):
        with pytest.raises(AttributeError):
            setattr(stage, attr, 1.0)
    for bad_shift in (-0.1, True):
        with pytest.raises(ValueError, match="max_centroid_shift"):
            PixelMeasurement(max_centroid_shift=bad_shift)  # type: ignore[arg-type]
    for bad_ap in (0.0, True):
        with pytest.raises(ValueError, match="aperture_radius"):
            PixelMeasurement(aperture_radius=bad_ap)  # type: ignore[arg-type]

    info = make_lsst_survey(filters=("r",), seeing=[0.8])
    det_rw = frozenset({"detections"})
    cases: tuple[tuple[pd.DataFrame, frozenset[str], bool], ...] = (
        (empty_detections_frame(), frozenset({"detections"}), False),
        (
            make_lsst_detections(ra=[180.0], dec=[0.0], snr=[9.5]),
            frozenset({"detections", "difference_image"}),
            True,
        ),
    )
    for dets_in, allowed_reads, seed_diff_none in cases:
        work = make_workspace(survey_info=info, stamp_size=51)
        work._set_visit(make_lsst_visit(0))
        if seed_diff_none:
            write_product(work, 1, "difference_image", None)
        write_product(work, 4, "detections", dets_in)
        with work._stage_scope(5, stage, reads=allowed_reads, writes=det_rw, nested_specs={}):
            stage.run(work)
        _assert_empty_meas(read_product(work, "detections", stage_idx=6))

        # Mutate stored empty frame in place, then re-run on clean input to verify template isolation.
        with work._stage_scope(6, Stage(), reads=det_rw, writes=det_rw, nested_specs={}):
            work["detections"].loc[0, "flux"] = 999.0
            work["detections"]["poison"] = 1.0
        write_product(work, 4, "detections", dets_in)
        with work._stage_scope(5, stage, reads=allowed_reads, writes=det_rw, nested_specs={}):
            stage.run(work)
        fresh = read_product(work, "detections", stage_idx=6)
        _assert_empty_meas(fresh)
        assert "poison" not in fresh.columns

    # Confirm restricted scope actually blocks access to psf if touched.
    work_guard = make_workspace(survey_info=info, stamp_size=51)
    work_guard._set_visit(make_lsst_visit(0))
    with (
        work_guard._stage_scope(5, stage, reads=det_rw, writes=det_rw, nested_specs={}),
        pytest.raises(WorkspaceAccessError),
    ):
        _ = work_guard["psf"]


def test_pixel_measurement_triad_variance_zero_template_and_snr_preservation(
    make_lsst_plane: Callable[..., ImagePlane],
    make_lsst_survey: Callable[..., SurveyInfo],
    make_lsst_detections: Callable[..., pd.DataFrame],
    make_lsst_visit: Callable[..., VisitContext],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Verify triad/variance identities, SNR preservation, zero template, zero variance, and minimal dets."""
    info = make_lsst_survey(filters=("r", "r"), seeing=[0.8, 0.8], extra_cols={"rotation": [0.0, 25.0]})
    ra_t, dec_t = tangent_to_sky(0.3, -0.2, 180.0, 0.0)
    ra_n, dec_n = tangent_to_sky(-2.2, 1.6, 180.0, 0.0)
    rows = [
        comp_row(0, 180.0, 0.0, lc=[obs_dict(0, 60000.0, 0.0, "r"), obs_dict(1, 60001.0, 0.0, "r")]),
        comp_row(1, float(ra_t), float(dec_t), lc=[obs_dict(1, 60001.0, 25000.0, "r")]),
        comp_row(
            2,
            float(ra_n),
            float(dec_n),
            lc=[obs_dict(0, 60000.0, 18000.0, "r"), obs_dict(1, 60001.0, 0.0, "r")],
        ),
    ]
    comp = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    grid = build_scene_grid(comp, info, image_cutout_size=65)
    extra_life = {"_coadd_template_cache": "scene", "_science_diff_cache": "scene"}
    work = make_workspace(
        components=comp, survey_info=info, extra_lifetimes=extra_life, stamp_size=65, seed=5
    )
    write_product(work, 0, "static_light", make_gaussian_galaxy(grid, sigma=0.8, peak=5e4))
    work._set_visit(make_lsst_visit(1, mjd=60001.0, rotation=25.0))
    run_stage_in_workspace(work, CoaddTemplates(min_visits=1), stage_idx=1)
    run_stage_in_workspace(
        work,
        ScienceAndDifference(do_decorrelation=False, astrometric_error=0.0, flux_scale_error=0.0),
        stage_idx=2,
    )
    diff_plane = read_product(work, "difference_image")
    sci_plane = read_product(work, "science_image")
    tmpl_plane = read_product(work, "matched_template")
    assert diff_plane.origin_i != 0 and diff_plane.origin_j != 0

    pi_t, pj_t = diff_plane.sky_to_pixel(float(ra_t), float(dec_t))
    pi_n, pj_n = diff_plane.sky_to_pixel(float(ra_n), float(dec_n))
    peak_i = np.array([round(float(pi_t)), round(float(pi_n))], dtype=np.int64)
    peak_j = np.array([round(float(pj_t)), round(float(pj_n))], dtype=np.int64)
    raw_snr = np.array([123.456, 7.75], dtype=np.float64)
    dets_in = make_lsst_detections(
        ra=[float(ra_t), float(ra_n)],
        dec=[float(dec_t), float(dec_n)],
        obs_idx=1,
        snr=raw_snr.tolist(),
        extra={
            "_peak_px_i": peak_i + diff_plane.origin_i,
            "_peak_px_j": peak_j + diff_plane.origin_j,
            "_peak_is_negative": np.array([False, True], dtype=np.bool_),
            "_fp_min_i": peak_i - 3 + diff_plane.origin_i,
            "_fp_max_i": peak_i + 3 + diff_plane.origin_i,
            "_fp_min_j": peak_j - 3 + diff_plane.origin_j,
            "_fp_max_j": peak_j + 3 + diff_plane.origin_j,
            "tag": pd.Series(["pos", "neg"], index=[4, 9], dtype=object),
        },
        index=[4, 9],
    )
    write_product(work, 3, "detections", dets_in)
    run_stage_in_workspace(work, PixelMeasurement(), stage_idx=4)
    out = read_product(work, "detections", stage_idx=5)

    pd.testing.assert_index_equal(out.index, pd.RangeIndex(2), exact=True)
    assert out["tag"].dtype == np.dtype(object)
    assert out["bbox_size"].dtype == pd.Int32Dtype()
    assert out["psf_ndata"].dtype == pd.Int32Dtype()
    assert bool(out["psf_ndata"].notna().all()) and bool((out["psf_ndata"] > 0).all())
    assert bool(out["bbox_size"].notna().all())
    np.testing.assert_array_equal(out["snr"].to_numpy(dtype=np.float64), raw_snr)
    assert float(out["flux"].iloc[0]) > 0.0 and float(out["flux"].iloc[1]) < 0.0
    assert float(out["ixx"].iloc[1]) > 0.0 and float(out["iyy"].iloc[1]) > 0.0

    # Cancellation-aware triad, variance, and exact nonzero-origin bbox_size identities.
    for k in range(2):
        expected_bbox = math.ceil(
            2.0
            * (
                3.0
                + max(
                    abs(float(out["_centroid_x_g"].iloc[k]) - int(peak_i[k] + diff_plane.origin_i)),
                    abs(float(out["_centroid_y_g"].iloc[k]) - int(peak_j[k] + diff_plane.origin_j)),
                )
            )
        )
        assert int(out["bbox_size"].iloc[k]) == expected_bbox
        assert int(out["bbox_size"].iloc[k]) < 14
        f_d, f_s, f_t = (
            float(out["flux"].iloc[k]),
            float(out["science_flux"].iloc[k]),
            float(out["template_flux"].iloc[k]),
        )
        tol = 1e-12 * max(abs(f_s), abs(f_t), 1.0)
        assert abs(f_d - (f_s - f_t)) <= tol
        fe_d = float(out["fluxerr"].iloc[k])
        fe_s = float(out["science_fluxerr"].iloc[k])
        fe_t = float(out["template_fluxerr"].iloc[k])
        assert fe_d * fe_d == pytest.approx(fe_s * fe_s + fe_t * fe_t, rel=1e-12)

    px_exp, py_exp = diff_plane.sky_to_pixel(out["ra"].to_numpy(float), out["dec"].to_numpy(float))
    np.testing.assert_allclose(out["_centroid_x_g"], px_exp + diff_plane.origin_i, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(out["_centroid_y_g"], py_exp + diff_plane.origin_j, rtol=0.0, atol=1e-9)

    # CoW mutation isolation on non-empty stored output frame inside read-write scope.
    assert list(out["tag"]) == ["pos", "neg"]
    det_rw = frozenset({"detections"})
    with work._stage_scope(5, Stage(), reads=det_rw, writes=det_rw, nested_specs={}):
        work["detections"].loc[0, "snr"] = -999.0
        work["detections"].loc[0, "tag"] = "mutated"
    assert float(dets_in["snr"].iloc[0]) == 123.456
    assert dets_in["tag"].iloc[0] == "pos"

    # Zero-template identity (PerfectTemplates + light=None).
    work_z = make_workspace(
        components=comp, survey_info=info, extra_lifetimes=extra_life, stamp_size=65, seed=5
    )
    run_stage_in_workspace(work_z, StaticLightStage(), stage_idx=0)
    work_z._set_visit(make_lsst_visit(1, mjd=60001.0, rotation=25.0))
    run_stage_in_workspace(work_z, PerfectTemplates(), stage_idx=1)
    run_stage_in_workspace(work_z, ScienceAndDifference(do_decorrelation=False), stage_idx=2)
    write_product(work_z, 3, "detections", dets_in)
    run_stage_in_workspace(work_z, PixelMeasurement(), stage_idx=4)
    out_z = read_product(work_z, "detections")
    np.testing.assert_array_equal(out_z["flux"], out_z["science_flux"])
    np.testing.assert_array_equal(out_z["fluxerr"], out_z["science_fluxerr"])
    np.testing.assert_array_equal(out_z["template_flux"], np.zeros(2, dtype=np.float64))
    np.testing.assert_array_equal(out_z["template_fluxerr"], np.zeros(2, dtype=np.float64))
    assert bool(out_z["psf_ndata"].notna().all()) and bool((out_z["psf_ndata"] > 0).all())

    # Zero-variance plane: psf_ndata > 0 (Int32) remains populated even when psf_chi2 is NaN.
    zero_var = np.zeros_like(diff_plane.data)
    zv_diff = make_lsst_plane(
        diff_plane.data, zero_var, rotation=25.0, origin_i=diff_plane.origin_i, origin_j=diff_plane.origin_j
    )
    zv_sci = make_lsst_plane(
        sci_plane.data, zero_var, rotation=25.0, origin_i=sci_plane.origin_i, origin_j=sci_plane.origin_j
    )
    zv_tmpl = make_lsst_plane(
        tmpl_plane.data, zero_var, rotation=25.0, origin_i=tmpl_plane.origin_i, origin_j=tmpl_plane.origin_j
    )
    work_zv = make_workspace(survey_info=info, stamp_size=65)
    work_zv._set_visit(make_lsst_visit(1, mjd=60001.0, rotation=25.0))
    write_product(work_zv, 0, "difference_image", zv_diff)
    write_product(work_zv, 1, "science_image", zv_sci)
    write_product(work_zv, 2, "matched_template", zv_tmpl)
    write_product(work_zv, 3, "detections", dets_in)
    run_stage_in_workspace(work_zv, PixelMeasurement(), stage_idx=4)
    out_zv = read_product(work_zv, "detections")
    assert out_zv["psf_ndata"].dtype == pd.Int32Dtype()
    assert bool(out_zv["psf_ndata"].notna().all()) and bool((out_zv["psf_ndata"] > 0).all())
    assert bool(out_zv["psf_chi2"].isna().all())

    # Minimal DetectionStage (no _fp_*, _peak_px_*, _peak_is_negative, or snr).
    dets_min = make_lsst_detections(ra=[float(ra_t)], dec=[float(dec_t)], obs_idx=1)
    write_product(work, 6, "detections", dets_min)
    run_stage_in_workspace(work, PixelMeasurement(), stage_idx=7)
    out_min = read_product(work, "detections", stage_idx=8)
    assert out_min["bbox_size"].dtype == pd.Int32Dtype()
    assert pd.isna(out_min["bbox_size"].iloc[0])
    assert out_min["snr"].dtype == np.dtype(np.float64)
    assert math.isnan(float(out_min["snr"].iloc[0]))
    assert int(out_min["psf_ndata"].iloc[0]) > 0
    assert float(out_min["flux"].iloc[0]) > 0.0


def test_pixel_measurement_coexistence_with_pixel_forced(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Coexist with PixelForced on a dual detection+forced row and strip internal columns."""
    info = make_lsst_survey(
        filters=("r", "r"), seeing=[0.8, 0.8], survey_values={"zp": 1.0, "sky_bg_e": 100.0}
    )
    rows = [
        comp_row(0, 180.0, 0.0, lc=[obs_dict(0, 60000.0, 50000.0, "r"), obs_dict(1, 60001.0, 40000.0, "r")])
    ]
    comp = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)

    class _CompCandidates(CandidatesStage):
        def run(self, work: Workspace) -> None:
            c = work["components"].components
            visit = work.visit
            assert visit is not None
            n = len(c)
            z = np.zeros(n, dtype=np.int64)
            work["candidates"] = pd.DataFrame(
                {
                    "scene_id": np.full(n, work.scene.scene_id, dtype=np.int64),
                    "obs_idx": np.full(n, visit.obs_idx, dtype=np.int64),
                    "ra": c["ra"].to_numpy(dtype=np.float64),
                    "dec": c["dec"].to_numpy(dtype=np.float64),
                    "snr_perfect": np.full(n, 20.0),
                    "_draw_cell_i": z,
                    "_draw_cell_j": z,
                    "_draw_slot": np.arange(n, dtype=np.int64),
                }
            )

    emu = PipelineEmulator(
        [
            SceneStage(),
            StaticLightStage(),
            PerfectTemplates(),
            ScienceAndDifference(do_decorrelation=False, astrometric_error=0.05),
            _CompCandidates(),
            PixelDetection(detection_threshold=3.0),
            PixelMeasurement(),
            NearestNeighbourAssociation(radius=1.0, new_object_min_score=0.0),
            ObjectUpdate(),
            ForcedSelection(history_threshold=1, min_score=0.0),
            PixelForced(include_science_flux=True),
        ],
        stamp_size=51,
    )
    res = emu.run_scene(
        comp,
        scene_id=0,
        region=(0, 0),
        survey_info=info,
        sampler=KeyedSampler(seed=11, survey_name="lsst", obstable=info.obstable),
    )
    cat, _ = assemble_region_output(
        [res],
        declared_columns=emu.declared_columns,
        obstable=info.obstable,
        stamp_size=emu.stamp_size,
        region=(0, 0),
        n_stages=len(emu.stages),
    )
    lc = cat["lightcurve"].iloc[0]
    dual = lc[(lc["obs_idx"] == 1) & lc["detected"] & lc["forced_flux"].notna()]
    assert len(dual) == 1
    row = dual.iloc[0]
    for col in (
        "science_flux",
        "science_fluxerr",
        "forced_science_flux",
        "forced_science_fluxerr",
        "ra_dec_cov",
    ):
        assert math.isfinite(float(row[col]))
    assert float(row["science_flux"]) != float(row["forced_science_flux"])
    lc_struct = cat["lightcurve"].dtype.pyarrow_dtype
    assert lc_struct.field("bbox_size").type == pa.large_list(pa.int32())
    assert lc_struct.field("psf_ndata").type == pa.large_list(pa.int32())
    assert pd.notna(row["bbox_size"]) and int(row["bbox_size"]) > 0 and int(row["psf_ndata"]) > 0
    for stripped in (
        "_centroid_x_g",
        "_centroid_y_g",
        "_peak_px_i",
        "_peak_px_j",
        "_peak_is_negative",
        "_fp_min_i",
        "_fp_max_i",
        "_fp_min_j",
        "_fp_max_j",
    ):
        assert stripped not in lc.columns
        assert stripped not in cat.columns
