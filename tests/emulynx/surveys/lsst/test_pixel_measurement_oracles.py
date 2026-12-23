"""Statistical and physical verification oracles for ``emulynx.surveys.lsst.PixelMeasurement``."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _image_fixtures import read_product, write_product
from _psf_fixtures import EllipticalPSFModel, NoisyEstimatedPSFModel
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.survey_info import SurveyInfo

from emulynx import GaussianPSFModel, StaticLightStage, VisitContext
from emulynx.components import build_component_table
from emulynx.images import CoaddTemplates, PerfectTemplates
from emulynx.images import _science as _science_mod
from emulynx.images._moments import detector_moments_to_sky, measure_adaptive_moments
from emulynx.images.psf import render_native_psf_stamp
from emulynx.sampler import FWHM_TO_SIGMA, rotate_tangent_to_frame, tangent_to_sky
from emulynx.surveys.lsst import PixelDetection, PixelMeasurement, ScienceAndDifference
from emulynx.workspace import PSFModel, Workspace

_PIXEL_SCALE: float = 0.2
_ORACLE_SURVEY_VALUES: dict[str, Any] = {
    "zp": 1.0,
    "sky_bg_e": 1000.0,
    "read_noise": 5.0,
    "dark_current": 0.0,
    "exptime": 30.0,
    "nexposure": 1,
    "zp_err_mag": 0.0,
}
_NEG_SURVEY_VALUES: dict[str, Any] = {
    **_ORACLE_SURVEY_VALUES,
    "zp": 0.05,
}
_SKY_DOM_SURVEY_VALUES: dict[str, Any] = {
    **_ORACLE_SURVEY_VALUES,
    "zp": 0.005,
    "sky_bg_e": 10000.0,
}
_SCENE_LIFETIMES: dict[str, str] = {
    "_coadd_template_cache": "scene",
    "_science_diff_cache": "scene",
}


def _psf_footprint(seeing: tuple[float, ...], pixel_scale: float = _PIXEL_SCALE) -> np.ndarray:
    """Compute Gaussian effective-area ``psf_footprint`` [px^2] from FWHM [arcsec]."""
    return np.asarray(GAUSS_EFF_AREA2FWHM_SQ * (np.asarray(seeing, float) / pixel_scale) ** 2, float)


def _approx_bg_fluxerr(bg_var: float, psf_sigma_arcsec: float, pixel_scale: float = _PIXEL_SCALE) -> float:
    """Estimate background-dominated Gaussian PSF-photometry flux error [nJy]."""
    return math.sqrt(bg_var * 4.0 * math.pi * (psf_sigma_arcsec / pixel_scale) ** 2)


def _psf_stamp_bg_fluxerr(psf: PSFModel, obs_idx: int, bg_var: float, *, rotation: float = 0.0) -> float:
    """Compute exact background-dominated single-source PSF-photometry flux error [nJy]."""
    stamp = render_native_psf_stamp(psf, obs_idx, _PIXEL_SCALE, rotation=rotation)
    return math.sqrt(bg_var / float(np.sum(stamp * stamp)))


def _tangent_grid_offsets(grid_n: int, spacing_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened centered ``(gx, gy)`` tangent offsets [arcsec] for a square lattice."""
    off = (np.arange(grid_n, dtype=np.float64) - 0.5 * (grid_n - 1)) * spacing_px * _PIXEL_SCALE
    gy, gx = np.meshgrid(off, off, indexing="ij")
    return gx.ravel(), gy.ravel()


def _moments_pa_deg(ixx: float, iyy: float, ixy: float) -> float:
    """Return celestial East-of-North major-axis position angle [deg] from second moments."""
    return 0.5 * math.degrees(math.atan2(2.0 * ixy, iyy - ixx))


def _pa_diff_deg(a: float, b: float) -> float:
    """Return smallest angular difference between two position angles modulo 180 deg."""
    diff = abs(a - b) % 180.0
    return min(diff, 180.0 - diff)


def _build_candidates_frame(ras: np.ndarray, decs: np.ndarray, obs_idx: int) -> pd.DataFrame:
    """Build a canonical ``candidates`` DataFrame anchoring footprints on ``(ras, decs)``."""
    n = len(ras)
    z = np.zeros(n, dtype=np.int64)
    return pd.DataFrame(
        {
            "scene_id": z,
            "obs_idx": np.full(n, obs_idx, dtype=np.int64),
            "ra": np.asarray(ras, dtype=np.float64),
            "dec": np.asarray(decs, dtype=np.float64),
            "snr_perfect": np.full(n, 25.0, dtype=np.float64),
            "_draw_cell_i": z,
            "_draw_cell_j": z,
            "_draw_slot": np.arange(n, dtype=np.int64),
        }
    )


def _reduced_chi2_values(meas: pd.DataFrame) -> np.ndarray:
    """Validate non-null ``psf_ndata > 3`` and return ``psf_chi2 / (psf_ndata - 3)``."""
    assert meas["psf_ndata"].dtype == pd.Int32Dtype()
    assert bool(meas["psf_ndata"].notna().all())
    assert bool((meas["psf_ndata"] > 3).all())
    chi2 = meas["psf_chi2"].to_numpy(dtype=np.float64)
    ndata = meas["psf_ndata"].to_numpy(dtype=np.int64)
    assert bool(np.all(np.isfinite(chi2)))
    return np.asarray(chi2 / (ndata - 3), dtype=np.float64)


def _run_pixel_visit_pipeline(
    info: SurveyInfo,
    rows: list[dict[str, Any]],
    cand_ras: np.ndarray,
    cand_decs: np.ndarray,
    *,
    obs_idx: int,
    mjd: float,
    rotation: float,
    template_stage: Any,
    do_decorrelation: bool,
    deblend: bool = False,
    psf: PSFModel | None = None,
    seed: int = 101,
    stamp_size: int = 51,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    make_lsst_visit: Callable[..., VisitContext],
) -> tuple[pd.DataFrame, pd.DataFrame, Any, Any, Any]:
    """Run template, science/diff, detection, and measurement stages for one visit."""
    comp = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    work = make_workspace(
        components=comp,
        survey_info=info,
        extra_lifetimes=_SCENE_LIFETIMES,
        stamp_size=stamp_size,
        seed=seed,
    )
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=0)
    if psf is not None:
        write_product(work, 0, "psf", psf)
    work._set_visit(make_lsst_visit(obs_idx=obs_idx, mjd=mjd, pixel_scale=_PIXEL_SCALE, rotation=rotation))
    run_stage_in_workspace(work, template_stage, stage_idx=1)
    diff_stage = ScienceAndDifference(
        astrometric_error=0.0,
        flux_scale_error=0.0,
        do_decorrelation=do_decorrelation,
    )
    run_stage_in_workspace(work, diff_stage, stage_idx=2)
    write_product(work, 2, "candidates", _build_candidates_frame(cand_ras, cand_decs, obs_idx))
    run_stage_in_workspace(work, PixelDetection(deblend=deblend), stage_idx=3)
    det_out = read_product(work, "detections", stage_idx=4).copy(deep=True)
    run_stage_in_workspace(work, PixelMeasurement(), stage_idx=4)
    meas_out = read_product(work, "detections", stage_idx=5).copy(deep=True)
    diff_plane = read_product(work, "difference_image", stage_idx=5)
    sci_plane = read_product(work, "science_image", stage_idx=5)
    wt_plane = read_product(work, "warped_template", stage_idx=5)
    return det_out, meas_out, diff_plane, sci_plane, wt_plane


def test_decorrelated_coadd_reduced_chi2_band_oracle(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_lsst_visit: Callable[..., VisitContext],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Mean reduced PSF chi2 on >=100 rotated decorrelated detections falls in the L3^2 band."""
    seeing = (0.9, 0.9)
    rotation = 35.0
    sky_bg_e = (4000.0, 1000.0)
    info = make_lsst_survey(
        filters=("r", "r"),
        times=(60000.0, 60001.0),
        seeing=seeing,
        psf_footprint=_psf_footprint(seeing),
        pixel_scale=_PIXEL_SCALE,
        survey_values={k: v for k, v in _NEG_SURVEY_VALUES.items() if k != "sky_bg_e"},
        extra_cols={"rotation": (0.0, rotation), "sky_bg_e": sky_bg_e},
    )
    grid_n, spacing_px = 11, 36.3
    n_src = grid_n * grid_n
    det_x, det_y = _tangent_grid_offsets(grid_n, spacing_px)
    sky_x, sky_y = rotate_tangent_to_frame(det_x, det_y, -rotation)
    ras, decs = tangent_to_sky(sky_x, sky_y, 180.0, 0.0)

    zp = float(_NEG_SURVEY_VALUES["zp"])
    bg_var_tot = (sky_bg_e[0] + sky_bg_e[1] + 50.0) * (zp * zp)
    flux_25 = 25.0 * _approx_bg_fluxerr(bg_var_tot, seeing[1] * FWHM_TO_SIGMA)
    rows = [
        comp_row(
            k,
            float(ras[k]),
            float(decs[k]),
            lc=[obs_dict(0, 60000.0, 0.0, "r"), obs_dict(1, 60001.0, flux_25, "r")],
        )
        for k in range(n_src)
    ]
    _, meas, diff_plane, sci_plane, wt_plane = _run_pixel_visit_pipeline(
        info,
        rows,
        ras,
        decs,
        obs_idx=1,
        mjd=60001.0,
        rotation=rotation,
        template_stage=CoaddTemplates(min_visits=1),
        do_decorrelation=True,
        seed=301,
        make_workspace=make_workspace,
        run_stage_in_workspace=run_stage_in_workspace,
        make_nested_frame=make_nested_frame,
        make_lsst_visit=make_lsst_visit,
    )
    assert len(meas) == n_src and len(meas) >= 100
    assert diff_plane.rotation == pytest.approx(rotation)
    chi2_nu = _reduced_chi2_values(meas)
    s = float(sci_plane.bg_variance)
    t = float(wt_plane.bg_variance)
    t_k2 = float(diff_plane.bg_variance) - s
    assert s > 0.0 and t > 0.0 and t_k2 > 0.0
    k_eff = math.sqrt(t_k2 / t)
    assert 0.95 < k_eff < 1.05
    lo_bound = (s + 0.6 * t * k_eff * k_eff) / (s + t * k_eff * k_eff)
    assert 0.60 < lo_bound < 0.85
    mean_chi2_nu = float(np.mean(chi2_nu))
    assert lo_bound - 0.08 <= mean_chi2_nu <= 1.0 + 0.08
    median_psf_snr = float(np.median(meas["flux"].to_numpy(float) / meas["fluxerr"].to_numpy(float)))
    assert 20.0 <= median_psf_snr <= 30.0


def _run_blend_chi2_check(
    make_lsst_survey: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    common_kw: dict[str, Any],
    gx: np.ndarray,
    gy: np.ndarray,
    ras_i: np.ndarray,
    decs_i: np.ndarray,
    bg_var: float,
) -> None:
    """Assert 2-sigma equal-flux blend pairs elevate reduced PSF chi2 by >0.5 over controls."""
    # seeing=0.6 keeps PSF_SUPPORT_SIGMA_MULTIPLIER=6 (+1 pad) stamp ndata=361 so E[delta chi2_nu] > 0.6.
    seeing_b = (0.6,)
    sigma_psf = seeing_b[0] * FWHM_TO_SIGMA
    info_b = make_lsst_survey(
        filters=("r",),
        times=(60000.0,),
        seeing=seeing_b,
        psf_footprint=_psf_footprint(seeing_b),
        pixel_scale=_PIXEL_SCALE,
        survey_values=_SKY_DOM_SURVEY_VALUES,
    )
    fe1_b = _psf_stamp_bg_fluxerr(GaussianPSFModel(info_b.obstable), 0, bg_var)
    flux_30, flux_42 = 30.0 * fe1_b, 42.0 * fe1_b
    rows_b: list[dict[str, Any]] = []
    cand_ra_b: list[float] = []
    cand_dec_b: list[float] = []
    for k in range(len(gx)):
        rl, dl = tangent_to_sky(float(gx[k]) - sigma_psf, float(gy[k]), 180.0, 0.0)
        rr, dr = tangent_to_sky(float(gx[k]) + sigma_psf, float(gy[k]), 180.0, 0.0)
        rows_b.append(comp_row(2 * k, float(rl), float(dl), lc=[obs_dict(0, 60000.0, flux_30, "r")]))
        rows_b.append(comp_row(2 * k + 1, float(rr), float(dr), lc=[obs_dict(0, 60000.0, flux_30, "r")]))
        cand_ra_b.extend((float(rl), float(rr)))
        cand_dec_b.extend((float(dl), float(dr)))
    rows_i = [
        comp_row(k, float(ras_i[k]), float(decs_i[k]), lc=[obs_dict(0, 60000.0, flux_42, "r")])
        for k in range(len(gx))
    ]
    _, meas_blend, _, _, _ = _run_pixel_visit_pipeline(
        info_b,
        rows_b,
        np.asarray(cand_ra_b, dtype=np.float64),
        np.asarray(cand_dec_b, dtype=np.float64),
        obs_idx=0,
        mjd=60000.0,
        rotation=0.0,
        template_stage=PerfectTemplates(),
        do_decorrelation=False,
        deblend=False,
        seed=401,
        **common_kw,
    )
    _, meas_iso, _, _, _ = _run_pixel_visit_pipeline(
        info_b,
        rows_i,
        ras_i,
        decs_i,
        obs_idx=0,
        mjd=60000.0,
        rotation=0.0,
        template_stage=PerfectTemplates(),
        do_decorrelation=False,
        deblend=False,
        seed=401,
        **common_kw,
    )
    assert len(meas_blend) == len(gx) and len(meas_iso) == len(gx)
    assert (
        38.0
        <= float(np.median(meas_iso["flux"].to_numpy(float) / meas_iso["fluxerr"].to_numpy(float)))
        <= 45.0
    )
    assert (
        float(np.mean(_reduced_chi2_values(meas_blend)))
        > float(np.mean(_reduced_chi2_values(meas_iso))) + 0.5
    )


def _run_psf_mismatch_chi2_check(
    make_lsst_survey: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    common_kw: dict[str, Any],
    ras_i: np.ndarray,
    decs_i: np.ndarray,
    bg_var: float,
) -> None:
    """Assert elliptical/circular PSF mismatch elevates reduced PSF chi2 by >0.5 over controls."""
    # At ndata=529 (6*sigma + 1 pad), SNR~40 yields E[delta chi2_nu] ~ 0.41; SNR~50 clears +0.5 cleanly.
    sigma_x, sigma_y = 0.20, 0.45
    sigma_eq = math.sqrt(sigma_x * sigma_y)
    seeing_m = (sigma_eq / FWHM_TO_SIGMA,)
    info_m = make_lsst_survey(
        filters=("r",),
        times=(60000.0,),
        seeing=seeing_m,
        psf_footprint=_psf_footprint(seeing_m),
        pixel_scale=_PIXEL_SCALE,
        survey_values=_SKY_DOM_SURVEY_VALUES,
        extra_cols={"rotation": (25.0,)},
    )
    true_psf = EllipticalPSFModel(info_m.obstable, sigma_x_arcsec=sigma_x, sigma_y_arcsec=sigma_y)
    est_psf = GaussianPSFModel(info_m.obstable)
    flux_50 = 50.0 * _psf_stamp_bg_fluxerr(true_psf, 0, bg_var, rotation=25.0)
    rows_m = [
        comp_row(k, float(ras_i[k]), float(decs_i[k]), lc=[obs_dict(0, 60000.0, flux_50, "r")])
        for k in range(len(ras_i))
    ]
    _, meas_mis, _, _, _ = _run_pixel_visit_pipeline(
        info_m,
        rows_m,
        ras_i,
        decs_i,
        obs_idx=0,
        mjd=60000.0,
        rotation=25.0,
        template_stage=PerfectTemplates(),
        do_decorrelation=False,
        psf=NoisyEstimatedPSFModel(true_psf, est_psf),
        seed=402,
        **common_kw,
    )
    _, meas_match, _, _, _ = _run_pixel_visit_pipeline(
        info_m,
        rows_m,
        ras_i,
        decs_i,
        obs_idx=0,
        mjd=60000.0,
        rotation=25.0,
        template_stage=PerfectTemplates(),
        do_decorrelation=False,
        psf=true_psf,
        seed=402,
        **common_kw,
    )
    assert len(meas_mis) == len(ras_i) and len(meas_match) == len(ras_i)
    match_snr = float(np.median(meas_match["flux"].to_numpy(float) / meas_match["fluxerr"].to_numpy(float)))
    assert 45.0 <= match_snr <= 55.0
    assert (
        float(np.mean(_reduced_chi2_values(meas_mis)))
        > float(np.mean(_reduced_chi2_values(meas_match))) + 0.5
    )


def test_chi2_elevation_on_resolved_blend_and_psf_mismatch(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_lsst_visit: Callable[..., VisitContext],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Reduced PSF chi2 elevates by >0.5 on both a 2-sigma blend and a shape-mismatched PSF."""
    common_kw: dict[str, Any] = {
        "make_workspace": make_workspace,
        "run_stage_in_workspace": run_stage_in_workspace,
        "make_nested_frame": make_nested_frame,
        "make_lsst_visit": make_lsst_visit,
    }
    zp = float(_SKY_DOM_SURVEY_VALUES["zp"])
    bg_var = (float(_SKY_DOM_SURVEY_VALUES["sky_bg_e"]) + 25.0) * (zp * zp)
    gx, gy = _tangent_grid_offsets(4, 35.0)
    ras_i, decs_i = tangent_to_sky(gx, gy, 180.0, 0.0)
    _run_blend_chi2_check(make_lsst_survey, comp_row, obs_dict, common_kw, gx, gy, ras_i, decs_i, bg_var)
    _run_psf_mismatch_chi2_check(make_lsst_survey, comp_row, obs_dict, common_kw, ras_i, decs_i, bg_var)


@pytest.mark.parametrize("rotation", [30.0, 90.0])
@pytest.mark.parametrize("noiseless", [True, False])
def test_rotated_anisotropic_celestial_moment_parity(
    rotation: float,
    noiseless: bool,
    monkeypatch: pytest.MonkeyPatch,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_lsst_visit: Callable[..., VisitContext],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Celestial second moments and PA match analytic and pixel-convolved PSF at 30 and 90 deg."""
    if noiseless:
        monkeypatch.setattr(
            _science_mod,
            "_draw_visit_unit_noise_grid",
            lambda *_a, rel_i_2d, **_kw: np.zeros(rel_i_2d.shape, dtype=np.float64),
        )
    sigma_x, sigma_y = 0.22, 0.44
    sigma_eq = math.sqrt(sigma_x * sigma_y)
    seeing = (sigma_eq / FWHM_TO_SIGMA,)
    info = make_lsst_survey(
        filters=("r",),
        times=(60000.0,),
        seeing=seeing,
        psf_footprint=_psf_footprint(seeing),
        pixel_scale=_PIXEL_SCALE,
        survey_values=_ORACLE_SURVEY_VALUES,
        extra_cols={"rotation": (rotation,)},
    )
    psf = EllipticalPSFModel(info.obstable, sigma_x_arcsec=sigma_x, sigma_y_arcsec=sigma_y)
    bg_var = (1000.0 + 25.0) * 1.0
    flux_hi = 500.0 * _approx_bg_fluxerr(bg_var, sigma_eq)
    ra_c, dec_c = np.array([180.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    _, meas, _, _, _ = _run_pixel_visit_pipeline(
        info,
        [comp_row(0, 180.0, 0.0, lc=[obs_dict(0, 60000.0, flux_hi, "r")])],
        ra_c,
        dec_c,
        obs_idx=0,
        mjd=60000.0,
        rotation=rotation,
        template_stage=PerfectTemplates(),
        do_decorrelation=False,
        psf=psf,
        seed=501 + int(rotation),
        make_workspace=make_workspace,
        run_stage_in_workspace=run_stage_in_workspace,
        make_nested_frame=make_nested_frame,
        make_lsst_visit=make_lsst_visit,
    )
    assert len(meas) == 1
    row = meas.iloc[0]
    ixx, iyy, ixy = float(row["ixx"]), float(row["iyy"]), float(row["ixy"])
    assert ixx > 0.0 and iyy > 0.0 and ixx * iyy > ixy * ixy

    analytic = psf.adaptive_moments(0)
    assert (float(row["ixx_psf"]), float(row["iyy_psf"]), float(row["ixy_psf"])) == pytest.approx(
        analytic, rel=1e-12, abs=1e-12
    )
    analytic_tol = (_PIXEL_SCALE * _PIXEL_SCALE) / 12.0 + 0.01
    for got, exp in zip((ixx, iyy, ixy), analytic, strict=True):
        assert abs(got - exp) <= analytic_tol

    psf_stamp = render_native_psf_stamp(psf, 0, _PIXEL_SCALE, rotation=rotation)
    _, _, ixx_f, iyy_f, ixy_f = measure_adaptive_moments(psf_stamp)
    ref_sky = detector_moments_to_sky(ixx_f, iyy_f, ixy_f, pixel_scale=_PIXEL_SCALE, rotation_deg=rotation)
    assert ixx == pytest.approx(ref_sky[0], rel=2e-2)
    assert iyy == pytest.approx(ref_sky[1], rel=2e-2)
    ixy_abs = 2e-2 * 0.5 * (ref_sky[0] + ref_sky[1]) if abs(ref_sky[2]) < 1e-12 else 0.0
    assert ixy == pytest.approx(ref_sky[2], rel=2e-2, abs=ixy_abs)
    assert _pa_diff_deg(_moments_pa_deg(ixx, iyy, ixy), _moments_pa_deg(*analytic)) < 2.0


def test_negative_detection_end_to_end_measurement_oracle(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_lsst_visit: Callable[..., VisitContext],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Negative detection preserves positive SNR, triad fluxes, positive-def moments, and sky errors."""
    seeing = (0.8, 0.85)
    rotation = 30.0
    info = make_lsst_survey(
        filters=("r", "r"),
        times=(60000.0, 60001.0),
        seeing=seeing,
        psf_footprint=_psf_footprint(seeing),
        pixel_scale=_PIXEL_SCALE,
        survey_values=_NEG_SURVEY_VALUES,
        extra_cols={"rotation": (0.0, rotation)},
    )
    ra_c, dec_c = np.array([180.0], dtype=np.float64), np.array([0.0], dtype=np.float64)
    det_out, meas_out, _, _, _ = _run_pixel_visit_pipeline(
        info,
        [
            comp_row(
                0,
                180.0,
                0.0,
                lc=[obs_dict(0, 60000.0, 5000.0, "r"), obs_dict(1, 60001.0, 1500.0, "r")],
            )
        ],
        ra_c,
        dec_c,
        obs_idx=1,
        mjd=60001.0,
        rotation=rotation,
        template_stage=CoaddTemplates(min_visits=1),
        do_decorrelation=True,
        seed=601,
        make_workspace=make_workspace,
        run_stage_in_workspace=run_stage_in_workspace,
        make_nested_frame=make_nested_frame,
        make_lsst_visit=make_lsst_visit,
    )
    assert len(det_out) == 1 and len(meas_out) == 1
    det_row, row = det_out.iloc[0], meas_out.iloc[0]
    assert float(det_row["snr"]) > 0.0
    assert bool(det_row["_peak_is_negative"]) is True
    assert float(row["snr"]) == float(det_row["snr"]) and float(row["snr"]) > 0.0
    assert float(row["flux"]) == pytest.approx(-3500.0, rel=0.05)
    assert float(row["science_flux"]) == pytest.approx(1500.0, rel=0.08)
    assert float(row["template_flux"]) == pytest.approx(5000.0, rel=0.08)
    assert float(row["ap_flux"]) < 0.0

    assert bool(meas_out["psf_ndata"].notna().all()) and bool((meas_out["psf_ndata"] > 0).all())
    assert bool(meas_out["bbox_size"].notna().all()) and bool((meas_out["bbox_size"] > 0).all())
    ixx, iyy, ixy = float(row["ixx"]), float(row["iyy"]), float(row["ixy"])
    ixx_psf, iyy_psf, ixy_psf = float(row["ixx_psf"]), float(row["iyy_psf"]), float(row["ixy_psf"])
    assert ixx > 0.0 and iyy > 0.0 and ixx * iyy > ixy * ixy
    tol = (_PIXEL_SCALE * _PIXEL_SCALE) / 12.0 + 0.01
    assert abs(ixx - ixx_psf) <= tol
    assert abs(iyy - iyy_psf) <= tol
    assert abs(ixy - ixy_psf) <= tol
    assert math.isfinite(float(row["ra_err"])) and float(row["ra_err"]) > 0.0
    assert math.isfinite(float(row["dec_err"])) and float(row["dec_err"]) > 0.0
