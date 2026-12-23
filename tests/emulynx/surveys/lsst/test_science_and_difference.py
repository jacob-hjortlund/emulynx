"""Unit and E2E tests for ``emulynx.surveys.lsst.science_and_difference.ScienceAndDifference``."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from images.conftest import DipolePSFModel, EllipticalPSFModel, NoisyEstimatedPSFModel
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

import emulynx as elx
import emulynx.surveys.lsst as lsst
from emulynx import (
    FriendsOfFriendsScenes,
    PSFStage,
    ScienceAndDifferenceStage,
    Stage,
    StaticLightStage,
    Workspace,
)
from emulynx.exceptions import CompatibilityError
from emulynx.images import CoaddTemplates, ImagePlane, PerfectTemplates
from emulynx.images import ScienceAndDifference as BaseScienceAndDifference
from emulynx.images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from emulynx.images.psf import render_native_psf_stamp
from emulynx.sampler import tangent_to_sky
from emulynx.surveys.lsst import ScienceAndDifference
from emulynx.workspace import STANDARD_CORE_COLUMNS, VisitContext


def test_lsst_science_and_difference_defaults_and_inheritance() -> None:
    """Verify exact LSST defaults, inheritance, and stateless stage attributes."""
    stage = ScienceAndDifference()
    assert lsst.ScienceAndDifference is ScienceAndDifference
    assert isinstance(stage, BaseScienceAndDifference)
    assert isinstance(stage, ScienceAndDifferenceStage)
    assert stage.params == {}
    assert stage.scope == "visit"
    assert stage.on_demand is True
    assert stage.reads == BaseScienceAndDifference.reads
    assert stage.writes == BaseScienceAndDifference.writes

    assert stage.alard_deg_gauss == (4, 2, 2)
    assert stage.alard_sig_gauss == (0.7, 1.5, 3.0)
    assert stage.alard_gauss_beta == 2.0
    assert stage.alard_min_sig == 0.7
    assert stage.alard_min_sig_deconv == 0.4
    assert stage.kernel_size_fwhm_scaling == 6.0
    assert stage.kernel_size_min == 21
    assert stage.kernel_size_max == 35
    assert stage.astrometric_error == DEFAULT_ASTROMETRIC_ERROR_ARCSEC == 0.010
    assert stage.flux_scale_error == 0.005
    assert stage.cell_size_px == DEFAULT_DETECTOR_CELL_PX == 4000
    assert stage.do_decorrelation is True
    assert stage.match_estimated_psf is False


def test_lsst_science_and_difference_overrides_all_parameters() -> None:
    """Verify every LSST default can be overridden cleanly, including sequence and array inputs."""
    stage = ScienceAndDifference(
        alard_deg_gauss=[3, 1],
        alard_sig_gauss=[0.8, 1.8],
        alard_gauss_beta=2.2,
        alard_min_sig=0.6,
        alard_min_sig_deconv=0.35,
        kernel_size_fwhm_scaling=5.5,
        kernel_size_min=19,
        kernel_size_max=31,
        astrometric_error=0.02,
        flux_scale_error=0.01,
        cell_size_px=2048,
        do_decorrelation=False,
        match_estimated_psf=True,
    )
    assert stage.alard_deg_gauss == (3, 1)
    assert stage.alard_sig_gauss == (0.8, 1.8)
    assert stage.alard_gauss_beta == 2.2
    assert stage.alard_min_sig == 0.6
    assert stage.alard_min_sig_deconv == 0.35
    assert stage.kernel_size_fwhm_scaling == 5.5
    assert stage.kernel_size_min == 19
    assert stage.kernel_size_max == 31
    assert stage.astrometric_error == 0.02
    assert stage.flux_scale_error == 0.01
    assert stage.cell_size_px == 2048
    assert stage.do_decorrelation is False
    assert stage.match_estimated_psf is True

    arr_stage = ScienceAndDifference(
        alard_deg_gauss=np.array([2, 1], dtype=np.int64),
        alard_sig_gauss=np.array([0.6, 1.4], dtype=np.float64),
    )
    assert arr_stage.alard_deg_gauss == (2, 1)
    assert arr_stage.alard_sig_gauss == (0.6, 1.4)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"astrometric_error": -0.01}, ValueError),
        ({"flux_scale_error": 0.2}, ValueError),
        ({"kernel_size_min": 20}, ValueError),
        ({"cell_size_px": 0}, ValueError),
        ({"do_decorrelation": 1}, TypeError),
    ],
)
def test_lsst_science_and_difference_forwards_validation(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    """Invalid overrides fail via ``BaseScienceAndDifference`` validation."""
    with pytest.raises(exc_type):
        ScienceAndDifference(**kwargs)  # type: ignore[arg-type]


_COLLECTOR_COLS: tuple[tuple[str, type[Any]], ...] = (
    ("has_images", int),
    ("sci_sha", str),
    ("wt_sha", str),
    ("diff_sha", str),
    ("diff_var_sha", str),
    ("min_comp_margin", float),
    ("valid_h", int),
    ("valid_w", int),
    ("diff_max_abs", float),
    ("diff_var_min", float),
    ("all_finite", int),
)


def _sha256_valid(plane: ImagePlane, *, variance: bool = False) -> str:
    """Return SHA-256 hex digest of contiguous ``float64`` bytes inside ``valid_bounds``."""
    arr = plane.variance if variance else plane.data
    assert arr is not None
    sl_j, sl_i = plane.valid_slices
    return hashlib.sha256(np.ascontiguousarray(arr[sl_j, sl_i], dtype=np.float64).tobytes()).hexdigest()


def _make_lsst_sci_survey(
    make_passbands: Callable[..., Any],
    *,
    ra: Sequence[float],
    dec: Sequence[float],
    times: Sequence[float],
    filters: Sequence[str],
    seeing: Sequence[float],
    rotation: Sequence[float],
    pixel_scale: float = 0.2,
    zp: float = 2.0,
    sky_bg_e: float = 500.0,
    read_noise: float = 5.0,
    dark_current: float = 0.0,
    exptime: float = 30.0,
    nexposure: int = 2,
    zp_err_mag: float = 0.0,
    include_psf_footprint: bool = False,
) -> SurveyInfo:
    """Build an LSST ``SurveyInfo`` carrying full pixel-variance and quality metadata."""
    n = len(times)
    seeing_arr = np.asarray(seeing, dtype=np.float64)
    data: dict[str, Any] = {
        "ra": np.asarray(ra, dtype=np.float64),
        "dec": np.asarray(dec, dtype=np.float64),
        "time": np.asarray(times, dtype=np.float64),
        "filter": list(filters),
        "seeing": seeing_arr,
        "airmass": np.ones(n, dtype=np.float64),
        "rotation": np.asarray(rotation, dtype=np.float64),
    }
    if include_psf_footprint:
        data["psf_footprint"] = GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / pixel_scale) ** 2
    obs = ObsTable(
        pd.DataFrame(data),
        radius=1.75,
        survey_name="lsst",
        pixel_scale=pixel_scale,
        zp=zp,
        sky_bg_e=sky_bg_e,
        read_noise=read_noise,
        dark_current=dark_current,
        exptime=exptime,
        nexposure=nexposure,
        zp_err_mag=zp_err_mag,
    )
    bands = tuple(dict.fromkeys(filters)) or ("r",)
    return SurveyInfo(
        obs,
        passbands=make_passbands(bands, survey="lsst"),
        noise_model=None,
        survey_name="lsst",
        validate=False,
    )


class _DualDipolePSFStage(PSFStage):
    """Picklable ``PSFStage`` seeding a dipole true PSF paired with a distinct estimated PSF."""

    def run(self, work: Workspace) -> None:
        obs = work.survey_info.obstable
        true_psf = DipolePSFModel(
            obs, sigma_arcsec=0.30, lobe_offset_arcsec=0.45, lobe_amp=0.30, neg_ring_amp=0.05
        )
        est_psf = EllipticalPSFModel(obs, sigma_x_arcsec=0.22, sigma_y_arcsec=0.55, fixed_half_width=12)
        work["psf"] = NoisyEstimatedPSFModel(true_psf, est_psf)


class _ImageDiffCollector(Stage):
    """Picklable visit collector recording image SHA-256 hashes, valid margins, and variance stats."""

    scope = "visit"
    reads = ("components", "history", "science_image", "warped_template", "difference_image")
    writes = ("detections", "objects")
    provides_columns = {p: STANDARD_CORE_COLUMNS[p] for p in ("detections", "objects")}
    columns = tuple(elx.ColumnSpec(name, "detection", dtype) for name, dtype in _COLLECTOR_COLS)

    def __init__(self, *, cutout_size: int = 0, detect_after_mjd: float = -math.inf) -> None:
        self.cutout_size = cutout_size
        self.detect_after_mjd = detect_after_mjd

    def required_image_cutout_size(self, *, stamp_size: int) -> int:
        _ = stamp_size
        return self.cutout_size

    def run(self, work: Workspace) -> None:
        assert work.visit is not None
        mjd = float(work.visit.mjd)
        if mjd < self.detect_after_mjd:
            return
        comp_df = work["components"].components
        # Anchor scene row on sorted (ra, dec) so reversed input order produces bit-identical output.
        ordered = comp_df.sort_values(["ra", "dec"], kind="mergesort")
        anchor_ra, anchor_dec = float(ordered["ra"].iloc[0]), float(ordered["dec"].iloc[0])
        sid = work.scene.scene_id
        sci, wt, diff = work["science_image"], work["warped_template"], work["difference_image"]
        if sci is None:
            assert wt is None and diff is None
            metrics: dict[str, Any] = {
                "has_images": 0,
                "sci_sha": "",
                "wt_sha": "",
                "diff_sha": "",
                "diff_var_sha": "",
                "min_comp_margin": 0.0,
                "valid_h": 0,
                "valid_w": 0,
                "diff_max_abs": 0.0,
                "diff_var_min": 0.0,
                "all_finite": 1,
            }
        else:
            assert wt is not None and diff is not None
            assert sci.shape == wt.shape == diff.shape
            assert sci.valid_bounds == wt.valid_bounds == diff.valid_bounds
            assert (sci.ra0, sci.dec0, sci.rotation, sci.origin_i, sci.origin_j) == (
                wt.ra0,
                wt.dec0,
                wt.rotation,
                wt.origin_i,
                wt.origin_j,
            )
            assert (sci.ra0, sci.dec0, sci.rotation, sci.origin_i, sci.origin_j) == (
                diff.ra0,
                diff.dec0,
                diff.rotation,
                diff.origin_i,
                diff.origin_j,
            )
            sl_j, sl_i = diff.valid_slices
            j0, j1, i0, i1 = (
                diff.valid_bounds if diff.valid_bounds is not None else (0, diff.shape[0], 0, diff.shape[1])
            )
            ci, cj = sci.sky_to_pixel(comp_df["ra"].to_numpy(float), comp_df["dec"].to_numpy(float))
            margin = float(np.min(np.minimum.reduce([cj - j0, (j1 - 1) - cj, ci - i0, (i1 - 1) - ci])))
            planes = (sci, wt, diff)
            all_fin = int(
                all(
                    bool(np.all(np.isfinite(p.data)))
                    and p.variance is not None
                    and bool(np.all(np.isfinite(p.variance)))
                    for p in planes
                )
            )
            assert diff.variance is not None
            metrics = {
                "has_images": 1,
                "sci_sha": _sha256_valid(sci),
                "wt_sha": _sha256_valid(wt),
                "diff_sha": _sha256_valid(diff),
                "diff_var_sha": _sha256_valid(diff, variance=True),
                "min_comp_margin": margin,
                "valid_h": int(j1 - j0),
                "valid_w": int(i1 - i0),
                "diff_max_abs": float(np.max(np.abs(diff.data[sl_j, sl_i]))),
                "diff_var_min": float(np.min(diff.variance[sl_j, sl_i])),
                "all_finite": all_fin,
            }
        det: dict[str, Any] = {c: [0.0] for c in STANDARD_CORE_COLUMNS["detections"][2:-1]}
        det |= {"scene_id": [sid], "obs_idx": [work.visit.obs_idx], "ra": [anchor_ra], "dec": [anchor_dec]}
        det |= {"flux": [metrics["diff_max_abs"]], "local_object_id": pd.Series([0], dtype="Int64")}
        det |= {k: [v] for k, v in metrics.items()}
        work["detections"] = pd.DataFrame(det)
        obj_v = (sid, 0, anchor_ra, anchor_dec, 0.0, 0.0, work["history"].n_detections + 1, mjd, mjd)
        work["objects"] = pd.DataFrame(
            {k: [v] for k, v in zip(STANDARD_CORE_COLUMNS["objects"], obj_v, strict=True)}
        )


def test_lsst_science_and_difference_spawn_pool_determinism(
    make_passbands: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    spawn_pool: Any,
    assert_emulated_catalogs_equal: Any,
) -> None:
    """Bit-exact SHA-256 parity across serial, spawn_pool, and reversed multi-component input order."""
    t0 = 60000.0
    # Two separated scenes, each with two FoF-linked components (< 10 arcsec) and rotated visits.
    # Pre-DR1 r visits remain undetected so DR1 r visits build coadds; DR1 g visits have no template (None).
    scene_a_times = [t0, t0 + 10.0, t0 + 20.0, t0 + 735.0, t0 + 740.0, t0 + 745.0, t0 + 750.0]
    scene_b_times = [t + 1.0 for t in scene_a_times]
    filters = ["r", "r", "r", "g", "r", "r", "r"] * 2
    rots = [0.0, 37.0, 112.0, 0.0, 0.0, 37.0, 112.0] * 2
    info = _make_lsst_sci_survey(
        make_passbands,
        ra=[180.0] * 7 + [190.0] * 7,
        dec=[0.0] * 7 + [5.0] * 7,
        times=[*scene_a_times, *scene_b_times],
        filters=filters,
        seeing=[0.75, 0.85, 0.90, 0.80, 0.80, 0.95, 1.05] * 2,
        rotation=rots,
    )
    ra_a2, dec_a2 = tangent_to_sky(1.2, -0.8, 180.0, 0.0)
    ra_b2, dec_b2 = tangent_to_sky(-0.9, 1.1, 190.0, 5.0)
    nf = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(i, scene_a_times[i], 400.0, filters[i]) for i in range(7)]),
            comp_row(
                1,
                float(ra_a2),
                float(dec_a2),
                [obs_dict(i, scene_a_times[i], 250.0, filters[i]) for i in range(7)],
            ),
            comp_row(
                2, 190.0, 5.0, [obs_dict(7 + i, scene_b_times[i], 320.0, filters[7 + i]) for i in range(7)]
            ),
            comp_row(
                3,
                float(ra_b2),
                float(dec_b2),
                [obs_dict(7 + i, scene_b_times[i], 180.0, filters[7 + i]) for i in range(7)],
            ),
        ]
    )
    stages = [
        FriendsOfFriendsScenes(interaction_radius=10.0),
        PSFStage(),
        StaticLightStage(),
        lsst.Templates(),
        ScienceAndDifference(),
        _ImageDiffCollector(detect_after_mjd=60700.0),
    ]
    emu = elx.PipelineEmulator(stages, stamp_size=51)
    em_kw: dict[str, Any] = {"rng": 17, "progress_bar": False}
    cat_ser = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert len(cat_ser) == 2
    for k in (0, 1):
        lc = cat_ser["lightcurve"].iloc[k]
        assert 0 in lc["has_images"].tolist() and 1 in lc["has_images"].tolist()
        assert int(lc["all_finite"].min()) == 1
        assert float(lc.loc[lc["has_images"] == 1, "diff_var_min"].min()) >= 0.0
    cat_par = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, executor=spawn_pool, **em_kw)[
        "lsst"
    ]
    assert_emulated_catalogs_equal(cat_par, cat_ser)
    nf_rev = nf.iloc[::-1].reset_index(drop=True)
    cat_rev = elx.emulate_products({"SNIa": nf_rev}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert_emulated_catalogs_equal(cat_rev, cat_ser, ignore_object_id_and_order=True)


def test_lsst_science_and_difference_102px_cutout_expansion_e2e(
    make_passbands: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
) -> None:
    """102 px cutout enforces FoF 14.43'' bound and gives >= 60 px valid margin at 45 deg rotation."""
    times = [60000.0, 60010.0]
    info = _make_lsst_sci_survey(
        make_passbands,
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        times=times,
        filters=["r", "r"],
        seeing=[0.8, 0.9],
        rotation=[0.0, 45.0],
    )
    ra2, dec2 = tangent_to_sky(2.0, -1.5, 180.0, 0.0)
    nf = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(i, times[i], 300.0, "r") for i in range(2)]),
            comp_row(1, float(ra2), float(dec2), [obs_dict(i, times[i], 200.0, "r") for i in range(2)]),
        ]
    )
    tail = [
        PSFStage(),
        StaticLightStage(),
        lsst.Templates(),
        ScienceAndDifference(),
        _ImageDiffCollector(cutout_size=102, detect_after_mjd=60005.0),
    ]
    emu_bad = elx.PipelineEmulator([FriendsOfFriendsScenes(interaction_radius=10.0), *tail], stamp_size=51)
    assert emu_bad.image_cutout_size == 102
    with pytest.raises(CompatibilityError, match="102"):
        emu_bad.check_compatibility(info)

    emu_ok = elx.PipelineEmulator([FriendsOfFriendsScenes(interaction_radius=15.0), *tail], stamp_size=51)
    emu_ok.check_compatibility(info)
    cat = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu_ok}, rng=3, progress_bar=False)[
        "lsst"
    ]
    lc = cat["lightcurve"].iloc[0]
    row = lc.loc[lc["has_images"] == 1].iloc[0]
    assert int(row["valid_w"]) >= 120 and int(row["valid_h"]) >= 120
    assert float(row["min_comp_margin"]) >= 60.0
    assert int(row["all_finite"]) == 1 and float(row["diff_var_min"]) >= 0.0


def test_lsst_science_and_difference_anisotropic_and_noisy_psf_e2e(
    make_passbands: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
) -> None:
    """Anisotropic dipole + noisy estimated PSF runs E2E with distinct residuals for match_estimated_psf."""
    times = [60000.0, 60010.0]
    info = _make_lsst_sci_survey(
        make_passbands,
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        times=times,
        filters=["r", "r"],
        seeing=[0.8, 0.85],
        rotation=[0.0, 30.0],
    )
    # Bright undetected flux on visit 0 seeds dipole signal into the coadd template for visit 1.
    nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(0, times[0], 5000.0, "r"), obs_dict(1, times[1], 500.0, "r")])]
    )
    results: dict[bool, pd.DataFrame] = {}
    for match_est in (False, True):
        stages = [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            _DualDipolePSFStage(),
            StaticLightStage(),
            lsst.Templates(),
            ScienceAndDifference(match_estimated_psf=match_est),
            _ImageDiffCollector(detect_after_mjd=60005.0),
        ]
        emu = elx.PipelineEmulator(stages, stamp_size=51)
        cat = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, rng=5, progress_bar=False)[
            "lsst"
        ]
        results[match_est] = cat["lightcurve"].iloc[0].loc[lambda df: df["has_images"] == 1].iloc[0]
    r_true, r_est = results[False], results[True]
    for row in (r_true, r_est):
        assert int(row["all_finite"]) == 1 and float(row["diff_var_min"]) >= 0.0
    assert r_true["sci_sha"] == r_est["sci_sha"] and r_true["wt_sha"] == r_est["wt_sha"]
    assert r_true["diff_sha"] != r_est["diff_sha"]
    assert float(r_true["diff_max_abs"]) != pytest.approx(float(r_est["diff_max_abs"]), rel=1e-6)


def _run_rotated_warped_noise_scatter(
    make_passbands: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> tuple[float, float]:
    """Measure empirical and modeled PSF-photometry variance for rotated CoaddTemplates."""
    info_w = _make_lsst_sci_survey(
        make_passbands,
        ra=[180.0] * 5,
        dec=[0.0] * 5,
        times=[60000.0 + i for i in range(5)],
        filters=["r"] * 5,
        seeing=[0.8, 0.8, 0.8, 0.8, 1.0],
        rotation=[0.0, 0.0, 0.0, 0.0, 35.0],
        include_psf_footprint=True,
    )
    comp_w = elx.components.build_component_table(
        {"SNIa": make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 0.0, "r")])])},
        survey_idx=0,
    )
    lifetimes = {"_coadd_template_cache": "scene", "_science_diff_cache": "scene"}
    t_coadd = CoaddTemplates(min_visits=1)
    s_lsst = ScienceAndDifference(astrometric_error=0.0, flux_scale_error=0.0)
    s_psf_w = render_native_psf_stamp(elx.GaussianPSFModel(info_w.obstable), 4, 0.2, rotation=35.0)
    ph_w = (s_psf_w.shape[0] - 1) // 2
    vc_w = VisitContext(4, 60004.0, "r", 0.2, 35.0, None, None)
    offsets = tuple((dy, dx) for dy in (-21, 0, 21) for dx in (-21, 0, 21))

    samples_w: list[float] = []
    apertures: list[tuple[np.ndarray, float]] = []
    for trial in range(100):
        work = make_workspace(
            components=comp_w, survey_info=info_w, extra_lifetimes=lifetimes, stamp_size=51, seed=2000 + trial
        )
        run_stage_in_workspace(work, StaticLightStage(), stage_idx=0)
        work._set_visit(vc_w)
        run_stage_in_workspace(work, t_coadd, stage_idx=1)
        run_stage_in_workspace(work, s_lsst, stage_idx=2)
        with work._stage_scope(
            3, Stage(), reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
        ):
            diff = work["difference_image"]
        assert diff is not None and diff.variance is not None
        cy, cx = diff.shape[0] // 2, diff.shape[1] // 2
        if trial == 0:
            vb = diff.valid_bounds
            j0, j1, i0, i1 = vb if vb is not None else (0, diff.shape[0], 0, diff.shape[1])
            for dy, dx in offsets:
                y0, x0 = cy + dy - ph_w, cx + dx - ph_w
                assert y0 >= j0 and y0 + s_psf_w.shape[0] <= j1
                assert x0 >= i0 and x0 + s_psf_w.shape[1] <= i1
                patch_var = diff.variance[y0 : y0 + s_psf_w.shape[0], x0 : x0 + s_psf_w.shape[1]]
                wt_ap = s_psf_w / patch_var
                denom_ap = float(np.sum(s_psf_w * wt_ap))
                apertures.append((wt_ap / denom_ap, 1.0 / denom_ap))
        for (norm_wt, _), (dy, dx) in zip(apertures, offsets, strict=True):
            y0, x0 = cy + dy - ph_w, cx + dx - ph_w
            patch_d = diff.data[y0 : y0 + s_psf_w.shape[0], x0 : x0 + s_psf_w.shape[1]]
            samples_w.append(float(np.sum(patch_d * norm_wt)))
    return float(np.var(samples_w, ddof=1)), apertures[0][1]


def _run_faint_source_poisson_parity(
    make_passbands: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> tuple[float, float, float, float]:
    """Run faint isolated source through lsst.ScienceAndDifference vs PoissonFluxNoiseModel."""
    flux_true, n_trials_f = 10.0, 200
    info_f = _make_lsst_sci_survey(
        make_passbands,
        ra=[180.0] * n_trials_f,
        dec=[0.0] * n_trials_f,
        times=[60000.0 + i for i in range(n_trials_f)],
        filters=["r"] * n_trials_f,
        seeing=[1.6] * n_trials_f,
        rotation=[35.0] * n_trials_f,
        include_psf_footprint=True,
    )
    lc_f = [obs_dict(i, 60000.0 + i, flux_true, "r") for i in range(n_trials_f)]
    comp_f = elx.components.build_component_table(
        {"SNIa": make_nested_frame([comp_row(0, 180.0, 0.0, lc_f)])}, survey_idx=0
    )
    lifetimes = {"_coadd_template_cache": "scene", "_science_diff_cache": "scene"}
    work_f = make_workspace(
        components=comp_f, survey_info=info_f, extra_lifetimes=lifetimes, stamp_size=51, seed=42
    )
    run_stage_in_workspace(work_f, StaticLightStage(), stage_idx=0)
    t_perf = PerfectTemplates()
    s_lsst = ScienceAndDifference(astrometric_error=0.0, flux_scale_error=0.0)
    s_psf_f = render_native_psf_stamp(elx.GaussianPSFModel(info_f.obstable), 0, 0.2, rotation=35.0)
    ph_f = (s_psf_f.shape[0] - 1) // 2
    flux_hats = np.empty(n_trials_f, dtype=np.float64)
    analytic_var_f = 0.0
    for obs_idx in range(n_trials_f):
        work_f._set_visit(VisitContext(obs_idx, 60000.0 + obs_idx, "r", 0.2, 35.0, None, None))
        run_stage_in_workspace(work_f, t_perf, stage_idx=1)
        run_stage_in_workspace(work_f, s_lsst, stage_idx=2)
        with work_f._stage_scope(
            3, Stage(), reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
        ):
            diff_f = work_f["difference_image"]
        assert diff_f is not None and diff_f.variance is not None
        pi_f, pj_f = diff_f.sky_to_pixel(180.0, 0.0)
        y0_f, x0_f = int(round(float(pj_f))) - ph_f, int(round(float(pi_f))) - ph_f
        patch_d = diff_f.data[y0_f : y0_f + s_psf_f.shape[0], x0_f : x0_f + s_psf_f.shape[1]]
        patch_v = diff_f.variance[y0_f : y0_f + s_psf_f.shape[0], x0_f : x0_f + s_psf_f.shape[1]]
        wt_f = s_psf_f / patch_v
        denom_f = float(np.sum(s_psf_f * wt_f))
        if obs_idx == 0:
            analytic_var_f = 1.0 / denom_f
        flux_hats[obs_idx] = float(np.sum(patch_d * wt_f)) / denom_f
    lcl_std = float(
        PoissonFluxNoiseModel().compute_flux_error(
            np.array([flux_true], dtype=np.float64),
            obs_table=info_f.obstable,
            indices=np.array([0], dtype=np.int64),
        )[0]
    )
    return analytic_var_f, float(np.std(flux_hats, ddof=1)), float(np.mean(flux_hats)) - flux_true, lcl_std


def test_lsst_rotated_warped_noise_photometry_scatter_and_faint_parity(
    make_passbands: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Rotated warped-noise scatter matches modeled variance (~15%) and faint source matches LCL (2%)."""
    emp_var_w, modeled_var_w = _run_rotated_warped_noise_scatter(
        make_passbands, make_nested_frame, comp_row, obs_dict, make_workspace, run_stage_in_workspace
    )
    assert emp_var_w == pytest.approx(modeled_var_w, rel=0.15)
    assert math.sqrt(emp_var_w) == pytest.approx(math.sqrt(modeled_var_w), rel=0.15)

    analytic_var_f, mc_std_f, mean_bias_f, lcl_std = _run_faint_source_poisson_parity(
        make_passbands, make_nested_frame, comp_row, obs_dict, make_workspace, run_stage_in_workspace
    )
    analytic_std_f = math.sqrt(analytic_var_f)
    assert analytic_var_f == pytest.approx(lcl_std**2, rel=0.02)
    assert analytic_std_f == pytest.approx(lcl_std, rel=0.02)
    assert mc_std_f == pytest.approx(analytic_std_f, rel=4.0 / math.sqrt(2.0 * 199))
    assert abs(mean_bias_f) < 4.0 * analytic_std_f / math.sqrt(200)
