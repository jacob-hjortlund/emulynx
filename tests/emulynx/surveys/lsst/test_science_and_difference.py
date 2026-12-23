"""Unit and E2E tests for ``emulynx.surveys.lsst.science_and_difference.ScienceAndDifference``."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _psf_fixtures import DipolePSFModel, EllipticalPSFModel, NoisyEstimatedPSFModel
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

import emulynx as elx
import emulynx.surveys.lsst as lsst
from emulynx import FriendsOfFriendsScenes, PSFStage, Stage, StaticLightStage, Workspace
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import partition_sky
from emulynx.images import CoaddTemplates, ImagePlane, PerfectTemplates, Template
from emulynx.images import ScienceAndDifference as BaseScienceAndDifference
from emulynx.images import _science as _science_mod
from emulynx.images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from emulynx.images.psf import render_native_psf_stamp
from emulynx.sampler import rotate_tangent_to_frame, tangent_to_sky
from emulynx.surveys.lsst import ScienceAndDifference
from emulynx.workspace import STANDARD_CORE_COLUMNS, VisitContext

_SCI_SURVEY_VALUES: dict[str, Any] = {
    "pixel_scale": 0.2,
    "zp": 2.0,
    "sky_bg_e": 500.0,
    "read_noise": 5.0,
    "dark_current": 0.0,
    "exptime": 30.0,
    "nexposure": 2,
    "zp_err_mag": 0.0,
}


def _psf_footprint(seeing: Sequence[float], pixel_scale: float = 0.2) -> np.ndarray:
    """Compute Gaussian effective-area ``psf_footprint`` [px^2] from FWHM [arcsec]."""
    return np.asarray(GAUSS_EFF_AREA2FWHM_SQ * (np.asarray(seeing, float) / pixel_scale) ** 2, float)


def test_lsst_science_and_difference_defaults_and_inheritance() -> None:
    """Verify exact LSST defaults, inheritance, and stateless stage attributes."""
    stage = ScienceAndDifference()
    assert lsst.ScienceAndDifference is ScienceAndDifference
    assert isinstance(stage, BaseScienceAndDifference)
    assert stage.params == {}
    assert stage.scope == "visit"
    assert stage.on_demand is True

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


def test_lsst_science_and_difference_forwards_validation() -> None:
    """Invalid overrides fail via ``BaseScienceAndDifference`` validation."""
    with pytest.raises(ValueError):
        ScienceAndDifference(astrometric_error=-0.01)


_COLLECTOR_COLS: tuple[tuple[str, type[Any]], ...] = (
    ("has_images", int),
    ("sci_sha", str),
    ("wt_sha", str),
    ("diff_sha", str),
    ("diff_var_sha", str),
    ("rotation", float),
    ("border_min", int),
    ("border_max", int),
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


def _scene_hash_map(catalog: Any) -> dict[tuple[float, float], list[tuple[Any, ...]]]:
    """Map each scene's ``(ra, dec)`` anchor to sorted per-visit image hash records."""
    cols = ("obs_idx", "has_images", "sci_sha", "wt_sha", "diff_sha", "diff_var_sha")
    out: dict[tuple[float, float], list[tuple[Any, ...]]] = {}
    for i in range(len(catalog)):
        key = (float(catalog["ra"].iloc[i]), float(catalog["dec"].iloc[i]))
        lc = catalog["lightcurve"].iloc[i].sort_values("obs_idx", kind="mergesort")
        out[key] = [tuple(row) for row in lc.loc[:, list(cols)].itertuples(index=False, name=None)]
    return out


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
    """Picklable visit collector recording image SHA-256 hashes, borders, and variance stats."""

    scope = "visit"
    reads = ("components", "history", "science_image", "warped_template", "difference_image")
    writes = ("detections", "objects")
    provides_columns = {p: STANDARD_CORE_COLUMNS[p] for p in ("detections", "objects")}
    columns = tuple(elx.ColumnSpec(name, "detection", dtype) for name, dtype in _COLLECTOR_COLS)

    def __init__(
        self,
        *,
        cutout_size: int = 0,
        detect_after_mjd: float = -math.inf,
        skip_mjd_range: tuple[float, float] | None = None,
    ) -> None:
        self.cutout_size = cutout_size
        self.detect_after_mjd = detect_after_mjd
        self.skip_mjd_range = skip_mjd_range

    def required_image_cutout_size(self, *, stamp_size: int) -> int:
        _ = stamp_size
        return self.cutout_size

    def run(self, work: Workspace) -> None:
        assert work.visit is not None
        mjd = float(work.visit.mjd)
        if mjd < self.detect_after_mjd:
            return
        if self.skip_mjd_range is not None and self.skip_mjd_range[0] <= mjd < self.skip_mjd_range[1]:
            return
        comp_df = work["components"].components
        # Anchor scene row on sorted (ra, dec) so reversed swapped-ID order stays bit-identical.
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
                "rotation": float(work.visit.rotation),
                "border_min": 0,
                "border_max": 0,
                "min_comp_margin": 0.0,
                "valid_h": 0,
                "valid_w": 0,
                "diff_max_abs": 0.0,
                "diff_var_min": 0.0,
                "all_finite": 1,
            }
        else:
            assert wt is not None and diff is not None and diff.variance is not None
            assert sci.shape == wt.shape == diff.shape
            assert sci.valid_bounds == wt.valid_bounds == diff.valid_bounds
            sci_wcs = (sci.ra0, sci.dec0, sci.rotation, sci.origin_i, sci.origin_j)
            for plane in (wt, diff):
                assert (plane.ra0, plane.dec0, plane.rotation, plane.origin_i, plane.origin_j) == sci_wcs
            assert diff.valid_bounds is not None
            j0, j1, i0, i1 = diff.valid_bounds
            ny, nx = diff.shape
            borders = (j0, ny - j1, i0, nx - i1)
            sl_j, sl_i = diff.valid_slices
            ci, cj = sci.sky_to_pixel(comp_df["ra"].to_numpy(float), comp_df["dec"].to_numpy(float))
            margin = float(np.min(np.minimum.reduce([cj - j0, (j1 - 1) - cj, ci - i0, (i1 - 1) - ci])))
            all_fin = int(
                all(
                    bool(np.all(np.isfinite(p.data)))
                    and p.variance is not None
                    and bool(np.all(np.isfinite(p.variance)))
                    for p in (sci, wt, diff)
                )
            )
            metrics = {
                "has_images": 1,
                "sci_sha": _sha256_valid(sci),
                "wt_sha": _sha256_valid(wt),
                "diff_sha": _sha256_valid(diff),
                "diff_var_sha": _sha256_valid(diff, variance=True),
                "rotation": float(diff.rotation),
                "border_min": int(min(borders)),
                "border_max": int(max(borders)),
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
    make_lsst_survey: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    spawn_pool: Any,
    assert_emulated_catalogs_equal: Any,
) -> None:
    """Bit-exact SHA-256 parity across multi-region spawn_pool and reversed swapped-ID order."""
    t0 = 60000.0
    # Place Scene A (HEALPix order-0 px 6) and Scene B (px 4) in separate regions, 2 components each.
    # Collector inspects pre-release r visit 0 (None), skips Y1 r visits 1-2 (feed DR1 coadd),
    # and inspects DR1 g (None) plus 3 rotated DR1 r visits (imaged).
    scene_a_times = [t0, t0 + 10.0, t0 + 20.0, t0 + 735.0, t0 + 740.0, t0 + 745.0, t0 + 750.0]
    scene_b_times = [t + 1.0 for t in scene_a_times]
    filters = ["r", "r", "r", "g", "r", "r", "r"] * 2
    info = make_lsst_survey(
        filters=filters,
        times=[*scene_a_times, *scene_b_times],
        seeing=[0.75, 0.85, 0.90, 0.80, 0.80, 0.95, 1.05] * 2,
        airmass=np.ones(14),
        survey_values=_SCI_SURVEY_VALUES,
        extra_cols={
            "ra": [180.0] * 7 + [10.0] * 7,
            "dec": [0.0] * 7 + [20.0] * 7,
            "rotation": [0.0, 37.0, 112.0, 0.0, 0.0, 37.0, 112.0] * 2,
        },
    )
    ra_a2, dec_a2 = tangent_to_sky(1.2, -0.8, 180.0, 0.0)
    ra_b2, dec_b2 = tangent_to_sky(-0.9, 1.1, 10.0, 20.0)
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
                2, 10.0, 20.0, [obs_dict(7 + i, scene_b_times[i], 320.0, filters[7 + i]) for i in range(7)]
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
        _ImageDiffCollector(skip_mjd_range=(t0 + 5.0, t0 + 700.0)),
    ]
    emu = elx.PipelineEmulator(stages, stamp_size=51)
    comp_tbl = elx.components.build_component_table({"SNIa": nf}, survey_idx=0)
    part = partition_sky(
        comp_tbl.components["ra"].to_numpy(dtype=np.float64),
        comp_tbl.components["dec"].to_numpy(dtype=np.float64),
        np.array([0, 0, 1, 1], dtype=np.int64),
        max_rows_per_region=emu.scene_stage.max_rows_per_region,
        margin=emu.scene_stage.margin,
        max_order=emu.scene_stage.max_order,
    )
    assert len(part.regions) >= 2

    em_kw: dict[str, Any] = {"rng": 17, "progress_bar": False}
    cat_ser = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert len(cat_ser) == 2
    for k in (0, 1):
        lc = cat_ser["lightcurve"].iloc[k]
        assert len(lc) == 5
        assert int((lc["has_images"] == 0).sum()) == 2
        imaged = lc.loc[lc["has_images"] == 1]
        assert len(imaged) == 3
        assert int(lc["all_finite"].min()) == 1
        assert float(imaged["diff_var_min"].min()) > 0.0
        assert float(imaged["diff_max_abs"].min()) > 0.0
        diff_hashes = imaged["diff_sha"].tolist()
        assert all(diff_hashes) and len(set(diff_hashes)) == 3

    cat_par = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, executor=spawn_pool, **em_kw)[
        "lsst"
    ]
    assert_emulated_catalogs_equal(cat_par, cat_ser)

    # Reverse row order AND swap Scene A IDs {0, 1} with Scene B IDs {2, 3}.
    nf_perm = nf.iloc[::-1].reset_index(drop=True)
    nf_perm["id"] = pd.Series([1, 0, 3, 2], dtype=pd.Int64Dtype())
    cat_perm = elx.emulate_products({"SNIa": nf_perm}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert _scene_hash_map(cat_perm) == _scene_hash_map(cat_ser)
    ser_ids = {int(v) for k in (0, 1) for v in cat_ser["truth"].iloc[k]["truth_id"].tolist()}
    perm_ids = {int(v) for k in (0, 1) for v in cat_perm["truth"].iloc[k]["truth_id"].tolist()}
    assert ser_ids == perm_ids == {0, 1, 2, 3}
    ser_by_ra = {round(float(cat_ser["ra"].iloc[k]), 3): cat_ser["truth"].iloc[k] for k in (0, 1)}
    perm_by_ra = {round(float(cat_perm["ra"].iloc[k]), 3): cat_perm["truth"].iloc[k] for k in (0, 1)}
    for ra_key in ser_by_ra:
        assert set(ser_by_ra[ra_key]["truth_id"].tolist()) != set(perm_by_ra[ra_key]["truth_id"].tolist())
    assert_emulated_catalogs_equal(cat_perm, cat_ser, ignore_object_id_and_order=True, ignore_truth_ids=True)


def test_lsst_science_and_difference_102px_cutout_expansion_e2e(
    make_lsst_survey: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
) -> None:
    """102 px cutout brackets FoF 14.42''/14.43'' bound, 25 px border, and 45 deg rotation."""
    times = [60000.0, 60010.0]
    info = make_lsst_survey(
        filters=("r", "r"),
        times=times,
        seeing=(0.8, 0.9),
        airmass=(1.0, 1.0),
        survey_values=_SCI_SURVEY_VALUES,
        extra_cols={"rotation": (0.0, 45.0)},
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
    emu_bad = elx.PipelineEmulator([FriendsOfFriendsScenes(interaction_radius=14.42), *tail], stamp_size=51)
    assert emu_bad.image_cutout_size == 102
    with pytest.raises(CompatibilityError, match="image_cutout_size=102"):
        emu_bad.check_compatibility(info)

    emu_ok = elx.PipelineEmulator([FriendsOfFriendsScenes(interaction_radius=14.43), *tail], stamp_size=51)
    emu_ok.check_compatibility(info)
    cat = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu_ok}, rng=3, progress_bar=False)[
        "lsst"
    ]
    row = cat["lightcurve"].iloc[0].loc[lambda df: df["has_images"] == 1].iloc[0]
    assert int(row["border_min"]) == 25 and int(row["border_max"]) == 25
    assert float(row["rotation"]) == pytest.approx(45.0)
    assert int(row["valid_w"]) >= 120 and int(row["valid_h"]) >= 120
    assert float(row["min_comp_margin"]) >= 60.0
    assert int(row["all_finite"]) == 1 and float(row["diff_var_min"]) > 0.0


def test_lsst_science_and_difference_anisotropic_and_noisy_psf_e2e(
    make_lsst_survey: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
) -> None:
    """Anisotropic dipole + noisy estimated PSF runs E2E with distinct residuals for match_estimated_psf."""
    times = [60000.0, 60010.0]
    info = make_lsst_survey(
        filters=("r", "r"),
        times=times,
        seeing=(0.8, 0.85),
        airmass=(1.0, 1.0),
        survey_values=_SCI_SURVEY_VALUES,
        extra_cols={"rotation": (0.0, 30.0)},
    )
    # Bright undetected flux on visit 0 seeds dipole signal into the coadd template for visit 1.
    nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(0, times[0], 5000.0, "r"), obs_dict(1, times[1], 500.0, "r")])]
    )
    results: dict[bool, pd.Series] = {}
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
        assert int(row["all_finite"]) == 1 and float(row["diff_var_min"]) > 0.0
    assert r_true["sci_sha"] == r_est["sci_sha"] and r_true["wt_sha"] == r_est["wt_sha"]
    assert r_true["diff_sha"] != r_est["diff_sha"]


def test_lsst_rotated_warped_noise_photometry_scatter(
    make_lsst_survey: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """1-visit rotated CoaddTemplates (t/s=1.0) matches PSF-photometry scatter on diff and wt."""
    seeing = (0.8, 1.0)
    info = make_lsst_survey(
        filters=("r", "r"),
        times=(60000.0, 60001.0),
        seeing=seeing,
        psf_footprint=_psf_footprint(seeing),
        survey_values=_SCI_SURVEY_VALUES,
        extra_cols={"rotation": (0.0, 35.0)},
    )
    comp = elx.components.build_component_table(
        {"SNIa": make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 0.0, "r")])])},
        survey_idx=0,
    )
    lifetimes = {"_coadd_template_cache": "scene", "_science_diff_cache": "scene"}
    t_coadd = CoaddTemplates(min_visits=1)
    s_lsst = ScienceAndDifference(astrometric_error=0.0, flux_scale_error=0.0)
    s_psf = render_native_psf_stamp(elx.GaussianPSFModel(info.obstable), 1, 0.2, rotation=35.0)
    ph = (s_psf.shape[0] - 1) // 2
    vc = VisitContext(1, 60001.0, "r", 0.2, 35.0, None, None)
    offsets = tuple((dy, dx) for dy in (-21, 0, 21) for dx in (-21, 0, 21))

    n_trials = 200
    diff_samples: list[float] = []
    wt_samples: list[float] = []
    diff_aps: list[tuple[np.ndarray, float]] = []
    wt_aps: list[tuple[np.ndarray, float]] = []
    for trial in range(n_trials):
        work = make_workspace(
            components=comp, survey_info=info, extra_lifetimes=lifetimes, stamp_size=51, seed=2000 + trial
        )
        run_stage_in_workspace(work, StaticLightStage(), stage_idx=0)
        work._set_visit(vc)
        run_stage_in_workspace(work, t_coadd, stage_idx=1)
        run_stage_in_workspace(work, s_lsst, stage_idx=2)
        with work._stage_scope(
            3,
            Stage(),
            reads=frozenset({"template", "warped_template", "difference_image"}),
            writes=frozenset(),
            nested_specs={},
        ):
            tmpl, wt, diff = work["template"], work["warped_template"], work["difference_image"]
        assert isinstance(tmpl, Template) and wt is not None and diff is not None
        assert wt.variance is not None and diff.variance is not None and diff.valid_bounds is not None
        cy, cx = diff.shape[0] // 2, diff.shape[1] // 2
        if trial == 0:
            assert tmpl.mean_variance > 0.0 and wt.bg_variance is not None and wt.bg_variance > 0.0
            assert wt.bg_variance == pytest.approx(tmpl.mean_variance, rel=1e-12)
            assert diff.rotation == pytest.approx(35.0)
            j0, j1, i0, i1 = diff.valid_bounds
            for dy, dx in offsets:
                y0, x0 = cy + dy - ph, cx + dx - ph
                assert y0 >= j0 and y0 + s_psf.shape[0] <= j1 and x0 >= i0 and x0 + s_psf.shape[1] <= i1
                for plane_var, aps in ((diff.variance, diff_aps), (wt.variance, wt_aps)):
                    pv = plane_var[y0 : y0 + s_psf.shape[0], x0 : x0 + s_psf.shape[1]]
                    w = s_psf / pv
                    denom = float(np.sum(s_psf * w))
                    aps.append((w / denom, 1.0 / denom))
            assert np.allclose([v for _, v in diff_aps], diff_aps[0][1], rtol=1e-12)
            assert np.allclose([v for _, v in wt_aps], wt_aps[0][1], rtol=1e-12)
        for (nwd, _), (nww, _), (dy, dx) in zip(diff_aps, wt_aps, offsets, strict=True):
            y0, x0 = cy + dy - ph, cx + dx - ph
            diff_samples.append(
                float(np.sum(diff.data[y0 : y0 + s_psf.shape[0], x0 : x0 + s_psf.shape[1]] * nwd))
            )
            wt_samples.append(
                float(np.sum(wt.data[y0 : y0 + s_psf.shape[0], x0 : x0 + s_psf.shape[1]] * nww))
            )

    assert float(np.var(diff_samples, ddof=1)) == pytest.approx(diff_aps[0][1], rel=0.12)
    assert float(np.var(wt_samples, ddof=1)) == pytest.approx(wt_aps[0][1], rel=0.12)


@pytest.mark.parametrize("rotation", [0.0, 37.0])
def test_lsst_faint_source_poisson_flux_noise_parity(
    rotation: float,
    make_lsst_survey: Callable[..., Any],
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """400 disjoint faint sources match PoissonFluxNoiseModel (2%) and recover noiseless flux."""
    flux_true, grid_n, spacing_px = 10.0, 20, 46
    n_trials = grid_n * grid_n
    info = make_lsst_survey(
        filters=("r",),
        times=(60000.0,),
        seeing=(1.6,),
        psf_footprint=_psf_footprint((1.6,)),
        survey_values=_SCI_SURVEY_VALUES,
        extra_cols={"rotation": (rotation,)},
    )
    # Place 20x20 faint sources on the rotated detector lattice (spacing > 45 px PSF stamp) in one visit.
    offsets_arcsec = (np.arange(grid_n, dtype=np.float64) - 0.5 * (grid_n - 1)) * spacing_px * 0.2
    det_y, det_x = np.meshgrid(offsets_arcsec, offsets_arcsec, indexing="ij")
    sky_x, sky_y = rotate_tangent_to_frame(det_x.ravel(), det_y.ravel(), -rotation)
    ras, decs = tangent_to_sky(sky_x, sky_y, 180.0, 0.0)
    rows = [
        comp_row(k, float(ras[k]), float(decs[k]), [obs_dict(0, 60000.0, flux_true, "r")])
        for k in range(n_trials)
    ]
    comp = elx.components.build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    lifetimes = {"_science_diff_cache": "scene"}
    t_perf = PerfectTemplates()
    s_lsst = ScienceAndDifference(astrometric_error=0.0, flux_scale_error=0.0)
    s_psf = render_native_psf_stamp(elx.GaussianPSFModel(info.obstable), 0, 0.2, rotation=rotation)
    ph = (s_psf.shape[0] - 1) // 2
    vc = VisitContext(0, 60000.0, "r", 0.2, rotation, None, None)

    work = make_workspace(
        components=comp, survey_info=info, extra_lifetimes=lifetimes, stamp_size=51, seed=42 + int(rotation)
    )
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=0)
    work._set_visit(vc)
    run_stage_in_workspace(work, t_perf, stage_idx=1)
    run_stage_in_workspace(work, s_lsst, stage_idx=2)
    with work._stage_scope(
        3, Stage(), reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
    ):
        diff = work["difference_image"]
    assert diff is not None and diff.variance is not None and diff.valid_bounds is not None
    j0, j1, i0, i1 = diff.valid_bounds
    pi, pj = diff.sky_to_pixel(ras, decs)
    flux_hats = np.empty(n_trials, dtype=np.float64)
    analytic_vars = np.empty(n_trials, dtype=np.float64)
    for k in range(n_trials):
        y0, x0 = int(round(float(pj[k]))) - ph, int(round(float(pi[k]))) - ph
        assert y0 >= j0 and y0 + s_psf.shape[0] <= j1 and x0 >= i0 and x0 + s_psf.shape[1] <= i1
        pd_ = diff.data[y0 : y0 + s_psf.shape[0], x0 : x0 + s_psf.shape[1]]
        pv_ = diff.variance[y0 : y0 + s_psf.shape[0], x0 : x0 + s_psf.shape[1]]
        w = s_psf / pv_
        denom = float(np.sum(s_psf * w))
        analytic_vars[k] = 1.0 / denom
        flux_hats[k] = float(np.sum(pd_ * w)) / denom

    assert np.allclose(analytic_vars, analytic_vars[0], rtol=1e-12)
    analytic_var = float(analytic_vars[0])
    analytic_std = math.sqrt(analytic_var)
    lcl_std = float(
        PoissonFluxNoiseModel().compute_flux_error(
            np.array([flux_true], dtype=np.float64),
            obs_table=info.obstable,
            indices=np.array([0], dtype=np.int64),
        )[0]
    )
    assert analytic_var == pytest.approx(lcl_std**2, rel=0.02)
    assert float(np.std(flux_hats, ddof=1)) == pytest.approx(
        analytic_std, rel=4.0 / math.sqrt(2.0 * (n_trials - 1))
    )
    assert abs(float(np.mean(flux_hats)) - flux_true) < 4.0 * analytic_std / math.sqrt(n_trials)

    # Separate noise-free draw verifies non-vacuous injected source flux recovery.
    monkeypatch.setattr(
        _science_mod,
        "_draw_visit_unit_noise_grid",
        lambda *_a, rel_i_2d, **_kw: np.zeros(rel_i_2d.shape, dtype=np.float64),
    )
    comp_nf = elx.components.build_component_table(
        {"SNIa": make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, flux_true, "r")])])},
        survey_idx=0,
    )
    work_nf = make_workspace(
        components=comp_nf, survey_info=info, extra_lifetimes=lifetimes, stamp_size=51, seed=7
    )
    run_stage_in_workspace(work_nf, StaticLightStage(), stage_idx=0)
    work_nf._set_visit(vc)
    run_stage_in_workspace(work_nf, t_perf, stage_idx=1)
    run_stage_in_workspace(work_nf, s_lsst, stage_idx=2)
    with work_nf._stage_scope(
        3, Stage(), reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
    ):
        diff_nf = work_nf["difference_image"]
    assert diff_nf is not None and diff_nf.variance is not None
    ci_nf, cj_nf = diff_nf.sky_to_pixel(180.0, 0.0)
    y0_nf, x0_nf = int(round(float(cj_nf))) - ph, int(round(float(ci_nf))) - ph
    patch_nf = diff_nf.data[y0_nf : y0_nf + s_psf.shape[0], x0_nf : x0_nf + s_psf.shape[1]]
    var_nf = diff_nf.variance[y0_nf : y0_nf + s_psf.shape[0], x0_nf : x0_nf + s_psf.shape[1]]
    w_nf = s_psf / var_nf
    recovered_flux = float(np.sum(patch_nf * w_nf) / np.sum(s_psf * w_nf))
    assert recovered_flux == pytest.approx(flux_true, rel=1e-3)
