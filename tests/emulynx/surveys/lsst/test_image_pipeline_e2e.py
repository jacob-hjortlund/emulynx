"""End-to-end milestone oracles for ``LSSTImageAlertEmulator`` and file-backed alert cutouts."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import hats
import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from _image_fixtures import make_gaussian_galaxy
from astropy import units as u
from astropy.io import fits
from astropy.nddata import CCDData, VarianceUncertainty
from hats.io.validation import is_valid_catalog
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.emulate import emulate_products
from emulynx.hats_io import partition_sky
from emulynx.images import (
    Gaussian,
    PerfectTemplates,
    StampCCDData,
    StampCutout,
    load_stamps,
    scene_grid_for,
)
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import sky_to_tangent
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import decode_object_id
from emulynx.stages import Stage, StaticLightStage
from emulynx.surveys.lsst import LSSTImageAlertEmulator
from emulynx.workspace import Workspace

from .test_science_and_difference import _SCI_SURVEY_VALUES

_PIXEL_SCALE = 0.2
_DET_FLOAT_COLS = (
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "ra_dec_cov",
    "flux",
    "fluxerr",
    "snr",
    "psf_chi2",
    "science_flux",
    "science_fluxerr",
    "template_flux",
    "template_fluxerr",
    "ap_flux",
    "ap_fluxerr",
    "ixx",
    "iyy",
    "ixy",
    "ixx_psf",
    "iyy_psf",
    "ixy_psf",
    "extendedness",
    "score",
)
_DET_INT_COLS = ("psf_ndata", "bbox_size", "stamp_id", "cutout_size")
_FORCED_FLOAT_COLS = (
    "forced_flux",
    "forced_fluxerr",
    "forced_science_flux",
    "forced_science_fluxerr",
)


class _FakeStaticLightStage(StaticLightStage):
    """Picklable StaticLightStage emitting a Gaussian FakeStaticLightPlane without [images] deps."""

    reads: tuple[str, ...] = ("components", "psf")

    def __init__(self, *, peak: float = 5e4, sigma: float = 0.8) -> None:
        self.peak = peak
        self.sigma = sigma

    def run(self, work: Workspace) -> None:
        """Write a noise-free Gaussian host plane centered at the scene tangent origin."""
        grid = scene_grid_for(work)
        work["static_light"] = make_gaussian_galaxy(grid, sigma=self.sigma, peak=self.peak, center=(0.0, 0.0))


def _make_e2e_lsst_survey(
    make_lsst_survey: Callable[..., SurveyInfo],
    *,
    times: Sequence[float],
    seeing: Sequence[float],
    rotations: Sequence[float],
    filters: Sequence[str] | None = None,
    airmass: Sequence[float] | None = None,
    ra_center: float = 180.0,
    dec_center: float = 0.0,
    pixel_scale: float = _PIXEL_SCALE,
) -> SurveyInfo:
    """Build an LSST SurveyInfo with Poisson noise, psf_footprint, airmass, and visit rotations."""
    n = len(times)
    seeing_arr = np.asarray(seeing, dtype=np.float64)
    rot_arr = np.asarray(rotations, dtype=np.float64)
    air_arr = np.ones(n, dtype=np.float64) if airmass is None else np.asarray(airmass, dtype=np.float64)
    flt = ("r",) * n if filters is None else tuple(filters)
    sv = dict(_SCI_SURVEY_VALUES)
    sv["pixel_scale"] = pixel_scale
    base = make_lsst_survey(
        filters=flt,
        times=times,
        seeing=seeing_arr,
        psf_footprint=GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / pixel_scale) ** 2,
        airmass=air_arr,
        pixel_scale=pixel_scale,
        survey_values=sv,
        extra_cols={
            "rotation": rot_arr,
            "ra": np.full(n, ra_center, dtype=np.float64),
            "dec": np.full(n, dec_center, dtype=np.float64),
        },
    )
    return SurveyInfo(
        base.obstable,
        passbands=base.passbands,
        noise_model=PoissonFluxNoiseModel(),
        survey_name="lsst",
        validate=False,
    )


def _hats_partition_paths(cat_dir: Path) -> list[Path]:
    """Return HATS partition Parquet paths sorted by ascending ``(order, pixel)``."""
    hcat = hats.read_hats(cat_dir)
    return [
        cat_dir
        / "dataset"
        / f"Norder={pix.order}"
        / f"Dir={pix.pixel // 10000 * 10000}"
        / f"Npix={pix.pixel}.parquet"
        for pix in sorted(hcat.get_healpix_pixels(), key=lambda p: (p.order, p.pixel))
    ]


def _read_nested_catalog(paths: Sequence[Path]) -> NestedFrame:
    """Read one or more Parquet partition files into a single NestedFrame."""
    frames = [npd.read_parquet(p) for p in paths]
    if len(frames) == 1:
        return frames[0]
    return NestedFrame(pd.concat(frames, ignore_index=True))


def _assert_cutouts_bit_equal(left: dict[int, StampCutout], right: dict[int, StampCutout]) -> None:
    """Assert two ordered StampCutout dicts share exact keys, metadata, and bit-identical arrays."""
    assert list(left.keys()) == list(right.keys())
    for sid, a in left.items():
        b = right[sid]
        assert (a.stamp_id, a.object_id, a.obs_idx, a.is_detection, a.cutout_size) == (
            b.stamp_id,
            b.object_id,
            b.obs_idx,
            b.is_detection,
            b.cutout_size,
        )
        assert (a.ra, a.dec, a.crpix_x, a.crpix_y, a.rotpa) == (b.ra, b.dec, b.crpix_x, b.crpix_y, b.rotpa)
        for field in (
            "science",
            "science_var",
            "template",
            "template_var",
            "difference",
            "difference_var",
            "science_psf",
            "template_psf",
            "cd",
        ):
            assert np.array_equal(getattr(a, field), getattr(b, field)), (
                f"stamp_id={sid} field {field!r} mismatch"
            )


def _catalog_stamp_pairs(cat: NestedFrame) -> set[tuple[int, int]]:
    """Collect all non-null ``(object_id, stamp_id)`` pairs from an emulated catalog."""
    pairs: set[tuple[int, int]] = set()
    for i in range(len(cat)):
        oid = int(cat["object_id"].iloc[i])
        lc = cat["lightcurve"].iloc[i]
        for sid in lc["stamp_id"]:
            if pd.notna(sid):
                pairs.add((oid, int(sid)))
    return pairs


def _verify_fits_roundtrip(
    trip: StampCCDData, cut: StampCutout, expected_rotpa: float, tmp_dir: Path
) -> None:
    """Verify all three CCDData planes round-trip through FITS with zero warnings or mask HDUs."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    w = cut.cutout_size
    sample_u = np.array([0.0, w - 1.0, 0.5 * (w - 1.0)])
    sample_v = np.array([0.0, w - 1.0, 0.5 * (w - 1.0)])
    planes = (
        ("science", trip.science, cut.science, cut.science_var, cut.science_psf),
        ("template", trip.template, cut.template, cut.template_var, cut.template_psf),
        ("difference", trip.difference, cut.difference, cut.difference_var, cut.science_psf),
    )
    for label, ccd, exp_data, exp_var, exp_psf in planes:
        assert ccd.unit == u.nJy and isinstance(ccd.uncertainty, VarianceUncertainty)
        assert ccd.uncertainty.unit == u.nJy**2 and ccd.flags is None and ccd.mask is None
        assert isinstance(ccd.header["ROTPA"], float)
        assert ccd.header["ROTPA"] == pytest.approx(expected_rotpa)
        assert np.array_equal(ccd.data, exp_data)
        assert np.array_equal(ccd.uncertainty.array, exp_var)
        assert np.array_equal(ccd.psf, exp_psf)
        fits_path = tmp_dir / f"{label}.fits"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ccd.write(
                fits_path,
                format="fits",
                hdu_uncertainty="UNCERT",
                hdu_psf="PSFIMAGE",
                hdu_mask=None,
                hdu_flags=None,
            )
            with fits.open(fits_path) as hdul:
                assert [h.name for h in hdul] == ["PRIMARY", "UNCERT", "PSFIMAGE"]
            reloaded = CCDData.read(fits_path, hdu_uncertainty="UNCERT", hdu_psf="PSFIMAGE")
        assert reloaded.unit == u.nJy and isinstance(reloaded.uncertainty, VarianceUncertainty)
        assert reloaded.flags is None and reloaded.mask is None
        assert np.array_equal(reloaded.data, ccd.data)
        assert np.array_equal(reloaded.uncertainty.array, ccd.uncertainty.array)
        assert np.array_equal(reloaded.psf, ccd.psf)
        assert isinstance(reloaded.header["ROTPA"], float)
        assert reloaded.header["ROTPA"] == ccd.header["ROTPA"]
        orig_world = ccd.wcs.pixel_to_world(sample_u, sample_v)
        reload_world = reloaded.wcs.pixel_to_world(sample_u, sample_v)
        assert float(np.max(reload_world.separation(orig_world).arcsec)) < 1e-6


def test_e2e_light_none_and_static_light_with_cutouts_and_load_stamps(
    tmp_path: Path,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """Verify full APDB schema, truth expansion >51 px, cutouts/FITS round-trip, and static-light E2E."""
    times = (60000.0, 60005.0, 60010.0, 60015.0)
    rotations = (0.0, 35.0, 112.0, 20.0)
    survey = _make_e2e_lsst_survey(
        make_lsst_survey,
        times=times,
        seeing=(1.2, 0.75, 0.80, 0.75),
        rotations=rotations,
    )
    comp_ra = 180.0 + (36.0 * _PIXEL_SCALE) / 3600.0
    bridge_ra = 180.0 + (18.0 * _PIXEL_SCALE) / 3600.0
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, times[0], 5e6, "r"),
                    obs_dict(1, times[1], 5e4, "r"),
                    obs_dict(2, times[2], 2e4, "r"),
                    obs_dict(3, times[3], 0.0, "r"),
                ],
            ),
            comp_row(1, bridge_ra, 0.0, [obs_dict(0, times[0], 5e5, "r")]),
            comp_row(2, comp_ra, 0.0, [obs_dict(0, times[0], 5e5, "r")]),
        ]
    )

    out_dir = tmp_path / "light_none"
    emu = LSSTImageAlertEmulator(
        Gaussian(),
        stamps=True,
        include_forced_stamps=True,
        forced_cutout_size=36,
        templates=PerfectTemplates(),
    )
    pq_paths = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=42,
        output_path=out_dir,
        output_format="parquet",
        progress_bar=False,
    )["lsst"]
    cat = _read_nested_catalog(pq_paths)
    assert_catalog_blinded(cat)
    assert len(cat) == 1

    lc = cat["lightcurve"].iloc[0]
    det_lc = lc[lc["detected"]]
    forced_lc = lc[~lc["detected"]]
    assert len(det_lc) == 3 and len(forced_lc) == 1

    for col in _DET_FLOAT_COLS:
        assert bool(det_lc[col].notna().all()), f"Unexpected null in {col!r}"
        assert bool(np.isfinite(det_lc[col].to_numpy(dtype=np.float64)).all()), f"Non-finite {col!r}"
    for col in _DET_INT_COLS:
        assert bool(det_lc[col].notna().all()), f"Unexpected null in nullable int {col!r}"
    assert bool((det_lc["psf_ndata"] > 0).all())
    assert bool((det_lc["cutout_size"] >= 30).all()) and bool((det_lc["cutout_size"] <= 102).all())
    assert det_lc["cutout_size"].nunique() >= 2

    # Confirm visit 0 genuinely expands beyond stamp_size=51 so the 36 px companion enters truth.
    v0_row = det_lc.loc[det_lc["obs_idx"] == 0].iloc[0]
    v0_cutout = int(v0_row["cutout_size"])
    assert 51 < v0_cutout <= 102
    truth_ids = set(cat["truth"].iloc[0]["truth_id"].tolist())
    assert 2 in truth_ids
    dx_arcsec, dy_arcsec = sky_to_tangent(comp_ra, 0.0, float(v0_row["ra"]), float(v0_row["dec"]))
    sep_px = math.hypot(float(dx_arcsec), float(dy_arcsec)) / _PIXEL_SCALE
    assert 51.0 / 2.0 < sep_px < v0_cutout / 2.0

    # Forced-only visit receives forced photometry and a fixed 36x36 cutout.
    for col in _FORCED_FLOAT_COLS:
        assert bool(forced_lc[col].notna().all()), f"Unexpected null in {col!r}"
        assert bool(np.isfinite(forced_lc[col].to_numpy(dtype=np.float64)).all())
    assert bool(forced_lc["stamp_id"].notna().all()) and bool(forced_lc["cutout_size"].notna().all())
    assert int(forced_lc["cutout_size"].iloc[0]) == 36

    expected_sids = [int(s) for s in lc["stamp_id"] if pd.notna(s)]
    cuts = load_stamps(cat, output_path=out_dir, survey_name="lsst", format="numpy")
    assert list(cuts.keys()) == expected_sids
    for i in range(len(lc)):
        sid = int(lc["stamp_id"].iloc[i])
        cut = cuts[sid]
        w = int(lc["cutout_size"].iloc[i])
        assert cut.is_detection is bool(lc["detected"].iloc[i])
        assert cut.cutout_size == w
        assert cut.science.shape == (w, w) and cut.difference.shape == (w, w)
        assert cut.science.dtype == np.float32 and np.isfinite(cut.science).all()
        assert np.isfinite(cut.science_var).all() and bool((cut.science_var > 0.0).all())
        assert cut.rotpa == pytest.approx(rotations[cut.obs_idx])

    v2_sid = int(det_lc.loc[det_lc["obs_idx"] == 2, "stamp_id"].iloc[0])
    ccds = load_stamps(cat, output_path=out_dir, survey_name="lsst", format="ccddata", stamp_ids=[v2_sid])
    assert list(ccds.keys()) == [v2_sid]
    _verify_fits_roundtrip(ccds[v2_sid], cuts[v2_sid], expected_rotpa=112.0, tmp_dir=tmp_path / "fits")

    # Static-light subtraction E2E with a picklable Gaussian FakeStaticLightPlane (zero [images] deps).
    st_times = (60000.0, 60005.0)
    st_survey = _make_e2e_lsst_survey(
        make_lsst_survey, times=st_times, seeing=(0.75, 0.80), rotations=(0.0, 35.0)
    )
    st_nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(0, st_times[0], 5e4, "r"), obs_dict(1, st_times[1], 2e4, "r")])]
    )
    base_emu = LSSTImageAlertEmulator(Gaussian(), templates=PerfectTemplates(), stamps=True)
    st_stages: list[Stage] = list(base_emu.stages)
    st_stages[2] = _FakeStaticLightStage(peak=5e4, sigma=0.8)
    st_emu = PipelineEmulator(st_stages, stamp_size=base_emu.stamp_size)
    st_out = tmp_path / "static_light"
    st_paths = emulate_products(
        {"SNIa": st_nf},
        st_survey,
        emulators={"lsst": st_emu},
        rng=7,
        output_path=st_out,
        output_format="parquet",
        progress_bar=False,
    )["lsst"]
    st_cat = _read_nested_catalog(st_paths)
    assert len(st_cat) == 1
    st_lc = st_cat["lightcurve"].iloc[0]
    assert bool(st_lc["detected"].all()) and bool(st_lc["stamp_id"].notna().all())
    assert bool((st_lc["template_flux"] > 1000.0).all())
    assert bool((st_lc["science_flux"] > st_lc["flux"]).all())
    diff_resid = (st_lc["science_flux"] - st_lc["template_flux"] - st_lc["flux"]).to_numpy(dtype=np.float64)
    np.testing.assert_allclose(diff_resid, 0.0, atol=500.0, rtol=0.05)
    st_cuts = load_stamps(st_cat, output_path=st_out, survey_name="lsst")
    assert len(st_cuts) == 2


def test_e2e_astrophot_static_light_optional(
    tmp_path: Path,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Verify optional astrophot StaticLight integration inside LSSTImageAlertEmulator."""
    pytest.importorskip("astrophot")
    pytest.importorskip("torch")
    times = (60000.0, 60005.0)
    survey = _make_e2e_lsst_survey(make_lsst_survey, times=times, seeing=(0.75, 0.80), rotations=(0.0, 35.0))
    keys = ("disk_flux_r", "disk_n", "disk_r_eff", "disk_q", "disk_pa", "ra_gal", "dec_gal")
    params = {f"host.{k}": [v] for k, v in zip(keys, (5e4, 1.0, 0.4, 0.8, 25.0, 180.0, 0.0), strict=True)}
    nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 2e4, "r")])],
        params=params,
    )
    out_dir = tmp_path / "astrophot"
    emu = LSSTImageAlertEmulator(
        Gaussian(), light={"SNIa": {"host": "sky"}}, templates=PerfectTemplates(), stamps=True
    )
    pq_paths = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=13,
        output_path=out_dir,
        output_format="parquet",
        progress_bar=False,
    )["lsst"]
    cat = _read_nested_catalog(pq_paths)
    assert len(cat) == 1
    lc = cat["lightcurve"].iloc[0]
    assert bool(lc["detected"].all()) and bool(lc["stamp_id"].notna().all())
    assert bool((lc["template_flux"] > 1000.0).all())
    assert bool((lc["science_flux"] > lc["flux"]).all())
    assert len(load_stamps(cat, output_path=out_dir, survey_name="lsst")) == 2


def test_e2e_negative_flux_and_constant_vetting(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Verify negative-flux detection via lsst.Templates(min_visits=1) and default constant vetting."""
    times = (60000.0, 60010.0, 60020.0)
    survey = _make_e2e_lsst_survey(
        make_lsst_survey, times=times, seeing=(0.75, 0.75, 0.80), rotations=(0.0, 35.0, 112.0)
    )
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, times[0], 8000.0, "r"),
                    obs_dict(1, times[1], 8000.0, "r"),
                    obs_dict(2, times[2], 1500.0, "r"),
                ],
            )
        ]
    )
    emu = LSSTImageAlertEmulator(Gaussian())
    cat = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=21, progress_bar=False)["lsst"]
    assert len(cat) == 1
    det = cat["lightcurve"].iloc[0]
    det = det[det["detected"]]
    assert len(det) == 1
    row = det.iloc[0]
    assert int(row["obs_idx"]) == 2
    assert float(row["flux"]) < 0.0 and float(row["flux"]) == pytest.approx(-6500.0, rel=0.15)
    assert float(row["snr"]) > 0.0
    assert float(row["score"]) == 1.0
    assert float(row["science_flux"]) > 0.0
    assert float(row["template_flux"]) > float(row["science_flux"])
    ixx, iyy, ixy = float(row["ixx"]), float(row["iyy"]), float(row["ixy"])
    assert ixx > 0.0 and iyy > 0.0 and (ixx * iyy - ixy * ixy) > 0.0


def test_e2e_spawn_pool_determinism_and_partition_invariance(
    tmp_path: Path,
    spawn_pool: ProcessPoolExecutor,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Verify serial vs spawn_pool bit-identity and cutout partition invariance across region splits."""
    times = (60000.0, 60005.0)
    survey = _make_e2e_lsst_survey(make_lsst_survey, times=times, seeing=(0.75, 0.80), rotations=(0.0, 35.0))
    nf = make_nested_frame(
        [
            comp_row(0, 180.0, 15.0, [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 4e4, "r")]),
            comp_row(1, 180.0, -15.0, [obs_dict(0, times[0], 6e4, "r"), obs_dict(1, times[1], 4.5e4, "r")]),
        ]
    )

    def _run(
        label: str, max_rows: int, *, executor: Any = None
    ) -> tuple[NestedFrame, dict[int, StampCutout]]:
        out = tmp_path / label
        emu = LSSTImageAlertEmulator(
            Gaussian(),
            templates=PerfectTemplates(),
            stamps=True,
            max_rows_per_region=max_rows,
            max_order=2,
        )
        paths = emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": emu},
            rng=99,
            output_path=out,
            output_format="parquet",
            executor=executor,
            progress_bar=False,
        )["lsst"]
        cat = _read_nested_catalog(paths)
        return cat, load_stamps(cat, output_path=out, survey_name="lsst")

    cat_coarse, cuts_coarse = _run("coarse", max_rows=5_000)
    cat_fine, cuts_fine = _run("fine_serial", max_rows=1)
    cat_spawn, cuts_spawn = _run("fine_spawn", max_rows=1, executor=spawn_pool)

    assert len({decode_object_id(int(o))[:2] for o in cat_coarse["object_id"].tolist()}) == 1
    assert len({decode_object_id(int(o))[:2] for o in cat_fine["object_id"].tolist()}) == 2
    assert set(cat_coarse["object_id"].tolist()) != set(cat_fine["object_id"].tolist())

    assert_emulated_catalogs_equal(cat_fine, cat_spawn)
    _assert_cutouts_bit_equal(cuts_fine, cuts_spawn)

    assert_emulated_catalogs_equal(cat_coarse, cat_fine, ignore_object_id_and_order=True)
    assert set(cuts_coarse.keys()) == set(cuts_fine.keys())
    aligned_coarse = {sid: cuts_coarse[sid] for sid in cuts_fine}
    for sid, cut_f in cuts_fine.items():
        cut_c = aligned_coarse[sid]
        for field in (
            "science",
            "science_var",
            "template",
            "template_var",
            "difference",
            "difference_var",
            "science_psf",
            "template_psf",
        ):
            assert np.array_equal(getattr(cut_c, field), getattr(cut_f, field))


def test_e2e_border_dedup_hats_and_empty_aux_dir_cleanup(
    tmp_path: Path,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Verify border dedup, valid HATS output without leaked aux payloads, and empty aux cleanup."""
    dec_edge = math.degrees(math.asin(2.0 / 3.0))
    times = (60000.0, 60005.0)
    survey = _make_e2e_lsst_survey(
        make_lsst_survey,
        times=times,
        seeing=(0.75, 0.80),
        rotations=(0.0, 35.0),
        ra_center=0.0,
        dec_center=dec_edge,
    )
    nf = make_nested_frame(
        [
            comp_row(
                0,
                0.0,
                dec_edge - 1.5 / 3600.0,
                [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 4.5e4, "r")],
            ),
            comp_row(1, 0.0, dec_edge + 1.5 / 3600.0, [obs_dict(0, times[0], 10.0, "r")]),
            comp_row(
                2,
                0.0,
                dec_edge + 1.0,
                [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 4.5e4, "r")],
            ),
        ]
    )

    # Confirm the border-straddling scene genuinely replicates across multiple HEALPix regions.
    ra_np = nf["ra"].to_numpy(dtype=np.float64)
    dec_np = nf["dec"].to_numpy(dtype=np.float64)
    labels = FriendsOfFriendsScenes(interaction_radius=16.0).group(ra_np, dec_np)
    assert len(set(labels.tolist())) == 2
    part_check = partition_sky(ra_np, dec_np, labels, max_rows_per_region=2, margin=16.0, max_order=2)
    assert len(part_check.regions) >= 2
    assert sum(len(sids) for sids in part_check.region_scene_ids.values()) > 2

    hats_root = tmp_path / "hats_out"
    emu = LSSTImageAlertEmulator(
        Gaussian(),
        templates=PerfectTemplates(),
        stamps=True,
        max_rows_per_region=2,
        max_order=2,
        margin=16.0,
    )
    cat_dir = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=31,
        output_path=hats_root,
        output_format="hats",
        progress_bar=False,
    )["lsst"]
    assert cat_dir == hats_root / "lsst"
    assert is_valid_catalog(cat_dir, strict=True)
    hcat = hats.read_hats(cat_dir)
    assert len(hcat.get_healpix_pixels()) >= 2

    cat = _read_nested_catalog(_hats_partition_paths(cat_dir))
    assert len(cat) == 2 and cat["object_id"].is_unique
    truth_sets = [set(cat["truth"].iloc[i]["truth_id"].tolist()) for i in range(len(cat))]
    assert {0, 1} in truth_sets and {2} in truth_sets

    # Inspect region_*_stamps.parquet directly to confirm zero leaked payloads from dropped border copies.
    aux_dir = hats_root / "lsst_aux"
    stamp_files = sorted(aux_dir.glob("region_*_stamps.parquet"))
    assert len(stamp_files) >= 2
    disk_rows: list[tuple[int, int]] = []
    for path in stamp_files:
        tbl = pq.read_table(path, columns=["object_id", "stamp_id"])
        disk_rows.extend(zip(tbl["object_id"].to_pylist(), tbl["stamp_id"].to_pylist(), strict=True))
    disk_pairs = set(disk_rows)
    assert len(disk_rows) == len(disk_pairs)
    cat_pairs = _catalog_stamp_pairs(cat)
    assert disk_pairs == cat_pairs and len(cat_pairs) == 4
    loaded = load_stamps(cat, output_path=hats_root, survey_name="lsst")
    assert set(loaded.keys()) == {sid for _, sid in cat_pairs}

    # Review Focus #5: 0-detection catalog removes lsst_aux/ and load_stamps returns {}.
    empty_root = tmp_path / "empty_out"
    nf_zero = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(0, times[0], 0.0, "r"), obs_dict(1, times[1], 0.0, "r")])]
    )
    empty_paths = emulate_products(
        {"SNIa": nf_zero},
        _make_e2e_lsst_survey(make_lsst_survey, times=times, seeing=(0.75, 0.80), rotations=(0.0, 35.0)),
        emulators={"lsst": LSSTImageAlertEmulator(Gaussian(), templates=PerfectTemplates(), stamps=True)},
        rng=31,
        output_path=empty_root,
        output_format="parquet",
        progress_bar=False,
    )["lsst"]
    assert not (empty_root / "lsst_aux").exists()
    empty_cat = _read_nested_catalog(empty_paths)
    assert len(empty_cat) == 0
    assert load_stamps(empty_cat, output_path=empty_root, survey_name="lsst") == {}
