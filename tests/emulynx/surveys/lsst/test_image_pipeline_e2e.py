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
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import CCDData, VarianceUncertainty
from hats.io.validation import is_valid_catalog
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray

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
from emulynx.surveys.lsst import LSSTImageAlertEmulator, ScienceAndDifference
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
_CUTOUT_ARRAY_FIELDS = (
    "science",
    "science_var",
    "template",
    "template_var",
    "difference",
    "difference_var",
    "science_psf",
    "template_psf",
    "cd",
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
    airmass: Sequence[float] | None = None,
    ra_center: float = 180.0,
    dec_center: float = 0.0,
) -> SurveyInfo:
    """Build an LSST SurveyInfo with Poisson noise, psf_footprint, airmass, and visit rotations."""
    n = len(times)
    seeing_arr = np.asarray(seeing, dtype=np.float64)
    rot_arr = np.asarray(rotations, dtype=np.float64)
    air_arr = np.ones(n, dtype=np.float64) if airmass is None else np.asarray(airmass, dtype=np.float64)
    sv = dict(_SCI_SURVEY_VALUES)
    sv["pixel_scale"] = _PIXEL_SCALE
    base = make_lsst_survey(
        filters=("r",) * n,
        times=times,
        seeing=seeing_arr,
        psf_footprint=GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / _PIXEL_SCALE) ** 2,
        airmass=air_arr,
        pixel_scale=_PIXEL_SCALE,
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


def _make_static_light_case(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    *,
    params: dict[str, list[float]] | None = None,
) -> tuple[SurveyInfo, NestedFrame, NDArray[np.float64]]:
    """Build the shared 2-visit static-light survey, frame, and injected transient fluxes."""
    times = (60000.0, 60005.0)
    fluxes = (5e4, 2e4)
    survey = _make_e2e_lsst_survey(make_lsst_survey, times=times, seeing=(0.75, 0.80), rotations=(0.0, 35.0))
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [obs_dict(0, times[0], fluxes[0], "r"), obs_dict(1, times[1], fluxes[1], "r")],
            )
        ],
        params=params,
    )
    return survey, nf, np.asarray(fluxes, dtype=np.float64)


def _flux_scale_error(emu: PipelineEmulator) -> float:
    """Return ``flux_scale_error`` from the emulator's single ``ScienceAndDifference`` stage."""
    sci_stages = [s for s in emu.stages if isinstance(s, ScienceAndDifference)]
    assert len(sci_stages) == 1
    return float(sci_stages[0].flux_scale_error)


def _assert_static_light_subtraction(
    cat: NestedFrame,
    out_dir: Path,
    expected_fluxes: NDArray[np.float64],
    *,
    flux_scale_error: float,
) -> None:
    """Assert host subtraction, §5.5 linear flux triad, transient recovery, and cutout count."""
    assert len(cat) == 1
    lc = cat["lightcurve"].iloc[0]
    assert len(lc) == 2
    assert bool(lc["detected"].notna().all()) and bool(lc["detected"].all())
    assert bool(lc["stamp_id"].notna().all())
    arrays: dict[str, NDArray[np.float64]] = {}
    for col in ("flux", "fluxerr", "science_flux", "template_flux"):
        assert bool(lc[col].notna().all()), f"Unexpected null in {col!r}"
        arr = lc[col].to_numpy(dtype=np.float64)
        assert bool(np.isfinite(arr).all()), f"Non-finite values in {col!r}"
        arrays[col] = arr
    flux, fluxerr = arrays["flux"], arrays["fluxerr"]
    sf, tf = arrays["science_flux"], arrays["template_flux"]
    assert bool((fluxerr > 0.0).all())
    assert bool((tf > 1000.0).all()) and bool((sf > flux).all())
    scale = np.maximum(np.maximum(np.abs(sf), np.abs(tf)), 1.0)
    assert bool((np.abs(flux - (sf - tf)) <= 1e-12 * scale).all())
    # Combine Poisson noise with the preset's multiplicative flux-scale error on the host.
    tol = 3.0 * np.hypot(fluxerr, flux_scale_error * tf)
    assert bool((np.abs(flux - expected_fluxes) <= tol).all())
    assert len(load_stamps(cat, output_path=out_dir, survey_name="lsst")) == 2


def _read_nested_catalog(paths: Sequence[Path]) -> NestedFrame:
    """Read one or more Parquet partition files into a single NestedFrame."""
    frames = [npd.read_parquet(p) for p in paths]
    if len(frames) == 1:
        return frames[0]
    return NestedFrame(pd.concat(frames, ignore_index=True))


def _assert_cutouts_bit_equal(
    left: dict[int, StampCutout],
    right: dict[int, StampCutout],
    *,
    ignore_object_id_and_order: bool = False,
) -> None:
    """Assert non-empty StampCutout dicts share keys, metadata, and byte-identical arrays."""
    assert len(left) > 0
    if ignore_object_id_and_order:
        assert set(left.keys()) == set(right.keys())
    else:
        assert list(left.keys()) == list(right.keys())
    for sid, a in left.items():
        b = right[sid]
        if not ignore_object_id_and_order:
            assert a.object_id == b.object_id
        assert (a.stamp_id, a.obs_idx, a.is_detection, a.cutout_size) == (
            b.stamp_id,
            b.obs_idx,
            b.is_detection,
            b.cutout_size,
        )
        assert (a.ra, a.dec, a.crpix_x, a.crpix_y, a.rotpa) == (b.ra, b.dec, b.crpix_x, b.crpix_y, b.rotpa)
        for field in _CUTOUT_ARRAY_FIELDS:
            arr_a = getattr(a, field)
            arr_b = getattr(b, field)
            assert arr_a.dtype == arr_b.dtype and arr_a.shape == arr_b.shape, (
                f"stamp_id={sid} field {field!r} dtype/shape mismatch"
            )
            assert np.ascontiguousarray(arr_a).tobytes() == np.ascontiguousarray(arr_b).tobytes(), (
                f"stamp_id={sid} field {field!r} byte mismatch"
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


def _verify_cutouts_against_lightcurve(
    lc: pd.DataFrame, cuts: dict[int, StampCutout], rotations: Sequence[float]
) -> None:
    """Bind decoded cutout arrays, metadata, WCS centers, and difference peaks to lightcurve rows."""
    expected_sids = [int(s) for s in lc["stamp_id"]]
    assert list(cuts.keys()) == expected_sids
    for i in range(len(lc)):
        row = lc.iloc[i]
        sid = int(row["stamp_id"])
        cut = cuts[sid]
        w = int(row["cutout_size"])
        assert cut.is_detection is bool(row["detected"])
        assert cut.cutout_size == w
        assert cut.science.shape == (w, w) and cut.difference.shape == (w, w)
        assert cut.science.dtype == np.float32 and np.isfinite(cut.science).all()
        assert np.isfinite(cut.science_var).all() and bool((cut.science_var > 0.0).all())
        assert cut.rotpa == pytest.approx(rotations[cut.obs_idx])
        if cut.is_detection:
            cut_coord = SkyCoord(cut.ra * u.deg, cut.dec * u.deg)
            row_coord = SkyCoord(float(row["ra"]) * u.deg, float(row["dec"]) * u.deg)
            assert float(cut_coord.separation(row_coord).arcsec) < 1e-6
            cx, cy = cut.crpix_x - 1.0, cut.crpix_y - 1.0
            assert 0.0 <= cx < w and 0.0 <= cy < w
            assert abs(cx - 0.5 * (w - 1)) <= 1.0 and abs(cy - 0.5 * (w - 1)) <= 1.0
            py, px = np.unravel_index(int(np.argmax(cut.difference)), cut.difference.shape)
            assert math.hypot(float(px) - cx, float(py) - cy) <= 2.0


def _verify_fits_roundtrip(
    trip: StampCCDData,
    cut: StampCutout,
    expected_rotpa: float,
    row_ra: float,
    row_dec: float,
    tmp_dir: Path,
) -> None:
    """Verify all three CCDData planes round-trip through FITS with bound WCS and zero warnings."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    w = cut.cutout_size
    sample_u = np.array([0.0, w - 1.0, w - 1.0, 0.0, 0.5 * (w - 1.0)])
    sample_v = np.array([0.0, w - 1.0, 0.0, w - 1.0, 0.5 * (w - 1.0)])
    row_coord = SkyCoord(row_ra * u.deg, row_dec * u.deg)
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
        rx, ry = reloaded.wcs.world_to_pixel(row_coord)
        assert math.hypot(float(rx) - (cut.crpix_x - 1.0), float(ry) - (cut.crpix_y - 1.0)) < 1e-5


def _verify_group1_apdb_and_expansion(cat: NestedFrame, comp_ra: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assert APDB column completeness, interior cutout sizing, >51 px expansion, and forced coexistence."""
    assert len(cat) == 1
    lc = cat["lightcurve"].iloc[0]
    det_lc = lc[lc["detected"]]
    forced_lc = lc[~lc["detected"]]
    assert det_lc["obs_idx"].tolist() == [0, 1, 2]
    assert forced_lc["obs_idx"].tolist() == [3]
    for col in _DET_FLOAT_COLS:
        assert bool(det_lc[col].notna().all()), f"Unexpected null in {col!r}"
        assert bool(np.isfinite(det_lc[col].to_numpy(dtype=np.float64)).all()), f"Non-finite {col!r}"
    for col in _DET_INT_COLS:
        assert bool(det_lc[col].notna().all()), f"Unexpected null in nullable int {col!r}"
    assert bool((det_lc["psf_ndata"] > 0).all()) and bool((det_lc["bbox_size"] > 0).all())
    assert np.array_equal(
        det_lc["cutout_size"].to_numpy(dtype=np.int64),
        det_lc["bbox_size"].clip(lower=30, upper=102).to_numpy(dtype=np.int64),
    )
    assert bool(((det_lc["cutout_size"] > 30) & (det_lc["cutout_size"] < 102)).any())
    # Confirm visit 0 expands beyond stamp_size=51 so the 36 px companion enters truth.
    v0_row = det_lc.loc[det_lc["obs_idx"] == 0].iloc[0]
    v0_cutout = int(v0_row["cutout_size"])
    assert 51 < v0_cutout <= 102 and 2 in set(cat["truth"].iloc[0]["truth_id"].tolist())
    dx_arcsec, dy_arcsec = sky_to_tangent(comp_ra, 0.0, float(v0_row["ra"]), float(v0_row["dec"]))
    assert 51.0 / 2.0 < math.hypot(float(dx_arcsec), float(dy_arcsec)) / _PIXEL_SCALE < v0_cutout / 2.0
    # Forced photometry coexists with detections on visits 1-2 and populates forced-only visit 3.
    forced_pop = lc[lc["obs_idx"].isin([1, 2, 3])]
    assert len(forced_pop) == 3
    for col in _FORCED_FLOAT_COLS:
        assert bool(forced_pop[col].notna().all()), f"Unexpected null in {col!r}"
        assert bool(np.isfinite(forced_pop[col].to_numpy(dtype=np.float64)).all())
    assert bool(forced_lc["stamp_id"].notna().all()) and int(forced_lc["cutout_size"].iloc[0]) == 36
    return lc, det_lc


def _run_fake_static_light_check(
    tmp_path: Path,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Exercise static-light subtraction with a picklable Gaussian FakeStaticLightPlane."""
    st_survey, st_nf, st_expected = _make_static_light_case(
        make_lsst_survey, make_nested_frame, comp_row, obs_dict
    )
    base_emu = LSSTImageAlertEmulator(Gaussian(), templates=PerfectTemplates(), stamps=True)
    st_stages: list[Stage] = list(base_emu.stages)
    st_indices = [i for i, s in enumerate(st_stages) if isinstance(s, StaticLightStage)]
    assert len(st_indices) == 1 and type(st_stages[st_indices[0]]) is StaticLightStage
    st_stages[st_indices[0]] = _FakeStaticLightStage()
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
    _assert_static_light_subtraction(
        _read_nested_catalog(st_paths), st_out, st_expected, flux_scale_error=_flux_scale_error(st_emu)
    )


def _assert_border_replication(nf: NestedFrame, emu: LSSTImageAlertEmulator) -> None:
    """Assert the 2-component border scene replicates across exactly two HEALPix regions."""
    scene_stage = emu.scene_stage
    assert isinstance(scene_stage, FriendsOfFriendsScenes)
    ra_np = nf["ra"].to_numpy(dtype=np.float64)
    dec_np = nf["dec"].to_numpy(dtype=np.float64)
    labels = scene_stage.group(ra_np, dec_np)
    assert labels[0] == labels[1] and labels[0] != labels[2]
    part_check = partition_sky(
        ra_np,
        dec_np,
        labels,
        max_rows_per_region=scene_stage.max_rows_per_region,
        margin=scene_stage.margin,
        max_order=scene_stage.max_order,
    )
    assert len(part_check.regions) == 2
    assert sum(int(labels[0]) in sids for sids in part_check.region_scene_ids.values()) == 2


def _verify_border_stamp_payloads(hats_root: Path, cat: NestedFrame) -> None:
    """Inspect aux stamp Parquet files directly to confirm exact 2-file dedup without leaks."""
    aux_dir = hats_root / "lsst_aux"
    stamp_files = sorted(aux_dir.glob("region_*_stamps.parquet"))
    assert len(stamp_files) == 2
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


def _verify_empty_aux_cleanup(
    tmp_path: Path,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    times: Sequence[float],
) -> None:
    """Verify a 0-detection catalog removes ``lsst_aux/`` and ``load_stamps`` returns ``{}``."""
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
        airmass=(1.05, 1.15, 1.25, 1.10),
    )
    comp_ra = 180.0 + (36.0 * _PIXEL_SCALE) / 3600.0
    bridge_ra = 180.0 + (18.0 * _PIXEL_SCALE) / 3600.0
    # Modest visit-1 bridge flux widens visit-1 bbox_size to 47 px (strictly between 30 and 102).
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
            comp_row(1, bridge_ra, 0.0, [obs_dict(0, times[0], 5e5, "r"), obs_dict(1, times[1], 1e4, "r")]),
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
    lc, det_lc = _verify_group1_apdb_and_expansion(cat, comp_ra)

    cuts = load_stamps(cat, output_path=out_dir, survey_name="lsst", format="numpy")
    _verify_cutouts_against_lightcurve(lc, cuts, rotations)
    v2_row = det_lc.loc[det_lc["obs_idx"] == 2].iloc[0]
    v2_sid = int(v2_row["stamp_id"])
    ccds = load_stamps(cat, output_path=out_dir, survey_name="lsst", format="ccddata", stamp_ids=[v2_sid])
    assert list(ccds.keys()) == [v2_sid]
    _verify_fits_roundtrip(
        ccds[v2_sid],
        cuts[v2_sid],
        expected_rotpa=112.0,
        row_ra=float(v2_row["ra"]),
        row_dec=float(v2_row["dec"]),
        tmp_dir=tmp_path / "fits",
    )
    _run_fake_static_light_check(tmp_path, make_lsst_survey, make_nested_frame, comp_row, obs_dict)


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
    keys = ("disk_flux_r", "disk_n", "disk_r_eff", "disk_q", "disk_pa", "ra_gal", "dec_gal")
    params = {f"host.{k}": [v] for k, v in zip(keys, (5e4, 1.0, 0.4, 0.8, 25.0, 180.0, 0.0), strict=True)}
    survey, nf, expected = _make_static_light_case(
        make_lsst_survey, make_nested_frame, comp_row, obs_dict, params=params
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
    _assert_static_light_subtraction(
        _read_nested_catalog(pq_paths), out_dir, expected, flux_scale_error=_flux_scale_error(emu)
    )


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
    flux, snr = float(row["flux"]), float(row["snr"])
    sf, tf = float(row["science_flux"]), float(row["template_flux"])
    ixx, iyy, ixy = float(row["ixx"]), float(row["iyy"]), float(row["ixy"])
    for val in (flux, snr, sf, tf, ixx, iyy, ixy):
        assert math.isfinite(val)
    assert flux < 0.0 and flux == pytest.approx(-6500.0, rel=0.15)
    assert snr > 0.0 and float(row["score"]) == 1.0
    assert sf > 0.0 and sf == pytest.approx(1500.0, rel=0.15)
    assert tf > sf and tf == pytest.approx(8000.0, rel=0.15)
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
            comp_row(0, 180.0, 1.0, [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 4e4, "r")]),
            comp_row(1, 180.0, -1.0, [obs_dict(0, times[0], 6e4, "r"), obs_dict(1, times[1], 4.5e4, "r")]),
        ]
    )

    def _run(
        label: str, max_rows: int, *, executor: Any = None
    ) -> tuple[NestedFrame, dict[int, StampCutout]]:
        """Run the 2-scene image pipeline under a chosen partition limit and executor."""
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

    assert len(cat_coarse) == 2 and len(cat_fine) == 2 and len(cat_spawn) == 2
    assert len(cuts_coarse) == 4 and len(cuts_fine) == 4 and len(cuts_spawn) == 4
    fine_sids: set[int] = set()
    for i in range(len(cat_fine)):
        lc_i = cat_fine["lightcurve"].iloc[i]
        assert bool(lc_i["stamp_id"].notna().all())
        fine_sids.update(int(s) for s in lc_i["stamp_id"])
    assert fine_sids == set(cuts_fine.keys())

    assert len({decode_object_id(int(o))[:2] for o in cat_coarse["object_id"].tolist()}) == 1
    assert len({decode_object_id(int(o))[:2] for o in cat_fine["object_id"].tolist()}) == 2
    assert set(cat_coarse["object_id"].tolist()) != set(cat_fine["object_id"].tolist())

    assert_emulated_catalogs_equal(cat_fine, cat_spawn)
    _assert_cutouts_bit_equal(cuts_fine, cuts_spawn)

    assert_emulated_catalogs_equal(cat_coarse, cat_fine, ignore_object_id_and_order=True)
    _assert_cutouts_bit_equal(cuts_coarse, cuts_fine, ignore_object_id_and_order=True)


def test_e2e_border_dedup_hats_and_empty_aux_dir_cleanup(
    tmp_path: Path,
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    hats_partition_paths: Callable[..., list[Path]],
) -> None:
    """Verify border dedup, valid HATS output without leaked aux payloads, and empty aux cleanup."""
    # Place the border pair on the diagonal edge between order-0 pixels 0 and 4 (off vertices).
    ra_center = 22.5
    dec_edge = math.degrees(math.asin(1.0 / 3.0))
    times = (60000.0, 60005.0)
    survey = _make_e2e_lsst_survey(
        make_lsst_survey,
        times=times,
        seeing=(0.75, 0.80),
        rotations=(0.0, 35.0),
        ra_center=ra_center,
        dec_center=dec_edge,
    )
    nf = make_nested_frame(
        [
            comp_row(
                0,
                ra_center,
                dec_edge - 1.5 / 3600.0,
                [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 4.5e4, "r")],
            ),
            comp_row(1, ra_center, dec_edge + 1.5 / 3600.0, [obs_dict(0, times[0], 10.0, "r")]),
            comp_row(
                2,
                ra_center,
                dec_edge + 1.0,
                [obs_dict(0, times[0], 5e4, "r"), obs_dict(1, times[1], 4.5e4, "r")],
            ),
        ]
    )

    emu = LSSTImageAlertEmulator(
        Gaussian(),
        templates=PerfectTemplates(),
        stamps=True,
        max_rows_per_region=2,
        max_order=2,
        margin=16.0,
    )
    _assert_border_replication(nf, emu)

    hats_root = tmp_path / "hats_out"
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
    assert len(hcat.get_healpix_pixels()) == 2

    cat = _read_nested_catalog(hats_partition_paths(cat_dir, hcat=hcat))
    assert len(cat) == 2
    truth_sets = [set(cat["truth"].iloc[i]["truth_id"].tolist()) for i in range(len(cat))]
    assert {0, 1} in truth_sets and {2} in truth_sets

    _verify_border_stamp_payloads(hats_root, cat)
    _verify_empty_aux_cleanup(tmp_path, make_lsst_survey, make_nested_frame, comp_row, obs_dict, times)
