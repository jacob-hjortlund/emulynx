"""Unit and hand-assembled parity tests for ``emulynx.surveys.lsst.LSSTImageAlertEmulator``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.emulate import emulate_products
from emulynx.hats_io import DEFAULT_MAX_HATS_ORDER
from emulynx.images import Cutouts, Gaussian, PerfectTemplates, PixelForced, StaticLight, UsePSF
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import StaticLightStage
from emulynx.surveys.lsst import (
    BipartiteAssociation,
    Extendedness,
    ForcedSelection,
    LSSTImageAlertEmulator,
    NearestNeighbourAssociation,
    ObjectUpdate,
    PixelDetection,
    PixelMeasurement,
    ReliabilityStep,
    ScienceAndDifference,
    Templates,
)
from emulynx.surveys.lsst.summaries import LSST_BANDS
from emulynx.tabular import GaussianCandidates
from emulynx.vetting import ConstantVettingModel, VettingStage


def test_lsst_image_alert_emulator_defaults_and_stage_assembly() -> None:
    """Verify 14/15-stage assembly, defaults, Cutouts defaults/overrides, and kwarg forwarding."""
    psf = Gaussian()
    emu = LSSTImageAlertEmulator(psf)
    assert isinstance(emu, PipelineEmulator)
    assert len(emu.stages) == 14
    assert emu.stamp_size == 51
    assert emu.image_cutout_size == 51

    (
        s_fof,
        s_psf,
        s_light,
        s_cand,
        s_tmpl,
        s_diff,
        s_det,
        s_meas,
        s_ext,
        s_vet,
        s_assoc,
        s_upd,
        s_fsel,
        s_f,
    ) = emu.stages
    assert isinstance(s_fof, FriendsOfFriendsScenes)
    assert (s_fof.interaction_radius, s_fof.max_rows_per_region, s_fof.margin, s_fof.max_order) == (
        16.0,
        5_000,
        16.0,
        DEFAULT_MAX_HATS_ORDER,
    )
    assert isinstance(s_psf, UsePSF) and s_psf.profile is psf
    assert type(s_light) is StaticLightStage
    assert isinstance(s_cand, GaussianCandidates) and s_cand.min_snr == 2.0
    assert isinstance(s_tmpl, Templates) and s_tmpl.min_visits == 1
    assert isinstance(s_diff, ScienceAndDifference)
    assert isinstance(s_det, PixelDetection)
    assert (s_det.detection_threshold, s_det.footprint_grow_nsigma, s_det.deblend) == (5.0, 2.4, False)
    assert isinstance(s_meas, PixelMeasurement)
    assert (s_meas.max_centroid_shift, s_meas.aperture_radius) == (5.0, 12.0)
    assert isinstance(s_ext, Extendedness) and s_ext.exponent == 0.5
    assert isinstance(s_vet, VettingStage) and len(s_vet.steps) == 1
    rel_step = s_vet.steps[0]
    assert isinstance(rel_step, ReliabilityStep)
    assert (rel_step.min_score, rel_step.aperture_radius) == (0.5, 12.0)
    assert isinstance(s_assoc, BipartiteAssociation)
    assert (s_assoc.radius, s_assoc.new_object_min_score) == (1.0, 0.1)
    assert isinstance(s_upd, ObjectUpdate)
    assert (s_upd.history_window, s_upd.bands) == (360.0, LSST_BANDS)
    assert isinstance(s_fsel, ForcedSelection)
    assert (s_fsel.history_threshold, s_fsel.min_score, s_fsel.history_window) == (2, 0.5, 360.0)
    assert isinstance(s_f, PixelForced) and s_f.include_science_flux is True

    emu_stamps = LSSTImageAlertEmulator(psf, stamps=True)
    assert len(emu_stamps.stages) == 15
    assert emu_stamps.stamp_size == 51
    assert emu_stamps.image_cutout_size == 102
    s_cut = emu_stamps.stages[14]
    assert isinstance(s_cut, Cutouts)
    assert (
        s_cut.min_cutout_size,
        s_cut.max_cutout_size,
        s_cut.size_col,
        s_cut.include_forced,
        s_cut.forced_cutout_size,
        s_cut.quantization_divisor,
        s_cut.compact_variance,
    ) == (30, 102, "bbox_size", False, 30, 16.0, True)

    custom_tmpl = PerfectTemplates()
    custom_vet = ConstantVettingModel(0.8)
    emu_ovr = LSSTImageAlertEmulator(
        psf,
        templates=custom_tmpl,
        vetting_model=custom_vet,
        stamps=True,
        min_cutout_size=36,
        max_cutout_size=84,
        include_forced_stamps=True,
        forced_cutout_size=40,
        stamp_quantization_divisor=None,
        stamp_compact_variance=False,
        deblend=True,
        interaction_radius=18.0,
        max_rows_per_region=2_000,
        margin=12.5,
        max_order=8,
        detection_threshold=5.5,
        footprint_grow_nsigma=2.0,
        max_centroid_shift=4.0,
        aperture_radius=10.0,
        extendedness_exponent=0.75,
        min_score=0.4,
        stamp_size=45,
        association_radius=0.8,
        position_sigma_floor=0.04,
        position_sigma_fallback=0.25,
        new_object_min_score=0.2,
        history_window=180.0,
        bands=("r", "g", "i"),
        forced_history_threshold=1,
        forced_min_score=0.3,
    )
    assert emu_ovr.stamp_size == 45 and emu_ovr.image_cutout_size == 84
    (
        o_fof,
        o_psf,
        o_light,
        o_cand,
        o_tmpl,
        o_diff,
        o_det,
        o_meas,
        o_ext,
        o_vet,
        o_assoc,
        o_upd,
        o_fsel,
        o_f,
        o_cut,
    ) = emu_ovr.stages
    assert isinstance(o_fof, FriendsOfFriendsScenes)
    assert (o_fof.interaction_radius, o_fof.max_rows_per_region, o_fof.margin, o_fof.max_order) == (
        18.0,
        2_000,
        12.5,
        8,
    )
    assert isinstance(o_psf, UsePSF) and o_psf.profile is psf
    assert type(o_light) is StaticLightStage
    assert isinstance(o_cand, GaussianCandidates) and o_cand.min_snr == 2.0
    assert o_tmpl is custom_tmpl
    assert isinstance(o_diff, ScienceAndDifference)
    assert isinstance(o_det, PixelDetection)
    assert (o_det.detection_threshold, o_det.footprint_grow_nsigma, o_det.deblend) == (5.5, 2.0, True)
    assert isinstance(o_meas, PixelMeasurement)
    assert (o_meas.max_centroid_shift, o_meas.aperture_radius) == (4.0, 10.0)
    assert isinstance(o_ext, Extendedness) and o_ext.exponent == 0.75
    assert isinstance(o_vet, VettingStage) and len(o_vet.steps) == 1
    o_rel = o_vet.steps[0]
    assert isinstance(o_rel, ReliabilityStep)
    assert o_rel.model is custom_vet
    assert (o_rel.min_score, o_rel.aperture_radius) == (0.4, 10.0)
    assert isinstance(o_assoc, BipartiteAssociation)
    assert (
        o_assoc.radius,
        o_assoc.position_sigma_floor,
        o_assoc.position_sigma_fallback,
        o_assoc.new_object_min_score,
    ) == (0.8, 0.04, 0.25, 0.2)
    assert isinstance(o_upd, ObjectUpdate)
    assert (o_upd.history_window, o_upd.bands) == (180.0, ("r", "g", "i"))
    assert isinstance(o_fsel, ForcedSelection)
    assert (o_fsel.history_threshold, o_fsel.min_score, o_fsel.history_window) == (1, 0.3, 180.0)
    assert isinstance(o_f, PixelForced) and o_f.include_science_flux is True
    assert isinstance(o_cut, Cutouts)
    assert (
        o_cut.min_cutout_size,
        o_cut.max_cutout_size,
        o_cut.size_col,
        o_cut.include_forced,
        o_cut.forced_cutout_size,
        o_cut.quantization_divisor,
        o_cut.compact_variance,
    ) == (36, 84, "bbox_size", True, 40, None, False)

    emu_ver_ovr = LSSTImageAlertEmulator(psf, version="2026-01-01", min_score=0.42)
    assert isinstance(emu_ver_ovr.stages[9], VettingStage)
    assert emu_ver_ovr.stages[9].steps[0].min_score == 0.42
    assert isinstance(emu_ver_ovr.stages[10], NearestNeighbourAssociation)

    emu_q8 = LSSTImageAlertEmulator(psf, stamps=True, stamp_quantization_divisor=8.0)
    assert isinstance(emu_q8.stages[14], Cutouts)
    assert emu_q8.stages[14].quantization_divisor == 8.0

    custom_cutouts = Cutouts(min_cutout_size=40, max_cutout_size=40)
    emu_custom_cut = LSSTImageAlertEmulator(psf, stamps=custom_cutouts)
    assert len(emu_custom_cut.stages) == 15
    assert emu_custom_cut.stages[14] is custom_cutouts
    assert emu_custom_cut.image_cutout_size == 51


@pytest.mark.parametrize(
    ("version", "expected_assoc", "expected_min_score"),
    [
        ("2026-01-01", NearestNeighbourAssociation, 0.1),
        ("2026-03-01", NearestNeighbourAssociation, 0.5),
        ("latest", BipartiteAssociation, 0.5),
    ],
)
def test_lsst_image_alert_emulator_version_milestones(
    version: str,
    expected_assoc: type[Any],
    expected_min_score: float,
) -> None:
    """Verify historical version milestones select associator and default reliability threshold."""
    emu = LSSTImageAlertEmulator(Gaussian(), version=version)
    vet = emu.stages[9]
    assert isinstance(vet, VettingStage)
    assert vet.steps[0].min_score == expected_min_score
    assert isinstance(emu.stages[10], expected_assoc)


@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"min_cutout_size": 30},
        {"max_cutout_size": 102},
        {"include_forced_stamps": True},
        {"forced_cutout_size": 30},
        {"stamp_quantization_divisor": None},
        {"stamp_quantization_divisor": 8.0},
        {"stamp_compact_variance": False},
    ],
)
@pytest.mark.parametrize("stamps_arg", [False, Cutouts(min_cutout_size=40, max_cutout_size=40)])
def test_lsst_image_alert_emulator_stamp_override_conflicts(
    override_kwargs: dict[str, Any],
    stamps_arg: bool | Cutouts,
) -> None:
    """Passing any stamp override with stamps=False or a Cutouts instance raises ValueError."""
    (key,) = override_kwargs.keys()
    with pytest.raises(ValueError, match=key):
        LSSTImageAlertEmulator(Gaussian(), stamps=stamps_arg, **override_kwargs)


def test_lsst_image_alert_emulator_validation_and_static_light() -> None:
    """Verify lenses/wrappers validation, type errors, version-assoc errors, and StaticLight wiring."""
    with pytest.raises(ValueError, match="light is None"):
        LSSTImageAlertEmulator(Gaussian(), lenses={"SNIa": object()})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="light is None"):
        LSSTImageAlertEmulator(Gaussian(), lens_wrappers={"SNIa": "wrap"})
    with pytest.raises(ValueError, match="bipartite"):
        LSSTImageAlertEmulator(Gaussian(), version="2026-03-01", position_sigma_floor=0.05)

    with pytest.raises(TypeError):
        LSSTImageAlertEmulator("not_a_psf")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TemplatesStage"):
        LSSTImageAlertEmulator(Gaussian(), templates="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="stamps"):
        LSSTImageAlertEmulator(Gaussian(), stamps="columns")  # type: ignore[arg-type]

    light_spec = {"SNIa": {"host": "sky"}}
    emu_light = LSSTImageAlertEmulator(Gaussian(), light=light_spec)
    assert isinstance(emu_light.stages[2], StaticLight)
    assert emu_light.stages[2].params == StaticLight(light_spec).params

    lens_light_spec = {"SLSN": {"g": "lens"}}
    lens_wrappers = {"SLSN": "sys"}
    emu_lens = LSSTImageAlertEmulator(Gaussian(), light=lens_light_spec, lens_wrappers=lens_wrappers)
    assert isinstance(emu_lens.stages[2], StaticLight)
    assert emu_lens.stages[2].params == StaticLight(lens_light_spec, lens_wrappers=lens_wrappers).params
    assert emu_lens.stages[2].params == {"SLSN": ("g.*", "sys.lens_dec", "sys.lens_ra")}


def test_lsst_image_alert_emulator_hand_assembled_parity(
    make_lsst_survey: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Verify preset matches an explicitly hand-assembled 14-stage PipelineEmulator bit-for-bit."""
    seeing = np.array([0.7, 0.75, 0.8], dtype=np.float64)
    pixel_scale = 0.2
    base_info = make_lsst_survey(
        filters=("r", "r", "r"),
        times=(60000.0, 60005.0, 60010.0),
        seeing=seeing,
        psf_footprint=GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2,
        pixel_scale=pixel_scale,
    )
    survey = SurveyInfo(
        base_info.obstable,
        passbands=base_info.passbands,
        noise_model=PoissonFluxNoiseModel(),
        survey_name="lsst",
        validate=False,
    )
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 50_000.0, "r"),
                    obs_dict(1, 60005.0, 45_000.0, "r"),
                    obs_dict(2, 60010.0, 0.0, "r"),
                ],
            )
        ]
    )

    psf = Gaussian()
    templates = PerfectTemplates()
    preset = LSSTImageAlertEmulator(psf, templates=templates)
    hand = PipelineEmulator(
        [
            FriendsOfFriendsScenes(16.0, max_rows_per_region=5_000, max_order=DEFAULT_MAX_HATS_ORDER),
            UsePSF(psf),
            StaticLightStage(),
            GaussianCandidates(min_snr=2.0),
            templates,
            ScienceAndDifference(),
            PixelDetection(detection_threshold=5.0, footprint_grow_nsigma=2.4, deblend=False),
            PixelMeasurement(max_centroid_shift=5.0, aperture_radius=12.0),
            Extendedness(exponent=0.5),
            VettingStage([ReliabilityStep(None, min_score=0.5, aperture_radius=12.0)]),
            BipartiteAssociation(radius=1.0, new_object_min_score=0.1),
            ObjectUpdate(history_window=360.0, bands=LSST_BANDS),
            ForcedSelection(history_threshold=2, min_score=0.5, history_window=360.0),
            PixelForced(include_science_flux=True),
        ],
        stamp_size=51,
    )

    out_preset = emulate_products(
        {"SNIa": nf}, [survey], emulators={"lsst": preset}, rng=42, progress_bar=False
    )
    out_hand = emulate_products({"SNIa": nf}, [survey], emulators={"lsst": hand}, rng=42, progress_bar=False)
    cat_preset = out_preset["lsst"]
    cat_hand = out_hand["lsst"]
    assert len(cat_preset) == 1
    lc = cat_preset["lightcurve"].iloc[0]
    assert int(lc["detected"].sum()) == 2
    assert int((~lc["detected"]).sum()) == 1
    assert_emulated_catalogs_equal(cat_preset, cat_hand)
