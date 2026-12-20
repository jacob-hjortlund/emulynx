"""Unit and end-to-end acceptance-oracle tests for LSST ReliabilityStep, preset, and registry."""

from __future__ import annotations

import datetime
import doctest
import importlib
import math
import pickle
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray

import emulynx
import emulynx.surveys.lsst as lsst_mod
from emulynx.components import SimulationRounds, build_component_table
from emulynx.emulate import _build_region_tasks, _SceneTableSlicer, emulate_products, get_default_emulator
from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import DEFAULT_MAX_HATS_ORDER
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler, seed_from_rng
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import (
    LIGHTCURVE_CORE_COLUMNS,
    OBJECT_CORE_COLUMNS,
    TRUTH_CORE_COLUMNS,
    assemble_region_output,
    decode_object_id,
)
from emulynx.surveys.lsst import (
    BipartiteAssociation,
    Extendedness,
    ForcedSelection,
    LSSTAlertEmulator,
    NearestNeighbourAssociation,
    ObjectUpdate,
    ReliabilityStep,
    expand_object_state,
)
from emulynx.surveys.lsst import extendedness as extendedness_mod
from emulynx.surveys.lsst import preset as preset_mod
from emulynx.surveys.lsst import summaries as summaries_mod
from emulynx.surveys.lsst.summaries import (
    BAND_FLUX_METRICS,
    BAND_UPDATES_SUBCOLUMNS,
    LSST_BANDS,
    OBJECT_DELTA_DET_COLUMNS,
)
from emulynx.tabular import (
    GaussianCandidates,
    GaussianDetection,
    GaussianForced,
    GaussianMeasurement,
)
from emulynx.vetting import ConstantVettingModel, DetectionDraws, VettingModel, VettingStage, VettingStep


class _SnrScoreModel(VettingModel):
    """Picklable custom numeric vetting model mapping ``snr`` to ``[0, 1)`` via ``snr / (snr + scale)``."""

    def __init__(self, scale: float = 10.0) -> None:
        self._scale = float(scale)

    @property
    def output_dtype(self) -> Any:
        return np.dtype(np.float64)

    @property
    def required_features(self) -> tuple[str, ...]:
        return ("snr",)

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> NDArray[np.float64]:
        _ = draws
        snr = features["snr"].to_numpy(dtype=np.float64)
        return np.asarray(snr / (snr + self._scale), dtype=np.float64)


class _FalsyScoreModel(VettingModel):
    """Picklable numeric vetting model whose ``__bool__`` returns ``False``."""

    def __init__(self, score: float = 0.75) -> None:
        self._score = float(score)

    def __bool__(self) -> bool:
        return False

    @property
    def output_dtype(self) -> Any:
        return np.dtype(np.float64)

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> NDArray[np.float64]:
        _ = features
        return np.full(len(draws), self._score, dtype=np.float64)


class _StringOutputModel(VettingModel):
    """Non-numeric vetting model used to verify numeric-output enforcement."""

    @property
    def output_dtype(self) -> Any:
        return pd.StringDtype()

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series:
        _ = draws
        return pd.Series(["ok"] * len(features), dtype=pd.StringDtype(), index=features.index)


def _pairwise_distinct_preset_kwargs(vetting_model: VettingModel) -> dict[str, Any]:
    """Return non-default kwargs across all 22 forwarded preset params."""
    return {
        "deblend": True,
        "vetting_model": vetting_model,
        "diff_noise_factor": {"r": 1.15, "g": 0.95, "i": 1.05},
        "interaction_radius": 14.5,
        "max_rows_per_region": 42_000,
        "margin": 11.25,
        "max_order": 6,
        "detection_threshold": 5.25,
        "footprint_grow_nsigma": 2.15,
        "max_centroid_shift": 4.25,
        "aperture_radius": 9.5,
        "extendedness_exponent": 0.75,
        "min_score": 0.42,
        "stamp_size": 41,
        "association_radius": 0.85,
        "position_sigma_floor": 0.045,
        "position_sigma_fallback": 0.23,
        "new_object_min_score": 0.17,
        "history_window": 185.0,
        "bands": ("r", "g", "i"),
        "forced_history_threshold": 1,
        "forced_min_score": 0.33,
    }


def _build_hand_assembled_lsst(
    *,
    deblend: bool = False,
    vetting_model: VettingModel | None = None,
    diff_noise_factor: float | Mapping[str, float] = 1.0,
    interaction_radius: float = 10.0,
    max_rows_per_region: int = 100_000,
    margin: float | None = None,
    max_order: int = DEFAULT_MAX_HATS_ORDER,
    detection_threshold: float = 5.0,
    footprint_grow_nsigma: float = 2.4,
    max_centroid_shift: float = 5.0,
    aperture_radius: float = 12.0,
    extendedness_exponent: float = 0.5,
    min_score: float = 0.5,
    stamp_size: int = 51,
    association_radius: float = 1.0,
    position_sigma_floor: float = 0.05,
    position_sigma_fallback: float = 0.2,
    new_object_min_score: float = 0.1,
    history_window: float = 360.0,
    bands: Sequence[str] = LSST_BANDS,
    forced_history_threshold: int = 2,
    forced_min_score: float = 0.5,
) -> PipelineEmulator:
    """Explicitly assemble the 10-stage tabular LSST ``PipelineEmulator`` for parity testing."""
    return PipelineEmulator(
        [
            FriendsOfFriendsScenes(
                interaction_radius,
                max_rows_per_region=max_rows_per_region,
                margin=margin,
                max_order=max_order,
            ),
            GaussianCandidates(),
            GaussianDetection(
                threshold=detection_threshold,
                footprint_grow_nsigma=footprint_grow_nsigma,
                max_centroid_shift=max_centroid_shift,
                deblend=deblend,
            ),
            GaussianMeasurement(
                aperture_radius=aperture_radius,
                max_centroid_shift=max_centroid_shift,
            ),
            Extendedness(exponent=extendedness_exponent),
            VettingStage(
                [
                    ReliabilityStep(
                        vetting_model,
                        min_score=min_score,
                        aperture_radius=aperture_radius,
                    )
                ]
            ),
            BipartiteAssociation(
                radius=association_radius,
                position_sigma_floor=position_sigma_floor,
                position_sigma_fallback=position_sigma_fallback,
                new_object_min_score=new_object_min_score,
            ),
            ObjectUpdate(history_window=history_window, bands=bands),
            ForcedSelection(
                history_threshold=forced_history_threshold,
                min_score=forced_min_score,
                history_window=history_window,
            ),
            GaussianForced(),
        ],
        stamp_size=stamp_size,
        diff_noise_factor=diff_noise_factor,
    )


def _build_multi_region_lsst_frame(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> NestedFrame:
    """Build a multi-scene sky patch spanning HEALPix borders across 3 LSST visits."""
    rng = np.random.default_rng(202612)
    rows: list[dict[str, Any]] = []
    cid = 0
    # 1 order-1 HEALPix boundary-straddling pair at (180 deg, 0 deg) + 7 interior blended pairs
    # + 10 bright isolated sources + 4 lower-SNR isolated sources (SNR ~ 9 for vetting rejection tests).
    for b_ra, b_dec in ((180.0, -0.5 / 3600.0), (180.0 - 0.5 / 3600.0, 1.0)):
        for k, flux_scale in enumerate((1.0, 0.5)):
            rows.append(
                comp_row(
                    cid,
                    b_ra + (k * 2.5) / 3600.0,
                    b_dec + (k * 0.8) / 3600.0,
                    [
                        obs_dict(0, 60000.0, 420.0 * flux_scale + 3.0 * cid, "r"),
                        obs_dict(1, 60010.0, 380.0 * flux_scale + 3.0 * cid, "g"),
                        obs_dict(2, 60020.0, 0.0, "i"),
                    ],
                )
            )
            cid += 1
    for _ in range(6):
        ra0, dec0 = float(rng.uniform(170.0, 190.0)), float(rng.uniform(-10.0, 10.0))
        for k, flux_scale in enumerate((1.0, 0.5)):
            rows.append(
                comp_row(
                    cid,
                    ra0 + (k * 2.5) / 3600.0,
                    dec0,
                    [
                        obs_dict(0, 60000.0, 400.0 * flux_scale + 5.0 * cid, "r"),
                        obs_dict(1, 60010.0, 350.0 * flux_scale + 5.0 * cid, "g"),
                        obs_dict(2, 60020.0, 0.0, "i"),
                    ],
                )
            )
            cid += 1
    for i_iso in range(14):
        ra0, dec0 = float(rng.uniform(170.0, 190.0)), float(rng.uniform(-10.0, 10.0))
        f0, f1 = (90.0, 90.0) if i_iso >= 10 else (260.0 + 4.0 * cid, 220.0 + 4.0 * cid)
        rows.append(
            comp_row(
                cid,
                ra0,
                dec0,
                [
                    obs_dict(0, 60000.0, f0, "r"),
                    obs_dict(1, 60010.0, f1, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                ],
            )
        )
        cid += 1
    return make_nested_frame(rows)


def test_reliability_step_defaults_and_validation() -> None:
    """ReliabilityStep sets LSST defaults, validates bounds/models, preserves falsy models, and pickles."""
    step = ReliabilityStep()
    assert isinstance(step, VettingStep)
    assert isinstance(step.model, ConstantVettingModel)
    assert step.model.score == 1.0
    assert step.model.pass_rate is None
    assert step.name == "lsst.reliability"
    assert step.column == "score"
    assert step.action == "filter"
    assert step.min_score == 0.5
    assert step.aperture_radius == 12.0
    assert step.feature_columns == ()

    with pytest.raises(AttributeError):
        step.aperture_radius = 8.0  # type: ignore[misc]

    for bad_score in (None, True, False, np.bool_(True), float("nan"), math.inf, -math.inf, "0.5"):
        with pytest.raises(ValueError, match="min_score"):
            ReliabilityStep(min_score=bad_score)  # type: ignore[arg-type]

    for bad_ap in (0.0, -1.0, None, True, False, np.bool_(False), float("nan"), math.inf, -math.inf, "12"):
        with pytest.raises(ValueError, match="aperture_radius"):
            ReliabilityStep(aperture_radius=bad_ap)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="boolean"):
        ReliabilityStep(ConstantVettingModel(pass_rate=0.5))

    with pytest.raises(ValueError, match="numeric"):
        ReliabilityStep(_StringOutputModel())

    with pytest.raises(TypeError, match="VettingModel"):
        ReliabilityStep(model="not_a_model")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="VettingStep.name"):
        ReliabilityStep(name="  ")

    snr_model = _SnrScoreModel(scale=5.0)
    custom = ReliabilityStep(snr_model, min_score=0.25, aperture_radius=8.5, name="custom.rel")
    assert custom.model is snr_model
    assert custom.name == "custom.rel"
    assert custom.column == "score"
    assert custom.action == "filter"
    assert custom.min_score == 0.25
    assert custom.aperture_radius == 8.5
    assert custom.feature_columns == ("snr",)
    assert custom.reads_columns == {"detections": ("snr",)}

    falsy_model = _FalsyScoreModel(0.75)
    assert not falsy_model
    falsy_step = ReliabilityStep(falsy_model)
    assert falsy_step.model is falsy_model

    for obj in (step, custom, falsy_step):
        rt = pickle.loads(pickle.dumps(obj))
        assert isinstance(rt, ReliabilityStep)
        assert rt.name == obj.name
        assert rt.column == obj.column
        assert rt.action == obj.action
        assert rt.min_score == obj.min_score
        assert rt.aperture_radius == obj.aperture_radius
        assert rt.feature_columns == obj.feature_columns


def test_lsst_alert_emulator_structure_forwarding_and_validation(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """LSSTAlertEmulator is a thin 10-stage subclass forwarding all args cleanly and enforcing validation."""
    preset = LSSTAlertEmulator()
    hand = _build_hand_assembled_lsst()
    assert isinstance(preset, PipelineEmulator)
    assert {
        k for k, v in vars(LSSTAlertEmulator).items() if callable(v) or isinstance(v, property | classmethod)
    } == {"__init__"}
    assert {k for k in LSSTAlertEmulator.__dict__ if not k.startswith("__")} == set()
    assert set(preset.__dict__) == set(hand.__dict__)

    snr_model = _SnrScoreModel(scale=12.0)
    custom_kwargs = _pairwise_distinct_preset_kwargs(snr_model)
    preset_custom = LSSTAlertEmulator(**custom_kwargs)

    assert preset_custom.stamp_size == 41
    assert preset_custom.diff_noise_factor == {"r": 1.15, "g": 0.95, "i": 1.05}
    assert [type(st) for st in preset_custom.stages] == [
        FriendsOfFriendsScenes,
        GaussianCandidates,
        GaussianDetection,
        GaussianMeasurement,
        Extendedness,
        VettingStage,
        BipartiteAssociation,
        ObjectUpdate,
        ForcedSelection,
        GaussianForced,
    ]
    s_fof, _, s_det, s_meas, s_ext, s_vet, s_assoc, s_upd, s_fsel, _ = preset_custom.stages
    assert isinstance(s_fof, FriendsOfFriendsScenes)
    assert s_fof.interaction_radius == 14.5
    assert s_fof.max_rows_per_region == 42_000
    assert s_fof.margin == 11.25
    assert s_fof.max_order == 6

    assert isinstance(s_det, GaussianDetection)
    assert s_det.threshold == 5.25
    assert s_det.footprint_grow_nsigma == 2.15
    assert s_det.max_centroid_shift == 4.25
    assert s_det.deblend is True

    assert isinstance(s_meas, GaussianMeasurement)
    assert s_meas.aperture_radius == 9.5
    assert s_meas.max_centroid_shift == 4.25

    assert isinstance(s_ext, Extendedness)
    assert s_ext.exponent == 0.75

    assert isinstance(s_vet, VettingStage) and len(s_vet.steps) == 1
    rel_step = s_vet.steps[0]
    assert isinstance(rel_step, ReliabilityStep)
    assert rel_step.model is snr_model
    assert rel_step.min_score == 0.42
    assert rel_step.aperture_radius == 9.5

    assert isinstance(s_assoc, BipartiteAssociation)
    assert s_assoc.radius == 0.85
    assert s_assoc.position_sigma_floor == 0.045
    assert s_assoc.position_sigma_fallback == 0.23
    assert s_assoc.new_object_min_score == 0.17

    assert isinstance(s_upd, ObjectUpdate)
    assert s_upd.history_window == 185.0
    assert s_upd.bands == ("r", "g", "i")

    assert isinstance(s_fsel, ForcedSelection)
    assert s_fsel.history_threshold == 1
    assert s_fsel.min_score == 0.33
    assert s_fsel.history_window == 185.0

    # Falsy vetting_model must be forwarded intact (never replaced by ConstantVettingModel(1.0)).
    falsy = _FalsyScoreModel(0.75)
    assert not falsy
    emu_falsy = LSSTAlertEmulator(vetting_model=falsy)
    falsy_vet = emu_falsy.stages[5]
    assert isinstance(falsy_vet, VettingStage)
    assert falsy_vet.steps[0].model is falsy

    # max_centroid_shift=0.0 is rejected by GaussianMeasurement.
    with pytest.raises(ValueError, match="max_centroid_shift"):
        LSSTAlertEmulator(max_centroid_shift=0.0)

    # Cross-stage interaction_radius check (6a): footprint growth (~1.63") + association (1.0") > 2.0".
    survey = make_survey_info("lsst", times=(60000.0, 60010.0), filters=("r", "g"))
    small_ir_noblend = LSSTAlertEmulator(deblend=False, interaction_radius=2.0, stamp_size=2)
    with pytest.raises(CompatibilityError, match="interaction_radius"):
        small_ir_noblend.check_compatibility(survey)
    LSSTAlertEmulator(deblend=True, interaction_radius=2.0, stamp_size=2).check_compatibility(survey)


def test_lsst_alert_emulator_matches_hand_assembled_pipeline_identically(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Default, pickled, and customized LSSTAlertEmulator match hand-assembled pipelines bit-for-bit."""
    survey = make_survey_info("lsst", times=(60000.0, 60010.0, 60020.0), filters=("r", "g", "i"))
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 500.0, "r"),
                    obs_dict(1, 60010.0, 450.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                ],
            ),
            comp_row(
                1,
                180.0 + 1.4 / 3600.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 300.0, "r"),
                    obs_dict(1, 60010.0, 260.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                ],
            ),
        ]
    )

    preset = LSSTAlertEmulator()
    hand = _build_hand_assembled_lsst()
    out_preset = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": preset}, rng=11, progress_bar=False
    )["lsst"]
    out_hand = emulate_products({"SNIa": nf}, survey, emulators={"lsst": hand}, rng=11, progress_bar=False)[
        "lsst"
    ]
    assert len(out_preset) > 0
    assert_emulated_catalogs_equal(out_preset, out_hand)

    preset_rt = pickle.loads(pickle.dumps(preset))
    assert isinstance(preset_rt, LSSTAlertEmulator)
    out_rt = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": preset_rt}, rng=11, progress_bar=False
    )["lsst"]
    assert_emulated_catalogs_equal(out_preset, out_rt)

    custom_kwargs = _pairwise_distinct_preset_kwargs(_SnrScoreModel(scale=12.0))
    out_pc = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": LSSTAlertEmulator(**custom_kwargs)},
        rng=19,
        progress_bar=False,
    )["lsst"]
    out_hc = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": _build_hand_assembled_lsst(**custom_kwargs)},
        rng=19,
        progress_bar=False,
    )["lsst"]
    assert len(out_pc) > 0
    assert_emulated_catalogs_equal(out_pc, out_hc)


def test_default_lsst_registry_fresh_subprocess_and_reload(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Bare ``import emulynx`` registers ``'lsst'``, reload works, and emulate_products uses it."""
    code = (
        "import emulynx; "
        "e1 = emulynx.get_default_emulator('lsst'); "
        "e2 = emulynx.get_default_emulator('  LSST '); "
        "assert e1 is not None and type(e1).__name__ == 'LSSTAlertEmulator'; "
        "assert e2 is not None and type(e2).__name__ == 'LSSTAlertEmulator' and e1 is not e2"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    reloaded = importlib.reload(lsst_mod)
    emu_after = get_default_emulator("lsst")
    assert isinstance(emu_after, reloaded.LSSTAlertEmulator)
    assert isinstance(emulynx.get_default_emulator("LSST"), LSSTAlertEmulator)

    survey = make_survey_info("lsst", times=(60000.0, 60010.0), filters=("r", "g"))
    nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 500.0, "r"), obs_dict(1, 60010.0, 450.0, "g")])]
    )
    out_default = emulate_products({"SNIa": nf}, [survey], rng=42, progress_bar=False)
    out_explicit = emulate_products(
        {"SNIa": nf}, [survey], emulators={"lsst": LSSTAlertEmulator()}, rng=42, progress_bar=False
    )
    assert list(out_default) == ["lsst"]
    assert_emulated_catalogs_equal(out_default["lsst"], out_explicit["lsst"])


def test_e2e_isolated_and_lensed_scenes_alerts_forced_truth_and_blinding(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """E2E isolated + lensed scenes verify visit-2 forced start, 360d expiry, deblend, truth, blinding."""
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60020.0, 60420.0),
        filters=("r", "g", "i", "z"),
        rotation=(0.0, 15.0, 30.0, 45.0),
    )

    nf_sn = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 500.0, "r"),
                    obs_dict(1, 60010.0, 450.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60420.0, 0.0, "z"),
                ],
            )
        ]
    )
    # Close strongly lensed pair: 1.4" apart (> 1.0" assoc radius & > 2*sigma, < 2*2.4*sigma footprint merge).
    # Asymmetric fluxes (800 vs 400 nJy) keep merged peak selection deterministic across visits.
    nf_lens = make_nested_frame(
        [
            comp_row(
                0,
                181.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 800.0, "r"),
                    obs_dict(1, 60010.0, 760.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60420.0, 0.0, "z"),
                ],
            ),
            comp_row(
                1,
                181.0 + 1.4 / 3600.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 400.0, "r"),
                    obs_dict(1, 60010.0, 380.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60420.0, 0.0, "z"),
                ],
            ),
        ],
        params={"lens.system_id": [42, 42]},
    )

    results = {"SNIa": SimulationRounds((nf_sn,)), "glSNIa": nf_lens}
    out_merged = emulate_products(
        results,
        [survey],
        emulators={"lsst": LSSTAlertEmulator(deblend=False)},
        group_cols={"glSNIa": "lens.system_id"},
        rng=101,
        progress_bar=False,
    )["lsst"]
    out_split = emulate_products(
        results,
        [survey],
        emulators={"lsst": LSSTAlertEmulator(deblend=True)},
        group_cols={"glSNIa": "lens.system_id"},
        rng=101,
        progress_bar=False,
    )["lsst"]

    assert len(out_merged) == 2
    assert len(out_split) == 3

    expected_top_band_cols = tuple(f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS)
    expected_det_delta_cols = tuple(name for name, _ in OBJECT_DELTA_DET_COLUMNS)
    expected_bu_cols = tuple(name for name, _ in BAND_UPDATES_SUBCOLUMNS)
    for cat in (out_merged, out_split):
        assert_catalog_blinded(cat)
        assert tuple(cat.columns) == (
            *OBJECT_CORE_COLUMNS,
            *expected_top_band_cols,
            "lightcurve",
            "truth",
            "band_updates",
        )
        assert tuple(cat["lightcurve"].nest.columns) == (
            *LIGHTCURVE_CORE_COLUMNS,
            "extendedness",
            "score",
            *expected_det_delta_cols,
        )
        assert tuple(cat["truth"].nest.columns) == TRUTH_CORE_COLUMNS
        assert tuple(cat["band_updates"].nest.columns) == expected_bu_cols

        for i in range(len(cat)):
            assert int(cat["n_detections"].iloc[i]) == 2
            assert float(cat["first_mjd"].iloc[i]) == 60000.0
            assert float(cat["last_mjd"].iloc[i]) == 60010.0
            assert np.isfinite(cat["ra_err"].iloc[i]) and float(cat["ra_err"].iloc[i]) > 0.0
            assert np.isfinite(cat["dec_err"].iloc[i]) and float(cat["dec_err"].iloc[i]) > 0.0

            lc = cat["lightcurve"].iloc[i]
            # Visit 3 (mjd=60420, +410d after last detection) must be absent (forced photometry turned off).
            assert list(lc["obs_idx"]) == [0, 1, 2]
            assert list(lc["detected"]) == [True, True, False]
            # Visit 0: first detection -> detected=True, null forced_flux, score==1.0.
            assert pd.isna(lc["forced_flux"].iloc[0]) and pd.isna(lc["forced_fluxerr"].iloc[0])
            assert float(lc["score"].iloc[0]) == 1.0
            # Visit 1: second detection -> detected=True AND finite forced_flux/forced_fluxerr.
            assert np.isfinite(lc["forced_flux"].iloc[1]) and np.isfinite(lc["forced_fluxerr"].iloc[1])
            assert float(lc["score"].iloc[1]) == 1.0
            # Visit 2: zero-flux visit -> detected=False, sky-noise forced photometry only.
            assert pd.isna(lc["flux"].iloc[2]) and pd.isna(lc["snr"].iloc[2]) and pd.isna(lc["score"].iloc[2])
            assert np.isfinite(lc["forced_flux"].iloc[2])
            assert float(lc["forced_fluxerr"].iloc[2]) == pytest.approx(10.0)

    # deblend=False: 1 merged lensed object carrying both truth components with shared group_id.
    merged_lens_truths = [
        out_merged["truth"].iloc[i]
        for i in range(len(out_merged))
        if "glSNIa" in set(out_merged["truth"].iloc[i]["class_label"].tolist())
    ]
    assert len(merged_lens_truths) == 1
    assert len(merged_lens_truths[0]) == 2
    assert set(merged_lens_truths[0]["group_id"].tolist()) == {"glSNIa:r0:42"}

    # deblend=True: 2 separate lensed objects linked by shared group_id in truth.
    split_lens_truths = [
        out_split["truth"].iloc[i]
        for i in range(len(out_split))
        if "glSNIa" in set(out_split["truth"].iloc[i]["class_label"].tolist())
    ]
    assert len(split_lens_truths) == 2
    for t_df in split_lens_truths:
        assert set(t_df["group_id"].tolist()) == {"glSNIa:r0:42"}


def test_e2e_border_invariance_and_partition_parity(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Coarse vs. fine HATS partitions match bit-identically and replicated border scenes agree pre-filter."""
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60020.0),
        filters=("r", "g", "i"),
        rotation=(0.0, 20.0, 40.0),
    )
    nf = _build_multi_region_lsst_frame(make_nested_frame, comp_row, obs_dict)

    emu_coarse = LSSTAlertEmulator(max_rows_per_region=100_000, max_order=6)
    emu_fine = LSSTAlertEmulator(max_rows_per_region=6, max_order=6)

    # Build production region tasks and confirm the (180 deg, 0 deg) pair is replicated across >= 2 regions.
    comp_table = build_component_table({"SNIa": nf}, survey_idx=0)
    ra_np = comp_table.components["ra"].to_numpy(dtype=np.float64)
    dec_np = comp_table.components["dec"].to_numpy(dtype=np.float64)
    labels = emu_fine.scene_stage.group(ra_np, dec_np)
    assert int(labels[0]) == int(labels[1])
    border_sid = int(labels[0])
    n_scenes = int(labels.max()) + 1
    scene_groups: list[list[int]] = [[] for _ in range(n_scenes)]
    for tid, sid in enumerate(labels.tolist()):
        scene_groups[int(sid)].append(tid)
    master_seed = seed_from_rng(77)
    tasks = _build_region_tasks(
        comp_table,
        scene_groups,
        labels,
        emulator=emu_fine,
        survey_info=survey,
        master_seed=master_seed,
    )
    border_tasks = [t for t in tasks if any(sid == border_sid for sid, _ in t.scene_entries)]
    assert len(tasks) > 1 and len(border_tasks) >= 2

    out_coarse = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu_coarse}, rng=77, progress_bar=False
    )["lsst"]
    out_fine = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu_fine}, rng=77, progress_bar=False
    )["lsst"]
    assert len(out_fine) == 22  # 8 merged pairs + 14 isolated sources
    assert len({decode_object_id(int(oid))[:2] for oid in out_fine["object_id"].tolist()}) > 1
    assert_emulated_catalogs_equal(out_coarse, out_fine, ignore_object_id_and_order=True)

    # Direct pre-filter border invariance: slice the boundary scene from each adjacent task's own table.
    sampler = KeyedSampler(seed=master_seed, survey_name=survey.survey_name, obstable=survey.obstable)
    region_results = []
    for task in border_tasks:
        scene_tids = next(tids for sid, tids in task.scene_entries if sid == border_sid)
        reg_scene_ct = _SceneTableSlicer(task.region_components).slice_scene(scene_tids)
        region_results.append(
            emu_fine.run_scene(
                reg_scene_ct,
                scene_id=border_sid,
                region=task.region,
                survey_info=survey,
                sampler=sampler,
            )
        )
    ref_res = region_results[0]
    assert ref_res.objects is not None and len(ref_res.objects) > 0
    assert len(ref_res.history.detections) > 0 and len(ref_res.history.forced) > 0
    for other_res in region_results[1:]:
        assert other_res.objects is not None
        pd.testing.assert_frame_equal(
            ref_res.objects.drop(columns=["scene_id"]),
            other_res.objects.drop(columns=["scene_id"]),
            check_exact=True,
            check_dtype=True,
        )
        pd.testing.assert_frame_equal(
            ref_res.history.detections.drop(columns=["scene_id"]),
            other_res.history.detections.drop(columns=["scene_id"]),
            check_exact=True,
            check_dtype=True,
        )
        pd.testing.assert_frame_equal(
            ref_res.history.forced.drop(columns=["scene_id"]),
            other_res.history.forced.drop(columns=["scene_id"]),
            check_exact=True,
            check_dtype=True,
        )

    # Post-filter deduplication across all replicated adjacent regions keeps each object exactly once.
    kept_counts = [
        len(
            assemble_region_output(
                [res],
                declared_columns=emu_fine.declared_columns,
                obstable=survey.obstable,
                stamp_size=emu_fine.stamp_size,
                region=task.region,
                n_stages=len(emu_fine.stages),
                margin=emu_fine.scene_stage.margin,
            )[0]
        )
        for res, task in zip(region_results, border_tasks, strict=True)
    ]
    assert sum(kept_counts) == len(ref_res.objects)


def test_e2e_row_shuffle_and_reassigned_id_invariance(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Outputs are bit-identical under both ID-preserving shuffles and reassigned sequential IDs."""
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60020.0),
        filters=("r", "g", "i"),
        rotation=(0.0, 20.0, 40.0),
    )
    nf = _build_multi_region_lsst_frame(make_nested_frame, comp_row, obs_dict)
    emu = LSSTAlertEmulator(max_rows_per_region=6, max_order=6)

    out_ref = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=77, progress_bar=False)[
        "lsst"
    ]

    # (a) ID-preserving row shuffle.
    perm = np.random.default_rng(123).permutation(len(nf))
    nf_shuf = nf.iloc[perm].reset_index(drop=True)
    out_shuf = emulate_products(
        {"SNIa": nf_shuf}, survey, emulators={"lsst": emu}, rng=77, progress_bar=False
    )["lsst"]
    assert_emulated_catalogs_equal(out_ref, out_shuf)

    # (b) Reassigned sequential IDs so ComponentTable preserves the shuffled row order into stages.
    nf_reid = nf_shuf.copy(deep=True)
    nf_reid["id"] = pd.Series(range(len(nf_reid)), dtype=pd.Int64Dtype())
    out_reid = emulate_products(
        {"SNIa": nf_reid}, survey, emulators={"lsst": emu}, rng=77, progress_bar=False
    )["lsst"]
    assert list(out_reid["object_id"]) == list(out_ref["object_id"])
    assert_emulated_catalogs_equal(out_ref, out_reid, ignore_truth_ids=True)
    # Map reassigned truth row pointers back through perm to confirm exact component membership per object.
    for t_ref, t_reid in zip(out_ref["truth"].tolist(), out_reid["truth"].tolist(), strict=True):
        orig_rows = {int(r) for r in t_ref["row"].tolist()}
        mapped_rows = {int(perm[int(r)]) for r in t_reid["row"].tolist()}
        assert mapped_rows == orig_rows


def test_e2e_spawn_pool_parity_and_runtime_reliability_filtering(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    spawn_pool: ProcessPoolExecutor,
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Default and filtering custom-model LSSTAlertEmulator match serial vs. spawn_pool bit-identically."""
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60020.0),
        filters=("r", "g", "i"),
        rotation=(0.0, 20.0, 40.0),
    )
    nf = _build_multi_region_lsst_frame(make_nested_frame, comp_row, obs_dict)
    emu_default = LSSTAlertEmulator(max_rows_per_region=6, max_order=6)

    out_serial = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu_default}, rng=77, progress_bar=False
    )["lsst"]
    out_pool = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu_default},
        rng=77,
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(out_serial, out_pool)

    # Custom numeric VettingModel reading "snr" with scale=18.0 -> score >= 0.5 requires SNR >= 18,
    # genuinely rejecting the 4 lower-SNR (SNR ~ 9) isolated sources while retaining the 18 bright scenes.
    emu_snr = LSSTAlertEmulator(
        vetting_model=_SnrScoreModel(scale=18.0),
        min_score=0.5,
        max_rows_per_region=6,
        max_order=6,
    )
    out_snr_serial = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu_snr}, rng=77, progress_bar=False
    )["lsst"]
    out_snr_pool = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu_snr},
        rng=77,
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(out_snr_serial, out_snr_pool)

    n_det_default = int(out_serial["n_detections"].sum())
    n_det_filtered = int(out_snr_serial["n_detections"].sum())
    assert len(out_serial) == 22
    assert len(out_snr_serial) == 18
    assert 0 < n_det_filtered < n_det_default

    scores_all = np.concatenate(
        [
            lc.loc[lc["detected"], "score"].to_numpy(dtype=np.float64)
            for lc in out_snr_serial["lightcurve"].tolist()
        ]
    )
    assert scores_all.size == n_det_filtered
    assert bool(np.all((scores_all >= 0.5) & (scores_all < 1.0)))


def test_e2e_missing_score_unvetted_pipeline_fallback(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Hand-assembled LSST pipeline omitting VettingStage runs cleanly with implicit score=1.0."""
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60020.0, 60420.0),
        filters=("r", "g", "i", "z"),
    )
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 500.0, "r"),
                    obs_dict(1, 60010.0, 450.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60420.0, 0.0, "z"),
                ],
            )
        ]
    )
    unvetted_emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(10.0),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            Extendedness(),
            BipartiteAssociation(),
            ObjectUpdate(),
            ForcedSelection(),
            GaussianForced(),
        ],
        stamp_size=51,
    )

    out_unvetted = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": unvetted_emu}, rng=55, progress_bar=False
    )["lsst"]
    out_preset = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": LSSTAlertEmulator()}, rng=55, progress_bar=False
    )["lsst"]

    assert len(out_unvetted) == 1
    assert "score" not in out_unvetted["lightcurve"].nest.columns
    assert tuple(out_unvetted["lightcurve"].nest.columns) == (
        *LIGHTCURVE_CORE_COLUMNS,
        "extendedness",
        *(name for name, _ in OBJECT_DELTA_DET_COLUMNS),
    )

    lc_unv = out_unvetted["lightcurve"].iloc[0]
    lc_pre = out_preset["lightcurve"].iloc[0]
    assert list(lc_unv["obs_idx"]) == [0, 1, 2]
    assert list(lc_unv["detected"]) == [True, True, False]
    assert pd.isna(lc_unv["forced_flux"].iloc[0])
    assert np.isfinite(lc_unv["forced_flux"].iloc[1]) and np.isfinite(lc_unv["forced_flux"].iloc[2])
    pd.testing.assert_frame_equal(
        lc_unv,
        lc_pre.drop(columns=["score"]),
        check_exact=True,
        check_dtype=True,
    )


def test_lsst_version_boundaries_overrides_and_behavior(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Historical LSST version= enforces exact milestone cutoffs, overrides, errors, and E2E behavior."""
    # (a) Exact milestone boundaries across str and datetime.date keys.
    expected_cases: list[tuple[Any, type[BipartiteAssociation | NearestNeighbourAssociation], float]] = [
        ("2026-02-24", NearestNeighbourAssociation, 0.1),
        (datetime.date(2026, 2, 24), NearestNeighbourAssociation, 0.1),
        ("2026-02-25", NearestNeighbourAssociation, 0.5),
        (datetime.date(2026, 2, 25), NearestNeighbourAssociation, 0.5),
        ("2026-06-24", NearestNeighbourAssociation, 0.5),
        ("2026-06-25", BipartiteAssociation, 0.5),
        ("latest", BipartiteAssociation, 0.5),
        (None, BipartiteAssociation, 0.5),
        (datetime.date(2026, 7, 1), BipartiteAssociation, 0.5),
    ]
    hand_attrs = set(_build_hand_assembled_lsst().__dict__)
    for ver, exp_assoc_cls, exp_min_score in expected_cases:
        emu = LSSTAlertEmulator(version=ver)
        assert set(emu.__dict__) == hand_attrs
        vet_stage = emu.stages[5]
        assoc_stage = emu.stages[6]
        assert isinstance(vet_stage, VettingStage)
        assert isinstance(vet_stage.steps[0], ReliabilityStep)
        assert vet_stage.steps[0].min_score == exp_min_score
        assert type(assoc_stage) is exp_assoc_cls
        if isinstance(assoc_stage, BipartiteAssociation):
            assert assoc_stage.position_sigma_floor == 0.05
            assert assoc_stage.position_sigma_fallback == 0.2

    # (b) Explicit keyword overrides take precedence over version defaults.
    emu_pre_ovr = LSSTAlertEmulator(version="2026-02-01", min_score=0.3)
    assert type(emu_pre_ovr.stages[6]) is NearestNeighbourAssociation
    assert isinstance(emu_pre_ovr.stages[5], VettingStage)
    assert emu_pre_ovr.stages[5].steps[0].min_score == 0.3
    emu_pre_rt = pickle.loads(pickle.dumps(emu_pre_ovr))
    assert type(emu_pre_rt.stages[6]) is NearestNeighbourAssociation
    assert isinstance(emu_pre_rt.stages[5], VettingStage)
    assert emu_pre_rt.stages[5].steps[0].min_score == 0.3

    emu_post_ovr = LSSTAlertEmulator(
        version="2026-07-01",
        min_score=0.2,
        position_sigma_floor=0.03,
        position_sigma_fallback=0.15,
    )
    assert isinstance(emu_post_ovr.stages[6], BipartiteAssociation)
    assert emu_post_ovr.stages[6].position_sigma_floor == 0.03
    assert emu_post_ovr.stages[6].position_sigma_fallback == 0.15
    assert isinstance(emu_post_ovr.stages[5], VettingStage)
    assert emu_post_ovr.stages[5].steps[0].min_score == 0.2

    # (c) Error handling: bipartite-only kwargs on pre-2026-06-25, datetime.datetime/non-str, malformed dates.
    with pytest.raises(ValueError, match="position_sigma_floor"):
        LSSTAlertEmulator(version="2026-06-24", position_sigma_floor=0.04)
    with pytest.raises(ValueError, match="position_sigma_fallback"):
        LSSTAlertEmulator(version="2026-06-24", position_sigma_fallback=0.15)

    for bad_type in (datetime.datetime(2026, 7, 1, 0, 0), True, False, 20260701):
        with pytest.raises(TypeError, match="version"):
            LSSTAlertEmulator(version=bad_type)  # type: ignore[arg-type]

    for bad_str in ("2026-2-1", "2026-02-30", "2026/02/25", "earliest", "", "2026-02-25\n"):
        with pytest.raises(ValueError, match="version"):
            LSSTAlertEmulator(version=bad_str)

    # (d) Behavioral E2E reliability threshold + forced_min_score=0.5 interaction.
    survey_rel = make_survey_info("lsst", times=(60000.0, 60010.0, 60020.0), filters=("r", "g", "i"))
    nf_rel = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 500.0, "r"),
                    obs_dict(1, 60010.0, 450.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                ],
            )
        ]
    )
    score_03 = ConstantVettingModel(score=0.3)
    out_pre_default_forced = emulate_products(
        {"SNIa": nf_rel},
        survey_rel,
        emulators={"lsst": LSSTAlertEmulator(version="2026-02-24", vetting_model=score_03)},
        rng=41,
        progress_bar=False,
    )["lsst"]
    assert len(out_pre_default_forced) == 1
    assert int(out_pre_default_forced["n_detections"].iloc[0]) == 2
    lc_pre_def = out_pre_default_forced["lightcurve"].iloc[0]
    assert list(lc_pre_def["obs_idx"]) == [0, 1]
    assert bool(lc_pre_def["forced_flux"].isna().all())

    out_pre_low_forced = emulate_products(
        {"SNIa": nf_rel},
        survey_rel,
        emulators={
            "lsst": LSSTAlertEmulator(version="2026-02-24", vetting_model=score_03, forced_min_score=0.2)
        },
        rng=41,
        progress_bar=False,
    )["lsst"]
    assert len(out_pre_low_forced) == 1
    lc_pre_low = out_pre_low_forced["lightcurve"].iloc[0]
    assert list(lc_pre_low["obs_idx"]) == [0, 1, 2]
    assert list(lc_pre_low["detected"]) == [True, True, False]
    assert np.isfinite(lc_pre_low["forced_flux"].iloc[1]) and np.isfinite(lc_pre_low["forced_flux"].iloc[2])

    out_post_rel = emulate_products(
        {"SNIa": nf_rel},
        survey_rel,
        emulators={"lsst": LSSTAlertEmulator(version="2026-02-25", vetting_model=score_03)},
        rng=41,
        progress_bar=False,
    )["lsst"]
    assert len(out_post_rel) == 0

    # (e) Behavioral E2E NN vs. bipartite association switch on competing-pair geometry:
    # Visit 0 spawns o0 at 0.0" and o1 at +0.7"; Visit 1 yields d0 at -0.1" and d1 at +0.2".
    # NN greedily matches d0->o0 leaving d1 unmatched (3 objects); Bipartite matches d0->o0 & d1->o1 (2).
    survey_assoc = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0),
        filters=("r", "g"),
        seeing=0.20,
        pixel_scale=0.05,
        noise_err=5.0,
    )
    nf_assoc = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 2000.0, "r"), obs_dict(1, 60010.0, 0.0, "g")]),
            comp_row(
                1,
                180.0 + 0.7 / 3600.0,
                0.0,
                [obs_dict(0, 60000.0, 2000.0, "r"), obs_dict(1, 60010.0, 0.0, "g")],
            ),
            comp_row(
                2,
                180.0 - 0.1 / 3600.0,
                0.0,
                [obs_dict(0, 60000.0, 0.0, "r"), obs_dict(1, 60010.0, 2000.0, "g")],
            ),
            comp_row(
                3,
                180.0 + 0.2 / 3600.0,
                0.0,
                [obs_dict(0, 60000.0, 0.0, "r"), obs_dict(1, 60010.0, 2000.0, "g")],
            ),
        ]
    )
    out_nn = emulate_products(
        {"SNIa": nf_assoc},
        survey_assoc,
        emulators={"lsst": LSSTAlertEmulator(deblend=True, version="2026-06-24")},
        rng=17,
        progress_bar=False,
    )["lsst"]
    out_bp = emulate_products(
        {"SNIa": nf_assoc},
        survey_assoc,
        emulators={"lsst": LSSTAlertEmulator(deblend=True, version="2026-06-25")},
        rng=17,
        progress_bar=False,
    )["lsst"]
    assert len(out_nn) == 3
    assert sorted(out_nn["n_detections"].tolist()) == [1, 1, 2]
    assert len(out_bp) == 2
    assert sorted(out_bp["n_detections"].tolist()) == [2, 2]


def test_lsst_preset_full_10stage_e2e_extendedness_expand_and_apdb_docs(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """Full 10-stage LSSTAlertEmulator emits extendedness, expands identically blinded, and finishes docs."""
    # 1" seeing at 0.2"/px: isolated source near 0 extendedness vs 0.8" equal-flux blend elevated (~0.815),
    # plus a forced-only visit (obs 2) and a >360d aging visit (obs 3) triggering band_updates.
    survey = make_survey_info(
        "lsst",
        times=(60000.0, 60010.0, 60020.0, 60365.0),
        filters=("r", "g", "i", "i"),
        seeing=1.0,
        pixel_scale=0.2,
        noise_err=5.0,
    )
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 2000.0, "r"),
                    obs_dict(1, 60010.0, 1800.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60365.0, 1900.0, "i"),
                ],
            ),
            comp_row(
                1,
                181.0 - 0.4 / 3600.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 2000.0, "r"),
                    obs_dict(1, 60010.0, 1800.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60365.0, 1900.0, "i"),
                ],
            ),
            comp_row(
                2,
                181.0 + 0.4 / 3600.0,
                0.0,
                [
                    obs_dict(0, 60000.0, 2000.0, "r"),
                    obs_dict(1, 60010.0, 1800.0, "g"),
                    obs_dict(2, 60020.0, 0.0, "i"),
                    obs_dict(3, 60365.0, 1900.0, "i"),
                ],
            ),
        ]
    )
    out = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": LSSTAlertEmulator()}, rng=73, progress_bar=False
    )["lsst"]
    assert len(out) == 2
    assert_catalog_blinded(out)

    # Identify isolated (near ra=180) vs blended pair (near ra=181).
    iso_idx = int(np.argmin(np.abs(out["ra"].to_numpy(dtype=np.float64) - 180.0)))
    blend_idx = 1 - iso_idx
    lc_iso = out["lightcurve"].iloc[iso_idx]
    lc_blend = out["lightcurve"].iloc[blend_idx]

    for lc in (lc_iso, lc_blend):
        det_ext = lc.loc[lc["detected"], "extendedness"].to_numpy(dtype=np.float64)
        forced_ext = lc.loc[~lc["detected"], "extendedness"]
        assert det_ext.size == 3
        assert bool(np.all(np.isfinite(det_ext) & (det_ext >= 0.0) & (det_ext <= 1.0)))
        assert len(forced_ext) == 1 and bool(forced_ext.isna().all())

    assert float(lc_iso.loc[lc_iso["detected"], "extendedness"].mean()) < 0.05
    assert float(lc_blend.loc[lc_blend["detected"], "extendedness"].mean()) > 0.7

    # expand_object_state matches blinded output bit-for-bit and matches top-level 55 cols on final alert.
    exp_full = expand_object_state(out)
    exp_blinded = expand_object_state(out.drop(columns=["truth"]))
    arr_full = pa.array(exp_full["object_state"].array)
    arr_blind = pa.array(exp_blinded["object_state"].array)
    assert arr_full.equals(arr_blind)

    dia_cols = [
        "ra",
        "dec",
        "ra_err",
        "dec_err",
        "n_detections",
        "first_mjd",
        "last_mjd",
        *(f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS),
    ]
    assert len(dia_cols) == 55
    for i in range(len(out)):
        assert len(out["band_updates"].iloc[i]) == 1
        st_df = exp_full["object_state"].iloc[i]
        assert len(st_df) == 3
        last_row = st_df.iloc[-1]
        for col in dia_cols:
            top_v = out[col].iloc[i]
            snap_v = last_row[col]
            if pd.isna(top_v):
                assert pd.isna(snap_v)
            else:
                assert snap_v == top_v

    # APDB correspondence docs have no remaining forthcoming markers and doctests are clean.
    assert "forthcoming" not in (LSSTAlertEmulator.__doc__ or "").lower()
    for mod in (preset_mod, summaries_mod, extendedness_mod):
        res = doctest.testmod(mod)
        assert res.failed == 0
