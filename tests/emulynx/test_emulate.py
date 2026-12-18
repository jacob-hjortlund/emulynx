"""End-to-end and unit tests for emulynx.emulate and default emulator registry."""

from __future__ import annotations

import math
import multiprocessing
import multiprocessing.pool
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils.parallelization_utils import JoblibExecutor
from nested_pandas import NestedFrame
from numpy.typing import NDArray

import emulynx.emulate as emulate_mod
from emulynx.components import DEFAULT_CLASS_LABEL, ClassRound, SimulationRounds
from emulynx.emulate import emulate_products, get_default_emulator, register_default_emulator
from emulynx.exceptions import RegionBorderError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import (
    LIGHTCURVE_CORE_COLUMNS,
    OBJECT_CORE_COLUMNS,
    TRUTH_CORE_COLUMNS,
    decode_object_id,
    encode_object_id,
)
from emulynx.stages import (
    AssociationStage,
    BaseVettingStage,
    CandidatesStage,
    DetectionStage,
    ForcedPhotometryStage,
    ForcedSelectionStage,
    MeasurementStage,
    ObjectUpdateStage,
    PSFStage,
    SceneStage,
    ScienceAndDifferenceStage,
    Stage,
    StaticLightStage,
    TemplatesStage,
)
from emulynx.workspace import (
    ColumnSpec,
    DetectionRowRef,
    ObjectRowRef,
    ResolvedPayload,
    Workspace,
)


def _make_survey(name: str, *, n_visits: int = 2, rotation: list[float] | None = None) -> SurveyInfo:
    """Build a synthetic photometric SurveyInfo centered near (180, 0) with n_visits."""
    pixel_scale = 0.2
    if n_visits == 0:
        table = pd.DataFrame(
            {
                "ra": pd.Series([], dtype=np.float64),
                "dec": pd.Series([], dtype=np.float64),
                "time": pd.Series([], dtype=np.float64),
                "filter": pd.Series([], dtype=object),
                "seeing": pd.Series([], dtype=np.float64),
                "psf_footprint": pd.Series([], dtype=np.float64),
            }
        )
    else:
        seeing = np.full(n_visits, 0.8, dtype=np.float64)
        psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2
        rot = [0.0] * n_visits if rotation is None else rotation
        table = pd.DataFrame(
            {
                "ra": [180.0 + 0.01 * i for i in range(n_visits)],
                "dec": [0.0 for _ in range(n_visits)],
                "time": [60000.0 + float(i) for i in range(n_visits)],
                "filter": ["r" if i % 2 == 0 else "g" for i in range(n_visits)],
                "seeing": seeing,
                "psf_footprint": psf_footprint,
                "rotation": rot,
            }
        )
    obstable = ObsTable(table, pixel_scale=pixel_scale, survey_name=name)
    passbands = PassbandGroup(
        [
            Passband(np.array([[5500.0, 1.0], [7000.0, 1.0]]), survey=name, filter_name="r"),
            Passband(np.array([[4000.0, 1.0], [5500.0, 1.0]]), survey=name, filter_name="g"),
        ]
    )
    return SurveyInfo(
        obstable=obstable,
        passbands=passbands,
        noise_model=ConstantFluxNoiseModel(10.0),
    )


class _SingleSceneStage(SceneStage):
    """Put every component into scene 0 to exercise blended multi-component scenes."""

    def group(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.int64]:
        """Assign all components to scene label 0."""
        return np.zeros(len(ra), dtype=np.int64)


class _StubDetect(DetectionStage):
    """Detect every positive-flux component at the current visit with keyed noise and deferred payload."""

    reads = ("components",)
    writes = ("detections",)
    columns = (ColumnSpec("det_tag", "detection", str),)
    params = {"SNIa": ("sn.amp",)}
    group_invariant_params = {"glSNIa": ("lens.z_lens",)}

    def __init__(self, *, record_finalize: list[tuple[str, list[ResolvedPayload]]] | None = None) -> None:
        self._record_finalize = record_finalize

    def run(self, work: Workspace) -> None:
        """Emit one noisy detection per component with flux_perfect > 0 at current visit."""
        assert work.visit is not None
        assert work.visit.sigma_f is not None
        obs = work["components"].observations
        v_obs = obs[(obs["obs_idx"] == work.visit.obs_idx) & (obs["flux_perfect"] > 0.0)]
        if len(v_obs) == 0:
            work["detections"] = None
            return
        rows: list[dict[str, Any]] = []
        for row_i, (_, r) in enumerate(v_obs.iterrows()):
            flux_true = float(r["flux_perfect"])
            err = float(work.visit.sigma_f(flux_true))
            z = float(work.sampler.normal("stub_det", work.visit.obs_idx, int(r["truth_id"])))
            flux_meas = flux_true + err * z
            tag = f"v{work.visit.obs_idx}_t{int(r['truth_id'])}"
            rows.append(
                {
                    "scene_id": work.scene.scene_id,
                    "obs_idx": work.visit.obs_idx,
                    "ra": float(r["ra"]),
                    "dec": float(r["dec"]),
                    "ra_err": 0.02,
                    "dec_err": 0.02,
                    "flux": flux_meas,
                    "fluxerr": err,
                    "snr": flux_meas / err,
                    "det_tag": tag,
                    "_keep": row_i == 0,
                }
            )
            work.defer_payload(
                "det_payload",
                DetectionRowRef(work.visit.obs_idx, "det_tag", tag),
                f"payload_{tag}",
            )
        work["detections"] = pd.DataFrame(rows)

    def finalize_region(
        self,
        payloads: Sequence[ResolvedPayload],
        *,
        stage_dir: Path | None,
        region: tuple[int, int],
    ) -> None:
        """Record finalized detection payloads for verification."""
        if self._record_finalize is not None:
            self._record_finalize.append(("detect", list(payloads)))


class _StubVet(BaseVettingStage):
    """Keep only rows with ``_keep == True`` to exercise payload survival filtering."""

    reads = ("detections",)
    writes = ("detections",)

    def run(self, work: Workspace) -> None:
        """Filter detections by the internal ``_keep`` boolean column."""
        det = work["detections"]
        if det is None or len(det) == 0:
            return
        kept = det[det["_keep"]].copy()
        work["detections"] = kept if len(kept) > 0 else None


class _StubAssociate(AssociationStage):
    """Associate all detections in a scene into a single object (local_object_id=0) and record nested rows."""

    reads = ("detections", "objects")
    writes = ("detections", "objects")
    columns = (
        ColumnSpec("obj_note", "object", str),
        ColumnSpec("band_updates", "nested", subcolumns={"obs_idx": np.int64, "band": str}),
    )

    def run(self, work: Workspace) -> None:
        """Assign local_object_id=0 to all detections and emit a nested band_updates row."""
        assert work.visit is not None
        det = work["detections"]
        if det is None or len(det) == 0:
            return
        det_out = det.copy()
        det_out["local_object_id"] = pd.array([0] * len(det_out), dtype=pd.Int64Dtype())
        work["detections"] = det_out

        existing = work["objects"]
        if existing is None or len(existing) == 0:
            work["objects"] = pd.DataFrame(
                {
                    "scene_id": [work.scene.scene_id],
                    "local_object_id": [0],
                    "ra": [float(det_out["ra"].iloc[0])],
                    "dec": [float(det_out["dec"].iloc[0])],
                    "ra_err": [0.02],
                    "dec_err": [0.02],
                    "n_detections": [len(det_out)],
                    "first_mjd": [work.visit.mjd],
                    "last_mjd": [work.visit.mjd],
                    "obj_note": ["assoc_ok"],
                }
            )
        work.add_nested_rows(
            "band_updates",
            pd.DataFrame(
                {"local_object_id": [0], "obs_idx": [work.visit.obs_idx], "band": [work.visit.filter]}
            ),
        )


class _StubForcedSelect(ForcedSelectionStage):
    """Select every active object in ``work["objects"]`` as a forced-photometry target."""

    def run(self, work: Workspace) -> None:
        """Emit one forced target row per object in ``work["objects"]``."""
        assert work.visit is not None
        objects = work["objects"]
        if objects is None or len(objects) == 0:
            work["forced_targets"] = None
            return
        work["forced_targets"] = pd.DataFrame(
            {
                "scene_id": [work.scene.scene_id] * len(objects),
                "obs_idx": [work.visit.obs_idx] * len(objects),
                "local_object_id": objects["local_object_id"].to_numpy(dtype=np.int64),
                "obj_ra": objects["ra"].to_numpy(dtype=np.float64),
                "obj_dec": objects["dec"].to_numpy(dtype=np.float64),
            }
        )


class _StubForced(ForcedPhotometryStage):
    """Measure forced flux for every active object and defer a skip_if_detected=True payload."""

    reads = ("components", "forced_targets")
    writes = ("forced",)

    def __init__(self, *, record_finalize: list[tuple[str, list[ResolvedPayload]]] | None = None) -> None:
        self._record_finalize = record_finalize

    def run(self, work: Workspace) -> None:
        """Emit forced flux for every target object and defer a shadowed-if-detected payload."""
        assert work.visit is not None
        assert work.visit.sigma_f is not None
        targets = work["forced_targets"]
        if targets is None or len(targets) == 0:
            work["forced"] = None
            return
        rows: list[dict[str, Any]] = []
        for _, obj in targets.iterrows():
            oid = int(obj["local_object_id"])
            err = float(work.visit.sigma_f(50.0))
            z = float(work.sampler.normal("stub_forced", work.visit.obs_idx, oid))
            rows.append(
                {
                    "scene_id": work.scene.scene_id,
                    "obs_idx": work.visit.obs_idx,
                    "local_object_id": oid,
                    "obj_ra": float(obj["obj_ra"]),
                    "obj_dec": float(obj["obj_dec"]),
                    "forced_flux": 50.0 + err * z,
                    "forced_fluxerr": err,
                }
            )
            work.defer_payload(
                "forced_payload",
                ObjectRowRef(oid, obs_idx=work.visit.obs_idx, skip_if_detected=True),
                f"forced_v{work.visit.obs_idx}_o{oid}",
            )
        work["forced"] = pd.DataFrame(rows)

    def finalize_region(
        self,
        payloads: Sequence[ResolvedPayload],
        *,
        stage_dir: Path | None,
        region: tuple[int, int],
    ) -> None:
        """Record finalized forced payloads for verification."""
        if self._record_finalize is not None:
            self._record_finalize.append(("forced", list(payloads)))


class _DRPSceneAssociate(Stage):
    """Per-scene association stage bridging Block 1 detections and Block 3 forced photometry."""

    scope = "scene"
    reads = ("history",)
    writes = ("objects", "detection_links")

    def run(self, work: Workspace) -> None:
        """Link all archived Block 1 detections into one scene object."""
        hist_det = work["history"].detections
        if len(hist_det) == 0:
            work["objects"] = None
            work["detection_links"] = None
            return
        work["objects"] = pd.DataFrame(
            {
                "scene_id": [work.scene.scene_id],
                "local_object_id": [0],
                "ra": [float(hist_det["ra"].mean())],
                "dec": [float(hist_det["dec"].mean())],
                "ra_err": [0.01],
                "dec_err": [0.01],
                "n_detections": [len(hist_det)],
                "first_mjd": [float(hist_det["mjd"].min())],
                "last_mjd": [float(hist_det["mjd"].max())],
            }
        )
        work["detection_links"] = pd.DataFrame(
            {
                "history_det_idx": list(range(len(hist_det))),
                "local_object_id": [0] * len(hist_det),
            }
        )


def test_default_emulator_registry_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Registry starts empty, normalizes case, produces fresh instances, and guards overwrite."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    assert get_default_emulator("lsst") is None

    register_default_emulator("  LSST ", lambda: PipelineEmulator([SceneStage()], stamp_size=51))
    emu1 = get_default_emulator("lsst")
    emu2 = get_default_emulator("LSST")
    assert isinstance(emu1, PipelineEmulator)
    assert isinstance(emu2, PipelineEmulator)
    assert emu1 is not emu2  # fresh instance per call

    with pytest.raises(ValueError, match="already registered"):
        register_default_emulator("lsst", lambda: PipelineEmulator([SceneStage()], stamp_size=63))

    register_default_emulator("lsst", lambda: PipelineEmulator([SceneStage()], stamp_size=63), overwrite=True)
    emu3 = get_default_emulator("lsst")
    assert emu3 is not None and emu3.stamp_size == 63

    with pytest.raises(ValueError):
        register_default_emulator("   ", lambda: PipelineEmulator([SceneStage()], stamp_size=51))
    with pytest.raises(TypeError):
        register_default_emulator("lsst", "not_callable", overwrite=True)  # type: ignore[arg-type]


def test_emulate_products_input_normalization_and_validation(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers bare NestedFrame, ClassRound, SimulationRounds, dict, group_cols, and error rejections."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey("lsst", n_visits=2)
    emu = PipelineEmulator([SceneStage(), _StubDetect()], stamp_size=51)

    nf_r0 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                ],
            }
        ],
        params={"lens.system_id": [0], "lens.z_lens": [0.5]},
    )
    nf_r1 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.01,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 120.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ],
        params={"lens.system_id": [0], "lens.z_lens": [0.5]},
    )

    # 1. Bare single NestedFrame + bare string group_cols -> DEFAULT_CLASS_LABEL = "default"
    out_bare = emulate_products(
        nf_r0,
        survey,
        emulators={"LSST": emu},
        group_cols="lens.system_id",
        rng=7,
        progress_bar=False,
    )
    assert list(out_bare.keys()) == ["lsst"]
    truth_bare = out_bare["lsst"]["truth"].iloc[0]
    assert list(truth_bare["class_label"]) == [DEFAULT_CLASS_LABEL]
    assert list(truth_bare["group_id"]) == [f"{DEFAULT_CLASS_LABEL}:r0:0"]

    # 2. Single ClassRound
    out_cr = emulate_products(
        ClassRound((nf_r0,)),
        survey,
        emulators={"lsst": emu},
        rng=7,
        progress_bar=False,
    )
    assert len(out_cr["lsst"]) == 1

    # 3. Multi-round SimulationRounds -> distinct round_idx group_ids despite restarting system_id=0
    out_sr = emulate_products(
        {"glSNIa": SimulationRounds((nf_r0, nf_r1))},
        survey,
        emulators={"lsst": emu},
        group_cols={"glSNIa": "lens.system_id"},
        rng=7,
        progress_bar=False,
    )
    assert len(out_sr["lsst"]) == 2
    gids = [str(out_sr["lsst"]["truth"].iloc[i]["group_id"].iloc[0]) for i in range(2)]
    assert gids == ["glSNIa:r0:0", "glSNIa:r1:0"]

    # 4. Rejections: Path / str / path-list -> NotImplementedError; bare list of DataFrames -> TypeError
    for bad_path in (Path("/tmp/sim.parquet"), "/tmp/sim.parquet", [Path("/tmp/sim.parquet")]):
        with pytest.raises(NotImplementedError):
            emulate_products(bad_path, survey, emulators={"lsst": emu})  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        emulate_products({"SNIa": Path("/tmp/sim.parquet")}, survey, emulators={"lsst": emu})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        emulate_products([nf_r0], survey, emulators={"lsst": emu})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        emulate_products({"SNIa": [nf_r0]}, survey, emulators={"lsst": emu})  # type: ignore[dict-item]

    # 5. Multi-class dict rejects bare string group_cols (TypeError) and unknown class key (ValueError)
    with pytest.raises(TypeError, match="group_cols"):
        emulate_products({"glSNIa": nf_r0}, survey, emulators={"lsst": emu}, group_cols="lens.system_id")
    with pytest.raises(ValueError, match="unknown"):
        emulate_products(
            {"glSNIa": nf_r0}, survey, emulators={"lsst": emu}, group_cols={"unknown": "lens.id"}
        )


def test_emulate_products_survey_selection_skipping_and_original_survey_idx(
    spectrograph_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip spectrographs/unmapped surveys, reject duplicates, and preserve original survey_idx."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey_b = _make_survey("survey_b", n_visits=2)
    survey_c = _make_survey("survey_c", n_visits=2)
    emu = PipelineEmulator([SceneStage(), _StubDetect()], stamp_size=51)

    # Observations belong to survey_idx=1 (survey_b), NOT survey_idx=0 (spectrograph_survey_info)!
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 1, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 150.0, "survey_idx": 2, "obs_idx": 1},
                ],
            }
        ],
        params={"sn.amp": [1.0]},
    )

    # Review Focus #3: survey_info = [spectrograph, survey_b, survey_c], only survey_b mapped
    out = emulate_products(
        {"SNIa": nf},
        [spectrograph_survey_info, survey_b, survey_c],
        emulators={"survey_b": emu},
        rng=42,
        progress_bar=False,
    )
    assert list(out.keys()) == ["survey_b"]
    assert len(out["survey_b"]) == 1
    assert int(out["survey_b"]["lightcurve"].iloc[0]["obs_idx"].iloc[0]) == 0

    # Default registry fallback works when emulators=None
    register_default_emulator(
        "survey_b", lambda: PipelineEmulator([SceneStage(), _StubDetect()], stamp_size=51)
    )
    out_reg = emulate_products(
        {"SNIa": nf},
        [spectrograph_survey_info, survey_b],
        rng=42,
        progress_bar=False,
    )
    assert list(out_reg.keys()) == ["survey_b"]
    assert len(out_reg["survey_b"]) == 1

    # surveys subsetting + unknown survey rejection
    out_sub = emulate_products(
        {"SNIa": nf},
        [spectrograph_survey_info, survey_b, survey_c],
        emulators={"survey_b": emu, "survey_c": emu},
        surveys=["survey_c"],
        rng=42,
        progress_bar=False,
    )
    assert list(out_sub.keys()) == ["survey_c"]
    assert len(out_sub["survey_c"]) == 1
    assert int(out_sub["survey_c"]["lightcurve"].iloc[0]["obs_idx"].iloc[0]) == 1

    with pytest.raises(ValueError, match="Unknown survey"):
        emulate_products({"SNIa": nf}, [survey_b], emulators={"survey_b": emu}, surveys=["missing_survey"])

    # Duplicate survey_name rejected
    with pytest.raises(ValueError, match="Duplicate"):
        emulate_products(
            {"SNIa": nf}, [survey_b, _make_survey("survey_b", n_visits=2)], emulators={"survey_b": emu}
        )


def test_emulate_products_all_base_stages_blended_scene_drp_reproducibility_and_empty(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise base pipeline, blended scene+vetting+forced+finalize_region, DRP, RNG, and empty inputs."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey("lsst", n_visits=2, rotation=[0.0, 30.0])

    # Two components in same scene: comp 0 at (180, 0), comp 1 at (180.0005, 0) inside 51px stamp
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
            {
                "id": 1,
                "ra": 180.0005,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 80.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
        ],
        params={"sn.amp": [1.0, 2.0]},
    )

    # 1. All 13 minimal base stage classes run cleanly -> 0-row canonical NestedFrame
    base_emu = PipelineEmulator(
        [
            SceneStage(),
            PSFStage(),
            StaticLightStage(),
            CandidatesStage(),
            DetectionStage(),
            TemplatesStage(),
            ScienceAndDifferenceStage(),
            MeasurementStage(),
            BaseVettingStage(),
            AssociationStage(),
            ObjectUpdateStage(),
            ForcedSelectionStage(),
            ForcedPhotometryStage(),
        ],
        stamp_size=51,
    )
    out_base = emulate_products({"SNIa": nf}, survey, emulators={"lsst": base_emu}, rng=1, progress_bar=False)
    assert len(out_base["lsst"]) == 0
    assert tuple(out_base["lsst"].columns[: len(OBJECT_CORE_COLUMNS)]) == OBJECT_CORE_COLUMNS
    assert tuple(out_base["lsst"]["lightcurve"].nest.columns) == LIGHTCURVE_CORE_COLUMNS
    assert tuple(out_base["lsst"]["truth"].nest.columns) == TRUTH_CORE_COLUMNS

    # 2. Blended scene: vetting drop, shadowed forced payload, nested band_updates, finalize_region, blinding
    finalize_log: list[tuple[str, list[ResolvedPayload]]] = []
    full_emu = PipelineEmulator(
        [
            _SingleSceneStage(),
            _StubDetect(record_finalize=finalize_log),
            _StubVet(),
            _StubAssociate(),
            ObjectUpdateStage(),
            _StubForcedSelect(),
            _StubForced(record_finalize=finalize_log),
        ],
        stamp_size=51,
    )
    out_full = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": full_emu}, rng=99, progress_bar=False
    )
    cat = out_full["lsst"]
    assert len(cat) == 1
    # (180.0, 0.0) lies in HEALPix order-0 pixel 6.
    assert int(cat["object_id"].iloc[0]) == encode_object_id(0, 6, 0)
    assert cat["obj_note"].iloc[0] == "assoc_ok"
    # Truth map sees BOTH components at visit 0 (in-stamp and flux_perfect > 0)
    assert list(cat["truth"].iloc[0]["truth_id"]) == [0, 1]
    # Lightcurve has visit 0 (detected + forced) and visit 1 (forced only)
    lc = cat["lightcurve"].iloc[0]
    assert list(lc["obs_idx"]) == [0, 1]
    assert list(lc["detected"]) == [True, False]
    assert len(cat["band_updates"].iloc[0]) == 1
    # finalize_region called per region in stage order: detect gets ONLY vetted survivor (t0, NOT dropped t1),
    # forced gets ONLY unshadowed visit 1 (visit 0 shadowed by detection), each exactly once across regions.
    non_empty_finalize = [(name, payloads) for name, payloads in finalize_log if payloads]
    assert [name for name, _ in non_empty_finalize] == ["detect", "forced"]
    assert [p.payload for p in non_empty_finalize[0][1]] == ["payload_v0_t0"]
    assert [p.payload for p in non_empty_finalize[1][1]] == ["forced_v1_o0"]

    # Blinding check
    blinded = cat.drop(columns=["truth"])
    for col in blinded.columns:
        assert not col.startswith("_") and col != "truth"
    for nested_name in ("lightcurve", "band_updates"):
        for sub_col in blinded[nested_name].nest.columns:
            assert not sub_col.startswith("_")

    # Reproducibility: same seed yields identical flux; distinct surveys get distinct streams
    out_full_repeat = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": full_emu}, rng=99, progress_bar=False
    )
    assert out_full_repeat["lsst"]["lightcurve"].iloc[0]["flux"].iloc[0] == pytest.approx(
        cat["lightcurve"].iloc[0]["flux"].iloc[0]
    )
    survey_alt = _make_survey("alt_survey", n_visits=2, rotation=[0.0, 30.0])
    nf_two = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 1, "obs_idx": 0},
                ],
            }
        ],
        params={"sn.amp": [1.0]},
    )
    out_two = emulate_products(
        {"SNIa": nf_two},
        [survey, survey_alt],
        emulators={"lsst": full_emu, "alt_survey": full_emu},
        rng=np.random.default_rng(123),
        progress_bar=False,
    )
    assert (
        out_two["lsst"]["lightcurve"].iloc[0]["flux"].iloc[0]
        != out_two["alt_survey"]["lightcurve"].iloc[0]["flux"].iloc[0]
    )

    # 3. End-to-end 3-block DRP stub pipeline using detection_links
    drp_emu = PipelineEmulator(
        [
            _SingleSceneStage(),
            _StubDetect(),
            _StubVet(),
            _DRPSceneAssociate(),
            _StubForcedSelect(),
            _StubForced(),
        ],
        stamp_size=51,
    )
    out_drp = emulate_products({"SNIa": nf}, survey, emulators={"lsst": drp_emu}, rng=99, progress_bar=False)
    assert len(out_drp["lsst"]) == 1
    lc_drp = out_drp["lsst"]["lightcurve"].iloc[0]
    assert list(lc_drp["obs_idx"]) == [0, 1]
    assert list(lc_drp["detected"]) == [True, False]
    assert np.isfinite(lc_drp["forced_flux"].iloc[0])
    assert np.isfinite(lc_drp["forced_flux"].iloc[1])

    # 4. Review Focus #5: zero-visit empty survey & all-zero-flux observations
    empty_survey = _make_survey("empty_survey", n_visits=0)
    nf_empty = make_nested_frame(
        [{"id": 0, "ra": 180.0, "dec": 0.0, "lightcurve": []}],
        params={"sn.amp": [1.0]},
    )
    out_empty = emulate_products(
        {"SNIa": nf_empty},
        empty_survey,
        emulators={"empty_survey": full_emu},
        rng=7,
        progress_bar=False,
    )
    assert len(out_empty["empty_survey"]) == 0
    assert list(out_empty["empty_survey"].columns) == list(cat.columns)


def test_review_regressions_drp_scene_payload_zero_flux_and_non_contiguous_vet(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover 3-block scene DetectionRowRef survival, non-zero vet index, zero-flux truth, and equality."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey("lsst", n_visits=2, rotation=[0.0, 30.0])

    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
            {
                "id": 1,
                "ra": 180.0005,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 80.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
        ],
        params={"sn.amp": [1.0, 2.0]},
    )

    # 1. Non-contiguous index [1] kept by vetting + 3-block DRP scene-stage DetectionRowRef surviving Block 3!
    class _VetKeepSecond(BaseVettingStage):
        reads = ("detections",)
        writes = ("detections",)

        def run(self, work: Workspace) -> None:
            det = work["detections"]
            if det is None or len(det) == 0:
                return
            # Keep row 1 only -> non-zero DataFrame index [1] (Review Focus #4 end-to-end)
            kept = det.iloc[1:].copy()
            work["detections"] = kept if len(kept) > 0 else None

    scene_payload_log: list[ResolvedPayload] = []

    class _DRPAssociateWithPayload(_DRPSceneAssociate):
        def run(self, work: Workspace) -> None:
            super().run(work)
            hist_det = work["history"].detections
            if len(hist_det) > 0:
                tag = str(hist_det["det_tag"].iloc[0])
                oidx = int(hist_det["obs_idx"].iloc[0])
                work.defer_payload("scene_det", DetectionRowRef(oidx, "det_tag", tag), f"scene_{tag}")

        def finalize_region(
            self,
            payloads: Sequence[ResolvedPayload],
            *,
            stage_dir: Path | None,
            region: tuple[int, int],
        ) -> None:
            scene_payload_log.extend(payloads)

    det_payload_log: list[tuple[str, list[ResolvedPayload]]] = []
    drp_emu = PipelineEmulator(
        [
            _SingleSceneStage(),
            _StubDetect(record_finalize=det_payload_log),
            _VetKeepSecond(),
            _DRPAssociateWithPayload(),
            _StubForcedSelect(),
            _StubForced(),
        ],
        stamp_size=51,
    )
    out_drp1 = emulate_products({"SNIa": nf}, survey, emulators={"lsst": drp_emu}, rng=42, progress_bar=False)
    # Row 1 (truth_id=1) survived vetting -> both Block 1 and Block 2 DetectionRowRefs survive Block 3!
    det_non_empty = [p for _, payloads in det_payload_log for p in payloads]
    assert [p.payload for p in det_non_empty] == ["payload_v0_t1"]
    assert [p.payload for p in scene_payload_log] == ["scene_v0_t1"]
    assert scene_payload_log[0].object_id == encode_object_id(0, 6, 0)

    # Full-frame reproducibility check (outer + nested lightcurve & truth)
    out_drp2 = emulate_products({"SNIa": nf}, survey, emulators={"lsst": drp_emu}, rng=42, progress_bar=False)
    pd.testing.assert_frame_equal(
        out_drp1["lsst"].drop(columns=["lightcurve", "truth"]),
        out_drp2["lsst"].drop(columns=["lightcurve", "truth"]),
    )
    pd.testing.assert_frame_equal(
        out_drp1["lsst"]["lightcurve"].iloc[0], out_drp2["lsst"]["lightcurve"].iloc[0]
    )
    pd.testing.assert_frame_equal(out_drp1["lsst"]["truth"].iloc[0], out_drp2["lsst"]["truth"].iloc[0])

    # 2. All-zero-flux scene with a false-positive detection -> valid 0-row typed truth table (Focus #5)
    class _FalsePositiveDetect(DetectionStage):
        reads = ("components",)
        writes = ("detections",)

        def run(self, work: Workspace) -> None:
            assert work.visit is not None
            if work.visit.obs_idx != 0:
                work["detections"] = None
                return
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": [work.scene.scene_id],
                    "obs_idx": [0],
                    "ra": [180.0],
                    "dec": [0.0],
                    "snr": [6.5],
                }
            )

    nf_zero = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ]
    )
    fp_emu = PipelineEmulator([SceneStage(), _FalsePositiveDetect()], stamp_size=51)
    out_fp = emulate_products(
        {"SNIa": nf_zero}, survey, emulators={"lsst": fp_emu}, rng=7, progress_bar=False
    )
    assert len(out_fp["lsst"]) == 1
    truth_fp = out_fp["lsst"]["truth"].iloc[0]
    assert len(truth_fp) == 0
    assert tuple(truth_fp.columns) == TRUTH_CORE_COLUMNS


# ---------------------------------------------------------------------------
# PR 3: Picklable top-level stages and executors for border / parallel oracles
# ---------------------------------------------------------------------------


class _PosKeyedBlendDetect(DetectionStage):
    """Picklable position-keyed scene detector supporting optional Dec shift [arcsec]."""

    reads = ("components",)
    writes = ("detections",)
    columns = (ColumnSpec("det_key", "detection", str),)

    def __init__(
        self,
        *,
        dec_shift_arcsec: float = 0.0,
        record_finalize: list[tuple[tuple[int, int], list[ResolvedPayload]]] | None = None,
    ) -> None:
        self.dec_shift_arcsec = float(dec_shift_arcsec)
        self._record_finalize = record_finalize

    def run(self, work: Workspace) -> None:
        """Emit one blended detection per scene at mean component coords + dec_shift_arcsec."""
        assert work.visit is not None
        assert work.visit.sigma_f is not None
        obs = work["components"].observations
        v_obs = obs[(obs["obs_idx"] == work.visit.obs_idx) & (obs["flux_perfect"] > 0.0)]
        if len(v_obs) == 0:
            work["detections"] = None
            return
        mean_ra = float(v_obs["ra"].mean())
        mean_dec = float(v_obs["dec"].mean()) + self.dec_shift_arcsec / 3600.0
        flux_true = float(v_obs["flux_perfect"].sum())
        err = float(work.visit.sigma_f(flux_true))
        ci, cj = work.sampler.sky_to_cell(mean_ra, mean_dec, work.visit.obs_idx)
        z = float(work.sampler.normal("pos_det", work.visit.obs_idx, int(ci), int(cj)))
        flux_meas = flux_true + err * z
        key = f"v{work.visit.obs_idx}_c{int(ci)}_{int(cj)}"
        work["detections"] = pd.DataFrame(
            {
                "scene_id": [work.scene.scene_id],
                "obs_idx": [work.visit.obs_idx],
                "ra": [mean_ra],
                "dec": [mean_dec],
                "ra_err": [0.02],
                "dec_err": [0.02],
                "flux": [flux_meas],
                "fluxerr": [err],
                "snr": [abs(flux_meas / err)],
                "det_key": [key],
            }
        )
        work.defer_payload("pos_det_payload", DetectionRowRef(work.visit.obs_idx, "det_key", key), key)

    def finalize_region(
        self,
        payloads: Sequence[ResolvedPayload],
        *,
        stage_dir: Path | None,
        region: tuple[int, int],
    ) -> None:
        """Record finalized region payloads when a collector list is attached."""
        _ = stage_dir
        if self._record_finalize is not None:
            self._record_finalize.append((region, list(payloads)))


class _PosKeyedForced(ForcedPhotometryStage):
    """Picklable position-keyed forced photometry stage."""

    reads = ("components", "forced_targets")
    writes = ("forced",)

    def run(self, work: Workspace) -> None:
        """Measure position-keyed forced flux at every target position."""
        assert work.visit is not None
        assert work.visit.sigma_f is not None
        targets = work["forced_targets"]
        if targets is None or len(targets) == 0:
            work["forced"] = None
            return
        obs = work["components"].observations
        v_obs = obs[obs["obs_idx"] == work.visit.obs_idx]
        flux_true = float(v_obs["flux_perfect"].sum()) if len(v_obs) > 0 else 0.0
        rows: list[dict[str, Any]] = []
        for _, obj in targets.iterrows():
            ra = float(obj["obj_ra"])
            dec = float(obj["obj_dec"])
            err = float(work.visit.sigma_f(flux_true))
            ci, cj = work.sampler.sky_to_cell(ra, dec, work.visit.obs_idx)
            z = float(work.sampler.normal("pos_forced", work.visit.obs_idx, int(ci), int(cj)))
            rows.append(
                {
                    "scene_id": work.scene.scene_id,
                    "obs_idx": work.visit.obs_idx,
                    "local_object_id": int(obj["local_object_id"]),
                    "obj_ra": ra,
                    "obj_dec": dec,
                    "forced_flux": flux_true + err * z,
                    "forced_fluxerr": err,
                }
            )
        work["forced"] = pd.DataFrame(rows)


class _SimpleFuture:
    """Minimal Future wrapper mimicking Dask Client.map return objects."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        """Return wrapped result value."""
        return self._value


class _DirectMapExecutor:
    """Minimal custom executor with direct-return .map()."""

    def __init__(self) -> None:
        self.calls: int = 0

    def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any]) -> list[Any]:
        """Apply ``fn`` sequentially and return direct results."""
        self.calls += 1
        return [fn(item) for item in iterable]


class _UnorderedMapExecutor:
    """Custom executor returning task outputs in reversed order (like unordered joblib/Dask)."""

    def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any]) -> list[Any]:
        """Apply ``fn`` and return results in reversed order."""
        return list(reversed([fn(item) for item in iterable]))


class _DaskLikeFutureExecutor:
    """Custom Future-returning executor exposing a ``pure`` keyword parameter like Dask Client.map."""

    def __init__(self) -> None:
        self.pure_values: list[bool] = []

    def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any], *, pure: bool = True) -> list[Any]:
        """Record ``pure`` and return ``_SimpleFuture`` objects."""
        self.pure_values.append(pure)
        return [_SimpleFuture(fn(item)) for item in iterable]


def _make_survey_at(name: str, *, ra0: float, dec0: float, n_visits: int = 2) -> SurveyInfo:
    """Build a synthetic SurveyInfo centered near ``(ra0, dec0)``."""
    pixel_scale = 0.2
    seeing = np.full(n_visits, 0.8, dtype=np.float64)
    psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2
    table = pd.DataFrame(
        {
            "ra": [ra0 + 0.01 * i for i in range(n_visits)],
            "dec": [dec0 for _ in range(n_visits)],
            "time": [60000.0 + float(i) for i in range(n_visits)],
            "filter": ["r" if i % 2 == 0 else "g" for i in range(n_visits)],
            "seeing": seeing,
            "psf_footprint": psf_footprint,
            "rotation": [0.0, 25.0][:n_visits],
        }
    )
    obstable = ObsTable(table, pixel_scale=pixel_scale, survey_name=name)
    passbands = PassbandGroup(
        [
            Passband(np.array([[5500.0, 1.0], [7000.0, 1.0]]), survey=name, filter_name="r"),
            Passband(np.array([[4000.0, 1.0], [5500.0, 1.0]]), survey=name, filter_name="g"),
        ]
    )
    return SurveyInfo(obstable=obstable, passbands=passbands, noise_model=ConstantFluxNoiseModel(10.0))


def _assert_nested_catalogs_equal(
    df_a: NestedFrame,
    df_b: NestedFrame,
    *,
    ignore_object_id_and_order: bool = False,
) -> None:
    """Assert exact column-by-column equality of two emulated NestedFrame catalogs."""
    assert len(df_a) == len(df_b)
    if ignore_object_id_and_order:
        a_ord = df_a.sort_values(["first_mjd", "ra", "dec"], kind="mergesort").reset_index(drop=True)
        b_ord = df_b.sort_values(["first_mjd", "ra", "dec"], kind="mergesort").reset_index(drop=True)
        drop_cols = ["object_id"]
    else:
        a_ord = df_a.reset_index(drop=True)
        b_ord = df_b.reset_index(drop=True)
        drop_cols = []

    nested_cols = [c for c in a_ord.columns if c in ("lightcurve", "truth", "band_updates")]
    outer_drop = [*drop_cols, *nested_cols]
    pd.testing.assert_frame_equal(
        a_ord.drop(columns=outer_drop), b_ord.drop(columns=outer_drop), check_exact=True
    )
    for i in range(len(a_ord)):
        for ncol in nested_cols:
            pd.testing.assert_frame_equal(a_ord[ncol].iloc[i], b_ord[ncol].iloc[i], check_exact=True)


def _build_multi_cluster_frame(make_nested_frame: Callable[..., NestedFrame]) -> NestedFrame:
    """Build a 40-component sky patch spanning many HEALPix pixels with tight FoF pairs."""
    rng = np.random.default_rng(31415)
    rows: list[dict[str, Any]] = []
    cid = 0
    # 10 tight 2-component FoF blends across the 20x20 deg patch + 2 deliberately border-straddling
    # 2-component blends right across the RA=180 deg / Dec=0 deg HEALPix boundary + 16 isolated sources.
    for _ in range(10):
        ra0 = float(rng.uniform(170.0, 190.0))
        dec0 = float(rng.uniform(-10.0, 10.0))
        for k in range(2):
            rows.append(
                {
                    "id": cid,
                    "ra": ra0 + (k * 3.0) / 3600.0,
                    "dec": dec0,
                    "lightcurve": [
                        {
                            "mjd": 60000.0,
                            "filter": "r",
                            "flux_perfect": 100.0 + 5.0 * cid,
                            "survey_idx": 0,
                            "obs_idx": 0,
                        },
                        {
                            "mjd": 60001.0,
                            "filter": "g",
                            "flux_perfect": 0.0,
                            "survey_idx": 0,
                            "obs_idx": 1,
                        },
                    ],
                }
            )
            cid += 1
    for b_ra, b_dec in ((180.0, -0.5 / 3600.0), (180.0 - 0.5 / 3600.0, 1.0)):
        for k in range(2):
            rows.append(
                {
                    "id": cid,
                    "ra": b_ra + (k * 3.0) / 3600.0,
                    "dec": b_dec + (k * 1.0) / 3600.0,
                    "lightcurve": [
                        {
                            "mjd": 60000.0,
                            "filter": "r",
                            "flux_perfect": 100.0 + 5.0 * cid,
                            "survey_idx": 0,
                            "obs_idx": 0,
                        },
                        {
                            "mjd": 60001.0,
                            "filter": "g",
                            "flux_perfect": 0.0,
                            "survey_idx": 0,
                            "obs_idx": 1,
                        },
                    ],
                }
            )
            cid += 1
    for _ in range(16):
        ra0 = float(rng.uniform(170.0, 190.0))
        dec0 = float(rng.uniform(-10.0, 10.0))
        rows.append(
            {
                "id": cid,
                "ra": ra0,
                "dec": dec0,
                "lightcurve": [
                    {
                        "mjd": 60000.0,
                        "filter": "r",
                        "flux_perfect": 120.0 + 3.0 * cid,
                        "survey_idx": 0,
                        "obs_idx": 0,
                    },
                    {
                        "mjd": 60001.0,
                        "filter": "g",
                        "flux_perfect": 90.0 + 2.0 * cid,
                        "survey_idx": 0,
                        "obs_idx": 1,
                    },
                ],
            }
        )
        cid += 1
    return make_nested_frame(rows)


def test_emulate_products_border_invariance_and_empty_margin_pixel(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blended border scene drifting into a zero-component margin pixel appears once with one payload."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    dec_edge = math.degrees(math.asin(2.0 / 3.0))
    survey = _make_survey_at("lsst", ra0=0.0, dec0=dec_edge, n_visits=2)

    # Both components sit in pixel (0, 4) just south of the edge with empty pixel (0, 0).
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 0.0,
                "dec": dec_edge - 3.0 / 3600.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 150.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
            {
                "id": 1,
                "ra": 0.0,
                "dec": dec_edge - 1.0 / 3600.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
        ]
    )

    finalize_log: list[tuple[tuple[int, int], list[ResolvedPayload]]] = []
    # Mean dec is dec_edge - 2"; shifting +3.5" north places the blended object at dec_edge + 1.5"
    # inside empty pixel (0, 0), while both components (4.5" and 2.5" south) stay inside the 5.1" stamp.
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            _PosKeyedBlendDetect(dec_shift_arcsec=3.5, record_finalize=finalize_log),
            _StubAssociate(),
            ObjectUpdateStage(),
            _StubForcedSelect(),
            _PosKeyedForced(),
        ],
        stamp_size=51,
    )
    out = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=42, progress_bar=False)
    cat = out["lsst"]
    assert len(cat) == 1
    assert decode_object_id(int(cat["object_id"].iloc[0])) == (0, 0, 0)
    assert list(cat["truth"].iloc[0]["truth_id"]) == [0, 1]

    # Empty margin region (0, 0) received the sole surviving payload; (0, 4) and (0, 3) received [].
    by_region = dict(finalize_log)
    assert (0, 0) in by_region and (0, 4) in by_region
    assert len(by_region[(0, 0)]) == 1
    assert by_region[(0, 0)][0].object_id == encode_object_id(0, 0, 0)
    for reg, payloads in finalize_log:
        if reg != (0, 0):
            assert payloads == []


class _ParamSumObjectStage(Stage):
    """Per-scene stage projecting ``sn.amp`` onto objects to verify multi-region params slicing."""

    scope = "scene"
    reads = ("components", "objects")
    writes = ("objects",)
    params = {"SNIa": ("sn.amp",)}
    columns = (ColumnSpec("param_sum", "object", np.float64),)

    def run(self, work: Workspace) -> None:
        objs = work["objects"]
        if objs is None or len(objs) == 0:
            work["objects"] = objs
            return
        ct = work["components"]
        tids = ct.components["truth_id"].to_numpy(dtype=np.int64)
        p_df = ct.params["SNIa"]
        assert list(p_df.index) == tids.tolist()
        out = objs.copy()
        out["param_sum"] = float(p_df["sn.amp"].sum())
        work["objects"] = out


def test_emulate_products_multi_row_limit_value_parity(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing max_rows_per_region changes only object_id and row order across all output columns."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey_at("lsst", ra0=180.0, dec0=0.0, n_visits=2)
    nf = _build_multi_cluster_frame(make_nested_frame)
    nf["params"] = [{"sn.amp": 10.0 + float(i)} for i in range(len(nf))]

    def _make_emu(max_rows: int) -> PipelineEmulator:
        return PipelineEmulator(
            [
                FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=max_rows, max_order=4),
                _PosKeyedBlendDetect(dec_shift_arcsec=2.0),
                _StubAssociate(),
                ObjectUpdateStage(),
                _StubForcedSelect(),
                _PosKeyedForced(),
                _ParamSumObjectStage(),
            ],
            stamp_size=51,
        )

    out_coarse = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": _make_emu(100_000)}, rng=77, progress_bar=False
    )["lsst"]
    out_fine = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": _make_emu(5)}, rng=77, progress_bar=False
    )["lsst"]

    # Confirm complete-scene replication genuinely occurs across multiple regions under the fine partition.
    from emulynx.hats_io import partition_sky as _partition_sky

    fof_check = FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=5, max_order=4)
    ra_np = nf["ra"].to_numpy(dtype=np.float64)
    dec_np = nf["dec"].to_numpy(dtype=np.float64)
    labels_check = fof_check.group(ra_np, dec_np)
    fine_part = _partition_sky(ra_np, dec_np, labels_check, max_rows_per_region=5, margin=10.0, max_order=4)
    total_replicated = sum(len(sids) for sids in fine_part.region_scene_ids.values())
    assert total_replicated > int(labels_check.max()) + 1

    assert len(out_coarse) == 28  # 12 blended pairs + 16 isolated components
    assert set(out_coarse["object_id"].tolist()) != set(out_fine["object_id"].tolist())
    assert list(out_fine["object_id"]) == sorted(out_fine["object_id"].tolist())
    _assert_nested_catalogs_equal(out_coarse, out_fine, ignore_object_id_and_order=True)


def test_emulate_products_no_silent_drop_raises_region_border_error(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Object shifting farther than margin from all scene components raises RegionBorderError."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey_at("lsst", ra0=180.0, dec0=0.0, n_visits=2)
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                ],
            }
        ]
    )
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, margin=10.0),
            _PosKeyedBlendDetect(dec_shift_arcsec=15.0),
            _StubAssociate(),
        ],
        stamp_size=51,
    )
    with pytest.raises(RegionBorderError, match="margin"):
        emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=5, progress_bar=False)


def test_emulate_products_executor_invariance_and_validation(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All safe executors yield bit-identical outputs (incl. object_id/order); unsafe ones raise."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey_at("lsst", ra0=180.0, dec0=0.0, n_visits=2)
    nf = _build_multi_cluster_frame(make_nested_frame)

    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=5, max_order=4),
            _PosKeyedBlendDetect(dec_shift_arcsec=1.5),
            _StubAssociate(),
            ObjectUpdateStage(),
            _StubForcedSelect(),
            _PosKeyedForced(),
        ],
        stamp_size=51,
    )

    ref = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, progress_bar=False)[
        "lsst"
    ]
    assert len(ref) == 28
    assert list(ref["object_id"]) == sorted(ref["object_id"].tolist())
    # Confirm multiple distinct HATS regions are spanned so num_jobs=2 genuinely exercises parallel loky.
    distinct_regions = {decode_object_id(int(oid))[:2] for oid in ref["object_id"].tolist()}
    assert len(distinct_regions) > 1

    # 1. num_jobs=1 (serial)
    out_j1 = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, num_jobs=1, progress_bar=False
    )["lsst"]
    _assert_nested_catalogs_equal(ref, out_j1)

    # 2. num_jobs=2 (auto JoblibExecutor with loky backend)
    out_j2 = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, num_jobs=2, progress_bar=False
    )["lsst"]
    _assert_nested_catalogs_equal(ref, out_j2)

    # 3. ProcessPoolExecutor with spawn context
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        out_proc = emulate_products(
            {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, executor=pool, progress_bar=False
        )["lsst"]
    _assert_nested_catalogs_equal(ref, out_proc)

    # 4. Custom direct-return .map() executor
    direct_exec = _DirectMapExecutor()
    out_direct = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, executor=direct_exec, progress_bar=False
    )["lsst"]
    assert direct_exec.calls == 1
    _assert_nested_catalogs_equal(ref, out_direct)

    # 5. Review Focus #5: unordered executor still produces strictly ascending object_id
    out_unord = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=2026,
        executor=_UnorderedMapExecutor(),
        progress_bar=False,
    )["lsst"]
    _assert_nested_catalogs_equal(ref, out_unord)

    # 6. Review Focus #5: Future-returning Dask-like executor receives pure=False
    dask_exec = _DaskLikeFutureExecutor()
    out_dask = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, executor=dask_exec, progress_bar=False
    )["lsst"]
    assert dask_exec.pure_values == [False]
    _assert_nested_catalogs_equal(ref, out_dask)

    # 7. Validation errors
    with pytest.raises(ValueError, match="not both"):
        emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=direct_exec, num_jobs=2)
    with pytest.raises(TypeError, match="map"):
        emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=object())
    with ThreadPoolExecutor(max_workers=2) as tpool:
        with pytest.raises(ValueError):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=tpool)
    with multiprocessing.pool.ThreadPool(processes=2) as mp_tpool:
        with pytest.raises(ValueError, match="ThreadPool"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=mp_tpool)
    if "fork" in multiprocessing.get_all_start_methods():
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("fork")) as fpool:
            with pytest.raises(ValueError):
                emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=fpool)

        class _ForkMPPoolStub(multiprocessing.pool.Pool):
            def __init__(self) -> None:
                self._ctx = multiprocessing.get_context("fork")
                self._state = multiprocessing.pool.CLOSE

        with pytest.raises(ValueError, match="fork"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=_ForkMPPoolStub())
    # Threading / prefer="threads" JoblibExecutor must be rejected upfront.
    for t_par in (
        joblib.Parallel(n_jobs=2, backend="threading"),
        joblib.Parallel(n_jobs=2, prefer="threads"),
    ):
        with pytest.raises(ValueError, match="threading"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=JoblibExecutor(t_par))
    # Fork-backed JoblibExecutor must be rejected just like fork ProcessPoolExecutor.
    if "fork" in multiprocessing.get_all_start_methods():
        with pytest.raises(ValueError, match="fork"):
            emulate_products(
                {"SNIa": nf},
                survey,
                emulators={"lsst": emu},
                executor=JoblibExecutor(
                    joblib.Parallel(n_jobs=2, backend=multiprocessing.get_context("fork"))
                ),
            )
    # Sequential JoblibExecutor remains safe and produces identical output.
    out_seq = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=2026,
        executor=JoblibExecutor(joblib.Parallel(n_jobs=1, backend="sequential")),
        progress_bar=False,
    )["lsst"]
    _assert_nested_catalogs_equal(ref, out_seq)
    for bad_val in (0, -2):
        with pytest.raises(ValueError, match="num_jobs"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, num_jobs=bad_val)
    for bad_type in (True, 1.5):
        with pytest.raises(TypeError, match="num_jobs"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, num_jobs=bad_type)  # type: ignore[arg-type]

    # 8. Custom executor returning dropped or duplicated regions raises RuntimeError (no silent data loss).
    class _DroppingExecutor:
        def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any]) -> list[Any]:
            return [fn(item) for item in list(iterable)[:-1]]

    class _DuplicatingExecutor:
        def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any]) -> list[Any]:
            items = list(iterable)
            first = fn(items[0])
            return [first for _ in items]

    with pytest.raises(RuntimeError, match="mismatched regions"):
        emulate_products(
            {"SNIa": nf}, survey, emulators={"lsst": emu}, executor=_DroppingExecutor(), progress_bar=False
        )
    with pytest.raises(RuntimeError, match="mismatched regions"):
        emulate_products(
            {"SNIa": nf}, survey, emulators={"lsst": emu}, executor=_DuplicatingExecutor(), progress_bar=False
        )


def test_emulate_products_scene_order_invariance(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outputs are bit-identical under both shuffled input rows and permuted per-region scene order."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})
    survey = _make_survey_at("lsst", ra0=180.0, dec0=0.0, n_visits=2)
    nf = _build_multi_cluster_frame(make_nested_frame)

    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100_000),
            _PosKeyedBlendDetect(dec_shift_arcsec=1.0),
            _StubAssociate(),
            ObjectUpdateStage(),
            _StubForcedSelect(),
            _PosKeyedForced(),
        ],
        stamp_size=51,
    )

    out_fwd = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=55, progress_bar=False)[
        "lsst"
    ]

    # (a) Shuffled input rows.
    shuffled_idx = np.random.default_rng(9).permutation(len(nf))
    nf_shuf = nf.iloc[shuffled_idx].reset_index(drop=True)
    out_shuf = emulate_products(
        {"SNIa": nf_shuf}, survey, emulators={"lsst": emu}, rng=55, progress_bar=False
    )["lsst"]
    _assert_nested_catalogs_equal(out_fwd, out_shuf)

    # (b) Explicitly permute (reverse) scene execution order inside _run_region_task.
    orig_run_region = emulate_mod._run_region_task

    def _run_reversed(task: Any) -> Any:
        rev_task = emulate_mod._RegionTask(
            region=task.region,
            scene_entries=tuple(reversed(task.scene_entries)),
            region_components=task.region_components,
            emulator=task.emulator,
            survey_info=task.survey_info,
            master_seed=task.master_seed,
            stage_dir=task.stage_dir,
        )
        return orig_run_region(rev_task)

    monkeypatch.setattr(emulate_mod, "_run_region_task", _run_reversed)
    out_rev = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=55, progress_bar=False)[
        "lsst"
    ]
    _assert_nested_catalogs_equal(out_fwd, out_rev)
