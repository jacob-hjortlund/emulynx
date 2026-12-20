"""End-to-end and unit tests for emulynx.emulate and default emulator registry."""

from __future__ import annotations

import math
import multiprocessing
import multiprocessing.pool
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import hats
import joblib
import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hats.io.validation import is_valid_catalog
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils.parallelization_utils import JoblibExecutor
from nested_pandas import NestedFrame
from numpy.typing import NDArray

import emulynx.emulate as emulate_mod
from emulynx.components import DEFAULT_CLASS_LABEL, ClassRound, SimulationRounds
from emulynx.emulate import emulate_products, get_default_emulator, register_default_emulator
from emulynx.exceptions import CompatibilityError, RegionBorderError
from emulynx.hats_io import HATS_SPATIAL_INDEX_COLUMN, SkyPartition, partition_sky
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
from emulynx.surveys.lsst import LSSTAlertEmulator
from emulynx.workspace import (
    ColumnSpec,
    DetectionRowRef,
    ObjectRowRef,
    ResolvedPayload,
    Workspace,
)


@pytest.fixture(autouse=True)
def _clean_default_emulators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the global default-emulator registry for every test in this module."""
    monkeypatch.setattr(emulate_mod, "_DEFAULT_EMULATOR_FACTORIES", {})


class _SingleSceneStage(SceneStage):
    """Put every component into scene 0 to exercise blended multi-component scenes."""

    def group(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.int64]:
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
        assert work.visit is not None and work.visit.sigma_f is not None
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
            tag = f"v{work.visit.obs_idx}_d{row_i}"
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
                "det_payload", DetectionRowRef(work.visit.obs_idx, "det_tag", tag), f"payload_{tag}"
            )
        work["detections"] = pd.DataFrame(rows)

    def finalize_region(
        self, payloads: Sequence[ResolvedPayload], *, stage_dir: Path | None, region: tuple[int, int]
    ) -> None:
        if self._record_finalize is not None:
            self._record_finalize.append(("detect", list(payloads)))


class _StubVet(BaseVettingStage):
    """Keep only rows with ``_keep == True`` to exercise payload survival filtering."""

    def run(self, work: Workspace) -> None:
        det = work["detections"]
        if det is None or len(det) == 0:
            return
        kept = det[det["_keep"]].copy()
        work["detections"] = kept if len(kept) > 0 else None


class _StubAssociate(AssociationStage):
    """Associate all detections in a scene into local_object_id=0 and record nested rows."""

    columns = (
        ColumnSpec("obj_note", "object", str),
        ColumnSpec("band_updates", "nested", subcolumns={"obs_idx": np.int64, "band": str}),
    )

    def run(self, work: Workspace) -> None:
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

    def __init__(self, *, record_finalize: list[tuple[str, list[ResolvedPayload]]] | None = None) -> None:
        self._record_finalize = record_finalize

    def run(self, work: Workspace) -> None:
        assert work.visit is not None and work.visit.sigma_f is not None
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
        self, payloads: Sequence[ResolvedPayload], *, stage_dir: Path | None, region: tuple[int, int]
    ) -> None:
        if self._record_finalize is not None:
            self._record_finalize.append(("forced", list(payloads)))


class _DRPSceneAssociate(Stage):
    """Per-scene association stage bridging Block 1 detections and Block 3 forced photometry."""

    scope = "scene"
    reads = ("history",)
    writes = ("objects", "detection_links")

    def run(self, work: Workspace) -> None:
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
            {"history_det_idx": list(range(len(hist_det))), "local_object_id": [0] * len(hist_det)}
        )


def test_default_emulator_registry_lifecycle() -> None:
    """Registry starts empty, normalizes case, produces fresh instances, and guards overwrite."""
    assert get_default_emulator("lsst") is None

    register_default_emulator("  LSST ", lambda: PipelineEmulator([SceneStage()], stamp_size=51))
    emu1, emu2 = get_default_emulator("lsst"), get_default_emulator("LSST")
    assert isinstance(emu1, PipelineEmulator) and isinstance(emu2, PipelineEmulator) and emu1 is not emu2

    with pytest.raises(ValueError, match="already registered"):
        register_default_emulator("lsst", lambda: PipelineEmulator([SceneStage()], stamp_size=63))

    register_default_emulator("lsst", lambda: PipelineEmulator([SceneStage()], stamp_size=63), overwrite=True)
    emu3 = get_default_emulator("lsst")
    assert emu3 is not None and emu3.stamp_size == 63

    with pytest.raises(ValueError):
        register_default_emulator("   ", lambda: PipelineEmulator([SceneStage()], stamp_size=51))
    with pytest.raises(TypeError):
        register_default_emulator("lsst", "not_callable", overwrite=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        get_default_emulator(123)  # type: ignore[arg-type]


def test_emulate_products_input_normalization_and_validation(
    tmp_path: Path,
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Covers bare NestedFrame, ClassRound, SimulationRounds, paths, dict, group_cols, and work_dir."""
    survey = make_survey_info("lsst", n_visits=2)
    emu = PipelineEmulator([SceneStage(), _StubDetect()], stamp_size=51)

    nf_r0 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0}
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
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 120.0, "survey_idx": 0, "obs_idx": 1}
                ],
            }
        ],
        params={"lens.system_id": [0], "lens.z_lens": [0.5]},
    )

    out_bare = emulate_products(
        nf_r0, survey, emulators={"LSST": emu}, group_cols="lens.system_id", rng=7, progress_bar=False
    )
    assert list(out_bare) == ["lsst"]
    assert list(out_bare["lsst"]["truth"].iloc[0]["class_label"]) == [DEFAULT_CLASS_LABEL]
    assert list(out_bare["lsst"]["truth"].iloc[0]["group_id"]) == [f"{DEFAULT_CLASS_LABEL}:r0:0"]

    # Bare Path + bare-string group_cols works identically on single-class file inputs.
    p_r0 = tmp_path / "r0.parquet"
    nf_r0.to_parquet(p_r0)
    out_bare_path = emulate_products(
        p_r0, survey, emulators={"LSST": emu}, group_cols="lens.system_id", rng=7, progress_bar=False
    )
    assert list(out_bare_path["lsst"]["truth"].iloc[0]["group_id"]) == [f"{DEFAULT_CLASS_LABEL}:r0:0"]

    assert (
        len(
            emulate_products(
                ClassRound((nf_r0,)), survey, emulators={"lsst": emu}, rng=7, progress_bar=False
            )["lsst"]
        )
        == 1
    )

    out_sr = emulate_products(
        {"glSNIa": SimulationRounds((nf_r0, nf_r1))},
        survey,
        emulators={"lsst": emu},
        group_cols={"glSNIa": "lens.system_id"},
        rng=7,
        progress_bar=False,
    )
    assert [str(out_sr["lsst"]["truth"].iloc[i]["group_id"].iloc[0]) for i in range(2)] == [
        "glSNIa:r0:0",
        "glSNIa:r1:0",
    ]

    # Upfront file existence, directory, mixed memory/file, sequence, group_cols, and work_dir errors.
    missing = tmp_path / "does_not_exist.parquet"
    for bad_missing in (missing, str(missing), [missing], {"SNIa": missing}):
        with pytest.raises(FileNotFoundError):
            emulate_products(bad_missing, survey, emulators={"lsst": emu})

    dir_as_file = tmp_path / "a_dir"
    dir_as_file.mkdir()
    with pytest.raises(IsADirectoryError):
        emulate_products(dir_as_file, survey, emulators={"lsst": emu})

    with pytest.raises(TypeError, match="mix"):
        emulate_products({"SNIa": nf_r0, "AGN": p_r0}, survey, emulators={"lsst": emu})

    for bad_seq in ([nf_r0], {"SNIa": [nf_r0]}):
        with pytest.raises(TypeError):
            emulate_products(bad_seq, survey, emulators={"lsst": emu})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="group_cols"):
        emulate_products({"glSNIa": nf_r0}, survey, emulators={"lsst": emu}, group_cols="lens.system_id")
    with pytest.raises(ValueError, match="unknown"):
        emulate_products(
            {"glSNIa": nf_r0}, survey, emulators={"lsst": emu}, group_cols={"unknown": "lens.id"}
        )

    work_file = tmp_path / "not_a_dir.txt"
    work_file.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        emulate_products(p_r0, survey, emulators={"lsst": emu}, work_dir=work_file)
    with pytest.raises(ValueError, match="work_dir"):
        emulate_products(p_r0, survey, emulators={"lsst": emu}, work_dir="   ")
    with pytest.raises(TypeError, match="work_dir"):
        emulate_products(p_r0, survey, emulators={"lsst": emu}, work_dir=b"/tmp/bad")  # type: ignore[call-overload]


def test_emulate_products_survey_selection_skipping_and_original_survey_idx(
    spectrograph_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Skip spectrographs/unmapped surveys, reject duplicates/bare str, and preserve original survey_idx."""
    survey_b, survey_c = make_survey_info("survey_b", n_visits=2), make_survey_info("survey_c", n_visits=2)
    emu = PipelineEmulator([SceneStage(), _StubDetect()], stamp_size=51)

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

    out = emulate_products(
        {"SNIa": nf},
        [spectrograph_survey_info, survey_b, survey_c],
        emulators={"survey_b": emu},
        rng=42,
        progress_bar=False,
    )
    assert list(out) == ["survey_b"] and int(out["survey_b"]["lightcurve"].iloc[0]["obs_idx"].iloc[0]) == 0

    register_default_emulator(
        "survey_b", lambda: PipelineEmulator([SceneStage(), _StubDetect()], stamp_size=51)
    )
    out_reg = emulate_products({"SNIa": nf}, [spectrograph_survey_info, survey_b], rng=42, progress_bar=False)
    assert list(out_reg) == ["survey_b"] and len(out_reg["survey_b"]) == 1

    out_sub = emulate_products(
        {"SNIa": nf},
        [spectrograph_survey_info, survey_b, survey_c],
        emulators={"survey_b": emu, "survey_c": emu},
        surveys=["survey_c"],
        rng=42,
        progress_bar=False,
    )
    assert (
        list(out_sub) == ["survey_c"]
        and int(out_sub["survey_c"]["lightcurve"].iloc[0]["obs_idx"].iloc[0]) == 1
    )

    with pytest.raises(TypeError, match="surveys"):
        emulate_products({"SNIa": nf}, [survey_b], emulators={"survey_b": emu}, surveys="survey_b")
    with pytest.raises(ValueError, match="Unknown survey"):
        emulate_products({"SNIa": nf}, [survey_b], emulators={"survey_b": emu}, surveys=["missing_survey"])
    with pytest.raises(ValueError, match="Duplicate"):
        emulate_products(
            {"SNIa": nf}, [survey_b, make_survey_info("survey_b", n_visits=2)], emulators={"survey_b": emu}
        )


def test_emulate_products_all_base_stages_blended_scene_drp_reproducibility_and_empty(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """Exercise base pipeline, blended scene+vetting+forced+finalize_region, DRP, RNG, and empty inputs."""
    survey = make_survey_info("lsst", n_visits=2, rotation=(0.0, 30.0))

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

    # 1. All 13 minimal base stage classes -> 0-row canonical NestedFrame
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

    # 2. Blended scene: vetting, shadowed forced payload, nested band_updates, finalize_region, blinding, RNG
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
    cat = emulate_products({"SNIa": nf}, survey, emulators={"lsst": full_emu}, rng=99, progress_bar=False)[
        "lsst"
    ]
    # (180.0, 0.0) lies in HEALPix order-0 pixel 6.
    assert len(cat) == 1 and int(cat["object_id"].iloc[0]) == encode_object_id(0, 6, 0)
    assert cat["obj_note"].iloc[0] == "assoc_ok"
    assert list(cat["truth"].iloc[0]["truth_id"]) == [0, 1]
    lc = cat["lightcurve"].iloc[0]
    assert list(lc["obs_idx"]) == [0, 1] and list(lc["detected"]) == [True, False]
    assert len(cat["band_updates"].iloc[0]) == 1
    non_empty_finalize = [(name, payloads) for name, payloads in finalize_log if payloads]
    assert [name for name, _ in non_empty_finalize] == ["detect", "forced"]
    assert [p.payload for p in non_empty_finalize[0][1]] == ["payload_v0_d0"]
    assert [p.payload for p in non_empty_finalize[1][1]] == ["forced_v1_o0"]

    assert_catalog_blinded(cat)

    cat_repeat = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": full_emu}, rng=99, progress_bar=False
    )["lsst"]
    assert cat_repeat["lightcurve"].iloc[0]["flux"].iloc[0] == pytest.approx(lc["flux"].iloc[0])

    survey_alt = make_survey_info("alt_survey", n_visits=2, rotation=(0.0, 30.0))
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

    # 3. 3-block DRP with non-contiguous vet index [1], scene-stage DetectionRowRef survival & parity
    class _VetKeepSecond(BaseVettingStage):
        def run(self, work: Workspace) -> None:
            det = work["detections"]
            if det is None or len(det) == 0:
                return
            kept = det.iloc[1:].copy()
            work["detections"] = kept if len(kept) > 0 else None

    scene_payload_log: list[ResolvedPayload] = []

    class _DRPAssociateWithPayload(_DRPSceneAssociate):
        def run(self, work: Workspace) -> None:
            super().run(work)
            hist_det = work["history"].detections
            if len(hist_det) > 0:
                tag, oidx = str(hist_det["det_tag"].iloc[0]), int(hist_det["obs_idx"].iloc[0])
                work.defer_payload("scene_det", DetectionRowRef(oidx, "det_tag", tag), f"scene_{tag}")

        def finalize_region(
            self, payloads: Sequence[ResolvedPayload], *, stage_dir: Path | None, region: tuple[int, int]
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
    lc_drp = out_drp1["lsst"]["lightcurve"].iloc[0]
    assert list(lc_drp["obs_idx"]) == [0, 1] and list(lc_drp["detected"]) == [True, False]
    assert np.isfinite(lc_drp["forced_flux"].iloc[0]) and np.isfinite(lc_drp["forced_flux"].iloc[1])
    det_non_empty = [p for _, payloads in det_payload_log for p in payloads]
    assert [p.payload for p in det_non_empty] == ["payload_v0_d1"]
    assert [p.payload for p in scene_payload_log] == ["scene_v0_d1"]
    assert scene_payload_log[0].object_id == encode_object_id(0, 6, 0)

    out_drp2 = emulate_products({"SNIa": nf}, survey, emulators={"lsst": drp_emu}, rng=42, progress_bar=False)
    assert_emulated_catalogs_equal(out_drp1["lsst"], out_drp2["lsst"])

    # 4. Zero-visit empty survey parity & all-zero-flux false-positive empty truth table
    empty_survey = make_survey_info("empty_survey", n_visits=0)
    nf_empty = make_nested_frame(
        [{"id": 0, "ra": 180.0, "dec": 0.0, "lightcurve": []}], params={"sn.amp": [1.0]}
    )
    out_empty = emulate_products(
        {"SNIa": nf_empty}, empty_survey, emulators={"empty_survey": full_emu}, rng=7, progress_bar=False
    )
    assert len(out_empty["empty_survey"]) == 0 and list(out_empty["empty_survey"].columns) == list(
        cat.columns
    )

    class _FalsePositiveDetect(DetectionStage):
        reads = ("components",)
        writes = ("detections",)

        def run(self, work: Workspace) -> None:
            assert work.visit is not None
            work["detections"] = (
                pd.DataFrame(
                    {
                        "scene_id": [work.scene.scene_id],
                        "obs_idx": [0],
                        "ra": [180.0],
                        "dec": [0.0],
                        "snr": [6.5],
                    }
                )
                if work.visit.obs_idx == 0
                else None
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
    out_fp = emulate_products(
        {"SNIa": nf_zero},
        survey,
        emulators={"lsst": PipelineEmulator([SceneStage(), _FalsePositiveDetect()], stamp_size=51)},
        rng=7,
        progress_bar=False,
    )
    assert len(out_fp["lsst"]) == 1
    truth_fp = out_fp["lsst"]["truth"].iloc[0]
    assert len(truth_fp) == 0 and tuple(truth_fp.columns) == TRUTH_CORE_COLUMNS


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
        assert work.visit is not None and work.visit.sigma_f is not None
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
        assert work.visit is not None and work.visit.sigma_f is not None
        targets = work["forced_targets"]
        if targets is None or len(targets) == 0:
            work["forced"] = None
            return
        obs = work["components"].observations
        v_obs = obs[obs["obs_idx"] == work.visit.obs_idx]
        flux_true = float(v_obs["flux_perfect"].sum()) if len(v_obs) > 0 else 0.0
        rows: list[dict[str, Any]] = []
        for _, obj in targets.iterrows():
            ra, dec = float(obj["obj_ra"]), float(obj["obj_dec"])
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


class _SimpleFuture:
    """Minimal Future wrapper mimicking Dask Client.map return objects."""

    def __init__(self, value: Any = None, *, exc: BaseException | None = None) -> None:
        self._value = value
        self._exc = exc
        self.cancelled: bool = False
        self.awaited: bool = False

    def cancel(self) -> bool:
        """Mark future cancelled so subsequent ``result()`` raises immediately."""
        self.cancelled = True
        return True

    def result(self) -> Any:
        """Return wrapped result value or raise configured exception."""
        if self.cancelled:
            raise RuntimeError("cancelled before worker settled")
        self.awaited = True
        if self._exc is not None:
            raise self._exc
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
    """Custom Future-returning executor exposing ``pure`` and optional task failure injection."""

    def __init__(self, *, fail_idx: int | None = None) -> None:
        self.pure_values: list[bool] = []
        self.futures: list[_SimpleFuture] = []
        self._fail_idx = fail_idx

    def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any], *, pure: bool = True) -> list[Any]:
        """Record ``pure`` and return ``_SimpleFuture`` objects (injecting failure at ``fail_idx``)."""
        self.pure_values.append(pure)
        tasks = list(iterable)
        if self._fail_idx is None:
            self.futures = [_SimpleFuture(fn(item)) for item in tasks]
        else:
            self.futures = [
                _SimpleFuture(exc=RuntimeError(f"boom{i}")) if i == self._fail_idx else _SimpleFuture(None)
                for i in range(len(tasks))
            ]
        return list(self.futures)


def _build_multi_cluster_frame(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> NestedFrame:
    """Build a 40-component sky patch spanning many HEALPix pixels with tight FoF pairs."""
    rng = np.random.default_rng(31415)
    rows: list[dict[str, Any]] = []
    cid = 0
    # 10 tight 2-component FoF blends + 2 border-straddling blends + 16 isolated sources.
    for _ in range(10):
        ra0, dec0 = float(rng.uniform(170.0, 190.0)), float(rng.uniform(-10.0, 10.0))
        for k in range(2):
            rows.append(
                comp_row(
                    cid,
                    ra0 + (k * 3.0) / 3600.0,
                    dec0,
                    [obs_dict(0, 60000.0, 100.0 + 5.0 * cid, "r"), obs_dict(1, 60001.0, 0.0, "g")],
                )
            )
            cid += 1
    for b_ra, b_dec in ((180.0, -0.5 / 3600.0), (180.0 - 0.5 / 3600.0, 1.0)):
        for k in range(2):
            rows.append(
                comp_row(
                    cid,
                    b_ra + (k * 3.0) / 3600.0,
                    b_dec + (k * 1.0) / 3600.0,
                    [obs_dict(0, 60000.0, 100.0 + 5.0 * cid, "r"), obs_dict(1, 60001.0, 0.0, "g")],
                )
            )
            cid += 1
    for _ in range(16):
        ra0, dec0 = float(rng.uniform(170.0, 190.0)), float(rng.uniform(-10.0, 10.0))
        rows.append(
            comp_row(
                cid,
                ra0,
                dec0,
                [
                    obs_dict(0, 60000.0, 120.0 + 3.0 * cid, "r"),
                    obs_dict(1, 60001.0, 90.0 + 2.0 * cid, "g"),
                ],
            )
        )
        cid += 1
    return make_nested_frame(rows)


def test_emulate_products_border_invariance_and_empty_margin_pixel(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Blended border scene drifting into a zero-component margin pixel appears once with one payload."""
    dec_edge = math.degrees(math.asin(2.0 / 3.0))
    survey = make_survey_info("lsst", ra_center=0.0, dec_center=dec_edge, n_visits=2, rotation=(0.0, 25.0))

    # Both components sit in pixel (0, 4) just south of the edge with empty pixel (0, 0).
    nf = make_nested_frame(
        [
            comp_row(
                0,
                0.0,
                dec_edge - 3.0 / 3600.0,
                [obs_dict(0, 60000.0, 150.0, "r"), obs_dict(1, 60001.0, 0.0, "g")],
            ),
            comp_row(
                1,
                0.0,
                dec_edge - 1.0 / 3600.0,
                [obs_dict(0, 60000.0, 100.0, "r"), obs_dict(1, 60001.0, 0.0, "g")],
            ),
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
    cat = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=42, progress_bar=False)["lsst"]
    assert len(cat) == 1
    assert decode_object_id(int(cat["object_id"].iloc[0])) == (0, 0, 0)
    assert list(cat["truth"].iloc[0]["truth_id"]) == [0, 1]

    # Empty margin region (0, 0) received the sole surviving payload; (0, 4) and (0, 3) received [].
    assert len(finalize_log) == len({reg for reg, _ in finalize_log})
    by_region = dict(finalize_log)
    assert (0, 0) in by_region and (0, 4) in by_region
    assert len(by_region[(0, 0)]) == 1
    assert by_region[(0, 0)][0].object_id == encode_object_id(0, 0, 0)
    for reg, payloads in finalize_log:
        if reg != (0, 0):
            assert payloads == []


def test_emulate_products_multi_row_limit_value_parity(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Changing max_rows_per_region changes only object_id and row order across all output columns."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=2, rotation=(0.0, 25.0))
    nf = _build_multi_cluster_frame(make_nested_frame, comp_row, obs_dict)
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
    fof_check = FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=5, max_order=4)
    ra_np, dec_np = nf["ra"].to_numpy(dtype=np.float64), nf["dec"].to_numpy(dtype=np.float64)
    labels_check = fof_check.group(ra_np, dec_np)
    fine_part = partition_sky(ra_np, dec_np, labels_check, max_rows_per_region=5, margin=10.0, max_order=4)
    assert sum(len(sids) for sids in fine_part.region_scene_ids.values()) > int(labels_check.max()) + 1

    assert len(out_coarse) == 28  # 12 blended pairs + 16 isolated components
    assert set(out_coarse["object_id"].tolist()) != set(out_fine["object_id"].tolist())
    assert list(out_fine["object_id"]) == sorted(out_fine["object_id"].tolist())
    assert_emulated_catalogs_equal(out_coarse, out_fine, ignore_object_id_and_order=True)


def test_emulate_products_no_silent_drop_raises_region_border_error(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Object shifting farther than margin from all scene components raises RegionBorderError."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=2, rotation=(0.0, 25.0))
    nf = make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 100.0, "r")])])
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
    make_survey_info: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    spawn_pool: ProcessPoolExecutor,
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """All safe executors yield bit-identical outputs (incl. object_id/order); unsafe ones raise."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=2, rotation=(0.0, 25.0))
    nf = _build_multi_cluster_frame(make_nested_frame, comp_row, obs_dict)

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
    assert len({decode_object_id(int(oid))[:2] for oid in ref["object_id"].tolist()}) > 1

    # 1. num_jobs=1 (serial) and num_jobs=2 (auto JoblibExecutor with loky backend)
    for nj in (1, 2):
        out_nj = emulate_products(
            {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, num_jobs=nj, progress_bar=False
        )["lsst"]
        assert_emulated_catalogs_equal(ref, out_nj)

    # 2. ProcessPoolExecutor with spawn context (shared resilient session fixture; pass directly)
    out_proc = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, executor=spawn_pool, progress_bar=False
    )["lsst"]
    assert_emulated_catalogs_equal(ref, out_proc)

    # 3. Custom direct-return .map() executor
    direct_exec = _DirectMapExecutor()
    out_direct = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, executor=direct_exec, progress_bar=False
    )["lsst"]
    assert direct_exec.calls == 1
    assert_emulated_catalogs_equal(ref, out_direct)

    # 4. Unordered executor still produces strictly ascending object_id
    out_unord = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=2026,
        executor=_UnorderedMapExecutor(),
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(ref, out_unord)

    # 5. Future-returning Dask-like executor receives pure=False
    dask_exec = _DaskLikeFutureExecutor()
    out_dask = emulate_products(
        {"SNIa": nf}, survey, emulators={"lsst": emu}, rng=2026, executor=dask_exec, progress_bar=False
    )["lsst"]
    assert dask_exec.pure_values == [False]
    assert_emulated_catalogs_equal(ref, out_dask)

    # 6. Validation errors (mutual exclusion, missing .map, thread pools, fork contexts, num_jobs)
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
        with pytest.raises(ValueError, match="fork"):
            emulate_products(
                {"SNIa": nf},
                survey,
                emulators={"lsst": emu},
                executor=JoblibExecutor(
                    joblib.Parallel(n_jobs=2, backend=multiprocessing.get_context("fork"))
                ),
            )
    for t_par in (
        joblib.Parallel(n_jobs=2, backend="threading"),
        joblib.Parallel(n_jobs=2, prefer="threads"),
    ):
        with pytest.raises(ValueError, match="threading"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, executor=JoblibExecutor(t_par))
    for bad_val in (0, -2):
        with pytest.raises(ValueError, match="num_jobs"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, num_jobs=bad_val)
    for bad_type in (True, 1.5):
        with pytest.raises(TypeError, match="num_jobs"):
            emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, num_jobs=bad_type)  # type: ignore[arg-type]


def test_emulate_products_scene_order_invariance(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outputs are bit-identical under both shuffled input rows and permuted per-region scene order."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=2, rotation=(0.0, 25.0))
    nf = _build_multi_cluster_frame(make_nested_frame, comp_row, obs_dict)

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
    assert_emulated_catalogs_equal(out_fwd, out_shuf)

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
    assert_emulated_catalogs_equal(out_fwd, out_rev)


# ---------------------------------------------------------------------------
# PR 8a: Out-of-core Parquet & HATS output, stage_dir, validation & drain
# ---------------------------------------------------------------------------

_CAT_TIER_DTYPE = pd.CategoricalDtype(categories=["bright", "faint"])


class _StampAndCategoryStage(Stage):
    """Add a nullable ``pa.list_(pa.float32())`` detection stamp and categorical object column."""

    scope = "visit"
    reads = ("detections", "objects")
    writes = ("detections", "objects")
    columns = (
        ColumnSpec("stamp", "detection", pa.list_(pa.float32())),
        ColumnSpec("obj_tier", "object", _CAT_TIER_DTYPE),
    )

    def run(self, work: Workspace) -> None:
        det = work["detections"]
        if det is not None and len(det) > 0:
            det_out = det.copy()
            stamp_type = pa.list_(pa.float32())
            stamps = pa.array([[float(f), 1.0, 2.0] for f in det_out["flux"]], type=stamp_type)
            det_out["stamp"] = pd.Series(stamps, dtype=pd.ArrowDtype(stamp_type), index=det_out.index)
            work["detections"] = det_out

        objs = work["objects"]
        if objs is not None and len(objs) > 0:
            obj_out = objs.copy()
            # Keep Region A (dec >= 0) all-null and Region B (dec < 0) populated to verify schema parity.
            tiers: list[Any] = [pd.NA if float(dec) >= 0.0 else "bright" for dec in obj_out["dec"]]
            obj_out["obj_tier"] = pd.Series(tiers, dtype=_CAT_TIER_DTYPE, index=obj_out.index)
            work["objects"] = obj_out


class _AuxWritingDetectStage(_PosKeyedBlendDetect):
    """Detector requiring ``output_path`` and writing auxiliary files into ``stage_dir``."""

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Any = None,
        class_labels: Any = None,
    ) -> None:
        super().check_compatibility(
            survey_info,
            stamp_size=stamp_size,
            output_path=output_path,
            group_cols=group_cols,
            class_labels=class_labels,
        )
        if output_path is None:
            raise CompatibilityError("_AuxWritingDetectStage requires output_path to be specified.")

    def finalize_region(
        self,
        payloads: Sequence[ResolvedPayload],
        *,
        stage_dir: Path | None,
        region: tuple[int, int],
    ) -> None:
        if payloads:
            assert stage_dir is not None and stage_dir.is_dir()
            (stage_dir / f"aux_{region[0]}_{region[1]}.txt").write_text(
                "\n".join(f"{p.object_id}:{p.payload}" for p in payloads),
                encoding="utf-8",
            )


class _FailOrSlowRegionDetect(_PosKeyedBlendDetect):
    """Synchronize sibling startup via marker file, then fail one region to test future draining."""

    def __init__(self, *, fail_region: tuple[int, int], wait_for_sibling: bool = True) -> None:
        super().__init__(dec_shift_arcsec=0.0)
        self.fail_region = fail_region
        self.wait_for_sibling = wait_for_sibling

    def finalize_region(
        self,
        payloads: Sequence[ResolvedPayload],
        *,
        stage_dir: Path | None,
        region: tuple[int, int],
    ) -> None:
        _ = payloads
        if region == self.fail_region:
            if self.wait_for_sibling and stage_dir is not None:
                deadline = time.monotonic() + 5.0
                while not any(stage_dir.glob("started_*.txt")) and time.monotonic() < deadline:
                    time.sleep(0.01)
            raise RuntimeError(f"Simulated region failure in {region}")
        if self.wait_for_sibling and stage_dir is not None:
            (stage_dir / f"started_{region[0]}_{region[1]}.txt").write_text("go", encoding="utf-8")
            time.sleep(0.15)
            assert stage_dir.is_dir(), "stage_dir was removed while sibling worker was still running!"
            (stage_dir / f"finished_{region[0]}_{region[1]}.txt").write_text("ok", encoding="utf-8")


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


def _make_two_region_fail_setup(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    *,
    wait_for_sibling: bool = True,
) -> tuple[SurveyInfo, NestedFrame, SkyPartition, PipelineEmulator]:
    """Build a 2-region survey, 2-component frame, sky partition, and failing emulator."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=2, rotation=(0.0, 25.0))
    nf = make_nested_frame(
        [
            comp_row(0, 170.0, 0.0, [obs_dict(0, 60000.0, 100.0, "r")]),
            comp_row(1, 190.0, 0.0, [obs_dict(0, 60000.0, 120.0, "r")]),
        ]
    )
    part = partition_sky(
        nf["ra"].to_numpy(dtype=np.float64),
        nf["dec"].to_numpy(dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
        max_rows_per_region=1,
        margin=10.0,
        max_order=2,
    )
    assert len(part.regions) >= 2
    fail_emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=1, max_order=2),
            _FailOrSlowRegionDetect(fail_region=part.regions[0], wait_for_sibling=wait_for_sibling),
            _StubAssociate(),
        ],
        stamp_size=51,
    )
    return survey, nf, part, fail_emu


def test_emulate_products_parquet_and_hats_output_lsst_roundtrip(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    spawn_pool: ProcessPoolExecutor,
    assert_parquet_matches_frame: Callable[..., None],
    assert_catalog_blinded: Callable[[NestedFrame], None],
    assert_expand_object_state_equal: Callable[[NestedFrame, NestedFrame], None],
) -> None:
    """LSSTAlertEmulator + custom stamp/category stage round-trips identically via Parquet & HATS/LSDB."""
    times = [60000.0, 60005.0, 60010.0, 60400.0]
    filters = ["r", "g", "r", "g"]
    survey = make_survey_info("lsst", times=times, filters=filters, seeing=0.8, noise_err=10.0)

    # Region A (near order-0 cap edge at ra=180, dec~41.81 -> spawns empty margin regions):
    # only early visits (span 10d < 360d -> empty band_updates!) + 1 forced-only visit (null stamp).
    dec_edge = math.degrees(math.asin(2.0 / 3.0))
    # Region B (ra=180..185, dec<0): early + late visits (>360d -> populated band_updates!) + forced-only.
    rows = [
        comp_row(
            0,
            180.0,
            dec_edge - 3.0 / 3600.0,
            [
                obs_dict(0, 60000.0, 500.0, "r"),
                obs_dict(1, 60005.0, 500.0, "g"),
                obs_dict(2, 60010.0, 0.0, "r"),
            ],
        ),
        comp_row(
            1,
            182.0,
            25.0,
            [
                obs_dict(0, 60000.0, 500.0, "r"),
                obs_dict(1, 60005.0, 500.0, "g"),
                obs_dict(2, 60010.0, 0.0, "r"),
            ],
        ),
        comp_row(
            2,
            180.0,
            -5.0,
            [
                obs_dict(0, 60000.0, 500.0, "r"),
                obs_dict(1, 60005.0, 500.0, "g"),
                obs_dict(2, 60010.0, 0.0, "r"),
                obs_dict(3, 60400.0, 500.0, "g"),
            ],
        ),
        comp_row(
            3,
            185.0,
            -10.0,
            [
                obs_dict(0, 60000.0, 500.0, "r"),
                obs_dict(1, 60005.0, 500.0, "g"),
                obs_dict(2, 60010.0, 0.0, "r"),
                obs_dict(3, 60400.0, 500.0, "g"),
            ],
        ),
    ]
    nf = make_nested_frame(rows)

    base_lsst = LSSTAlertEmulator(
        bands=("g", "r"),
        max_rows_per_region=2,
        max_order=2,
        margin=10.0,
    )
    emu = PipelineEmulator([*base_lsst.stages, _StampAndCategoryStage()], stamp_size=base_lsst.stamp_size)

    mem = emulate_products({"SNIa": nf}, survey, emulators={"lsst": emu}, rng=42, progress_bar=False)["lsst"]
    assert len(mem) == 4
    assert_catalog_blinded(mem)
    # Confirm Region A has empty band_updates and Region B has populated band_updates, plus forced nulls.
    bu_lens = [len(mem["band_updates"].iloc[i]) for i in range(len(mem))]
    assert min(bu_lens) == 0 and max(bu_lens) > 0
    lc_arr = pa.array(mem["lightcurve"].array)
    if isinstance(lc_arr, pa.ChunkedArray):
        lc_arr = lc_arr.combine_chunks()
    lc_flat_stamps = lc_arr.values.field("stamp")
    assert lc_flat_stamps.null_count > 0 and lc_flat_stamps.null_count < len(lc_flat_stamps)

    # Confirm empty margin regions genuinely exist and are skipped when writing disk outputs.
    part_check = partition_sky(
        nf["ra"].to_numpy(dtype=np.float64),
        nf["dec"].to_numpy(dtype=np.float64),
        np.arange(len(nf), dtype=np.int64),
        max_rows_per_region=2,
        margin=10.0,
        max_order=2,
    )
    assert len(part_check.empty_margin_regions) >= 1

    # 1. Plain Parquet outputs: serial, spawn_pool, and num_jobs=2 all match in-memory frame identically.
    for label, kw in (
        ("pq_serial", {}),
        ("pq_spawn", {"executor": spawn_pool}),
        ("pq_nj2", {"num_jobs": 2}),
    ):
        out_root = tmp_path / label
        pq_out = emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": emu},
            rng=42,
            output_path=out_root,
            output_format="parquet",
            progress_bar=False,
            **kw,
        )["lsst"]
        assert isinstance(pq_out, list) and 2 <= len(pq_out) < len(part_check.regions)
        assert all(p.is_file() and p.parent == out_root / "lsst" for p in pq_out)
        assert not (out_root / "lsst_aux").exists()
        assert not (out_root / "lsst" / ".tmp_write").exists()
        assert_parquet_matches_frame(pq_out, mem, is_hats=False)

    # 2. HATS output via spawn_pool: strict validation, object_id order, zero lsdb import, LSDB read.
    hats_root = tmp_path / "hats_spawn"
    cat_dir = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": emu},
        rng=42,
        output_path=hats_root,
        output_format="hats",
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert cat_dir == hats_root / "lsst"
    assert not (hats_root / "lsst_aux").exists()
    assert not (cat_dir / ".tmp_write").exists()
    assert is_valid_catalog(cat_dir, strict=True)

    # Confirm partition files sorted by (order, pixel) match ascending object_id and mem frame.
    part_paths = _hats_partition_paths(cat_dir)
    assert len(part_paths) >= 2
    for p in part_paths:
        oids = pq.ParquetFile(p).read(columns=["object_id"])["object_id"].to_pylist()
        assert oids == sorted(oids)
    assert_parquet_matches_frame(part_paths, mem, is_hats=True)

    lsdb = pytest.importorskip("lsdb")
    lcat = lsdb.open_catalog(cat_dir)
    assert list(lcat.columns) == list(mem.columns)
    computed = lcat.compute()
    assert computed.index.name == HATS_SPATIAL_INDEX_COLUMN
    computed_sorted = computed.sort_values("object_id", kind="mergesort").reset_index(drop=True)
    assert list(computed_sorted["object_id"]) == list(mem["object_id"])

    assert_expand_object_state_equal(computed_sorted, mem)

    cone = lcat.cone_search(ra=180.0, dec=-5.0, radius_arcsec=60.0).compute()
    assert len(cone) == 1 and float(cone["ra"].iloc[0]) == pytest.approx(180.0, abs=0.01)

    xmatch = lcat.crossmatch(
        lcat, radius_arcsec=1.0, suffixes=("_l", "_r"), suffix_method="overlapping_columns"
    ).compute()
    assert len(xmatch) == len(mem)


def test_emulate_products_output_empty_surveys_and_zero_detections(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    assert_parquet_matches_frame: Callable[..., None],
) -> None:
    """Both 0-active-component and 0-surviving-detection surveys write valid Parquet and HATS catalogs."""
    survey = make_survey_info("lsst", n_visits=2)
    emu_lsst = LSSTAlertEmulator(bands=("g", "r"))
    emu_zero_det = PipelineEmulator([SceneStage(), CandidatesStage(), DetectionStage()], stamp_size=51)

    nf_no_active = make_nested_frame([comp_row(0, 180.0, 0.0, [])])
    nf_zero_det = make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 100.0, "r")])])

    empty_hats_dirs: list[tuple[Path, list[str]]] = []
    for label, nf_in, emu in (
        ("no_active", nf_no_active, emu_lsst),
        ("zero_det", nf_zero_det, emu_zero_det),
    ):
        mem = emulate_products({"SNIa": nf_in}, survey, emulators={"lsst": emu}, rng=7, progress_bar=False)[
            "lsst"
        ]
        assert len(mem) == 0

        pq_root = tmp_path / f"{label}_pq"
        pq_paths = emulate_products(
            {"SNIa": nf_in},
            survey,
            emulators={"lsst": emu},
            rng=7,
            output_path=pq_root,
            output_format="parquet",
            progress_bar=False,
        )["lsst"]
        assert pq_paths == [pq_root / "lsst" / "region_0_0.parquet"]
        assert not (pq_root / "lsst_aux").exists()
        assert not (pq_root / "lsst" / ".tmp_write").exists()
        assert_parquet_matches_frame(pq_paths, mem, is_hats=False)

        hats_root = tmp_path / f"{label}_hats"
        cat_dir = emulate_products(
            {"SNIa": nf_in},
            survey,
            emulators={"lsst": emu},
            rng=7,
            output_path=hats_root,
            output_format="hats",
            progress_bar=False,
        )["lsst"]
        assert cat_dir == hats_root / "lsst"
        assert not (hats_root / "lsst_aux").exists()
        assert is_valid_catalog(cat_dir, strict=True)
        empty_hats_dirs.append((cat_dir, list(mem.columns)))

    lsdb = pytest.importorskip("lsdb")
    for cat_dir, expected_cols in empty_hats_dirs:
        lcat = lsdb.open_catalog(cat_dir)
        assert list(lcat.columns) == expected_cols
        ldf = lcat.compute()
        assert ldf.index.name == HATS_SPATIAL_INDEX_COLUMN and len(ldf) == 0


def test_emulate_products_stage_dir_aux_and_output_validation(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    spawn_pool: ProcessPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_dir preserves aux files, cleans when empty, validates collisions, and drains errors."""
    survey, nf, _, fail_emu = _make_two_region_fail_setup(
        make_survey_info, make_nested_frame, comp_row, obs_dict
    )

    aux_emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=1, max_order=2),
            _AuxWritingDetectStage(),
            _StubAssociate(),
        ],
        stamp_size=51,
    )
    with pytest.raises(CompatibilityError, match="output_path"):
        emulate_products({"SNIa": nf}, survey, emulators={"lsst": aux_emu}, rng=5, progress_bar=False)

    aux_root = tmp_path / "aux_hats"
    cat_dir = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": aux_emu},
        rng=5,
        output_path=aux_root,
        output_format="hats",
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert is_valid_catalog(cat_dir, strict=True)
    aux_dir = aux_root / "lsst_aux"
    assert aux_dir.is_dir()
    aux_files = sorted(aux_dir.glob("aux_*.txt"))
    assert len(aux_files) == 2
    assert not any(cat_dir.rglob("aux_*.txt"))

    plain_emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=1, max_order=2),
            _PosKeyedBlendDetect(),
            _StubAssociate(),
        ],
        stamp_size=51,
    )
    # Pre-existing empty output dir is allowed; empty stage_dir is cleaned up; relative output_path preserved.
    monkeypatch.chdir(tmp_path)
    rel_pre = Path("pre_empty")
    (rel_pre / "lsst").mkdir(parents=True)
    rel_out = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": plain_emu},
        rng=5,
        output_path=rel_pre,
        output_format="parquet",
        progress_bar=False,
    )["lsst"]
    assert all(not p.is_absolute() and p.parent == rel_pre / "lsst" for p in rel_out)
    assert not (rel_pre / "lsst_aux").exists()

    rel_hats = Path("rel_hats_out")
    rel_cat = emulate_products(
        {"SNIa": nf},
        survey,
        emulators={"lsst": plain_emu},
        rng=5,
        output_path=rel_hats,
        output_format="hats",
        progress_bar=False,
    )["lsst"]
    assert not rel_cat.is_absolute() and rel_cat == rel_hats / "lsst"
    assert is_valid_catalog(rel_cat, strict=True)

    # Upfront output validation errors.
    with pytest.raises(ValueError, match="output_format"):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": plain_emu},
            output_format="csv",  # type: ignore[call-overload]
        )
    with pytest.raises(ValueError, match="output_path"):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": plain_emu},
            output_format="hats",  # type: ignore[call-overload]
        )
    with pytest.raises(ValueError, match="output_path"):
        emulate_products({"SNIa": nf}, survey, emulators={"lsst": plain_emu}, output_path="   ")
    with pytest.raises(TypeError, match="output_path"):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": plain_emu},
            output_path=b"/tmp/bad",  # type: ignore[call-overload]
        )

    for bad_name in (".", "..", "a/b", "a\\b", " lsst "):
        bad_survey = make_survey_info(bad_name, n_visits=2)
        with pytest.raises(ValueError, match="survey_name"):
            emulate_products(
                {"SNIa": nf},
                bad_survey,
                emulators={bad_name.strip().lower(): plain_emu},
                output_path=tmp_path / "bad_sname",
                progress_bar=False,
            )

    # Review Focus #5: multi-survey directory alias collision ("foo" and "foo_aux").
    s_foo = make_survey_info("foo", n_visits=2)
    s_foo_aux = make_survey_info("foo_aux", n_visits=2)
    with pytest.raises(ValueError, match="collision"):
        emulate_products(
            {"SNIa": nf},
            [s_foo, s_foo_aux],
            emulators={"foo": plain_emu, "foo_aux": plain_emu},
            output_path=tmp_path / "alias_collision",
            progress_bar=False,
        )

    # Pre-existing non-empty survey_dir or stage_dir raises FileExistsError.
    non_empty_sdir = tmp_path / "non_empty_sdir"
    (non_empty_sdir / "lsst").mkdir(parents=True)
    (non_empty_sdir / "lsst" / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": plain_emu},
            output_path=non_empty_sdir,
            progress_bar=False,
        )

    non_empty_aux = tmp_path / "non_empty_aux"
    (non_empty_aux / "lsst_aux").mkdir(parents=True)
    (non_empty_aux / "lsst_aux" / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        emulate_products(
            {"SNIa": nf}, survey, emulators={"lsst": plain_emu}, output_path=non_empty_aux, progress_bar=False
        )

    # Review Focus #5: worker failure under spawn_pool drains sibling workers before cleanup.
    drain_root = tmp_path / "drain_spawn"
    with pytest.raises(RuntimeError, match="Simulated region failure"):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": fail_emu},
            rng=5,
            output_path=drain_root,
            output_format="parquet",
            executor=spawn_pool,
            progress_bar=False,
        )
    # Sibling worker completed while stage_dir was still alive; .tmp_write was cleaned.
    assert not (drain_root / "lsst" / ".tmp_write").exists()
    assert len(list((drain_root / "lsst_aux").glob("finished_*.txt"))) >= 1

    # Fast serial failure when no aux files were written: empty stage_dir and .tmp_write are both removed.
    _, _, _, fail_no_marker = _make_two_region_fail_setup(
        make_survey_info, make_nested_frame, comp_row, obs_dict, wait_for_sibling=False
    )
    clean_fail_root = tmp_path / "drain_clean"
    with pytest.raises(RuntimeError, match="Simulated region failure"):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": fail_no_marker},
            rng=5,
            output_path=clean_fail_root,
            output_format="parquet",
            progress_bar=False,
        )
    assert not (clean_fail_root / "lsst" / ".tmp_write").exists()
    assert not (clean_fail_root / "lsst_aux").exists()

    # Non-concurrent.futures (Dask-like) futures are drained via result() without premature cancel().
    dask_exec = _DaskLikeFutureExecutor(fail_idx=0)
    with pytest.raises(RuntimeError, match="boom0"):
        emulate_products(
            {"SNIa": nf},
            survey,
            emulators={"lsst": plain_emu},
            rng=5,
            executor=dask_exec,
            progress_bar=False,
        )
    assert len(dask_exec.futures) >= 2
    assert all((not f.cancelled) and f.awaited for f in dask_exec.futures[1:])

    # Worker-raised BaseException (e.g. SystemExit) still drains running sibling stdlib futures.
    sibling_done: list[bool] = []

    def _sys_exit_or_wait(idx: int) -> int:
        if idx == 0:
            time.sleep(0.05)
            raise SystemExit(1)
        time.sleep(0.15)
        sibling_done.append(True)
        return idx

    with ThreadPoolExecutor(max_workers=2) as tpool:
        with pytest.raises(SystemExit):
            emulate_mod._map_tasks(
                _sys_exit_or_wait,
                [0, 1],
                executor=tpool,
                num_jobs=None,
                desc="test",
                unit="task",
                progress_bar=False,
            )
        assert sibling_done == [True]


# ---------------------------------------------------------------------------
# PR 8b: Out-of-core 3-pass Parquet input re-sort, work_dir, parity & scaling
# ---------------------------------------------------------------------------


class _WildcardParamCheckStage(Stage):
    """Verify projected wildcard/unified params on every scene and attach a summary object column."""

    scope = "scene"
    reads = ("components", "objects")
    writes = ("objects",)
    params = {"SNIa": ("host.*",)}
    group_invariant_params = {"glSNIa": ("lens.z_lens",)}
    columns = (ColumnSpec("host_vec_sum", "object", np.float64),)

    def run(self, work: Workspace) -> None:
        objs = work["objects"]
        if objs is None or len(objs) == 0:
            return
        comp_tbl = work["components"]
        val = 0.0
        if "SNIa" in comp_tbl.params and "host.vec" in comp_tbl.params["SNIa"].columns:
            vec_s = comp_tbl.params["SNIa"]["host.vec"]
            assert isinstance(vec_s.dtype, pd.ArrowDtype)
            assert vec_s.dtype.pyarrow_dtype == pa.list_(pa.float64())
            for item in vec_s.tolist():
                val += sum(item)
        obj_out = objs.copy()
        obj_out["host_vec_sum"] = np.full(len(obj_out), val, dtype=np.float64)
        work["objects"] = obj_out


def test_emulate_products_parquet_inputs_exact_parity_all_modes(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    spectrograph_survey_info: SurveyInfo,
    spawn_pool: ProcessPoolExecutor,
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_parquet_matches_frame: Callable[..., None],
) -> None:
    """Parquet inputs match ClassRound in-memory reference bit-for-bit across all 3 output modes."""
    times = [60000.0, 60005.0, 60010.0, 60400.0]
    filters = ["r", "g", "r", "g"]
    survey = make_survey_info(
        "lsst", ra_center=0.0, dec_center=0.0, times=times, filters=filters, seeing=0.8, noise_err=10.0
    )
    survey_list = [spectrograph_survey_info, survey]  # active lsst is at survey_idx=1!

    def _s1_obs(flux: float = 500.0, *, long_span: bool = False) -> list[dict[str, Any]]:
        obs = [
            obs_dict(0, 60000.0, flux, "r", survey_idx=1),
            obs_dict(1, 60005.0, flux, "g", survey_idx=1),
            obs_dict(2, 60010.0, 0.0, "r", survey_idx=1),
        ]
        if long_span:
            obs.append(obs_dict(3, 60400.0, flux, "g", survey_idx=1))
        return obs

    dict_t = pa.dictionary(pa.int32(), pa.string())
    # SNIa: flat list[Path] with shuffled IDs, zero-visit row, inactive intermediate part,
    # RA=0/360 border blend partner, fixed_size_list in part 0 + 1-row list final batch in part 2.
    sn_p0 = make_nested_frame(
        [
            comp_row(20, 359.9997, 0.0, _s1_obs(450.0, long_span=True)),
            comp_row(5, 10.0, 15.0, []),  # 0-visit row (null lightcurve in Parquet)
            comp_row(10, 12.0, 20.0, _s1_obs(550.0, long_span=False)),
        ],
        params={
            "host.z": [0.1, 0.2, 0.3],
            "host.vec": [[1.0, 2.0], [9.0, 9.0], [3.0, 4.0]],
            "host.tag": ["spiral", "unused", "elliptical"],
        },
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2), "host.tag": dict_t},
        categorical_filter=True,
    )
    sn_p1_inactive = make_nested_frame(
        [comp_row(0, 25.0, 5.0, [obs_dict(0, 60000.0, 100.0, "r", survey_idx=0)])],
        params={"host.z": [0.0], "host.vec": [[0.0, 0.0]], "host.tag": ["none"]},
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2), "host.tag": dict_t},
    )
    sn_p2_single = make_nested_frame(
        [comp_row(3, 330.0, -25.0, _s1_obs(600.0, long_span=True))],
        params={"host.z": [0.4], "host.vec": [[5.0, 6.0]], "host.tag": ["dwarf"]},
        params_arrow_types={"host.vec": pa.list_(pa.float64()), "host.tag": dict_t},
    )

    # glSNIa: multi-round SimulationRounds straddling files & RA=0/360 border (blending with SNIa id=20).
    gl_r0_p0 = make_nested_frame(
        [comp_row(0, 0.0003, 0.0, _s1_obs(480.0, long_span=True))],
        params={"lens.system_id": [7], "lens.z_lens": [0.45]},
    )
    gl_r0_p1 = make_nested_frame(
        [comp_row(1, 35.0, -5.0, _s1_obs(520.0, long_span=False))],
        params={"lens.system_id": [7], "lens.z_lens": [0.45]},
    )
    gl_r1_p0 = make_nested_frame(
        [comp_row(0, 345.0, -10.0, _s1_obs(510.0, long_span=True))],
        params={"lens.system_id": [7], "lens.z_lens": [0.65]},
    )

    # AGN: single bare Path.
    agn_p0 = make_nested_frame([comp_row(0, 12.0005, 20.0, _s1_obs(420.0, long_span=False))])

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    sn_paths = [in_dir / "sn_p0.parquet", in_dir / "sn_p1.parquet", in_dir / "sn_p2.parquet"]
    sn_p0.to_parquet(sn_paths[0], row_group_size=2)
    sn_p1_inactive.to_parquet(sn_paths[1])
    sn_p2_single.to_parquet(sn_paths[2])

    gl_r0_paths = [in_dir / "gl_r0_p0.parquet", in_dir / "gl_r0_p1.parquet"]
    gl_r1_path = in_dir / "gl_r1_p0.parquet"
    gl_r0_p0.to_parquet(gl_r0_paths[0])
    gl_r0_p1.to_parquet(gl_r0_paths[1])
    gl_r1_p0.to_parquet(gl_r1_path)

    agn_path = in_dir / "agn.parquet"
    agn_p0.to_parquet(agn_path)

    base_lsst = LSSTAlertEmulator(bands=("g", "r"), max_rows_per_region=2, max_order=2, margin=10.0)
    emu = PipelineEmulator([*base_lsst.stages, _WildcardParamCheckStage()], stamp_size=base_lsst.stamp_size)

    # Reference built from the exact same ordered part files loaded individually into ClassRound.
    mem_results = {
        "SNIa": ClassRound(tuple(npd.read_parquet(p) for p in sn_paths)),
        "glSNIa": SimulationRounds(
            (
                ClassRound(tuple(npd.read_parquet(p) for p in gl_r0_paths)),
                npd.read_parquet(gl_r1_path),
            )
        ),
        "AGN": npd.read_parquet(agn_path),
    }
    file_results = {
        "SNIa": sn_paths,
        "glSNIa": SimulationRounds((gl_r0_paths, gl_r1_path)),
        "AGN": agn_path,
    }
    gcols = {"glSNIa": "lens.system_id"}

    ref = emulate_products(
        mem_results,
        survey_list,
        emulators={"lsst": emu},
        group_cols=gcols,
        rng=2026,
        progress_bar=False,
    )["lsst"]
    assert len(ref) >= 4
    assert list(ref["object_id"]) == sorted(ref["object_id"].tolist())

    # 1. Parquet-in -> in-memory NestedFrame (serial, unordered executor).
    explicit_work = tmp_path / "work_root"
    for executor in (None, _UnorderedMapExecutor()):
        got = emulate_products(
            file_results,
            survey_list,
            emulators={"lsst": emu},
            group_cols=gcols,
            rng=2026,
            work_dir=explicit_work,
            executor=executor,
            progress_bar=False,
        )["lsst"]
        assert_emulated_catalogs_equal(ref, got)
    assert explicit_work.is_dir() and list(explicit_work.iterdir()) == []

    # 2. Parquet-in -> Parquet-out (spawn_pool).
    pq_out_root = tmp_path / "pq_out"
    pq_paths = emulate_products(
        file_results,
        survey_list,
        emulators={"lsst": emu},
        group_cols=gcols,
        rng=2026,
        output_path=pq_out_root,
        output_format="parquet",
        executor=spawn_pool,
        progress_bar=False,
    )["lsst"]
    assert_parquet_matches_frame(pq_paths, ref, is_hats=False)
    assert not any(tmp_path.glob(".emulynx_work_*"))

    # 3. Parquet-in -> HATS-out (num_jobs=2) + strict validation + LSDB read.
    hats_out_root = tmp_path / "hats_out"
    cat_dir = emulate_products(
        file_results,
        survey_list,
        emulators={"lsst": emu},
        group_cols=gcols,
        rng=2026,
        output_path=hats_out_root,
        output_format="hats",
        num_jobs=2,
        progress_bar=False,
    )["lsst"]
    assert is_valid_catalog(cat_dir, strict=True)
    part_paths = _hats_partition_paths(cat_dir)
    assert_parquet_matches_frame(part_paths, ref, is_hats=True)
    assert not any(tmp_path.glob(".emulynx_work_*"))

    # 0-active Parquet input short-circuits cleanly without creating work_dir or stage_dir.
    empty_work = tmp_path / "empty_work"
    empty_out = emulate_products(
        {"SNIa": [sn_paths[1]]},
        survey_list,
        emulators={"lsst": emu},
        rng=2026,
        work_dir=empty_work,
        progress_bar=False,
    )["lsst"]
    assert len(empty_out) == 0 and not empty_work.exists()

    lsdb = pytest.importorskip("lsdb")
    lcat = lsdb.open_catalog(cat_dir)
    assert list(lcat.columns) == list(ref.columns)
    ldf = lcat.compute().sort_values("object_id", kind="mergesort").reset_index(drop=True)
    assert list(ldf["object_id"]) == list(ref["object_id"])


def test_emulate_products_cross_part_lens_mismatch_aborts_before_pass3(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-part & cross-region group_invariant_params mismatch raises before Pass 3 and cleans work_dir."""
    survey = make_survey_info("lsst", n_visits=2)
    emu = PipelineEmulator(
        [FriendsOfFriendsScenes(max_rows_per_region=1, max_order=2), _StubDetect()],
        stamp_size=51,
    )
    p0 = make_nested_frame(
        [comp_row(0, 10.0, 0.0, [obs_dict(0, 60000.0, 100.0, "r")])],
        params={"lens.system_id": [11], "lens.z_lens": [0.4]},
    )
    p1 = make_nested_frame(
        [comp_row(0, 200.0, -20.0, [obs_dict(0, 60000.0, 100.0, "r")])],
        params={"lens.system_id": [11], "lens.z_lens": [0.8]},
    )
    f0, f1 = tmp_path / "lens_p0.parquet", tmp_path / "lens_p1.parquet"
    p0.to_parquet(f0)
    p1.to_parquet(f1)

    pass3_calls = 0
    orig_region_fn = emulate_mod._run_region_task

    def _spy_region(task: Any) -> Any:
        nonlocal pass3_calls
        pass3_calls += 1
        return orig_region_fn(task)

    monkeypatch.setattr(emulate_mod, "_run_region_task", _spy_region)
    work_root = tmp_path / "work"
    with pytest.raises(ValueError) as exc_info:
        emulate_products(
            {"glSNIa": [f0, f1]},
            survey,
            emulators={"lsst": emu},
            group_cols={"glSNIa": "lens.system_id"},
            work_dir=work_root,
            progress_bar=False,
        )
    msg = str(exc_info.value)
    assert "lens" in msg and "lens.z_lens" in msg and "glSNIa" in msg and "glSNIa:r0:11" in msg
    assert pass3_calls == 0
    assert work_root.is_dir() and list(work_root.iterdir()) == []


def test_emulate_products_parquet_worker_failure_drains_and_cleans_work_dir(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    spawn_pool: ProcessPoolExecutor,
) -> None:
    """Worker failure on Parquet inputs drains siblings, preserves work_dir parent, and cleans run subdir."""
    survey, nf, _, fail_emu = _make_two_region_fail_setup(
        make_survey_info, make_nested_frame, comp_row, obs_dict
    )
    pq_in = tmp_path / "in.parquet"
    nf.to_parquet(pq_in)

    work_root = tmp_path / "explicit_work"
    out_root = tmp_path / "out"
    with pytest.raises(RuntimeError, match="Simulated region failure"):
        emulate_products(
            {"SNIa": pq_in},
            survey,
            emulators={"lsst": fail_emu},
            rng=5,
            output_path=out_root,
            output_format="parquet",
            work_dir=work_root,
            executor=spawn_pool,
            progress_bar=False,
        )
    assert work_root.is_dir() and list(work_root.iterdir()) == []
    assert not (out_root / "lsst" / ".tmp_write").exists()
    assert len(list((out_root / "lsst_aux").glob("finished_*.txt"))) >= 1

    # Concurrent Pass 2 worker failure under spawn_pool drains sibling Pass 2 writer and cleans work_dir.
    pass2_emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, margin=10.0),
            _PosKeyedBlendDetect(),
            _StubAssociate(),
        ],
        stamp_size=51,
    )
    p2_bad = make_nested_frame(
        [comp_row(0, 170.0, 0.0, [obs_dict(-1, 60000.0, 100.0, "r")])]  # negative obs_idx fails in Pass 2!
    )
    p2_good = make_nested_frame(
        [comp_row(i, 190.0 + 0.01 * i, 0.0, [obs_dict(0, 60000.0, 120.0, "r")]) for i in range(40)]
    )
    p2_bad_pq, p2_good_pq = tmp_path / "p2_bad.parquet", tmp_path / "p2_good.parquet"
    p2_bad.to_parquet(p2_bad_pq)
    p2_good.to_parquet(p2_good_pq)
    with pytest.raises(ValueError, match="Negative obs_idx"):
        emulate_products(
            {"SNIa": [p2_bad_pq, p2_good_pq]},
            survey,
            emulators={"lsst": pass2_emu},
            work_dir=work_root,
            executor=spawn_pool,
            progress_bar=False,
        )
    assert work_root.is_dir() and list(work_root.iterdir()) == []

    # Explicit work_dir overlapping managed survey output or auxiliary directories is rejected upfront.
    overlap_out = tmp_path / "overlap_out"
    for bad_work in (
        overlap_out / "lsst",
        overlap_out / "lsst" / "dataset",
        overlap_out / "lsst" / ".tmp_write",
        overlap_out / "lsst_aux",
    ):
        with pytest.raises(ValueError, match="work_dir"):
            emulate_products(
                {"SNIa": pq_in},
                survey,
                emulators={"lsst": pass2_emu},
                output_path=overlap_out,
                work_dir=bad_work,
                progress_bar=False,
            )


def test_emulate_products_parquet_scaling_many_parts_regions_and_groups(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """8 files, 80 components, multiple regions, and 10 cross-part groups match in-memory reference."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=2, rotation=(0.0, 25.0))
    rng = np.random.default_rng(12345)
    n_parts, comps_per_part, n_groups = 8, 10, 10
    group_z = rng.uniform(0.1, 1.2, size=n_groups)

    part_paths: list[Path] = []
    for p_idx in range(n_parts):
        rows: list[dict[str, Any]] = []
        sys_ids: list[int] = []
        z_vals: list[float] = []
        for k in range(comps_per_part):
            gid = k  # Each of 10 groups spans all 8 parts!
            ra = float(rng.uniform(135.0, 225.0))
            dec = float(rng.uniform(-40.0, 40.0))
            rows.append(
                comp_row(
                    k,
                    ra,
                    dec,
                    [
                        obs_dict(0, 60000.0, 100.0 + 2.0 * k, "r"),
                        obs_dict(1, 60001.0, 90.0 + float(p_idx), "g"),
                    ],
                )
            )
            sys_ids.append(gid)
            z_vals.append(float(group_z[gid]))
        df_p = make_nested_frame(rows, params={"lens.system_id": sys_ids, "lens.z_lens": z_vals})
        p_path = tmp_path / f"scale_part_{p_idx}.parquet"
        df_p.to_parquet(p_path)
        part_paths.append(p_path)

    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=10, max_order=2),
            _StubDetect(),
            _StubAssociate(),
        ],
        stamp_size=51,
    )
    mem_ref = emulate_products(
        {"glSNIa": ClassRound(tuple(npd.read_parquet(p) for p in part_paths))},
        survey,
        emulators={"lsst": emu},
        group_cols={"glSNIa": "lens.system_id"},
        rng=99,
        progress_bar=False,
    )["lsst"]
    assert len({decode_object_id(int(oid))[:2] for oid in mem_ref["object_id"].tolist()}) >= 4

    work_root = tmp_path / "scale_work"
    pq_got = emulate_products(
        {"glSNIa": part_paths},
        survey,
        emulators={"lsst": emu},
        group_cols={"glSNIa": "lens.system_id"},
        rng=99,
        work_dir=work_root,
        progress_bar=False,
    )["lsst"]
    assert_emulated_catalogs_equal(mem_ref, pq_got)
    assert work_root.is_dir() and list(work_root.iterdir()) == []


def test_emulate_products_lightcurvelynx_parquet_integration(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Real lightcurvelynx.simulate_lightcurves Parquet outputs (single + multi-batch) match ClassRound."""
    survey = make_survey_info("lsst", ra_center=180.0, dec_center=0.0, n_visits=3, noise_err=10.0)
    survey.obstable.survey_values["radius"] = 2.0

    # 1. Single-batch bare Path via ConstantSEDModel.
    sn_model = ConstantSEDModel(
        brightness=500.0, ra=180.0, dec=0.0, redshift=0.2, t0=60000.0, node_label="sn"
    )
    sn_path = simulate_lightcurves(
        sn_model,
        num_samples=4,
        survey_info=survey,
        batch_size=10,
        output_file_path=tmp_path / "sn_single.parquet",
        apply_saturation=False,
        progress_bar=False,
        rng=np.random.default_rng(101),
    )
    assert isinstance(sn_path, Path) and sn_path.is_file()

    # 2. Multi-batch list[Path] (including 1-row final batch!) via ResolvedStrongLensModel.
    src_model = ConstantSEDModel(
        brightness=600.0, ra=180.01, dec=0.0, redshift=0.5, t0=60000.0, node_label="src"
    )
    lens_model = ResolvedStrongLensModel(
        src_model,
        source_x=0.1,
        source_y=-0.05,
        image_x=np.array([0.6, -0.6]),
        image_y=np.array([0.2, -0.2]),
        macro_magnifications=np.array([3.0, 2.0]),
        time_delays=np.array([0.0, 1.5]),
        node_label="lens",
    )
    lens_paths = simulate_lightcurves(
        lens_model,
        num_samples=5,
        survey_info=survey,
        batch_size=2,  # 2 + 2 + 1 (1-row final batch!)
        output_file_path=tmp_path / "lensed.parquet",
        apply_saturation=False,
        progress_bar=False,
        rng=np.random.default_rng(202),
    )
    assert isinstance(lens_paths, list) and len(lens_paths) == 3

    emu = LSSTAlertEmulator(bands=("g", "r"), max_rows_per_region=10, max_order=2)
    mem_single = emulate_products(
        npd.read_parquet(sn_path), survey, emulators={"lsst": emu}, rng=7, progress_bar=False
    )["lsst"]
    pq_single = emulate_products(sn_path, survey, emulators={"lsst": emu}, rng=7, progress_bar=False)["lsst"]
    assert len(pq_single) >= 1
    assert_emulated_catalogs_equal(mem_single, pq_single)

    mem_multi = emulate_products(
        {
            "SNIa": npd.read_parquet(sn_path),
            "glSNIa": ClassRound(tuple(npd.read_parquet(p) for p in lens_paths)),
        },
        survey,
        emulators={"lsst": emu},
        group_cols={"glSNIa": "lens.system_id"},
        rng=7,
        progress_bar=False,
    )["lsst"]
    pq_multi = emulate_products(
        {"SNIa": sn_path, "glSNIa": lens_paths},
        survey,
        emulators={"lsst": emu},
        group_cols={"glSNIa": "lens.system_id"},
        rng=7,
        progress_bar=False,
    )["lsst"]
    assert len(pq_multi) >= 1
    assert_emulated_catalogs_equal(mem_multi, pq_multi)
