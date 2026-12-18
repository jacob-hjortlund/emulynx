"""Unit tests for emulynx.pipeline_emulator validation, compatibility, pickling, and run_scene."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.noise_models.base_noise_models import FluxNoiseModel
from lightcurvelynx.obstable.location_free_obstable import LocationFreeObsTable
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError, PipelineOrderError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler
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
    ProductSpec,
    Workspace,
)

# ---------------------------------------------------------------------------
# Module-level stub stages (stdlib-picklable) for overview, DRP, and rule tests
# ---------------------------------------------------------------------------


class _StubExtendedness(Stage):
    reads = ("detections",)
    writes = ("detections",)
    reads_columns = {"detections": ("ixx", "iyy", "ixx_psf", "iyy_psf")}
    columns = (ColumnSpec("extendedness", "detection", np.float64),)

    def run(self, work: Workspace) -> None:
        work["detections"] = work["detections"]


class _StubReliabilityVetting(BaseVettingStage):
    columns = (ColumnSpec("score", "detection", np.float64),)


class _StubObjectRecordUpdate(ObjectUpdateStage):
    columns = (
        ColumnSpec("obj_summary", "object", np.float64),
        ColumnSpec(
            "band_updates",
            "nested",
            subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
        ),
    )


class _StubStampMeasurement(MeasurementStage):
    def resolve_columns(self, *, stamp_size: int) -> tuple[ColumnSpec, ...]:
        arr_t = pa.list_(pa.float32(), stamp_size * stamp_size)
        return (
            ColumnSpec("science_stamp", "detection", arr_t),
            ColumnSpec("stamp_id", "detection", np.int64),
        )


class _StubStampForced(ForcedPhotometryStage):
    reads = ("forced_targets", "difference_image", "psf")

    def resolve_columns(self, *, stamp_size: int) -> tuple[ColumnSpec, ...]:
        arr_t = pa.list_(pa.float32(), stamp_size * stamp_size)
        return (
            ColumnSpec("science_stamp", "forced", arr_t),
            ColumnSpec("stamp_id", "forced", pd.Int64Dtype()),
        )


class _StubTemplatesWithCache(TemplatesStage):
    reads = ("components", "psf", "static_light", "history", "_tmpl_cache")
    writes = ("template", ProductSpec("_tmpl_cache", "scene"))

    def run(self, work: Workspace) -> None:
        cache = work["_tmpl_cache"]
        if cache is None:
            cache = {"count": 0}
        _ = work["static_light"]
        cache["count"] += 1
        work["_tmpl_cache"] = cache
        work["template"] = f"tmpl_{cache['count']}"


class _StubSceneAssociate(Stage):
    scope = "scene"
    reads = ("history",)
    writes = ("objects", "detection_links")
    provides_columns = {
        "objects": (
            "scene_id",
            "local_object_id",
            "ra",
            "dec",
            "ra_err",
            "dec_err",
            "n_detections",
            "first_mjd",
            "last_mjd",
        ),
        "detection_links": ("history_det_idx", "local_object_id"),
    }

    def run(self, work: Workspace) -> None:
        work["objects"] = None
        work["detection_links"] = None


class _RecordingNoiseModel(FluxNoiseModel):
    """Deterministic noise model recording input array shapes for 1D-array contract tests."""

    def __init__(self, base_err: float = 10.0) -> None:
        self.base_err = base_err
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def compute_flux_error(self, bandflux: Any, *, obs_table: Any = None, indices: Any = None, **kwargs: Any):
        _ = (obs_table, kwargs)
        bf = np.asarray(bandflux, dtype=np.float64)
        idx = np.asarray(indices, dtype=np.int64)
        assert bf.ndim == 1 and idx.ndim == 1 and bf.shape == idx.shape
        self.calls.append((bf.shape, idx.shape))
        return np.full_like(bf, self.base_err, dtype=np.float64)


def test_constructor_validation() -> None:
    """PipelineEmulator validates stamp_size and diff_noise_factor arguments strictly."""
    for bad_stamp in (0, -5, True, 11.5, "51"):
        with pytest.raises(ValueError):
            PipelineEmulator([SceneStage()], stamp_size=bad_stamp)  # type: ignore[arg-type]

    for bad_factor in (0.0, -1.0, float("nan"), float("inf"), True, {}, {"r": 0.0}, {"r": -0.5}):
        with pytest.raises(ValueError):
            PipelineEmulator([SceneStage()], stamp_size=51, diff_noise_factor=bad_factor)  # type: ignore[arg-type]

    emu = PipelineEmulator([SceneStage()], stamp_size=51, diff_noise_factor={"r": 1.2, "g": 1.1})
    assert emu.stamp_size == 51
    returned = emu.diff_noise_factor
    assert isinstance(returned, dict) and returned == {"r": 1.2, "g": 1.1}
    returned["r"] = 99.0
    assert emu.diff_noise_factor == {"r": 1.2, "g": 1.1}


def test_six_order_check_rules() -> None:
    """Every build-time order/column rule raises PipelineOrderError (a ValueError) naming culprit."""
    # Rule 1: empty, non-SceneStage first, duplicate SceneStage, non-Stage, invalid scope
    with pytest.raises(PipelineOrderError) as exc_info:
        PipelineEmulator([], stamp_size=51)
    assert isinstance(exc_info.value, ValueError)

    with pytest.raises(PipelineOrderError, match="SceneStage"):
        PipelineEmulator([CandidatesStage()], stamp_size=51)

    with pytest.raises(PipelineOrderError, match="SceneStage"):
        PipelineEmulator([SceneStage(), SceneStage()], stamp_size=51)

    with pytest.raises(PipelineOrderError, match="Stage"):
        PipelineEmulator([SceneStage(), "not_a_stage"], stamp_size=51)  # type: ignore[list-item]

    class _BadScope(Stage):
        scope = "bogus"  # type: ignore[assignment]

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_BadScope"):
        PipelineEmulator([SceneStage(), _BadScope()], stamp_size=51)

    # Rule 2: unwritten read, cross-block visit read, read-only write, unknown product, lifetime mismatch
    with pytest.raises(PipelineOrderError, match="DetectionStage.*candidates"):
        PipelineEmulator([SceneStage(), DetectionStage()], stamp_size=51)

    class _CrossBlockReader(Stage):
        reads = ("candidates",)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_CrossBlockReader.*candidates"):
        PipelineEmulator([SceneStage(), CandidatesStage(), PSFStage(), _CrossBlockReader()], stamp_size=51)

    class _WriteReadOnly(Stage):
        writes = ("history",)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_WriteReadOnly.*history"):
        PipelineEmulator([SceneStage(), _WriteReadOnly()], stamp_size=51)

    class _UnknownProductStr(Stage):
        writes = ("my_custom_prod",)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_UnknownProductStr.*ProductSpec"):
        PipelineEmulator([SceneStage(), _UnknownProductStr()], stamp_size=51)

    class _WrongStdLifetime(Stage):
        writes = (ProductSpec("detections", "scene"),)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="lifetime"):
        PipelineEmulator([SceneStage(), _WrongStdLifetime()], stamp_size=51)

    class _ColWithoutWrite(Stage):
        reads = ("detections",)
        columns = (ColumnSpec("extra", "detection", float),)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_ColWithoutWrite.*detections"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), _ColWithoutWrite()], stamp_size=51
        )

    # Rule 3: per-scene stage reading OR writing a visit-lifetime product
    class _SceneReadsVisit(Stage):
        scope = "scene"
        reads = ("detections",)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_SceneReadsVisit.*detections"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), _SceneReadsVisit()], stamp_size=51
        )

    class _SceneWritesVisit(Stage):
        scope = "scene"
        writes = ("detections",)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_SceneWritesVisit.*detections"):
        PipelineEmulator([SceneStage(), _SceneWritesVisit()], stamp_size=51)

    # Rule 4: duplicate (row_kind, name), nested vs object collision, conflicting detection vs forced dtype
    class _DupDetColA(Stage):
        reads = ("detections",)
        writes = ("detections",)
        columns = (ColumnSpec("my_metric", "detection", float),)

        def run(self, work: Workspace) -> None:
            _ = work

    class _DupDetColB(Stage):
        reads = ("detections",)
        writes = ("detections",)
        columns = (ColumnSpec("my_metric", "detection", float),)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="my_metric"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), _DupDetColA(), _DupDetColB()],
            stamp_size=51,
        )

    class _NestedCollidesObject(Stage):
        reads = ("objects",)
        writes = ("objects",)
        columns = (
            ColumnSpec("shared_top", "object", float),
            ColumnSpec("shared_top", "nested", subcolumns={"x": float}),
        )

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="shared_top"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), AssociationStage(), _NestedCollidesObject()],
            stamp_size=51,
        )

    class _ConflictingForcedCol(ForcedPhotometryStage):
        columns = (ColumnSpec("my_metric", "forced", str),)

    with pytest.raises(PipelineOrderError, match="my_metric"):
        PipelineEmulator(
            [
                SceneStage(),
                CandidatesStage(),
                DetectionStage(),
                _DupDetColA(),
                AssociationStage(),
                ForcedSelectionStage(),
                _ConflictingForcedCol(),
            ],
            stamp_size=51,
        )

    # Rule 5: on_demand writing framework product or product written by another stage
    class _OnDemandWritesPSF(Stage):
        scope = "scene"
        on_demand = True
        writes = ("psf",)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_OnDemandWritesPSF.*psf"):
        PipelineEmulator([SceneStage(), _OnDemandWritesPSF()], stamp_size=51)

    class _SecondTemplateWriter(TemplatesStage):
        on_demand = False

    with pytest.raises(PipelineOrderError, match="template"):
        PipelineEmulator([SceneStage(), TemplatesStage(), _SecondTemplateWriter()], stamp_size=51)

    # Rule 6: reads_columns not in reads, reads_columns on history, Extendedness before Measurement,
    # ObjectUpdate without Association, and self-satisfied reads_columns
    class _ReadsColsNotInReads(Stage):
        reads = ()
        reads_columns = {"detections": ("ra",)}

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_ReadsColsNotInReads.*detections"):
        PipelineEmulator([SceneStage(), _ReadsColsNotInReads()], stamp_size=51)

    class _ReadsColsHistory(Stage):
        reads = ("history",)
        reads_columns = {"history": ("ra",)}

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="history"):
        PipelineEmulator([SceneStage(), _ReadsColsHistory()], stamp_size=51)

    with pytest.raises(PipelineOrderError, match="_StubExtendedness.*ixx"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), _StubExtendedness()], stamp_size=51
        )

    with pytest.raises(PipelineOrderError, match="ObjectUpdateStage.*local_object_id"):
        PipelineEmulator(
            [SceneStage(), CandidatesStage(), DetectionStage(), ObjectUpdateStage()], stamp_size=51
        )

    class _SelfSatisfyReadsCols(Stage):
        reads = ("objects",)
        writes = ("objects",)
        reads_columns = {"objects": ("custom_obj_col",)}
        columns = (ColumnSpec("custom_obj_col", "object", float),)

        def run(self, work: Workspace) -> None:
            _ = work

    with pytest.raises(PipelineOrderError, match="_SelfSatisfyReadsCols.*custom_obj_col"):
        PipelineEmulator([SceneStage(), _SelfSatisfyReadsCols()], stamp_size=51)


def test_overview_pipelines_drp_blocks_and_pickle_roundtrip() -> None:
    """Both overview pipelines and a 3-block DRP pipeline validate, partition, and pickle cleanly."""
    # Overview 1: Tabular LSST-shaped pipeline
    tabular = PipelineEmulator(
        [
            SceneStage(),
            CandidatesStage(),
            DetectionStage(),
            MeasurementStage(),
            _StubExtendedness(),
            _StubReliabilityVetting(),
            AssociationStage(),
            _StubObjectRecordUpdate(),
            ForcedSelectionStage(),
            ForcedPhotometryStage(),
        ],
        stamp_size=51,
        diff_noise_factor={"g": 1.0, "r": 1.1},
    )
    assert len(tabular.blocks) == 1
    assert tabular.blocks[0].kind == "visit"
    assert any(c.name == "band_updates" and c.row_kind == "nested" for c in tabular.declared_columns)

    # Overview 2: Image LSST-shaped pipeline (shared stamp columns across detection & forced + on_demand)
    image = PipelineEmulator(
        [
            SceneStage(),
            PSFStage(),
            StaticLightStage(),
            CandidatesStage(),
            _StubTemplatesWithCache(),
            ScienceAndDifferenceStage(),
            DetectionStage(),
            _StubStampMeasurement(),
            _StubExtendedness(),
            _StubReliabilityVetting(),
            AssociationStage(),
            _StubObjectRecordUpdate(),
            ForcedSelectionStage(),
            _StubStampForced(),
        ],
        stamp_size=11,
    )
    assert [b.kind for b in image.blocks] == ["scene", "scene", "visit"]
    stamp_cols = [c for c in image.declared_columns if c.name == "science_stamp"]
    assert len(stamp_cols) == 2
    assert stamp_cols[0].dtype == pd.ArrowDtype(pa.list_(pa.float32(), 121))
    assert stamp_cols[1].dtype == pd.ArrowDtype(pa.list_(pa.float32(), 121))

    # Stdlib pickle round-trip (critical for ProcessPoolExecutor in PR 3/8/12)
    restored_tab = pickle.loads(pickle.dumps(tabular))
    restored_img = pickle.loads(pickle.dumps(image))
    assert restored_tab.stamp_size == 51
    assert restored_tab.diff_noise_factor == {"g": 1.0, "r": 1.1}
    assert restored_img.declared_columns == image.declared_columns

    # Multi-block DRP pipeline (Master Spec §6.12)
    drp = PipelineEmulator(
        [
            SceneStage(),
            CandidatesStage(),
            DetectionStage(),
            MeasurementStage(),
            _StubSceneAssociate(),
            ForcedSelectionStage(),
            ForcedPhotometryStage(),
        ],
        stamp_size=51,
    )
    assert [b.kind for b in drp.blocks] == ["visit", "scene", "visit"]


def test_check_compatibility_validations_and_context_forwarding(
    simple_survey_info: SurveyInfo,
    seeing_only_obstable: ObsTable,
) -> None:
    """check_compatibility validates pixel_scale, rotation, PSF cols, diff_noise_factor, and context."""
    received: list[tuple[str, Any]] = []

    class _TrackingScene(SceneStage):
        def check_compatibility(
            self,
            survey_info: SurveyInfo,
            *,
            stamp_size: int | None = None,
            output_path: Path | None = None,
            group_cols: Mapping[str, str] | None = None,
            class_labels: Sequence[str] | None = None,
        ) -> None:
            received.append(
                ("scene", (survey_info.survey_name, stamp_size, output_path, group_cols, class_labels))
            )

    class _TrackingStage(Stage):
        def check_compatibility(
            self,
            survey_info: SurveyInfo,
            *,
            stamp_size: int | None = None,
            output_path: Path | None = None,
            group_cols: Mapping[str, str] | None = None,
            class_labels: Sequence[str] | None = None,
        ) -> None:
            received.append(
                ("stage", (survey_info.survey_name, stamp_size, output_path, group_cols, class_labels))
            )

        def run(self, work: Workspace) -> None:
            _ = work

    emu = PipelineEmulator([_TrackingScene(), _TrackingStage()], stamp_size=51, diff_noise_factor=1.0)
    out_dir = Path("/tmp/dummy_out")
    emu.check_compatibility(
        simple_survey_info,
        output_path=out_dir,
        group_cols={"glSNIa": "lens.system_id"},
        class_labels=("SNIa", "glSNIa"),
    )
    assert received == [
        ("scene", ("test_survey", 51, out_dir, {"glSNIa": "lens.system_id"}, ("SNIa", "glSNIa"))),
        ("stage", ("test_survey", 51, out_dir, {"glSNIa": "lens.system_id"}, ("SNIa", "glSNIa"))),
    ]

    # Missing pixel_scale raises CompatibilityError (also ValueError)
    info_no_pix = SurveyInfo(
        seeing_only_obstable, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    with pytest.raises(CompatibilityError, match="pixel_scale") as exc_pix:
        emu.check_compatibility(info_no_pix)
    assert isinstance(exc_pix.value, ValueError)

    # Non-finite rotation raises CompatibilityError
    bad_rot_obs = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "rotation": [np.nan]}),
        pixel_scale=0.2,
        survey_name="none",
    )
    info_bad_rot = SurveyInfo(
        bad_rot_obs, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    with pytest.raises(CompatibilityError, match="rotation"):
        emu.check_compatibility(info_bad_rot)

    # Present but invalid PSF metadata raises upfront CompatibilityError
    bad_psf_obs = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [-0.5]}),
        pixel_scale=0.2,
        survey_name="none",
    )
    info_bad_psf = SurveyInfo(
        bad_psf_obs, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    with pytest.raises(CompatibilityError, match="seeing"):
        emu.check_compatibility(info_bad_psf)

    # Missing PSF columns altogether AND 0-visit empty ObsTable both pass (Review Focus #5)
    no_psf_obs = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        survey_name="none",
    )
    info_no_psf = SurveyInfo(no_psf_obs, passbands=None, noise_model=None, survey_name="none", validate=False)
    emu.check_compatibility(info_no_psf)

    empty_obs = ObsTable(
        pd.DataFrame(
            {
                "ra": pd.Series([], dtype=np.float64),
                "dec": pd.Series([], dtype=np.float64),
                "time": pd.Series([], dtype=np.float64),
                "filter": pd.Series([], dtype=str),
            }
        ),
        pixel_scale=0.2,
        survey_name="none",
    )
    info_empty = SurveyInfo(empty_obs, passbands=None, noise_model=None, survey_name="none", validate=False)
    emu.check_compatibility(info_empty)

    # Per-band diff_noise_factor missing a survey band raises CompatibilityError
    emu_band = PipelineEmulator([SceneStage()], stamp_size=51, diff_noise_factor={"r": 1.0})
    with pytest.raises(CompatibilityError, match="diff_noise_factor"):
        emu_band.check_compatibility(simple_survey_info)


def test_run_scene_visit_order_sigma_f_nested_on_demand_and_payload_filtering(
    simple_obstable: ObsTable,
    no_noise_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """run_scene enforces (mjd, obs_idx) order, sigma_f scaling, nested on_demand, and payload filtering."""
    rec_noise = _RecordingNoiseModel(base_err=10.0)
    survey_info = SurveyInfo(
        simple_obstable,
        passbands=no_noise_survey_info.passbands,
        noise_model=rec_noise,
        survey_name="test_survey",
        validate=False,
    )

    visit_order: list[tuple[int, float]] = []
    sigma_f_outputs: list[tuple[str, float]] = []
    static_visit_seen: list[Any] = []
    tmpl_cache_seen: list[int] = []
    tmpl_calls = 0

    class _StaticProbe(StaticLightStage):
        def run(self, work: Workspace) -> None:
            static_visit_seen.append(work.visit)
            work["static_light"] = "static_ok"

    class _TmplProbe(TemplatesStage):
        reads = ("static_light", "_tcache")
        writes = ("template", ProductSpec("_tcache", "scene"))

        def run(self, work: Workspace) -> None:
            nonlocal tmpl_calls
            tmpl_calls += 1
            cache = work["_tcache"]
            if cache is None:
                cache = []
            assert work["static_light"] == "static_ok"
            assert work.visit is not None
            cache.append(work.visit.obs_idx)
            work["_tcache"] = cache
            tmpl_cache_seen[:] = list(cache)
            work["template"] = f"t_{work.visit.obs_idx}"

    class _SciProbe(ScienceAndDifferenceStage):
        def run(self, work: Workspace) -> None:
            tmpl = work["template"]
            work["science_image"] = f"sci_{tmpl}"
            work["warped_template"] = f"warp_{tmpl}"
            work["difference_image"] = f"diff_{tmpl}"

    class _DetectProbe(DetectionStage):
        reads = ("components", "candidates", "difference_image")

        def run(self, work: Workspace) -> None:
            assert work.visit is not None
            visit_order.append((work.visit.obs_idx, work.visit.mjd))
            assert work.visit.sigma_f is not None
            scalar_err = work.visit.sigma_f(50.0)
            assert scalar_err.ndim == 0
            vec_err = work.visit.sigma_f(np.array([10.0, 20.0]))
            assert vec_err.shape == (2,)
            sigma_f_outputs.append((work.visit.filter, float(scalar_err)))

            # Only request difference_image on visits with obs_idx != 2 (lazy skip test)
            if work.visit.obs_idx != 2:
                assert work["difference_image"] == f"diff_t_{work.visit.obs_idx}"
                work.defer_payload(
                    "stamps",
                    DetectionRowRef(obs_idx=work.visit.obs_idx, column="_k", value="keep"),
                    f"keep_{work.visit.obs_idx}",
                )
                work.defer_payload(
                    "stamps",
                    DetectionRowRef(obs_idx=work.visit.obs_idx, column="_k", value="drop"),
                    f"drop_{work.visit.obs_idx}",
                )
                work["detections"] = pd.DataFrame(
                    {
                        "scene_id": [0, 0],
                        "obs_idx": [work.visit.obs_idx, work.visit.obs_idx],
                        "ra": [180.0, 180.001],
                        "dec": [0.0, 0.0],
                        "snr": [12.0, 3.0],
                        "_k": ["keep", "drop"],
                    }
                )
            else:
                work["detections"] = pd.DataFrame(
                    {"scene_id": pd.Series([], dtype=np.int64), "obs_idx": pd.Series([], dtype=np.int64)}
                )

    class _DropLowSNR(BaseVettingStage):
        def run(self, work: Workspace) -> None:
            df = work["detections"]
            if len(df) > 0:
                work["detections"] = df.loc[df["snr"] >= 5.0]

    emu = PipelineEmulator(
        [
            SceneStage(),
            _StaticProbe(),
            CandidatesStage(),
            _TmplProbe(),
            _SciProbe(),
            _DetectProbe(),
            _DropLowSNR(),
            AssociationStage(),
            ObjectUpdateStage(),
        ],
        stamp_size=51,
        diff_noise_factor={"r": 1.5, "g": 2.0, "i": 1.0, "z": 1.0},
    )

    # Observations intentionally unsorted in input frame; obs_idx 2 has visit skipped for image read
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60002.0, "filter": "i", "flux_perfect": 50.0, "survey_idx": 0, "obs_idx": 2},
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 80.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    sampler = KeyedSampler(seed=99, survey_name="test_survey", obstable=simple_obstable)

    res = emu.run_scene(
        ct,
        scene_id=0,
        region=(0, 0),
        survey_info=survey_info,
        sampler=sampler,
    )

    # Strict chronological (mjd, obs_idx) order
    assert visit_order == [(0, 60000.0), (1, 60001.0), (2, 60002.0)]
    # sigma_f scaled by per-band diff_noise_factor and always passed 1D arrays
    assert sigma_f_outputs == [("r", 15.0), ("g", 20.0), ("i", 10.0)]
    assert all(len(shape) == 1 for shape, _ in rec_noise.calls)
    # StaticLight ran ONCE with work.visit is None; Templates ran TWICE (skipped visit 2) and persisted cache
    assert static_visit_seen == [None]
    assert tmpl_calls == 2
    assert tmpl_cache_seen == [0, 1]
    # Vetting dropped "_k == 'drop'", so only 2 "keep" payloads survived!
    assert [p.payload for p in res.deferred_payloads] == ["keep_0", "keep_1"]
    assert [p.resolved_history_det_idx for p in res.deferred_payloads] == [0, 1]
    # History snapshotted obj_ra / obj_dec
    hist_det = res.history.detections
    assert len(hist_det) == 2
    assert np.all(np.isfinite(hist_det["obj_ra"].to_numpy(dtype=np.float64)))

    # Pure-image / no-noise SurveyInfo exposes work.visit.sigma_f is None
    seen_sigma_f: list[Any] = []

    class _CheckNoNoise(Stage):
        def run(self, work: Workspace) -> None:
            assert work.visit is not None
            seen_sigma_f.append(work.visit.sigma_f)

    emu_nn = PipelineEmulator([SceneStage(), _CheckNoNoise()], stamp_size=51)
    emu_nn.run_scene(
        ct,
        scene_id=0,
        region=(0, 0),
        survey_info=no_noise_survey_info,
        sampler=KeyedSampler(seed=1, survey_name="no_noise", obstable=simple_obstable),
    )
    assert seen_sigma_f == [None, None, None]

    # Out-of-bounds obs_idx raises ValueError
    bad_nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 99}
                ],
            }
        ]
    )
    bad_ct = build_component_table({"SNIa": bad_nf}, survey_idx=0)
    with pytest.raises(ValueError, match="obs_idx"):
        emu_nn.run_scene(
            bad_ct,
            scene_id=0,
            region=(0, 0),
            survey_info=no_noise_survey_info,
            sampler=KeyedSampler(seed=1, survey_name="no_noise", obstable=simple_obstable),
        )


def test_review_regressions_provides_params_empty_dict_pixel_scale_and_pointing() -> None:
    """Validate provides_columns <= writes, params shape, empty dict pixel_scale, and pointing presence."""

    # 1. provides_columns referencing a product not in writes raises PipelineOrderError
    class _BogusProvider(Stage):
        writes = ()
        provides_columns = {"detections": ("foo",)}

    with pytest.raises(PipelineOrderError, match="provides_columns"):
        PipelineEmulator([SceneStage(), _BogusProvider()], stamp_size=51)

    # 2. Bare-string params / group_invariant_params rejected at build time
    class _BareStrParams(Stage):
        params = {"SNIa": "sn.amp"}  # type: ignore[dict-item]

    with pytest.raises(PipelineOrderError, match="params"):
        PipelineEmulator([SceneStage(), _BareStrParams()], stamp_size=51)

    class _BareStrInvParams(Stage):
        group_invariant_params = {"glSNIa": "lens.z"}  # type: ignore[dict-item]

    with pytest.raises(PipelineOrderError, match="group_invariant_params"):
        PipelineEmulator([SceneStage(), _BareStrInvParams()], stamp_size=51)

    # 3. 0-visit ObsTable with per-band dict pixel_scale passes check_compatibility cleanly
    emu = PipelineEmulator([SceneStage()], stamp_size=51)
    empty_df = pd.DataFrame(
        {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=object),
        }
    )
    obs_dict_ps = ObsTable(empty_df, pixel_scale={"r": 0.2, "g": 0.2}, survey_name="none")
    info_dict_ps = SurveyInfo(
        obs_dict_ps, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    emu.check_compatibility(info_dict_ps)

    # 4. Non-numeric pixel_scale raises CompatibilityError (not raw ValueError)
    obs_str_ps = ObsTable(
        pd.DataFrame(
            {"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "pixel_scale": ["bad"]}
        ),
        survey_name="none",
    )
    info_str_ps = SurveyInfo(obs_str_ps, passbands=None, noise_model=None, survey_name="none", validate=False)
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        emu.check_compatibility(info_str_ps)

    # 5. LocationFreeObsTable missing ra/dec pointing raises CompatibilityError upfront
    obs_no_pointing = LocationFreeObsTable(
        pd.DataFrame({"time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        survey_name="none",
    )
    info_no_pt = SurveyInfo(
        obs_no_pointing, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    with pytest.raises(CompatibilityError, match="ra"):
        emu.check_compatibility(info_no_pt)

    # 6. _extract_scene_visits deduplicates multi-component visits, tie-breaks equal MJD by obs_idx,
    # and rejects inconsistent (mjd, filter) across components for the same obs_idx.
    from emulynx.components import ComponentTable

    ct_tie = ComponentTable(
        survey_idx=0,
        components=pd.DataFrame({"truth_id": [0, 1], "ra": [10.0, 10.0], "dec": [0.0, 0.0]}),
        observations=pd.DataFrame(
            {
                "truth_id": [0, 1, 0],
                "obs_idx": [2, 2, 1],
                "mjd": [60000.0, 60000.0, 60000.0],
                "filter": ["r", "r", "g"],
                "flux_perfect": [10.0, 20.0, 15.0],
                "ra": [10.0, 10.0, 10.0],
                "dec": [0.0, 0.0, 0.0],
            }
        ),
        params={},
    )
    assert PipelineEmulator._extract_scene_visits(ct_tie, n_obs=5) == [
        (1, 60000.0, "g"),
        (2, 60000.0, "r"),
    ]
    ct_bad = ComponentTable(
        survey_idx=0,
        components=ct_tie.components,
        observations=ct_tie.observations.assign(filter=["r", "g", "g"]),
        params={},
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        PipelineEmulator._extract_scene_visits(ct_bad, n_obs=5)
