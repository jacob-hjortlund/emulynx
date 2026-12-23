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

from emulynx.components import ComponentTable, build_component_table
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
    STANDARD_CORE_COLUMNS,
    ColumnSpec,
    DetectionRowRef,
    ProductSpec,
    Workspace,
)

# ---------------------------------------------------------------------------
# Module-level stub stages (stdlib-picklable) for overview, DRP, and rule tests
# ---------------------------------------------------------------------------


def _stage(name: str, base: type[Stage] = Stage, **attrs: Any) -> Stage:
    """Create a lightweight ``Stage`` instance with custom class attributes for rule tests."""
    attrs.setdefault("run", lambda self, work: None)
    return type(name, (base,), attrs)()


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
        cache = work["_tmpl_cache"] or {"count": 0}
        _ = work["static_light"]
        cache["count"] += 1
        work["_tmpl_cache"] = cache
        work["template"] = f"tmpl_{cache['count']}"


class _StubDetectTriggerOnDemand(DetectionStage):
    reads = ("components", "candidates", "difference_image")

    def run(self, work: Workspace) -> None:
        _ = work["difference_image"]
        super().run(work)


class _StubSceneAssociate(Stage):
    scope = "scene"
    reads = ("history",)
    writes = ("objects", "detection_links")
    provides_columns = {
        "objects": STANDARD_CORE_COLUMNS["objects"],
        "detection_links": STANDARD_CORE_COLUMNS["detection_links"],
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
    with pytest.raises(PipelineOrderError) as exc_info:
        PipelineEmulator([], stamp_size=51)
    assert isinstance(exc_info.value, ValueError)

    dup_col_a = _stage(
        "_DupDetColA",
        reads=("detections",),
        writes=("detections",),
        columns=(ColumnSpec("my_metric", "detection", float),),
    )

    cases: list[tuple[list[Any], str]] = [
        # Rule 1
        ([CandidatesStage()], "SceneStage"),
        ([SceneStage(), SceneStage()], "SceneStage"),
        ([SceneStage(), "not_a_stage"], "Stage"),
        ([SceneStage(), _stage("_BadScope", scope="bogus")], "_BadScope"),
        # Rule 2 & params / provides_columns
        ([SceneStage(), DetectionStage()], "DetectionStage.*candidates"),
        (
            [SceneStage(), CandidatesStage(), PSFStage(), _stage("_CrossBlockReader", reads=("candidates",))],
            "_CrossBlockReader.*candidates",
        ),
        ([SceneStage(), _stage("_WriteReadOnly", writes=("history",))], "_WriteReadOnly.*history"),
        (
            [SceneStage(), _stage("_UnknownProductStr", writes=("my_custom_prod",))],
            "_UnknownProductStr.*ProductSpec",
        ),
        (
            [SceneStage(), _stage("_WrongStdLifetime", writes=(ProductSpec("detections", "scene"),))],
            "lifetime",
        ),
        (
            [
                SceneStage(),
                CandidatesStage(),
                DetectionStage(),
                _stage(
                    "_ColWithoutWrite",
                    reads=("detections",),
                    columns=(ColumnSpec("extra", "detection", float),),
                ),
            ],
            "_ColWithoutWrite.*detections",
        ),
        (
            [SceneStage(), _stage("_BogusProvider", provides_columns={"detections": ("foo",)})],
            "provides_columns",
        ),
        ([SceneStage(), _stage("_BareStrParams", params={"SNIa": "sn.amp"})], "params"),
        (
            [SceneStage(), _stage("_BareStrInvParams", group_invariant_params={"glSNIa": "lens.z"})],
            "group_invariant_params",
        ),
        # Rule 3
        (
            [
                SceneStage(),
                CandidatesStage(),
                DetectionStage(),
                _stage("_SceneReadsVisit", scope="scene", reads=("detections",)),
            ],
            "_SceneReadsVisit.*detections",
        ),
        (
            [SceneStage(), _stage("_SceneWritesVisit", scope="scene", writes=("detections",))],
            "_SceneWritesVisit.*detections",
        ),
        # Rule 4
        (
            [
                SceneStage(),
                CandidatesStage(),
                DetectionStage(),
                dup_col_a,
                _stage(
                    "_DupDetColB",
                    reads=("detections",),
                    writes=("detections",),
                    columns=(ColumnSpec("my_metric", "detection", float),),
                ),
            ],
            "my_metric",
        ),
        (
            [
                SceneStage(),
                CandidatesStage(),
                DetectionStage(),
                AssociationStage(),
                _stage(
                    "_NestedCollidesObject",
                    reads=("objects",),
                    writes=("objects",),
                    columns=(
                        ColumnSpec("shared_top", "object", float),
                        ColumnSpec("shared_top", "nested", subcolumns={"x": float}),
                    ),
                ),
            ],
            "shared_top",
        ),
        (
            [
                SceneStage(),
                CandidatesStage(),
                DetectionStage(),
                dup_col_a,
                AssociationStage(),
                ForcedSelectionStage(),
                _stage(
                    "_ConflictingForcedCol",
                    base=ForcedPhotometryStage,
                    columns=(ColumnSpec("my_metric", "forced", str),),
                ),
            ],
            "my_metric",
        ),
        # Rule 5
        (
            [SceneStage(), _stage("_OnDemandWritesPSF", scope="scene", on_demand=True, writes=("psf",))],
            "_OnDemandWritesPSF.*psf",
        ),
        (
            [
                SceneStage(),
                TemplatesStage(),
                _stage("_SecondTemplateWriter", base=TemplatesStage, on_demand=False),
            ],
            "template",
        ),
        # Rule 6
        (
            [SceneStage(), _stage("_ReadsColsNotInReads", reads_columns={"detections": ("ra",)})],
            "_ReadsColsNotInReads.*detections",
        ),
        (
            [
                SceneStage(),
                _stage("_ReadsColsHistory", reads=("history",), reads_columns={"history": ("ra",)}),
            ],
            "history",
        ),
        ([SceneStage(), CandidatesStage(), DetectionStage(), _StubExtendedness()], "_StubExtendedness.*ixx"),
        (
            [SceneStage(), CandidatesStage(), DetectionStage(), ObjectUpdateStage()],
            "ObjectUpdateStage.*local_object_id",
        ),
        (
            [
                SceneStage(),
                _stage(
                    "_SelfSatisfyReadsCols",
                    reads=("objects",),
                    writes=("objects",),
                    reads_columns={"objects": ("custom_obj_col",)},
                    columns=(ColumnSpec("custom_obj_col", "object", float),),
                ),
            ],
            "_SelfSatisfyReadsCols.*custom_obj_col",
        ),
    ]
    for stages, pattern in cases:
        with pytest.raises(PipelineOrderError, match=pattern):
            PipelineEmulator(stages, stamp_size=51)


def test_overview_pipelines_drp_blocks_and_pickle_roundtrip(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Both overview pipelines and a 3-block DRP pipeline validate, partition, and pickle cleanly."""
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
    assert len(tabular.blocks) == 1 and tabular.blocks[0].kind == "visit"
    assert any(c.name == "band_updates" and c.row_kind == "nested" for c in tabular.declared_columns)

    image = PipelineEmulator(
        [
            SceneStage(),
            PSFStage(),
            StaticLightStage(),
            CandidatesStage(),
            _StubTemplatesWithCache(),
            ScienceAndDifferenceStage(),
            _StubDetectTriggerOnDemand(),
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
    assert len(stamp_cols) == 2 and all(
        c.dtype == pd.ArrowDtype(pa.list_(pa.float32(), 121)) for c in stamp_cols
    )

    restored_tab = pickle.loads(pickle.dumps(tabular))
    restored_img = pickle.loads(pickle.dumps(image))
    assert restored_tab.stamp_size == 51 and restored_tab.diff_noise_factor == {"g": 1.0, "r": 1.1}
    assert restored_img.declared_columns == image.declared_columns

    # Execute unpickled image pipeline through its on_demand chain to verify slim _StageMeta
    nf_p = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    ct_p = build_component_table({"SNIa": nf_p}, survey_idx=0)
    res_p = restored_img.run_scene(
        ct_p,
        scene_id=0,
        region=(0, 0),
        survey_info=simple_survey_info,
        sampler=KeyedSampler(seed=5, survey_name="test_survey", obstable=simple_survey_info.obstable),
    )
    assert res_p.scene_id == 0 and len(res_p.history.detections) == 0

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
    """check_compatibility validates pixel_scale, pointing, rotation, PSF, diff_noise_factor, and context."""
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

    def _info(obs: ObsTable) -> SurveyInfo:
        return SurveyInfo(obs, passbands=None, noise_model=None, survey_name="none", validate=False)

    for bad_obs, match in (
        (seeing_only_obstable, "pixel_scale"),
        (
            ObsTable(
                pd.DataFrame(
                    {"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "pixel_scale": ["bad"]}
                ),
                survey_name="none",
            ),
            "pixel_scale",
        ),
        (
            ObsTable(
                pd.DataFrame(
                    {"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "rotation": [np.nan]}
                ),
                pixel_scale=0.2,
                survey_name="none",
            ),
            "rotation",
        ),
        (
            ObsTable(
                pd.DataFrame(
                    {"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [-0.5]}
                ),
                pixel_scale=0.2,
                survey_name="none",
            ),
            "seeing",
        ),
        (
            LocationFreeObsTable(
                pd.DataFrame({"time": [60000.0], "filter": ["r"]}), pixel_scale=0.2, survey_name="none"
            ),
            "ra",
        ),
    ):
        with pytest.raises(CompatibilityError, match=match) as exc_info:
            emu.check_compatibility(_info(bad_obs))
        assert isinstance(exc_info.value, ValueError)

    # Missing PSF cols & 0-visit ObsTable (scalar or dict pixel_scale) pass cleanly
    emu.check_compatibility(
        _info(
            ObsTable(
                pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]}),
                pixel_scale=0.2,
                survey_name="none",
            )
        )
    )
    empty_df = pd.DataFrame(
        {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=object),
        }
    )
    emu.check_compatibility(_info(ObsTable(empty_df, pixel_scale=0.2, survey_name="none")))
    emu.check_compatibility(_info(ObsTable(empty_df, pixel_scale={"r": 0.2, "g": 0.2}, survey_name="none")))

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
            cache = work["_tcache"] or []
            assert work["static_light"] == "static_ok" and work.visit is not None
            cache.append(work.visit.obs_idx)
            work["_tcache"] = cache
            tmpl_cache_seen[:] = list(cache)
            work["template"] = f"t_{work.visit.obs_idx}"

    class _SciProbe(ScienceAndDifferenceStage):
        def run(self, work: Workspace) -> None:
            tmpl = work["template"]
            work["science_image"] = f"sci_{tmpl}"
            work["warped_template"] = f"warp_{tmpl}"
            work["matched_template"] = f"matched_{tmpl}"
            work["difference_image"] = f"diff_{tmpl}"

    class _DetectProbe(DetectionStage):
        reads = ("components", "candidates", "difference_image")

        def run(self, work: Workspace) -> None:
            assert work.visit is not None and work.visit.sigma_f is not None
            visit_order.append((work.visit.obs_idx, work.visit.mjd))
            scalar_err = work.visit.sigma_f(50.0)
            assert scalar_err.ndim == 0 and work.visit.sigma_f(np.array([10.0, 20.0])).shape == (2,)
            assert work.visit.sigma_f(np.array([[10.0, 20.0]])).shape == (1, 2)
            assert work.visit.sigma_f(np.empty(0, dtype=np.float64)).shape == (0,)
            assert work.visit.sigma_f(np.empty((0, 2), dtype=np.float64)).shape == (0, 2)
            sigma_f_outputs.append((work.visit.filter, float(scalar_err)))

            if work.visit.obs_idx != 2:
                assert work["difference_image"] == f"diff_t_{work.visit.obs_idx}"
                work.defer_payload(
                    "stamps", DetectionRowRef(work.visit.obs_idx, "_k", "keep"), f"keep_{work.visit.obs_idx}"
                )
                work.defer_payload(
                    "stamps", DetectionRowRef(work.visit.obs_idx, "_k", "drop"), f"drop_{work.visit.obs_idx}"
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

    res = emu.run_scene(ct, scene_id=0, region=(0, 0), survey_info=survey_info, sampler=sampler)
    assert visit_order == [(0, 60000.0), (1, 60001.0), (2, 60002.0)]
    assert sigma_f_outputs == [("r", 15.0), ("g", 20.0), ("i", 10.0)]
    assert all(len(shape) == 1 for shape, _ in rec_noise.calls)
    assert static_visit_seen == [None] and tmpl_calls == 2 and tmpl_cache_seen == [0, 1]
    assert [p.payload for p in res.deferred_payloads] == ["keep_0", "keep_1"]
    assert [p.resolved_history_det_idx for p in res.deferred_payloads] == [0, 1]
    hist_det = res.history.detections
    assert len(hist_det) == 2 and np.all(np.isfinite(hist_det["obj_ra"].to_numpy(dtype=np.float64)))

    # Pure-image / no-noise SurveyInfo exposes sigma_f is None; tie-breaking & inconsistency via run_scene
    seen_visits: list[tuple[int, float, str, Any]] = []
    rec_stage = _stage(
        "_RecVisit",
        run=lambda self, w: seen_visits.append(
            (w.visit.obs_idx, w.visit.mjd, w.visit.filter, w.visit.sigma_f)
        ),
    )
    emu_nn = PipelineEmulator([SceneStage(), rec_stage], stamp_size=51)
    nn_sampler = KeyedSampler(seed=1, survey_name="no_noise", obstable=simple_obstable)

    emu_nn.run_scene(ct, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler)
    assert [v[3] for v in seen_visits] == [None, None, None]

    # Equal-MJD visits deduplicate across components and tie-break by ascending obs_idx
    seen_visits.clear()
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
    emu_nn.run_scene(ct_tie, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler)
    assert [(v[0], v[1], v[2]) for v in seen_visits] == [(1, 60000.0, "g"), (2, 60000.0, "r")]

    # Inconsistent (mjd, filter) across components and out-of-bounds obs_idx raise ValueError
    ct_bad_meta = ComponentTable(
        survey_idx=0,
        components=ct_tie.components,
        observations=ct_tie.observations.assign(filter=["r", "g", "g"]),
        params={},
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        emu_nn.run_scene(
            ct_bad_meta, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler
        )

    bad_ct = build_component_table(
        {
            "SNIa": make_nested_frame(
                [
                    {
                        "id": 0,
                        "ra": 180.0,
                        "dec": 0.0,
                        "lightcurve": [
                            {
                                "mjd": 60000.0,
                                "filter": "r",
                                "flux_perfect": 100.0,
                                "survey_idx": 0,
                                "obs_idx": 99,
                            }
                        ],
                    }
                ]
            )
        },
        survey_idx=0,
    )
    with pytest.raises(ValueError, match="obs_idx"):
        emu_nn.run_scene(
            bad_ct, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler
        )

    # Strictly-increasing obs_idx with unsorted MJD still sorts by (mjd, obs_idx); NaN MJD raises
    ct_unsorted_mjd = ComponentTable(
        survey_idx=0,
        components=pd.DataFrame({"truth_id": [0], "ra": [10.0], "dec": [0.0]}),
        observations=pd.DataFrame(
            {
                "truth_id": [0, 0, 0],
                "obs_idx": [0, 1, 2],
                "mjd": [60002.0, 60000.0, 60000.0],
                "filter": ["i", "r", "g"],
                "flux_perfect": [10.0, 20.0, 30.0],
                "ra": [10.0, 10.0, 10.0],
                "dec": [0.0, 0.0, 0.0],
            }
        ),
        params={},
    )
    seen_visits.clear()
    emu_nn.run_scene(
        ct_unsorted_mjd, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler
    )
    assert [(v[0], v[1], v[2]) for v in seen_visits] == [
        (1, 60000.0, "r"),
        (2, 60000.0, "g"),
        (0, 60002.0, "i"),
    ]
    ct_nan_mjd = ComponentTable(
        survey_idx=0,
        components=ct_unsorted_mjd.components,
        observations=ct_unsorted_mjd.observations.assign(mjd=[60000.0, float("nan"), 60002.0]),
        params={},
    )
    with pytest.raises(ValueError, match="mjd"):
        emu_nn.run_scene(
            ct_nan_mjd, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler
        )

    # Order-independent validation: unsorted/duplicate inf MJD and bool/fractional obs_idx always raise
    for bad_obs_df, pattern in (
        (
            pd.DataFrame(
                {
                    "truth_id": [0, 0],
                    "obs_idx": [1, 0],
                    "mjd": [float("inf"), 60000.0],
                    "filter": ["r", "g"],
                    "flux_perfect": [10.0, 20.0],
                    "ra": [10.0, 10.0],
                    "dec": [0.0, 0.0],
                }
            ),
            "mjd",
        ),
        (
            pd.DataFrame(
                {
                    "truth_id": [0, 1],
                    "obs_idx": [0, 0],
                    "mjd": [float("inf"), float("inf")],
                    "filter": ["r", "r"],
                    "flux_perfect": [10.0, 20.0],
                    "ra": [10.0, 10.0],
                    "dec": [0.0, 0.0],
                }
            ),
            "mjd",
        ),
        (
            pd.DataFrame(
                {
                    "truth_id": [0],
                    "obs_idx": [True],
                    "mjd": [60000.0],
                    "filter": ["r"],
                    "flux_perfect": [10.0],
                    "ra": [10.0],
                    "dec": [0.0],
                }
            ),
            "obs_idx",
        ),
        (
            pd.DataFrame(
                {
                    "truth_id": [0],
                    "obs_idx": [1.5],
                    "mjd": [60000.0],
                    "filter": ["r"],
                    "flux_perfect": [10.0],
                    "ra": [10.0],
                    "dec": [0.0],
                }
            ),
            "obs_idx",
        ),
    ):
        ct_bad = ComponentTable(
            survey_idx=0,
            components=pd.DataFrame({"truth_id": [0, 1], "ra": [10.0, 10.0], "dec": [0.0, 0.0]}),
            observations=bad_obs_df,
            params={},
        )
        with pytest.raises(ValueError, match=pattern):
            emu_nn.run_scene(
                ct_bad, scene_id=0, region=(0, 0), survey_info=no_noise_survey_info, sampler=nn_sampler
            )


def test_pipeline_cross_stage_interaction_radius_check(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """PipelineEmulator.check_compatibility sums stage required_interaction_radius and checks SceneStage."""
    from emulynx.scenes import FriendsOfFriendsScenes
    from emulynx.tabular import GaussianCandidates, GaussianDetection

    # seeing=[0.8, 1.5] -> max psf_sigma ~ 0.637" -> 2 * 2.4 * 0.637 ~ 3.058"; stamp_size=2 -> 0.283"
    info = make_survey_info("cross_check", n_visits=2, pixel_scale=0.2, seeing=[0.8, 1.5])

    class _RadiusStage(Stage):
        def __init__(self, radius_value: Any) -> None:
            self._radius_value = radius_value

        def required_interaction_radius(
            self, survey_info: SurveyInfo, *, stamp_size: int | None = None
        ) -> float:
            _ = (survey_info, stamp_size)
            return self._radius_value  # type: ignore[no-any-return]

        def run(self, work: Workspace) -> None:
            _ = work

    # (a) deblend=False + custom 1.0" stage needs ~4.06" > 3.0" -> fails naming both stages & worst obs_idx=1.
    emu_fail = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=3.0),
            GaussianCandidates(),
            GaussianDetection(deblend=False),
            _RadiusStage(1.0),
        ],
        stamp_size=2,
    )
    with pytest.raises(CompatibilityError) as exc_info:
        emu_fail.check_compatibility(info)
    msg = str(exc_info.value)
    assert "GaussianDetection (stage 2)" in msg
    assert "_RadiusStage (stage 3)" in msg
    assert "obs_idx=1" in msg

    # Sufficient interaction_radius passes cleanly.
    emu_pass = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=4.5),
            GaussianCandidates(),
            GaussianDetection(deblend=False),
            _RadiusStage(1.0),
        ],
        stamp_size=2,
    )
    emu_pass.check_compatibility(info)

    # (b) deblend=True lowers requirement to 1.0" <= 3.0" and passes.
    emu_deblend = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=3.0),
            GaussianCandidates(),
            GaussianDetection(deblend=True),
            _RadiusStage(1.0),
        ],
        stamp_size=2,
    )
    emu_deblend.check_compatibility(info)

    # (c) Singleton SceneStage passes regardless of required radius.
    emu_singleton = PipelineEmulator(
        [SceneStage(), GaussianCandidates(), GaussianDetection(deblend=False), _RadiusStage(50.0)],
        stamp_size=2,
    )
    emu_singleton.check_compatibility(info)

    # (d) Invalid required_interaction_radius return values raise CompatibilityError.
    for bad_r in (-0.5, float("nan"), float("inf"), True):
        emu_bad = PipelineEmulator(
            [FriendsOfFriendsScenes(interaction_radius=10.0), _RadiusStage(bad_r)],
            stamp_size=2,
        )
        with pytest.raises(CompatibilityError, match="required_interaction_radius"):
            emu_bad.check_compatibility(info)


class _CutoutSizeStage(Stage):
    def __init__(self, cutout_size: Any, radius: float = 0.0) -> None:
        self._cutout_size = cutout_size
        self._radius = radius

    def required_image_cutout_size(self, *, stamp_size: int) -> int:
        _ = stamp_size
        return self._cutout_size  # type: ignore[no-any-return]

    def required_interaction_radius(self, survey_info: SurveyInfo, *, stamp_size: int | None = None) -> float:
        _ = (survey_info, stamp_size)
        return self._radius

    def run(self, work: Workspace) -> None:
        _ = work


def test_pipeline_image_cutout_size_propagation_and_validation(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """PipelineEmulator computes max image_cutout_size, rejects invalid values, and passes it to Workspace."""
    from emulynx.scenes import FriendsOfFriendsScenes

    fof = FriendsOfFriendsScenes(interaction_radius=15.0)
    assert PipelineEmulator([fof, _CutoutSizeStage(0)], stamp_size=51).image_cutout_size == 51
    assert PipelineEmulator([fof], stamp_size=51).image_cutout_size == 51

    seen_cutouts: list[int] = []

    class _RecordCutoutStage(Stage):
        def run(self, work: Workspace) -> None:
            seen_cutouts.append(work.image_cutout_size)

    emu = PipelineEmulator([fof, _CutoutSizeStage(102), _RecordCutoutStage()], stamp_size=51)
    assert emu.image_cutout_size == 102

    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    sampler = KeyedSampler(seed=3, survey_name="test_survey", obstable=simple_survey_info.obstable)
    emu.run_scene(ct, scene_id=0, region=(0, 0), survey_info=simple_survey_info, sampler=sampler)
    assert seen_cutouts == [102]

    for bad_size, exc_cls in ((-1, ValueError), (True, TypeError), (102.5, TypeError)):
        with pytest.raises(exc_cls, match="required_image_cutout_size"):
            PipelineEmulator([fof, _CutoutSizeStage(bad_size)], stamp_size=51)


def test_pipeline_image_cutout_size_fof_compatibility(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """check_compatibility enforces rotated cutout radius via max and skips empty ObsTables."""
    from emulynx.scenes import FriendsOfFriendsScenes

    info = make_survey_info("cutout_fof", n_visits=2, pixel_scale=0.2)

    # stamp_size=51 -> 7.21"; cutout_size=102 -> (sqrt(2)/2) * 102 * 0.2 = 14.425"
    PipelineEmulator(
        [FriendsOfFriendsScenes(interaction_radius=10.0), _CutoutSizeStage(51)], stamp_size=51
    ).check_compatibility(info)

    emu_fail = PipelineEmulator(
        [FriendsOfFriendsScenes(interaction_radius=10.0), _CutoutSizeStage(102)], stamp_size=51
    )
    with pytest.raises(CompatibilityError) as exc_info:
        emu_fail.check_compatibility(info)
    msg = str(exc_info.value)
    assert "image_cutout_size=102" in msg
    assert "_CutoutSizeStage (stage 1)" in msg

    PipelineEmulator(
        [FriendsOfFriendsScenes(interaction_radius=14.5), _CutoutSizeStage(102)], stamp_size=51
    ).check_compatibility(info)

    # Combine stage_radius and cutout_radius via max (never sum): 14.425" vs 5.0" -> 14.425".
    PipelineEmulator(
        [FriendsOfFriendsScenes(interaction_radius=14.5), _CutoutSizeStage(102, radius=5.0)], stamp_size=51
    ).check_compatibility(info)
    with pytest.raises(CompatibilityError, match="image_cutout_size=102"):
        PipelineEmulator(
            [FriendsOfFriendsScenes(interaction_radius=14.0), _CutoutSizeStage(102, radius=5.0)],
            stamp_size=51,
        ).check_compatibility(info)
    with pytest.raises(CompatibilityError):
        PipelineEmulator(
            [FriendsOfFriendsScenes(interaction_radius=15.0), _CutoutSizeStage(102, radius=16.0)],
            stamp_size=51,
        ).check_compatibility(info)

    # Empty ObsTable (both scalar and empty Series pixel_scale) skips cutout FoF check cleanly.
    empty_df = pd.DataFrame(
        {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=object),
        }
    )
    for empty_obs in (
        ObsTable(empty_df, pixel_scale=0.2, survey_name="empty_scalar"),
        ObsTable(empty_df.assign(pixel_scale=pd.Series([], dtype=np.float64)), survey_name="empty_series"),
    ):
        empty_info = SurveyInfo(
            empty_obs, passbands=None, noise_model=None, survey_name="none", validate=False
        )
        emu_fail.check_compatibility(empty_info)
