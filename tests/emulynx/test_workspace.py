"""Unit tests for emulynx.workspace specs, history, payload refs, PSF model, and Workspace."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.components import build_component_table
from emulynx.exceptions import WorkspaceAccessError
from emulynx.sampler import FWHM_TO_SIGMA, KeyedSampler, compute_psf_sigma
from emulynx.workspace import (
    FORBIDDEN_STAGE_COLUMN_NAMES,
    FRAMEWORK_PROVIDED_PRODUCTS,
    FRAMEWORK_READONLY_PRODUCTS,
    STANDARD_CORE_COLUMNS,
    STANDARD_PRODUCTS,
    ColumnSpec,
    DetectionRowRef,
    GaussianPSFModel,
    ObjectRowRef,
    ProductSpec,
    PSFGridSpec,
    ResolvedPayload,
    SceneContext,
    SceneHistory,
    VisitContext,
    Workspace,
    coerce_column_to_dtype,
    empty_candidates_frame,
    empty_detection_links_frame,
    empty_detections_frame,
    empty_forced_frame,
    empty_forced_targets_frame,
    empty_objects_frame,
    normalize_output_dtype,
)


def test_normalize_output_dtype() -> None:
    """Output dtype normalizer maps non-nullable integer/bool/string types to nullable equivalents."""
    assert normalize_output_dtype(int) == pd.Int64Dtype()
    assert normalize_output_dtype(np.int64) == pd.Int64Dtype()
    assert normalize_output_dtype("int32") == pd.Int32Dtype()
    assert normalize_output_dtype(np.uint8) == pd.UInt8Dtype()
    assert normalize_output_dtype(pd.Int64Dtype()) == pd.Int64Dtype()

    assert normalize_output_dtype(bool) == pd.BooleanDtype()
    assert normalize_output_dtype(np.bool_) == pd.BooleanDtype()
    assert normalize_output_dtype(pd.BooleanDtype()) == pd.BooleanDtype()

    assert normalize_output_dtype(str) == pd.StringDtype()
    assert normalize_output_dtype("string") == pd.StringDtype()
    assert normalize_output_dtype(pd.StringDtype()) == pd.StringDtype()

    assert normalize_output_dtype(float) == np.dtype(np.float64)
    assert normalize_output_dtype(np.float32) == np.dtype(np.float32)
    assert normalize_output_dtype(pd.Float64Dtype()) == pd.Float64Dtype()

    stamp_type = pa.list_(pa.float32(), 9)
    assert normalize_output_dtype(stamp_type) == pd.ArrowDtype(stamp_type)
    assert normalize_output_dtype(pd.ArrowDtype(stamp_type)) == pd.ArrowDtype(stamp_type)

    with pytest.raises(TypeError):
        normalize_output_dtype(None)
    with pytest.raises(TypeError, match="object"):
        normalize_output_dtype(object)
    with pytest.raises(TypeError, match="object"):
        normalize_output_dtype("object")


def test_product_spec_and_column_spec_validation_hash_and_pickle() -> None:
    """ProductSpec and ColumnSpec validate names/dtypes, hash cleanly, and round-trip via pickle."""
    ps = ProductSpec("custom_cache", "scene")
    assert hash(ps) == hash(ProductSpec("custom_cache", "scene"))
    assert pickle.loads(pickle.dumps(ps)) == ps

    with pytest.raises(ValueError):
        ProductSpec("", "visit")
    with pytest.raises(ValueError):
        ProductSpec("  ", "scene")
    with pytest.raises(ValueError):
        ProductSpec("custom", "survey")  # type: ignore[arg-type]

    det_col = ColumnSpec("score", "detection", np.float64)
    det_int = ColumnSpec("stamp_id", "detection", np.int64)
    det_arr = ColumnSpec("diff_stamp", "detection", pa.list_(pa.float32(), 9))
    nested = ColumnSpec(
        "band_updates",
        "nested",
        subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
    )

    assert det_int.dtype == pd.Int64Dtype()
    assert det_arr.dtype == pd.ArrowDtype(pa.list_(pa.float32(), 9))
    assert nested.dtype is None
    assert nested.subcolumns == (
        ("obs_idx", pd.Int64Dtype()),
        ("filter", pd.StringDtype()),
        ("flux_mean", np.dtype(np.float64)),
    )
    sub_dict = nested.subcolumns_dict()
    assert sub_dict == {
        "obs_idx": pd.Int64Dtype(),
        "filter": pd.StringDtype(),
        "flux_mean": np.dtype(np.float64),
    }
    sub_dict["mutated"] = np.float64
    assert "mutated" not in nested.subcolumns_dict()

    for spec in (det_col, det_int, det_arr, nested):
        assert isinstance(hash(spec), int)
        assert pickle.loads(pickle.dumps(spec)) == spec

    # Reject empty, underscore, forbidden blinding/internal names, and core-column collisions
    with pytest.raises(ValueError):
        ColumnSpec("", "detection", float)
    with pytest.raises(ValueError):
        ColumnSpec("_internal", "detection", float)
    for forbidden in sorted(FORBIDDEN_STAGE_COLUMN_NAMES):
        with pytest.raises(ValueError):
            ColumnSpec(forbidden, "object", float)
        with pytest.raises(ValueError):
            ColumnSpec(forbidden, "detection", float)
        with pytest.raises(ValueError):
            ColumnSpec("my_nested", "nested", subcolumns={forbidden: float})

    with pytest.raises(ValueError):
        ColumnSpec("ra", "object", float)
    with pytest.raises(ValueError):
        ColumnSpec("flux", "detection", float)
    with pytest.raises(ValueError):
        ColumnSpec("forced_flux", "forced", float)
    with pytest.raises(ValueError):
        ColumnSpec("ra", "nested", subcolumns={"x": float})
    with pytest.raises(ValueError):
        ColumnSpec("my_nested", "nested", dtype=float, subcolumns={"x": float})
    with pytest.raises(ValueError):
        ColumnSpec("my_nested", "nested", subcolumns={})
    with pytest.raises(ValueError):
        ColumnSpec("my_nested", "nested", subcolumns={"_hidden": float})
    with pytest.raises(ValueError):
        ColumnSpec("score", "detection", float, subcolumns={"x": float})
    with pytest.raises(TypeError):
        ColumnSpec("score", "detection", dtype=None)


def test_standard_registries_and_empty_frame_factories() -> None:
    """Standard product/column registries and empty frame builders match canonical schemas."""
    assert set(FRAMEWORK_PROVIDED_PRODUCTS) == {"components", "psf", "history"}
    assert set(FRAMEWORK_READONLY_PRODUCTS) == {"components", "history"}
    assert STANDARD_PRODUCTS["detection_links"] == ProductSpec("detection_links", "scene")
    assert STANDARD_PRODUCTS["detections"] == ProductSpec("detections", "visit")

    assert tuple(empty_candidates_frame().columns) == STANDARD_CORE_COLUMNS["candidates"]
    assert tuple(empty_detections_frame().columns) == STANDARD_CORE_COLUMNS["detections"]
    assert empty_detections_frame()["local_object_id"].dtype == pd.Int64Dtype()
    assert tuple(empty_objects_frame().columns) == STANDARD_CORE_COLUMNS["objects"]
    assert tuple(empty_detection_links_frame().columns) == STANDARD_CORE_COLUMNS["detection_links"]
    assert tuple(empty_forced_targets_frame().columns) == STANDARD_CORE_COLUMNS["forced_targets"]
    assert tuple(empty_forced_frame().columns) == STANDARD_CORE_COLUMNS["forced"]


def test_scene_history_non_contiguous_indices_snapshots_and_deep_immutability() -> None:
    """SceneHistory handles filtered indices, snapshots object coords, and blocks in-place mutation."""
    history = SceneHistory()
    assert len(history.detections) == 0
    assert len(history.forced) == 0
    assert {"mjd", "filter", "obj_ra", "obj_dec"}.issubset(history.detections.columns)
    assert {"mjd", "filter"}.issubset(history.forced.columns)

    visit = VisitContext(
        obs_idx=2,
        mjd=60002.0,
        filter="i",
        pixel_scale=0.2,
        rotation=15.0,
        psf_sigma=0.35,
        sigma_f=None,
    )
    # Filtered DataFrame with non-contiguous index [3, 7] (Review Focus #4)
    det_df = pd.DataFrame(
        {
            "scene_id": [5, 5],
            "obs_idx": [2, 2],
            "ra": [10.0, 10.1],
            "dec": [0.0, 0.1],
            "flux": [100.0, 200.0],
            "local_object_id": pd.array([10, pd.NA], dtype=pd.Int64Dtype()),
        },
        index=[3, 7],
    )
    objects_df = pd.DataFrame(
        {
            "scene_id": [5],
            "local_object_id": [10],
            "ra": [10.005],
            "dec": [0.002],
            "ra_err": [0.01],
            "dec_err": [0.01],
            "n_detections": [1],
            "first_mjd": [60002.0],
            "last_mjd": [60002.0],
        },
        index=[42],
    )
    forced_df = pd.DataFrame(
        {
            "scene_id": [5],
            "obs_idx": [2],
            "local_object_id": [10],
            "obj_ra": [10.005],
            "obj_dec": [0.002],
            "forced_flux": [99.0],
            "forced_fluxerr": [5.0],
        },
        index=[9],
    )

    start_idx, stop_idx = history._append_visit(visit, det_df, forced_df, objects_df, scene_id=5)
    assert (start_idx, stop_idx) == (0, 2)

    # Mutating original caller DataFrames after append must not corrupt archived history
    det_df.loc[3, "flux"] = -999.0
    forced_df.loc[9, "forced_flux"] = -888.0

    hist_det = history.detections
    assert list(hist_det.index) == [0, 1]
    assert list(hist_det["flux"]) == [100.0, 200.0]
    assert list(hist_det["mjd"]) == [60002.0, 60002.0]
    assert list(hist_det["filter"]) == ["i", "i"]
    assert hist_det.loc[0, "obj_ra"] == pytest.approx(10.005)
    assert hist_det.loc[0, "obj_dec"] == pytest.approx(0.002)
    assert pd.isna(hist_det.loc[1, "obj_ra"])

    # In-place mutation and column reassignment on returned history copy must not mutate cache
    hist_det.loc[0, "flux"] = -1234.0
    hist_det["injected"] = 1
    hist_det_again = history.detections
    assert hist_det_again.loc[0, "flux"] == pytest.approx(100.0)
    assert "injected" not in hist_det_again.columns

    hist_forced = history.forced
    assert list(hist_forced.index) == [0]
    assert hist_forced.loc[0, "forced_flux"] == pytest.approx(99.0)
    hist_forced.loc[0, "forced_flux"] = -777.0
    assert history.forced.loc[0, "forced_flux"] == pytest.approx(99.0)


def test_payload_refs_and_scene_context() -> None:
    """Payload reference dataclasses validate skip_if_detected precondition and preserve values."""
    sc = SceneContext(scene_id=3, region=(0, 0))
    assert sc.scene_id == 3 and sc.region == (0, 0)

    dref = DetectionRowRef(obs_idx=1, column="stamp_id", value=42)
    assert dref.value == 42

    oref = ObjectRowRef(local_object_id=0, obs_idx=1, skip_if_detected=True)
    assert oref.skip_if_detected is True

    with pytest.raises(ValueError, match="obs_idx"):
        ObjectRowRef(local_object_id=0, obs_idx=None, skip_if_detected=True)

    rp = ResolvedPayload(stage_key="stamps", object_id=10, obs_idx=1, payload={"k": 1})
    assert rp.object_id == 10


def test_gaussian_psf_model(simple_obstable: ObsTable, seeing_only_obstable: ObsTable) -> None:
    """GaussianPSFModel computes fwhm, moments, effective_area, and normalized PSF renders."""
    psf = GaussianPSFModel(simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0], dtype=np.int64))[0])
    assert psf.fwhm(0) == pytest.approx(sigma0 / FWHM_TO_SIGMA, rel=1e-12)
    assert psf.adaptive_moments(0) == pytest.approx((sigma0**2, sigma0**2, 0.0), rel=1e-12)
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=np.array([0]))[0])
    assert psf.effective_area(0) == pytest.approx(expected_area, rel=1e-12)

    # Seeing-only ObsTable without pixel_scale: fwhm/moments work, effective_area raises clearly
    psf_no_pix = GaussianPSFModel(seeing_only_obstable)
    sig_only = 0.7 * FWHM_TO_SIGMA
    assert psf_no_pix.fwhm(0) == pytest.approx(0.7, rel=1e-12)
    assert psf_no_pix.adaptive_moments(0) == pytest.approx((sig_only**2, sig_only**2, 0.0), rel=1e-12)
    with pytest.raises(ValueError, match="pixel_scale"):
        psf_no_pix.effective_area(0)

    # Seeing + pixel_scale (no psf_footprint) falls back to 4 * pi * (sigma / pixel_scale)**2
    obs_seeing_pix = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.8]}),
        pixel_scale=0.2,
        survey_name="test_s",
    )
    psf_sp = GaussianPSFModel(obs_seeing_pix)
    sig_sp = 0.8 * FWHM_TO_SIGMA
    assert psf_sp.effective_area(0) == pytest.approx(4.0 * math.pi * (sig_sp / 0.2) ** 2, rel=1e-12)

    # Render tests: native, oversampled, pixel-convolved, and shifted center
    native_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=1, convolve_pixel=False)
    img_native = psf.render(0, native_spec)
    assert img_native.shape == (31, 31)
    assert img_native.dtype == np.float64
    assert float(img_native.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(img_native.min()) >= 0.0
    np.testing.assert_allclose(img_native, img_native[::-1, :], atol=1e-15)
    np.testing.assert_allclose(img_native, img_native[:, ::-1], atol=1e-15)

    # Pixel-convolved variance should exceed point-sampled variance by pixel_scale^2 / 12
    conv_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=1, convolve_pixel=True)
    img_conv = psf.render(0, conv_spec)
    assert float(img_conv.sum()) == pytest.approx(1.0, abs=1e-12)
    coords = (np.arange(31) - 15.0) * 0.2
    x2 = coords[None, :] ** 2
    var_native = float(np.sum(img_native * x2))
    var_conv = float(np.sum(img_conv * x2))
    assert var_conv - var_native == pytest.approx(0.2**2 / 12.0, rel=5e-3)

    # Oversampled & shifted center moves centroid by center_offset
    over_spec = PSFGridSpec(
        shape=(61, 61),
        pixel_scale=0.2,
        oversampling=2,
        convolve_pixel=False,
        center_offset=(0.15, -0.10),
    )
    img_over = psf.render(0, over_spec)
    assert float(img_over.sum()) == pytest.approx(1.0, abs=1e-12)
    c_over = (np.arange(61) - 30.0) * 0.1
    cx = float(np.sum(img_over * c_over[None, :]))
    cy = float(np.sum(img_over * c_over[:, None]))
    assert cx == pytest.approx(0.15, abs=1e-4)
    assert cy == pytest.approx(-0.10, abs=1e-4)

    with pytest.raises(ValueError):
        PSFGridSpec(shape=(0, 11), pixel_scale=0.2)
    with pytest.raises(ValueError):
        PSFGridSpec(shape=(11, 11), pixel_scale=-0.2)
    with pytest.raises(ValueError):
        PSFGridSpec(shape=(11, 11), pixel_scale=0.2, oversampling=0)


class _DummyStage:
    """Minimal stage-like test double for exercising Workspace contracts directly."""

    def __init__(
        self,
        *,
        scope: str = "visit",
        on_demand: bool = False,
        reads: tuple[str, ...] = (),
        writes: tuple[str, ...] = (),
        fn: Callable[[Workspace], None] | None = None,
    ) -> None:
        self.scope = scope
        self.on_demand = on_demand
        self.reads = reads
        self.writes = writes
        self._fn = fn
        self.calls: int = 0

    def run(self, work: Workspace) -> None:
        self.calls += 1
        if self._fn is not None:
            self._fn(work)


def _make_workspace(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
    *,
    extra_lifetimes: dict[str, Any] | None = None,
) -> Workspace:
    """Build a minimal valid Workspace for unit testing."""
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 120.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    survey_info = SurveyInfo(
        simple_obstable, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    sampler = KeyedSampler(seed=7, survey_name="none", obstable=simple_obstable)
    lifetimes = {k: v.lifetime for k, v in STANDARD_PRODUCTS.items()}
    if extra_lifetimes:
        lifetimes.update(extra_lifetimes)
    return Workspace(
        components=ct,
        survey_info=survey_info,
        sampler=sampler,
        stamp_size=51,
        scene=SceneContext(scene_id=0, region=(0, 0)),
        product_lifetimes=lifetimes,
    )


def test_workspace_guard_outside_stage_and_undeclared_access(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Workspace blocks access outside active stage frames, undeclared reads/writes, and read-only writes."""
    work = _make_workspace(simple_obstable, make_nested_frame)
    assert work.stamp_size == 51
    assert work.stage_dir is None
    assert work.visit is None

    with pytest.raises(WorkspaceAccessError):
        _ = work["components"]
    with pytest.raises(WorkspaceAccessError):
        work["detections"] = empty_detections_frame()
    with pytest.raises(WorkspaceAccessError):
        work.defer_payload("k", ObjectRowRef(0), "p")
    with pytest.raises(WorkspaceAccessError):
        work.add_nested_rows("tbl", [{"local_object_id": 0}])

    st = _DummyStage(reads=("components",), writes=("detections",))
    with work._stage_scope(
        1, st, reads=frozenset({"components"}), writes=frozenset({"detections"}), nested_specs={}
    ):
        assert len(work["components"]) == 1
        with pytest.raises(WorkspaceAccessError, match="_DummyStage.*objects"):
            _ = work["objects"]
        with pytest.raises(WorkspaceAccessError, match="_DummyStage.*forced"):
            work["forced"] = empty_forced_frame()
        with pytest.raises(WorkspaceAccessError, match="read-only"):
            work["components"] = None
        with pytest.raises(WorkspaceAccessError, match="read-only"):
            work["history"] = None

    # Unwritten scene product returns None; unwritten visit product raises WorkspaceAccessError
    reader = _DummyStage(reads=("objects", "detections"))
    with work._stage_scope(
        2, reader, reads=frozenset({"objects", "detections"}), writes=frozenset(), nested_specs={}
    ):
        assert work["objects"] is None
        with pytest.raises(WorkspaceAccessError, match="detections"):
            _ = work["detections"]


def test_workspace_readonly_dataframe_mutation_isolation(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Read-only DataFrame access returns a deep copy preventing in-place mutation under pandas>=2.2."""
    work = _make_workspace(simple_obstable, make_nested_frame)
    writer = _DummyStage(writes=("detections",))
    det = pd.DataFrame({"scene_id": [0], "obs_idx": [0], "flux": [50.0]})
    with work._stage_scope(1, writer, reads=frozenset(), writes=frozenset({"detections"}), nested_specs={}):
        work["detections"] = det

    # Pure reader cannot mutate workspace's stored detections via .loc in-place edit
    pure_reader = _DummyStage(reads=("detections",))
    with work._stage_scope(
        2, pure_reader, reads=frozenset({"detections"}), writes=frozenset(), nested_specs={}
    ):
        view = work["detections"]
        view.loc[0, "flux"] = -999.0

    # Reader+writer sees uncorrupted 50.0 and can update directly
    rw_stage = _DummyStage(reads=("detections",), writes=("detections",))
    with work._stage_scope(
        3, rw_stage, reads=frozenset({"detections"}), writes=frozenset({"detections"}), nested_specs={}
    ):
        df = work["detections"]
        assert df.loc[0, "flux"] == pytest.approx(50.0)


def test_workspace_nested_on_demand_unset_none_and_scene_cache(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Nested 4-deep on_demand preserves visit=None in scene stages, respects explicit None, and caches."""
    work = _make_workspace(
        simple_obstable,
        make_nested_frame,
        extra_lifetimes={"_tmpl_cache": "scene"},
    )
    observed_visits: dict[str, VisitContext | None] = {}

    def run_a(w: Workspace) -> None:
        observed_visits["A"] = w.visit
        w["static_light"] = "static_cache"

    def run_b(w: Workspace) -> None:
        observed_visits["B"] = w.visit
        # Self-read of unwritten scene cache returns None without re-triggering (Review Focus #1)
        cache = w["_tmpl_cache"]
        if cache is None:
            cache = {"built": 0}
        assert w["static_light"] == "static_cache"
        cache["built"] += 1
        w["_tmpl_cache"] = cache
        w["template"] = f"tmpl_{cache['built']}"

    def run_c(w: Workspace) -> None:
        observed_visits["C"] = w.visit
        tmpl = w["template"]
        w["difference_image"] = f"diff({tmpl})"

    def run_d(w: Workspace) -> None:
        observed_visits["D"] = w.visit
        assert w["difference_image"] == f"diff(tmpl_{stage_b.calls})"
        # Second read in same visit must NOT re-trigger C or B
        assert w["difference_image"] == f"diff(tmpl_{stage_b.calls})"

    stage_a = _DummyStage(scope="scene", on_demand=True, writes=("static_light",), fn=run_a)
    stage_b = _DummyStage(
        scope="visit",
        on_demand=True,
        reads=("static_light", "_tmpl_cache"),
        writes=("template", "_tmpl_cache"),
        fn=run_b,
    )
    stage_c = _DummyStage(
        scope="visit",
        on_demand=True,
        reads=("template",),
        writes=("difference_image",),
        fn=run_c,
    )
    stage_d = _DummyStage(scope="visit", reads=("difference_image",), fn=run_d)

    work._register_on_demand(
        "static_light",
        stage_index=1,
        stage=stage_a,
        reads=frozenset(),
        writes=frozenset({"static_light"}),
        nested_specs={},
        scope="scene",
    )
    for prod in ("template", "_tmpl_cache"):
        work._register_on_demand(
            prod,
            stage_index=2,
            stage=stage_b,
            reads=frozenset({"static_light", "_tmpl_cache"}),
            writes=frozenset({"template", "_tmpl_cache"}),
            nested_specs={},
            scope="visit",
        )
    work._register_on_demand(
        "difference_image",
        stage_index=3,
        stage=stage_c,
        reads=frozenset({"template"}),
        writes=frozenset({"difference_image"}),
        nested_specs={},
        scope="visit",
    )

    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)

    work._set_visit(v0)
    with work._stage_scope(
        4, stage_d, reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
    ):
        stage_d.run(work)

    assert stage_a.calls == 1
    assert stage_b.calls == 1
    assert stage_c.calls == 1
    assert observed_visits["A"] is None
    assert observed_visits["B"] == v0
    assert observed_visits["C"] == v0
    assert observed_visits["D"] == v0

    # Visit 2: visit products clear, scene products (static_light & _tmpl_cache) persist!
    work._clear_visit_products()
    work._set_visit(v1)
    with work._stage_scope(
        4, stage_d, reads=frozenset({"difference_image"}), writes=frozenset(), nested_specs={}
    ):
        stage_d.run(work)

    assert stage_a.calls == 1  # scene-lifetime product was NOT recomputed
    assert stage_b.calls == 2  # visit-lifetime template re-triggered and saw persisted _tmpl_cache
    assert stage_c.calls == 2
    assert work._get_internal("_tmpl_cache") == {"built": 2}

    # Explicit None written by an on_demand stage must NOT re-trigger on second read
    none_calls = 0

    def write_none(w: Workspace) -> None:
        nonlocal none_calls
        none_calls += 1
        w["science_image"] = None

    none_stage = _DummyStage(scope="visit", on_demand=True, writes=("science_image",), fn=write_none)
    work._register_on_demand(
        "science_image",
        stage_index=5,
        stage=none_stage,
        reads=frozenset(),
        writes=frozenset({"science_image"}),
        nested_specs={},
        scope="visit",
    )
    reader_none = _DummyStage(reads=("science_image",))
    with work._stage_scope(
        6, reader_none, reads=frozenset({"science_image"}), writes=frozenset(), nested_specs={}
    ):
        assert work["science_image"] is None
        assert work["science_image"] is None
    assert none_calls == 1

    # On-demand stage failing to write its requested product raises WorkspaceAccessError
    broken_stage = _DummyStage(scope="visit", on_demand=True, writes=("warped_template",), fn=lambda _w: None)
    work._register_on_demand(
        "warped_template",
        stage_index=7,
        stage=broken_stage,
        reads=frozenset(),
        writes=frozenset({"warped_template"}),
        nested_specs={},
        scope="visit",
    )
    reader_broken = _DummyStage(reads=("warped_template",))
    with work._stage_scope(
        8, reader_broken, reads=frozenset({"warped_template"}), writes=frozenset(), nested_specs={}
    ):
        with pytest.raises(WorkspaceAccessError, match="without writing"):
            _ = work["warped_template"]


def test_workspace_defer_payload_and_add_nested_rows(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Workspace validates add_nested_rows schemas and resolves/discards DetectionRowRef payloads."""
    work = _make_workspace(simple_obstable, make_nested_frame)
    nested_spec = ColumnSpec(
        "band_updates",
        "nested",
        subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
    )
    st = _DummyStage(writes=("detections",))

    with work._stage_scope(
        1,
        st,
        reads=frozenset(),
        writes=frozenset({"detections"}),
        nested_specs={"band_updates": nested_spec},
    ):
        # Undeclared table rejected
        with pytest.raises(WorkspaceAccessError, match="unknown_tbl"):
            work.add_nested_rows("unknown_tbl", [{"local_object_id": 0}])
        # Missing local_object_id rejected
        with pytest.raises(WorkspaceAccessError, match="local_object_id"):
            work.add_nested_rows("band_updates", [{"obs_idx": 0}])
        # Undeclared subcolumn rejected
        with pytest.raises(WorkspaceAccessError, match="bogus"):
            work.add_nested_rows("band_updates", [{"local_object_id": 0, "bogus": 1.0}])

        # Omitted declared subcolumn filled with NA/NaN; non-contiguous DataFrame index & mutation isolated
        rows_df = pd.DataFrame(
            {
                "local_object_id": np.array([0], dtype=np.int64),
                "obs_idx": pd.array([1], dtype=pd.Int64Dtype()),
                "flux_mean": np.array([42.5], dtype=np.float64),
            },
            index=[99],
        )
        work.add_nested_rows("band_updates", rows_df)
        rows_df.loc[99, "local_object_id"] = 77
        rows_df.loc[99, "obs_idx"] = -1
        rows_df.loc[99, "flux_mean"] = -999.0

        # Register two DetectionRowRef payloads (one survives, one dropped by vetting) + one ObjectRowRef
        work.defer_payload(
            "stamps", DetectionRowRef(obs_idx=0, column="_det_key", value="keep"), "payload_keep"
        )
        work.defer_payload(
            "stamps", DetectionRowRef(obs_idx=0, column="_det_key", value="drop"), "payload_drop"
        )
        work.defer_payload(
            "forced", ObjectRowRef(local_object_id=0, obs_idx=0, skip_if_detected=True), "payload_f"
        )

    snap = work._nested_rows_snapshot()
    assert len(snap["band_updates"]) == 1
    chunk = snap["band_updates"][0]
    assert list(chunk.index) == [0]
    assert int(chunk.loc[0, "local_object_id"]) == 0
    assert int(chunk.loc[0, "obs_idx"]) == 1
    assert pd.isna(chunk.loc[0, "filter"])
    assert float(chunk.loc[0, "flux_mean"]) == pytest.approx(42.5)

    # Visit end: filtered DataFrame with non-contiguous index [5] keeps only "_det_key == 'keep'"
    surviving = pd.DataFrame(
        {"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0], "_det_key": ["keep"]},
        index=[5],
    )
    work._resolve_visit_detection_payloads(obs_idx=0, det_df=surviving, det_start_idx=10)
    finalized = work._finalize_scene_payloads()
    assert len(finalized) == 2
    assert finalized[0].payload == "payload_keep"
    assert finalized[0].resolved_history_det_idx == 10
    assert finalized[1].payload == "payload_f"

    # Duplicate matching rows for a DetectionRowRef must raise WorkspaceAccessError
    work2 = _make_workspace(simple_obstable, make_nested_frame)
    with work2._stage_scope(1, st, reads=frozenset(), writes=frozenset(), nested_specs={}):
        work2.defer_payload("stamps", DetectionRowRef(obs_idx=0, column="_det_key", value="dup"), "p")
    dup_df = pd.DataFrame({"_det_key": ["dup", "dup"]}, index=[2, 8])
    with pytest.raises(WorkspaceAccessError, match="multiple"):
        work2._resolve_visit_detection_payloads(obs_idx=0, det_df=dup_df, det_start_idx=0)


def test_review_regressions_isolation_precision_arrow_nulls_and_unwinding(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Cover categorical validation, 64-bit ints, coercion hazards, Arrow refs, and stack unwind."""
    # 1. Unconstrained CategoricalDtype rejected; explicit categories accepted
    with pytest.raises(ValueError, match="categories"):
        normalize_output_dtype(pd.CategoricalDtype())
    assert normalize_output_dtype(pd.CategoricalDtype(["a", "b"])) == pd.CategoricalDtype(["a", "b"])

    # 2. GaussianPSFModel rejects boolean obs_idx
    psf = GaussianPSFModel(simple_obstable)
    with pytest.raises(TypeError):
        psf.fwhm(True)  # type: ignore[arg-type]

    # 3. SceneHistory preserves exact 64-bit signed & unsigned ints across visits & rejects bad obs_idx
    work = _make_workspace(simple_obstable, make_nested_frame)
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)
    work._set_visit(v0)

    big_i64 = (1 << 60) + 1
    big_u64 = (1 << 63) + 1
    hist = SceneHistory()
    hist._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "big_i64": pd.Series([big_i64], dtype=np.int64),
                "big_u64": pd.Series([big_u64], dtype=np.uint64),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    hist._append_visit(
        v1,
        pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0]}),
        None,
        None,
        scene_id=0,
    )
    h_snap = hist.detections
    assert int(h_snap["big_i64"].iloc[0]) == big_i64
    assert int(h_snap["big_u64"].iloc[0]) == big_u64
    assert pd.isna(h_snap["big_i64"].iloc[1])

    # Mixed signed + unsigned 64-bit integer columns stay lossless across history visits
    hist_mix = SceneHistory()
    hist_mix._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "tag": pd.Series([1], dtype=np.int64),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    hist_mix._append_visit(
        v1,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [1],
                "ra": [180.0],
                "dec": [0.0],
                "tag": pd.Series([big_u64], dtype=np.uint64),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    assert [int(v) for v in hist_mix.detections["tag"].tolist()] == [1, big_u64]

    # Numeric coercion rejects silent float/bool truncation across Arrow, Arrow list, NumPy, and pandas
    for bad_vals, target_dt in (
        ([1.9], pd.ArrowDtype(pa.int64())),
        ([True], pd.ArrowDtype(pa.int64())),
        ([[1.9, 2.1]], pd.ArrowDtype(pa.list_(pa.int64(), 2))),
        ([True], pd.Int64Dtype()),
        ([True], np.float64),
    ):
        with pytest.raises(ValueError):
            coerce_column_to_dtype(bad_vals, target_dt)

    # DetectionRowRef matches large uint64[pyarrow] identifiers (> 2**63) cleanly
    work_u64 = _make_workspace(simple_obstable, make_nested_frame)
    with work_u64._stage_scope(1, _DummyStage(), reads=frozenset(), writes=frozenset(), nested_specs={}):
        work_u64.defer_payload("s", DetectionRowRef(obs_idx=0, column="_uid", value=big_u64), "ok_u64")
        work_u64.defer_payload("s", DetectionRowRef(obs_idx=0, column="_uid", value=999), "miss_u64")
    det_u64 = pd.DataFrame(
        {"_uid": pd.Series(pa.array([1, big_u64], type=pa.uint64()), dtype=pd.ArrowDtype(pa.uint64()))}
    )
    work_u64._resolve_visit_detection_payloads(obs_idx=0, det_df=det_u64, det_start_idx=0)
    fin_u64 = work_u64._finalize_scene_payloads()
    assert len(fin_u64) == 1 and fin_u64[0].payload == "ok_u64" and fin_u64[0].resolved_history_det_idx == 1

    # Conflicting obs_idx on _append_visit rejected loudly
    with pytest.raises(ValueError, match="obs_idx"):
        hist._append_visit(
            v0,
            pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0]}),
            None,
            None,
            scene_id=0,
        )

    # 4. add_nested_rows preserves 64-bit ints & handles Arrow list/string/float64 missing values cleanly
    stamp_type = pa.list_(pa.float32(), 4)
    rich_spec = ColumnSpec(
        "rich_tbl",
        "nested",
        subcolumns={
            "big_id": np.int64,
            "big_uid": np.uint64,
            "val_f": np.float64,
            "label_pa": pa.string(),
            "stamp_pa": stamp_type,
        },
    )
    with work._stage_scope(
        3,
        _DummyStage(),
        reads=frozenset(),
        writes=frozenset(),
        nested_specs={"rich_tbl": rich_spec},
    ):
        # Partial mappings (omitted keys must NOT promote 64-bit ints to float64 or crash Arrow)
        work.add_nested_rows(
            "rich_tbl",
            [
                {
                    "local_object_id": 0,
                    "big_id": big_i64,
                    "big_uid": big_u64,
                    "val_f": 1.5,
                    "label_pa": "ok",
                    "stamp_pa": [1.0, 2.0, 3.0, 4.0],
                },
                {"local_object_id": 0},
            ],
        )
        # Already-typed Arrow list column with pd.NA + nullable float/int + non-contiguous index
        typed_df = pd.DataFrame(
            {
                "local_object_id": pd.array([0, 0], dtype=pd.Int64Dtype()),
                "big_id": pd.array([big_i64, pd.NA], dtype=pd.Int64Dtype()),
                "big_uid": pd.array([big_u64, pd.NA], dtype=pd.UInt64Dtype()),
                "val_f": pd.array([2.5, pd.NA], dtype=pd.Float64Dtype()),
                "label_pa": pd.Series(
                    pa.array(["hi", None], type=pa.string()), dtype=pd.ArrowDtype(pa.string()), index=[4, 9]
                ),
                "stamp_pa": pd.Series(
                    pa.array([[5.0, 6.0, 7.0, 8.0], None], type=stamp_type),
                    dtype=pd.ArrowDtype(stamp_type),
                    index=[4, 9],
                ),
            },
            index=[4, 9],
        )
        work.add_nested_rows("rich_tbl", typed_df)

    chunks = work._nested_rows_snapshot()["rich_tbl"]
    assert len(chunks) == 2
    assert int(chunks[0]["big_id"].iloc[0]) == big_i64
    assert int(chunks[0]["big_uid"].iloc[0]) == big_u64
    assert pd.isna(chunks[0]["big_id"].iloc[1])
    assert pd.isna(chunks[0]["stamp_pa"].iloc[1])
    assert list(chunks[1]["stamp_pa"].iloc[0]) == [5.0, 6.0, 7.0, 8.0]
    assert pd.isna(chunks[1]["stamp_pa"].iloc[1])
    assert math.isnan(float(chunks[1]["val_f"].iloc[1]))

    # 5. Exception inside nested on_demand producer unwinds stack and restores work.visit
    work_err = _make_workspace(simple_obstable, make_nested_frame)
    work_err._set_visit(v0)

    def _boom(_w: Workspace) -> None:
        raise RuntimeError("boom in scene producer")

    boom_stage = _DummyStage(scope="scene", on_demand=True, writes=("static_light",), fn=_boom)
    work_err._register_on_demand(
        "static_light",
        stage_index=1,
        stage=boom_stage,
        reads=frozenset(),
        writes=frozenset({"static_light"}),
        nested_specs={},
        scope="scene",
    )
    caller = _DummyStage(reads=("static_light",))
    with work_err._stage_scope(
        2, caller, reads=frozenset({"static_light"}), writes=frozenset(), nested_specs={}
    ):
        with pytest.raises(RuntimeError, match="boom in scene producer"):
            _ = work_err["static_light"]
        assert work_err.visit == v0
    # After exiting outer scope, workspace must be back outside stage context
    with pytest.raises(WorkspaceAccessError):
        _ = work_err["components"]
