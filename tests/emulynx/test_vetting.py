"""Unit, invariance, and end-to-end integration tests for ``emulynx.vetting``."""

from __future__ import annotations

import math
import pickle
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray
from scipy.special import ndtri

from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError, PipelineOrderError, WorkspaceAccessError
from emulynx.hats_io import partition_sky
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import NOISE_FIELD_DRAW_NAME, KeyedSampler, assign_draw_slots
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.schema import decode_object_id
from emulynx.stages import (
    AssociationStage,
    BaseVettingStage,
    CandidatesStage,
    DetectionStage,
    SceneStage,
    Stage,
)
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianMeasurement
from emulynx.tabular._common import APERTURE_NOISE_DRAW_NAME
from emulynx.vetting import (
    VETTING_DRAW_NAME_PREFIX,
    ConstantVettingModel,
    DetectionDraws,
    VettingModel,
    VettingStage,
    VettingStep,
)
from emulynx.workspace import (
    ColumnSpec,
    DetectionRowRef,
    ProductSpec,
    ResolvedPayload,
    VisitContext,
    Workspace,
    compute_psf_sigma,
    empty_detections_frame,
)

_NO_PAYLOAD: Any = object()
_DEFAULT_VISIT: Any = object()
_EXTRA_LIFETIMES: dict[str, str] = {"lazy_prod": "visit", "sib_prod": "visit", "sib_series": "visit"}


def _make_sampler(seed: int = 12345, survey_name: str = "test_survey") -> KeyedSampler:
    """Build a lightweight obstable-free KeyedSampler for unit tests."""
    return KeyedSampler(seed=seed, survey_name=survey_name)


def _build_emu(*vet_stages: Stage, scenes: Stage | None = None) -> PipelineEmulator:
    """Build a standard tabular PipelineEmulator with optional vetting stages."""
    return PipelineEmulator(
        [
            scenes or SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            *vet_stages,
            AssociationStage(),
        ],
        stamp_size=51,
    )


def _make_tab_det(n: int, **extra: Any) -> pd.DataFrame:
    """Build a minimal valid tabular-keyed detections DataFrame of length ``n``."""
    data: dict[str, Any] = {
        "scene_id": np.zeros(n, dtype=np.int64),
        "obs_idx": np.zeros(n, dtype=np.int64),
        "ra": 180.0 + 0.01 * np.arange(n, dtype=np.float64),
        "dec": np.zeros(n, dtype=np.float64),
        "_draw_cell_i": np.arange(n, dtype=np.int64),
        "_draw_cell_j": np.zeros(n, dtype=np.int64),
        "_draw_slot": np.zeros(n, dtype=np.int64),
    }
    data.update(extra)
    return pd.DataFrame(data)


def _default_visit(survey_info: SurveyInfo, *, obs_idx: int = 0, no_psf: bool = False) -> VisitContext:
    """Build a single-visit ``VisitContext`` from ``survey_info.obstable``."""
    obstable = survey_info.obstable
    idx1 = np.array([obs_idx], dtype=np.int64)
    sigma = None if no_psf else float(compute_psf_sigma(obstable, idx1)[0])
    return VisitContext(
        obs_idx=obs_idx,
        mjd=float(obstable.get_value_per_row("time", indices=idx1)[0]),
        filter=str(obstable.get_value_per_row("filter", indices=idx1)[0]),
        pixel_scale=float(obstable.get_value_per_row("pixel_scale", indices=idx1)[0]),
        rotation=0.0,
        psf_sigma=sigma,
        sigma_f=None,
    )


@pytest.fixture
def run_vet(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> Callable[..., Any]:
    """Return a compact helper executing a ``VettingStage`` on ``det_df`` in a visit workspace."""

    def _run_vet(
        stage: VettingStage,
        det_df: Any,
        *,
        survey_info: SurveyInfo | None = None,
        seed: int = 42,
        visit: Any = _DEFAULT_VISIT,
        with_obstable: bool = True,
        products: Mapping[str, Any] | None = None,
        lazy_stage: tuple[str, Stage] | None = None,
        stage_idx: int = 1,
    ) -> Any:
        info = simple_survey_info if survey_info is None else survey_info
        v_ctx = _default_visit(info) if visit is _DEFAULT_VISIT else visit
        ws_kwargs: dict[str, Any] = {
            "survey_info": info,
            "visit": v_ctx,
            "seed": seed,
            "extra_lifetimes": _EXTRA_LIFETIMES,
        }
        if not with_obstable:
            ws_kwargs["obstable"] = None
        work = make_workspace(**ws_kwargs)
        if lazy_stage is not None:
            prod_name, prod_stage = lazy_stage
            work._register_on_demand(
                prod_name,
                stage_index=0,
                stage=prod_stage,
                reads=frozenset(),
                writes=frozenset({prod_name}),
                nested_specs={},
                scope="visit",
            )
        if products:
            work._products.update(products)
        work._products["detections"] = det_df
        run_stage_in_workspace(work, stage, stage_idx=stage_idx)
        return work._get_internal("detections")

    return _run_vet


class _StubModel(VettingModel):
    """Configurable picklable VettingModel stub for dtype, draw, feature, and compat tests."""

    def __init__(
        self,
        dtype: Any = np.float64,
        *,
        required: tuple[str, ...] = (),
        payload: Any = _NO_PAYLOAD,
        draw_kind: Literal["uniform", "normal", "seeds"] | None = None,
        compat_error: str | None = None,
        capture_draws: bool = False,
        mutate_index_name: str | None = None,
    ) -> None:
        self._dtype = dtype
        self._required = required
        self._has_payload: bool = payload is not _NO_PAYLOAD
        self._payload: Any = None if not self._has_payload else payload
        self._draw_kind = draw_kind
        self._compat_error = compat_error
        self._capture_draws = capture_draws
        self._mutate_index_name = mutate_index_name
        self.compat_calls: int = 0
        self.eval_calls: int = 0
        self.last_draws: DetectionDraws | None = None

    @property
    def output_dtype(self) -> Any:
        """Return configured output dtype."""
        return self._dtype

    @property
    def required_features(self) -> tuple[str, ...]:
        """Return configured required feature names."""
        return self._required

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Record compatibility call or raise CompatibilityError when configured."""
        _ = (survey_info, stamp_size, output_path, group_cols, class_labels)
        self.compat_calls += 1
        if self._compat_error is not None:
            raise CompatibilityError(self._compat_error)

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
        """Return configured payload, keyed draw stream, or typed defaults matching len(draws)."""
        self.eval_calls += 1
        if self._mutate_index_name is not None:
            features.index.name = self._mutate_index_name
        if self._capture_draws:
            self.last_draws = draws
        if self._has_payload:
            return self._payload  # type: ignore[no-any-return]
        if self._draw_kind == "normal":
            return draws.normal()
        if self._draw_kind == "seeds":
            return draws.seeds()
        if self._draw_kind == "uniform":
            return draws.uniform()
        if pd.api.types.is_integer_dtype(self._dtype):
            return np.arange(len(draws), dtype=np.int64)
        if pd.api.types.is_bool_dtype(self._dtype):
            return np.ones(len(draws), dtype=np.bool_)
        return np.zeros(len(draws), dtype=np.float64)


class _ColumnScoreModel(VettingModel):
    """Picklable deterministic model returning a chosen feature column verbatim."""

    def __init__(self, feature: str) -> None:
        self._feature = feature

    @property
    def output_dtype(self) -> Any:
        """Return float64 output dtype."""
        return np.dtype(np.float64)

    @property
    def required_features(self) -> tuple[str, ...]:
        """Require the configured feature column."""
        return (self._feature,)

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
        """Return the feature column as a float64 Series preserving index."""
        _ = draws
        return pd.Series(features[self._feature].to_numpy(dtype=np.float64), index=features.index)


class _LazyProd(Stage):
    """On-demand visit producer counting executions to verify lazy preservation."""

    scope = "visit"
    on_demand = True
    reads = ()
    writes = (ProductSpec("lazy_prod", "visit"),)

    def __init__(self) -> None:
        self.calls: int = 0

    def run(self, work: Workspace) -> None:
        """Increment call counter and write sentinel product."""
        self.calls += 1
        work["lazy_prod"] = "built"


class _CustomFilterStep(VettingStep):
    """Subclass overriding filter_mask to permit filter mode without min_score."""

    def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
        """Keep rows whose string value equals 'good'."""
        _ = detections
        return (values == "good").fillna(False).to_numpy(dtype=np.bool_)


class _SynthesizedFeatureStep(VettingStep):
    """Subclass overriding extract_features with class-level reads and reads_columns."""

    reads: tuple[str, ...] = ("components",)
    reads_columns: Mapping[str, tuple[str, ...]] = {"detections": ("snr",)}

    def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
        """Return synthetic seeing/band columns aligned with detections.index."""
        _ = work
        return pd.DataFrame(
            {"seeing": np.ones(len(detections), dtype=np.float64), "band": ["r"] * len(detections)},
            index=detections.index,
        )


class _HookStep(VettingStep):
    """Configurable VettingStep counting extract_features calls and delegating optional hooks."""

    def __init__(
        self,
        name: str,
        model: VettingModel | None = None,
        *,
        column: str | None = None,
        action: Any = "record",
        min_score: int | float | None = None,
        reads: tuple[str, ...] = (),
        extract_fn: Callable[[Any, pd.DataFrame], Any] | None = None,
        filter_fn: Callable[[pd.Series, pd.DataFrame], Any] | None = None,
    ) -> None:
        super().__init__(
            name,
            model or ConstantVettingModel(1.0),
            column=column,
            action=action,
            min_score=min_score,
        )
        if reads:
            self.reads = reads
        self._extract_fn = extract_fn
        self._filter_fn = filter_fn
        self.extract_calls: int = 0

    def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
        """Increment call counter and invoke custom extractor or touch declared products."""
        self.extract_calls += 1
        if self._extract_fn is not None:
            return self._extract_fn(work, detections)  # type: ignore[no-any-return]
        for prod in self.reads:
            _ = work[prod]
        return pd.DataFrame(index=detections.index)

    def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
        """Invoke configured filter mask callable or fall back to base implementation."""
        if self._filter_fn is not None:
            return self._filter_fn(values, detections)  # type: ignore[no-any-return]
        return super().filter_mask(values, detections)


class _KeylessEndToEndDetectionStage(DetectionStage):
    """Custom DetectionStage emitting detections without draw-key columns (testing fallback + strip)."""

    reads = ("components",)
    writes = ("detections",)

    def run(self, work: Workspace) -> None:
        """Emit one keyless detection per positive-flux component observation on the active visit."""
        visit = work.visit
        assert visit is not None
        obs = work["components"].observations
        vis_obs = obs.loc[(obs["obs_idx"] == visit.obs_idx) & (obs["flux_perfect"] > 0.0)]
        if len(vis_obs) == 0:
            work["detections"] = empty_detections_frame()
            return
        grouped = vis_obs.groupby(["ra", "dec"], as_index=False)["flux_perfect"].sum()
        n = len(grouped)
        work["detections"] = pd.DataFrame(
            {
                "scene_id": np.full(n, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n, visit.obs_idx, dtype=np.int64),
                "ra": grouped["ra"].to_numpy(dtype=np.float64),
                "dec": grouped["dec"].to_numpy(dtype=np.float64),
                "snr": grouped["flux_perfect"].to_numpy(dtype=np.float64) / 10.0,
            }
        )


def test_detection_draws_scalar_vs_array_obs_idx_and_multi_scene_duplicates() -> None:
    """Scalar and 1D obs_idx produce bit-identical draws and allow cross-scene duplicates."""
    sampler = _make_sampler()
    ci = np.array([10, -4, 10, 7], dtype=np.int64)
    cj = np.array([3, -8, 3, 0], dtype=np.int64)
    slot = np.array([0, 1, 0, 0], dtype=np.int64)

    draws_scalar = DetectionDraws(sampler, step_name="rel", obs_idx=2, key_coords=(ci, cj, slot))
    draws_array = DetectionDraws(
        sampler, step_name="rel", obs_idx=np.array([2, 2, 2, 2], dtype=np.int64), key_coords=(ci, cj, slot)
    )

    assert len(draws_scalar) == 4
    assert draws_scalar.step_name == "rel"
    assert draws_scalar.obs_idx == 2
    assert draws_scalar.sampler is sampler
    assert np.array_equal(draws_array.obs_idx, np.array([2, 2, 2, 2], dtype=np.int64))

    u_s, u_a = draws_scalar.uniform(), draws_array.uniform()
    n_s, n_a = draws_scalar.normal(), draws_array.normal()
    s_s, s_a = draws_scalar.seeds(), draws_array.seeds()

    assert u_s.dtype == np.float64 and u_s.shape == (4,)
    assert n_s.dtype == np.float64 and n_s.shape == (4,)
    assert s_s.dtype == np.uint64 and s_s.shape == (4,)
    assert np.array_equal(u_s, u_a) and np.array_equal(n_s, n_a) and np.array_equal(s_s, s_a)

    # Identical (obs_idx, cell_i, cell_j, slot) entries across singleton scenes match bit-for-bit.
    assert u_s[0] == u_s[2] and n_s[0] == n_s[2] and s_s[0] == s_s[2]
    assert u_s[0] != u_s[1]


def test_detection_draws_kind_and_subkey_independence_and_bijective_encoding() -> None:
    """Primitive kinds and subkeys are domain-separated with bijective collision-free encoding."""
    sampler = _make_sampler(seed=99)
    n = 10_000
    ci = np.arange(n, dtype=np.int64) - 5_000
    cj = np.zeros(n, dtype=np.int64)
    slot = np.zeros(n, dtype=np.int64)

    draws = DetectionDraws(sampler, step_name="reliability", obs_idx=0, key_coords=(ci, cj, slot))
    u, z = draws.uniform(), draws.normal()
    assert abs(float(np.corrcoef(u, z)[0, 1])) < 0.05
    assert not np.allclose(z, ndtri(u))
    assert not np.array_equal(draws.uniform("a"), draws.uniform("b"))
    assert not np.array_equal(draws.normal("a"), draws.normal("b"))
    assert not np.array_equal(draws.seeds("a"), draws.seeds("b"))

    # Bijective length-prefixed encoding prevents separator collisions across arbitrary strings.
    small_keys = (np.array([0, 1, -2], dtype=np.int64), np.array([3, -4, 5], dtype=np.int64))
    d_golden = DetectionDraws(sampler, step_name="a", obs_idx=1, key_coords=small_keys)
    assert np.array_equal(
        d_golden.uniform("b"), sampler._uniform("emulynx.vetting.u:1:a:1:b", 1, *small_keys)
    )
    assert np.array_equal(d_golden.normal("b"), sampler._normal("emulynx.vetting.n:1:a:1:b", 1, *small_keys))
    assert np.array_equal(d_golden.seeds("b"), sampler._seeds("emulynx.vetting.s:1:a:1:b", 1, *small_keys))

    pairs = [
        ("a", "b"),
        ("1:a:1:b", None),
        ("a.b", None),
        ("a:b", "c"),
        ("a", "b:c"),
        ("1:a", "b"),
        ("a", None),
    ]
    seen_u: list[np.ndarray] = []
    seen_n: list[np.ndarray] = []
    seen_s: list[np.ndarray] = []
    for step_name, subkey in pairs:
        d = DetectionDraws(sampler, step_name=step_name, obs_idx=1, key_coords=small_keys)
        u_vec, n_vec, s_vec = d.uniform(subkey), d.normal(subkey), d.seeds(subkey)
        assert all(not np.array_equal(u_vec, prev) for prev in seen_u)
        assert all(not np.array_equal(n_vec, prev) for prev in seen_n)
        assert all(not np.array_equal(s_vec, prev) for prev in seen_s)
        seen_u.append(u_vec)
        seen_n.append(n_vec)
        seen_s.append(s_vec)

    # Disjoint from core noise field and tabular reserved draw streams.
    assert VETTING_DRAW_NAME_PREFIX == "emulynx.vetting."
    d_tab = DetectionDraws(
        sampler,
        step_name="noise",
        obs_idx=1,
        key_coords=(small_keys[0], small_keys[1], np.zeros(3, dtype=np.int64)),
    )
    assert not np.array_equal(
        d_tab.normal(),
        sampler._normal(
            APERTURE_NOISE_DRAW_NAME, 1, small_keys[0], small_keys[1], np.zeros(3, dtype=np.int64)
        ),
    )
    d_img = DetectionDraws(sampler, step_name="noise", obs_idx=1, key_coords=small_keys)
    assert not np.array_equal(
        d_img.normal(), sampler._normal(NOISE_FIELD_DRAW_NAME, 1, small_keys[0], small_keys[1])
    )


def test_detection_draws_signed_tabular_vs_image_domain_separation() -> None:
    """Signed negative spatial keys work cleanly and 3-coord tabular differs from 2-coord image."""
    sampler = _make_sampler(seed=7)
    ci = np.array([-5, -1, 0, 7], dtype=np.int64)
    cj = np.array([-12, 3, -2, 0], dtype=np.int64)
    slot = np.array([0, 1, 0, 0], dtype=np.int64)

    d_tab = DetectionDraws(sampler, step_name="cut", obs_idx=4, key_coords=(ci, cj, slot))
    d_img = DetectionDraws(sampler, step_name="cut", obs_idx=4, key_coords=(ci, cj))

    assert np.all((d_tab.uniform() >= 0.0) & (d_tab.uniform() < 1.0))
    assert np.all((d_img.uniform() >= 0.0) & (d_img.uniform() < 1.0))
    # Even where slot == 0 (indices 0, 2, 3), arity n_coords separates tabular from image streams.
    assert not np.array_equal(d_tab.uniform()[[0, 2, 3]], d_img.uniform()[[0, 2, 3]])
    assert not np.array_equal(d_tab.seeds()[[0, 2, 3]], d_img.seeds()[[0, 2, 3]])


def test_detection_draws_permutation_slice_immutability_and_pickle() -> None:
    """Permutation, slicing, step rebinding, read-only immutability, and pickling hold."""
    sampler = _make_sampler(seed=42)
    ci = np.array([-10, 0, 5, 12], dtype=np.int64)
    cj = np.array([2, -3, 8, -1], dtype=np.int64)
    slot = np.array([0, 0, 1, 0], dtype=np.int64)
    obs = np.array([0, 1, 1, 3], dtype=np.int64)

    d_scalar = DetectionDraws(sampler, step_name="s1", obs_idx=5, key_coords=(ci, cj, slot))
    d_arr = DetectionDraws(sampler, step_name="s1", obs_idx=obs, key_coords=(ci, cj, slot))

    # Mutating caller input arrays after construction must not affect stored arrays.
    u_before = d_arr.uniform().copy()
    ci_mut, obs_mut = ci.copy(), obs.copy()
    d_isolated = DetectionDraws(sampler, step_name="s1", obs_idx=obs_mut, key_coords=(ci_mut, cj, slot))
    ci_mut[0] = 999
    obs_mut[0] = 999
    assert np.array_equal(d_isolated.uniform(), u_before)

    # Exact int64 bounds and pandas/Arrow Series inputs succeed cleanly.
    d_bounds = DetectionDraws(
        sampler,
        step_name="bounds",
        obs_idx=(1 << 63) - 1,
        key_coords=(np.array([-(1 << 63), (1 << 63) - 1], dtype=np.int64),),
    )
    assert len(d_bounds) == 2 and d_bounds.uniform().shape == (2,)
    d_seq = DetectionDraws(
        sampler,
        step_name="s1",
        obs_idx=obs.tolist(),
        key_coords=(
            ci.tolist(),
            pd.Series(cj, dtype=pd.Int64Dtype()),
            pd.Series(slot, dtype=pd.ArrowDtype(pa.int64())),
        ),
    )
    assert np.array_equal(d_seq.uniform(), u_before)

    # Row permutation preserves exact per-key values.
    perm = np.array([3, 1, 0, 2], dtype=np.int64)
    d_perm = DetectionDraws(
        sampler, step_name="s1", obs_idx=obs[perm], key_coords=(ci[perm], cj[perm], slot[perm])
    )
    assert np.array_equal(d_perm.uniform(), d_arr.uniform()[perm])
    assert np.array_equal(d_perm.normal(), d_arr.normal()[perm])
    assert np.array_equal(d_perm.seeds(), d_arr.seeds()[perm])

    # Slice with boolean masks, integer indices, and empty selectors on scalar and array obs_idx.
    mask = np.array([False, True, False, True], dtype=np.bool_)
    ds_mask, da_mask = d_scalar.slice(mask), d_arr.slice(mask)
    assert len(ds_mask) == 2 and ds_mask.obs_idx == 5
    assert np.array_equal(ds_mask.uniform(), d_scalar.uniform()[mask])
    assert np.array_equal(da_mask.obs_idx, obs[mask])
    assert np.array_equal(da_mask.uniform(), d_arr.uniform()[mask])
    for bool_sel in (
        [False, True, False, True],
        pd.Series([False, True, False, True], dtype=pd.BooleanDtype()),
        pd.Series([False, True, False, True], dtype=pd.ArrowDtype(pa.bool_())),
    ):
        assert np.array_equal(d_arr.slice(bool_sel).uniform(), d_arr.uniform()[mask])

    ds_idx = d_scalar.slice([3, 1])
    da_idx = d_arr.slice(np.array([3, 1], dtype=np.int64))
    assert np.array_equal(ds_idx.normal(), d_scalar.normal()[[3, 1]])
    assert np.array_equal(da_idx.seeds(), d_arr.seeds()[[3, 1]])
    assert np.array_equal(d_arr.slice(range(1, 3)).uniform(), d_arr.uniform()[[1, 2]])
    d_empty = d_arr.slice([])
    assert len(d_empty) == 0 and d_empty.uniform().shape == (0,) and d_empty.seeds().dtype == np.uint64

    # with_step_name preserves original, shares frozen arrays without copying, and binds new step.
    d_rebound = d_arr.with_step_name("s2")
    assert d_arr.step_name == "s1" and d_rebound.step_name == "s2"
    assert d_rebound.key_coords[0] is d_arr.key_coords[0]
    assert not np.array_equal(d_arr.uniform(), d_rebound.uniform())

    # Owned read-only immutability preserved across slicing, rebinding, and pickle round-trip.
    d_unpickled = pickle.loads(pickle.dumps(d_arr))
    assert np.array_equal(d_unpickled.uniform(), d_arr.uniform())
    for handle in (d_arr, da_mask, da_idx, d_rebound, d_unpickled):
        assert handle.key_coords[0].flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            handle.key_coords[0][0] = 99
        obs_view = handle.obs_idx
        assert isinstance(obs_view, np.ndarray) and obs_view.flags.writeable is False
    assert d_scalar.key_coords[0].flags.writeable is False

    # Zero-length construction.
    d_zero = DetectionDraws(
        sampler,
        step_name="empty",
        obs_idx=0,
        key_coords=(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
    )
    assert len(d_zero) == 0 and d_zero.uniform().shape == (0,) and d_zero.normal().shape == (0,)
    assert d_zero.seeds().shape == (0,) and d_zero.key_coords[0].flags.writeable is False

    # Invalid slice selectors rejected cleanly (one case per real hazard).
    for bad_sel, exc_cls in (
        ([-1], ValueError),
        ([4], ValueError),
        (np.array([True, False], dtype=np.bool_), ValueError),
        (np.zeros((2, 2), dtype=np.int64), ValueError),
        (pd.Series([True, pd.NA, False, True], dtype=pd.BooleanDtype()), ValueError),
        (pd.Series([0, pd.NA], dtype=pd.Int64Dtype()), ValueError),
        ([True, 1], TypeError),
        ("01", TypeError),
        (np.array([0.0, 1.0], dtype=np.float64), TypeError),
        (pd.Series([0, 1 << 63], dtype=pd.UInt64Dtype()), OverflowError),
    ):
        with pytest.raises(exc_cls):
            d_scalar.slice(bad_sel)  # type: ignore[arg-type]


def test_detection_draws_validation_errors() -> None:
    """DetectionDraws rejects invalid sampler, identifiers, coords, obs_idx, and overflow."""
    sampler = _make_sampler()
    ok = (np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64))

    with pytest.raises(TypeError):
        DetectionDraws("not_a_sampler", step_name="s", obs_idx=0, key_coords=ok)  # type: ignore[arg-type]
    d_ok = DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=ok)
    for bad_id in ("", "  ", " lead", "trail ", 123):
        with pytest.raises(ValueError):
            DetectionDraws(sampler, step_name=bad_id, obs_idx=0, key_coords=ok)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            d_ok.uniform(bad_id)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            d_ok.with_step_name(bad_id)  # type: ignore[arg-type]

    for bad_coords, exc_cls in (
        ((), ValueError),
        ("ab", TypeError),
        ((np.zeros((2, 2), dtype=np.int64),), ValueError),
        ((np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64)), ValueError),
        ((np.array([True, False]),), TypeError),
        ((np.array([1.0, 2.0]),), TypeError),
        ((pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),), ValueError),
        ((np.array([1 << 63, 0], dtype=np.uint64),), OverflowError),
    ):
        with pytest.raises(exc_cls):
            DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=bad_coords)  # type: ignore[arg-type]

    for bad_obs, exc_cls in (
        (-1, ValueError),
        (np.array([0, -1], dtype=np.int64), ValueError),
        (np.array([0, 1, 2], dtype=np.int64), ValueError),
        (True, TypeError),
        (1.5, TypeError),
        (pd.Series([0, pd.NA], dtype=pd.Int64Dtype()), ValueError),
        (1 << 63, OverflowError),
    ):
        with pytest.raises(exc_cls):
            DetectionDraws(sampler, step_name="s", obs_idx=bad_obs, key_coords=ok)  # type: ignore[arg-type]


def test_constant_vetting_model_score_mode_and_validation(simple_survey_info: SurveyInfo) -> None:
    """ConstantVettingModel score mode defaults to 1.0, accepts finite floats, and validates inputs."""
    assert issubclass(ConstantVettingModel, VettingModel)
    with pytest.raises(TypeError):
        VettingModel()  # type: ignore[abstract]
    default_m = ConstantVettingModel()
    assert default_m.score == 1.0 and default_m.pass_rate is None
    assert default_m.output_dtype == np.dtype(np.float64) and default_m.required_features == ()
    assert repr(default_m) == "ConstantVettingModel(score=1.0)"
    default_m.check_compatibility(simple_survey_info)

    sampler = _make_sampler()
    draws = DetectionDraws(
        sampler, step_name="score_step", obs_idx=0, key_coords=(np.array([0, 1, 2], dtype=np.int64),)
    )
    feats = pd.DataFrame(index=pd.RangeIndex(3))
    out = default_m.evaluate(feats, draws)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64
    assert np.array_equal(out, np.array([1.0, 1.0, 1.0], dtype=np.float64))

    # Zero-row evaluation and negative/unbounded finite scores.
    neg_m = ConstantVettingModel(-3.5)
    zero_draws = DetectionDraws(
        sampler, step_name="score_step", obs_idx=0, key_coords=(np.empty(0, dtype=np.int64),)
    )
    zero_out = neg_m.evaluate(pd.DataFrame(index=pd.RangeIndex(0)), zero_draws)
    assert zero_out.shape == (0,) and zero_out.dtype == np.float64
    assert np.array_equal(ConstantVettingModel(125.0).evaluate(feats, draws), np.full(3, 125.0))
    assert np.array_equal(ConstantVettingModel(0.0).evaluate(feats, draws), np.zeros(3))

    with pytest.raises(ValueError):
        ConstantVettingModel(0.5, pass_rate=0.5)
    for bad_score in (float("nan"), float("inf"), float("-inf"), True, np.bool_(True), "1.0"):
        with pytest.raises(ValueError):
            ConstantVettingModel(bad_score)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        default_m.evaluate([1, 2, 3], draws)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        default_m.evaluate(feats, "not_draws")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        default_m.evaluate(pd.DataFrame(index=pd.RangeIndex(2)), draws)


def test_constant_vetting_model_pass_rate_oracle_and_pickle() -> None:
    """ConstantVettingModel pass_rate mode satisfies exact endpoints, binomial rate, and pickling."""
    sampler = _make_sampler(seed=2026)
    n = 20_000
    draws = DetectionDraws(
        sampler,
        step_name="bernoulli",
        obs_idx=0,
        key_coords=(np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int64)),
    )
    feats = pd.DataFrame(index=pd.RangeIndex(n))

    m0, m1, mp = (
        ConstantVettingModel(pass_rate=0.0),
        ConstantVettingModel(pass_rate=1.0),
        ConstantVettingModel(pass_rate=0.35),
    )
    assert m0.score is None and m0.pass_rate == 0.0 and m0.output_dtype == pd.BooleanDtype()
    assert m1.pass_rate == 1.0 and mp.pass_rate == 0.35

    out0, out1, outp = m0.evaluate(feats, draws), m1.evaluate(feats, draws), mp.evaluate(feats, draws)
    assert isinstance(out0, pd.Series) and out0.dtype == pd.BooleanDtype()
    assert out0.index.equals(feats.index) and not bool(out0.any()) and bool(out1.all())
    assert isinstance(outp, pd.Series)
    expected_p = pd.Series(draws.uniform() < 0.35, index=feats.index, dtype=pd.BooleanDtype())
    assert outp.equals(expected_p) and repr(mp) == "ConstantVettingModel(pass_rate=0.35)"
    rate = float(outp.to_numpy(dtype=np.bool_).mean())
    assert abs(rate - 0.35) < 4.0 * math.sqrt(0.35 * 0.65 / n)

    custom_idx = pd.Index([10, 20, 30])
    out_custom = mp.evaluate(pd.DataFrame(index=custom_idx), draws.slice([0, 1, 2]))
    assert isinstance(out_custom, pd.Series) and out_custom.dtype == pd.BooleanDtype()
    assert out_custom.index.equals(custom_idx)
    out_zero = mp.evaluate(pd.DataFrame(index=pd.RangeIndex(0)), draws.slice([]))
    assert isinstance(out_zero, pd.Series) and out_zero.dtype == pd.BooleanDtype() and len(out_zero) == 0

    for bad_rate in (-0.01, 1.01, float("nan"), float("inf"), True, np.bool_(False), "0.5"):
        with pytest.raises(ValueError):
            ConstantVettingModel(pass_rate=bad_rate)  # type: ignore[arg-type]

    m_score_rt = pickle.loads(pickle.dumps(ConstantVettingModel(0.75)))
    m_rate_rt = pickle.loads(pickle.dumps(mp))
    assert m_score_rt.score == 0.75 and m_score_rt.pass_rate is None
    assert m_rate_rt.pass_rate == 0.35 and m_rate_rt.score is None
    rt_vals = m_rate_rt.evaluate(feats.iloc[:10], draws.slice(np.arange(10)))
    assert isinstance(rt_vals, pd.Series)
    assert np.array_equal(rt_vals.to_numpy(dtype=np.bool_), outp.iloc[:10].to_numpy(dtype=np.bool_))


def test_vetting_step_construction_defaults_and_validation() -> None:
    """VettingStep validates name, model, column, action, min_score, and subclass overrides."""
    s_default = VettingStep("quality", ConstantVettingModel(0.8), min_score=0.5)
    assert s_default.name == "quality" and s_default.column == "quality"
    assert s_default.column_spec == ColumnSpec("quality", "detection", np.float64)
    assert s_default.action == "filter" and s_default.min_score == 0.5 and s_default.feature_columns == ()

    s_sep = VettingStep("reliability", ConstantVettingModel(1.0), column="vet_score", min_score=0.5)
    assert s_sep.name == "reliability" and s_sep.column == "vet_score"
    s_rec = VettingStep("rec_only", ConstantVettingModel(0.2), action="record")
    assert s_rec.action == "record" and s_rec.min_score is None
    s_bool = VettingStep("pass_cut", ConstantVettingModel(pass_rate=0.5), action="filter")
    assert s_bool.column_spec == ColumnSpec("pass_cut", "detection", pd.BooleanDtype())
    assert s_bool.min_score is None
    s_custom = _CustomFilterStep("tag_filter", _StubModel(pd.StringDtype()), action="filter")
    assert s_custom.action == "filter" and s_custom.min_score is None

    for bad_col in ("truth_id", "class_label", "object_id", "snr", "flux", "_priv"):
        with pytest.raises(ValueError):
            VettingStep("ok_name", ConstantVettingModel(1.0), column=bad_col, min_score=0.5)
    with pytest.raises(TypeError):
        VettingStep("bad_model", "not_a_model", min_score=0.5)  # type: ignore[arg-type]
    for kwargs in (
        {"action": "drop", "min_score": 0.5},
        {"min_score": 0.5, "feature_columns": "snr"},
        {"action": "record", "min_score": 0.5},
        {"action": "filter"},
    ):
        with pytest.raises(ValueError):
            VettingStep("bad", ConstantVettingModel(1.0), **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VettingStep("bool_min", ConstantVettingModel(pass_rate=0.5), action="filter", min_score=0.5)
    with pytest.raises(ValueError):
        VettingStep("str_min", _StubModel(pd.StringDtype()), action="filter", min_score=0.5)
    for bad_min in (True, np.bool_(True), float("nan"), float("inf"), float("-inf"), "0.5"):
        with pytest.raises(ValueError):
            VettingStep("bad_min", ConstantVettingModel(1.0), min_score=bad_min)  # type: ignore[arg-type]


def test_vetting_step_required_features_auto_wiring_vs_custom_extract() -> None:
    """Base VettingStep auto-wires required_features while custom extract_features subclasses opt out."""
    m_req = _StubModel(np.float64, required=("snr", "ixx"))
    step_auto = VettingStep("auto_feat", m_req, min_score=0.0)
    assert step_auto.feature_columns == ("snr", "ixx")
    assert step_auto.reads_columns == {"detections": ("snr", "ixx")}
    assert VettingStep.reads_columns == {}

    step_explicit = VettingStep("exp_feat", m_req, min_score=0.0, feature_columns=("snr", "ixx", "snr"))
    assert step_explicit.feature_columns == ("snr", "ixx")
    assert step_explicit.reads_columns == {"detections": ("snr", "ixx")}
    with pytest.raises(ValueError, match="ixx"):
        VettingStep("missing_req", m_req, min_score=0.0, feature_columns=("snr",))

    m_syn = _StubModel(np.float64, required=("seeing", "band"))
    step_syn = _SynthesizedFeatureStep("syn", m_syn, min_score=0.0)
    assert step_syn.feature_columns == () and step_syn.reads == ("components",)
    assert step_syn.reads_columns == {"detections": ("snr",)}
    assert step_syn.reads_columns is not _SynthesizedFeatureStep.reads_columns


def test_vetting_step_filter_mask_float_bool_and_exact_64bit_int(run_vet: Callable[..., Any]) -> None:
    """VettingStep.filter_mask handles float NaN/inf, bool NA, and exact 64-bit integer thresholds."""
    det = pd.DataFrame({"ra": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})

    s_flt = VettingStep("flt", ConstantVettingModel(1.0), min_score=0.5)
    flt_vals = pd.Series([0.5, 0.4999999, 1.0, float("nan"), float("inf"), float("-inf")], dtype=np.float64)
    assert np.array_equal(
        s_flt.filter_mask(flt_vals, det), np.array([True, False, True, False, False, False])
    )
    with pytest.raises(ValueError, match="min_score"):
        _HookStep("sup", action="filter").filter_mask(flt_vals, det)

    s_bool = VettingStep("bl", ConstantVettingModel(pass_rate=0.5))
    bool_vals = pd.Series([True, False, pd.NA, True], dtype=pd.BooleanDtype())
    assert np.array_equal(s_bool.filter_mask(bool_vals, det.iloc[:4]), np.array([True, False, False, True]))

    # Exact 64-bit integer precision: 2**53 vs 2**53 + 1 (signed) and > 2**63 (unsigned) for pandas & Arrow,
    # plus pd.NA rejection, fractional min_score=1.5 ceiling, and out-of-range thresholds.
    det4 = _make_tab_det(4)
    for dt, base in (
        (pd.Int64Dtype(), 1 << 53),
        (pd.ArrowDtype(pa.int64()), 1 << 53),
        (pd.UInt64Dtype(), (1 << 63) + 10),
        (pd.ArrowDtype(pa.uint64()), (1 << 63) + 10),
    ):
        step = VettingStep(
            "i_exact", _StubModel(dt, payload=[base, base + 1, base + 2, None]), min_score=base + 1
        )
        assert isinstance(step.min_score, int) and step.min_score == base + 1
        assert run_vet(VettingStage([step]), det4)["i_exact"].tolist() == [base + 1, base + 2]

    out_frac = run_vet(
        VettingStage(
            [
                VettingStep(
                    "i_frac", _StubModel(pd.ArrowDtype(pa.int64()), payload=[0, 1, 2, None]), min_score=1.5
                )
            ]
        ),
        det4,
    )
    assert out_frac["i_frac"].tolist() == [2]

    vals_i64 = pd.Series([1 << 53, (1 << 53) + 1, pd.NA], dtype=pd.Int64Dtype())
    assert np.array_equal(
        VettingStep("i_hi", _StubModel(pd.Int64Dtype()), min_score=1 << 70).filter_mask(
            vals_i64, det.iloc[:3]
        ),
        np.array([False, False, False]),
    )
    assert np.array_equal(
        VettingStep("i_lo", _StubModel(pd.Int64Dtype()), min_score=-(1 << 70)).filter_mask(
            vals_i64, det.iloc[:3]
        ),
        np.array([True, True, False]),
    )


def test_vetting_stage_output_coercion_and_filter_mask_validation(run_vet: Callable[..., Any]) -> None:
    """VettingStage enforces strict model output typing, integer bounds, index alignment, and bool masks."""
    det2 = _make_tab_det(2)
    coerce_err = (TypeError, ValueError, OverflowError)

    def _run_model(dtype: Any, payload: Any) -> pd.DataFrame:
        step = VettingStep("out_step", _StubModel(dtype, payload=payload), column="out_col", action="record")
        return run_vet(VettingStage([step]), det2)

    # Boolean outputs (pandas & Arrow) accept bool/None/pd.NA and reject floats (incl. NaN), ints, strings.
    all_nan_f64 = pd.Series([np.nan, np.nan], dtype=np.float64)
    for bool_dt in (pd.BooleanDtype(), pd.ArrowDtype(pa.bool_())):
        for valid_bool in ([True, None], [True, pd.NA]):
            out_b = _run_model(bool_dt, valid_bool)
            assert out_b["out_col"].dtype == bool_dt and bool(out_b["out_col"].iloc[0]) is True
            assert pd.isna(out_b["out_col"].iloc[1])
        for bad_bool in (
            [0.5, 1.0],
            [float("nan"), True],
            pd.Series([np.nan, True], dtype=object),
            all_nan_f64,
            [1, 0],
            ["True", "False"],
            np.array([1, 0]),
        ):
            with pytest.raises(coerce_err, match="out_step.*out_col"):
                _run_model(bool_dt, bad_bool)

    # Integer outputs (pandas & Arrow) accept int/None/pd.NA and reject bools, floats/NaN, strings, overflow.
    for int_dt in (pd.Int64Dtype(), pd.ArrowDtype(pa.int64())):
        for valid_int in ([5, None], [5, pd.NA]):
            out_i = _run_model(int_dt, valid_int)
            assert int(out_i["out_col"].iloc[0]) == 5 and pd.isna(out_i["out_col"].iloc[1])
        for bad_int in (
            [True, False],
            [1.9, 2.0],
            [1.0, 2.0],
            [np.nan, 1],
            pd.Series([np.nan, 1], dtype=object),
            all_nan_f64,
            ["1", "2"],
            np.array([1.9, 2.0]),
            [1 << 63, 0],
        ):
            with pytest.raises(coerce_err, match="out_step.*out_col"):
                _run_model(int_dt, bad_int)
    for uint_dt in (pd.UInt64Dtype(), pd.ArrowDtype(pa.uint64())):
        with pytest.raises(coerce_err, match="out_step.*out_col"):
            _run_model(uint_dt, [-1, 0])

    # Float output accepts int/None and rejects bools and strings.
    out_f = _run_model(np.float64, [1, None])
    assert float(out_f["out_col"].iloc[0]) == 1.0 and math.isnan(float(out_f["out_col"].iloc[1]))
    for bad_flt in ([True, False], np.array([True, False]), ["1.5", "2.5"]):
        with pytest.raises(coerce_err, match="out_step.*out_col"):
            _run_model(np.float64, bad_flt)

    # Integer index alignment accepted; shuffled/shifted/bool/float indexes and bad shapes/scalars rejected.
    out_int_idx = _run_model(np.float64, pd.Series([1.0, 2.0], index=pd.Index([0, 1], dtype=np.int64)))
    assert out_int_idx["out_col"].tolist() == [1.0, 2.0]
    for bad_index in (pd.Index([1, 0]), pd.Index([1, 2]), pd.Index([False, True]), pd.Index([0.0, 1.0])):
        with pytest.raises(ValueError, match="index"):
            _run_model(np.float64, pd.Series([1.0, 2.0], index=bad_index))
    with pytest.raises(ValueError):
        _run_model(np.float64, np.array([1.0]))
    with pytest.raises(ValueError):
        _run_model(np.float64, np.zeros((2, 1)))
    with pytest.raises(TypeError):
        _run_model(np.float64, 1.0)

    # Custom filter_mask validation: accepts integer-indexed bool Series, rejects null/non-bool/bad index.
    def _mask_step(payload: Any) -> VettingStep:
        return _HookStep("m", action="filter", min_score=0.5, filter_fn=lambda _v, _d: payload)

    out_m = run_vet(
        VettingStage(
            [
                _mask_step(
                    pd.Series([True, False], index=pd.Index([0, 1], dtype=np.int64), dtype=pd.BooleanDtype())
                )
            ]
        ),
        det2,
    )
    assert len(out_m) == 1

    for bad_mask, exc_cls, match in (
        (pd.Series([True, False], index=pd.Index([False, True])), ValueError, "index"),
        (pd.Series([True, False], index=pd.Index([1, 0])), ValueError, "index"),
        (np.array([True]), ValueError, "length"),
        (pd.Series([True, pd.NA], dtype=pd.BooleanDtype()), TypeError, "must not contain null"),
        (pd.Series([1, 0], dtype=np.int64), TypeError, "must be boolean"),
        (np.array([1, 0], dtype=np.int64), TypeError, "boolean"),
        ([True, None], TypeError, "boolean"),
        ([1, 0], TypeError, "boolean"),
    ):
        with pytest.raises(exc_cls, match=match):
            run_vet(VettingStage([_mask_step(bad_mask)]), det2)


def test_vetting_step_pickle_and_check_compatibility_delegation(simple_survey_info: SurveyInfo) -> None:
    """VettingStep pickles cleanly and delegates check_compatibility to its model."""
    m_ok = _StubModel(np.float64, required=("snr",))
    step = VettingStep("s_compat", m_ok, column="c_compat", min_score=0.25)
    step.check_compatibility(simple_survey_info, stamp_size=51)
    assert m_ok.compat_calls == 1 and "s_compat" in repr(step) and "c_compat" in repr(step)

    step_rt = pickle.loads(pickle.dumps(step))
    assert step_rt.name == "s_compat" and step_rt.column == "c_compat" and step_rt.min_score == 0.25
    assert step_rt.feature_columns == ("snr",)

    step_bad = VettingStep("s_bad", _StubModel(np.float64, compat_error="missing band"), min_score=0.0)
    with pytest.raises(CompatibilityError, match="missing band"):
        step_bad.check_compatibility(simple_survey_info)


def test_vetting_stage_init_aggregation_and_validation(simple_survey_info: SurveyInfo) -> None:
    """VettingStage aggregates step metadata, handles intra-stage chaining, and validates errors."""
    assert issubclass(VettingStage, BaseVettingStage)
    empty_st = VettingStage()
    assert empty_st.steps == () and empty_st.reads == ("detections",) and empty_st.writes == ("detections",)
    assert empty_st.provides_columns == {} and empty_st.columns == () and empty_st.reads_columns == {}

    class _StepWithMeta(VettingStep):
        reads: tuple[str, ...] = ("components",)
        params: Mapping[str, tuple[str, ...]] = {"SNIa": ("host.z",)}
        group_invariant_params: Mapping[str, tuple[str, ...]] = {"glSNIa": ("lens.ra",)}

    s1 = _StepWithMeta("step1", ConstantVettingModel(0.9), column="c1", action="record")
    s2 = VettingStep(
        "step2", ConstantVettingModel(0.8), column="c2", min_score=0.5, feature_columns=("snr", "c1")
    )
    stage = VettingStage([s1, s2])
    assert stage.steps == (s1, s2) and stage.reads == ("detections", "components")
    assert stage.columns == (s1.column_spec, s2.column_spec)
    assert stage.reads_columns == {"detections": ("snr",)}
    assert stage.params == {"SNIa": ("host.z",)}
    assert stage.group_invariant_params == {"glSNIa": ("lens.ra",)}
    assert VettingStage([s2, s1]).reads_columns == {"detections": ("snr", "c1")}

    m_cnt = _StubModel(np.float64)
    st_c = VettingStage([VettingStep("chk", m_cnt, action="record")])
    st_c.check_compatibility(simple_survey_info, stamp_size=51)
    assert m_cnt.compat_calls == 1
    with pytest.raises(CompatibilityError):
        st_c.check_compatibility("not_survey_info")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        VettingStage("not_a_list")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        VettingStage([ConstantVettingModel(1.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Duplicate"):
        VettingStage(
            [
                VettingStep("dup", ConstantVettingModel(1.0), column="c1", action="record"),
                VettingStep("dup", ConstantVettingModel(1.0), column="c2", action="record"),
            ]
        )
    with pytest.raises(ValueError, match="Duplicate"):
        VettingStage(
            [
                VettingStep("a", ConstantVettingModel(1.0), column="same", action="record"),
                VettingStep("b", ConstantVettingModel(1.0), column="same", action="record"),
            ]
        )

    for attr, bad_val, match in (
        ("reads", "components", None),
        ("reads_columns", {"detections": "snr"}, None),
        ("params", {"SN": "host.z"}, None),
        ("reads_columns", {"components": ("ra",)}, "components"),
    ):
        step = VettingStep("bad_s", ConstantVettingModel(1.0), action="record")
        setattr(step, attr, bad_val)
        with pytest.raises(ValueError, match=match):
            VettingStage([step])

    bad_hist_step = VettingStep("bh", ConstantVettingModel(1.0), action="record")
    bad_hist_step.reads = ("history",)
    bad_hist_step.reads_columns = {"history": ("snr",)}
    with pytest.raises(ValueError, match="history"):
        VettingStage([bad_hist_step])


def test_vetting_stage_filter_vs_record_and_step_ordering(run_vet: Callable[..., Any]) -> None:
    """VettingStage enforces filter vs record, step ordering, index normalization, and collisions."""
    base_det = _make_tab_det(
        6, snr=np.array([10.0, 0.2, float("nan"), float("inf"), float("-inf"), 0.5], dtype=np.float64)
    )
    base_det.index = pd.Index([2, 5, 9, 11, 13, 17])

    # Empty VettingStage preserves detections cleanly with reset RangeIndex.
    out_empty = run_vet(VettingStage(), base_det)
    assert len(out_empty) == 6 and out_empty.index.equals(pd.RangeIndex(6))

    # work.visit is None raises CompatibilityError; non-DataFrame raises TypeError.
    with pytest.raises(CompatibilityError):
        run_vet(VettingStage(), base_det, visit=None)
    with pytest.raises(TypeError):
        run_vet(VettingStage(), "bad_table")

    # Record standalone preserves all 6 rows (including NaN, +inf, -inf); chained filter drops them.
    s_rec = VettingStep("rec", _ColumnScoreModel("snr"), column="rec_snr", action="record")
    out_rec = run_vet(VettingStage([s_rec]), base_det)
    assert len(out_rec) == 6 and out_rec.index.equals(pd.RangeIndex(6))
    rec_vals = out_rec["rec_snr"].to_numpy(dtype=np.float64)
    assert np.array_equal(rec_vals, base_det["snr"].to_numpy(dtype=np.float64), equal_nan=True)
    assert np.isnan(rec_vals[2]) and np.isposinf(rec_vals[3]) and np.isneginf(rec_vals[4])

    s_flt = VettingStep("flt", _ColumnScoreModel("rec_snr"), column="flt_snr", action="filter", min_score=0.5)
    out_rf = run_vet(VettingStage([s_rec, s_flt]), base_det)
    assert len(out_rf) == 2 and out_rf.index.equals(pd.RangeIndex(2))
    assert np.array_equal(out_rf["flt_snr"].to_numpy(dtype=np.float64), np.array([10.0, 0.5]))

    # Custom filter_mask subclass without min_score executes cleanly through VettingStage.run.
    out_cf = run_vet(
        VettingStage(
            [
                _CustomFilterStep(
                    "tag_cut",
                    _StubModel(pd.StringDtype(), payload=["good" if i % 2 == 0 else "bad" for i in range(6)]),
                    action="filter",
                )
            ]
        ),
        base_det,
    )
    assert len(out_cf) == 3 and all(out_cf["tag_cut"] == "good")

    # Pre-existing output column collision raises ValueError on both non-empty and 0-row frames.
    colliding = base_det.copy()
    colliding["dup_out"] = 1.0
    col_stage = VettingStage([VettingStep("s", ConstantVettingModel(1.0), column="dup_out", action="record")])
    for frame in (colliding, colliding.iloc[:0]):
        with pytest.raises(ValueError, match="dup_out"):
            run_vet(col_stage, frame)


def test_vetting_stage_zero_row_and_none_preserve_lazy_on_demand(run_vet: Callable[..., Any]) -> None:
    """None and 0-row detections attach typed columns without triggering on_demand producers."""
    for initial in (None, empty_detections_frame()):
        lazy = _LazyProd()
        s1 = _HookStep("s_flt", ConstantVettingModel(1.0), column="f_col", reads=("lazy_prod",))
        s2 = _HookStep("s_bool", ConstantVettingModel(pass_rate=0.5), column="b_col")
        out = run_vet(VettingStage([s1, s2]), initial, lazy_stage=("lazy_prod", lazy))
        assert len(out) == 0 and lazy.calls == 0 and s1.extract_calls == 0 and s2.extract_calls == 0
        assert out["f_col"].dtype == np.float64 and out["b_col"].dtype == pd.BooleanDtype()


def test_vetting_stage_step_workspace_isolation(run_vet: Callable[..., Any]) -> None:
    """Steps see only declared reads, get read-only auxiliary arrays, and cannot corrupt detections."""
    det = _make_tab_det(2, snr=np.array([8.0, 9.0]))

    # 1. Sibling product read isolation: Step 1 declares sib_prod; Step 2 does not -> WorkspaceAccessError.
    s_owner = _HookStep("owner", ConstantVettingModel(1.0), column="c0", reads=("sib_prod",))
    s_thief = _HookStep("thief", extract_fn=lambda w, d: (w["sib_prod"], pd.DataFrame(index=d.index))[1])
    with pytest.raises(WorkspaceAccessError, match="sib_prod"):
        run_vet(VettingStage([s_owner, s_thief]), det, products={"sib_prod": "secret"})

    # 2. Reading detections, writing products, deferring payloads, or adding nested rows fails.
    def _write_det(w: Any, d: pd.DataFrame) -> pd.DataFrame:
        w["detections"] = d
        return pd.DataFrame(index=d.index)

    for fn in (
        lambda w, d: (w["detections"], pd.DataFrame(index=d.index))[1],
        _write_det,
        lambda w, d: (w.defer_payload("k", None, None), pd.DataFrame(index=d.index))[1],
        lambda w, d: (w.add_nested_rows("t", []), pd.DataFrame(index=d.index))[1],
    ):
        with pytest.raises(WorkspaceAccessError):
            run_vet(VettingStage([_HookStep("b", extract_fn=fn)]), det)

    # 3. Mutating detections/values/Series copies leaves originals untouched (with zero warnings),
    #    aux ndarray is read-only, and integer-dtype index pd.Index([0, 1], int64) is accepted.
    def _mut_extract(w: Any, d: pd.DataFrame) -> pd.DataFrame:
        d.loc[:, "snr"] = -999.0
        aux = w["sib_prod"]
        assert isinstance(aux, np.ndarray) and aux.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            aux[0] = -1.0
        aux_ser = w["sib_series"]
        assert isinstance(aux_ser, pd.Series)
        aux_ser.iloc[0] = -777.0
        return pd.DataFrame(index=pd.Index([0, 1], dtype=np.int64))

    def _mut_filter(values: pd.Series, d: pd.DataFrame) -> NDArray[np.bool_]:
        values.iloc[0] = -999.0
        d.loc[:, "snr"] = -888.0
        return np.ones(len(d), dtype=np.bool_)

    aux_arr = np.array([1.0, 2.0], dtype=np.float64)
    aux_ser = pd.Series([3.0, 4.0], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_mut = run_vet(
            VettingStage(
                [
                    _HookStep(
                        "m",
                        action="filter",
                        min_score=0.5,
                        reads=("sib_prod", "sib_series"),
                        extract_fn=_mut_extract,
                        filter_fn=_mut_filter,
                    )
                ]
            ),
            det,
            products={"sib_prod": aux_arr, "sib_series": aux_ser},
        )
    assert np.array_equal(out_mut["snr"].to_numpy(), np.array([8.0, 9.0]))
    assert np.array_equal(out_mut["m"].to_numpy(dtype=np.float64), np.array([1.0, 1.0]))
    assert np.array_equal(aux_arr, np.array([1.0, 2.0]))
    assert np.array_equal(aux_ser.to_numpy(), np.array([3.0, 4.0]))

    # 4. Bad index, non-DataFrame, wrong-length, and missing required_features fail.
    def _bad_idx_fn(idx: pd.Index) -> Callable[[Any, pd.DataFrame], pd.DataFrame]:
        return lambda _w, d: pd.DataFrame({"snr": d["snr"].to_numpy()}, index=idx)

    for bad_idx in (pd.Index([1, 0]), pd.Index([False, True]), pd.Index([0.0, 1.0])):
        with pytest.raises(ValueError, match="index"):
            run_vet(VettingStage([_HookStep("bi", extract_fn=_bad_idx_fn(bad_idx))]), det)

    for step_bad, exc_cls, match in (
        (_HookStep("ndf", extract_fn=lambda _w, _d: {"snr": [1.0, 2.0]}), TypeError, "DataFrame"),
        (
            _HookStep("wl", extract_fn=lambda _w, d: pd.DataFrame(index=pd.RangeIndex(len(d) - 1))),
            ValueError,
            "rows",
        ),
        (
            _HookStep("mr", _StubModel(np.float64, required=("need_me",))),
            ValueError,
            "need_me",
        ),
    ):
        with pytest.raises(exc_cls, match=match):
            run_vet(VettingStage([step_bad]), det)


def test_vetting_stage_keyed_per_detection_step_independence_oracle(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    run_vet: Callable[..., Any],
) -> None:
    """Adding/reordering steps, dropping colliding siblings, and row shuffling leave draws bit-identical."""
    det = pd.DataFrame(
        {
            "scene_id": np.zeros(5, dtype=np.int64),
            "obs_idx": np.zeros(5, dtype=np.int64),
            "ra": np.array([180.0, 180.00001, 180.001, 179.999, 179.998]),
            "dec": np.array([0.0, 0.0, 0.001, -0.001, -0.002]),
            "snr": np.array([1.0, 10.0, 12.0, 15.0, 20.0]),  # row 0 (slot=0) dropped by snr>=5 cut
            "_draw_cell_i": np.array([0, 0, 5, -3, -7], dtype=np.int64),  # rows 0 & 1 collide in cell (0,0)
            "_draw_cell_j": np.array([0, 0, 2, -4, -1], dtype=np.int64),
            "_draw_slot": np.array([0, 1, 0, 0, 0], dtype=np.int64),
            "tag": ["d0", "d1", "d2", "d3", "d4"],
        }
    )

    step_norm = VettingStep(
        "target_norm", _StubModel(np.float64, draw_kind="normal"), column="z_draw", action="record"
    )
    step_seed = VettingStep(
        "target_seed", _StubModel(pd.UInt64Dtype(), draw_kind="seeds"), column="s_draw", action="record"
    )
    step_bern = VettingStep(
        "target_bern", ConstantVettingModel(pass_rate=0.5), column="b_draw", action="record"
    )
    step_other = VettingStep(
        "other_rec", ConstantVettingModel(pass_rate=0.5), column="o_draw", action="record"
    )
    step_drop_d0 = VettingStep(
        "drop_d0", _ColumnScoreModel("snr"), column="snr_cut", action="filter", min_score=5.0
    )

    ref = run_vet(VettingStage([step_norm, step_seed, step_bern]), det, seed=777).set_index("tag")
    variants = (
        run_vet(VettingStage([step_other, step_norm, step_seed, step_bern]), det, seed=777).set_index("tag"),
        run_vet(VettingStage([step_norm, step_seed, step_bern, step_other]), det, seed=777).set_index("tag"),
        run_vet(VettingStage([step_bern, step_norm, step_seed]), det, seed=777).set_index("tag"),
        run_vet(VettingStage([step_drop_d0, step_norm, step_seed, step_bern]), det, seed=777).set_index(
            "tag"
        ),
        run_vet(
            VettingStage([step_norm, step_seed, step_bern]),
            det.iloc[[4, 1, 3, 0, 2]].reset_index(drop=True),
            seed=777,
        ).set_index("tag"),
    )
    surviving = ["d1", "d2", "d3", "d4"]
    for variant in variants:
        for col in ("z_draw", "s_draw", "b_draw"):
            assert variant.loc[surviving, col].equals(ref.loc[surviving, col])

    # Two chained VettingStages with distinct step names yield independent Bernoulli draws (~25% retention).
    n = 4_000
    many = _make_tab_det(n, _draw_cell_i=np.arange(n, dtype=np.int64) - 2_000)
    w_chain = make_workspace(
        survey_info=simple_survey_info, visit=_default_visit(simple_survey_info), seed=888
    )
    w_chain._products["detections"] = many
    run_stage_in_workspace(
        w_chain, VettingStage([VettingStep("cut_a", ConstantVettingModel(pass_rate=0.5), column="pa")]), 1
    )
    run_stage_in_workspace(
        w_chain, VettingStage([VettingStep("cut_b", ConstantVettingModel(pass_rate=0.5), column="pb")]), 2
    )
    out_chain = w_chain._get_internal("detections")
    assert abs(len(out_chain) / n - 0.25) < 4.0 * math.sqrt(0.25 * 0.75 / n)


def test_vetting_stage_image_keys_and_keyless_fallback(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    run_vet: Callable[..., Any],
) -> None:
    """Image _peak_px_* keys, negative coords, key validation, and keyless fallback work cleanly."""
    # 1. Image keys work with signed negative pixels even when psf_sigma is None.
    img_det = pd.DataFrame(
        {
            "scene_id": np.zeros(3, dtype=np.int64),
            "obs_idx": np.zeros(3, dtype=np.int64),
            "ra": np.array([180.0, 180.01, 179.99]),
            "dec": np.array([0.0, 0.01, -0.01]),
            "_peak_px_i": np.array([-15, 0, 22], dtype=np.int64),
            "_peak_px_j": np.array([-8, 4, -3], dtype=np.int64),
        }
    )
    no_psf_visit = _default_visit(simple_survey_info, no_psf=True)
    s_img = VettingStep("img_z", _StubModel(np.float64, draw_kind="normal"), column="z_img", action="record")
    out_img = run_vet(VettingStage([s_img]), img_det, seed=101, visit=no_psf_visit)
    assert out_img["z_img"].notna().all()

    # Reordered image rows yield bit-identical draws per pixel key.
    out_img2 = run_vet(
        VettingStage([s_img]), img_det.iloc[[2, 0, 1]].reset_index(drop=True), seed=101, visit=no_psf_visit
    )
    assert np.array_equal(
        out_img2["z_img"].to_numpy(dtype=np.float64),
        out_img["z_img"].to_numpy(dtype=np.float64)[[2, 0, 1]],
    )

    # 2. Mixed, partial (non-empty and 0-row), duplicate, and negative _draw_slot fail.
    mixed = img_det.copy()
    mixed["_draw_cell_i"] = np.array([0, 1, 2], dtype=np.int64)
    partial_tab = pd.DataFrame({"_draw_cell_i": [0], "_draw_cell_j": [0]})
    partial_img = pd.DataFrame({"_peak_px_i": [0]})
    dup_img = img_det.iloc[[0, 0]].reset_index(drop=True)
    neg_slot = _make_tab_det(1, _draw_slot=np.array([-1], dtype=np.int64))
    rec_stage = VettingStage([VettingStep("s", ConstantVettingModel(1.0), action="record")])
    for bad_df in (
        mixed,
        mixed.iloc[:0],
        partial_tab,
        partial_tab.iloc[:0],
        partial_img,
        partial_img.iloc[:0],
        dup_img,
        neg_slot,
    ):
        with pytest.raises(ValueError):
            run_vet(rec_stage, bad_df)

    # 3. Keyless custom detections derive keys bit-identical to sky_to_cell + assign_draw_slots
    #    and persist across chained VettingStages.
    keyless = pd.DataFrame(
        {
            "scene_id": np.zeros(3, dtype=np.int64),
            "obs_idx": np.zeros(3, dtype=np.int64),
            "ra": np.array([180.0 + 0.02 / 3600.0, 180.0 + 0.05 / 3600.0, 180.0 - 1.0 / 3600.0]),
            "dec": np.array([0.0, 0.0, -1.0 / 3600.0]),
            "snr": np.array([1.0, 10.0, 12.0]),
            "tag": ["k0", "k1", "k2"],
        }
    )
    w_kl = make_workspace(survey_info=simple_survey_info, visit=_default_visit(simple_survey_info), seed=303)
    w_kl._products["detections"] = keyless
    cx, cy = w_kl.sampler.sky_to_tangent(keyless["ra"], keyless["dec"], 0)
    exp_ci, exp_cj = w_kl.sampler.sky_to_cell(keyless["ra"], keyless["dec"], 0)
    exp_slot = assign_draw_slots(exp_ci, exp_cj, cx, cy)
    assert exp_ci[0] == exp_ci[1] and exp_cj[0] == exp_cj[1] and exp_slot[0] == 0 and exp_slot[1] == 1

    # Stage 1 derives keys, drops k0 (slot=0); Stage 2 must still see k1 with persisted slot=1!
    st1 = VettingStage(
        [VettingStep("drop_k0", _ColumnScoreModel("snr"), column="c_snr", action="filter", min_score=5.0)]
    )
    st2 = VettingStage(
        [VettingStep("z2", _StubModel(np.float64, draw_kind="normal"), column="z2", action="record")]
    )
    run_stage_in_workspace(w_kl, st1, stage_idx=1)
    out1 = w_kl._get_internal("detections")
    assert np.array_equal(out1["_draw_slot"].to_numpy(dtype=np.int64), np.array([1, 0]))
    run_stage_in_workspace(w_kl, st2, stage_idx=2)
    out2 = w_kl._get_internal("detections")

    ref_df = keyless.assign(_draw_cell_i=exp_ci, _draw_cell_j=exp_cj, _draw_slot=exp_slot)
    out_ref = run_vet(st2, ref_df.iloc[[1, 2]].reset_index(drop=True), seed=303, stage_idx=2)
    assert np.array_equal(out2["z2"].to_numpy(dtype=np.float64), out_ref["z2"].to_numpy(dtype=np.float64))

    # Keyless detections without psf_sigma or without obstable raise CompatibilityError.
    with pytest.raises(CompatibilityError):
        run_vet(st2, keyless, visit=no_psf_visit)
    with pytest.raises(CompatibilityError):
        run_vet(st2, keyless, with_obstable=False)


def test_vetting_stage_all_pass_and_mid_pipeline_depletion_hot_paths(run_vet: Callable[..., Any]) -> None:
    """All-pass filter skip and mid-pipeline depletion preserve exact values, dtypes, draws, and laziness."""
    det = _make_tab_det(4, snr=np.array([10.0, 12.0, 15.0, 20.0], dtype=np.float64))
    det_non_default = det.copy()
    det_non_default.index = pd.Index([10, 20, 30, 40], name="custom")

    # 1. keep_mask.all() skip: numeric & bool all-pass filters preserve values, dtypes, and downstream draws.
    m_all_cap = _StubModel(np.float64, payload=np.ones(4, dtype=np.float64), capture_draws=True)
    m_draw_cap = _StubModel(np.float64, draw_kind="normal", capture_draws=True)
    s_flt_all = VettingStep("flt_all", m_all_cap, column="c_flt", min_score=0.5)
    s_bool_all = VettingStep("bool_all", ConstantVettingModel(pass_rate=1.0), column="c_bool")
    s_chain = VettingStep("chain_rec", _ColumnScoreModel("c_flt"), column="c_chain", action="record")
    s_draw = VettingStep("draw_after", m_draw_cap, column="z_after", action="record")

    ref_draw = run_vet(VettingStage([s_draw]), det, seed=555)["z_after"].to_numpy(dtype=np.float64)
    for frame in (det, det_non_default):
        out_all = run_vet(VettingStage([s_flt_all, s_bool_all, s_chain, s_draw]), frame, seed=555)
        assert len(out_all) == 4
        pd.testing.assert_index_equal(out_all.index, pd.RangeIndex(4), exact=True)
        assert out_all["c_flt"].dtype == np.float64 and np.array_equal(
            out_all["c_flt"].to_numpy(), np.ones(4)
        )
        assert out_all["c_bool"].dtype == pd.BooleanDtype() and bool(out_all["c_bool"].all())
        assert np.array_equal(out_all["c_chain"].to_numpy(), np.ones(4))
        assert np.array_equal(out_all["z_after"].to_numpy(dtype=np.float64), ref_draw)
        assert m_all_cap.last_draws is not None and m_draw_cap.last_draws is not None
        assert m_draw_cap.last_draws.key_coords[0] is m_all_cap.last_draws.key_coords[0]

    # 2. ~keep_mask.any() depletion mid-pipeline skips later models and attaches cached empty typed columns.
    lazy = _LazyProd()
    m_mid = _StubModel(pd.BooleanDtype())
    m_tail = _StubModel(pd.ArrowDtype(pa.int64()))
    s_drop = VettingStep("drop_all", ConstantVettingModel(0.0), column="c_drop", min_score=0.5)
    s_mid = _HookStep("mid_skip", m_mid, column="c_mid", action="filter", reads=("lazy_prod",))
    s_tail = VettingStep("tail_skip", m_tail, column="c_tail", action="record")
    stage_dep = VettingStage([s_drop, s_mid, s_tail])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_dep1 = run_vet(stage_dep, det, lazy_stage=("lazy_prod", lazy))
        out_dep_last = run_vet(VettingStage([s_drop]), det)
    assert len(out_dep1) == 0
    pd.testing.assert_index_equal(out_dep1.index, pd.RangeIndex(0), exact=True)
    assert m_mid.eval_calls == 0 and m_tail.eval_calls == 0 and s_mid.extract_calls == 0 and lazy.calls == 0
    assert out_dep1["c_drop"].dtype == np.float64
    assert out_dep1["c_mid"].dtype == pd.BooleanDtype()
    assert out_dep1["c_tail"].dtype == pd.ArrowDtype(pa.int64())

    # Final-step depletion & named empty input return exact RangeIndex(0); cached empty cols stay isolated.
    assert len(out_dep_last) == 0 and out_dep_last["c_drop"].dtype == np.float64
    pd.testing.assert_index_equal(out_dep_last.index, pd.RangeIndex(0), exact=True)

    out_dep1.loc[0, "c_mid"] = True
    out_dep1.loc[0, "c_tail"] = 7
    out_dep1.index.name = "mut"
    out_dep2 = run_vet(stage_dep, det_non_default.iloc[:0])
    assert len(out_dep2) == 0
    pd.testing.assert_index_equal(out_dep2.index, pd.RangeIndex(0), exact=True)
    assert out_dep2["c_mid"].dtype == pd.BooleanDtype()
    assert out_dep2["c_tail"].dtype == pd.ArrowDtype(pa.int64())

    # 3. Zero-feature model mutating features.index.name cannot rename detections.index.
    m_mut_all = _StubModel(np.float64, payload=np.ones(4, dtype=np.float64), mutate_index_name="obs_idx")
    m_mut_drop = _StubModel(np.float64, payload=np.zeros(4, dtype=np.float64), mutate_index_name="obs_idx")
    out_idx_all = run_vet(VettingStage([VettingStep("ma", m_mut_all, min_score=0.5)]), det)
    pd.testing.assert_index_equal(out_idx_all.index, pd.RangeIndex(4), exact=True)
    out_idx_drop = run_vet(VettingStage([VettingStep("md", m_mut_drop, min_score=0.5)]), det)
    pd.testing.assert_index_equal(out_idx_drop.index, pd.RangeIndex(0), exact=True)


def test_vetting_stage_buffer_ownership_isolation_and_arrow_pickle(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    run_vet: Callable[..., Any],
) -> None:
    """VettingStage guarantees owned read-only draws, mutable isolated outputs, and ArrowDtype pickling."""
    # 1. Pre-keyed buffer ownership & isolation (safe under both default pandas and PANDAS_COPY_ON_WRITE=1).
    det_orig = _make_tab_det(4, snr=np.array([10.0, 12.0, 15.0, 20.0], dtype=np.float64))
    det_in = det_orig.copy(deep=True)
    ro_scores = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    ro_scores.flags.writeable = False

    m_cap = _StubModel(np.float64, payload=ro_scores, capture_draws=True)
    stage_cap = VettingStage([VettingStep("cap_all", m_cap, column="cap_score", min_score=0.5)])
    out = run_vet(stage_cap, det_in)

    draws = m_cap.last_draws
    assert draws is not None and draws.key_coords[0].flags.writeable is False
    assert not np.shares_memory(draws.key_coords[0], out["_draw_cell_i"].to_numpy())
    assert not np.shares_memory(draws.key_coords[0], det_in["_draw_cell_i"].to_numpy())

    out.loc[0, "_draw_cell_i"] = 999
    out.loc[0, "ra"] = -1.0
    out.loc[0, "cap_score"] = -42.0
    assert int(out.loc[0, "_draw_cell_i"]) == 999
    assert float(out.loc[0, "ra"]) == -1.0 and float(out.loc[0, "cap_score"]) == -42.0
    assert int(draws.key_coords[0][0]) == 0 and float(ro_scores[0]) == 1.0
    pd.testing.assert_frame_equal(det_in, det_orig)

    # 2. Keyless detections also keep draws owned/read-only and leave caller DataFrame untouched.
    kl_orig = pd.DataFrame(
        {
            "scene_id": np.zeros(2, dtype=np.int64),
            "obs_idx": np.zeros(2, dtype=np.int64),
            "ra": np.array([180.0, 180.001], dtype=np.float64),
            "dec": np.zeros(2, dtype=np.float64),
        }
    )
    kl_in = kl_orig.copy(deep=True)
    m_kl = _StubModel(np.float64, capture_draws=True)
    out_kl = run_vet(VettingStage([VettingStep("kl_cap", m_kl, column="kl_score", action="record")]), kl_in)
    assert m_kl.last_draws is not None and m_kl.last_draws.key_coords[0].flags.writeable is False
    assert not np.shares_memory(m_kl.last_draws.key_coords[0], out_kl["_draw_cell_i"].to_numpy())
    out_kl.loc[0, "_draw_cell_i"] = 777
    assert int(out_kl.loc[0, "_draw_cell_i"]) == 777
    pd.testing.assert_frame_equal(kl_in, kl_orig)

    # 3. VettingStage stdlib pickle round-trip with ArrowDtype outputs (populated, depleted, and empty).
    arrow_stage = VettingStage(
        [
            VettingStep("snr_cut", _ColumnScoreModel("snr"), column="flt_snr", min_score=5.0),
            VettingStep("arrow_i64", _StubModel(pd.ArrowDtype(pa.int64())), column="a_int", action="record"),
            VettingStep(
                "arrow_f64", _StubModel(pd.ArrowDtype(pa.float64())), column="a_flt", action="record"
            ),
        ]
    )
    rt_stage = pickle.loads(pickle.dumps(arrow_stage))

    det_mix = _make_tab_det(3, snr=np.array([10.0, 2.0, 8.0], dtype=np.float64))
    out_pop = run_vet(rt_stage, det_mix)
    assert len(out_pop) == 2
    assert out_pop["a_int"].dtype == pd.ArrowDtype(pa.int64()) and out_pop["a_int"].tolist() == [0, 1]
    assert out_pop["a_flt"].dtype == pd.ArrowDtype(pa.float64()) and out_pop["a_flt"].tolist() == [0.0, 0.0]

    det_low = _make_tab_det(2, snr=np.array([1.0, 2.0], dtype=np.float64))
    for frame in (det_low, det_mix.iloc[:0]):
        out_empty = run_vet(rt_stage, frame)
        assert len(out_empty) == 0
        pd.testing.assert_index_equal(out_empty.index, pd.RangeIndex(0), exact=True)
        assert out_empty["flt_snr"].dtype == np.float64
        assert out_empty["a_int"].dtype == pd.ArrowDtype(pa.int64())
        assert out_empty["a_flt"].dtype == pd.ArrowDtype(pa.float64())
        # Depleted Arrow columns must not pin dropped row backing buffers.
        pa_bufs = out_empty["a_flt"].array._pa_array.combine_chunks().buffers()
        assert sum(b.size for b in pa_bufs if b is not None) == 0

    # 4. Mutating model-returned NumPy/Series/ExtensionDtype buffers after vetting leaves
    #    both output detections and archived SceneHistory unchanged under CoW=False and CoW=True.
    det2 = _make_tab_det(2)
    visit0 = _default_visit(simple_survey_info)
    for cow in (False, True):
        with pd.option_context("mode.copy_on_write", cow):
            arr_buf = np.array([0.6, 0.9], dtype=np.float64)
            ser_buf = np.array([0.6, 0.9], dtype=np.float64)
            ser_arrow = pd.Series(ser_buf, dtype=np.float64, copy=False)
            ser_np_buf = np.array([0.6, 0.9], dtype=np.float64)
            ser_np = pd.Series(ser_np_buf, dtype=np.float64, copy=False)
            ser_nullable_f64 = pd.Series([0.6, 0.9], dtype=pd.Float64Dtype())
            ser_pa = pd.Series(pa.array([0.6, 0.9]), dtype=pd.ArrowDtype(pa.float64()))
            ser_bool = pd.Series([True, True], dtype=pd.BooleanDtype())

            stage_iso = VettingStage(
                [
                    VettingStep(
                        "a_flt",
                        _StubModel(pd.ArrowDtype(pa.float64()), payload=arr_buf),
                        column="a_flt_arr",
                        min_score=0.5,
                    ),
                    VettingStep(
                        "a_rec",
                        _StubModel(pd.ArrowDtype(pa.float64()), payload=ser_arrow),
                        column="a_rec_ser",
                        action="record",
                    ),
                    VettingStep(
                        "np_rec",
                        _StubModel(np.float64, payload=ser_np),
                        column="np_rec_ser",
                        action="record",
                    ),
                    VettingStep(
                        "null_f64_to_pa",
                        _StubModel(pd.ArrowDtype(pa.float64()), payload=ser_nullable_f64),
                        column="a_from_f64",
                        action="record",
                    ),
                    VettingStep(
                        "pa_to_pa",
                        _StubModel(pd.ArrowDtype(pa.float64()), payload=ser_pa),
                        column="a_from_pa",
                        action="record",
                    ),
                    VettingStep(
                        "bool_flt",
                        _StubModel(pd.BooleanDtype(), payload=ser_bool),
                        column="b_flt_ser",
                    ),
                ]
            )
            work = make_workspace(survey_info=simple_survey_info, visit=visit0, seed=42)
            work._products["detections"] = det2.copy(deep=True)
            run_stage_in_workspace(work, stage_iso, stage_idx=1)
            work._append_visit_history(visit0)
            out_iso = work._get_internal("detections")

            arr_buf[0] = -0.3
            ser_buf[0] = -0.3
            ser_arrow.iloc[0] = -0.3
            ser_np_buf[0] = -0.3
            ser_np.iloc[0] = -0.3
            ser_nullable_f64.iloc[0] = -0.3
            ser_pa.iloc[0] = -0.3
            ser_bool.iloc[0] = False

            hist_det = work._history.detections
            for col in ("a_flt_arr", "a_rec_ser", "np_rec_ser", "a_from_f64", "a_from_pa"):
                assert out_iso[col].tolist() == [0.6, 0.9]
                assert hist_det[col].tolist() == [0.6, 0.9]
            assert out_iso["b_flt_ser"].tolist() == [True, True]
            assert hist_det["b_flt_ser"].tolist() == [True, True]


def test_pipeline_emulator_validation_rules_with_vetting_stage(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """PipelineEmulator enforces Rules 2/4/6, forwards params/group_invariant_params, and checks compat."""

    # Rule 2: step reading nonexistent product raises PipelineOrderError.
    class _MissingProdStep(VettingStep):
        reads: tuple[str, ...] = ("nonexistent_prod",)

    with pytest.raises(PipelineOrderError, match="nonexistent_prod"):
        _build_emu(VettingStage([_MissingProdStep("bad_r", ConstantVettingModel(1.0), action="record")]))

    # Rule 4: duplicate output column across VettingStages or colliding with upstream stage column.
    with pytest.raises(PipelineOrderError, match="dup_vet"):
        _build_emu(
            VettingStage([VettingStep("v1", ConstantVettingModel(1.0), column="dup_vet", action="record")]),
            VettingStage([VettingStep("v2", ConstantVettingModel(1.0), column="dup_vet", action="record")]),
        )

    class _UpstreamColDet(DetectionStage):
        columns = (ColumnSpec("upstream_col", "detection", np.float64),)

    with pytest.raises(PipelineOrderError, match="upstream_col"):
        PipelineEmulator(
            [
                SceneStage(),
                CandidatesStage(),
                _UpstreamColDet(),
                VettingStage(
                    [VettingStep("v_col", ConstantVettingModel(1.0), column="upstream_col", action="record")]
                ),
                AssociationStage(),
            ],
            stamp_size=51,
        )

    # Rule 6: unknown upstream column fails; intra-stage chaining passes in order and fails reversed.
    with pytest.raises(PipelineOrderError, match="extendedness"):
        _build_emu(
            VettingStage(
                [
                    VettingStep(
                        "need_ext",
                        ConstantVettingModel(1.0),
                        min_score=0.5,
                        feature_columns=("extendedness",),
                    )
                ]
            )
        )

    s_c1 = VettingStep("s_c1", ConstantVettingModel(1.0), column="c1", action="record")
    s_c2 = VettingStep(
        "s_c2", ConstantVettingModel(1.0), column="c2", min_score=0.5, feature_columns=("snr", "c1")
    )
    _build_emu(VettingStage([s_c1, s_c2])).check_compatibility(simple_survey_info)
    with pytest.raises(PipelineOrderError, match="c1"):
        _build_emu(VettingStage([s_c2, s_c1]))

    # Subclass refining self.reads_columns after super().__init__ cannot bypass Rule 6 for feature_columns.
    class _RefinedReadsColsStep(VettingStep):
        def __init__(self) -> None:
            super().__init__(
                "refined", ConstantVettingModel(1.0), column="c_ref", min_score=0.5, feature_columns=("c1",)
            )
            self.reads_columns = {"detections": ("snr",)}

    _build_emu(VettingStage([s_c1, _RefinedReadsColsStep()]))
    with pytest.raises(PipelineOrderError, match="c1"):
        _build_emu(VettingStage([_RefinedReadsColsStep(), s_c1]))

    # PipelineEmulator.check_compatibility delegates through VettingStage -> VettingStep -> VettingModel.
    m_ok = _StubModel(np.float64)
    _build_emu(VettingStage([VettingStep("chk_ok", m_ok, action="record")])).check_compatibility(
        simple_survey_info
    )
    assert m_ok.compat_calls == 1
    with pytest.raises(CompatibilityError, match="bad survey"):
        _build_emu(
            VettingStage(
                [VettingStep("chk_bad", _StubModel(np.float64, compat_error="bad survey"), action="record")]
            )
        ).check_compatibility(simple_survey_info)

    # Step params & group_invariant_params forward through VettingStage to PipelineEmulator.
    observed_param_cols: list[tuple[str, ...]] = []

    class _ParamReadingStep(VettingStep):
        reads: tuple[str, ...] = ("components",)
        params: Mapping[str, tuple[str, ...]] = {"SN": ("host.z",)}
        group_invariant_params: Mapping[str, tuple[str, ...]] = {"glSN": ("lens.ra",)}

        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            comp_params = work["components"].params
            if "SN" in comp_params:
                observed_param_cols.append(tuple(comp_params["SN"].columns.tolist()))
            return pd.DataFrame(index=detections.index)

    emu_params = _build_emu(
        VettingStage([_ParamReadingStep("p_step", ConstantVettingModel(1.0), action="record")])
    )
    obs0 = [obs_dict(obs_idx=0, mjd=60000.0, flux=250.0, band="r")]
    nf_sn = make_nested_frame(
        [comp_row(0, 180.0, 0.0, obs0)],
        params={"host.z": [0.42], "unused.p": [9.9]},
    )
    emulate_products(
        {"SN": nf_sn}, [simple_survey_info], emulators={"test_survey": emu_params}, rng=7, progress_bar=False
    )
    assert observed_param_cols and all(
        "host.z" in cols and "unused.p" not in cols for cols in observed_param_cols
    )

    nf_glsn_bad = make_nested_frame(
        [comp_row(0, 180.0, 0.0, obs0), comp_row(1, 180.0002, 0.0, obs0)],
        params={"lens.sys_id": ["g1", "g1"], "lens.ra": [180.0, 181.0]},
    )
    with pytest.raises(ValueError, match="lens.ra"):
        emulate_products(
            {"glSN": nf_glsn_bad},
            [simple_survey_info],
            emulators={"test_survey": emu_params},
            group_cols={"glSN": "lens.sys_id"},
            rng=7,
            progress_bar=False,
        )


def test_vetting_stage_prunes_deferred_detection_row_ref_payloads(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """VettingStage atomic rewrite causes Workspace to prune dropped DetectionRowRef payloads."""
    delivered: list[ResolvedPayload] = []

    class _PayloadDetectStage(DetectionStage):
        reads = ("components",)
        writes = ("detections",)

        def run(self, work: Workspace) -> None:
            visit = work.visit
            assert visit is not None
            if visit.obs_idx != 0:
                work["detections"] = empty_detections_frame()
                return
            tags = ["keep_hi", "drop_lo", "keep_mid"]
            for tag in tags:
                work.defer_payload(
                    "cutouts",
                    DetectionRowRef(obs_idx=visit.obs_idx, column="_stamp_key", value=tag),
                    f"stamp_{visit.obs_idx}_{tag}",
                )
            work["detections"] = pd.DataFrame(
                {
                    "scene_id": np.full(3, work.scene.scene_id, dtype=np.int64),
                    "obs_idx": np.full(3, visit.obs_idx, dtype=np.int64),
                    "ra": np.array([180.0, 180.0005, 180.0010], dtype=np.float64),
                    "dec": np.zeros(3, dtype=np.float64),
                    "snr": np.array([12.0, 2.0, 8.0], dtype=np.float64),
                    "_stamp_key": tags,
                    "_draw_cell_i": np.array([0, 10, 20], dtype=np.int64),
                    "_draw_cell_j": np.zeros(3, dtype=np.int64),
                    "_draw_slot": np.zeros(3, dtype=np.int64),
                }
            )

        def finalize_region(
            self,
            payloads: Sequence[ResolvedPayload],
            *,
            stage_dir: Path | None,
            region: tuple[int, int],
        ) -> None:
            _ = (stage_dir, region)
            delivered.extend(payloads)

    emu = PipelineEmulator(
        [
            SceneStage(),
            CandidatesStage(),
            _PayloadDetectStage(),
            VettingStage([VettingStep("snr_cut", _ColumnScoreModel("snr"), column="vet_snr", min_score=5.0)]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    nf_in = make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(obs_idx=0, mjd=60000.0, flux=150.0)])])
    out = emulate_products(
        {"SN": nf_in}, [simple_survey_info], emulators={"test_survey": emu}, rng=123, progress_bar=False
    )["test_survey"]

    assert sorted(p.payload for p in delivered) == ["stamp_0_keep_hi", "stamp_0_keep_mid"]
    surviving_oids = set(out["object_id"].tolist())
    assert len(surviving_oids) == 2
    assert all(p.object_id in surviving_oids and p.stage_key == "cutouts" for p in delivered)


def test_end_to_end_tabular_vetting_blended_zero_object_blinding_and_invariance(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    obs_dict: Callable[..., dict[str, Any]],
    comp_row: Callable[..., dict[str, Any]],
    assert_emulated_catalogs_equal: Callable[..., None],
    assert_catalog_blinded: Callable[[NestedFrame], None],
    spawn_pool: ProcessPoolExecutor,
) -> None:
    """Full PR 3+4+5 pipeline satisfies dtypes, 0-object schema, blinding, shuffle, spawn, and HATS parity."""
    info = make_survey_info("vet_e2e", n_visits=2, pixel_scale=0.2, ra_center=180.0, dec_center=0.0)
    rng_pos = np.random.default_rng(707)

    def _row(cid: int, ra: float, dec: float, f_r: float, f_g: float) -> dict[str, Any]:
        return comp_row(
            cid,
            ra,
            dec,
            [
                obs_dict(obs_idx=0, mjd=60000.0, flux=f_r, band="r"),
                obs_dict(obs_idx=1, mjd=60001.0, flux=f_g, band="g"),
            ],
        )

    rows: list[dict[str, Any]] = []
    # 3 coincident components at (181.0, 1.0) + 2 blended components straddling the RA=180/Dec=0 border.
    for f_val in (80.0, 90.0, 110.0):
        rows.append(_row(len(rows), 181.0, 1.0, f_val, 0.8 * f_val))
    for dra, ddec, f_val in ((-0.00008, -0.00008, 220.0), (0.00008, 0.00006, 180.0)):
        rows.append(_row(len(rows), 180.0 + dra, ddec, f_val, f_val))
    # 18 scattered isolated sources mixing bright (passes snr>=12) and faint (fails snr>=12) visits.
    for idx_s in range(18):
        rows.append(
            _row(
                len(rows),
                float(180.0 + rng_pos.uniform(-6.0, 6.0)),
                float(rng_pos.uniform(-6.0, 6.0)),
                85.0 if idx_s % 3 == 0 else 260.0,
                240.0 if idx_s % 2 == 0 else 80.0,
            )
        )

    nf_orig = make_nested_frame(rows)
    perm_idx = rng_pos.permutation(len(rows)).tolist()
    nf_shuf_same_ids = make_nested_frame([rows[i] for i in perm_idx])
    nf_shuf = make_nested_frame([dict(rows[i], id=new_i) for new_i, i in enumerate(perm_idx)])

    def _make_vet_steps() -> list[VettingStep]:
        return [
            VettingStep("snr_rec", _ColumnScoreModel("snr"), column="vet_snr", action="record"),
            VettingStep("snr_cut", _ColumnScoreModel("vet_snr"), column="vet_snr_cut", min_score=12.0),
            VettingStep("bern_cut", ConstantVettingModel(pass_rate=0.75), column="vet_pass"),
        ]

    coarse_scenes = FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100)
    fine_scenes = FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=6)
    emu_unvetted = _build_emu(scenes=coarse_scenes)
    emu_coarse = _build_emu(VettingStage(_make_vet_steps()), scenes=coarse_scenes)
    emu_fine = _build_emu(VettingStage(_make_vet_steps()), scenes=fine_scenes)

    # Confirm fine HATS partition genuinely replicates at least one border-straddling scene.
    ra_all = np.array([r["ra"] for r in rows], dtype=np.float64)
    dec_all = np.array([r["dec"] for r in rows], dtype=np.float64)
    scene_labels = FriendsOfFriendsScenes(interaction_radius=10.0).group(ra_all, dec_all)
    fine_part = partition_sky(ra_all, dec_all, scene_labels, max_rows_per_region=6, margin=10.0)
    scene_region_counts: dict[int, int] = {}
    for sids in fine_part.region_scene_ids.values():
        for sid in sids:
            scene_region_counts[int(sid)] = scene_region_counts.get(int(sid), 0) + 1
    assert any(cnt > 1 for cnt in scene_region_counts.values())

    def _run_e2e(nf: NestedFrame, emu: PipelineEmulator, executor: Any = None) -> NestedFrame:
        return emulate_products(
            {"SN": nf}, [info], emulators={"vet_e2e": emu}, rng=2026, executor=executor, progress_bar=False
        )["vet_e2e"]

    out_unvet = _run_e2e(nf_orig, emu_unvetted)
    out_coarse = _run_e2e(nf_orig, emu_coarse)
    out_fine = _run_e2e(nf_orig, emu_fine)
    out_shuf_same = _run_e2e(nf_shuf_same_ids, emu_coarse)
    out_shuf = _run_e2e(nf_shuf, emu_coarse)
    out_par = _run_e2e(nf_orig, emu_fine, executor=spawn_pool)

    # 1. Surviving detections have exact vetting columns, dtypes, values, blinding, and measurements.
    total_det_unvet = int(out_unvet["n_detections"].sum())
    total_det_snr12 = sum(int((lc["snr"] >= 12.0).sum()) for lc in out_unvet["lightcurve"])
    total_det_vet = int(out_coarse["n_detections"].sum())
    assert 0 < total_det_vet < total_det_snr12 < total_det_unvet and len(out_coarse) > 0
    assert_catalog_blinded(out_coarse)
    assert "flux_perfect" not in out_coarse.columns
    assert "flux_perfect" not in out_coarse["lightcurve"].nest.columns
    unvet_det_map = {
        (int(r["obs_idx"]), float(r["ra"]), float(r["dec"])): (float(r["flux"]), float(r["snr"]))
        for lc in out_unvet["lightcurve"]
        for _, r in lc.iterrows()
    }
    for lc in out_coarse["lightcurve"]:
        assert {"vet_snr", "vet_snr_cut", "vet_pass"}.issubset(lc.columns)
        assert lc["vet_snr"].dtype == np.float64 and lc["vet_snr_cut"].dtype == np.float64
        assert pd.api.types.is_bool_dtype(lc["vet_pass"].dtype)
        assert np.array_equal(lc["vet_snr"].to_numpy(), lc["snr"].to_numpy())
        assert np.array_equal(lc["vet_snr_cut"].to_numpy(), lc["snr"].to_numpy())
        assert bool((lc["vet_snr_cut"] >= 12.0).all()) and bool(lc["vet_pass"].all())
        for _, r in lc.iterrows():
            assert unvet_det_map[(int(r["obs_idx"]), float(r["ra"]), float(r["dec"]))] == (
                float(r["flux"]),
                float(r["snr"]),
            )

    # 2. All-vetted-out 0-object runs preserve nested lightcurve schema (blended pair in rows 0..4).
    nf_blended = nf_orig.iloc[:5]
    for drop_step, col_name, expected_pa_check in (
        (
            VettingStep("drop_score", ConstantVettingModel(0.0), column="vet_zero_score", min_score=0.5),
            "vet_zero_score",
            pa.types.is_floating,
        ),
        (
            VettingStep("drop_rate", ConstantVettingModel(pass_rate=0.0), column="vet_zero_rate"),
            "vet_zero_rate",
            pa.types.is_boolean,
        ),
    ):
        out_zero = _run_e2e(nf_blended, _build_emu(VettingStage([drop_step]), scenes=coarse_scenes))
        assert len(out_zero) == 0
        lc_dtypes = out_zero["lightcurve"].dtype.column_dtypes
        assert col_name in lc_dtypes and expected_pa_check(lc_dtypes[col_name])
        assert not any(name.startswith("_") for name in lc_dtypes)

    # 3. Keyless custom DetectionStage end-to-end run attaches vetting column and strips persisted _draw_*.
    emu_keyless = PipelineEmulator(
        [
            coarse_scenes,
            CandidatesStage(),
            _KeylessEndToEndDetectionStage(),
            VettingStage([VettingStep("kl_pass", ConstantVettingModel(pass_rate=0.8), column="kl_pass")]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    out_kl = _run_e2e(nf_orig, emu_keyless)
    assert len(out_kl) > 0
    kl_lc0 = out_kl["lightcurve"].iloc[0]
    assert "kl_pass" in kl_lc0.columns and not any(c.startswith("_") for c in kl_lc0.columns)

    # 4. Distinct HATS partitions; BOTH shuffle oracles, spawn executor, and HATS partition parity hold.
    coarse_regions = {decode_object_id(int(oid))[:2] for oid in out_coarse["object_id"].tolist()}
    fine_regions = {decode_object_id(int(oid))[:2] for oid in out_fine["object_id"].tolist()}
    assert len(fine_regions) > len(coarse_regions)

    assert_emulated_catalogs_equal(out_fine, out_par, ignore_object_id_and_order=False)
    assert_emulated_catalogs_equal(out_coarse, out_shuf_same, ignore_object_id_and_order=False)
    assert_emulated_catalogs_equal(
        out_coarse, out_shuf, ignore_object_id_and_order=False, ignore_truth_ids=True
    )
    assert_emulated_catalogs_equal(out_coarse, out_fine, ignore_object_id_and_order=True)
