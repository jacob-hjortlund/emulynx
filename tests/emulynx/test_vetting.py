"""Unit, invariance, and end-to-end integration tests for ``emulynx.vetting``."""

from __future__ import annotations

import math
import multiprocessing
import pickle
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray
from scipy.special import ndtri

from emulynx.components import ComponentTable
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
    SceneContext,
    VisitContext,
    Workspace,
    compute_psf_sigma,
    empty_detections_frame,
)


def _make_sampler(seed: int = 12345, survey_name: str = "test_survey") -> KeyedSampler:
    """Build a lightweight obstable-free KeyedSampler for unit tests."""
    return KeyedSampler(seed=seed, survey_name=survey_name)


def test_detection_draws_scalar_vs_array_obs_idx_and_multi_scene_duplicates() -> None:
    """Scalar and 1D obs_idx produce bit-identical draws and allow cross-scene duplicates."""
    sampler = _make_sampler()
    ci = np.array([10, -4, 10, 7], dtype=np.int64)
    cj = np.array([3, -8, 3, 0], dtype=np.int64)
    slot = np.array([0, 1, 0, 0], dtype=np.int64)

    draws_scalar = DetectionDraws(sampler, step_name="rel", obs_idx=2, key_coords=(ci, cj, slot))
    draws_array = DetectionDraws(
        sampler,
        step_name="rel",
        obs_idx=np.array([2, 2, 2, 2], dtype=np.int64),
        key_coords=(ci, cj, slot),
    )

    assert len(draws_scalar) == 4
    assert draws_scalar.step_name == "rel"
    assert draws_scalar.obs_idx == 2
    assert draws_scalar.sampler is sampler
    assert np.array_equal(draws_array.obs_idx, np.array([2, 2, 2, 2], dtype=np.int64))

    u_s = draws_scalar.uniform()
    u_a = draws_array.uniform()
    n_s = draws_scalar.normal()
    n_a = draws_array.normal()
    s_s = draws_scalar.seeds()
    s_a = draws_array.seeds()

    assert u_s.dtype == np.float64 and u_s.shape == (4,)
    assert n_s.dtype == np.float64 and n_s.shape == (4,)
    assert s_s.dtype == np.uint64 and s_s.shape == (4,)
    assert np.array_equal(u_s, u_a)
    assert np.array_equal(n_s, n_a)
    assert np.array_equal(s_s, s_a)

    # Identical (obs_idx, cell_i, cell_j, slot) entries across singleton scenes match bit-for-bit.
    assert u_s[0] == u_s[2]
    assert n_s[0] == n_s[2]
    assert s_s[0] == s_s[2]
    assert u_s[0] != u_s[1]


def test_detection_draws_kind_and_subkey_independence_and_bijective_encoding() -> None:
    """Primitive kinds and subkeys are domain-separated with bijective collision-free encoding."""
    sampler = _make_sampler(seed=99)
    n = 10_000
    ci = np.arange(n, dtype=np.int64) - 5_000
    cj = np.zeros(n, dtype=np.int64)
    slot = np.zeros(n, dtype=np.int64)

    draws = DetectionDraws(sampler, step_name="reliability", obs_idx=0, key_coords=(ci, cj, slot))
    u = draws.uniform()
    z = draws.normal()
    s = draws.seeds()
    assert abs(float(np.corrcoef(u, z)[0, 1])) < 0.05
    assert not np.allclose(z, ndtri(u))
    # seeds() must use an independent kind-tagged stream rather than sharing uniform()/normal()'s hashes.
    assert not np.array_equal(s >> np.uint64(11), (u * float(1 << 53)).astype(np.uint64))
    u_from_s = ((s >> np.uint64(12)).astype(np.float64) + 0.5) * (2.0**-52)
    assert not np.allclose(z, ndtri(u_from_s))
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
        u_vec = d.uniform(subkey)
        n_vec = d.normal(subkey)
        s_vec = d.seeds(subkey)
        for prev in seen_u:
            assert not np.array_equal(u_vec, prev)
        for prev in seen_n:
            assert not np.array_equal(n_vec, prev)
        for prev in seen_s:
            assert not np.array_equal(s_vec, prev)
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
        d_img.normal(),
        sampler._normal(NOISE_FIELD_DRAW_NAME, 1, small_keys[0], small_keys[1]),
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
    ci_mut = ci.copy()
    obs_mut = obs.copy()
    d_isolated = DetectionDraws(sampler, step_name="s1", obs_idx=obs_mut, key_coords=(ci_mut, cj, slot))
    ci_mut[0] = 999
    obs_mut[0] = 999
    assert np.array_equal(d_isolated.uniform(), u_before)

    # Exact int64 min/max coordinate bounds and max int64 obs_idx succeed cleanly.
    d_bounds = DetectionDraws(
        sampler,
        step_name="bounds",
        obs_idx=(1 << 63) - 1,
        key_coords=(np.array([-(1 << 63), (1 << 63) - 1], dtype=np.int64),),
    )
    assert len(d_bounds) == 2 and d_bounds.uniform().shape == (2,)

    # Standard Python lists and pandas nullable/Arrow Series work cleanly.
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

    # Slice with boolean mask, integer indices, and empty sequence on both scalar and array obs_idx.
    mask = np.array([False, True, False, True], dtype=np.bool_)
    ds_mask = d_scalar.slice(mask)
    da_mask = d_arr.slice(mask)
    assert len(ds_mask) == 2 and ds_mask.obs_idx == 5
    assert np.array_equal(ds_mask.uniform(), d_scalar.uniform()[mask])
    assert np.array_equal(da_mask.obs_idx, obs[mask])
    assert np.array_equal(da_mask.uniform(), d_arr.uniform()[mask])

    ds_idx = d_scalar.slice([3, 1])
    da_idx = d_arr.slice(np.array([3, 1], dtype=np.int64))
    assert np.array_equal(ds_idx.normal(), d_scalar.normal()[[3, 1]])
    assert np.array_equal(da_idx.seeds(), d_arr.seeds()[[3, 1]])

    # Slice accepts lists, pandas nullable/Arrow Series, object bool arrays, and ranges.
    for bool_sel in (
        [False, True, False, True],
        pd.Series([False, True, False, True], dtype=pd.BooleanDtype()),
        pd.Series([False, True, False, True], dtype=pd.ArrowDtype(pa.bool_())),
        np.array([False, True, False, True], dtype=object),
    ):
        assert np.array_equal(d_arr.slice(bool_sel).uniform(), d_arr.uniform()[mask])
    for int_sel in (
        range(1, 3),
        pd.Series([3, 1], dtype=pd.Int64Dtype()),
        pd.Series([3, 1], dtype=pd.ArrowDtype(pa.int64())),
    ):
        expected = d_arr.uniform()[list(int_sel)]
        assert np.array_equal(d_arr.slice(int_sel).uniform(), expected)

    empty_selectors: list[list[int] | tuple[int, ...] | np.ndarray] = [[], (), np.array([], dtype=np.int64)]
    for empty_sel in empty_selectors:
        d_empty = d_arr.slice(empty_sel)
        assert len(d_empty) == 0
        assert d_empty.uniform().shape == (0,) and d_empty.uniform().dtype == np.float64
        assert d_empty.normal().shape == (0,) and d_empty.normal().dtype == np.float64
        assert d_empty.seeds().shape == (0,) and d_empty.seeds().dtype == np.uint64

    # with_step_name preserves original, shares frozen arrays without copying, and binds new step.
    d_rebound = d_arr.with_step_name("s2")
    assert d_arr.step_name == "s1"
    assert d_rebound.step_name == "s2"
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
        assert isinstance(obs_view, np.ndarray)
        assert obs_view.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            obs_view[0] = 99
    assert d_scalar.key_coords[0].flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        d_scalar.key_coords[0][0] = 99

    # Zero-length construction.
    d_zero = DetectionDraws(
        sampler,
        step_name="empty",
        obs_idx=0,
        key_coords=(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
    )
    assert len(d_zero) == 0
    assert d_zero.uniform().shape == (0,) and d_zero.uniform().dtype == np.float64
    assert d_zero.normal().shape == (0,) and d_zero.normal().dtype == np.float64
    assert d_zero.seeds().shape == (0,) and d_zero.seeds().dtype == np.uint64
    assert d_zero.key_coords[0].flags.writeable is False

    # Invalid slice selectors rejected cleanly.
    for bad_val_sel in (
        [-1],
        [4],
        np.array([True, False], dtype=np.bool_),
        np.zeros((2, 2), dtype=np.int64),
        pd.Series([True, pd.NA, False, True], dtype=pd.BooleanDtype()),
        pd.Series([0, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([0, pd.NA], dtype=pd.ArrowDtype(pa.int64())),
    ):
        with pytest.raises(ValueError):
            d_scalar.slice(bad_val_sel)
    for bad_type_sel in (
        [True, 1],
        [1, True],
        np.array([True, 1], dtype=object),
        "01",
        np.array([0.0, 1.0], dtype=np.float64),
        pd.Series([0.0, 1.0], dtype=pd.Float64Dtype()),
    ):
        with pytest.raises(TypeError):
            d_scalar.slice(bad_type_sel)  # type: ignore[arg-type]
    for bad_ovf_sel in (
        pd.Series([0, 1 << 63], dtype=pd.UInt64Dtype()),
        pd.Series([0, 1 << 63], dtype=pd.ArrowDtype(pa.uint64())),
    ):
        with pytest.raises(OverflowError):
            d_scalar.slice(bad_ovf_sel)


def test_detection_draws_validation_errors() -> None:
    """DetectionDraws rejects invalid sampler, identifiers, coords, obs_idx, and overflow."""
    sampler = _make_sampler()
    ok = (np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64))

    with pytest.raises(TypeError):
        DetectionDraws("not_a_sampler", step_name="s", obs_idx=0, key_coords=ok)  # type: ignore[arg-type]
    for bad_name in ("", "   ", " lead", "trail ", 123):
        with pytest.raises(ValueError):
            DetectionDraws(sampler, step_name=bad_name, obs_idx=0, key_coords=ok)  # type: ignore[arg-type]
    d_ok = DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=ok)
    for bad_sub in ("", "  ", " x", "x ", 123):
        with pytest.raises(ValueError):
            d_ok.uniform(bad_sub)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            d_ok.normal(bad_sub)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            d_ok.seeds(bad_sub)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            d_ok.with_step_name(bad_sub)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=())
    with pytest.raises(TypeError):
        DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords="ab")
    with pytest.raises(ValueError):
        DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=(np.zeros((2, 2), dtype=np.int64),))
    with pytest.raises(ValueError):
        DetectionDraws(
            sampler,
            step_name="s",
            obs_idx=0,
            key_coords=(np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64)),
        )
    with pytest.raises(ValueError):
        DetectionDraws(sampler, step_name="s", obs_idx=-1, key_coords=ok)
    with pytest.raises(ValueError):
        DetectionDraws(sampler, step_name="s", obs_idx=np.array([0, -1], dtype=np.int64), key_coords=ok)
    with pytest.raises(ValueError):
        DetectionDraws(sampler, step_name="s", obs_idx=np.array([0, 1, 2], dtype=np.int64), key_coords=ok)

    # Boolean, float, nullable, and overflow rejections on obs_idx.
    for bad_obs_type in (
        True,
        np.bool_(True),
        1.5,
        np.array([True, False]),
        [True, 1],
        np.array([True, 1], dtype=object),
        pd.Series([True, False], dtype=pd.BooleanDtype()),
        pd.Series([True, False], dtype=pd.ArrowDtype(pa.bool_())),
        pd.Series([0.0, 1.0], dtype=pd.Float64Dtype()),
    ):
        with pytest.raises(TypeError):
            DetectionDraws(sampler, step_name="s", obs_idx=bad_obs_type, key_coords=ok)  # type: ignore[arg-type]
    for bad_obs_val in (
        pd.array([0, None], dtype=pd.Int64Dtype()),
        pd.Series([0, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([0, pd.NA], dtype=pd.ArrowDtype(pa.int64())),
    ):
        with pytest.raises(ValueError):
            DetectionDraws(sampler, step_name="s", obs_idx=bad_obs_val, key_coords=ok)
    for bad_obs_ovf in (
        1 << 63,
        pd.Series([0, 1 << 63], dtype=pd.UInt64Dtype()),
        pd.Series([0, 1 << 63], dtype=pd.ArrowDtype(pa.uint64())),
    ):
        with pytest.raises(OverflowError):
            DetectionDraws(sampler, step_name="s", obs_idx=bad_obs_ovf, key_coords=ok)

    # Boolean, float, nested, nullable, and overflow rejections on key_coords.
    for bad_coord_type in (
        np.array([True, False]),
        np.array([1.0, 2.0]),
        [True, 1],
        np.array([True, 1], dtype=object),
        pd.Series([True, False], dtype=pd.BooleanDtype()),
        pd.Series([True, False], dtype=pd.ArrowDtype(pa.bool_())),
        pd.Series([1.0, 2.0], dtype=pd.Float64Dtype()),
    ):
        with pytest.raises(TypeError):
            DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=(bad_coord_type,))  # type: ignore[arg-type]
    for bad_coord_val in (
        [1, [2]],
        np.array([1, None], dtype=object),
        np.array([1, pd.NA], dtype=object),
        pd.array([1, None], dtype=pd.Int64Dtype()),
        pd.Series([1, pd.NA], dtype=pd.Int64Dtype()),
        pd.Series([1, pd.NA], dtype=pd.ArrowDtype(pa.int64())),
    ):
        with pytest.raises(ValueError):
            DetectionDraws(sampler, step_name="s", obs_idx=0, key_coords=(bad_coord_val,))  # type: ignore[arg-type]
    with pytest.raises(OverflowError):
        DetectionDraws(
            sampler, step_name="s", obs_idx=0, key_coords=(np.array([1 << 63, 0], dtype=np.uint64),)
        )


def test_constant_vetting_model_score_mode_and_validation(simple_survey_info: SurveyInfo) -> None:
    """ConstantVettingModel score mode defaults to 1.0, accepts finite floats, and validates inputs."""
    assert issubclass(ConstantVettingModel, VettingModel)
    with pytest.raises(TypeError):
        VettingModel()  # type: ignore[abstract]
    default_m = ConstantVettingModel()
    assert default_m.score == 1.0
    assert default_m.pass_rate is None
    assert default_m.output_dtype == np.dtype(np.float64)
    assert default_m.required_features == ()
    assert repr(default_m) == "ConstantVettingModel(score=1.0)"
    default_m.check_compatibility(simple_survey_info)

    sampler = _make_sampler()
    draws = DetectionDraws(
        sampler,
        step_name="score_step",
        obs_idx=0,
        key_coords=(np.array([0, 1, 2], dtype=np.int64),),
    )
    feats = pd.DataFrame(index=pd.RangeIndex(3))
    out = default_m.evaluate(feats, draws)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64
    assert np.array_equal(out, np.array([1.0, 1.0, 1.0], dtype=np.float64))

    # Zero-row evaluation and negative/unbounded finite scores.
    neg_m = ConstantVettingModel(-3.5)
    assert neg_m.score == -3.5
    zero_draws = DetectionDraws(
        sampler, step_name="score_step", obs_idx=0, key_coords=(np.empty(0, dtype=np.int64),)
    )
    zero_out = neg_m.evaluate(pd.DataFrame(index=pd.RangeIndex(0)), zero_draws)
    assert zero_out.shape == (0,) and zero_out.dtype == np.float64
    assert np.array_equal(ConstantVettingModel(125.0).evaluate(feats, draws), np.full(3, 125.0))
    assert np.array_equal(ConstantVettingModel(0.0).evaluate(feats, draws), np.zeros(3))

    # Validation errors.
    with pytest.raises(ValueError):
        ConstantVettingModel(0.5, pass_rate=0.5)
    for bad_score in (float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "1.0"):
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

    m0 = ConstantVettingModel(pass_rate=0.0)
    m1 = ConstantVettingModel(pass_rate=1.0)
    mp = ConstantVettingModel(pass_rate=0.35)
    assert m0.score is None and m0.pass_rate == 0.0 and m0.output_dtype == pd.BooleanDtype()
    assert m1.pass_rate == 1.0 and mp.pass_rate == 0.35

    out0 = m0.evaluate(feats, draws)
    out1 = m1.evaluate(feats, draws)
    outp = mp.evaluate(feats, draws)

    assert isinstance(out0, pd.Series) and out0.dtype == pd.BooleanDtype()
    assert out0.index.equals(feats.index)
    assert not bool(out0.any())
    assert bool(out1.all())

    assert isinstance(outp, pd.Series)
    expected_p = pd.Series(draws.uniform() < 0.35, index=feats.index, dtype=pd.BooleanDtype())
    assert outp.equals(expected_p)
    assert repr(mp) == "ConstantVettingModel(pass_rate=0.35)"
    rate = float(outp.to_numpy(dtype=np.bool_).mean())
    sigma_bin = math.sqrt(0.35 * 0.65 / n)
    assert abs(rate - 0.35) < 4.0 * sigma_bin

    # Non-default features.index and 0-row pass_rate evaluation preserve index and BooleanDtype.
    custom_idx = pd.Index([10, 20, 30])
    out_custom = mp.evaluate(pd.DataFrame(index=custom_idx), draws.slice([0, 1, 2]))
    assert isinstance(out_custom, pd.Series) and out_custom.dtype == pd.BooleanDtype()
    assert out_custom.index.equals(custom_idx)
    out_zero = mp.evaluate(pd.DataFrame(index=pd.RangeIndex(0)), draws.slice([]))
    assert isinstance(out_zero, pd.Series) and out_zero.dtype == pd.BooleanDtype() and len(out_zero) == 0

    # Validation errors on pass_rate.
    for bad_rate in (-0.01, 1.01, float("nan"), float("inf"), True, False, np.bool_(False), "0.5"):
        with pytest.raises(ValueError):
            ConstantVettingModel(pass_rate=bad_rate)  # type: ignore[arg-type]

    # Picklability of both modes.
    m_score_rt = pickle.loads(pickle.dumps(ConstantVettingModel(0.75)))
    m_rate_rt = pickle.loads(pickle.dumps(mp))
    assert m_score_rt.score == 0.75 and m_score_rt.pass_rate is None
    assert m_rate_rt.pass_rate == 0.35 and m_rate_rt.score is None
    rt_vals = m_rate_rt.evaluate(feats.iloc[:10], draws.slice(np.arange(10)))
    assert isinstance(rt_vals, pd.Series)
    assert np.array_equal(
        rt_vals.to_numpy(dtype=np.bool_),
        outp.iloc[:10].to_numpy(dtype=np.bool_),
    )


class _TypedModel(VettingModel):
    """Configurable VettingModel stub for dtype, required-feature, and compatibility tests."""

    def __init__(
        self,
        dtype: Any,
        *,
        required: tuple[str, ...] = (),
        compat_error: str | None = None,
    ) -> None:
        self._dtype = dtype
        self._required = required
        self._compat_error = compat_error
        self.compat_calls: int = 0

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
        """Return dummy zeros matching len(draws)."""
        _ = features
        return np.zeros(len(draws), dtype=np.float64)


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


def test_vetting_step_construction_defaults_and_validation() -> None:
    """VettingStep validates name, model, column, action, min_score, and subclass overrides."""
    s_default = VettingStep("quality", ConstantVettingModel(0.8), min_score=0.5)
    assert s_default.name == "quality"
    assert s_default.column == "quality"
    assert s_default.column_spec == ColumnSpec("quality", "detection", np.float64)
    assert s_default.action == "filter"
    assert s_default.min_score == 0.5
    assert s_default.feature_columns == ()

    s_sep = VettingStep("reliability", ConstantVettingModel(1.0), column="vet_score", min_score=0.5)
    assert s_sep.name == "reliability"
    assert s_sep.column == "vet_score"

    s_rec = VettingStep("rec_only", ConstantVettingModel(0.2), action="record")
    assert s_rec.action == "record" and s_rec.min_score is None

    s_bool = VettingStep("pass_cut", ConstantVettingModel(pass_rate=0.5), action="filter")
    assert s_bool.column_spec == ColumnSpec("pass_cut", "detection", pd.BooleanDtype())
    assert s_bool.min_score is None

    # Subclass overriding filter_mask allows action="filter" without min_score on non-boolean models.
    s_custom = _CustomFilterStep("tag_filter", _TypedModel(pd.StringDtype()), action="filter")
    assert s_custom.action == "filter" and s_custom.min_score is None

    # Forbidden, core, and underscore column names fail at construction.
    for bad_col in ("truth_id", "class_label", "object_id", "snr", "flux", "_priv"):
        with pytest.raises(ValueError):
            VettingStep("ok_name", ConstantVettingModel(1.0), column=bad_col, min_score=0.5)

    with pytest.raises(TypeError):
        VettingStep("bad_model", "not_a_model", min_score=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VettingStep("bad_act", ConstantVettingModel(1.0), action="drop", min_score=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VettingStep("bad_feat", ConstantVettingModel(1.0), min_score=0.5, feature_columns="snr")
    with pytest.raises(ValueError):
        VettingStep("rec_min", ConstantVettingModel(1.0), action="record", min_score=0.5)
    with pytest.raises(ValueError):
        VettingStep("bool_min", ConstantVettingModel(pass_rate=0.5), action="filter", min_score=0.5)
    with pytest.raises(ValueError):
        VettingStep("str_min", _TypedModel(pd.StringDtype()), action="filter", min_score=0.5)
    with pytest.raises(ValueError):
        VettingStep("missing_min", ConstantVettingModel(1.0), action="filter")
    for bad_min in (True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), "0.5"):
        with pytest.raises(ValueError):
            VettingStep("bad_min", ConstantVettingModel(1.0), min_score=bad_min)  # type: ignore[arg-type]


def test_vetting_step_required_features_auto_wiring_vs_custom_extract() -> None:
    """Base VettingStep auto-wires required_features while custom extract_features subclasses opt out."""
    m_req = _TypedModel(np.float64, required=("snr", "ixx"))
    step_auto = VettingStep("auto_feat", m_req, min_score=0.0)
    assert step_auto.feature_columns == ("snr", "ixx")
    assert step_auto.reads_columns == {"detections": ("snr", "ixx")}
    # Class-level reads_columns must never be mutated.
    assert VettingStep.reads_columns == {}

    step_explicit = VettingStep("exp_feat", m_req, min_score=0.0, feature_columns=("snr", "ixx", "snr"))
    assert step_explicit.feature_columns == ("snr", "ixx")
    assert step_explicit.reads_columns == {"detections": ("snr", "ixx")}

    with pytest.raises(ValueError, match="ixx"):
        VettingStep("missing_req", m_req, min_score=0.0, feature_columns=("snr",))

    # Subclass overriding extract_features does not push synthetic features into reads_columns["detections"].
    m_syn = _TypedModel(np.float64, required=("seeing", "band"))
    step_syn = _SynthesizedFeatureStep("syn", m_syn, min_score=0.0)
    assert step_syn.feature_columns == ()
    assert step_syn.reads == ("components",)
    assert step_syn.reads_columns == {"detections": ("snr",)}
    assert step_syn.reads_columns is not _SynthesizedFeatureStep.reads_columns


def test_vetting_step_filter_mask_float_bool_and_exact_64bit_int(simple_survey_info: SurveyInfo) -> None:
    """VettingStep.filter_mask handles float NaN/inf, bool NA, and exact 64-bit integer thresholds."""
    det = pd.DataFrame({"ra": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})

    # Float boundary + NaN/±inf rejection.
    s_flt = VettingStep("flt", ConstantVettingModel(1.0), min_score=0.5)
    flt_vals = pd.Series([0.5, 0.4999999, 1.0, float("nan"), float("inf"), float("-inf")], dtype=np.float64)
    assert np.array_equal(
        s_flt.filter_mask(flt_vals, det), np.array([True, False, True, False, False, False])
    )

    # Subclass with min_score=None delegating to super().filter_mask on numeric model raises ValueError.
    class _SuperFilterStep(VettingStep):
        def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
            return super().filter_mask(values, detections)

    with pytest.raises(ValueError, match="min_score"):
        _SuperFilterStep("sup", ConstantVettingModel(1.0), action="filter").filter_mask(flt_vals, det)

    # Boolean nullable Series.
    s_bool = VettingStep("bl", ConstantVettingModel(pass_rate=0.5))
    bool_vals = pd.Series([True, False, pd.NA, True], dtype=pd.BooleanDtype())
    assert np.array_equal(s_bool.filter_mask(bool_vals, det.iloc[:4]), np.array([True, False, False, True]))

    # Exact 64-bit integer thresholds (signed 2**60, unsigned > 2**63, fractional ceil, and
    # out-of-range bounds) verified publicly through VettingStage across pandas and Arrow dtypes.
    det4 = pd.DataFrame(
        {
            "scene_id": np.zeros(4, dtype=np.int64),
            "obs_idx": np.zeros(4, dtype=np.int64),
            "ra": np.full(4, 180.0),
            "dec": np.zeros(4),
            "_draw_cell_i": np.arange(4, dtype=np.int64),
            "_draw_cell_j": np.zeros(4, dtype=np.int64),
            "_draw_slot": np.zeros(4, dtype=np.int64),
        }
    )

    class _ListOutputModel(VettingModel):
        def __init__(self, dtype: Any, values: Any) -> None:
            self._dtype = dtype
            self._values = values

        @property
        def output_dtype(self) -> Any:
            return self._dtype

        def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
            _ = (features, draws)
            return self._values  # type: ignore[no-any-return]

    for dt, base in (
        (pd.Int64Dtype(), 1 << 60),
        (pd.ArrowDtype(pa.int64()), 1 << 60),
        (pd.UInt64Dtype(), (1 << 63) + 10),
        (pd.ArrowDtype(pa.uint64()), (1 << 63) + 10),
    ):
        w_exact = _make_visit_workspace(simple_survey_info)
        w_exact._products["detections"] = det4
        s_exact = VettingStep(
            "i_exact", _ListOutputModel(dt, [base, base + 1, base + 2, None]), min_score=base + 1
        )
        assert isinstance(s_exact.min_score, int) and s_exact.min_score == base + 1
        out_exact = _run_vetting_stage(w_exact, VettingStage([s_exact]))
        assert out_exact["i_exact"].tolist() == [base + 1, base + 2]

        w_frac = _make_visit_workspace(simple_survey_info)
        w_frac._products["detections"] = det4
        out_frac = _run_vetting_stage(
            w_frac, VettingStage([VettingStep("i_frac", _ListOutputModel(dt, [0, 1, 2, 3]), min_score=1.5)])
        )
        assert out_frac["i_frac"].tolist() == [2, 3]

    # Out-of-range integer thresholds never overflow.
    vals_i64 = pd.Series([1 << 60, (1 << 60) + 1, (1 << 60) + 2, pd.NA], dtype=pd.Int64Dtype())
    assert np.array_equal(
        VettingStep("i_hi", _TypedModel(pd.Int64Dtype()), min_score=1 << 70).filter_mask(
            vals_i64, det.iloc[:4]
        ),
        np.array([False, False, False, False]),
    )
    assert np.array_equal(
        VettingStep("i_lo", _TypedModel(pd.Int64Dtype()), min_score=-(1 << 70)).filter_mask(
            vals_i64, det.iloc[:4]
        ),
        np.array([True, True, True, False]),
    )


def test_vetting_stage_output_coercion_and_filter_mask_validation(simple_survey_info: SurveyInfo) -> None:
    """VettingStage enforces strict model output typing, integer bounds, index alignment, and bool masks."""
    det2 = pd.DataFrame(
        {
            "scene_id": np.zeros(2, dtype=np.int64),
            "obs_idx": np.zeros(2, dtype=np.int64),
            "ra": np.array([180.0, 180.01]),
            "dec": np.zeros(2),
            "_draw_cell_i": np.array([0, 1], dtype=np.int64),
            "_draw_cell_j": np.zeros(2, dtype=np.int64),
            "_draw_slot": np.zeros(2, dtype=np.int64),
        }
    )

    class _RawOutModel(VettingModel):
        def __init__(self, dtype: Any, payload: Any) -> None:
            self._dtype = dtype
            self._payload = payload

        @property
        def output_dtype(self) -> Any:
            return self._dtype

        def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
            _ = (features, draws)
            return self._payload  # type: ignore[no-any-return]

    def _run_model(dtype: Any, payload: Any) -> pd.DataFrame:
        w = _make_visit_workspace(simple_survey_info)
        w._products["detections"] = det2
        return _run_vetting_stage(
            w, VettingStage([VettingStep("out_col", _RawOutModel(dtype, payload), action="record")])
        )

    # Boolean output accepts bool/None and rejects floats, ints, and strings.
    out_b = _run_model(pd.BooleanDtype(), [True, None])
    assert out_b["out_col"].dtype == pd.BooleanDtype() and bool(out_b["out_col"].iloc[0]) is True
    assert pd.isna(out_b["out_col"].iloc[1])
    for bad_bool in ([0.5, 1.0], [float("nan"), True], [1, 0], ["True", "False"], np.array([1, 0])):
        with pytest.raises(TypeError):
            _run_model(pd.BooleanDtype(), bad_bool)

    # Integer outputs (pandas & Arrow) reject bools, float truncation, strings, and out-of-range overflow.
    for int_dt in (pd.Int64Dtype(), pd.ArrowDtype(pa.int64())):
        out_i = _run_model(int_dt, [5, None])
        assert int(out_i["out_col"].iloc[0]) == 5 and pd.isna(out_i["out_col"].iloc[1])
        for bad_int in ([True, False], [1.9, 2.0], [1.0, 2.0], ["1", "2"], np.array([1.9, 2.0])):
            with pytest.raises(TypeError):
                _run_model(int_dt, bad_int)
        with pytest.raises(OverflowError):
            _run_model(int_dt, [1 << 63, 0])
    for uint_dt in (pd.UInt64Dtype(), pd.ArrowDtype(pa.uint64())):
        with pytest.raises(OverflowError):
            _run_model(uint_dt, [-1, 0])

    # Float output accepts int/None and rejects bools and strings.
    out_f = _run_model(np.float64, [1, None])
    assert float(out_f["out_col"].iloc[0]) == 1.0 and math.isnan(float(out_f["out_col"].iloc[1]))
    for bad_flt in ([True, False], np.array([True, False]), ["1.5", "2.5"]):
        with pytest.raises(TypeError):
            _run_model(np.float64, bad_flt)

    # Realistic integer index pd.Index([0, 1], int64) is accepted; bool/object/float/shuffled are rejected.
    out_int_idx = _run_model(np.float64, pd.Series([1.0, 2.0], index=pd.Index([0, 1], dtype=np.int64)))
    assert out_int_idx["out_col"].tolist() == [1.0, 2.0]
    for bad_index in (
        pd.Index([1, 0]),
        pd.Index([False, True]),
        pd.Index([False, True], dtype=object),
        pd.Index([0, True], dtype=object),
        pd.Index([0.0, 1.0]),
    ):
        with pytest.raises(ValueError, match="index"):
            _run_model(np.float64, pd.Series([1.0, 2.0], index=bad_index))

    # Wrong length, 2D array, and scalar outputs are rejected.
    with pytest.raises(ValueError):
        _run_model(np.float64, np.array([1.0]))
    with pytest.raises(ValueError):
        _run_model(np.float64, np.zeros((2, 1)))
    with pytest.raises(TypeError):
        _run_model(np.float64, 1.0)

    # Custom filter_mask validation: accepts integer-indexed bool Series, rejects null/non-bool/bad index.
    class _MaskReturnStep(VettingStep):
        def __init__(self, payload: Any) -> None:
            super().__init__("m", ConstantVettingModel(1.0), action="filter", min_score=0.5)
            self._payload = payload

        def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
            _ = (values, detections)
            return self._payload  # type: ignore[no-any-return]

    w_ok = _make_visit_workspace(simple_survey_info)
    w_ok._products["detections"] = det2
    out_m = _run_vetting_stage(
        w_ok,
        VettingStage(
            [
                _MaskReturnStep(
                    pd.Series([True, False], index=pd.Index([0, 1], dtype=np.int64), dtype=pd.BooleanDtype())
                )
            ]
        ),
    )
    assert len(out_m) == 1

    for bad_mask, exc_cls in (
        (pd.Series([True, False], index=pd.Index([False, True])), ValueError),
        (pd.Series([True, False], index=pd.Index([0, True], dtype=object)), ValueError),
        (pd.Series([True, False], index=pd.Index([1, 0])), ValueError),
        (np.array([True]), ValueError),
        (pd.Series([True, pd.NA], dtype=pd.BooleanDtype()), TypeError),
        (pd.Series([1, 0], dtype=np.int64), TypeError),
        (np.array([1, 0], dtype=np.int64), TypeError),
        ([True, None], TypeError),
        ([1, 0], TypeError),
    ):
        w_bad = _make_visit_workspace(simple_survey_info)
        w_bad._products["detections"] = det2
        with pytest.raises(exc_cls):
            _run_vetting_stage(w_bad, VettingStage([_MaskReturnStep(bad_mask)]))


def test_vetting_step_pickle_and_check_compatibility_delegation(simple_survey_info: SurveyInfo) -> None:
    """VettingStep pickles cleanly and delegates check_compatibility to its model."""
    m_ok = _TypedModel(np.float64, required=("snr",))
    step = VettingStep("s_compat", m_ok, column="c_compat", min_score=0.25)
    step.check_compatibility(simple_survey_info, stamp_size=51)
    assert m_ok.compat_calls == 1
    assert "s_compat" in repr(step) and "c_compat" in repr(step)

    step_rt = pickle.loads(pickle.dumps(step))
    assert step_rt.name == "s_compat" and step_rt.column == "c_compat" and step_rt.min_score == 0.25
    assert step_rt.feature_columns == ("snr",)

    step_bad = VettingStep("s_bad", _TypedModel(np.float64, compat_error="missing band"), min_score=0.0)
    with pytest.raises(CompatibilityError, match="missing band"):
        step_bad.check_compatibility(simple_survey_info)


class _ColumnScoreModel(VettingModel):
    """Deterministic model returning a chosen feature column verbatim (testing NaN/inf/chaining)."""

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


class _NormalDrawModel(VettingModel):
    """Stochastic model emitting keyed standard normal draws for independence tests."""

    @property
    def output_dtype(self) -> Any:
        """Return float64 output dtype."""
        return np.dtype(np.float64)

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
        """Return keyed normal draws aligned with features."""
        _ = features
        return draws.normal()


class _SeedDrawModel(VettingModel):
    """Stochastic model emitting keyed uint64 seeds for independence tests."""

    @property
    def output_dtype(self) -> Any:
        """Return nullable UInt64 output dtype."""
        return pd.UInt64Dtype()

    def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
        """Return keyed uint64 seeds."""
        _ = features
        return draws.seeds()


class _CountingStep(VettingStep):
    """Step recording extract_features calls and optionally reading a declared product."""

    def __init__(
        self,
        name: str,
        model: VettingModel,
        *,
        column: str | None = None,
        action: Any = "record",
        min_score: int | float | None = None,
        read_product: str | None = None,
    ) -> None:
        super().__init__(name, model, column=column, action=action, min_score=min_score)
        if read_product is not None:
            self.reads = (read_product,)
        self._read_product = read_product
        self.extract_calls: int = 0

    def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
        """Increment call counter, optionally read declared product, and return empty features."""
        self.extract_calls += 1
        if self._read_product is not None:
            _ = work[self._read_product]
        return pd.DataFrame(index=detections.index)


def _make_empty_component_table() -> ComponentTable:
    """Create a minimal 0-row ComponentTable for direct Workspace unit tests."""
    comp = pd.DataFrame(
        {
            "truth_id": pd.Series([], dtype=np.int64),
            "class_label": pd.Series([], dtype=pd.StringDtype()),
            "part": pd.Series([], dtype=np.int64),
            "row": pd.Series([], dtype=np.int64),
            "group_id": pd.Series([], dtype=pd.StringDtype()),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
        }
    )
    obs = pd.DataFrame(
        {
            "truth_id": pd.Series([], dtype=np.int64),
            "class_label": pd.Series([], dtype=pd.StringDtype()),
            "group_id": pd.Series([], dtype=pd.StringDtype()),
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "obs_idx": pd.Series([], dtype=np.int64),
            "mjd": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=pd.StringDtype()),
            "flux_perfect": pd.Series([], dtype=np.float64),
        }
    )
    return ComponentTable(survey_idx=0, components=comp, observations=obs, params={})


def _make_visit_workspace(
    survey_info: SurveyInfo,
    *,
    seed: int = 42,
    obs_idx: int = 0,
    psf_sigma: float | None = None,
    with_obstable: bool = True,
) -> Workspace:
    """Create a Workspace positioned on a single active visit for VettingStage tests."""
    obstable = survey_info.obstable
    sampler = KeyedSampler(
        seed=seed, survey_name=survey_info.survey_name, obstable=obstable if with_obstable else None
    )
    work = Workspace(
        _make_empty_component_table(),
        survey_info,
        sampler,
        stamp_size=51,
        scene=SceneContext(scene_id=0, region=(0, 0)),
        product_lifetimes={"lazy_prod": "visit", "sib_prod": "visit"},
    )
    sigma_val = (
        float(compute_psf_sigma(obstable, np.array([obs_idx], dtype=np.int64))[0])
        if psf_sigma is None and ("psf_footprint" in obstable or "seeing" in obstable)
        else psf_sigma
    )
    work._set_visit(
        VisitContext(
            obs_idx=obs_idx,
            mjd=float(obstable.get_value_per_row("time", indices=np.array([obs_idx], dtype=np.int64))[0]),
            filter=str(obstable.get_value_per_row("filter", indices=np.array([obs_idx], dtype=np.int64))[0]),
            pixel_scale=float(
                obstable.get_value_per_row("pixel_scale", indices=np.array([obs_idx], dtype=np.int64))[0]
            ),
            rotation=0.0,
            psf_sigma=sigma_val,
            sigma_f=None,
        )
    )
    return work


def _run_vetting_stage(work: Workspace, stage: VettingStage, stage_index: int = 1) -> Any:
    """Execute ``stage.run(work)`` inside its declared Workspace permission frame."""
    with work._stage_scope(
        stage_index,
        stage,
        reads=frozenset(stage.reads),
        writes=frozenset(w.name if isinstance(w, ProductSpec) else w for w in stage.writes),
        nested_specs={},
    ):
        stage.run(work)
    return work._get_internal("detections")


def test_vetting_stage_init_aggregation_and_validation(simple_survey_info: SurveyInfo) -> None:
    """VettingStage aggregates step metadata, handles intra-stage chaining, and validates errors."""
    assert issubclass(VettingStage, BaseVettingStage)
    empty_st = VettingStage()
    assert empty_st.steps == ()
    assert empty_st.reads == ("detections",)
    assert empty_st.writes == ("detections",)
    assert empty_st.provides_columns == {}
    assert empty_st.columns == ()
    assert empty_st.reads_columns == {}

    class _StepWithMeta(VettingStep):
        reads: tuple[str, ...] = ("components",)
        params: Mapping[str, tuple[str, ...]] = {"SNIa": ("host.z",)}
        group_invariant_params: Mapping[str, tuple[str, ...]] = {"glSNIa": ("lens.ra",)}

    s1 = _StepWithMeta("step1", ConstantVettingModel(0.9), column="c1", action="record")
    s2 = VettingStep(
        "step2", ConstantVettingModel(0.8), column="c2", min_score=0.5, feature_columns=("snr", "c1")
    )
    stage = VettingStage([s1, s2])
    assert stage.steps == (s1, s2)
    assert stage.reads == ("detections", "components")
    assert stage.columns == (s1.column_spec, s2.column_spec)
    # c1 is satisfied intra-stage by s1, so only upstream 'snr' is promoted.
    assert stage.reads_columns == {"detections": ("snr",)}
    assert stage.params == {"SNIa": ("host.z",)}
    assert stage.group_invariant_params == {"glSNIa": ("lens.ra",)}

    # Reversing s2 before s1 leaves c1 unsatisfied intra-stage, so c1 is promoted for Rule 6.
    stage_rev = VettingStage([s2, s1])
    assert stage_rev.reads_columns == {"detections": ("snr", "c1")}

    # check_compatibility validates SurveyInfo and delegates to steps.
    m_cnt = _TypedModel(np.float64)
    st_c = VettingStage([VettingStep("chk", m_cnt, action="record")])
    st_c.check_compatibility(simple_survey_info, stamp_size=51)
    assert m_cnt.compat_calls == 1
    with pytest.raises(CompatibilityError):
        st_c.check_compatibility("not_survey_info")  # type: ignore[arg-type]

    # Validation errors.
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

    bad_reads_step = VettingStep("br", ConstantVettingModel(1.0), action="record")
    bad_reads_step.reads = "components"  # type: ignore[assignment]
    with pytest.raises(ValueError):
        VettingStage([bad_reads_step])

    bad_rc_step = VettingStep("brc", ConstantVettingModel(1.0), action="record")
    bad_rc_step.reads_columns = {"detections": "snr"}  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        VettingStage([bad_rc_step])

    bad_params_step = VettingStep("bp", ConstantVettingModel(1.0), action="record")
    bad_params_step.params = {"SN": "host.z"}  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        VettingStage([bad_params_step])

    bad_hist_step = VettingStep("bh", ConstantVettingModel(1.0), action="record")
    bad_hist_step.reads = ("history",)
    bad_hist_step.reads_columns = {"history": ("snr",)}
    with pytest.raises(ValueError, match="history"):
        VettingStage([bad_hist_step])

    bad_undecl_step = VettingStep("bu", ConstantVettingModel(1.0), action="record")
    bad_undecl_step.reads_columns = {"components": ("ra",)}
    with pytest.raises(ValueError, match="components"):
        VettingStage([bad_undecl_step])


def test_vetting_stage_filter_vs_record_and_sequential_depletion(simple_survey_info: SurveyInfo) -> None:
    """VettingStage enforces filter vs record, index normalization, depletion skip, and collisions."""
    base_det = pd.DataFrame(
        {
            "scene_id": np.zeros(6, dtype=np.int64),
            "obs_idx": np.zeros(6, dtype=np.int64),
            "ra": np.full(6, 180.0, dtype=np.float64),
            "dec": np.full(6, 0.0, dtype=np.float64),
            "snr": np.array([10.0, 0.2, float("nan"), float("inf"), float("-inf"), 0.5], dtype=np.float64),
            "_draw_cell_i": np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
            "_draw_cell_j": np.zeros(6, dtype=np.int64),
            "_draw_slot": np.zeros(6, dtype=np.int64),
        },
        index=[2, 5, 9, 11, 13, 17],
    )

    # Empty VettingStage preserves detections cleanly with reset RangeIndex.
    w_empty = _make_visit_workspace(simple_survey_info)
    w_empty._products["detections"] = base_det
    out_empty = _run_vetting_stage(w_empty, VettingStage())
    assert len(out_empty) == 6 and out_empty.index.equals(pd.RangeIndex(6))

    # work.visit is None raises CompatibilityError; non-DataFrame raises TypeError.
    w_novisit = _make_visit_workspace(simple_survey_info)
    w_novisit._set_visit(None)
    with pytest.raises(CompatibilityError):
        _run_vetting_stage(w_novisit, VettingStage())
    w_bad = _make_visit_workspace(simple_survey_info)
    w_bad._products["detections"] = "bad_table"
    with pytest.raises(TypeError):
        _run_vetting_stage(w_bad, VettingStage())

    # Record standalone preserves all 6 rows (including NaN, +inf, and -inf) unchanged.
    s_rec = VettingStep("rec", _ColumnScoreModel("snr"), column="rec_snr", action="record")
    w_rec = _make_visit_workspace(simple_survey_info)
    w_rec._products["detections"] = base_det
    out_rec = _run_vetting_stage(w_rec, VettingStage([s_rec]))
    assert len(out_rec) == 6 and out_rec.index.equals(pd.RangeIndex(6))
    rec_vals = out_rec["rec_snr"].to_numpy(dtype=np.float64)
    assert np.array_equal(rec_vals, base_det["snr"].to_numpy(dtype=np.float64), equal_nan=True)
    assert np.isnan(rec_vals[2]) and np.isposinf(rec_vals[3]) and np.isneginf(rec_vals[4])

    # Chained record + filter drops <0.5, NaN, +inf, and -inf while keeping ==0.5.
    s_flt = VettingStep("flt", _ColumnScoreModel("rec_snr"), column="flt_snr", action="filter", min_score=0.5)
    w_rf = _make_visit_workspace(simple_survey_info)
    w_rf._products["detections"] = base_det
    out_rf = _run_vetting_stage(w_rf, VettingStage([s_rec, s_flt]))
    assert len(out_rf) == 2
    assert out_rf.index.equals(pd.RangeIndex(2))
    assert np.array_equal(out_rf["flt_snr"].to_numpy(dtype=np.float64), np.array([10.0, 0.5]))

    # Step 1 depletes all rows -> Step 2 (requiring an on_demand producer) is NOT invoked,
    # lazy_calls stays 0, yet Step 2's typed empty column is still attached.
    dep_lazy_calls = 0

    class _DepLazyProd(Stage):
        scope = "visit"
        on_demand = True
        reads = ()
        writes = (ProductSpec("lazy_prod", "visit"),)

        def run(self, work: Workspace) -> None:
            nonlocal dep_lazy_calls
            dep_lazy_calls += 1
            work["lazy_prod"] = "should_not_build"

    s_drop_all = VettingStep("drop_all", ConstantVettingModel(0.0), column="s1", min_score=0.5)
    s_after = _CountingStep(
        "after", ConstantVettingModel(pass_rate=0.5), column="s2", action="record", read_product="lazy_prod"
    )
    w_dep = _make_visit_workspace(simple_survey_info)
    w_dep._register_on_demand(
        "lazy_prod",
        stage_index=0,
        stage=_DepLazyProd(),
        reads=frozenset(),
        writes=frozenset({"lazy_prod"}),
        nested_specs={},
        scope="visit",
    )
    w_dep._products["detections"] = base_det
    out_dep = _run_vetting_stage(w_dep, VettingStage([s_drop_all, s_after]))
    assert len(out_dep) == 0
    assert s_after.extract_calls == 0 and dep_lazy_calls == 0
    assert "s1" in out_dep.columns and out_dep["s1"].dtype == np.float64
    assert "s2" in out_dep.columns and out_dep["s2"].dtype == pd.BooleanDtype()

    # Custom filter_mask subclass without min_score executes cleanly through VettingStage.run.
    class _TagModel(VettingModel):
        @property
        def output_dtype(self) -> Any:
            return pd.StringDtype()

        def evaluate(self, features: pd.DataFrame, draws: DetectionDraws) -> pd.Series | NDArray[Any]:
            _ = draws
            return pd.Series(
                ["good" if i % 2 == 0 else "bad" for i in range(len(features))],
                index=features.index,
                dtype=pd.StringDtype(),
            )

    w_cf = _make_visit_workspace(simple_survey_info)
    w_cf._products["detections"] = base_det
    out_cf = _run_vetting_stage(
        w_cf, VettingStage([_CustomFilterStep("tag_cut", _TagModel(), action="filter")])
    )
    assert len(out_cf) == 3 and all(out_cf["tag_cut"] == "good")

    # Pre-existing output column collision raises ValueError on both non-empty and 0-row frames.
    colliding = base_det.copy()
    colliding["dup_out"] = 1.0
    for frame in (colliding, colliding.iloc[:0]):
        w_col = _make_visit_workspace(simple_survey_info)
        w_col._products["detections"] = frame
        with pytest.raises(ValueError, match="dup_out"):
            _run_vetting_stage(
                w_col,
                VettingStage(
                    [VettingStep("s", ConstantVettingModel(1.0), column="dup_out", action="record")]
                ),
            )


def test_vetting_stage_zero_row_and_none_preserve_lazy_on_demand(simple_survey_info: SurveyInfo) -> None:
    """None and 0-row detections attach typed columns without triggering on_demand producers."""
    lazy_calls = 0

    class _LazyProd(Stage):
        scope = "visit"
        on_demand = True
        reads = ()
        writes = (ProductSpec("lazy_prod", "visit"),)

        def run(self, work: Workspace) -> None:
            nonlocal lazy_calls
            lazy_calls += 1
            work["lazy_prod"] = "built"

    for initial in (None, empty_detections_frame()):
        lazy_calls = 0
        w = _make_visit_workspace(simple_survey_info)
        w._register_on_demand(
            "lazy_prod",
            stage_index=0,
            stage=_LazyProd(),
            reads=frozenset(),
            writes=frozenset({"lazy_prod"}),
            nested_specs={},
            scope="visit",
        )
        w._products["detections"] = initial
        s1 = _CountingStep(
            "s_flt", ConstantVettingModel(1.0), column="f_col", action="record", read_product="lazy_prod"
        )
        s2 = _CountingStep("s_bool", ConstantVettingModel(pass_rate=0.5), column="b_col", action="record")
        out = _run_vetting_stage(w, VettingStage([s1, s2]))
        assert len(out) == 0
        assert lazy_calls == 0 and s1.extract_calls == 0 and s2.extract_calls == 0
        assert out["f_col"].dtype == np.float64
        assert out["b_col"].dtype == pd.BooleanDtype()


def test_vetting_stage_step_workspace_isolation(simple_survey_info: SurveyInfo) -> None:
    """Steps see only declared reads, get read-only auxiliary arrays, and cannot corrupt detections."""
    det = pd.DataFrame(
        {
            "scene_id": np.zeros(2, dtype=np.int64),
            "obs_idx": np.zeros(2, dtype=np.int64),
            "ra": np.array([180.0, 180.01]),
            "dec": np.array([0.0, 0.0]),
            "snr": np.array([8.0, 9.0]),
            "_draw_cell_i": np.array([0, 1], dtype=np.int64),
            "_draw_cell_j": np.zeros(2, dtype=np.int64),
            "_draw_slot": np.zeros(2, dtype=np.int64),
        }
    )

    class _ReadSiblingStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = work["sib_prod"]
            return pd.DataFrame(index=detections.index)

    class _ReadDetectionsProductStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = work["detections"]
            return pd.DataFrame(index=detections.index)

    class _WriteWorkspaceStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            work["detections"] = detections
            return pd.DataFrame(index=detections.index)

    class _DeferPayloadStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            work.defer_payload("k", None, None)
            return pd.DataFrame(index=detections.index)

    class _AddNestedRowsStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            work.add_nested_rows("t", [])
            return pd.DataFrame(index=detections.index)

    class _MutateDetectionsAndReadAuxStep(VettingStep):
        reads: tuple[str, ...] = ("sib_prod", "sib_series")

        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            detections.loc[:, "snr"] = -999.0
            aux = work["sib_prod"]
            assert isinstance(aux, np.ndarray) and aux.flags.writeable is False
            with pytest.raises(ValueError, match="read-only"):
                aux[0] = -1.0
            aux_ser = work["sib_series"]
            assert isinstance(aux_ser, pd.Series)
            aux_ser.iloc[0] = -777.0
            return pd.DataFrame(index=pd.Index([0, 1], dtype=np.int64))

        def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
            values.iloc[0] = -999.0
            detections.loc[:, "snr"] = -888.0
            return np.ones(len(detections), dtype=np.bool_)

    class _BadIndexExtractStep(VettingStep):
        def __init__(self, name: str, bad_index: pd.Index) -> None:
            super().__init__(name, ConstantVettingModel(1.0), action="record")
            self._bad_index = bad_index

        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = work
            return pd.DataFrame({"snr": detections["snr"].to_numpy()}, index=self._bad_index)

    class _NonDataFrameExtractStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = (work, detections)
            return {"snr": [1.0, 2.0]}  # type: ignore[return-value]

    class _WrongLengthExtractStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = work
            return pd.DataFrame(index=pd.RangeIndex(len(detections) - 1))

    class _MissingReqFeatureStep(VettingStep):
        def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
            _ = work
            return pd.DataFrame(index=detections.index)

    # 1. Sibling product read isolation: Step 1 declares sib_prod; Step 2 does not -> WorkspaceAccessError.
    s_owner = _CountingStep("owner", ConstantVettingModel(1.0), column="c0", read_product="sib_prod")
    s_thief = _ReadSiblingStep("thief", ConstantVettingModel(1.0), column="c1", action="record")
    w1 = _make_visit_workspace(simple_survey_info)
    w1._products["sib_prod"] = "secret"
    w1._products["detections"] = det
    with pytest.raises(WorkspaceAccessError, match="sib_prod"):
        _run_vetting_stage(w1, VettingStage([s_owner, s_thief]))

    # 2. Reading detections, writing products, deferring payloads, or adding nested rows fails.
    for bad_cls in (
        _ReadDetectionsProductStep,
        _WriteWorkspaceStep,
        _DeferPayloadStep,
        _AddNestedRowsStep,
    ):
        w_bad = _make_visit_workspace(simple_survey_info)
        w_bad._products["detections"] = det
        with pytest.raises(WorkspaceAccessError):
            _run_vetting_stage(
                w_bad, VettingStage([bad_cls("b", ConstantVettingModel(1.0), action="record")])
            )

    # 3. Mutating detections/values/Series copies leaves originals untouched (with zero warnings),
    #    aux ndarray is read-only, and integer-dtype index pd.Index([0, 1], int64) is accepted.
    w_mut = _make_visit_workspace(simple_survey_info)
    aux_arr = np.array([1.0, 2.0], dtype=np.float64)
    aux_ser = pd.Series([3.0, 4.0], dtype=np.float64)
    w_mut._products["sib_prod"] = aux_arr
    w_mut._products["sib_series"] = aux_ser
    w_mut._products["detections"] = det
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_mut = _run_vetting_stage(
            w_mut,
            VettingStage(
                [
                    _MutateDetectionsAndReadAuxStep(
                        "m", ConstantVettingModel(1.0), action="filter", min_score=0.5
                    )
                ]
            ),
        )
    assert np.array_equal(out_mut["snr"].to_numpy(), np.array([8.0, 9.0]))
    assert np.array_equal(out_mut["m"].to_numpy(dtype=np.float64), np.array([1.0, 1.0]))
    assert np.array_equal(aux_arr, np.array([1.0, 2.0]))
    assert np.array_equal(aux_ser.to_numpy(), np.array([3.0, 4.0]))

    # 4. Non-DataFrame, wrong-length, mismatched/non-int index, and missing required_features fail.
    for bad_idx in (
        pd.Index([1, 0]),
        pd.Index([False, True]),
        pd.Index([0, True], dtype=object),
        pd.Index([0.0, 1.0]),
    ):
        w_idx = _make_visit_workspace(simple_survey_info)
        w_idx._products["detections"] = det
        with pytest.raises(ValueError, match="index"):
            _run_vetting_stage(w_idx, VettingStage([_BadIndexExtractStep("bi", bad_idx)]))

    w_ndf = _make_visit_workspace(simple_survey_info)
    w_ndf._products["detections"] = det
    with pytest.raises(TypeError, match="DataFrame"):
        _run_vetting_stage(
            w_ndf, VettingStage([_NonDataFrameExtractStep("ndf", ConstantVettingModel(1.0), action="record")])
        )

    w_wlen = _make_visit_workspace(simple_survey_info)
    w_wlen._products["detections"] = det
    with pytest.raises(ValueError, match="rows"):
        _run_vetting_stage(
            w_wlen, VettingStage([_WrongLengthExtractStep("wl", ConstantVettingModel(1.0), action="record")])
        )

    w_miss = _make_visit_workspace(simple_survey_info)
    w_miss._products["detections"] = det
    with pytest.raises(ValueError, match="need_me"):
        _run_vetting_stage(
            w_miss,
            VettingStage(
                [
                    _MissingReqFeatureStep(
                        "mr", _TypedModel(np.float64, required=("need_me",)), action="record"
                    )
                ]
            ),
        )


def test_vetting_stage_keyed_per_detection_step_independence_oracle(simple_survey_info: SurveyInfo) -> None:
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

    def _run(steps: Sequence[VettingStep], frame: pd.DataFrame) -> pd.DataFrame:
        w = _make_visit_workspace(simple_survey_info, seed=777)
        w._products["detections"] = frame
        return _run_vetting_stage(w, VettingStage(steps))

    step_norm = VettingStep("target_norm", _NormalDrawModel(), column="z_draw", action="record")
    step_seed = VettingStep("target_seed", _SeedDrawModel(), column="s_draw", action="record")
    step_bern = VettingStep(
        "target_bern", ConstantVettingModel(pass_rate=0.5), column="b_draw", action="record"
    )
    step_other = VettingStep(
        "other_rec", ConstantVettingModel(pass_rate=0.5), column="o_draw", action="record"
    )
    step_drop_d0 = VettingStep(
        "drop_d0", _ColumnScoreModel("snr"), column="snr_cut", action="filter", min_score=5.0
    )

    ref = _run([step_norm, step_seed, step_bern], det).set_index("tag")
    prepended = _run([step_other, step_norm, step_seed, step_bern], det).set_index("tag")
    appended = _run([step_norm, step_seed, step_bern, step_other], det).set_index("tag")
    reordered = _run([step_bern, step_norm, step_seed], det).set_index("tag")
    dropped = _run([step_drop_d0, step_norm, step_seed, step_bern], det).set_index("tag")
    shuffled = _run(
        [step_norm, step_seed, step_bern], det.iloc[[4, 1, 3, 0, 2]].reset_index(drop=True)
    ).set_index("tag")

    surviving = ["d1", "d2", "d3", "d4"]
    for variant in (prepended, appended, reordered, dropped, shuffled):
        for col in ("z_draw", "s_draw", "b_draw"):
            assert variant.loc[surviving, col].equals(ref.loc[surviving, col])

    # Two chained VettingStages with distinct step names yield independent Bernoulli draws (~25% retention).
    n = 4_000
    many = pd.DataFrame(
        {
            "scene_id": np.zeros(n, dtype=np.int64),
            "obs_idx": np.zeros(n, dtype=np.int64),
            "ra": np.full(n, 180.0),
            "dec": np.full(n, 0.0),
            "_draw_cell_i": np.arange(n, dtype=np.int64) - 2_000,
            "_draw_cell_j": np.zeros(n, dtype=np.int64),
            "_draw_slot": np.zeros(n, dtype=np.int64),
        }
    )
    w_chain = _make_visit_workspace(simple_survey_info, seed=888)
    w_chain._products["detections"] = many
    st_a = VettingStage([VettingStep("cut_a", ConstantVettingModel(pass_rate=0.5), column="pa")])
    st_b = VettingStage([VettingStep("cut_b", ConstantVettingModel(pass_rate=0.5), column="pb")])
    _run_vetting_stage(w_chain, st_a, stage_index=1)
    out_chain = _run_vetting_stage(w_chain, st_b, stage_index=2)
    frac = len(out_chain) / n
    assert abs(frac - 0.25) < 4.0 * math.sqrt(0.25 * 0.75 / n)


def test_vetting_stage_image_keys_and_keyless_fallback(simple_survey_info: SurveyInfo) -> None:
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
    w_img = _make_visit_workspace(simple_survey_info, seed=101, psf_sigma=None)
    w_img._visit = VisitContext(
        obs_idx=0, mjd=60000.0, filter="r", pixel_scale=0.2, rotation=0.0, psf_sigma=None, sigma_f=None
    )
    w_img._products["detections"] = img_det
    s_img = VettingStep("img_z", _NormalDrawModel(), column="z_img", action="record")
    out_img = _run_vetting_stage(w_img, VettingStage([s_img]))
    assert out_img["z_img"].notna().all()

    # Reordered image rows yield bit-identical draws per pixel key.
    w_img2 = _make_visit_workspace(simple_survey_info, seed=101, psf_sigma=None)
    w_img2._visit = w_img.visit
    w_img2._products["detections"] = img_det.iloc[[2, 0, 1]].reset_index(drop=True)
    out_img2 = _run_vetting_stage(w_img2, VettingStage([s_img]))
    assert np.array_equal(
        out_img2["z_img"].to_numpy(dtype=np.float64),
        out_img["z_img"].to_numpy(dtype=np.float64)[[2, 0, 1]],
    )

    # 2. Mixed, partial (non-empty and 0-row), duplicate, negative _draw_slot, and bad coords fail.
    mixed = img_det.copy()
    mixed["_draw_cell_i"] = np.array([0, 1, 2], dtype=np.int64)
    partial_tab = pd.DataFrame({"_draw_cell_i": [0], "_draw_cell_j": [0]})
    partial_img = pd.DataFrame({"_peak_px_i": [0]})
    dup_img = img_det.iloc[[0, 0]].reset_index(drop=True)
    neg_slot = pd.DataFrame(
        {
            "_draw_cell_i": np.array([0], dtype=np.int64),
            "_draw_cell_j": np.array([0], dtype=np.int64),
            "_draw_slot": np.array([-1], dtype=np.int64),
        }
    )
    bad_ra_bool = pd.DataFrame({"ra": pd.Series([True, False], dtype=np.bool_), "dec": [0.0, 0.0]})
    bad_ra_nan = pd.DataFrame({"ra": [float("nan"), 180.0], "dec": [0.0, 0.0]})
    for bad_df in (
        mixed,
        mixed.iloc[:0],
        partial_tab,
        partial_tab.iloc[:0],
        partial_img,
        partial_img.iloc[:0],
        dup_img,
        neg_slot,
        bad_ra_bool,
        bad_ra_nan,
    ):
        w_bad = _make_visit_workspace(simple_survey_info)
        w_bad._products["detections"] = bad_df
        with pytest.raises(ValueError):
            _run_vetting_stage(
                w_bad, VettingStage([VettingStep("s", ConstantVettingModel(1.0), action="record")])
            )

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
    w_kl = _make_visit_workspace(simple_survey_info, seed=303)
    w_kl._products["detections"] = keyless
    cx, cy = w_kl.sampler.sky_to_tangent(keyless["ra"], keyless["dec"], 0)
    exp_ci, exp_cj = w_kl.sampler.sky_to_cell(keyless["ra"], keyless["dec"], 0)
    exp_slot = assign_draw_slots(exp_ci, exp_cj, cx, cy)
    assert exp_ci[0] == exp_ci[1] and exp_cj[0] == exp_cj[1] and exp_slot[0] == 0 and exp_slot[1] == 1

    # Stage 1 derives keys, drops k0 (slot=0); Stage 2 must still see k1 with persisted slot=1!
    st1 = VettingStage(
        [VettingStep("drop_k0", _ColumnScoreModel("snr"), column="c_snr", action="filter", min_score=5.0)]
    )
    st2 = VettingStage([VettingStep("z2", _NormalDrawModel(), column="z2", action="record")])
    out1 = _run_vetting_stage(w_kl, st1, stage_index=1)
    assert np.array_equal(out1["_draw_slot"].to_numpy(dtype=np.int64), np.array([1, 0]))
    out2 = _run_vetting_stage(w_kl, st2, stage_index=2)

    # Compare against pre-keyed reference where k1 has slot=1.
    w_ref = _make_visit_workspace(simple_survey_info, seed=303)
    ref_df = keyless.copy()
    ref_df["_draw_cell_i"] = exp_ci
    ref_df["_draw_cell_j"] = exp_cj
    ref_df["_draw_slot"] = exp_slot
    w_ref._products["detections"] = ref_df.iloc[[1, 2]].reset_index(drop=True)
    out_ref = _run_vetting_stage(w_ref, st2, stage_index=2)
    assert np.array_equal(out2["z2"].to_numpy(dtype=np.float64), out_ref["z2"].to_numpy(dtype=np.float64))

    # Keyless detections without psf_sigma or without obstable raise CompatibilityError.
    w_nosig = _make_visit_workspace(simple_survey_info, psf_sigma=None)
    w_nosig._visit = VisitContext(
        obs_idx=0, mjd=60000.0, filter="r", pixel_scale=0.2, rotation=0.0, psf_sigma=None, sigma_f=None
    )
    w_nosig._products["detections"] = keyless
    with pytest.raises(CompatibilityError):
        _run_vetting_stage(w_nosig, st2)

    w_noobs = _make_visit_workspace(simple_survey_info, with_obstable=False)
    w_noobs._products["detections"] = keyless
    with pytest.raises(CompatibilityError):
        _run_vetting_stage(w_noobs, st2)


def _make_end_to_end_survey(
    *,
    seeing: float = 0.8,
    pixel_scale: float = 0.2,
    filters: tuple[str, ...] = ("r", "g"),
    n_visits: int = 2,
    ra_pointing: float = 180.0,
    dec_pointing: float = 0.0,
    survey_name: str = "vet_e2e",
) -> SurveyInfo:
    """Build a synthetic multi-visit photometric SurveyInfo for end-to-end vetting tests."""
    psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2
    filt_list = [filters[i % len(filters)] for i in range(n_visits)]
    df = pd.DataFrame(
        {
            "ra": np.full(n_visits, ra_pointing, dtype=np.float64),
            "dec": np.full(n_visits, dec_pointing, dtype=np.float64),
            "time": 60000.0 + np.arange(n_visits, dtype=np.float64),
            "filter": filt_list,
            "seeing": np.full(n_visits, seeing, dtype=np.float64),
            "psf_footprint": np.full(n_visits, psf_footprint, dtype=np.float64),
            "exptime": np.full(n_visits, 30.0, dtype=np.float64),
            "sky_bg_e": np.full(n_visits, 500.0, dtype=np.float64),
            "zp": np.full(n_visits, 0.1, dtype=np.float64),
            "read_noise": np.full(n_visits, 5.0, dtype=np.float64),
            "dark_current": np.full(n_visits, 0.01, dtype=np.float64),
        }
    )
    obstable = ObsTable(df, pixel_scale=pixel_scale, survey_name=survey_name)
    pbs = PassbandGroup(
        [
            Passband(
                np.array([[4500.0 + i * 1000.0, 1.0], [5500.0 + i * 1000.0, 1.0]]),
                survey=survey_name,
                filter_name=f,
            )
            for i, f in enumerate(sorted(set(filters)))
        ]
    )
    return SurveyInfo(
        obstable=obstable,
        passbands=pbs,
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name=survey_name,
    )


def _assert_nested_frames_equal(
    left: NestedFrame,
    right: NestedFrame,
    *,
    ignore_object_id_and_order: bool = False,
    ignore_truth_ids: bool = False,
) -> None:
    """Assert exact bit-identity of two emulated NestedFrames (optionally ignoring partition IDs/order)."""
    assert len(left) == len(right)
    if not ignore_object_id_and_order and not ignore_truth_ids:
        assert np.array_equal(left["object_id"].to_numpy(), right["object_id"].to_numpy())

    def _row_key(df: NestedFrame, idx: int) -> tuple[float, float, float, float, int]:
        return (
            float(df["first_mjd"].iloc[idx]),
            float(df["last_mjd"].iloc[idx]),
            float(df["ra"].iloc[idx]),
            float(df["dec"].iloc[idx]),
            int(df["n_detections"].iloc[idx]),
        )

    l_order = (
        sorted(range(len(left)), key=lambda i: _row_key(left, i))
        if ignore_object_id_and_order
        else list(range(len(left)))
    )
    r_order = (
        sorted(range(len(right)), key=lambda i: _row_key(right, i))
        if ignore_object_id_and_order
        else list(range(len(right)))
    )

    top_cols = [c for c in left.columns if c not in ("object_id", "lightcurve", "truth")]
    for li, ri in zip(l_order, r_order, strict=True):
        if not ignore_object_id_and_order and not ignore_truth_ids:
            assert int(left["object_id"].iloc[li]) == int(right["object_id"].iloc[ri])
        for col in top_cols:
            lv = left[col].iloc[li]
            rv = right[col].iloc[ri]
            if pd.isna(lv) and pd.isna(rv):
                continue
            assert lv == rv, f"Top-level mismatch in {col}: {lv} vs {rv}"

        lc_l = left["lightcurve"].iloc[li].reset_index(drop=True)
        lc_r = right["lightcurve"].iloc[ri].reset_index(drop=True)
        pd.testing.assert_frame_equal(lc_l, lc_r, check_exact=True, check_dtype=True)

        tr_l = left["truth"].iloc[li].reset_index(drop=True)
        tr_r = right["truth"].iloc[ri].reset_index(drop=True)
        if ignore_truth_ids:
            assert sorted(tr_l["class_label"].tolist()) == sorted(tr_r["class_label"].tolist())
            assert len(tr_l) == len(tr_r)
        else:
            pd.testing.assert_frame_equal(tr_l, tr_r, check_exact=True, check_dtype=True)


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


def test_pipeline_emulator_validation_rules_with_vetting_stage(
    simple_survey_info: SurveyInfo,
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """PipelineEmulator enforces Rules 2/4/6, forwards params/group_invariant_params, and checks compat."""

    # Rule 2: step reading nonexistent product raises PipelineOrderError at PipelineEmulator construction.
    class _MissingProdStep(VettingStep):
        reads: tuple[str, ...] = ("nonexistent_prod",)

    with pytest.raises(PipelineOrderError, match="nonexistent_prod"):
        PipelineEmulator(
            [
                SceneStage(),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                VettingStage([_MissingProdStep("bad_r", ConstantVettingModel(1.0), action="record")]),
                AssociationStage(),
            ],
            stamp_size=51,
        )

    # Rule 4: two VettingStages declaring same output column, or colliding with upstream stage column.
    with pytest.raises(PipelineOrderError, match="dup_vet"):
        PipelineEmulator(
            [
                SceneStage(),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                VettingStage(
                    [VettingStep("v1", ConstantVettingModel(1.0), column="dup_vet", action="record")]
                ),
                VettingStage(
                    [VettingStep("v2", ConstantVettingModel(1.0), column="dup_vet", action="record")]
                ),
                AssociationStage(),
            ],
            stamp_size=51,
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

    # Rule 6: unknown upstream detection column raises PipelineOrderError.
    with pytest.raises(PipelineOrderError, match="extendedness"):
        PipelineEmulator(
            [
                SceneStage(),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                VettingStage(
                    [
                        VettingStep(
                            "need_ext",
                            ConstantVettingModel(1.0),
                            min_score=0.5,
                            feature_columns=("extendedness",),
                        )
                    ]
                ),
                AssociationStage(),
            ],
            stamp_size=51,
        )

    # Rule 6 intra-stage chaining: [Step1(col='c1'), Step2(feature_columns=('snr', 'c1'))] passes;
    # reversed [Step2, Step1] fails.
    s_c1 = VettingStep("s_c1", ConstantVettingModel(1.0), column="c1", action="record")
    s_c2 = VettingStep(
        "s_c2", ConstantVettingModel(1.0), column="c2", min_score=0.5, feature_columns=("snr", "c1")
    )
    emu_chain = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage([s_c1, s_c2]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    emu_chain.check_compatibility(simple_survey_info)

    with pytest.raises(PipelineOrderError, match="c1"):
        PipelineEmulator(
            [
                SceneStage(),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                VettingStage([s_c2, s_c1]),
                AssociationStage(),
            ],
            stamp_size=51,
        )

    # Subclass refining self.reads_columns after super().__init__ cannot bypass Rule 6 for feature_columns.
    class _RefinedReadsColsStep(VettingStep):
        def __init__(self) -> None:
            super().__init__(
                "refined", ConstantVettingModel(1.0), column="c_ref", min_score=0.5, feature_columns=("c1",)
            )
            self.reads_columns = {"detections": ("snr",)}

    PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage([s_c1, _RefinedReadsColsStep()]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    with pytest.raises(PipelineOrderError, match="c1"):
        PipelineEmulator(
            [
                SceneStage(),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                VettingStage([_RefinedReadsColsStep(), s_c1]),
                AssociationStage(),
            ],
            stamp_size=51,
        )

    # PipelineEmulator.check_compatibility delegates through VettingStage -> VettingStep -> VettingModel.
    m_ok = _TypedModel(np.float64)
    emu_compat_ok = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage([VettingStep("chk_ok", m_ok, action="record")]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    emu_compat_ok.check_compatibility(simple_survey_info)
    assert m_ok.compat_calls == 1

    emu_compat_bad = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage(
                [VettingStep("chk_bad", _TypedModel(np.float64, compat_error="bad survey"), action="record")]
            ),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    with pytest.raises(CompatibilityError, match="bad survey"):
        emu_compat_bad.check_compatibility(simple_survey_info)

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

    emu_params = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage([_ParamReadingStep("p_step", ConstantVettingModel(1.0), action="record")]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    nf_sn = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 250.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ],
        params={"host.z": [0.42], "unused.p": [9.9]},
    )
    emulate_products(
        {"SN": nf_sn},
        [simple_survey_info],
        emulators={"test_survey": emu_params},
        rng=7,
        progress_bar=False,
    )
    assert observed_param_cols and all(
        "host.z" in cols and "unused.p" not in cols for cols in observed_param_cols
    )

    # Mismatched group_invariant_params across same group raises ValueError at emulate_products().
    nf_glsn_bad = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 250.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
            {
                "id": 1,
                "ra": 180.0002,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 250.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
        ],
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
            snrs = [12.0, 2.0, 8.0]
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
                    "snr": np.array(snrs, dtype=np.float64),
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
    nf_in = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 150.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    out = emulate_products(
        {"SN": nf_in},
        [simple_survey_info],
        emulators={"test_survey": emu},
        rng=123,
        progress_bar=False,
    )["test_survey"]

    surviving_payload_values = sorted(p.payload for p in delivered)
    assert surviving_payload_values == ["stamp_0_keep_hi", "stamp_0_keep_mid"]
    surviving_oids = set(out["object_id"].tolist())
    assert len(surviving_oids) == 2
    assert all(p.object_id in surviving_oids and p.stage_key == "cutouts" for p in delivered)


def test_end_to_end_tabular_vetting_blended_zero_object_blinding_and_invariance(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Full PR 3+4+5 pipeline satisfies dtypes, 0-object schema, blinding, shuffle, spawn, and HATS parity."""
    info = _make_end_to_end_survey(seeing=0.8, pixel_scale=0.2, filters=("r", "g"), n_visits=2)
    rng_pos = np.random.default_rng(707)
    rows: list[dict[str, Any]] = []
    cid = 0

    # 3 coincident components at (181.0, 1.0).
    for f_val in (80.0, 90.0, 110.0):
        rows.append(
            {
                "id": cid,
                "ra": 181.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": f_val, "survey_idx": 0, "obs_idx": 0},
                    {
                        "mjd": 60001.0,
                        "filter": "g",
                        "flux_perfect": 0.8 * f_val,
                        "survey_idx": 0,
                        "obs_idx": 1,
                    },
                ],
            }
        )
        cid += 1

    # Blended 2-component pair (~0.6") straddling the RA=180 / Dec=0 HEALPix order-3 pixel boundary.
    for dra, ddec, f_val in ((-0.00008, -0.00008, 220.0), (0.00008, 0.00006, 180.0)):
        rows.append(
            {
                "id": cid,
                "ra": 180.0 + dra,
                "dec": 0.0 + ddec,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": f_val, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": f_val, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        )
        cid += 1

    # 18 scattered isolated sources with a mix of bright (passes snr>=12) and faint (fails snr>=12) visits.
    for idx_s in range(18):
        ra_s = float(180.0 + rng_pos.uniform(-6.0, 6.0))
        dec_s = float(rng_pos.uniform(-6.0, 6.0))
        f_r = 85.0 if idx_s % 3 == 0 else 260.0
        f_g = 240.0 if idx_s % 2 == 0 else 80.0
        rows.append(
            {
                "id": cid,
                "ra": ra_s,
                "dec": dec_s,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": f_r, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": f_g, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        )
        cid += 1

    nf_orig = make_nested_frame(rows)
    perm_idx = rng_pos.permutation(len(rows)).tolist()
    shuffled_same_ids = [rows[i] for i in perm_idx]
    nf_shuf_same_ids = make_nested_frame(shuffled_same_ids)
    shuffled_rows = [dict(rows[i], id=new_i) for new_i, i in enumerate(perm_idx)]
    nf_shuf = make_nested_frame(shuffled_rows)

    def _make_vet_steps() -> list[VettingStep]:
        return [
            VettingStep("snr_rec", _ColumnScoreModel("snr"), column="vet_snr", action="record"),
            VettingStep("snr_cut", _ColumnScoreModel("vet_snr"), column="vet_snr_cut", min_score=12.0),
            VettingStep("bern_cut", ConstantVettingModel(pass_rate=0.75), column="vet_pass"),
        ]

    emu_unvetted = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    emu_coarse = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage(_make_vet_steps()),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    emu_fine = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=6),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            VettingStage(_make_vet_steps()),
            AssociationStage(),
        ],
        stamp_size=51,
    )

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

    out_unvet = emulate_products(
        {"SN": nf_orig}, [info], emulators={"vet_e2e": emu_unvetted}, rng=2026, progress_bar=False
    )["vet_e2e"]
    out_coarse = emulate_products(
        {"SN": nf_orig}, [info], emulators={"vet_e2e": emu_coarse}, rng=2026, progress_bar=False
    )["vet_e2e"]
    out_fine = emulate_products(
        {"SN": nf_orig}, [info], emulators={"vet_e2e": emu_fine}, rng=2026, progress_bar=False
    )["vet_e2e"]
    out_shuf_same = emulate_products(
        {"SN": nf_shuf_same_ids}, [info], emulators={"vet_e2e": emu_coarse}, rng=2026, progress_bar=False
    )["vet_e2e"]
    out_shuf = emulate_products(
        {"SN": nf_shuf}, [info], emulators={"vet_e2e": emu_coarse}, rng=2026, progress_bar=False
    )["vet_e2e"]

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        out_par = emulate_products(
            {"SN": nf_orig},
            [info],
            emulators={"vet_e2e": emu_fine},
            rng=2026,
            executor=pool,
            progress_bar=False,
        )["vet_e2e"]

    # 1. Surviving detections have exact vetting columns, dtypes, exact values, and preserved measurements.
    total_det_unvet = int(out_unvet["n_detections"].sum())
    total_det_snr12 = sum(int((lc["snr"] >= 12.0).sum()) for lc in out_unvet["lightcurve"])
    total_det_vet = int(out_coarse["n_detections"].sum())
    assert 0 < total_det_vet < total_det_snr12 < total_det_unvet
    assert len(out_coarse) > 0
    unvet_det_map = {
        (int(r["obs_idx"]), float(r["ra"]), float(r["dec"])): (float(r["flux"]), float(r["snr"]))
        for lc in out_unvet["lightcurve"]
        for _, r in lc.iterrows()
    }
    truth_cols = {
        "truth_id",
        "class_label",
        "flux_perfect",
        "part",
        "row",
        "n_components",
        "component_count",
    }
    assert not any(c.startswith("_") for c in out_coarse.columns)
    assert not (set(out_coarse.columns) & truth_cols)
    for lc in out_coarse["lightcurve"]:
        assert {"vet_snr", "vet_snr_cut", "vet_pass"}.issubset(lc.columns)
        assert lc["vet_snr"].dtype == np.float64
        assert lc["vet_snr_cut"].dtype == np.float64
        assert pd.api.types.is_bool_dtype(lc["vet_pass"].dtype)
        assert np.array_equal(lc["vet_snr"].to_numpy(), lc["snr"].to_numpy())
        assert np.array_equal(lc["vet_snr_cut"].to_numpy(), lc["snr"].to_numpy())
        assert bool((lc["vet_snr_cut"] >= 12.0).all())
        assert bool(lc["vet_pass"].all())
        # Blinding audit across every object's lightcurve.
        assert not any(c.startswith("_") for c in lc.columns)
        assert not (set(lc.columns) & truth_cols)
        for _, r in lc.iterrows():
            key = (int(r["obs_idx"]), float(r["ra"]), float(r["dec"]))
            assert unvet_det_map[key] == (float(r["flux"]), float(r["snr"]))

    # 3. All-vetted-out 0-object runs preserve exact nested lightcurve schema (score and pass_rate modes).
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
        emu_zero = PipelineEmulator(
            [
                FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100),
                GaussianCandidates(),
                GaussianDetection(),
                GaussianMeasurement(),
                VettingStage([drop_step]),
                AssociationStage(),
            ],
            stamp_size=51,
        )
        out_zero = emulate_products(
            {"SN": nf_orig}, [info], emulators={"vet_e2e": emu_zero}, rng=2026, progress_bar=False
        )["vet_e2e"]
        assert len(out_zero) == 0
        lc_dtypes = out_zero["lightcurve"].dtype.column_dtypes
        assert col_name in lc_dtypes
        assert expected_pa_check(lc_dtypes[col_name])
        assert not any(name.startswith("_") for name in lc_dtypes)

    # 4. Keyless custom DetectionStage end-to-end run attaches vetting column and strips persisted _draw_*.
    emu_keyless = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0, max_rows_per_region=100),
            CandidatesStage(),
            _KeylessEndToEndDetectionStage(),
            VettingStage([VettingStep("kl_pass", ConstantVettingModel(pass_rate=0.8), column="kl_pass")]),
            AssociationStage(),
        ],
        stamp_size=51,
    )
    out_kl = emulate_products(
        {"SN": nf_orig}, [info], emulators={"vet_e2e": emu_keyless}, rng=2026, progress_bar=False
    )["vet_e2e"]
    assert len(out_kl) > 0
    kl_lc0 = out_kl["lightcurve"].iloc[0]
    assert "kl_pass" in kl_lc0.columns
    assert not any(c.startswith("_") for c in kl_lc0.columns)

    # 5. Distinct HATS partitions; shuffle, spawn ProcessPoolExecutor, and HATS partition parity hold.
    coarse_regions = {decode_object_id(int(oid))[:2] for oid in out_coarse["object_id"].tolist()}
    fine_regions = {decode_object_id(int(oid))[:2] for oid in out_fine["object_id"].tolist()}
    assert len(fine_regions) > len(coarse_regions)

    _assert_nested_frames_equal(out_fine, out_par, ignore_object_id_and_order=False)
    _assert_nested_frames_equal(out_coarse, out_shuf_same, ignore_object_id_and_order=False)
    _assert_nested_frames_equal(out_coarse, out_shuf, ignore_object_id_and_order=False, ignore_truth_ids=True)
    _assert_nested_frames_equal(out_coarse, out_fine, ignore_object_id_and_order=True)
