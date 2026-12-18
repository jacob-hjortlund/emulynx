"""Unit, invariance, and statistical oracle tests for vetting draws and models."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from scipy.special import ndtri

from emulynx.sampler import NOISE_FIELD_DRAW_NAME, KeyedSampler
from emulynx.tabular._common import APERTURE_NOISE_DRAW_NAME
from emulynx.vetting import (
    VETTING_DRAW_NAME_PREFIX,
    ConstantVettingModel,
    DetectionDraws,
    VettingModel,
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
