"""Unit tests for ``LensSpec`` and ``caustics`` lens preparation helpers."""

from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from lightcurvelynx.base_models import ParameterizedNode

import emulynx.images as images
import emulynx.images._lens_prep as lens_prep_mod
from emulynx.exceptions import CompatibilityError
from emulynx.images import LensSpec
from emulynx.images._lens_prep import extract_lens_centers, prepare_lens


@pytest.fixture
def caustics_torch() -> tuple[Any, Any]:
    """Lazily import ``caustics`` and ``torch`` or skip when ``[images]`` is absent."""
    return pytest.importorskip("caustics"), pytest.importorskip("torch")


def _make_sie(caustics: Any, cosmo: Any, name: str, **overrides: Any) -> Any:
    """Build an SIE sub-lens with finite defaults unless overridden."""
    defaults: dict[str, Any] = {"x0": 0.1, "y0": -0.1, "q": 0.7, "phi": 0.2, "Rein": 1.0}
    defaults.update(overrides)
    return caustics.SIE(cosmology=cosmo, name=name, **defaults)


def _snapshot_params(mod: Any, caskade: Any) -> dict[str, tuple[bool, Any, Any, bool]]:
    """Snapshot dynamic flag, dtype, value, and requires_grad of non-pointer Params."""
    return {
        key: (
            bool(ch.dynamic),
            getattr(ch.value, "dtype", None),
            None if ch.value is None else float(ch.value.detach()),
            bool(getattr(ch.value, "requires_grad", False)),
        )
        for key, ch in lens_prep_mod._lens_param_index(mod, caskade).items()
    }


@pytest.mark.parametrize(
    "lens_parameters",
    [
        {"sie.q": ParameterizedNode()},
        {"sie.q": lambda: 0.7},
        {"sie.q": 0.7},
        {1: "sys.sie_q"},
        "sie.q",
        b"sie.q",
        [ParameterizedNode()],
        [0.7],
        42,
    ],
)
def test_lens_spec_rejects_non_string_and_dag_nodes(
    monkeypatch: pytest.MonkeyPatch, lens_parameters: Any
) -> None:
    """LensSpec rejects DAG nodes, callables, numbers, and bare strings without importing caustics."""
    for pkg in ("caustics", "caskade", "torch"):
        monkeypatch.setitem(sys.modules, pkg, None)
    with pytest.raises(TypeError):
        LensSpec(lens=object(), lens_parameters=lens_parameters, system_node="sys")


def test_lens_spec_validation_and_normalization_without_images_deps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LensSpec normalizes valid inputs and rejects malformed strings without importing optional deps."""
    for pkg in ("caustics", "caskade", "torch"):
        monkeypatch.setitem(sys.modules, pkg, None)

    assert images.LensSpec is LensSpec is lens_prep_mod.LensSpec

    raw_map = {"sie.q": "other.q", "sie.Rein": "sie_Rein"}
    spec_map = LensSpec(lens=object(), lens_parameters=raw_map, system_node="sys", wrapper_node="wrap")
    assert isinstance(spec_map.lens_parameters, dict) and spec_map.lens_parameters == raw_map
    raw_map["sie.x0"] = "other.x0"
    assert "sie.x0" not in spec_map.lens_parameters

    assert LensSpec(
        lens=object(), lens_parameters=["sie.q", "sie.Rein"], system_node="sys"
    ).lens_parameters == (
        "sie.q",
        "sie.Rein",
    )
    assert LensSpec(lens=object(), lens_parameters=()).lens_parameters == ()

    bad_cases: tuple[dict[str, Any], ...] = (
        {"lens": None, "lens_parameters": {}},
        {"lens": object(), "lens_parameters": ["sie.q"]},
        {"lens": object(), "lens_parameters": {"sie.q": "sie_q"}},
        {"lens": object(), "lens_parameters": ["sie.q", "sie.q"], "system_node": "sys"},
        {"lens": object(), "lens_parameters": {"sie.q": ""}, "system_node": "sys"},
        {"lens": object(), "lens_parameters": {"sie.q": "bad col"}, "system_node": "sys"},
        {"lens": object(), "lens_parameters": {"sie.q": ".col"}, "system_node": "sys"},
        {"lens": object(), "lens_parameters": {"sie.q": "node."}, "system_node": "sys"},
        {"lens": object(), "lens_parameters": {"sie.q": "a.b.c"}, "system_node": "sys"},
        {"lens": object(), "lens_parameters": {}, "system_node": "bad.node"},
        {"lens": object(), "lens_parameters": {}, "wrapper_node": "a b"},
    )
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            LensSpec(**kwargs)


def test_prepare_lens_sequence_mapping_zs_and_immutability(
    caustics_torch: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """prepare_lens resolves sequence/mapping/z_s rules, casts CPU float64, and never mutates caller lens."""
    caustics, torch = caustics_torch
    caskade = pytest.importorskip("caskade")
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sie = _make_sie(caustics, cosmo, "sie")
    lens = caustics.SinglePlane(cosmology=cosmo, lenses=[sie], name="lens", z_l=0.5, z_s=1.5)
    before, before_dyn = _snapshot_params(lens, caskade), tuple(lens.dynamic_params)

    # Sequence form auto-maps <mod>.<param> -> <sys>.<mod>_<param> and <lens.name>.z_s -> <sys>.z_s.
    spec_seq = LensSpec(lens=lens, lens_parameters=["sie.q", "sie.Rein"], system_node="sys")
    prep_seq = prepare_lens(spec_seq)
    assert prep_seq.stored_lens is not lens
    assert _snapshot_params(lens, caskade) == before and tuple(lens.dynamic_params) == before_dyn

    expected_map = {"lens.z_s": "sys.z_s", "sie.q": "sys.sie_q", "sie.Rein": "sys.sie_Rein"}
    stored_index = lens_prep_mod._lens_param_index(prep_seq.stored_lens, caskade)
    key_by_id = {id(ch): key for key, ch in stored_index.items()}
    assert prep_seq.dynamic_param_columns == tuple(
        expected_map[key_by_id[id(p)]] for p in prep_seq.stored_lens.dynamic_params
    )
    assert set(prep_seq.dynamic_param_columns) == set(expected_map.values())

    for ch in stored_index.values():
        if not ch.dynamic:
            assert ch.value is not None and ch.value.device.type == "cpu" and ch.value.dtype is torch.float64

    # CPU float64 static tensor with requires_grad=True is detached on stored_lens without mutating caller.
    rg_x0 = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    rg_sie = _make_sie(caustics, cosmo, "rg", z_l=0.5, z_s=1.5, x0=rg_x0)
    prep_rg = prepare_lens(LensSpec(lens=rg_sie, lens_parameters=()))
    assert rg_sie.x0.value.requires_grad is True
    assert prep_rg.stored_lens.x0.value.requires_grad is False
    assert prep_rg.stored_lens.x0.value.dtype is torch.float64

    with pytest.raises(ValueError, match="lens.z_s"):
        prepare_lens(LensSpec(lens=lens, lens_parameters=["sie.q", "lens.z_s"], system_node="sys"))

    # Mapping form: verbatim + short with system_node, explicit z_s override, static z_s, and solo SIE.
    prep_map = prepare_lens(
        LensSpec(lens=lens, lens_parameters={"sie.q": "other.q", "sie.Rein": "sie_Rein"}, system_node="sys")
    )
    assert set(prep_map.dynamic_param_columns) == {"other.q", "sys.sie_Rein", "sys.z_s"}

    prep_ovr = prepare_lens(
        LensSpec(lens=lens, lens_parameters={"sie.q": "other.q", "lens.z_s": "src.z"}, system_node="sys")
    )
    assert set(prep_ovr.dynamic_param_columns) == {"other.q", "src.z"}

    prep_static_zs = prepare_lens(LensSpec(lens=lens, lens_parameters={"sie.q": "other.q"}))
    assert prep_static_zs.dynamic_param_columns == ("other.q",)

    prep_all_static = prepare_lens(LensSpec(lens=lens, lens_parameters=()))
    assert (
        prep_all_static.dynamic_param_columns == () and len(prep_all_static.stored_lens.dynamic_params) == 0
    )

    solo_sie = _make_sie(caustics, cosmo, "sie", z_l=0.5, z_s=1.5)
    assert set(
        prepare_lens(
            LensSpec(lens=solo_sie, lens_parameters=["sie.q"], system_node="sys")
        ).dynamic_param_columns
    ) == {"sys.sie_q", "sys.z_s"}

    # Duplicate module names, unknown param key, unset param/z_s, non-lens object, and JAX backend.
    nested_dup = caustics.SinglePlane(
        cosmology=cosmo,
        lenses=[
            caustics.SinglePlane(cosmology=cosmo, lenses=[_make_sie(caustics, cosmo, "dup")], name="inner"),
            _make_sie(caustics, cosmo, "dup", x0=0.3),
        ],
        name="outer",
        z_l=0.5,
        z_s=1.5,
    )
    with pytest.raises(ValueError, match="dup"):
        prepare_lens(LensSpec(lens=nested_dup, lens_parameters=()))
    with pytest.raises(ValueError, match="sie.missing"):
        prepare_lens(LensSpec(lens=lens, lens_parameters={"sie.missing": "other.x"}))

    unset_q = caustics.SinglePlane(
        cosmology=cosmo, lenses=[_make_sie(caustics, cosmo, "sie_u", q=None)], name="lens", z_l=0.5, z_s=1.5
    )
    with pytest.raises(ValueError, match="sie_u.q"):
        prepare_lens(LensSpec(lens=unset_q, lens_parameters=()))

    unset_zs = caustics.SinglePlane(
        cosmology=cosmo, lenses=[_make_sie(caustics, cosmo, "sie2")], name="lens", z_l=0.5, z_s=None
    )
    with pytest.raises(ValueError, match="lens.z_s"):
        prepare_lens(LensSpec(lens=unset_zs, lens_parameters=()))

    with pytest.raises(TypeError):
        prepare_lens(LensSpec(lens=object(), lens_parameters=()))

    fake_caustics = SimpleNamespace(backend=SimpleNamespace(backend="jax"))
    monkeypatch.setattr(lens_prep_mod, "import_caustics", lambda: fake_caustics)
    with pytest.raises(CompatibilityError, match="torch"):
        prepare_lens(spec_seq)


def test_extract_lens_centers_multi_component_single_plane(caustics_torch: tuple[Any, Any]) -> None:
    """Multi-component SinglePlane extracts both static and dynamic sub-lens centers."""
    caustics, torch = caustics_torch
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sie1 = _make_sie(caustics, cosmo, "sie1", x0=0.4, y0=-0.2)
    sie2 = _make_sie(caustics, cosmo, "sie2", x0=None, y0=None, q=0.8, phi=0.5, Rein=0.6)
    lens = caustics.SinglePlane(cosmology=cosmo, lenses=[sie1, sie2], name="lens", z_l=0.5, z_s=1.5)

    prep = prepare_lens(
        LensSpec(lens=lens, lens_parameters={"sie2.x0": "sys.sie2_x0", "sie2.y0": "sys.sie2_y0"})
    )
    assert len(prep.center_refs) == 2

    val_by_col = {"sys.sie2_x0": -0.35, "sys.sie2_y0": 0.65}
    param_values = [val_by_col[col] for col in prep.dynamic_param_columns]
    x_list = [torch.tensor(v, dtype=torch.float64, device="cpu") for v in param_values]
    x_1d = torch.tensor(param_values, dtype=torch.float64, device="cpu")

    centers_primary = extract_lens_centers(prep, param_values, x_1d)
    assert extract_lens_centers(prep, param_values, x_list) == centers_primary
    expected = [(0.4, -0.2), (-0.35, 0.65)]
    assert len(centers_primary) == 2
    for got, exp in zip(centers_primary, expected, strict=True):
        assert got[0] == pytest.approx(exp[0], abs=1e-6) and got[1] == pytest.approx(exp[1], abs=1e-6)

    # Fallback center_refs path (simulating caustics releases without component_centers) matches exactly.
    prep_fallback = dataclasses.replace(prep, has_component_centers=False)
    assert extract_lens_centers(prep_fallback, param_values, x_1d) == centers_primary

    # Static lens (empty dynamic_params) works on both component_centers and fallback paths.
    prep_static = prepare_lens(
        LensSpec(
            lens=_make_sie(caustics, cosmo, "solo", z_l=0.5, z_s=1.5, x0=0.4, y0=-0.2), lens_parameters=()
        )
    )
    for cand in (prep_static, dataclasses.replace(prep_static, has_component_centers=False)):
        centers_static = extract_lens_centers(cand, (), None)
        assert len(centers_static) == 1 and centers_static[0] == pytest.approx((0.4, -0.2), abs=1e-6)

    # Linked direct & lambda pointer centers resolve identically on primary and fallback paths.
    s_a = _make_sie(caustics, cosmo, "sa", x0=None, y0=0.2)
    s_b = _make_sie(caustics, cosmo, "sb", x0=s_a.x0, y0=-0.5)
    s_c = _make_sie(caustics, cosmo, "sc", x0=lambda p: p["x0"].value + 0.5, y0=0.1)
    s_c.x0.link(s_a.x0)
    linked = caustics.SinglePlane(cosmology=cosmo, lenses=[s_a, s_b, s_c], name="linked", z_l=0.5, z_s=1.5)
    prep_linked = prepare_lens(LensSpec(lens=linked, lens_parameters={"sa.x0": "sys.x0"}))
    assert len(prep_linked.center_refs) == 3
    prep_linked_fb = dataclasses.replace(prep_linked, has_component_centers=False)
    for val, x_p in (
        (0.25, torch.tensor([0.25], dtype=torch.float64, device="cpu")),
        (-0.4, [torch.tensor(-0.4, dtype=torch.float64, device="cpu")]),
    ):
        exp_linked = [
            pytest.approx((val, 0.2), abs=1e-6),
            pytest.approx((val, -0.5), abs=1e-6),
            pytest.approx((val + 0.5, 0.1), abs=1e-6),
        ]
        fb_centers = extract_lens_centers(prep_linked_fb, [val], x_p)
        assert fb_centers == exp_linked
        if prep_linked.has_component_centers:
            assert extract_lens_centers(prep_linked, [val], x_p) == fb_centers
