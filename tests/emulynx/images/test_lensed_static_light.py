"""Unit tests for ``LensSpec``, lens preparation, and ``_LensedSersicGalaxy`` rendering."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.base_models import ParameterizedNode
from lightcurvelynx.math_nodes.given_sampler import GivenValueList
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from scipy.special import gammainc, gammaincinv, roots_legendre

import emulynx.images as images
import emulynx.images._lens_prep as lens_prep_mod
import emulynx.images._render as render_mod
from emulynx.components import ClassRound
from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError
from emulynx.images import GalaxyLight, LensSpec, Moffat, SceneGrid, StaticLight, StaticLightPlane, UsePSF
from emulynx.images._lens_prep import extract_lens_centers, prepare_lens
from emulynx.images._render import (
    _LENS_CENTER_AVOIDANCE_EPS_ARCSEC,
    _build_lensed_raytracer,
    _ComponentJob,
    _GalaxyJob,
    _get_lensed_sersic_cls,
    _LensedPayload,
    _make_target_image,
    _MorphParams,
    _render_context,
    _sersic_component_kwargs,
)
from emulynx.images._sersic import sersic_b_n, sersic_unit_flux_ie
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import sky_to_tangent
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import Stage
from emulynx.workspace import STANDARD_CORE_COLUMNS, ColumnSpec, Workspace


@pytest.fixture
def caustics_torch() -> tuple[Any, Any]:
    """Lazily import ``caustics`` and ``torch`` or skip when ``[images]`` is absent."""
    return pytest.importorskip("caustics"), pytest.importorskip("torch")


def _make_sie(caustics: Any, cosmo: Any, name: str, **overrides: Any) -> Any:
    """Build an SIE sub-lens with finite defaults unless overridden."""
    defaults: dict[str, Any] = {"x0": 0.1, "y0": -0.1, "q": 0.7, "phi": 0.2, "Rein": 1.0}
    return caustics.SIE(cosmology=cosmo, name=name, **(defaults | overrides))


def _make_sp(
    caustics: Any, cosmo: Any, lenses: list[Any], name: str = "lens", z_s: float | None = 1.5
) -> Any:
    """Build a SinglePlane lens with default redshifts."""
    return caustics.SinglePlane(cosmology=cosmo, lenses=lenses, name=name, z_l=0.5, z_s=z_s)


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
    [{"sie.q": ParameterizedNode()}, {"sie.q": lambda: 0.7}, "sie.q", [ParameterizedNode()]],
)
def test_lens_spec_rejects_non_string_and_dag_nodes(
    monkeypatch: pytest.MonkeyPatch, lens_parameters: Any
) -> None:
    """LensSpec rejects DAG nodes, callables, and bare strings without importing caustics."""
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
    ).lens_parameters == ("sie.q", "sie.Rein")
    assert LensSpec(lens=object(), lens_parameters=()).lens_parameters == ()

    bad_overrides: tuple[dict[str, Any], ...] = (
        {"lens": None},
        {"lens_parameters": ["sie.q"], "system_node": None},
        {"lens_parameters": {"sie.q": "sie_q"}, "system_node": None},
        {"lens_parameters": ["sie.q", "sie.q"]},
        {"lens_parameters": {"sie.q": ""}},
        {"lens_parameters": {"sie.q": "bad col"}},
        {"lens_parameters": {"sie.q": ".col"}},
        {"lens_parameters": {"sie.q": "node."}},
        {"lens_parameters": {"sie.q": "a.b.c"}},
        {"system_node": "bad.node"},
        {"wrapper_node": "a b"},
    )
    for ovr in bad_overrides:
        kwargs: dict[str, Any] = {"lens": object(), "lens_parameters": {}, "system_node": "sys", **ovr}
        with pytest.raises(ValueError):
            LensSpec(**kwargs)
    for col, sys_node in (("lens_wrap.*", "sys"), ("lens_wrap.foo*", "sys"), ("*", "lens_wrap")):
        with pytest.raises(ValueError, match=r"\*"):
            LensSpec(lens=object(), lens_parameters={"sie.q": col}, system_node=sys_node)


def test_prepare_lens_sequence_mapping_zs_and_immutability(
    caustics_torch: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """prepare_lens resolves sequence/mapping/z_s rules, casts CPU float64, and never mutates caller lens."""
    caustics, torch = caustics_torch
    caskade = pytest.importorskip("caskade")
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    lens = _make_sp(caustics, cosmo, [_make_sie(caustics, cosmo, "sie")])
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

    # Derived non-leaf tensor & orphan static requires_grad Param detach cleanly; caller graph intact.
    x_derived = torch.tensor(0.2, dtype=torch.float64, requires_grad=True) * 2.0
    orphan_static = caskade.Param("shared_x0", torch.tensor(0.25, dtype=torch.float64, requires_grad=True))
    rg_lenses = [
        _make_sie(caustics, cosmo, "rg1", x0=x_derived, y0=orphan_static),
        _make_sie(caustics, cosmo, "rg2", x0=orphan_static, y0=-0.1),
    ]
    prep_rg = prepare_lens(
        LensSpec(lens=_make_sp(caustics, cosmo, rg_lenses, name="rg_sp"), lens_parameters=())
    )
    assert x_derived.requires_grad and x_derived.grad_fn is not None and orphan_static.value.requires_grad
    for node in prep_rg.stored_lens.topological_ordering():
        if isinstance(node, caskade.Param) and not node.pointer and isinstance(node.value, torch.Tensor):
            assert not node.value.requires_grad and node.value.dtype is torch.float64
    assert float(prep_rg.stored_lens.lenses[0].x0.value) == pytest.approx(0.4, abs=1e-12)

    # Orphan dynamic Param shared via pointer raises a clear ValueError naming it.
    orphan_dyn = caskade.Param("orphan_x0", None)
    od_lenses = [
        _make_sie(caustics, cosmo, "od1", x0=orphan_dyn),
        _make_sie(caustics, cosmo, "od2", x0=orphan_dyn),
    ]
    with pytest.raises(ValueError, match="orphan_x0"):
        prepare_lens(LensSpec(lens=_make_sp(caustics, cosmo, od_lenses, name="od_sp"), lens_parameters=()))
    with pytest.raises(ValueError, match="lens.z_s"):
        prepare_lens(LensSpec(lens=lens, lens_parameters=["sie.q", "lens.z_s"], system_node="sys"))

    # Mapping form: verbatim + short with system_node, explicit z_s override, static z_s, and solo SIE.
    p_map = prepare_lens(
        LensSpec(lens=lens, lens_parameters={"sie.q": "other.q", "sie.Rein": "sie_Rein"}, system_node="sys")
    )
    assert set(p_map.dynamic_param_columns) == {"other.q", "sys.sie_Rein", "sys.z_s"}
    p_ovr = prepare_lens(
        LensSpec(lens=lens, lens_parameters={"sie.q": "other.q", "lens.z_s": "src.z"}, system_node="sys")
    )
    assert set(p_ovr.dynamic_param_columns) == {"other.q", "src.z"}
    assert prepare_lens(LensSpec(lens=lens, lens_parameters={"sie.q": "other.q"})).dynamic_param_columns == (
        "other.q",
    )
    prep_all_static = prepare_lens(LensSpec(lens=lens, lens_parameters=()))
    assert (
        prep_all_static.dynamic_param_columns == () and len(prep_all_static.stored_lens.dynamic_params) == 0
    )
    solo_sie = _make_sie(caustics, cosmo, "sie", z_l=0.5, z_s=1.5)
    p_solo = prepare_lens(LensSpec(lens=solo_sie, lens_parameters=["sie.q"], system_node="sys"))
    assert set(p_solo.dynamic_param_columns) == {"sys.sie_q", "sys.z_s"}

    # Duplicate module names, unknown param key, unset param/z_s, non-lens object, and JAX backend.
    inner_dup = _make_sp(caustics, cosmo, [_make_sie(caustics, cosmo, "dup")], name="inner", z_s=None)
    nested_dup = _make_sp(
        caustics, cosmo, [inner_dup, _make_sie(caustics, cosmo, "dup", x0=0.3)], name="outer"
    )
    unset_q = _make_sp(caustics, cosmo, [_make_sie(caustics, cosmo, "sie_u", q=None)])
    unset_zs = _make_sp(caustics, cosmo, [_make_sie(caustics, cosmo, "sie2")], z_s=None)
    for bad_spec, pat in (
        (LensSpec(lens=nested_dup, lens_parameters=()), "dup"),
        (LensSpec(lens=lens, lens_parameters={"sie.missing": "other.x"}), "sie.missing"),
        (LensSpec(lens=unset_q, lens_parameters=()), "sie_u.q"),
        (LensSpec(lens=unset_zs, lens_parameters=()), "lens.z_s"),
    ):
        with pytest.raises(ValueError, match=pat):
            prepare_lens(bad_spec)
    with pytest.raises(TypeError):
        prepare_lens(LensSpec(lens=object(), lens_parameters=()))

    monkeypatch.setattr(
        lens_prep_mod, "import_caustics", lambda: SimpleNamespace(backend=SimpleNamespace(backend="jax"))
    )
    with pytest.raises(CompatibilityError, match="torch"):
        prepare_lens(spec_seq)


def test_extract_lens_centers_multi_component_single_plane(caustics_torch: tuple[Any, Any]) -> None:
    """Multi-component SinglePlane extracts both static and dynamic sub-lens centers."""
    caustics, torch = caustics_torch
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sie1 = _make_sie(caustics, cosmo, "sie1", x0=0.4, y0=-0.2)
    sie2 = _make_sie(caustics, cosmo, "sie2", x0=None, y0=None, q=0.8, phi=0.5, Rein=0.6)
    prep = prepare_lens(
        LensSpec(
            lens=_make_sp(caustics, cosmo, [sie1, sie2]),
            lens_parameters={"sie2.x0": "sys.sie2_x0", "sie2.y0": "sys.sie2_y0"},
        )
    )
    assert len(prep.center_refs) == 2

    val_by_col = {"sys.sie2_x0": -0.35, "sys.sie2_y0": 0.65}
    pvals = [val_by_col[col] for col in prep.dynamic_param_columns]
    x_1d = torch.tensor(pvals, dtype=torch.float64, device="cpu")
    centers = extract_lens_centers(prep, pvals, x_1d)
    assert centers == [pytest.approx((0.4, -0.2), abs=1e-6), pytest.approx((-0.35, 0.65), abs=1e-6)]
    assert (
        extract_lens_centers(dataclasses.replace(prep, has_component_centers=False), pvals, x_1d) == centers
    )

    solo = _make_sie(caustics, cosmo, "solo", z_l=0.5, z_s=1.5, x0=0.4, y0=-0.2)
    prep_static = prepare_lens(LensSpec(lens=solo, lens_parameters=()))
    for cand in (prep_static, dataclasses.replace(prep_static, has_component_centers=False)):
        assert extract_lens_centers(cand, (), None) == [pytest.approx((0.4, -0.2), abs=1e-6)]

    # Linked direct & lambda pointer centers resolve identically on primary and fallback paths.
    s_a = _make_sie(caustics, cosmo, "sa", x0=None, y0=0.2)
    s_b = _make_sie(caustics, cosmo, "sb", x0=s_a.x0, y0=-0.5)
    s_c = _make_sie(caustics, cosmo, "sc", x0=lambda p: p["x0"].value + 0.5, y0=0.1)
    s_c.x0.link(s_a.x0)
    sp_linked = _make_sp(caustics, cosmo, [s_a, s_b, s_c], name="linked")
    prep_linked = prepare_lens(LensSpec(lens=sp_linked, lens_parameters={"sa.x0": "sys.x0"}))
    assert len(prep_linked.center_refs) == 3
    val, x_p = 0.25, torch.tensor([0.25], dtype=torch.float64, device="cpu")
    fb = extract_lens_centers(dataclasses.replace(prep_linked, has_component_centers=False), [val], x_p)
    assert fb == [
        pytest.approx((val, 0.2), abs=1e-6),
        pytest.approx((val, -0.5), abs=1e-6),
        pytest.approx((val + 0.5, 0.1), abs=1e-6),
    ]
    if prep_linked.has_component_centers:
        assert extract_lens_centers(prep_linked, [val], x_p) == fb


def _lensed_job(
    node: str,
    fluxes: dict[str, float],
    morph: _MorphParams | dict[str, _MorphParams],
    payload: _LensedPayload | None,
) -> _GalaxyJob:
    """Build a single-component lensed ``_GalaxyJob`` for concise test setup."""
    return _GalaxyJob(
        node_label=node,
        class_label="sl",
        cx=0.0,
        cy=0.0,
        components=(_ComponentJob(name="core", fluxes=fluxes, morph=morph),),
        lens_payload=payload,
    )


def _local_peak_centroid(
    img: np.ndarray,
    i_slice: slice,
    half_box: int = 3,
    *,
    j_slice: slice = slice(None),
) -> tuple[float, float, int, int]:
    """Return centroid ``(ic, jc)`` and peak ``(ip, jp)`` within ``img[j_slice, i_slice]``."""
    sub = img[j_slice, i_slice]
    jp_raw, ip_rel = np.unravel_index(int(np.argmax(sub)), sub.shape)
    jp = int(jp_raw) + (j_slice.start or 0)
    ip = int(ip_rel) + (i_slice.start or 0)
    j0, j1 = max(0, jp - half_box), min(img.shape[0], jp + half_box + 1)
    i0, i1 = max(0, ip - half_box), min(img.shape[1], ip + half_box + 1)
    patch = img[j0:j1, i0:i1]
    ii, jj = np.meshgrid(np.arange(i0, i1, dtype=np.float64), np.arange(j0, j1, dtype=np.float64))
    total = float(patch.sum())
    return float(np.sum(patch * ii) / total), float(np.sum(patch * jj) / total), ip, jp


def test_lensed_sersic_singularity_avoidance_and_no_caskade_adoption(
    make_scene_grid: Callable[..., SceneGrid], caustics_torch: tuple[Any, Any]
) -> None:
    """Singularity avoidance preserves radial push without NaN, caskade adoption, or model_type collision."""
    pytest.importorskip("astrophot")
    caustics, torch = caustics_torch

    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    morph = _MorphParams(n=1.0, r_eff=0.15, q=0.7, pa_deg=25.0)

    # Off-center 2-component SinglePlane([sie1, sie2]) with exact grid pixels on every (x0_k, y0_k).
    lens_x, lens_y = 0.1, -0.1
    px1_x, px1_y = grid.pixel_to_plane(68.0, 61.0)
    px2_x, px2_y = grid.pixel_to_plane(60.0, 67.0)
    x0_1, y0_1 = float(px1_x) - lens_x, float(px1_y) - lens_y
    x0_2, y0_2 = float(px2_x) - lens_x, float(px2_y) - lens_y

    sie1 = _make_sie(
        caustics,
        cosmo,
        "sie1",
        x0=torch.tensor(x0_1, dtype=torch.float64),
        y0=torch.tensor(y0_1, dtype=torch.float64),
        Rein=0.9,
    )
    sie2 = _make_sie(caustics, cosmo, "sie2", x0=None, y0=None, q=0.8, phi=1.1, Rein=0.5)
    sp = caustics.SinglePlane(cosmology=cosmo, lenses=[sie1, sie2], name="sp", z_l=0.5, z_s=1.5)
    prep_sp = prepare_lens(LensSpec(lens=sp, lens_parameters={"sie2.x0": "sys.x0", "sie2.y0": "sys.y0"}))
    val_map = {"sys.x0": x0_2, "sys.y0": y0_2}
    pvals = tuple(val_map[col] for col in prep_sp.dynamic_param_columns)
    x_p = torch.tensor(pvals, dtype=torch.float64)
    raw_sx, raw_sy = prep_sp.stored_lens.raytrace(
        torch.tensor([x0_1, x0_2], dtype=torch.float64),
        torch.tensor([y0_1, y0_2], dtype=torch.float64),
        params=x_p,
    )
    assert bool(torch.all(torch.isnan(raw_sx))) and bool(torch.all(torch.isnan(raw_sy)))

    payload_sp = _LensedPayload(prep_sp, pvals, lens_x, lens_y, 0.1, 0.05)
    plane_sp = StaticLightPlane(
        grid, [_lensed_job("src_sp", {"r": 300.0}, morph, payload_sp)], survey_name="lsst"
    )
    assert np.all(np.isfinite(plane_sp.fourier("r")))
    assert np.all(np.isfinite(plane_sp.image("r").data)) and float(plane_sp.image("r").data.sum()) > 0.0

    # Unique AstroPhot model_type, exact radial push (radius + direction), zero adoption, & NaN mask.
    cls_a = _get_lensed_sersic_cls()
    with _render_context() as (ap_mod, torch_mod):
        assert cls_a.model_type != ap_mod.models.SersicGalaxy.model_type
        target = _make_target_image(ap_mod, grid)
        rt = _build_lensed_raytracer(payload_sp)[0]
        eps = _LENS_CENTER_AVOIDANCE_EPS_ARCSEC
        drx, dry = 0.25 * eps, -0.35 * eps
        dr = math.hypot(drx, dry)
        bx_c, by_c = rt(
            torch_mod.tensor([float(px1_x), float(px2_x) + drx], dtype=torch_mod.float64),
            torch_mod.tensor([float(px1_y), float(px2_y) + dry], dtype=torch_mod.float64),
        )
        exp_bx, exp_by = prep_sp.stored_lens.raytrace(
            torch_mod.tensor([x0_1 + eps, x0_2 + eps * drx / dr], dtype=torch_mod.float64),
            torch_mod.tensor([y0_1, y0_2 + eps * dry / dr], dtype=torch_mod.float64),
            params=x_p,
        )
        np.testing.assert_allclose(bx_c.numpy(), exp_bx.numpy(), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(by_c.numpy(), exp_by.numpy(), rtol=1e-9, atol=1e-9)

        win = ap_mod.Window((0, grid.nx, 0, grid.ny), target)
        kw = _sersic_component_kwargs(morph, grid.nx * grid.ny)
        model = cls_a(name="lensed", target=target, window=win, raytrace_fn=rt, center=[0.1, 0.05], **kw)
        assert prep_sp.stored_lens not in model.children.values()
        assert prep_sp.stored_lens not in model.topological_ordering()

        def _nan_rt(x: Any, y: Any) -> tuple[Any, Any]:
            return torch_mod.full_like(x, float("nan")), torch_mod.full_like(y, float("inf"))

        nan_model = cls_a(
            name="nan_mask", target=target, window=win, raytrace_fn=_nan_rt, center=[0.0, 0.0], **kw
        )
        assert float(nan_model.brightness(0.0, 0.0)) == 0.0


def test_lensed_sersic_liouville_brightness_and_point_limit_magnification(
    make_scene_grid: Callable[..., SceneGrid],
    caustics_torch: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Circular SIS preserves Liouville surface brightness, aligns peaks, and conserves magnified flux."""
    pytest.importorskip("astrophot")
    caustics, _ = caustics_torch

    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    b_ein, beta_x = 1.2, 0.45
    theta_plus, theta_minus = beta_x + b_ein, beta_x - b_ein
    mu_plus, mu_minus = 1.0 + b_ein / beta_x, b_ein / beta_x - 1.0
    mu_tot = mu_plus + mu_minus

    sis = _make_sie(caustics, cosmo, "sis", z_l=0.5, z_s=1.5, x0=0.0, y0=0.0, q=1.0, phi=0.0, Rein=b_ein)
    prep = prepare_lens(LensSpec(lens=sis, lens_parameters=()))
    morph = _MorphParams(n=0.5, r_eff=0.04, q=1.0, pa_deg=0.0)
    ie = sersic_unit_flux_ie(morph.n, morph.r_eff, morph.q)
    i0 = ie * math.exp(sersic_b_n(morph.n))
    payload = _LensedPayload(prep, (), 0.0, 0.0, beta_x, 0.0)

    # (a) Exact Liouville surface brightness conservation at both image positions.
    lensed_cls = _get_lensed_sersic_cls()
    with _render_context() as (ap_mod, torch_mod):
        target = _make_target_image(ap_mod, grid)
        rt = _build_lensed_raytracer(payload)[0]
        kw = {
            "target": target,
            "window": ap_mod.Window((0, grid.nx, 0, grid.ny), target),
            "center": [beta_x, 0.0],
            **_sersic_component_kwargs(morph, grid.nx * grid.ny),
        }
        m_exact = lensed_cls(name="exact", raytrace_fn=rt, **{**kw, "softening": 0.0})
        assert float(m_exact.brightness(theta_plus, 0.0)) == pytest.approx(i0, rel=1e-6)
        assert float(m_exact.brightness(theta_minus, 0.0)) == pytest.approx(i0, rel=1e-6)

        m_soft = lensed_cls(name="soft", raytrace_fn=rt, **kw)
        i0_soft = float(ap_mod.models.SersicGalaxy(name="u", **kw).brightness(x=beta_x, y=0.0))
        assert float(m_soft.brightness(theta_plus, 0.0)) == pytest.approx(i0_soft, rel=1e-6)
        assert float(m_soft.brightness(theta_minus, 0.0)) == pytest.approx(i0_soft, rel=1e-6)

    # (b) Full-grid render: peak alignment < 0.5 px, magnification < 1%, & achromatic reuse.
    flux_r, flux_i = 1000.0, 2500.0
    job = _lensed_job("src", {"u": 0.0, "r": flux_r, "i": flux_i}, morph, payload)
    plane = StaticLightPlane(grid, [job], survey_name="lsst", survey_bands=("u", "r", "i"))

    render_calls = 0
    orig_render = render_mod._render_lensed_component

    def _counting_render(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(render_mod, "_render_lensed_component", _counting_render)
    assert not np.any(plane.fourier("u")) and render_calls == 0
    assert not plane.fourier("r").flags.writeable and render_calls == 1
    assert not plane.fourier("i").flags.writeable and render_calls == 1

    img_r, img_i, i_mid = plane.image("r").data, plane.image("i").data, -grid.origin_i
    assert float(img_r.sum()) == pytest.approx(mu_tot * flux_r, rel=1e-2)
    assert float(img_r[:, i_mid:].sum()) == pytest.approx(mu_plus * flux_r, rel=1e-2)
    assert float(img_r[:, :i_mid].sum()) == pytest.approx(mu_minus * flux_r, rel=1e-2)
    assert float(img_i.sum()) == pytest.approx(mu_tot * flux_i, rel=1e-2)
    np.testing.assert_allclose(img_i, (flux_i / flux_r) * img_r, rtol=1e-12, atol=1e-12)

    for i_sl, theta in ((slice(i_mid, grid.nx), theta_plus), (slice(0, i_mid), theta_minus)):
        ic, jc, _, _ = _local_peak_centroid(img_r, i_sl)
        ie_px, je_px = grid.plane_to_pixel(theta, 0.0)
        assert math.hypot(ic - float(ie_px), jc - float(je_px)) < 0.5

    # (c) Off-center lens + non-zero beta_y + band-varying stays lazy per band with < 0.5 px peaks.
    off_x, off_y, bx_off, by_off = 0.23, -0.17, 0.35, -0.25
    b_mag = math.hypot(bx_off, by_off)
    ux_b, uy_b = bx_off / b_mag, by_off / b_mag
    mu_off = 2.0 * b_ein / b_mag
    job_var = _lensed_job(
        "src_var",
        {"r": flux_r, "i": flux_i},
        {"r": morph, "i": morph},
        dataclasses.replace(
            payload, lens_x=off_x, lens_y=off_y, src_rel_lens_x=bx_off, src_rel_lens_y=by_off
        ),
    )
    plane_var = StaticLightPlane(grid, [job_var], survey_name="lsst", survey_bands=("r", "i"))
    render_calls = 0
    img_vr = plane_var.image("r").data
    assert render_calls == 1 and float(img_vr.sum()) == pytest.approx(mu_off * flux_r, rel=1e-2)
    i_split = int(round(float(grid.plane_to_pixel(off_x, off_y)[0])))
    for i_sl, r_img in ((slice(i_split, grid.nx), b_mag + b_ein), (slice(0, i_split), b_mag - b_ein)):
        ic, jc, ip, jp = _local_peak_centroid(img_vr, i_sl)
        ie_px, je_px = grid.plane_to_pixel(off_x + r_img * ux_b, off_y + r_img * uy_b)
        assert math.hypot(ic - float(ie_px), jc - float(je_px)) < 0.5
        assert math.hypot(ip - float(ie_px), jp - float(je_px)) < 0.5
    assert float(plane_var.image("i").data.sum()) == pytest.approx(mu_off * flux_i, rel=1e-2)
    assert render_calls == 2


def _sis_finite_source_oracle(b_ein: float, beta_x: float, morph: _MorphParams) -> tuple[float, float]:
    """Independent 2D source-plane quantile quadrature returning ``(total, counter)`` SIS fluxes."""
    tx, tw = roots_legendre(128)
    s_n = 0.5 * (tx + 1.0)
    t, w = s_n * s_n, (s_n * tw)[:, None] / 128
    r = morph.r_eff * np.power(
        gammaincinv(2.0 * morph.n, np.minimum(t, 1.0 - 1e-15)) / sersic_b_n(morph.n), morph.n
    )
    phi = (np.arange(128, dtype=np.float64) + 0.5) * (2.0 * math.pi / 128)
    cp, sp = math.cos(math.radians(morph.pa_deg)), math.sin(math.radians(morph.pa_deg))
    u, v = r[:, None] * np.cos(phi)[None, :], r[:, None] * np.sin(phi)[None, :]
    rb = np.hypot(beta_x + morph.q * u * cp + v * sp, -morph.q * u * sp + v * cp)
    mu_m = np.where(rb < b_ein, b_ein / rb - 1.0, 0.0)
    return float(np.sum(w * (1.0 + b_ein / rb + mu_m))), float(np.sum(w * mu_m))


@pytest.mark.parametrize("case", [(0.45, 0.02, 0.01), (-1.0, 0.05, 0.01), (-1.1, 0.04, 0.2)])
def test_lensed_compact_elongated_flux_and_grid_invariance(
    make_scene_grid: Callable[..., SceneGrid],
    caustics_torch: tuple[Any, Any],
    case: tuple[float, float, float],
) -> None:
    """Compact elongated and near-center counter-image SIS renders match 2D quadrature (<1%) on 64^2/128^2."""
    pytest.importorskip("astrophot")
    caustics, _ = caustics_torch
    beta_x, r_eff, q = case
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sis = _make_sie(caustics, cosmo, "sis", z_l=0.5, z_s=1.5, x0=0.0, y0=0.0, q=1.0, phi=0.0, Rein=1.2)
    payload = _LensedPayload(prepare_lens(LensSpec(lens=sis, lens_parameters=())), (), 0.0, 0.0, beta_x, 0.0)
    morph = _MorphParams(n=0.5, r_eff=r_eff, q=q, pa_deg=0.0)
    expected, exp_counter = _sis_finite_source_oracle(1.2, beta_x, morph)

    g64 = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    g128 = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    job = _lensed_job("s", {"r": 1.0}, morph, payload)
    img64 = StaticLightPlane(g64, [job], survey_name="lsst").image("r").data
    img128 = StaticLightPlane(g128, [job], survey_name="lsst").image("r").data

    assert float(img64.sum()) == pytest.approx(expected, rel=1e-2)
    assert float(img128.sum()) == pytest.approx(expected, rel=1e-2)
    if beta_x < 0.0:
        assert float(img128[:, 64:].sum()) == pytest.approx(exp_counter, rel=1e-2)
    np.testing.assert_allclose(img128[32:96, 32:96], img64, rtol=1e-12, atol=1e-12)


def test_lensed_high_n_einstein_rings_and_sie_fold_caustic(
    make_scene_grid: Callable[..., SceneGrid], caustics_torch: tuple[Any, Any]
) -> None:
    """High-n SIS Einstein rings match analytical flux (<1%) and SIE fold caustics converge across grids."""
    pytest.importorskip("astrophot")
    caustics, _ = caustics_torch
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    g128 = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)

    sis = caustics.SIS(cosmology=cosmo, name="sis", z_l=0.5, z_s=1.5, x0=0.0, y0=0.0, Rein=1.2)
    pl_sis = _LensedPayload(prepare_lens(LensSpec(lens=sis, lens_parameters=())), (), 0.0, 0.0, 0.0, 0.0)
    phi = (np.arange(1024, dtype=np.float64) + 0.5) * (2.0 * math.pi / 1024)
    for n, q in ((4.0, 1.0), (8.0, 1.0), (8.0, 0.01)):
        morph = _MorphParams(n=n, r_eff=0.05, q=q, pa_deg=0.0)
        bn, ie = sersic_b_n(n), sersic_unit_flux_ie(n, 0.05, q)
        f_phi = np.hypot(np.cos(phi) / q, np.sin(phi))
        c_int = 1.2 * ie * math.exp(bn) * n * 0.05 / (bn**n) * math.gamma(n)
        x_in, x_out = bn * np.power(f_phi * 24.0, 1.0 / n), bn * np.power(f_phi * 104.0, 1.0 / n)
        inv_r = c_int * float(np.mean((gammainc(n, x_in) + gammainc(n, x_out)) / f_phi)) * 2.0 * math.pi
        exact = inv_r + float(
            np.mean((gammainc(2.0 * n, x_out) - gammainc(2.0 * n, x_in)) / (q * f_phi * f_phi))
        )
        plane = StaticLightPlane(g128, [_lensed_job("r", {"r": 1.0}, morph, pl_sis)], survey_name="lsst")
        assert float(plane.image("r").data.sum()) == pytest.approx(exact, rel=1e-2)

    sie = _make_sie(caustics, cosmo, "sie", z_l=0.5, z_s=1.5, x0=0.0, y0=0.0, q=0.6, phi=0.0, Rein=1.2)
    prep_sie = prepare_lens(LensSpec(lens=sie, lens_parameters=()))
    pl_fold = _LensedPayload(prep_sie, (), 0.0, 0.0, 0.09874, -0.17905)
    g512 = make_scene_grid(512, 512, oversampling=8, native_pixel_scale=0.2)
    for morph in (_MorphParams(0.5, 0.05, 0.01, 0.0), _MorphParams(8.0, 0.05, 0.01, 45.0)):
        job = _lensed_job("f", {"r": 1.0}, morph, pl_fold)
        f128 = float(StaticLightPlane(g128, [job], survey_name="lsst").image("r").data.sum())
        f512 = float(StaticLightPlane(g512, [job], survey_name="lsst").image("r").data.sum())
        assert f128 == pytest.approx(f512, rel=1e-2)


class _LensedSummaryStage(Stage):
    """Module-scope diagnostic stage recording rendered flux, plane digest, and peak alignment."""

    scope = "scene"
    reads = ("components", "static_light")
    writes = ("objects",)
    provides_columns = {"objects": STANDARD_CORE_COLUMNS["objects"]}
    columns = (
        ColumnSpec("total_flux", "object", float),
        ColumnSpec("max_peak_err_px", "object", float),
        ColumnSpec("lens_offset_px", "object", float),
        ColumnSpec("n_images_checked", "object", int),
        ColumnSpec("fourier_sha256_i64", "object", int),
    )

    def run(self, work: Workspace) -> None:
        comps = work["components"]
        plane = work["static_light"]
        assert plane is not None
        grid = plane.grid
        img = plane.image("r").data
        fourier_bytes = plane.fourier("r").tobytes()
        fourier_sha256_i64 = int.from_bytes(hashlib.sha256(fourier_bytes).digest()[:8], "little", signed=True)
        lensed_rows = comps.components.loc[comps.components["class_label"] == "lensed_sn"]
        lens_params = comps.params["lensed_sn"]
        lx, ly = sky_to_tangent(
            lens_params["lens_wrap.lens_ra"].to_numpy(dtype=np.float64),
            lens_params["lens_wrap.lens_dec"].to_numpy(dtype=np.float64),
            grid.ra0,
            grid.dec0,
        )
        lens_offset_px = float(np.min(np.hypot(lx, ly)) / grid.pixel_scale)

        max_err = 0.0
        for _, comp in lensed_rows.iterrows():
            ix_a, iy_a = sky_to_tangent(float(comp["ra"]), float(comp["dec"]), grid.ra0, grid.dec0)
            ie_px, je_px = grid.plane_to_pixel(ix_a, iy_a)
            i_c, j_c = round(float(ie_px)), round(float(je_px))
            i_sl = slice(max(0, i_c - 3), min(grid.nx, i_c + 4))
            j_sl = slice(max(0, j_c - 3), min(grid.ny, j_c + 4))
            ic, jc, _, _ = _local_peak_centroid(img, i_sl, half_box=2, j_slice=j_sl)
            max_err = max(max_err, math.hypot(ic - float(ie_px), jc - float(je_px)))

        work["objects"] = pd.DataFrame(
            {
                "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                "local_object_id": np.array([0], dtype=np.int64),
                "ra": np.array([grid.ra0], dtype=np.float64),
                "dec": np.array([grid.dec0], dtype=np.float64),
                "ra_err": np.array([0.0], dtype=np.float64),
                "dec_err": np.array([0.0], dtype=np.float64),
                "n_detections": np.array([0], dtype=np.int64),
                "first_mjd": np.array([60000.0], dtype=np.float64),
                "last_mjd": np.array([60000.0], dtype=np.float64),
                "total_flux": np.array([float(img.sum())], dtype=np.float64),
                "max_peak_err_px": np.array([max_err], dtype=np.float64),
                "lens_offset_px": np.array([lens_offset_px], dtype=np.float64),
                "n_images_checked": np.array([len(lensed_rows)], dtype=np.int64),
                "fourier_sha256_i64": np.array([fourier_sha256_i64], dtype=np.int64),
            }
        )


def _perturb_param(frame: Any, field: str, value: float) -> Any:
    """Return a copy of ``frame`` with one Arrow struct ``params`` field replaced."""
    copied = frame.copy(deep=True)
    struct = pa.array(copied["params"].array)
    names = [f.name for f in struct.type]
    arrays = [
        pa.array([value] * len(struct), type=pa.float64()) if name == field else struct.field(name)
        for name in names
    ]
    new_struct = pa.StructArray.from_arrays(arrays, names=names)
    copied["params"] = pd.Series(new_struct, dtype=pd.ArrowDtype(new_struct.type), index=copied.index)
    return copied


def _make_e2e_lensed_source(
    *, ra: Any, dec: Any, f_src: float, f_lens: float, src_r_eff: float, lens_q: float, lens_pa: float
) -> ConstantSEDModel:
    """Build a ConstantSEDModel wired with lensed src_host and foreground lens_gal GalaxyLights."""
    src = ConstantSEDModel(brightness=200.0, ra=ra, dec=dec, redshift=1.5, t0=60000.0, node_label="src")
    src_host = GalaxyLight(
        {"core": {"flux": {"r": f_src}, "n": 0.5, "r_eff": src_r_eff, "q": 1.0, "pa": 0.0}},
        centre=(src.ra, src.dec),
        node_label="src_host",
    )
    lens_gal = GalaxyLight(
        {"bulge": {"flux": {"r": f_lens}, "n": 1.0, "r_eff": 0.25, "q": lens_q, "pa": lens_pa}},
        centre=None,
        offset=None,
        node_label="lens_gal",
    )
    src.add_parameter("src_host", src_host.offset_ra)
    src.add_parameter("lens_gal", lens_gal.ra_gal)
    return src


def _make_e2e_emulator(light: dict[str, dict[str, str]], spec: LensSpec) -> PipelineEmulator:
    """Build the standard strong-lens E2E PipelineEmulator ending in _LensedSummaryStage."""
    return PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=15.0),
            UsePSF(Moffat(2.5)),
            StaticLight(light, lenses={"lensed_sn": spec}),
            _LensedSummaryStage(),
        ],
        stamp_size=51,
    )


_SPEC_NO_WRAP = LensSpec(lens=object(), lens_parameters=["sie.Rein"], system_node="sys")
_SPEC_WITH_WRAP = LensSpec(
    lens=object(), lens_parameters=["sie.Rein"], system_node="sys", wrapper_node="lens_wrap"
)
_SPEC_CONFLICT = LensSpec(
    lens=object(), lens_parameters=["sie.Rein"], system_node="sys", wrapper_node="other_wrap"
)
_SPEC_COLLIDE = LensSpec(
    lens=object(), lens_parameters=["sie.Rein"], system_node="sys", wrapper_node="src_host"
)


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "match"),
    [
        ({"light": {"sl": {"src_host": "lensed"}}, "lenses": [_SPEC_NO_WRAP]}, TypeError, "Mapping"),
        ({"light": {"sl": {"src_host": "lensed"}}, "lenses": {"sl": object()}}, TypeError, "LensSpec"),
        ({"light": {"sl": {"src_host": "lensed"}}, "lenses": None}, ValueError, r"requires lenses.*'sl'"),
        (
            {"light": {"sn": {"host": "sky"}}, "lenses": {"other": _SPEC_WITH_WRAP}},
            ValueError,
            r"'other' not present in light",
        ),
        (
            {"light": {"sl": {"lens_gal": "lens"}}, "lenses": {"sl": _SPEC_WITH_WRAP}},
            ValueError,
            r"no 'lensed' role",
        ),
        (
            {"light": {"sl": {"src_host": "lensed"}}, "lenses": {"sl": _SPEC_NO_WRAP}},
            ValueError,
            r"requires a wrapper node.*'sl'",
        ),
        (
            {
                "light": {"sl": {"src_host": "lensed"}},
                "lenses": {"sl": _SPEC_CONFLICT},
                "lens_wrappers": {"sl": "lens_wrap"},
            },
            ValueError,
            r"Conflicting wrapper node",
        ),
        (
            {"light": {"sl": {"src_host": "lensed"}}, "lenses": {"sl": _SPEC_COLLIDE}},
            ValueError,
            r"cannot match a galaxy node label",
        ),
    ],
)
def test_static_light_lenses_validation_without_images_deps(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    exc_type: type[Exception],
    match: str,
) -> None:
    """StaticLight rejects invalid lenses/wrapper configs before importing optional [images] deps."""
    for pkg in ("caustics", "caskade", "torch"):
        monkeypatch.setitem(sys.modules, pkg, None)
    with pytest.raises(exc_type, match=match):
        StaticLight(**kwargs)


def test_static_light_lenses_metadata_validation_and_wrapper_resolution(
    caustics_torch: tuple[Any, Any],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """StaticLight records exact lens params/group_invariant_params and enforces group_cols."""
    caustics, _ = caustics_torch
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sie = _make_sie(caustics, cosmo, "sie", q=0.8, Rein=None)
    sp = _make_sp(caustics, cosmo, [sie], name="lens")

    spec_no_wrap = LensSpec(lens=sp, lens_parameters=["sie.Rein"], system_node="sys")
    spec_with_wrap = LensSpec(
        lens=sp, lens_parameters=["sie.Rein"], system_node="sys", wrapper_node="lens_wrap"
    )

    expected_cols = ("lens_wrap.lens_dec", "lens_wrap.lens_ra", "src_host.*", "sys.sie_Rein", "sys.z_s")
    for s in (
        StaticLight({"sl": {"src_host": "lensed"}}, lenses={"sl": spec_with_wrap}),
        StaticLight(
            {"sl": {"src_host": "lensed"}},
            lenses={"sl": spec_no_wrap},
            lens_wrappers={"sl": "lens_wrap"},
        ),
        StaticLight(
            {"sl": {"src_host": "lensed"}},
            lenses={"sl": spec_with_wrap},
            lens_wrappers={"sl": "lens_wrap"},
        ),
    ):
        assert s.params["sl"] == expected_cols
        assert s.group_invariant_params["sl"] == expected_cols
        assert "lens_wrap.*" not in s.params["sl"]
        assert "lens_wrap.*" not in s.group_invariant_params["sl"]

    survey = make_survey_info(name="none", pixel_scale=0.2, seeing=0.8)
    stage = StaticLight(
        {"sl": {"src_host": "lensed"}, "sn": {"host": "sky"}},
        lenses={"sl": spec_with_wrap},
    )
    stage.check_compatibility(survey, group_cols={"sl": "lens_wrap.system_id"})
    stage.check_compatibility(survey, group_cols=None, class_labels=("sn",))
    for bad_gc in (None, {}, {"sl": ""}):
        with pytest.raises(CompatibilityError, match="sl"):
            stage.check_compatibility(survey, group_cols=bad_gc, class_labels=("sl", "sn"))


def test_static_light_pickle_without_lenses_never_imports_cloudpickle() -> None:
    """Pickling StaticLight without lenses never imports cloudpickle or optional [images] deps."""
    code = (
        "import pickle, sys\n"
        "sys.modules['cloudpickle'] = None\n"
        "from emulynx.images import StaticLight\n"
        "for kw in ({}, {'lenses': {}}):\n"
        "    stage = StaticLight({'sn': {'host': 'sky'}}, **kw)\n"
        "    restored = pickle.loads(pickle.dumps(stage))\n"
        "    assert restored.params == stage.params\n"
        "    assert restored.group_invariant_params == stage.group_invariant_params\n"
        "for pkg in ('astrophot', 'torch', 'caustics', 'caskade'):\n"
        "    assert pkg not in sys.modules, f'{pkg} was unexpectedly imported'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_static_light_cloudpickle_spawn_pool_parity_and_high_dec_alignment(
    caustics_torch: tuple[Any, Any],
    make_survey_info: Callable[..., SurveyInfo],
    spawn_pool: Any,
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Two-system serial/spawn_pool match bit-for-bit, align 4 peaks at dec=75, and guard inputs."""
    ap = pytest.importorskip("astrophot")
    caustics, torch = caustics_torch

    si = make_survey_info(
        name="none", n_visits=1, filters=["r"], pixel_scale=0.2, dec_center=75.0, seeing=0.7, noise_err=None
    )
    si.obstable.radius = 2.0
    b_eins = [1.2, 0.85]
    betas = [(0.35, -0.20), (-0.25, 0.20)]
    cos_dec = math.cos(math.radians(75.0))
    lens_ras = [180.0 - 3.0 / (3600.0 * cos_dec), 180.0 + 3.0 / (3600.0 * cos_dec)]
    lens_decs = [75.0 - 1.5 / 3600.0, 75.0 + 1.5 / 3600.0]
    b_mags = [math.hypot(bx, by) for bx, by in betas]
    mu_tots = [2.0 * b / bm for b, bm in zip(b_eins, b_mags, strict=True)]
    img_x = [
        [(bm + b) * bx / bm, (bm - b) * bx / bm] for b, (bx, _), bm in zip(b_eins, betas, b_mags, strict=True)
    ]
    img_y = [
        [(bm + b) * by / bm, (bm - b) * by / bm] for b, (_, by), bm in zip(b_eins, betas, b_mags, strict=True)
    ]
    macro_mags = [[1.0 + b / bm, b / bm - 1.0] for b, bm in zip(b_eins, b_mags, strict=True)]
    f_src, f_lens, f_sky = 1000.0, 200.0, 50.0

    gv = lambda vals: GivenValueList(np.array(vals), stateful=False)  # noqa: E731
    src = _make_e2e_lensed_source(
        ra=gv(lens_ras),
        dec=gv(lens_decs),
        f_src=f_src,
        f_lens=f_lens,
        src_r_eff=0.04,
        lens_q=0.85,
        lens_pa=20.0,
    )
    src.add_parameter("sys_sie_Rein", gv(b_eins))
    src.add_parameter("sys_z_s", gv([1.5, 1.5]))

    lens_model = ResolvedStrongLensModel(
        src,
        source_x=gv([bx for bx, _ in betas]),
        source_y=gv([by for _, by in betas]),
        image_x=gv(img_x),
        image_y=gv(img_y),
        macro_magnifications=gv(macro_mags),
        time_delays=gv([[0.0, 5.0], [0.0, 4.0]]),
        num_images=gv([2, 2]),
        node_label="lens_wrap",
    )
    lensed_res = simulate_lightcurves(
        lens_model,
        num_samples=2,
        batch_size=1,
        rng=np.random.default_rng(11),
        survey_info=si,
        apply_saturation=False,
        progress_bar=False,
    )
    assert pd.json_normalize(lensed_res["params"])["lens_wrap.system_id"].nunique() == 2

    # Companion sky galaxy keeps the FoF scene tangent point distinct from both lens centers.
    sky_src = ConstantSEDModel(
        brightness=100.0,
        ra=180.0,
        dec=75.0 + 4.0 / 3600.0,
        redshift=0.2,
        t0=60000.0,
        node_label="sn",
    )
    sky_host = GalaxyLight(
        {"disk": {"flux": {"r": f_sky}, "n": 1.0, "r_eff": 0.3, "q": 0.8, "pa": 10.0}},
        centre=(sky_src.ra, sky_src.dec),
        node_label="host",
    )
    sky_src.add_parameter("host", sky_host.offset_ra)
    sky_res = simulate_lightcurves(
        sky_src,
        num_samples=1,
        rng=np.random.default_rng(12),
        survey_info=si,
        apply_saturation=False,
        progress_bar=False,
    )

    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sie = _make_sie(caustics, cosmo, "sie", x0=0.0, y0=0.0, q=1.0, phi=0.0, Rein=None)
    sp = _make_sp(caustics, cosmo, [sie], name="lens", z_s=None)
    spec = LensSpec(
        lens=sp,
        lens_parameters={"sie.Rein": "src.sys_sie_Rein", "lens.z_s": "src.sys_z_s"},
        wrapper_node="lens_wrap",
    )
    emu = _make_e2e_emulator(
        {"lensed_sn": {"src_host": "lensed", "lens_gal": "lens"}, "sn": {"host": "sky"}}, spec
    )

    orig_threads, orig_device, orig_dtype = torch.get_num_threads(), ap.config.DEVICE, ap.config.DTYPE
    try:
        torch.set_num_threads(2)
        em_kw: dict[str, Any] = {
            "emulators": {"none": emu},
            "group_cols": {"lensed_sn": "lens_wrap.system_id"},
            "rng": 17,
            "progress_bar": False,
        }
        serial = emulate_products({"lensed_sn": lensed_res, "sn": sky_res}, si, **em_kw)["none"]
        assert torch.get_num_threads() == 2
        assert orig_device == ap.config.DEVICE
        assert orig_dtype == ap.config.DTYPE
        parallel = emulate_products(
            {"lensed_sn": lensed_res, "sn": sky_res}, si, executor=spawn_pool, **em_kw
        )["none"]
    finally:
        torch.set_num_threads(orig_threads)

    assert_emulated_catalogs_equal(serial, parallel)
    assert len(serial) == 1
    row = serial.iloc[0]
    assert int(row["fourier_sha256_i64"]) == int(parallel["fourier_sha256_i64"].iloc[0])
    assert int(row["n_images_checked"]) == 4
    assert float(row["lens_offset_px"]) > 5.0
    assert float(row["max_peak_err_px"]) < 0.5
    expected_flux = sum(mu * f_src + f_lens for mu in mu_tots) + f_sky
    assert float(row["total_flux"]) == pytest.approx(expected_flux, rel=1e-2)

    good_p0 = lensed_res.iloc[[0]].copy(deep=True)
    bad_p1 = _perturb_param(lensed_res.iloc[[1]], "src.sys_sie_Rein", 1.35)
    with pytest.raises(ValueError, match=r"src\.sys_sie_Rein"):
        emulate_products({"lensed_sn": ClassRound((good_p0, bad_p1))}, si, **em_kw)

    for col, match in (("src.sys_sie_Rein", r"src\.sys_sie_Rein"), ("src_host.ra_gal", r"src_host\.ra_gal")):
        with pytest.raises(ValueError, match=match):
            emulate_products({"lensed_sn": _perturb_param(good_p0, col, float("nan"))}, si, **em_kw)


def test_full_e2e_caustics_strong_lens_system_pipeline(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Full CausticsStrongLensSystem + ResolvedStrongLensModel + StaticLight E2E matches flux and peaks."""
    pytest.importorskip("astrophot")
    pytest.importorskip("caustics.lenses.func.adaptive")
    caustics = pytest.importorskip("caustics")
    pytest.importorskip("torch")
    from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem

    si = make_survey_info(
        name="none", n_visits=1, filters=["r"], pixel_scale=0.2, dec_center=10.0, seeing=0.7, noise_err=None
    )
    si.obstable.radius = 2.0
    f_src, f_lens = 1000.0, 200.0
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    sie = _make_sie(caustics, cosmo, "sie", x0=0.0, y0=0.0, q=0.75, phi=0.3, Rein=None)
    sp = _make_sp(caustics, cosmo, [sie], name="lens", z_s=None)

    src = _make_e2e_lensed_source(
        ra=180.0, dec=10.0, f_src=f_src, f_lens=f_lens, src_r_eff=0.02, lens_q=0.8, lens_pa=15.0
    )
    system = CausticsStrongLensSystem(
        sp,
        lens_parameters={"sie.Rein": 1.2},
        z_s=src.redshift,
        fov=5.0,
        init_res=24,
        min_img_sep=1e-2,
        max_images=5,
        node_label="sys",
    )
    lens_model = ResolvedStrongLensModel(src, **system.resolved_inputs(), node_label="lens_wrap")
    sim_res = simulate_lightcurves(
        lens_model,
        num_samples=1,
        batch_size=1,
        rng=np.random.default_rng(4),
        survey_info=si,
        apply_saturation=False,
        progress_bar=False,
    )
    mu_sum = float(np.sum(np.abs(pd.json_normalize(sim_res["params"])["lens_wrap.macro_magnification"])))

    spec = LensSpec(lens=sp, lens_parameters=["sie.Rein"], system_node="sys", wrapper_node="lens_wrap")
    emu = _make_e2e_emulator({"lensed_sn": {"src_host": "lensed", "lens_gal": "lens"}}, spec)
    catalog = emulate_products(
        {"lensed_sn": sim_res},
        si,
        emulators={"none": emu},
        group_cols={"lensed_sn": "lens_wrap.system_id"},
        rng=19,
        progress_bar=False,
    )["none"]

    assert len(catalog) == 1
    row = catalog.iloc[0]
    assert int(row["n_images_checked"]) == len(sim_res)
    assert float(row["max_peak_err_px"]) < 0.5
    assert float(row["total_flux"]) == pytest.approx(mu_sum * f_src + f_lens, rel=1e-2)
