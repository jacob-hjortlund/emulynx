"""Unit tests for ``LensSpec``, lens preparation, and ``_LensedSersicGalaxy`` rendering."""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from lightcurvelynx.base_models import ParameterizedNode

import emulynx.images as images
import emulynx.images._lens_prep as lens_prep_mod
import emulynx.images._render as render_mod
from emulynx.exceptions import CompatibilityError
from emulynx.images import LensSpec, SceneGrid, StaticLightPlane
from emulynx.images._lens_prep import extract_lens_centers, prepare_lens
from emulynx.images._render import (
    _LENS_CENTER_AVOIDANCE_EPS_ARCSEC,
    _ComponentJob,
    _GalaxyJob,
    _get_lensed_sersic_cls,
    _LensedPayload,
    _make_raytrace_closure,
    _make_target_image,
    _MorphParams,
    _render_context,
    _sersic_component_kwargs,
)
from emulynx.images._sersic import sersic_b_n, sersic_unit_flux_ie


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
        role="lensed",
        cx=0.0,
        cy=0.0,
        components=(_ComponentJob(name="core", fluxes=fluxes, morph=morph),),
        lens_payload=payload,
    )


def _local_peak_centroid(img: np.ndarray, i_slice: slice, half_box: int = 3) -> tuple[float, float, int, int]:
    """Return flux-weighted ``(ic, jc)`` centroid and integer ``(ip, jp)`` peak in ``img[:, i_slice]``."""
    sub = img[:, i_slice]
    jp_raw, ip_rel = np.unravel_index(int(np.argmax(sub)), sub.shape)
    jp, ip = int(jp_raw), int(ip_rel) + (i_slice.start or 0)
    j0, j1 = max(0, jp - half_box), min(img.shape[0], jp + half_box + 1)
    i0, i1 = max(0, ip - half_box), min(img.shape[1], ip + half_box + 1)
    patch = img[j0:j1, i0:i1]
    ii, jj = np.meshgrid(np.arange(i0, i1, dtype=np.float64), np.arange(j0, j1, dtype=np.float64))
    total = float(patch.sum())
    return float(np.sum(patch * ii) / total), float(np.sum(patch * jj) / total), ip, jp


def test_lensed_sersic_singularity_avoidance_and_no_caskade_adoption(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Singularity avoidance prevents NaN on on-/off-center lenses without caskade lens adoption."""
    pytest.importorskip("astrophot")
    torch = pytest.importorskip("torch")
    caustics = pytest.importorskip("caustics")

    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    cosmo = caustics.FlatLambdaCDM(name="cosmo")
    morph = _MorphParams(n=1.0, r_eff=0.15, q=0.7, pa_deg=25.0)

    # (a) On-center SIE: grid pixel (ny // 2, nx // 2) lands directly on (0.0, 0.0).
    prep_on = prepare_lens(
        LensSpec(
            lens=_make_sie(caustics, cosmo, "sie_on", z_l=0.5, z_s=1.5, x0=0.0, y0=0.0, Rein=1.1),
            lens_parameters=(),
        )
    )
    raw_bx, raw_by = prep_on.stored_lens.raytrace(
        torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
    )
    assert bool(torch.isnan(raw_bx)) and bool(torch.isnan(raw_by))

    payload_on = _LensedPayload(prep_on, (), 0.0, 0.0, 0.2, -0.1)
    plane_on = StaticLightPlane(
        grid, [_lensed_job("src_on", {"r": 500.0}, morph, payload_on)], survey_name="lsst"
    )
    assert np.all(np.isfinite(plane_on.fourier("r")))
    assert np.all(np.isfinite(plane_on.image("r").data)) and float(plane_on.image("r").data.sum()) > 0.0

    # (b) Off-center 2-component SinglePlane([sie1, sie2]) with exact grid pixels on every (x0_k, y0_k).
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
    raw_sx, raw_sy = prep_sp.stored_lens.raytrace(
        torch.tensor([x0_1, x0_2], dtype=torch.float64),
        torch.tensor([y0_1, y0_2], dtype=torch.float64),
        params=torch.tensor(pvals, dtype=torch.float64),
    )
    assert bool(torch.all(torch.isnan(raw_sx))) and bool(torch.all(torch.isnan(raw_sy)))

    payload_sp = _LensedPayload(prep_sp, pvals, lens_x, lens_y, 0.1, 0.05)
    plane_sp = StaticLightPlane(
        grid, [_lensed_job("src_sp", {"r": 300.0}, morph, payload_sp)], survey_name="lsst"
    )
    assert np.all(np.isfinite(plane_sp.fourier("r")))
    assert np.all(np.isfinite(plane_sp.image("r").data)) and float(plane_sp.image("r").data.sum()) > 0.0

    # (c) Cached class, zero caskade adoption of stored_lens, radial clamping, and post-raytrace mask.
    cls_a = _get_lensed_sersic_cls()
    assert cls_a is _get_lensed_sersic_cls()
    with _render_context() as (ap_mod, torch_mod):
        target = _make_target_image(ap_mod, grid)
        rt = _make_raytrace_closure(torch_mod, payload_sp)
        eps = _LENS_CENTER_AVOIDANCE_EPS_ARCSEC
        bx_c, by_c = rt(
            torch_mod.tensor([float(px1_x), float(px2_x) + 0.25 * eps], dtype=torch_mod.float64),
            torch_mod.tensor([float(px1_y), float(px2_y) - 0.25 * eps], dtype=torch_mod.float64),
        )
        assert bool(torch_mod.all(torch_mod.isfinite(bx_c))) and bool(torch_mod.all(torch_mod.isfinite(by_c)))

        win = ap_mod.Window((0, grid.nx, 0, grid.ny), target)
        kw = _sersic_component_kwargs(morph, grid.nx * grid.ny)
        model = cls_a(name="lensed", target=target, window=win, raytrace_fn=rt, center=[0.1, 0.05], **kw)
        assert prep_sp.stored_lens not in model.children.values()
        assert prep_sp.stored_lens not in model.topological_ordering()
        assert [p.name for p in model.dynamic_params] == ["center", "q", "PA", "n", "Re", "Ie"]

        nan_model = cls_a(
            name="nan_mask",
            target=target,
            window=win,
            raytrace_fn=lambda x, y: (
                torch_mod.full_like(x, float("nan")),
                torch_mod.full_like(y, float("inf")),
            ),
            center=[0.0, 0.0],
            **kw,
        )
        assert float(nan_model.brightness(0.0, 0.0)) == 0.0

    with pytest.raises(ValueError, match="lens_payload"):
        StaticLightPlane(grid, [_lensed_job("bad", {"r": 10.0}, morph, None)], survey_name="lsst").fourier(
            "r"
        )


def test_lensed_sersic_liouville_brightness_and_point_limit_magnification(
    make_scene_grid: Callable[..., SceneGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Circular SIS preserves Liouville surface brightness, aligns peaks, and conserves magnified flux."""
    pytest.importorskip("astrophot")
    pytest.importorskip("torch")
    caustics = pytest.importorskip("caustics")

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
        rt = _make_raytrace_closure(torch_mod, payload)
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

    # (c) Off-center lens + band-varying lensed component stays lazy per band with < 0.5 px peaks.
    off_x, off_y = 0.23, -0.17
    job_var = _lensed_job(
        "src_var",
        {"r": flux_r, "i": flux_i},
        {"r": morph, "i": morph},
        dataclasses.replace(payload, lens_x=off_x, lens_y=off_y),
    )
    plane_var = StaticLightPlane(grid, [job_var], survey_name="lsst", survey_bands=("r", "i"))
    render_calls = 0
    img_vr = plane_var.image("r").data
    assert render_calls == 1 and float(img_vr.sum()) == pytest.approx(mu_tot * flux_r, rel=1e-2)
    i_split = int(round(float(grid.plane_to_pixel(off_x, off_y)[0])))
    for i_sl, theta in ((slice(i_split, grid.nx), theta_plus), (slice(0, i_split), theta_minus)):
        ic, jc, ip, jp = _local_peak_centroid(img_vr, i_sl)
        ie_px, je_px = grid.plane_to_pixel(off_x + theta, off_y)
        assert math.hypot(ic - float(ie_px), jc - float(je_px)) < 0.5
        assert math.hypot(ip - float(ie_px), jp - float(je_px)) < 0.5
    assert float(plane_var.image("i").data.sum()) == pytest.approx(mu_tot * flux_i, rel=1e-2)
    assert render_calls == 2
