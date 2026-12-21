"""Unit and numerical oracle tests for AstroPhot 1.0.0 unlensed rendering."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.integrate import dblquad
from scipy.special import gammainc

import emulynx.images._render as render_mod
from emulynx.exceptions import CompatibilityError
from emulynx.images import Gaussian, ImagePlane, SceneGrid, StaticLightPlane, psf_to_fourier
from emulynx.images._render import (
    _ComponentJob,
    _compute_unlensed_window,
    _GalaxyJob,
    _make_target_image,
    _MorphParams,
    _render_context,
    _render_unlensed_component,
)
from emulynx.images._sersic import sersic_b_n, sersic_truncation_radius, sersic_unit_flux_ie

ap = pytest.importorskip("astrophot")
torch = pytest.importorskip("torch")


def _sersic_sb(x: float, y: float, *, cx: float, cy: float, n: float, r_eff: float, q: float) -> float:
    """Evaluate unit-flux unrotated elliptical Sersic surface brightness at ``(x, y)``."""
    b_n = sersic_b_n(n)
    ie = sersic_unit_flux_ie(n, r_eff, q)
    # PA = 0 deg (North): major axis along +y, minor axis along +x.
    r_ell = math.hypot((x - cx) / q, y - cy)
    return ie * math.exp(-b_n * ((r_ell / r_eff) ** (1.0 / n) - 1.0))


def _angular_diff_deg_mod180(a: float, b: float) -> float:
    """Return shortest angular separation between two position angles modulo 180 deg."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


def _render_one(
    grid: SceneGrid,
    *,
    cx: float,
    cy: float,
    morph: _MorphParams,
    window_bounds: tuple[int, int, int, int] | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Render one unit-flux Sersic component inside ``_render_context`` on ``grid``."""
    with _render_context() as (ap_mod, _):
        target = _make_target_image(ap_mod, grid)
        return _render_unlensed_component(
            ap_mod, target, grid, cx=cx, cy=cy, morph=morph, window_bounds=window_bounds
        )


def _single_job(
    node: str,
    fluxes: Mapping[str, float],
    morph: _MorphParams | Mapping[str, _MorphParams],
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    comp: str = "disk",
    cls: str = "cls",
) -> _GalaxyJob:
    """Build a single-component ``_GalaxyJob`` for concise test setup."""
    return _GalaxyJob(
        node_label=node,
        class_label=cls,
        role="sky",
        cx=cx,
        cy=cy,
        components=(_ComponentJob(name=comp, fluxes=fluxes, morph=morph),),
    )


def _exact_rect_sersic_flux(
    grid: SceneGrid,
    bounds: tuple[int, int, int, int],
    *,
    cx: float,
    cy: float,
    morph: _MorphParams,
) -> float:
    """Compute exact enclosed unit-flux Sersic integral inside ``bounds`` via 1D polar quadrature."""
    i0, i1, j0, j1 = bounds
    s = grid.pixel_scale
    x_lo, x_hi = (i0 - 0.5 + grid.origin_i) * s, (i1 - 0.5 + grid.origin_i) * s
    y_lo, y_hi = (j0 - 0.5 + grid.origin_j) * s, (j1 - 0.5 + grid.origin_j) * s
    theta = (np.arange(2048, dtype=np.float64) + 0.5) * (2.0 * np.pi / 2048)
    ct, st = np.cos(theta), np.sin(theta)
    rx = np.where(ct > 0, x_hi - cx, x_lo - cx) / ct
    ry = np.where(st > 0, y_hi - cy, y_lo - cy) / st
    pa_rad = math.radians(morph.pa_deg)
    u = ct * math.sin(pa_rad) + st * math.cos(pa_rad)
    v = ct * math.cos(pa_rad) - st * math.sin(pa_rad)
    g = np.sqrt(u * u + (v / morph.q) ** 2)
    frac = gammainc(
        2.0 * morph.n, sersic_b_n(morph.n) * np.power(np.minimum(rx, ry) * g / morph.r_eff, 1.0 / morph.n)
    )
    return float(np.mean(frac / (morph.q * g * g)))


@pytest.mark.parametrize("n", [0.36, 0.5, 1.0, 2.0, 4.0, 8.0])
def test_sersic_b_n_exact_parity_with_astrophot(n: float) -> None:
    """Pure-NumPy sersic_b_n matches AstroPhot 1.0.0 sersic_n_to_b to float64 precision."""
    expected = float(ap.models.func.sersic_n_to_b(n))
    actual = sersic_b_n(n)
    assert actual == expected


@pytest.mark.parametrize(
    ("n", "r_eff", "q"),
    [(0.5, 0.2, 1.0), (1.0, 0.3, 0.6), (2.0, 0.25, 0.5), (4.0, 0.05, 0.8), (4.0, 0.4, 0.4)],
)
def test_unlensed_render_pixel_center_and_flux_conservation(
    make_scene_grid: Callable[..., SceneGrid], n: float, r_eff: float, q: float
) -> None:
    """Unlensed full-grid and windowed renders preserve pixel center and analytical flux."""
    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    cx, cy = 0.13, -0.07
    morph = _MorphParams(n=n, r_eff=r_eff, q=q, pa_deg=0.0)
    full_bounds = (0, grid.nx, 0, grid.ny)

    with _render_context() as (ap_mod, _):
        target = _make_target_image(ap_mod, grid)
        win_res = _render_unlensed_component(ap_mod, target, grid, cx=cx, cy=cy, morph=morph)
        full_res = _render_unlensed_component(
            ap_mod, target, grid, cx=cx, cy=cy, morph=morph, window_bounds=full_bounds
        )

    assert win_res is not None and full_res is not None
    (i0, i1, j0, j1), win_img = win_res
    (fi0, fi1, fj0, fj1), full_img = full_res
    assert (fi0, fi1, fj0, fj1) == full_bounds
    assert win_img.shape == (j1 - j0, i1 - i0) and full_img.shape == grid.shape
    assert win_img.dtype == np.float64

    i_exp_arr, j_exp_arr = grid.plane_to_pixel(cx, cy)
    i_exp, j_exp = float(i_exp_arr), float(j_exp_arr)
    for (bi0, _bi1, bj0, _bj1), img in ((win_res[0], win_img), (full_res[0], full_img)):
        peak_j, peak_i = np.unravel_index(int(np.argmax(img)), img.shape)
        assert abs((bi0 + peak_i) - i_exp) < 0.6
        assert abs((bj0 + peak_j) - j_exp) < 0.6

    if q == 1.0:
        for (bi0, bi1, bj0, bj1), img in ((win_res[0], win_img), (full_res[0], full_img)):
            ii, jj = np.meshgrid(np.arange(bi0, bi1, dtype=np.float64), np.arange(bj0, bj1, dtype=np.float64))
            flux_sum = float(img.sum())
            assert abs(float(np.sum(img * ii) / flux_sum) - i_exp) < 1e-3
            assert abs(float(np.sum(img * jj) / flux_sum) - j_exp) < 1e-3
        s = grid.pixel_scale
        half_w = min(abs(s * (i0 + grid.origin_i - 0.5) - cx), abs(s * (i1 + grid.origin_i - 0.5) - cx))
        half_h = min(abs(s * (j0 + grid.origin_j - 0.5) - cy), abs(s * (j1 + grid.origin_j - 0.5) - cy))
        assert min(half_w, half_h) >= 0.99 * sersic_truncation_radius(n, r_eff)
        assert float(win_img.sum()) == pytest.approx(1.0, rel=1e-2)
    else:
        assert float(win_img.sum()) <= 1.005
        assert float(win_img.sum()) == pytest.approx(float(full_img.sum()), rel=1e-2)
        assert float(full_img.sum()) == pytest.approx(1.0, rel=1e-2)


def test_unlensed_render_integer_pixel_center_with_unequal_origins() -> None:
    """Integer-centered galaxy peaks at exact ``[j0, i0]`` when ``origin_i != origin_j``."""
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=64,
        ny=64,
        origin_i=-22,
        origin_j=-40,
        pad_native_px=0,
    )
    i_target, j_target = 25, 37
    cx, cy = grid.pixel_to_plane(float(i_target), float(j_target))
    morph = _MorphParams(n=1.0, r_eff=0.2, q=0.7, pa_deg=35.0)
    win_res = _render_one(grid, cx=float(cx), cy=float(cy), morph=morph)
    full_res = _render_one(grid, cx=float(cx), cy=float(cy), morph=morph, window_bounds=(0, 64, 0, 64))
    assert win_res is not None and full_res is not None
    for (bi0, _bi1, bj0, _bj1), img in (win_res, full_res):
        peak_j, peak_i = np.unravel_index(int(np.argmax(img)), img.shape)
        assert (bj0 + peak_j, bi0 + peak_i) == (j_target, i_target)
        assert float(img.sum()) == pytest.approx(1.0, rel=1e-2)


@pytest.mark.parametrize(
    ("n", "r_eff", "q", "pa_deg", "cx", "cy"),
    [
        (0.5, 0.05, 0.5, 0.0, 0.0, 0.0),
        (0.5, 0.05, 1.0, 0.0, 0.05, 0.05),
        (0.5, 0.03, 0.25, 45.0, 0.025, 0.075),
        (1.0, 0.03, 0.25, 0.0, 0.05, 0.05),
        (2.0, 0.03, 0.25, 90.0, 0.05, 0.05),
        (4.0, 0.03, 0.25, 0.0, 0.025, 0.075),
        (8.0, 0.03, 0.25, 0.0, 0.025, 0.075),
        (8.0, 0.05, 0.5, 45.0, 0.0, 0.0),
        (0.5, 0.35, 0.05, 0.0, 0.05, 0.0),
        (1.0, 0.35, 0.025, 0.0, 0.045, 0.0),
        (0.5, 0.35, 0.01, 35.0, 0.03, 0.04),
    ],
)
def test_compact_galaxy_tight_window_flux_accuracy(
    make_scene_grid: Callable[..., SceneGrid],
    n: float,
    r_eff: float,
    q: float,
    pa_deg: float,
    cx: float,
    cy: float,
) -> None:
    """Compact and thin edge-on galaxies match exact enclosed flux within 1%."""
    grid = make_scene_grid(256, 256, oversampling=2, native_pixel_scale=0.2)
    morph = _MorphParams(n=n, r_eff=r_eff, q=q, pa_deg=pa_deg)
    rendered = _render_one(grid, cx=cx, cy=cy, morph=morph)
    assert rendered is not None
    bounds, img = rendered
    assert np.all(np.isfinite(img)) and float(img.min()) >= 0.0
    assert float(img.sum()) == pytest.approx(
        _exact_rect_sersic_flux(grid, bounds, cx=cx, cy=cy, morph=morph), rel=1e-2
    )


def test_core_pixel_integration_matches_inclusion_exclusion_near_edge(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Per-pixel core flux matches independent quadrant inclusion-exclusion 0.002\" from a pixel edge."""
    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    s, cx, cy = grid.pixel_scale, 0.048, 0.0  # 0.002" left of pixel edge x = 0.05".
    morph = _MorphParams(n=8.0, r_eff=0.2, q=0.5, pa_deg=0.0)
    rendered = _render_one(grid, cx=cx, cy=cy, morph=morph)
    assert rendered is not None
    (i0, _i1, j0, _j1), img = rendered
    bn = sersic_b_n(morph.n)
    phi = (np.arange(4096, dtype=np.float64) + 0.5) * (0.5 * math.pi / 4096)
    inv_c, inv_s = 1.0 / (morph.q * np.cos(phi)), 1.0 / np.sin(phi)

    def _qflux(x: float, y: float) -> float:
        if x == 0.0 or y == 0.0:
            return 0.0
        r_max = np.minimum(abs(x) * inv_c, abs(y) * inv_s)
        frac = gammainc(2.0 * morph.n, bn * np.power(r_max / morph.r_eff, 1.0 / morph.n))
        return math.copysign(1.0, x * y) * 0.25 * float(np.mean(frac))

    ic, jc = math.floor(cx / s - grid.origin_i), math.floor(cy / s - grid.origin_j)
    for j in range(jc - 1, jc + 2):
        y0, y1 = (j - 0.5 + grid.origin_j) * s - cy, (j + 0.5 + grid.origin_j) * s - cy
        for i in range(ic - 1, ic + 2):
            x0, x1 = (i - 0.5 + grid.origin_i) * s - cx, (i + 0.5 + grid.origin_i) * s - cx
            ref = _qflux(x1, y1) - _qflux(x0, y1) - _qflux(x1, y0) + _qflux(x0, y0)
            assert img[j - j0, i - i0] == pytest.approx(ref, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("pa_deg", [0.0, 30.0, 45.0, 90.0, 135.0])
def test_unlensed_render_pa_moment_oracle(make_scene_grid: Callable[..., SceneGrid], pa_deg: float) -> None:
    """Second-moment PA matches input degrees East of North across all quadrants."""
    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    rendered = _render_one(grid, cx=0.0, cy=0.0, morph=_MorphParams(n=1.0, r_eff=0.6, q=0.3, pa_deg=pa_deg))
    assert rendered is not None
    (i0, i1, j0, j1), img = rendered
    ii, jj = np.meshgrid(np.arange(i0, i1, dtype=np.float64), np.arange(j0, j1, dtype=np.float64))
    xx, yy = grid.pixel_to_plane(ii, jj)
    total = float(img.sum())
    dx = xx - float(np.sum(img * xx) / total)
    dy = yy - float(np.sum(img * yy) / total)
    m_xx, m_yy, m_xy = (
        float(np.sum(img * dx * dx) / total),
        float(np.sum(img * dy * dy) / total),
        float(np.sum(img * dx * dy) / total),
    )
    pa_meas = (0.5 * math.degrees(math.atan2(2.0 * m_xy, m_yy - m_xx))) % 180.0
    assert _angular_diff_deg_mod180(pa_meas, pa_deg) < 0.5


def test_truncated_window_preserves_flux_without_renormalization_bias(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Truncated windows match full subslices and 2D integrals without upward bias."""
    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    cx, cy = 0.05, -0.03
    n, r_eff, q = 1.0, 0.5, 0.7
    trunc_bounds = (28, 38, 27, 36)  # ~1 R_e truncation around center.

    with _render_context() as (ap_mod, _):
        target = _make_target_image(ap_mod, grid)
        # (a) Fixed-quadrature truncated window matches full-grid subslice exactly.
        kwargs: dict[str, Any] = {
            "target": target,
            "center": [cx, cy],
            "q": q,
            "PA": 0.0,
            "n": n,
            "Re": r_eff,
            "Ie": sersic_unit_flux_ie(n, r_eff, q),
            "psf_convolve": False,
            "sampling_mode": "quad:5",
            "integrate_mode": "none",
            "softening": 1e-3,
        }
        full_model = ap_mod.models.SersicGalaxy(
            name="full", window=ap_mod.Window((0, grid.nx, 0, grid.ny), target), **kwargs
        )
        crop_model = ap_mod.models.SersicGalaxy(
            name="crop", window=ap_mod.Window(trunc_bounds, target), **kwargs
        )
        i0, i1, j0, j1 = trunc_bounds
        full_sub = np.asarray(full_model().data, dtype=np.float64)[j0:j1, i0:i1]
        np.testing.assert_allclose(
            np.asarray(crop_model().data, dtype=np.float64), full_sub, rtol=1e-12, atol=0.0
        )

        # (b) Adaptive renderer inside the truncated window matches exact 2D integral (< 1.0).
        res = _render_unlensed_component(
            ap_mod,
            target,
            grid,
            cx=cx,
            cy=cy,
            morph=_MorphParams(n=n, r_eff=r_eff, q=q, pa_deg=0.0),
            window_bounds=trunc_bounds,
        )
        assert res is not None and res[0] == trunc_bounds
        rendered_flux = float(res[1].sum())

    s = grid.pixel_scale
    analytic_flux, _ = dblquad(
        lambda y, x: _sersic_sb(x, y, cx=cx, cy=cy, n=n, r_eff=r_eff, q=q),
        (i0 - 0.5 + grid.origin_i) * s,
        (i1 - 0.5 + grid.origin_i) * s,
        (j0 - 0.5 + grid.origin_j) * s,
        (j1 - 0.5 + grid.origin_j) * s,
        epsabs=1e-8,
        epsrel=1e-6,
    )
    assert analytic_flux < 0.65 and rendered_flux < 1.0
    assert rendered_flux == pytest.approx(analytic_flux, rel=1e-2)

    # (c) High-n large-Re and huge-coordinate bounds clamp without overflow; off-grid returns None.
    assert _compute_unlensed_window(grid, 0.0, 0.0, 8.0, 20.0) == (0, grid.nx, 0, grid.ny)
    assert _compute_unlensed_window(grid, 1e308, 0.0, 1.0, 0.2) is None
    assert _compute_unlensed_window(grid, 0.0, -1e308, 1.0, 0.2) is None
    assert _compute_unlensed_window(grid, 50.0, 0.0, 1.0, 0.2) is None
    assert _render_one(grid, cx=50.0, cy=0.0, morph=_MorphParams(n=1.0, r_eff=0.2, q=0.8, pa_deg=0.0)) is None


def test_render_context_restores_threads_device_dtype_and_rejects_jax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_render_context forces CPU float64 single-thread, restores state, and rejects JAX."""
    orig_threads, orig_device, orig_dtype = torch.get_num_threads(), ap.config.DEVICE, ap.config.DTYPE
    try:
        torch.set_num_threads(2)
        test_threads = torch.get_num_threads()
        ap.config.DEVICE = "cuda:0"
        ap.config.DTYPE = torch.float32

        with _render_context() as (ap_mod, torch_mod):
            assert torch_mod.get_num_threads() == 1 and ap_mod.config.DEVICE == "cpu"
            assert ap_mod.config.DTYPE is torch_mod.float64 and not torch_mod.is_grad_enabled()
        assert (torch.get_num_threads(), ap.config.DEVICE, ap.config.DTYPE) == (
            test_threads,
            "cuda:0",
            torch.float32,
        )

        with pytest.raises(RuntimeError, match="boom"):
            with _render_context() as (ap_mod, torch_mod):
                assert torch_mod.get_num_threads() == 1 and ap_mod.config.DEVICE == "cpu"
                raise RuntimeError("boom")
        assert (torch.get_num_threads(), ap.config.DEVICE, ap.config.DTYPE) == (
            test_threads,
            "cuda:0",
            torch.float32,
        )

        # Stub import_astrophot without touching real ap.backend or importing jax.
        fake_ap = SimpleNamespace(backend=SimpleNamespace(backend="jax"))
        monkeypatch.setattr(render_mod, "import_astrophot", lambda: fake_ap)
        with pytest.raises(CompatibilityError, match="torch"):
            with _render_context():
                pass
    finally:
        torch.set_num_threads(orig_threads)
        ap.config.DEVICE = orig_device
        ap.config.DTYPE = orig_dtype


def test_static_light_plane_band_resolution_and_fail_loud_missing_band(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Resolve <survey>_<band> before <band> per node and fail loud before zero-flux bypass."""
    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    morph = _MorphParams(n=1.0, r_eff=0.25, q=0.8, pa_deg=20.0)
    job_a = _single_job(
        "gal_a", {"lsst_r": 100.0, "r": 999.0, "lsst_z": 0.0}, morph, cx=-0.3, cy=0.1, cls="sn_ia"
    )
    job_b = _single_job("gal_b", {"r": 50.0}, morph, cx=0.4, cy=-0.2, comp="bulge", cls="sn_ii")

    plane = StaticLightPlane(grid, [job_a, job_b], survey_name="lsst")
    assert float(plane.image("r").data.sum()) == pytest.approx(150.0, rel=1e-2)

    with pytest.raises(KeyError) as exc_info:
        plane.fourier("z")
    msg = str(exc_info.value)
    assert all(tok in msg for tok in ("gal_b", "sn_ii", "lsst", "z"))


def test_static_light_plane_zero_flux_skips_render_context(
    make_scene_grid: Callable[..., SceneGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-flux bands return cached read-only zero rfft2 without entering _render_context."""
    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    job = _single_job(
        "gal",
        {"lsst_u": 0.0, "lsst_r": 25.0},
        _MorphParams(n=1.0, r_eff=0.2, q=1.0, pa_deg=0.0),
        cls="host_cls",
    )
    plane = StaticLightPlane(grid, [job], survey_name="lsst")

    def _forbid_render_context() -> Any:
        raise AssertionError("_render_context must not run for a zero-flux band.")

    monkeypatch.setattr(render_mod, "_render_context", _forbid_render_context)
    fft_u = plane.fourier("u")
    assert fft_u.shape == (grid.ny, grid.nx // 2 + 1) and fft_u.dtype == np.complex128
    assert not fft_u.flags.writeable and not np.any(fft_u)
    assert plane.fourier("u") is fft_u


def test_static_light_plane_memory_bounded_achromatic_reuse(
    make_scene_grid: Callable[..., SceneGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Achromatic components render once across ugrizy while band-varying components stay lazy."""
    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    bands = ("u", "g", "r", "i", "z", "y")
    achrom_fluxes = {f"lsst_{b}": 10.0 * (idx + 1) for idx, b in enumerate(bands)}
    var_fluxes = {b: 5.0 * (idx + 1) for idx, b in enumerate(bands)}
    var_morph = {
        b: _MorphParams(n=0.8 + 0.1 * idx, r_eff=0.2, q=0.7, pa_deg=45.0) for idx, b in enumerate(bands)
    }

    job_split = _single_job(
        "multi", achrom_fluxes, _MorphParams(n=1.0, r_eff=0.25, q=0.8, pa_deg=15.0), cx=-0.2, comp="achrom"
    )
    job_var = _single_job("multi_var", var_fluxes, var_morph, cx=0.2, comp="varying")
    plane = StaticLightPlane(grid, [job_split, job_var], survey_name="lsst", survey_bands=bands)

    counts = {"achrom": 0, "varying": 0}
    orig_render = render_mod._render_unlensed_component

    def _counting_render(
        ap_mod: Any,
        target: Any,
        g: SceneGrid,
        *,
        cx: float,
        cy: float,
        morph: _MorphParams,
        window_bounds: tuple[int, int, int, int] | None = None,
    ) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
        counts["achrom" if cx < 0.0 else "varying"] += 1
        return orig_render(ap_mod, target, g, cx=cx, cy=cy, morph=morph, window_bounds=window_bounds)

    monkeypatch.setattr(render_mod, "_render_unlensed_component", _counting_render)
    first_r = plane.fourier("r")
    assert counts == {"achrom": 1, "varying": 1}
    assert plane.fourier("r") is first_r and counts == {"achrom": 1, "varying": 1}

    for b in bands:
        fft_b = plane.fourier(b)
        assert not fft_b.flags.writeable
        assert float(plane.image(b).data.sum()) == pytest.approx(
            achrom_fluxes[f"lsst_{b}"] + var_fluxes[b], rel=1e-2
        )
    assert counts == {"achrom": 1, "varying": len(bands)}


def test_static_light_plane_achromatic_request_order_and_survey_bands_validation(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Achromatic flux is invariant to band request order and rejects bare-string survey_bands."""
    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    morph = _MorphParams(n=1.0, r_eff=0.2, q=0.8, pa_deg=15.0)
    job = _single_job("gal", {"g": 1.0, "r": 2.0}, morph)

    with pytest.raises(ValueError, match="survey_bands"):
        StaticLightPlane(grid, [job], survey_name="lsst", survey_bands="gr")

    plane_g_first = StaticLightPlane(grid, [job], survey_name="lsst", survey_bands=("g",))
    assert float(plane_g_first.image("g").data.sum()) == pytest.approx(1.0, rel=1e-2)
    assert float(plane_g_first.image("r").data.sum()) == pytest.approx(2.0, rel=1e-2)

    plane_r_first = StaticLightPlane(grid, [job], survey_name="lsst", survey_bands=("g",))
    assert float(plane_r_first.image("r").data.sum()) == pytest.approx(2.0, rel=1e-2)
    np.testing.assert_allclose(
        plane_g_first.image("r").data, plane_r_first.image("r").data, rtol=1e-12, atol=1e-15
    )

    plane_empty = StaticLightPlane(grid, [job], survey_name="lsst", survey_bands=())
    assert float(plane_empty.image("g").data.sum()) == pytest.approx(1.0, rel=1e-2)
    assert float(plane_empty.image("r").data.sum()) == pytest.approx(2.0, rel=1e-2)

    job_zero_g = _single_job("gal_zg", {"g": 0.0, "r": 2.0}, morph)
    job_var_g = _single_job("gal_vg", {"g": 3.0, "r": 0.0}, {"g": morph, "r": morph}, cx=0.2, comp="var")
    plane_solo = StaticLightPlane(grid, [job_zero_g], survey_name="lsst", survey_bands=("g",))
    assert float(plane_solo.image("g").data.sum()) == 0.0
    assert float(plane_solo.image("r").data.sum()) == pytest.approx(2.0, rel=1e-2)

    plane_mixed = StaticLightPlane(grid, [job_zero_g, job_var_g], survey_name="lsst", survey_bands=("g",))
    assert float(plane_mixed.image("g").data.sum()) == pytest.approx(3.0, rel=1e-2)
    assert float(plane_mixed.image("r").data.sum()) == pytest.approx(2.0, rel=1e-2)


def test_static_light_plane_evicts_achromatic_fft_and_shares_zero_array(
    make_scene_grid: Callable[..., SceneGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed bands evict cached achromatic FFT after commit, preserve on error, and share zero FFT."""
    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    morph = _MorphParams(n=1.0, r_eff=0.2, q=0.8, pa_deg=0.0)
    job_a = _single_job("a", {"u": 0.0, "y": 0.0, "g": 10.0, "r": 20.0}, morph, cx=-0.2)
    job_v = _single_job(
        "v", {"u": 0.0, "y": 0.0, "g": 5.0, "r": 7.0}, {b: morph for b in "uygr"}, cx=0.2, comp="b"
    )
    plane = StaticLightPlane(grid, [job_a, job_v], survey_name="lsst", survey_bands=("g", "r"))

    fft_u, fft_y = plane.fourier("u"), plane.fourier("y")
    assert fft_u is fft_y and not fft_u.flags.writeable

    plane.fourier("g")
    assert "g" not in plane._achromatic_fourier and "r" in plane._achromatic_fourier

    orig_var = plane._render_band_varying

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("var boom")

    monkeypatch.setattr(plane, "_render_band_varying", _boom)
    with pytest.raises(RuntimeError, match="var boom"):
        plane.fourier("r")
    assert "r" in plane._achromatic_fourier

    monkeypatch.setattr(plane, "_render_band_varying", orig_var)
    assert float(plane.image("r").data.sum()) == pytest.approx(27.0, rel=1e-2)
    assert "r" not in plane._achromatic_fourier


def test_static_light_plane_fft_convolution_and_image_oracle(
    make_scene_grid: Callable[..., SceneGrid], make_seeing_obstable: Callable[..., Any]
) -> None:
    """Convolved Gaussian galaxy matches analytical peak, flux, and zero-shift centroid."""
    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    psf = Gaussian().bind(make_seeing_obstable(0.7, pixel_scale=grid.native_pixel_scale))

    flux, sigma_gal = 1000.0, 0.25
    r_eff = sigma_gal * math.sqrt(2.0 * sersic_b_n(0.5))
    # Place on an exact oversampled pixel center (pixel_scale = 0.1 arcsec) so argmax equals peak.
    cx, cy = 0.2, -0.3
    job = _single_job(
        "gauss_gal",
        {"r": flux},
        _MorphParams(n=0.5, r_eff=r_eff, q=1.0, pa_deg=0.0),
        cx=cx,
        cy=cy,
        comp="core",
    )
    plane = StaticLightPlane(grid, [job], survey_name="psf_test_survey")
    assert plane.grid is grid

    fft_r = plane.fourier("r")
    assert (
        fft_r.dtype == np.complex128
        and fft_r.shape == (grid.ny, grid.nx // 2 + 1)
        and not fft_r.flags.writeable
    )

    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=False)
    conv = np.fft.irfft2(fft_r * psf_fft, s=grid.shape)
    sigma_psf = math.sqrt(psf.effective_area(0) / (4.0 * math.pi)) * grid.native_pixel_scale
    expected_peak = flux * (grid.pixel_scale**2) / (2.0 * math.pi * (sigma_gal**2 + sigma_psf**2))
    assert float(conv.sum()) == pytest.approx(flux, rel=5e-3)
    assert float(conv.max()) == pytest.approx(expected_peak, rel=1e-2)

    ii, jj = np.meshgrid(np.arange(grid.nx, dtype=np.float64), np.arange(grid.ny, dtype=np.float64))
    i_exp, j_exp = grid.plane_to_pixel(cx, cy)
    assert abs(float(np.sum(conv * ii) / conv.sum()) - float(i_exp)) < 1e-4
    assert abs(float(np.sum(conv * jj) / conv.sum()) - float(j_exp)) < 1e-4

    img = plane.image("r")
    assert isinstance(img, ImagePlane) and img.variance is None and img.rotation == 0.0
    assert (img.ra0, img.dec0, img.pixel_scale, img.origin_i, img.origin_j) == (
        grid.ra0,
        grid.dec0,
        grid.pixel_scale,
        grid.origin_i,
        grid.origin_j,
    )
    np.testing.assert_allclose(img.data, np.fft.irfft2(fft_r, s=grid.shape), rtol=0.0, atol=0.0)
