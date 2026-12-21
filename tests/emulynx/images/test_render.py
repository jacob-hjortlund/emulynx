"""Unit and numerical oracle tests for AstroPhot 1.0.0 unlensed rendering."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.integrate import dblquad

from emulynx.exceptions import CompatibilityError
from emulynx.images import SceneGrid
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


@pytest.mark.parametrize("n", [0.36, 0.5, 1.0, 2.0, 4.0, 8.0])
def test_sersic_b_n_exact_parity_with_astrophot(n: float) -> None:
    """Pure-NumPy sersic_b_n matches AstroPhot 1.0.0 sersic_n_to_b to float64 precision."""
    expected = float(ap.models.func.sersic_n_to_b(n))
    assert sersic_b_n(n) == pytest.approx(expected, rel=1e-15, abs=0.0)


@pytest.mark.parametrize(
    ("n", "r_eff", "q"),
    [
        (0.5, 0.2, 1.0),
        (1.0, 0.3, 0.6),
        (2.0, 0.25, 0.5),
        (4.0, 0.05, 0.8),
        (4.0, 0.4, 0.4),
    ],
)
def test_unlensed_render_pixel_center_and_flux_conservation(
    make_scene_grid: Callable[..., SceneGrid],
    n: float,
    r_eff: float,
    q: float,
) -> None:
    """Unlensed full-grid and windowed renders preserve pixel center and analytical flux."""
    from emulynx.images._render import (
        _make_target_image,
        _MorphParams,
        _render_context,
        _render_unlensed_component,
    )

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

    assert win_res is not None
    assert full_res is not None
    (i0, i1, j0, j1), win_img = win_res
    (fi0, fi1, fj0, fj1), full_img = full_res
    assert (fi0, fi1, fj0, fj1) == full_bounds
    assert win_img.shape == (j1 - j0, i1 - i0)
    assert full_img.shape == grid.shape
    assert win_img.dtype == np.float64

    i_exp_arr, j_exp_arr = grid.plane_to_pixel(cx, cy)
    i_exp, j_exp = float(i_exp_arr), float(j_exp_arr)
    for (bi0, _bi1, bj0, _bj1), img in ((win_res[0], win_img), (full_res[0], full_img)):
        peak_j, peak_i = np.unravel_index(int(np.argmax(img)), img.shape)
        assert abs((bi0 + peak_i) - i_exp) < 0.6
        assert abs((bj0 + peak_j) - j_exp) < 0.6

    # Check centroid (< 1e-3 oversampled px) and enclosed flux on symmetric compact case.
    if q == 1.0:
        for (bi0, bi1, bj0, bj1), img in ((win_res[0], win_img), (full_res[0], full_img)):
            ii, jj = np.meshgrid(np.arange(bi0, bi1, dtype=np.float64), np.arange(bj0, bj1, dtype=np.float64))
            flux_sum = float(img.sum())
            assert abs(float(np.sum(img * ii) / flux_sum) - i_exp) < 1e-3
            assert abs(float(np.sum(img * jj) / flux_sum) - j_exp) < 1e-3
        half_w = min(
            abs(grid.pixel_scale * (i0 + grid.origin_i - 0.5) - cx),
            abs(grid.pixel_scale * (i1 + grid.origin_i - 0.5) - cx),
        )
        half_h = min(
            abs(grid.pixel_scale * (j0 + grid.origin_j - 0.5) - cy),
            abs(grid.pixel_scale * (j1 + grid.origin_j - 0.5) - cy),
        )
        r_in = min(half_w, half_h)
        r_trunc = sersic_truncation_radius(n, r_eff)
        assert r_in >= 0.99 * r_trunc
        assert float(win_img.sum()) == pytest.approx(1.0, rel=1e-2)
    else:
        assert float(win_img.sum()) <= 1.005
        assert float(win_img.sum()) == pytest.approx(float(full_img.sum()), rel=1e-2)
        assert float(full_img.sum()) == pytest.approx(1.0, rel=1e-2)


@pytest.mark.parametrize("pa_deg", [0.0, 30.0, 45.0, 90.0, 135.0])
def test_unlensed_render_pa_moment_oracle(
    make_scene_grid: Callable[..., SceneGrid],
    pa_deg: float,
) -> None:
    """Second-moment PA matches input degrees East of North across all quadrants."""
    from emulynx.images._render import (
        _make_target_image,
        _MorphParams,
        _render_context,
        _render_unlensed_component,
    )

    grid = make_scene_grid(128, 128, oversampling=2, native_pixel_scale=0.2)
    morph = _MorphParams(n=1.0, r_eff=0.6, q=0.3, pa_deg=pa_deg)
    with _render_context() as (ap_mod, _):
        target = _make_target_image(ap_mod, grid)
        rendered = _render_unlensed_component(ap_mod, target, grid, cx=0.0, cy=0.0, morph=morph)

    assert rendered is not None
    (i0, i1, j0, j1), img = rendered
    ii, jj = np.meshgrid(np.arange(i0, i1, dtype=np.float64), np.arange(j0, j1, dtype=np.float64))
    xx, yy = grid.pixel_to_plane(ii, jj)
    total = float(img.sum())
    x_bar = float(np.sum(img * xx) / total)
    y_bar = float(np.sum(img * yy) / total)
    dx = xx - x_bar
    dy = yy - y_bar
    m_xx = float(np.sum(img * dx * dx) / total)
    m_yy = float(np.sum(img * dy * dy) / total)
    m_xy = float(np.sum(img * dx * dy) / total)
    pa_meas = (0.5 * math.degrees(math.atan2(2.0 * m_xy, m_yy - m_xx))) % 180.0
    assert _angular_diff_deg_mod180(pa_meas, pa_deg) < 0.5


def test_truncated_window_preserves_flux_without_renormalization_bias(
    make_scene_grid: Callable[..., SceneGrid],
) -> None:
    """Truncated windows match full subslices and 2D integrals without upward bias."""
    from emulynx.images._render import (
        _compute_unlensed_window,
        _make_target_image,
        _MorphParams,
        _render_context,
        _render_unlensed_component,
    )

    grid = make_scene_grid(64, 64, oversampling=2, native_pixel_scale=0.2)
    cx, cy = 0.05, -0.03
    n, r_eff, q = 1.0, 0.5, 0.7
    ie = sersic_unit_flux_ie(n, r_eff, q)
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
            "Ie": ie,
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
        crop_arr = np.asarray(crop_model().data, dtype=np.float64)
        np.testing.assert_allclose(crop_arr, full_sub, rtol=1e-12, atol=0.0)

        # (b) Adaptive renderer inside the truncated window matches exact 2D integral (< 1.0).
        morph = _MorphParams(n=n, r_eff=r_eff, q=q, pa_deg=0.0)
        res = _render_unlensed_component(
            ap_mod, target, grid, cx=cx, cy=cy, morph=morph, window_bounds=trunc_bounds
        )
        assert res is not None
        assert res[0] == trunc_bounds
        rendered_flux = float(res[1].sum())

    s = grid.pixel_scale
    x_lo = (i0 - 0.5 + grid.origin_i) * s
    x_hi = (i1 - 0.5 + grid.origin_i) * s
    y_lo = (j0 - 0.5 + grid.origin_j) * s
    y_hi = (j1 - 0.5 + grid.origin_j) * s
    analytic_flux, _ = dblquad(
        lambda y, x: _sersic_sb(x, y, cx=cx, cy=cy, n=n, r_eff=r_eff, q=q),
        x_lo,
        x_hi,
        y_lo,
        y_hi,
        epsabs=1e-8,
        epsrel=1e-6,
    )
    assert analytic_flux < 0.65
    assert rendered_flux < 1.0
    assert rendered_flux == pytest.approx(analytic_flux, rel=1e-2)

    # (c) High-n large-Re window clamps without overflow; off-grid galaxy returns None.
    assert _compute_unlensed_window(grid, 0.0, 0.0, 8.0, 20.0) == (0, grid.nx, 0, grid.ny)
    assert _compute_unlensed_window(grid, 50.0, 0.0, 1.0, 0.2) is None
    with _render_context() as (ap_mod, _):
        target = _make_target_image(ap_mod, grid)
        off_res = _render_unlensed_component(
            ap_mod, target, grid, cx=50.0, cy=0.0, morph=_MorphParams(n=1.0, r_eff=0.2, q=0.8, pa_deg=0.0)
        )
    assert off_res is None


def test_render_context_restores_threads_device_dtype_and_rejects_jax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_render_context forces CPU float64 single-thread, restores state, and rejects JAX."""
    from emulynx.images._render import _render_context

    orig_threads = torch.get_num_threads()
    orig_device = ap.config.DEVICE
    orig_dtype = ap.config.DTYPE
    try:
        torch.set_num_threads(2)
        test_threads = torch.get_num_threads()
        ap.config.DEVICE = "cuda:0"
        ap.config.DTYPE = torch.float32

        with _render_context() as (ap_mod, torch_mod):
            assert torch_mod.get_num_threads() == 1
            assert ap_mod.config.DEVICE == "cpu"
            assert ap_mod.config.DTYPE is torch_mod.float64
            assert not torch_mod.is_grad_enabled()

        assert torch.get_num_threads() == test_threads
        assert ap.config.DEVICE == "cuda:0"
        assert ap.config.DTYPE is torch.float32

        with pytest.raises(RuntimeError, match="boom"):
            with _render_context() as (ap_mod, torch_mod):
                assert torch_mod.get_num_threads() == 1
                assert ap_mod.config.DEVICE == "cpu"
                assert ap_mod.config.DTYPE is torch_mod.float64
                raise RuntimeError("boom")

        assert torch.get_num_threads() == test_threads
        assert ap.config.DEVICE == "cuda:0"
        assert ap.config.DTYPE is torch.float32

        monkeypatch.setattr(ap.backend, "backend", "jax")
        with pytest.raises(CompatibilityError, match="torch"):
            with _render_context():
                pass
    finally:
        torch.set_num_threads(orig_threads)
        ap.config.DEVICE = orig_device
        ap.config.DTYPE = orig_dtype
