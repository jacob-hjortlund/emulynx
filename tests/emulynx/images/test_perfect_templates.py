"""Unit and decimation tests for template containers and native PSF helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from emulynx.images import Gaussian, ImagePlane, Moffat, SceneGrid, Template, TemplatePSF
from emulynx.images import templates as templates_mod
from emulynx.images.grid import PSF_SUPPORT_SIGMA_MULTIPLIER
from emulynx.images.templates import (
    _center_pad_kernel,
    _convolve_static_light_native,
    _native_grid_layout,
    _psf_native_half_width,
    _render_native_psf_stamp,
)


def _make_unit_kernel(size: int = 5) -> np.ndarray:
    """Return a mutable unit-sum odd square kernel peaked at its center."""
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    k = np.exp(-0.5 * (x * x + y * y) / 1.2)
    return np.asarray(k / k.sum(), dtype=np.float64)


def _make_plane(
    *,
    pixel_scale: float = 0.2,
    rotation: float = 0.0,
    with_variance: bool = True,
    ny: int = 9,
    nx: int = 9,
) -> ImagePlane:
    """Return a small north-up or rotated ImagePlane for Template validation tests."""
    data = np.zeros((ny, nx), dtype=np.float64)
    variance = np.ones((ny, nx), dtype=np.float64) if with_variance else None
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=180.0,
        dec0=0.0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
    )


def test_template_psf_and_template_validation_and_immutability() -> None:
    """Validate TemplatePSF read-only copy isolation and Template scientific invariants."""
    raw = _make_unit_kernel(5)
    raw_copy = raw.copy()
    tpsf = TemplatePSF(kernel=raw, pixel_scale=0.2)
    assert tpsf.kernel.dtype == np.float64
    assert not tpsf.kernel.flags.writeable
    raw[2, 2] += 10.0
    np.testing.assert_array_equal(tpsf.kernel, raw_copy)
    assert tpsf.half_width == 2
    assert tpsf.effective_area == pytest.approx(1.0 / float(np.sum(tpsf.kernel**2)), rel=1e-14)

    bad_kernels: list[tuple[object, float]] = [
        (np.ones(5, dtype=np.float64) / 5.0, 0.2),
        (np.ones((5, 3), dtype=np.float64) / 15.0, 0.2),
        (np.ones((4, 4), dtype=np.float64) / 16.0, 0.2),
        (np.array([[0.5, 0.5, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 0.0]]), 0.2),
        (np.array([[0.5, 0.5, 0.0], [0.0, np.inf, 0.0], [0.0, 0.0, 0.0]]), 0.2),
        (0.5 * _make_unit_kernel(3), 0.2),
        (np.array([[False, True, False], [False, False, False], [False, False, False]]), 0.2),
        (_make_unit_kernel(3), 0.0),
        (_make_unit_kernel(3), -0.2),
        (_make_unit_kernel(3), np.nan),
        (_make_unit_kernel(3), True),  # type: ignore[arg-type]
    ]
    for bad_k, bad_scale in bad_kernels:
        with pytest.raises((TypeError, ValueError)):
            TemplatePSF(kernel=bad_k, pixel_scale=bad_scale)  # type: ignore[arg-type]

    plane = _make_plane(pixel_scale=0.2, rotation=0.0, with_variance=True)
    tmpl = Template(
        image=plane,
        psf=tpsf,
        mean_variance=0.0,
        err_tmpl=(0.01, -0.02),
        obs_indices=(3, 7),
        weights=(0.25, 0.75),
    )
    assert tmpl.astrometric_error is None
    assert tmpl.cell_size_px is None
    assert tmpl.obs_indices == (3, 7)
    assert tmpl.weights == (0.25, 0.75)

    tmpl_meta = Template(
        image=plane,
        psf=tpsf,
        mean_variance=1.5,
        err_tmpl=(0.0, 0.0),
        obs_indices=(0,),
        weights=(1.0,),
        astrometric_error=0.01,
        cell_size_px=4000,
    )
    assert tmpl_meta.astrometric_error == 0.01
    assert tmpl_meta.cell_size_px == 4000

    bad_template_kwargs: list[dict[str, object]] = [
        {"image": _make_plane(rotation=15.0)},
        {"image": _make_plane(with_variance=False)},
        {"image": _make_plane(pixel_scale=0.1)},
        {"mean_variance": -1e-6},
        {"mean_variance": np.nan},
        {"mean_variance": np.inf},
        {"mean_variance": True},
        {"err_tmpl": (0.0,)},
        {"err_tmpl": (0.0, np.nan)},
        {"err_tmpl": (np.inf, 0.0)},
        {"err_tmpl": (True, 0.0)},
        {"err_tmpl": "ab"},
        {"obs_indices": (), "weights": ()},
        {"obs_indices": (-1,), "weights": (1.0,)},
        {"obs_indices": (True,), "weights": (1.0,)},
        {"obs_indices": (0, 1), "weights": (1.0,)},
        {"obs_indices": (0, 1), "weights": (0.5, 0.6)},
        {"obs_indices": (0, 1), "weights": (0.0, 1.0)},
        {"obs_indices": (0, 1), "weights": (-0.2, 1.2)},
        {"obs_indices": (0,), "weights": (np.nan,)},
        {"astrometric_error": -0.01},
        {"astrometric_error": np.nan},
        {"astrometric_error": False},
        {"cell_size_px": 0},
        {"cell_size_px": -10},
        {"cell_size_px": 4000.0},
        {"cell_size_px": True},
    ]
    for overrides in bad_template_kwargs:
        kwargs: dict[str, object] = {
            "image": plane,
            "psf": tpsf,
            "mean_variance": 0.5,
            "err_tmpl": (0.0, 0.0),
            "obs_indices": (0,),
            "weights": (1.0,),
        }
        kwargs.update(overrides)
        with pytest.raises((TypeError, ValueError)):
            Template(**kwargs)  # type: ignore[arg-type]


def test_center_pad_kernel_preserves_center_and_sum() -> None:
    """Padding embeds a smaller kernel centered on the new peak without renormalizing or flipping."""
    kernel = _make_unit_kernel(7)
    kernel[3, 3] += 0.1
    kernel[2, 5] += 0.05
    kernel /= kernel.sum()

    padded = _center_pad_kernel(kernel, target_half=6)
    assert padded.shape == (13, 13)
    assert np.unravel_index(int(np.argmax(padded)), padded.shape) == (6, 6)
    assert float(padded.sum()) == pytest.approx(1.0, rel=1e-15, abs=1e-15)
    np.testing.assert_array_equal(padded[3:10, 3:10], kernel)
    assert float(padded[:3, :].sum() + padded[10:, :].sum() + padded[:, :3].sum() + padded[:, 10:].sum()) == (
        0.0
    )

    assert _center_pad_kernel(kernel, target_half=3) is kernel
    with pytest.raises(ValueError, match="shrink"):
        _center_pad_kernel(kernel, target_half=2)


def test_render_native_psf_stamp_and_half_width(make_seeing_obstable) -> None:
    """Native PSF stamp uses canonical support width, unit sum, and honors center_offset."""
    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    psf = Gaussian().bind(obs)
    expected_half = max(
        1, math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * math.sqrt(psf.effective_area(0) / (4.0 * math.pi))) + 1
    )
    half = _psf_native_half_width(psf, 0)
    assert half == expected_half

    stamp = _render_native_psf_stamp(psf, 0, 0.2, center_offset=(0.06, -0.04))
    assert stamp.shape == (2 * half + 1, 2 * half + 1)
    assert float(stamp.sum()) == pytest.approx(1.0, abs=1e-14)
    coords = (np.arange(2 * half + 1, dtype=np.float64) - half) * 0.2
    assert float(np.sum(stamp * coords[None, :])) == pytest.approx(0.06, abs=1e-4)
    assert float(np.sum(stamp * coords[:, None])) == pytest.approx(-0.04, abs=1e-4)


@pytest.mark.parametrize(
    ("origin_i", "origin_j"),
    [(-32, -32), (-31, -29)],
    ids=["even_origin", "odd_origin"],
)
@pytest.mark.parametrize(
    ("profile", "flux_tol"),
    [(Gaussian(), 1e-5), (Moffat(beta=2.5), 1e-3)],
    ids=["gaussian", "moffat_2p5"],
)
@pytest.mark.parametrize("phase", [(0, 0), (1, 0), (0, 1), (1, 1)], ids=["00", "10", "01", "11"])
def test_native_decimation_all_four_phases_and_odd_origin(
    make_seeing_obstable,
    origin_i: int,
    origin_j: int,
    profile: object,
    flux_tol: float,
    phase: tuple[int, int],
) -> None:
    """Decimation aligns tangent (0, 0) to integer native pixel and preserves flux and centroid."""
    native_scale = 0.2
    obs = make_seeing_obstable(0.8, pixel_scale=native_scale)
    psf = profile.bind(obs)  # type: ignore[attr-defined]
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_scale,
        oversampling=2,
        nx=64,
        ny=64,
        origin_i=origin_i,
        origin_j=origin_j,
        pad_native_px=0,
    )
    layout = _native_grid_layout(grid)
    ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = layout

    native_plane = ImagePlane(
        data=np.zeros((ny_nat, nx_nat), dtype=np.float64),
        variance=None,
        ra0=grid.ra0,
        dec0=grid.dec0,
        rotation=0.0,
        pixel_scale=native_scale,
        origin_i=origin_i_nat,
        origin_j=origin_j_nat,
    )
    i0_nat, j0_nat = native_plane.plane_to_pixel(0.0, 0.0)
    assert float(i0_nat) == -origin_i_nat
    assert float(j0_nat) == -origin_j_nat
    assert float(i0_nat).is_integer()
    assert float(j0_nat).is_integer()

    di, dj = phase
    imp_i = -origin_i + di
    imp_j = -origin_j + dj
    x_true, y_true = grid.pixel_to_plane(float(imp_i), float(imp_j))

    delta = np.zeros(grid.shape, dtype=np.float64)
    delta[imp_j, imp_i] = 1.0
    static_fft = np.fft.rfft2(delta)
    native_img = _convolve_static_light_native(static_fft, psf, 0, grid, layout)

    assert native_img.shape == (ny_nat, nx_nat)
    total_flux = float(native_img.sum())
    assert abs(total_flux - 1.0) < flux_tol

    ii, jj = np.meshgrid(
        np.arange(nx_nat, dtype=np.float64),
        np.arange(ny_nat, dtype=np.float64),
    )
    i_cent = float(np.sum(native_img * ii) / total_flux)
    j_cent = float(np.sum(native_img * jj) / total_flux)
    x_cent, y_cent = native_plane.pixel_to_plane(i_cent, j_cent)
    assert abs(float(x_cent) - float(x_true)) / native_scale < 1e-3
    assert abs(float(y_cent) - float(y_true)) / native_scale < 1e-3


def test_convolve_static_light_native_short_circuits_empty(
    make_seeing_obstable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """None or all-zero static_fft returns exact zeros without invoking psf_to_fourier or irfft2."""
    obs = make_seeing_obstable(0.8, pixel_scale=0.2)
    psf = Gaussian().bind(obs)
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=16,
        ny=16,
        origin_i=-7,
        origin_j=-9,
        pad_native_px=0,
    )
    layout = _native_grid_layout(grid)
    ny_nat, nx_nat = layout[0], layout[1]

    def _fail(*args: object, **kwargs: object) -> object:
        raise AssertionError("FFT/PSF helper should not be called for empty static_fft.")

    monkeypatch.setattr(templates_mod, "psf_to_fourier", _fail)
    monkeypatch.setattr(np.fft, "irfft2", _fail)

    for static_fft in (None, np.zeros((grid.ny, grid.nx // 2 + 1), dtype=np.complex128)):
        out = _convolve_static_light_native(static_fft, psf, 0, grid, layout)
        assert out.shape == (ny_nat, nx_nat)
        assert out.dtype == np.float64
        np.testing.assert_array_equal(out, np.zeros((ny_nat, nx_nat), dtype=np.float64))
