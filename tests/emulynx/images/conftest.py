"""Shared pytest fixtures for image-domain unit and oracle tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx.images import SceneGrid


def eval_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless unit-variance Gaussian radial profile ``exp(-0.5 * u^2)``."""
    return np.asarray(np.exp(-0.5 * u * u), dtype=np.float64)


def _make_seeing_obstable(seeing: float, *, pixel_scale: float = 0.2) -> ObsTable:
    """Build a single-visit ObsTable with the requested seeing and pixel scale."""
    table = pd.DataFrame(
        {"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [seeing]}
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="psf_test_survey")


def _make_scene_grid(
    ny: int, nx: int, *, oversampling: int = 2, native_pixel_scale: float = 0.2
) -> SceneGrid:
    """Build a centered even-sized SceneGrid for FFT PSF tests."""
    return SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_pixel_scale,
        oversampling=oversampling,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=0,
    )


def _assert_zero_shift_fft(
    psf_fft: np.ndarray,
    grid: SceneGrid,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """Assert read-only complex128 unit-DC zero-shift FFT across impulse positions."""
    assert psf_fft.dtype == np.complex128
    assert psf_fft.shape == (grid.ny, grid.nx // 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert float(np.max(np.abs(psf_fft.imag))) < 1e-12
    for j0, i0 in impulses:
        delta = np.zeros(grid.shape, dtype=np.float64)
        delta[j0, i0] = 1.0
        conv = np.fft.irfft2(np.fft.rfft2(delta) * psf_fft, s=grid.shape)
        assert np.unravel_index(int(np.argmax(conv)), conv.shape) == (j0, i0)
        assert float(conv.sum()) == pytest.approx(1.0, abs=1e-12)
        dj = (np.arange(grid.ny, dtype=np.float64) - j0 + grid.ny // 2) % grid.ny - grid.ny // 2
        di = (np.arange(grid.nx, dtype=np.float64) - i0 + grid.nx // 2) % grid.nx - grid.nx // 2
        assert abs(float(np.sum(conv * dj[:, None]))) < 1e-12
        assert abs(float(np.sum(conv * di[None, :]))) < 1e-12


@pytest.fixture
def make_seeing_obstable() -> Callable[..., ObsTable]:
    """Return a helper building a single-visit seeing-backed ``ObsTable``."""
    return _make_seeing_obstable


@pytest.fixture
def make_scene_grid() -> Callable[..., SceneGrid]:
    """Return a helper building a centered even-sized ``SceneGrid`` for FFT PSF tests."""
    return _make_scene_grid


@pytest.fixture
def assert_zero_shift_fft() -> Callable[..., None]:
    """Return an assertion helper checking unit-DC zero-shift FFT behavior."""
    return _assert_zero_shift_fft
