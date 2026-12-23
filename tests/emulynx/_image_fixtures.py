"""Shared duck-typed image plane and workspace IO helpers imported across image and survey tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from emulynx.images import SceneGrid
from emulynx.stages import Stage
from emulynx.workspace import Workspace

__all__ = ["FakeStaticLightPlane", "make_gaussian_galaxy", "read_product", "write_product"]


class FakeStaticLightPlane:
    """Minimal duck-typed StaticLightPlane returning fixed oversampled FFTs without [images] deps."""

    def __init__(self, grid: SceneGrid, image_by_band: dict[str, np.ndarray]) -> None:
        self.grid = grid
        self._fft_by_band = {band: np.fft.rfft2(arr) for band, arr in image_by_band.items()}

    def fourier(self, band: str) -> np.ndarray:
        """Return precomputed rfft2 array for ``band``."""
        return self._fft_by_band[band]


def write_product(work: Workspace, stage_idx: int, name: str, value: Any) -> None:
    """Write a single workspace product inside a minimal write-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset(), writes=frozenset({name}), nested_specs={}):
        work[name] = value


def read_product(work: Workspace, name: str, *, stage_idx: int = 5) -> Any:
    """Read a single workspace product inside a minimal read-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset({name}), writes=frozenset(), nested_specs={}):
        return work[name]


def make_gaussian_galaxy(
    grid: SceneGrid,
    *,
    sigma: float = 1.0,
    peak: float = 1e5,
    center: tuple[float, float] = (0.0, 0.0),
) -> FakeStaticLightPlane:
    """Build a smooth 2D Gaussian ``FakeStaticLightPlane`` in oversampled units."""
    xx, yy = np.meshgrid(
        (grid.origin_i + np.arange(grid.nx, dtype=np.float64)) * grid.pixel_scale - center[0],
        (grid.origin_j + np.arange(grid.ny, dtype=np.float64)) * grid.pixel_scale - center[1],
        indexing="xy",
    )
    amp = peak / float(grid.oversampling * grid.oversampling)
    return FakeStaticLightPlane(grid, {"r": amp * np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))})
