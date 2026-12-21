"""Internal AstroPhot 1.0.0 unlensed rendering engine and runtime context."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..exceptions import CompatibilityError
from ._optional import import_astrophot, import_torch
from ._sersic import sersic_truncation_radius, sersic_unit_flux_ie
from .grid import SceneGrid

_AP_SAMPLING_MODE: str = "simpsons"
_AP_INTEGRATE_MODE: str = "bright"
_AP_INTEGRATE_MAX_DEPTH: int = 3
_AP_INTEGRATE_FRACTION: float = 0.05
_AP_INTEGRATE_GRIDDING: int = 5
_AP_INTEGRATE_QUAD_ORDER: int = 3
_AP_SOFTENING_ARCSEC: float = 1e-3


@dataclass(frozen=True)
class _MorphParams:
    """Single-band or band-independent elliptical Sersic morphology parameters."""

    n: float
    r_eff: float
    q: float
    pa_deg: float


@dataclass(frozen=True)
class _ComponentJob:
    """Prepared rendering specification for one Sersic component of a galaxy."""

    name: str
    fluxes: Mapping[str, float]
    morph: _MorphParams | Mapping[str, _MorphParams]
    achromatic: bool


@dataclass(frozen=True)
class _GalaxyJob:
    """Prepared rendering specification for one unlensed galaxy system."""

    node_label: str
    class_label: str
    role: str
    cx: float
    cy: float
    components: tuple[_ComponentJob, ...]


@contextmanager
def _render_context() -> Iterator[tuple[Any, Any]]:
    """Force single-threaded CPU float64 Torch rendering and restore prior AstroPhot/Torch state."""
    ap = import_astrophot()
    torch = import_torch()
    backend = ap.backend.backend
    if backend != "torch":
        raise CompatibilityError(
            f"StaticLight requires CASKADE_BACKEND='torch' (AstroPhot backend == 'torch'), got {backend!r}."
        )
    prev_threads = torch.get_num_threads()
    prev_device = ap.config.DEVICE
    prev_dtype = ap.config.DTYPE
    try:
        torch.set_num_threads(1)
        ap.config.DEVICE = "cpu"
        ap.config.DTYPE = torch.float64
        with torch.no_grad():
            yield ap, torch
    finally:
        torch.set_num_threads(prev_threads)
        ap.config.DEVICE = prev_device
        ap.config.DTYPE = prev_dtype


def _make_target_image(ap: Any, grid: SceneGrid) -> Any:
    """Construct a zero-filled AstroPhot TargetImage matching ``grid``'s 0-based WCS."""
    s = grid.pixel_scale
    cd = np.array([[s, 0.0], [0.0, s]], dtype=np.float64)
    return ap.TargetImage(
        data=np.zeros(grid.shape, dtype=np.float64),
        CD=cd,
        crpix=(-grid.origin_i, -grid.origin_j),
    )


def _compute_unlensed_window(
    grid: SceneGrid,
    cx: float,
    cy: float,
    n: float,
    r_eff: float,
) -> tuple[int, int, int, int] | None:
    """Return clamped half-open ``(i0, i1, j0, j1)`` bounds covering the Sersic truncation box."""
    r_trunc = sersic_truncation_radius(n, r_eff)
    s = grid.pixel_scale
    nx_f = float(grid.nx)
    ny_f = float(grid.ny)
    # Pixel index i spans [i - 0.5, i + 0.5]; clamp floats before int() to avoid overflow.
    i_lo = min(max((cx - r_trunc) / s - grid.origin_i + 0.5, 0.0), nx_f)
    i_hi = min(max((cx + r_trunc) / s - grid.origin_i + 0.5, 0.0), nx_f)
    j_lo = min(max((cy - r_trunc) / s - grid.origin_j + 0.5, 0.0), ny_f)
    j_hi = min(max((cy + r_trunc) / s - grid.origin_j + 0.5, 0.0), ny_f)
    i0, i1 = int(math.floor(i_lo)), int(math.ceil(i_hi))
    j0, j1 = int(math.floor(j_lo)), int(math.ceil(j_hi))
    if i1 <= i0 or j1 <= j0:
        return None
    return (i0, i1, j0, j1)


def _render_unlensed_component(
    ap: Any,
    target: Any,
    grid: SceneGrid,
    *,
    cx: float,
    cy: float,
    morph: _MorphParams,
    window_bounds: tuple[int, int, int, int] | None = None,
) -> tuple[tuple[int, int, int, int], NDArray[np.float64]] | None:
    """Render one unit-flux unlensed Sersic component without post-render renormalization."""
    bounds = (
        _compute_unlensed_window(grid, cx, cy, morph.n, morph.r_eff)
        if window_bounds is None
        else window_bounds
    )
    if bounds is None or bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
        return None
    pa_ap = (-math.radians(morph.pa_deg)) % math.pi
    ie = sersic_unit_flux_ie(morph.n, morph.r_eff, morph.q)
    model = ap.models.SersicGalaxy(
        name="comp",
        target=target,
        window=ap.Window(bounds, target),
        center=[cx, cy],
        q=morph.q,
        PA=pa_ap,
        n=morph.n,
        Re=morph.r_eff,
        Ie=ie,
        psf_convolve=False,
        sampling_mode=_AP_SAMPLING_MODE,
        integrate_mode=_AP_INTEGRATE_MODE,
        integrate_max_depth=_AP_INTEGRATE_MAX_DEPTH,
        integrate_fraction=_AP_INTEGRATE_FRACTION,
        integrate_gridding=_AP_INTEGRATE_GRIDDING,
        integrate_quad_order=_AP_INTEGRATE_QUAD_ORDER,
        softening=_AP_SOFTENING_ARCSEC,
    )
    return bounds, np.asarray(model().data, dtype=np.float64)
