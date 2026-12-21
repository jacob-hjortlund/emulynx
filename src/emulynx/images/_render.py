"""Internal AstroPhot 1.0.0 unlensed and strong-lensed rendering engine and runtime context."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammainc, roots_legendre

from .._validation import normalize_str_tuple
from ..exceptions import CompatibilityError
from ._lens_prep import _PreparedLens, extract_lens_centers
from ._optional import import_astrophot, import_torch
from ._sersic import sersic_b_n, sersic_truncation_radius, sersic_unit_flux_ie
from .grid import ImagePlane, SceneGrid

_LENS_CENTER_AVOIDANCE_EPS_ARCSEC: float = 1e-6

_AP_INTEGRATE_FRACTION: float = 0.05
# Floor integrate_fraction so >=16 pixels reach depth-2 5x5 refinement (n_px * f^2 >= 16).
_AP_MIN_DEPTH2_REFINED_PX: float = 16.0
_THIN_MINOR_AXIS_PX: float = 0.5
_RIDGE_HALF_WIDTH_PX: float = 1.5
_POLAR_GL_ORDER: int = 16
_AP_SERSIC_KWARGS: dict[str, Any] = {
    "psf_convolve": False,
    "sampling_mode": "simpsons",
    "integrate_mode": "bright",
    "integrate_max_depth": 3,
    "integrate_gridding": 5,
    "integrate_quad_order": 3,
    "softening": 1e-3,
}
_gl_x, _gl_w = roots_legendre(_POLAR_GL_ORDER)
_POLAR_GL_T: NDArray[np.float64] = np.asarray(0.5 * (_gl_x + 1.0), dtype=np.float64)
_POLAR_GL_W: NDArray[np.float64] = np.asarray(0.5 * _gl_w, dtype=np.float64)
del _gl_x, _gl_w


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


@dataclass(frozen=True)
class _LensedPayload:
    """Prepared strong-lens ray-tracing payload for one lensed galaxy system."""

    prepared_lens: _PreparedLens
    param_values: tuple[float, ...]
    lens_x: float
    lens_y: float
    src_rel_lens_x: float
    src_rel_lens_y: float


@dataclass(frozen=True)
class _GalaxyJob:
    """Prepared rendering specification for one unlensed or strong-lensed galaxy system."""

    node_label: str
    class_label: str
    cx: float
    cy: float
    components: tuple[_ComponentJob, ...]
    lens_payload: _LensedPayload | None = None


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
    prev_threads, prev_device, prev_dtype = torch.get_num_threads(), ap.config.DEVICE, ap.config.DTYPE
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
    return ap.TargetImage(
        data=np.zeros(grid.shape, dtype=np.float64),
        CD=np.array([[s, 0.0], [0.0, s]], dtype=np.float64),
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
    nx_f, ny_f = float(grid.nx), float(grid.ny)
    # Pixel index i spans [i - 0.5, i + 0.5]; clamp floats before floor/ceil to avoid overflow.
    i_lo = min(max((cx - r_trunc) / s - grid.origin_i + 0.5, 0.0), nx_f)
    i_hi = min(max((cx + r_trunc) / s - grid.origin_i + 0.5, 0.0), nx_f)
    j_lo = min(max((cy - r_trunc) / s - grid.origin_j + 0.5, 0.0), ny_f)
    j_hi = min(max((cy + r_trunc) / s - grid.origin_j + 0.5, 0.0), ny_f)
    i0, i1 = math.floor(i_lo), math.ceil(i_hi)
    j0, j1 = math.floor(j_lo), math.ceil(j_hi)
    if i1 <= i0 or j1 <= j0:
        return None
    return (i0, i1, j0, j1)


def _core_pixel_bounds(
    grid: SceneGrid,
    bounds: tuple[int, int, int, int],
    cx: float,
    cy: float,
) -> tuple[int, int, int, int] | None:
    """Return clamped 3x3/4x4 core pixel bounds around ``(cx, cy)`` leaving at least 1.5 px margin."""
    i0, i1, j0, j1 = bounds
    s = grid.pixel_scale
    ic = cx / s - grid.origin_i
    jc = cy / s - grid.origin_j
    ci0, ci1 = max(i0, math.floor(ic) - 1), min(i1, math.ceil(ic) + 2)
    cj0, cj1 = max(j0, math.floor(jc) - 1), min(j1, math.ceil(jc) + 2)
    if ci1 <= ci0 or cj1 <= cj0:
        return None
    return (ci0, ci1, cj0, cj1)


def _integrate_sersic_pixels(
    grid: SceneGrid, ii: NDArray[np.intp], jj: NDArray[np.intp], cx: float, cy: float, morph: _MorphParams
) -> NDArray[np.float64]:
    """Integrate a unit-flux elliptical Sersic profile over pixels ``(ii, jj)`` via polar Green's theorem."""
    s = grid.pixel_scale
    xs0 = (ii.astype(np.float64) - 0.5 + grid.origin_i) * s - cx
    ys0 = (jj.astype(np.float64) - 0.5 + grid.origin_j) * s - cy
    dx = np.stack((xs0, xs0 + s, xs0 + s, xs0), axis=-1)
    dy = np.stack((ys0, ys0, ys0 + s, ys0 + s), axis=-1)

    pa = math.radians(morph.pa_deg)
    sp, cp = math.sin(pa), math.cos(pa)
    u = (dx * cp - dy * sp) / morph.q
    v = dx * sp + dy * cp
    bx, by = np.roll(u, -1, axis=-1), np.roll(v, -1, axis=-1)
    ex, ey = bx - u, by - v
    elen = np.hypot(ex, ey)
    cross = u * by - v * bx
    active = np.abs(cross) > 1e-14 * elen * (np.hypot(u, v) + np.hypot(bx, by))

    elen_a, cross_a = elen[active], cross[active]
    d = np.abs(cross_a) / elen_a
    tx, ty = ex[active] / elen_a, ey[active] / elen_a
    alpha_a = np.arctan2(u[active] * tx + v[active] * ty, d)
    alpha_b = np.arctan2(bx[active] * tx + by[active] * ty, d)
    dalpha = alpha_b - alpha_a
    alpha = alpha_a[:, None] + dalpha[:, None] * _POLAR_GL_T[None, :]
    r = d[:, None] / np.cos(alpha)
    bn = sersic_b_n(morph.n)
    frac = gammainc(2.0 * morph.n, bn * np.power(r / morph.r_eff, 1.0 / morph.n))
    edge_vals = np.zeros_like(cross)
    edge_vals[active] = np.sign(cross_a) * (dalpha / (2.0 * math.pi)) * (frac @ _POLAR_GL_W)
    return np.asarray(np.maximum(np.sum(edge_vals, axis=-1), 0.0), dtype=np.float64)


def _thin_ridge_mask(
    grid: SceneGrid,
    bounds: tuple[int, int, int, int],
    core_bounds: tuple[int, int, int, int] | None,
    cx: float,
    cy: float,
    morph: _MorphParams,
) -> NDArray[np.bool_] | None:
    """Return mask of ridge and core pixels needing exact polar integration when minor axis is unresolved."""
    s = grid.pixel_scale
    if morph.q * morph.r_eff >= _THIN_MINOR_AXIS_PX * s:
        return None
    i0, i1, j0, j1 = bounds
    pa = math.radians(morph.pa_deg)
    sp, cp = math.sin(pa), math.cos(pa)
    dx = (np.arange(i0, i1, dtype=np.float64) + grid.origin_i) * s - cx
    dy = (np.arange(j0, j1, dtype=np.float64) + grid.origin_j) * s - cy
    half_w = (_RIDGE_HALF_WIDTH_PX + 0.5 * (abs(cp) + abs(sp))) * s
    mask: NDArray[np.bool_] = np.abs(dx[None, :] * cp - dy[:, None] * sp) <= half_w
    if core_bounds is not None:
        ci0, ci1, cj0, cj1 = core_bounds
        mask[cj0 - j0 : cj1 - j0, ci0 - i0 : ci1 - i0] = True
    return mask


def _sersic_component_kwargs(morph: _MorphParams, n_px: int) -> dict[str, Any]:
    """Build pinned AstroPhot SersicGalaxy keyword arguments for a unit-flux component."""
    integrate_fraction = min(1.0, max(_AP_INTEGRATE_FRACTION, math.sqrt(_AP_MIN_DEPTH2_REFINED_PX / n_px)))
    return {
        **_AP_SERSIC_KWARGS,
        "q": morph.q,
        "PA": (-math.radians(morph.pa_deg)) % math.pi,
        "n": morph.n,
        "Re": morph.r_eff,
        "Ie": sersic_unit_flux_ie(morph.n, morph.r_eff, morph.q),
        "integrate_fraction": integrate_fraction,
    }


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
    if bounds is None:
        return None
    i0, i1, j0, j1 = bounds
    core_bounds = _core_pixel_bounds(grid, bounds, cx, cy)
    ridge_mask = _thin_ridge_mask(grid, bounds, core_bounds, cx, cy, morph)
    if core_bounds == bounds or (ridge_mask is not None and bool(np.all(ridge_mask))):
        ii, jj = np.meshgrid(np.arange(i0, i1, dtype=np.intp), np.arange(j0, j1, dtype=np.intp))
        return bounds, _integrate_sersic_pixels(grid, ii, jj, cx, cy, morph)
    model = ap.models.SersicGalaxy(
        name="comp",
        target=target,
        window=ap.Window(bounds, target),
        center=[cx, cy],
        **_sersic_component_kwargs(morph, (i1 - i0) * (j1 - j0)),
    )
    stamp = np.asarray(model().data, dtype=np.float64)
    if ridge_mask is not None:
        rj, ri = np.nonzero(ridge_mask)
        if rj.size > 0:
            stamp[rj, ri] = _integrate_sersic_pixels(grid, ri + i0, rj + j0, cx, cy, morph)
    elif core_bounds is not None:
        ci0, ci1, cj0, cj1 = core_bounds
        ii, jj = np.meshgrid(np.arange(ci0, ci1, dtype=np.intp), np.arange(cj0, cj1, dtype=np.intp))
        stamp[cj0 - j0 : cj1 - j0, ci0 - i0 : ci1 - i0] = _integrate_sersic_pixels(
            grid, ii, jj, cx, cy, morph
        )
    return bounds, stamp


@functools.lru_cache(maxsize=1)
def _get_lensed_sersic_cls() -> type[Any]:
    """Lazily define and cache the AstroPhot SersicGalaxy subclass for ray-traced rendering."""
    ap = import_astrophot()
    torch = import_torch()
    base_cls: Any = ap.models.SersicGalaxy

    class _LensedSersicGalaxy(base_cls):
        """SersicGalaxy evaluating source-plane brightness via an external ray-trace closure."""

        def __init__(self, *, raytrace_fn: Callable[[Any, Any], tuple[Any, Any]], **kwargs: Any) -> None:
            super().__init__(**kwargs)
            # Bypass caskade.Module.__setattr__ so no caustics lens is adopted into children.
            object.__setattr__(self, "_raytrace_fn", raytrace_fn)

        def brightness(self, x: Any, y: Any) -> Any:
            """Evaluate ray-traced Sersic brightness, masking any non-finite ray outputs to zero."""
            x_t = torch.as_tensor(x, dtype=torch.float64, device="cpu")
            y_t = torch.as_tensor(y, dtype=torch.float64, device="cpu")
            beta_x, beta_y = self._raytrace_fn(x_t, y_t)
            val = super().brightness(x=beta_x, y=beta_y)
            finite = torch.isfinite(beta_x) & torch.isfinite(beta_y) & torch.isfinite(val)
            return torch.where(finite, val, torch.zeros_like(val))

    return _LensedSersicGalaxy


def _make_raytrace_closure(torch: Any, payload: _LensedPayload) -> Callable[[Any, Any], tuple[Any, Any]]:
    """Build a CPU float64 ray-trace closure with radial singularity avoidance around sub-lens centers."""
    prepared = payload.prepared_lens
    x_params = (
        torch.tensor(payload.param_values, dtype=torch.float64, device="cpu")
        if payload.param_values
        else None
    )
    centers = extract_lens_centers(prepared, payload.param_values, x_params)
    stored_lens = prepared.stored_lens
    lens_x, lens_y = payload.lens_x, payload.lens_y
    eps = _LENS_CENTER_AVOIDANCE_EPS_ARCSEC

    def _raytrace(x: Any, y: Any) -> tuple[Any, Any]:
        dx, dy = x - lens_x, y - lens_y
        for x0, y0 in centers:
            rx, ry = dx - x0, dy - y0
            r = torch.hypot(rx, ry)
            close = r < eps
            if bool(torch.any(close)):
                zero = r <= 1e-300
                scale = eps / torch.where(zero, torch.ones_like(r), r)
                safe_rx = torch.where(zero, torch.full_like(r, eps), rx * scale)
                safe_ry = torch.where(zero, torch.zeros_like(r), ry * scale)
                dx = torch.where(close, x0 + safe_rx, dx)
                dy = torch.where(close, y0 + safe_ry, dy)
        beta_x, beta_y = (
            stored_lens.raytrace(dx, dy, params=x_params)
            if x_params is not None
            else stored_lens.raytrace(dx, dy)
        )
        return beta_x, beta_y

    return _raytrace


def _render_lensed_component(
    ap: Any,
    torch: Any,
    target: Any,
    grid: SceneGrid,
    *,
    payload: _LensedPayload,
    morph: _MorphParams,
) -> NDArray[np.float64]:
    """Render one unit-flux strong-lensed Sersic component across the full SceneGrid."""
    lensed_cls = _get_lensed_sersic_cls()
    model = lensed_cls(
        name="lensed",
        target=target,
        window=ap.Window((0, grid.nx, 0, grid.ny), target),
        raytrace_fn=_make_raytrace_closure(torch, payload),
        center=[payload.src_rel_lens_x, payload.src_rel_lens_y],
        **_sersic_component_kwargs(morph, grid.nx * grid.ny),
    )
    return np.asarray(model().data, dtype=np.float64)


def _render_component_for_job(
    ap: Any,
    torch: Any,
    target: Any,
    grid: SceneGrid,
    job: _GalaxyJob,
    morph: _MorphParams,
) -> tuple[tuple[int, int, int, int], NDArray[np.float64]] | None:
    """Dispatch one galaxy component to the full-grid lensed or windowed unlensed renderer."""
    if job.role == "lensed":
        if job.lens_payload is None:
            raise ValueError(
                f"Lensed galaxy job {job.node_label!r} in class {job.class_label!r} is missing lens_payload."
            )
        stamp = _render_lensed_component(ap, torch, target, grid, payload=job.lens_payload, morph=morph)
        return (0, grid.nx, 0, grid.ny), stamp
    return _render_unlensed_component(ap, target, grid, cx=job.cx, cy=job.cy, morph=morph)


def _try_resolve_band_key(comp: _ComponentJob, survey_name: str, band: str) -> str | None:
    """Return ``<survey_name>_<band>`` or ``<band>`` if present on ``comp``, else ``None``."""
    qualified = f"{survey_name}_{band}"
    if qualified in comp.fluxes:
        return qualified
    if band in comp.fluxes:
        return band
    return None


def _resolve_band_key(
    comp: _ComponentJob,
    survey_name: str,
    band: str,
    *,
    node_label: str,
    class_label: str,
) -> str:
    """Resolve ``<survey_name>_<band>`` before ``<band>`` on one component, else raise KeyError."""
    resolved = _try_resolve_band_key(comp, survey_name, band)
    if resolved is not None:
        return resolved
    qualified = f"{survey_name}_{band}"
    raise KeyError(
        f"Missing band {band!r} (checked {qualified!r} and {band!r}) for node {node_label!r} "
        f"component {comp.name!r} in class {class_label!r} for survey {survey_name!r}."
    )


def _select_achromatic_targets(
    achromatic: Sequence[tuple[_GalaxyJob, _ComponentJob, _MorphParams, str]],
    survey_name: str,
    band: str,
    survey_bands: tuple[str, ...],
    excluded: set[str],
) -> list[tuple[str, list[str]]]:
    """Return uncovered resolvable target bands paired with per-component resolved flux keys."""
    targets: list[tuple[str, list[str]]] = []
    for cand in dict.fromkeys((*survey_bands, band)):
        if cand != band and cand in excluded:
            continue
        if cand == band:
            targets.append((cand, [key for _, _, _, key in achromatic]))
            continue
        keys = [_try_resolve_band_key(comp, survey_name, cand) for _, comp, _, _ in achromatic]
        if all(k is not None for k in keys):
            targets.append((cand, [k for k in keys if k is not None]))
    return targets


class StaticLightPlane:
    """Lazy per-band Fourier-space static galaxy light plane on a :class:`SceneGrid`.

    Band lookups resolve ``<survey_name>_<band>`` before ``<band>`` per component and
    validate every job before taking a zero-flux short-circuit. Achromatic components are
    rendered once per uncovered batch of bands into their tight windows (or full grid when
    strong-lensed), accumulated directly into active band planes, discarded immediately, and
    stored solely as read-only ``rfft2`` arrays. Band-varying components remain lazy and render
    only when their band is requested.

    Parameters
    ----------
    grid : SceneGrid
        Even-sized north-up oversampled scene grid onto which galaxies are rendered.
    jobs : sequence of _GalaxyJob
        Prepared rendering specifications for galaxies in the scene.
    survey_name : str
        Survey prefix used when resolving ``<survey_name>_<band>`` keys before ``<band>``.
    survey_bands : sequence of str, optional
        Survey bands to accumulate together during achromatic rendering (default ``()``).

    Raises
    ------
    ValueError
        If ``survey_bands`` is a bare string or contains invalid entries.
    """

    def __init__(
        self,
        grid: SceneGrid,
        jobs: Sequence[_GalaxyJob],
        *,
        survey_name: str,
        survey_bands: Sequence[str] = (),
    ) -> None:
        self._grid = grid
        self._jobs: tuple[_GalaxyJob, ...] = tuple(jobs)
        self._survey_name = survey_name
        self._survey_bands: tuple[str, ...] = normalize_str_tuple(
            survey_bands, name="survey_bands", deduplicate=True
        )
        self._fourier_cache: dict[str, NDArray[np.complex128]] = {}
        self._achromatic_fourier: dict[str, NDArray[np.complex128]] = {}
        self._achromatic_covered: set[str] = set()
        self._zero_fft: NDArray[np.complex128] | None = None

    @property
    def grid(self) -> SceneGrid:
        """Return the north-up oversampled :class:`SceneGrid` backing this plane.

        Returns
        -------
        SceneGrid
            Oversampled scene grid defining pixel scale, origin, and FFT shape.
        """
        return self._grid

    def _render_achromatic(
        self,
        ap: Any,
        torch: Any,
        target: Any,
        achromatic: Sequence[tuple[_GalaxyJob, _ComponentJob, _MorphParams, str]],
        band: str,
    ) -> None:
        """Render each active achromatic component once and cache read-only per-band ``rfft2`` planes."""
        target_specs = _select_achromatic_targets(
            achromatic, self._survey_name, band, self._survey_bands, self._achromatic_covered
        )
        accum: dict[str, NDArray[np.float64]] = {}
        for comp_idx, (job, comp, morph, _) in enumerate(achromatic):
            flux_entries = [(tb, f) for tb, keys in target_specs if (f := comp.fluxes[keys[comp_idx]]) != 0.0]
            if not flux_entries:
                continue
            rendered = _render_component_for_job(ap, torch, target, self._grid, job, morph)
            if rendered is None:
                continue
            (i0, i1, j0, j1), stamp = rendered
            for tb, flux in flux_entries:
                plane = accum.get(tb)
                if plane is None:
                    plane = np.zeros(self._grid.shape, dtype=np.float64)
                    accum[tb] = plane
                plane[j0:j1, i0:i1] += flux * stamp
            del stamp, rendered

        while accum:
            tb, plane = accum.popitem()
            arr: NDArray[np.complex128] = np.fft.rfft2(plane)
            arr.flags.writeable = False
            self._achromatic_fourier[tb] = arr
        self._achromatic_covered.update(tb for tb, _ in target_specs)

    def _render_band_varying(
        self,
        ap: Any,
        torch: Any,
        target: Any,
        active_varying: Sequence[tuple[_GalaxyJob, _MorphParams, float]],
    ) -> NDArray[np.complex128]:
        """Render active band-varying components into one real-space sum and return its ``rfft2``."""
        band_accum = np.zeros(self._grid.shape, dtype=np.float64)
        for job, morph, flux in active_varying:
            rendered = _render_component_for_job(ap, torch, target, self._grid, job, morph)
            if rendered is None:
                continue
            (i0, i1, j0, j1), stamp = rendered
            band_accum[j0:j1, i0:i1] += flux * stamp
            del stamp, rendered
        return np.fft.rfft2(band_accum)

    def _cache_zero(self, band: str) -> NDArray[np.complex128]:
        """Cache and return the shared read-only zero ``rfft2`` array for ``band``."""
        if self._zero_fft is None:
            zero = np.zeros((self._grid.ny, self._grid.nx // 2 + 1), dtype=np.complex128)
            zero.flags.writeable = False
            self._zero_fft = zero
        self._fourier_cache[band] = self._zero_fft
        return self._zero_fft

    def fourier(self, band: str) -> NDArray[np.complex128]:
        """Return the cached read-only ``rfft2`` static-light plane for ``band``.

        Parameters
        ----------
        band : str
            Survey filter band name. Each component resolves ``<survey_name>_<band>``
            first, then ``<band>``.

        Returns
        -------
        numpy.ndarray of complex128
            Read-only half-complex FFT array of shape ``(grid.ny, grid.nx // 2 + 1)``
            representing surface brightness in [nJy / oversampled pixel].

        Raises
        ------
        KeyError
            If any component lacks both ``<survey_name>_<band>`` and ``<band>``.
        CompatibilityError
            If rendering is required while AstroPhot's backend is not ``"torch"``.
        """
        cached = self._fourier_cache.get(band)
        if cached is not None:
            return cached

        achromatic: list[tuple[_GalaxyJob, _ComponentJob, _MorphParams, str]] = []
        active_varying: list[tuple[_GalaxyJob, _MorphParams, float]] = []
        has_nonzero_achrom = False
        for job in self._jobs:
            for comp in job.components:
                key = _resolve_band_key(
                    comp, self._survey_name, band, node_label=job.node_label, class_label=job.class_label
                )
                flux = comp.fluxes[key]
                if isinstance(comp.morph, _MorphParams):
                    if flux != 0.0:
                        has_nonzero_achrom = True
                    achromatic.append((job, comp, comp.morph, key))
                elif flux != 0.0:
                    active_varying.append((job, comp.morph[key], flux))

        if not (has_nonzero_achrom or active_varying):
            return self._cache_zero(band)

        need_achromatic = (band not in self._achromatic_covered) and has_nonzero_achrom
        var_fft: NDArray[np.complex128] | None = None
        if need_achromatic or active_varying:
            with _render_context() as (ap, torch):
                target = _make_target_image(ap, self._grid)
                if need_achromatic:
                    self._render_achromatic(ap, torch, target, achromatic, band)
                if active_varying:
                    var_fft = self._render_band_varying(ap, torch, target, active_varying)

        achrom_fft = self._achromatic_fourier.pop(band, None)
        if var_fft is not None:
            if achrom_fft is not None:
                var_fft += achrom_fft
            var_fft.flags.writeable = False
            self._fourier_cache[band] = var_fft
            return var_fft
        if achrom_fft is not None:
            self._fourier_cache[band] = achrom_fft
            return achrom_fft
        return self._cache_zero(band)

    def image(self, band: str) -> ImagePlane:
        """Return the real-space static-light image for ``band`` via inverse ``rfft2``.

        Parameters
        ----------
        band : str
            Survey filter band name.

        Returns
        -------
        ImagePlane
            North-up oversampled image plane in [nJy / oversampled pixel] with
            ``variance=None`` and ``rotation=0.0``.

        Raises
        ------
        KeyError
            If any component lacks both ``<survey_name>_<band>`` and ``<band>``.
        CompatibilityError
            If rendering is required while AstroPhot's backend is not ``"torch"``.
        """
        data = np.fft.irfft2(self.fourier(band), s=self._grid.shape)
        return ImagePlane(
            data=data,
            variance=None,
            ra0=self._grid.ra0,
            dec0=self._grid.dec0,
            rotation=0.0,
            pixel_scale=self._grid.pixel_scale,
            origin_i=self._grid.origin_i,
            origin_j=self._grid.origin_j,
        )
