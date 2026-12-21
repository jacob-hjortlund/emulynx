"""Internal AstroPhot 1.0.0 unlensed rendering engine and runtime context."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..exceptions import CompatibilityError
from ._optional import import_astrophot, import_torch
from ._sersic import sersic_truncation_radius, sersic_unit_flux_ie
from .grid import ImagePlane, SceneGrid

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
    achromatic: Sequence[tuple[_GalaxyJob, _ComponentJob]],
    survey_name: str,
    band: str,
    survey_bands: tuple[str, ...] | None,
) -> list[str]:
    """Determine resolvable target bands to accumulate together for achromatic components."""
    if survey_bands is not None:
        candidates = list(dict.fromkeys((*survey_bands, band)))
    else:
        prefix = f"{survey_name}_"
        inferred: list[str] = []
        for _, comp in achromatic:
            for key in comp.fluxes:
                if key.startswith(prefix) and len(key) > len(prefix):
                    inferred.append(key[len(prefix) :])
                else:
                    inferred.append(key)
        inferred.append(band)
        candidates = list(dict.fromkeys(inferred))
    return [
        cand
        for cand in candidates
        if all(_try_resolve_band_key(comp, survey_name, cand) is not None for _, comp in achromatic)
    ]


def _morph_for_key(comp: _ComponentJob, key: str) -> _MorphParams:
    """Return the morphology parameters corresponding to ``key`` for one component job."""
    return comp.morph if isinstance(comp.morph, _MorphParams) else comp.morph[key]


def _make_readonly_rfft2(plane: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Compute a read-only ``complex128`` ``rfft2`` transform of a 2D real array."""
    arr = np.asarray(np.fft.rfft2(plane), dtype=np.complex128)
    arr.flags.writeable = False
    return arr


class StaticLightPlane:
    """Lazy per-band Fourier-space static galaxy light plane on a :class:`SceneGrid`.

    Band lookups resolve ``<survey_name>_<band>`` before ``<band>`` per component and
    validate every job before taking a zero-flux short-circuit. Achromatic components are
    rendered once into their tight windows, accumulated directly into active band planes,
    discarded immediately, and stored solely as read-only ``rfft2`` arrays. Band-varying
    components remain lazy and render only when their band is requested.

    Parameters
    ----------
    grid : SceneGrid
        Even-sized north-up oversampled scene grid onto which galaxies are rendered.
    jobs : sequence of _GalaxyJob
        Prepared rendering specifications for galaxies in the scene.
    survey_name : str
        Survey prefix used when resolving ``<survey_name>_<band>`` keys before ``<band>``.
    survey_bands : sequence of str or None, optional
        Optional survey bands to accumulate together during the first achromatic render.
        When ``None``, candidate bands are inferred across achromatic components and
        filtered to those resolvable on every achromatic component.
    """

    def __init__(
        self,
        grid: SceneGrid,
        jobs: Sequence[_GalaxyJob],
        *,
        survey_name: str,
        survey_bands: Sequence[str] | None = None,
    ) -> None:
        self._grid = grid
        self._jobs: tuple[_GalaxyJob, ...] = tuple(jobs)
        self._survey_name = survey_name
        self._survey_bands: tuple[str, ...] | None = None if survey_bands is None else tuple(survey_bands)
        self._fourier_cache: dict[str, NDArray[np.complex128]] = {}
        self._achromatic_fourier: dict[str, NDArray[np.complex128]] = {}
        self._achromatic_done = False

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
        target: Any,
        achromatic: Sequence[tuple[_GalaxyJob, _ComponentJob]],
        band: str,
    ) -> None:
        """Render each achromatic component once and cache read-only per-band ``rfft2`` planes."""
        target_bands = _select_achromatic_targets(achromatic, self._survey_name, band, self._survey_bands)
        per_comp: list[tuple[_GalaxyJob, _ComponentJob, str, list[tuple[str, float]]]] = []
        active_bands: set[str] = set()
        for job, comp in achromatic:
            band_key = _resolve_band_key(
                comp, self._survey_name, band, node_label=job.node_label, class_label=job.class_label
            )
            flux_entries: list[tuple[str, float]] = []
            for tb in target_bands:
                key = _resolve_band_key(
                    comp, self._survey_name, tb, node_label=job.node_label, class_label=job.class_label
                )
                flux = comp.fluxes[key]
                if flux != 0.0:
                    flux_entries.append((tb, flux))
                    active_bands.add(tb)
            per_comp.append((job, comp, band_key, flux_entries))

        accum: dict[str, NDArray[np.float64]] = {
            tb: np.zeros(self._grid.shape, dtype=np.float64) for tb in target_bands if tb in active_bands
        }
        for job, comp, band_key, flux_entries in per_comp:
            if not flux_entries:
                continue
            rendered = _render_unlensed_component(
                ap, target, self._grid, cx=job.cx, cy=job.cy, morph=_morph_for_key(comp, band_key)
            )
            if rendered is None:
                continue
            (i0, i1, j0, j1), stamp = rendered
            for tb, flux in flux_entries:
                accum[tb][j0:j1, i0:i1] += flux * stamp

        for tb, plane in accum.items():
            if np.any(plane):
                self._achromatic_fourier[tb] = _make_readonly_rfft2(plane)
        accum.clear()
        self._achromatic_done = True

    def _render_band_varying(
        self,
        ap: Any,
        target: Any,
        active_varying: Sequence[tuple[_GalaxyJob, _ComponentJob, str, float]],
    ) -> NDArray[np.complex128] | None:
        """Render active band-varying components into one real-space sum and return its ``rfft2``."""
        band_accum = np.zeros(self._grid.shape, dtype=np.float64)
        rendered_any = False
        for job, comp, key, flux in active_varying:
            rendered = _render_unlensed_component(
                ap, target, self._grid, cx=job.cx, cy=job.cy, morph=_morph_for_key(comp, key)
            )
            if rendered is None:
                continue
            (i0, i1, j0, j1), stamp = rendered
            band_accum[j0:j1, i0:i1] += flux * stamp
            rendered_any = True
        if not rendered_any:
            return None
        return np.asarray(np.fft.rfft2(band_accum), dtype=np.complex128)

    def _cache_zero(self, band: str) -> NDArray[np.complex128]:
        """Allocate, cache, and return a read-only zero ``rfft2`` array for ``band``."""
        zero = np.zeros((self._grid.ny, self._grid.nx // 2 + 1), dtype=np.complex128)
        zero.flags.writeable = False
        self._fourier_cache[band] = zero
        return zero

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

        resolved_in_band: list[tuple[_GalaxyJob, _ComponentJob, str, float]] = []
        has_nonzero = False
        for job in self._jobs:
            for comp in job.components:
                key = _resolve_band_key(
                    comp, self._survey_name, band, node_label=job.node_label, class_label=job.class_label
                )
                flux = comp.fluxes[key]
                if flux != 0.0:
                    has_nonzero = True
                resolved_in_band.append((job, comp, key, flux))

        if not has_nonzero:
            return self._cache_zero(band)

        achromatic = [(job, comp) for job in self._jobs for comp in job.components if comp.achromatic]
        active_varying = [
            (job, comp, key, flux)
            for job, comp, key, flux in resolved_in_band
            if not comp.achromatic and flux != 0.0
        ]
        need_achromatic = (not self._achromatic_done) and bool(achromatic)

        if need_achromatic or active_varying:
            with _render_context() as (ap, _):
                target = _make_target_image(ap, self._grid)
                if need_achromatic:
                    self._render_achromatic(ap, target, achromatic, band)
                achrom_fft = self._achromatic_fourier.get(band)
                if active_varying:
                    var_fft = self._render_band_varying(ap, target, active_varying)
                    if var_fft is not None:
                        result = var_fft if achrom_fft is None else achrom_fft + var_fft
                        result.flags.writeable = False
                        self._fourier_cache[band] = result
                        return result

        achrom_fft = self._achromatic_fourier.get(band)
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
