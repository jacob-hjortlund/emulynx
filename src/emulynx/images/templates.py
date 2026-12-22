"""Template containers and native-scale PSF rendering and decimation helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from .._validation import _not_in_sorted_int64, coerce_float64_array, require_float, require_int
from ..exceptions import CompatibilityError
from ..stages import StageScope, TemplatesStage
from ..workspace import ProductSpec, PSFGridSpec, PSFModel, SceneHistory, Workspace
from .grid import (
    _UNIFORM_SCALE_RTOL,
    PSF_SUPPORT_SIGMA_MULTIPLIER,
    ImagePlane,
    SceneGrid,
    _survey_grid_summary,
    build_scene_grid,
)
from .psf import psf_to_fourier

__all__ = [
    "PerfectTemplates",
    "Template",
    "TemplatePSF",
]

_SUM_TOL: float = 1e-9
_COADD_CACHE_PRODUCT: str = "_coadd_template_cache"


@dataclass(frozen=True, eq=False)
class TemplatePSF:
    """Frozen native-scale odd-sized unit-sum PSF kernel for a template image.

    Parameters
    ----------
    kernel : numpy.ndarray of float64
        2D square odd-sized unit-sum native PSF stamp (convolved with the native
        detector pixel response). Stored as a read-only ``float64`` copy so caller
        mutations cannot affect the stored kernel.
    pixel_scale : float
        Native detector pixel scale [arcsec / pixel]; must be strictly positive and finite.

    Raises
    ------
    ValueError
        If ``kernel`` is not 2D square odd-sized, contains booleans or non-finite values,
        does not sum to ``1.0`` within ``1e-9``, or if ``pixel_scale`` is boolean,
        non-numeric, non-positive, or non-finite.
    """

    kernel: NDArray[np.float64]
    pixel_scale: float

    def __post_init__(self) -> None:
        _set = object.__setattr__
        kernel_arr = np.array(coerce_float64_array(self.kernel, name="kernel"), dtype=np.float64, copy=True)
        if kernel_arr.ndim != 2 or kernel_arr.shape[0] != kernel_arr.shape[1] or kernel_arr.shape[0] % 2 == 0:
            raise ValueError(f"TemplatePSF kernel must be 2D square odd-sized, got shape {kernel_arr.shape}.")
        if not bool(np.all(np.isfinite(kernel_arr))):
            raise ValueError("TemplatePSF kernel entries must be finite.")
        total = float(kernel_arr.sum())
        if not math.isclose(total, 1.0, rel_tol=_SUM_TOL, abs_tol=_SUM_TOL):
            raise ValueError(f"TemplatePSF kernel must sum to 1.0 within {_SUM_TOL}, got {total}.")
        kernel_arr.flags.writeable = False
        _set(self, "kernel", kernel_arr)
        _set(
            self,
            "pixel_scale",
            require_float(self.pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True),
        )

    @property
    def half_width(self) -> int:
        """Return kernel half-width ``(size - 1) // 2`` [native pixels]."""
        return (self.kernel.shape[0] - 1) // 2

    @property
    def effective_area(self) -> float:
        """Return PSF effective area ``1 / sum(kernel**2)`` [native pixel^2]."""
        return float(1.0 / np.sum(self.kernel * self.kernel))


@dataclass(frozen=True, eq=False)
class Template:
    """Frozen north-up native-scale reference template and provenance metadata.

    Parameters
    ----------
    image : ImagePlane
        North-up (``rotation == 0.0``) native-scale template image [nJy / native pixel]
        with non-``None`` per-pixel ``variance`` [(nJy / native pixel)^2].
    psf : TemplatePSF
        Unit-sum native-scale template PSF matching ``image.pixel_scale``.
    mean_variance : float
        Analytical mean background pixel variance [(nJy / native pixel)^2]
        (``0.0`` for noise-free templates; finite and ``>= 0.0``).
    err_tmpl : tuple of (float, float)
        Weighted-mean template astrometric offset ``(d_east_arcsec, d_north_arcsec)``
        in the sky tangent plane [arcsec].
    obs_indices : tuple of int
        Non-empty tuple of non-negative visit indices contributing to the template.
    weights : tuple of float
        Normalized strictly positive visit weights summing to ``1.0``, matching
        the length of ``obs_indices``.
    astrometric_error : float or None, optional
        Per-axis RMS astrometric error [arcsec] used when constructing ``err_tmpl``,
        or ``None`` for ideal noise-free templates.
    cell_size_px : int or None, optional
        Detector-cell width [pixels] used when constructing ``err_tmpl``, or ``None``
        for ideal noise-free templates.

    Raises
    ------
    TypeError
        If ``obs_indices`` or ``cell_size_px`` contains non-integer or boolean values.
    ValueError
        If ``image`` is rotated, lacks ``variance``, mismatches ``psf.pixel_scale``,
        or if any numeric metadata field violates its physical or length bounds.
    """

    image: ImagePlane
    psf: TemplatePSF
    mean_variance: float
    err_tmpl: tuple[float, float]
    obs_indices: tuple[int, ...]
    weights: tuple[float, ...]
    astrometric_error: float | None = None
    cell_size_px: int | None = None

    def __post_init__(self) -> None:
        _set = object.__setattr__
        if self.image.rotation != 0.0:
            raise ValueError(f"Template image must be north-up (rotation == 0.0), got {self.image.rotation}.")
        if self.image.variance is None:
            raise ValueError("Template image must carry a non-None variance array.")
        if not math.isclose(
            self.image.pixel_scale, self.psf.pixel_scale, rel_tol=_UNIFORM_SCALE_RTOL, abs_tol=0.0
        ):
            raise ValueError(
                f"Template image pixel_scale ({self.image.pixel_scale}) does not match "
                f"psf pixel_scale ({self.psf.pixel_scale})."
            )
        _set(
            self,
            "mean_variance",
            require_float(self.mean_variance, name="mean_variance", min_val=0.0, strict_min=False),
        )
        if len(self.err_tmpl) != 2:
            raise ValueError("err_tmpl must be a 2-tuple (d_east_arcsec, d_north_arcsec).")
        _set(
            self,
            "err_tmpl",
            (
                require_float(self.err_tmpl[0], name="err_tmpl[0]"),
                require_float(self.err_tmpl[1], name="err_tmpl[1]"),
            ),
        )
        obs_tuple = tuple(require_int(v, name="obs_indices element", min_val=0) for v in self.obs_indices)
        weight_tuple = tuple(
            require_float(w, name="weights element", min_val=0.0, strict_min=True) for w in self.weights
        )
        if not obs_tuple:
            raise ValueError("obs_indices and weights must be non-empty.")
        if len(obs_tuple) != len(weight_tuple):
            raise ValueError(
                f"obs_indices length ({len(obs_tuple)}) must match weights length ({len(weight_tuple)})."
            )
        w_sum = math.fsum(weight_tuple)
        if not math.isclose(w_sum, 1.0, rel_tol=_SUM_TOL, abs_tol=_SUM_TOL):
            raise ValueError(f"Template weights must sum to 1.0 within {_SUM_TOL}, got {w_sum}.")
        _set(self, "obs_indices", obs_tuple)
        _set(self, "weights", weight_tuple)
        if self.astrometric_error is not None:
            _set(
                self,
                "astrometric_error",
                require_float(self.astrometric_error, name="astrometric_error", min_val=0.0),
            )
        if self.cell_size_px is not None:
            _set(self, "cell_size_px", require_int(self.cell_size_px, name="cell_size_px", min_val=1))


def _psf_native_half_width(psf: PSFModel, obs_idx: int) -> int:
    """Return canonical odd-stamp native half-width [px] for visit ``obs_idx``."""
    sigma_px = math.sqrt(psf.effective_area(obs_idx) / (4.0 * math.pi))
    return max(1, math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * sigma_px) + 1)


def _render_native_psf_stamp(
    psf: PSFModel,
    obs_idx: int,
    native_pixel_scale: float,
    *,
    half_width: int | None = None,
    center_offset: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Render a unit-sum odd native-scale pixel-convolved PSF stamp for ``obs_idx``."""
    h = _psf_native_half_width(psf, obs_idx) if half_width is None else half_width
    size = 2 * h + 1
    stamp = np.asarray(
        psf.render(
            obs_idx,
            PSFGridSpec(
                shape=(size, size),
                pixel_scale=native_pixel_scale,
                oversampling=1,
                convolve_pixel=True,
                center_offset=center_offset,
            ),
        ),
        dtype=np.float64,
    )
    total = float(stamp.sum())
    return np.asarray(stamp / total, dtype=np.float64)


def _center_pad_kernel(kernel: NDArray[np.float64], target_half: int) -> NDArray[np.float64]:
    """Center-pad an odd square kernel into shape ``(2*target_half + 1, 2*target_half + 1)``."""
    cur_size = kernel.shape[0]
    cur_half = (cur_size - 1) // 2
    if target_half == cur_half:
        return kernel
    target_size = 2 * target_half + 1
    out = np.zeros((target_size, target_size), dtype=np.float64)
    offset = target_half - cur_half
    out[offset : offset + cur_size, offset : offset + cur_size] = kernel
    return out


def _native_grid_layout(grid: SceneGrid) -> tuple[int, int, int, int, int, int]:
    """Return ``(ny_nat, nx_nat, origin_i_nat, origin_j_nat, start_j, start_i)`` for ``grid``."""
    ov = grid.oversampling
    start_i = (-grid.origin_i) % ov
    start_j = (-grid.origin_j) % ov
    origin_i_nat = (grid.origin_i + start_i) // ov
    origin_j_nat = (grid.origin_j + start_j) // ov
    ny_nat = (grid.ny - start_j + ov - 1) // ov
    nx_nat = (grid.nx - start_i + ov - 1) // ov
    return (ny_nat, nx_nat, origin_i_nat, origin_j_nat, start_j, start_i)


def _convolve_static_light_native(
    static_fft: NDArray[np.complex128] | None,
    psf: PSFModel,
    obs_idx: int,
    grid: SceneGrid,
    layout: tuple[int, int, int, int, int, int],
) -> NDArray[np.float64]:
    """Convolve oversampled ``static_fft`` with visit PSF and decimate to native pixels."""
    ny_nat, nx_nat, _, _, start_j, start_i = layout
    if static_fft is None or not bool(np.any(static_fft)):
        return np.zeros((ny_nat, nx_nat), dtype=np.float64)
    ov = grid.oversampling
    psf_fft = psf_to_fourier(psf, obs_idx, grid, convolve_pixel=True)
    conv = np.fft.irfft2(static_fft * psf_fft, s=grid.shape)
    return np.asarray(conv[start_j::ov, start_i::ov] * (ov * ov), dtype=np.float64)


class PerfectTemplates(TemplatesStage):
    """Lazy per-visit stage producing noise-free native-scale north-up templates.

    When ``work["static_light"]`` is a :class:`~emulynx.images.StaticLightPlane`, its
    oversampled band FFT is convolved with the visit PSF (with native pixel boxcar
    included) and decimated without sub-pixel shift to native pixel scale. When
    ``work["static_light"]`` is ``None`` (point-source pipelines paired with
    :class:`~emulynx.stages.StaticLightStage`), the stage constructs the scene grid via
    :func:`~emulynx.images.build_scene_grid` and emits a zero-flux template carrying the
    visit's native :class:`TemplatePSF`.

    Attributes
    ----------
    scope : {'visit'}
        Executes per visit.
    on_demand : bool
        ``True``; runs only when a downstream stage reads ``"template"``.
    reads : tuple of str
        ``("components", "psf", "static_light")``.
    writes : tuple of str
        ``("template",)``.
    """

    scope: StageScope = "visit"
    on_demand: bool = True
    reads: tuple[str, ...] = ("components", "psf", "static_light")
    writes: tuple[str | ProductSpec, ...] = ("template",)

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Verify that ``survey_info.obstable`` has uniform ``pixel_scale`` and valid PSF metadata.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Square cutout width in pixels [px] (unused).
        output_path : pathlib.Path, optional
            Output directory path (unused).
        group_cols : mapping of str to str, optional
            Resolved per-class group column mapping (unused).
        class_labels : sequence of str, optional
            Active class labels in the simulation (unused).

        Raises
        ------
        CompatibilityError
            If ``survey_info.obstable`` is empty, lacks valid uniform ``pixel_scale``
            [arcsec / pixel], or has invalid PSF width metadata.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        _survey_grid_summary(survey_info.obstable, survey_name=survey_info.survey_name)

    def run(self, work: Workspace) -> None:
        """Build and store a noise-free native north-up :class:`Template` on ``work["template"]``.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace with an active visit supplying ``components``, ``psf``,
            ``static_light``, ``survey_info``, and ``stamp_size``.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None`` or ``survey_info.obstable`` lacks valid uniform
            grid metadata when ``static_light`` is ``None``.
        """
        visit = work.visit
        if visit is None:
            raise CompatibilityError(
                "PerfectTemplates requires an active visit context (work.visit is None)."
            )
        psf = work["psf"]
        static_light = work["static_light"]
        if static_light is None:
            grid = build_scene_grid(work["components"], work.survey_info, stamp_size=work.stamp_size)
            static_fft = None
        else:
            grid = static_light.grid
            static_fft = static_light.fourier(visit.filter)

        layout = _native_grid_layout(grid)
        ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = layout
        data = _convolve_static_light_native(static_fft, psf, visit.obs_idx, grid, layout)
        variance = np.zeros((ny_nat, nx_nat), dtype=np.float64)
        image = ImagePlane(
            data=data,
            variance=variance,
            ra0=grid.ra0,
            dec0=grid.dec0,
            rotation=0.0,
            pixel_scale=grid.native_pixel_scale,
            origin_i=origin_i_nat,
            origin_j=origin_j_nat,
        )
        psf_stamp = _render_native_psf_stamp(psf, visit.obs_idx, grid.native_pixel_scale)
        template_psf = TemplatePSF(kernel=psf_stamp, pixel_scale=grid.native_pixel_scale)
        work["template"] = Template(
            image=image,
            psf=template_psf,
            mean_variance=0.0,
            err_tmpl=(0.0, 0.0),
            obs_indices=(visit.obs_idx,),
            weights=(1.0,),
            astrometric_error=None,
            cell_size_px=None,
        )


@dataclass
class _BandAccumulator:
    """Mutable per-band unnormalized coadd accumulator for incremental updates."""

    selected_obs_chrono: tuple[int, ...]
    selected_set: frozenset[int]
    w_sum: float
    weights_raw: tuple[float, ...]
    sum_w_img: NDArray[np.float64]
    sum_w2_var: NDArray[np.float64]
    sum_w_psf: NDArray[np.float64]
    psf_half: int
    sum_w_err_e: float
    sum_w_err_n: float
    template: Template


@dataclass
class _SceneTemplateCache:
    """Scene-lifetime cache holding the native grid, range_search index, history, and accumulators."""

    grid: SceneGrid
    layout: tuple[int, int, int, int, int, int]
    rel_i_2d: NDArray[np.int64]
    rel_j_2d: NDArray[np.int64]
    covering_by_band: dict[str, tuple[NDArray[np.float64], NDArray[np.int64]]]
    obs_order_by_band: dict[str, dict[int, int]]
    last_n_detections: int = 0
    detected_obs_sorted: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    accumulators: dict[str, _BandAccumulator] = field(default_factory=dict)
    selection_cache: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_workspace(cls, work: Workspace) -> _SceneTemplateCache:
        """Build the scene cache once per scene using a single ``obstable.range_search`` call."""
        static_light = work["static_light"]
        grid = (
            build_scene_grid(work["components"], work.survey_info, stamp_size=work.stamp_size)
            if static_light is None
            else static_light.grid
        )
        layout = _native_grid_layout(grid)
        ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = layout
        rel_i = origin_i_nat + np.arange(nx_nat, dtype=np.int64)
        rel_j = origin_j_nat + np.arange(ny_nat, dtype=np.int64)
        rel_i_2d, rel_j_2d = np.meshgrid(rel_i, rel_j, indexing="xy")

        obstable = work.survey_info.obstable
        covering = np.asarray(obstable.range_search(grid.ra0, grid.dec0), dtype=np.int64)
        covering_by_band: dict[str, tuple[NDArray[np.float64], NDArray[np.int64]]] = {}
        obs_order_by_band: dict[str, dict[int, int]] = {}
        if covering.size > 0:
            times = np.asarray(obstable["time"].iloc[covering], dtype=np.float64)
            raw_filters = obstable["filter"]
            if isinstance(raw_filters, str):
                band_groups: list[tuple[str, NDArray[np.float64], NDArray[np.int64]]] = [
                    (raw_filters, times, covering)
                ]
            else:
                filt_vals = np.asarray(raw_filters.iloc[covering], dtype=object)
                band_groups = []
                for band in pd.unique(filt_vals):
                    mask = filt_vals == band
                    band_groups.append((str(band), times[mask], covering[mask]))
            for band_str, b_times, b_obs in band_groups:
                order = np.lexsort((b_obs, b_times))
                obs_sorted = b_obs[order]
                covering_by_band[band_str] = (b_times[order], obs_sorted)
                obs_order_by_band[band_str] = {int(o): i for i, o in enumerate(obs_sorted.tolist())}

        return cls(
            grid=grid,
            layout=layout,
            rel_i_2d=rel_i_2d,
            rel_j_2d=rel_j_2d,
            covering_by_band=covering_by_band,
            obs_order_by_band=obs_order_by_band,
        )

    def update_detected_history(self, history: SceneHistory) -> None:
        """Incrementally merge newly archived detection ``obs_idx`` values into the sorted set."""
        n_det = history.n_detections
        if n_det <= self.last_n_detections:
            return
        obs_vals, valid_mask = history.detection_column_arrays(("obs_idx",))["obs_idx"]
        new_obs = obs_vals[self.last_n_detections :]
        if valid_mask is not None:
            new_obs = new_obs[valid_mask[self.last_n_detections :]]
        if new_obs.size > 0:
            self.detected_obs_sorted = np.union1d(
                self.detected_obs_sorted, np.asarray(new_obs, dtype=np.int64)
            )
        self.last_n_detections = n_det

    def candidate_visits(self, band: str, cutoff_mjd: float) -> NDArray[np.int64]:
        """Return undetected covering visit indices in ``band`` strictly before ``cutoff_mjd``."""
        entry = self.covering_by_band.get(band)
        if entry is None:
            return np.empty(0, dtype=np.int64)
        band_times, band_obs = entry
        cut = int(np.searchsorted(band_times, cutoff_mjd, side="left"))
        if cut == 0:
            return np.empty(0, dtype=np.int64)
        candidates = band_obs[:cut]
        if self.detected_obs_sorted.size == 0:
            return candidates.copy()
        return candidates[_not_in_sorted_int64(candidates, self.detected_obs_sorted)]
