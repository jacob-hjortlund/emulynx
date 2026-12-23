"""Template containers and native-scale PSF rendering and decimation helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from .._validation import (
    _isin_sorted_int64,
    _sorted_run_spans,
    coerce_float64_array,
    require_float,
    require_int,
)
from ..exceptions import CompatibilityError
from ..sampler import sky_to_tangent
from ..stages import StageScope, TemplatesStage, _unique_obstable_filters, _validate_obstable_float_col
from ..workspace import ProductSpec, PSFModel, SceneHistory, VisitContext, Workspace
from .astrometry import DEFAULT_DETECTOR_CELL_PX, draw_astrometric_error
from .grid import (
    _UNIFORM_SCALE_RTOL,
    ImagePlane,
    SceneGrid,
    _survey_grid_summary,
    scene_grid_for,
)
from .noise import (
    TEMPLATE_NOISE_STREAM,
    _draw_visit_unit_noise_grid,
    _visit_bg_variance_and_zp,
    check_pixel_variance_compatibility,
)
from .psf import psf_native_half_width, psf_to_fourier, render_native_psf_stamp

__all__ = [
    "CoaddTemplates",
    "PerfectTemplates",
    "Template",
    "TemplatePSF",
]

_SUM_TOL: float = 1e-9
_COADD_CACHE_PRODUCT: str = "_coadd_template_cache"
_EMPTY_INT64: NDArray[np.int64] = np.empty(0, dtype=np.int64)
_EMPTY_INT64.flags.writeable = False
_F64Pair = tuple[NDArray[np.float64], NDArray[np.float64]]
_F64Triple = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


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
    is_isotropic : bool, default False
        Whether the underlying PSF is strictly rotationally symmetric.

    Raises
    ------
    TypeError
        If ``is_isotropic`` is not a ``bool``.
    ValueError
        If ``kernel`` is not 2D square odd-sized, contains booleans or non-finite values,
        does not sum to ``1.0`` within ``1e-9``, or if ``pixel_scale`` is boolean,
        non-numeric, non-positive, or non-finite.
    """

    kernel: NDArray[np.float64]
    pixel_scale: float
    is_isotropic: bool = False

    def __post_init__(self) -> None:
        _set = object.__setattr__
        if not isinstance(self.is_isotropic, bool):
            raise TypeError(
                f"TemplatePSF.is_isotropic must be a bool, got {type(self.is_isotropic).__name__}."
            )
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

    @classmethod
    def _from_trusted(
        cls, kernel: NDArray[np.float64], pixel_scale: float, is_isotropic: bool = False
    ) -> TemplatePSF:
        """Construct a frozen ``TemplatePSF`` from an already-validated freshly owned kernel."""
        kernel.flags.writeable = False
        obj = object.__new__(cls)
        object.__setattr__(obj, "kernel", kernel)
        object.__setattr__(obj, "pixel_scale", pixel_scale)
        object.__setattr__(obj, "is_isotropic", is_isotropic)
        return obj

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
    true_psf : TemplatePSF or None, optional
        True underlying unit-sum native-scale template PSF when distinct from the
        estimated ``psf``, or ``None`` when true and estimated PSFs coincide.

    Raises
    ------
    TypeError
        If ``obs_indices`` or ``cell_size_px`` contains non-integer or boolean values,
        or if ``true_psf`` is neither ``None`` nor a :class:`TemplatePSF`.
    ValueError
        If ``image`` is rotated, lacks ``variance``, mismatches ``psf.pixel_scale`` or
        ``true_psf.pixel_scale``, or if any numeric metadata field violates its physical
        or length bounds.
    """

    image: ImagePlane
    psf: TemplatePSF
    mean_variance: float
    err_tmpl: tuple[float, float]
    obs_indices: tuple[int, ...]
    weights: tuple[float, ...]
    astrometric_error: float | None = None
    cell_size_px: int | None = None
    true_psf: TemplatePSF | None = None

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
        if self.true_psf is not None:
            if not isinstance(self.true_psf, TemplatePSF):
                raise TypeError(
                    f"Template.true_psf must be a TemplatePSF or None, got {type(self.true_psf).__name__}."
                )
            if not math.isclose(
                self.image.pixel_scale,
                self.true_psf.pixel_scale,
                rel_tol=_UNIFORM_SCALE_RTOL,
                abs_tol=0.0,
            ):
                raise ValueError(
                    f"Template image pixel_scale ({self.image.pixel_scale}) does not match "
                    f"true_psf pixel_scale ({self.true_psf.pixel_scale})."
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

    @classmethod
    def _from_trusted(
        cls,
        image: ImagePlane,
        psf: TemplatePSF,
        mean_variance: float,
        err_tmpl: tuple[float, float],
        obs_indices: tuple[int, ...],
        weights: tuple[float, ...],
        astrometric_error: float | None = None,
        cell_size_px: int | None = None,
        true_psf: TemplatePSF | None = None,
    ) -> Template:
        """Construct a frozen ``Template`` from pre-validated internal coadd fields."""
        obj = object.__new__(cls)
        _set = object.__setattr__
        _set(obj, "image", image)
        _set(obj, "psf", psf)
        _set(obj, "mean_variance", mean_variance)
        _set(obj, "err_tmpl", err_tmpl)
        _set(obj, "obs_indices", obs_indices)
        _set(obj, "weights", weights)
        _set(obj, "astrometric_error", astrometric_error)
        _set(obj, "cell_size_px", cell_size_px)
        _set(obj, "true_psf", true_psf)
        return obj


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
    :func:`~emulynx.images.scene_grid_for` and emits a zero-flux template carrying the
    visit's native :class:`TemplatePSF`. Forward static-light pixels use the true
    ``psf``; ``Template.psf`` stores ``psf.estimated``, and ``Template.true_psf`` is
    ``None`` when ``psf.estimated is psf`` or otherwise the true ``psf`` stamp.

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
            ``static_light``, ``survey_info``, and ``image_cutout_size``.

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
            grid = scene_grid_for(work)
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
        native_scale = grid.native_pixel_scale
        psf_est = psf.estimated
        est_kernel = render_native_psf_stamp(psf_est, visit.obs_idx, native_scale, rotation=0.0)
        est_tpsf = TemplatePSF._from_trusted(est_kernel, native_scale, is_isotropic=psf_est.is_isotropic)
        if psf_est is psf:
            true_tpsf: TemplatePSF | None = None
        else:
            true_kernel = render_native_psf_stamp(psf, visit.obs_idx, native_scale, rotation=0.0)
            true_tpsf = TemplatePSF._from_trusted(true_kernel, native_scale, is_isotropic=psf.is_isotropic)
        work["template"] = Template._from_trusted(
            image=image,
            psf=est_tpsf,
            mean_variance=0.0,
            err_tmpl=(0.0, 0.0),
            obs_indices=(visit.obs_idx,),
            weights=(1.0,),
            astrometric_error=None,
            cell_size_px=None,
            true_psf=true_tpsf,
        )


@dataclass
class _BandAccumState:
    """Mutable per-band unnormalized coadd sums prior to template finalization."""

    selected_obs_arr: NDArray[np.int64]
    w_sum: float
    weights_raw: list[float]
    sum_w_img: NDArray[np.float64]
    sum_w2_var: NDArray[np.float64]
    sum_w_psf: NDArray[np.float64]
    psf_half: int
    sum_w_err_e: float
    sum_w_err_n: float
    sum_w_true_psf: NDArray[np.float64] | None = None
    true_psf_half: int = -1


@dataclass
class _BandAccumulator(_BandAccumState):
    """Mutable per-band unnormalized coadd accumulator for incremental updates."""

    template: Template = field(kw_only=True)


@dataclass
class _SceneTemplateCache:
    """Scene-lifetime cache holding the native grid, range_search index, history, and accumulators."""

    grid: SceneGrid
    layout: tuple[int, int, int, int, int, int]
    rel_i_2d: NDArray[np.int64]
    rel_j_2d: NDArray[np.int64]
    covering_by_band: dict[str, tuple[NDArray[np.float64], NDArray[np.int64]]] = field(default_factory=dict)
    obs_order_by_band: dict[str, dict[int, int]] = field(default_factory=dict)
    _obs_to_band_pos: dict[int, tuple[str, int]] = field(default_factory=dict)
    _excluded_by_band: dict[str, NDArray[np.bool_]] = field(default_factory=dict)
    _first_excluded_pos: dict[str, int] = field(default_factory=dict)
    last_n_detections: int = 0
    accumulators: dict[str, _BandAccumulator] = field(default_factory=dict)
    selection_cache: dict[str, Any] = field(default_factory=dict)
    _band_var_zp: dict[str, _F64Pair] = field(default_factory=dict)
    _band_astro: dict[str, _F64Pair] = field(default_factory=dict)
    transients_by_obs: dict[int, _F64Triple] = field(default_factory=dict)

    @classmethod
    def from_workspace(cls, work: Workspace) -> _SceneTemplateCache:
        """Build the scene cache once per scene using a single ``obstable.range_search`` call."""
        static_light = work["static_light"]
        grid = scene_grid_for(work) if static_light is None else static_light.grid
        layout = _native_grid_layout(grid)
        ny_nat, nx_nat, origin_i_nat, origin_j_nat, _, _ = layout
        rel_i_2d, rel_j_2d = np.meshgrid(
            origin_i_nat + np.arange(nx_nat, dtype=np.int64),
            origin_j_nat + np.arange(ny_nat, dtype=np.int64),
            indexing="xy",
        )
        cache = cls(grid, layout, rel_i_2d, rel_j_2d)
        obstable = work.survey_info.obstable
        covering = np.asarray(obstable.range_search(grid.ra0, grid.dec0), dtype=np.int64)
        if covering.size > 0:
            times = np.asarray(obstable["time"].iloc[covering], dtype=np.float64)
            raw_filters = obstable["filter"]
            if isinstance(raw_filters, str):
                band_groups = [(raw_filters, times, covering)]
            else:
                filt_vals = np.asarray(raw_filters.iloc[covering], dtype=object)
                band_groups = [
                    (str(b), times[m], covering[m]) for b in pd.unique(filt_vals) for m in (filt_vals == b,)
                ]
            for band_str, b_times, b_obs in band_groups:
                order = np.lexsort((b_obs, b_times))
                obs_sorted = b_obs[order]
                obs_sorted.flags.writeable = False
                cache.covering_by_band[band_str] = (b_times[order], obs_sorted)
                obs_list = obs_sorted.tolist()
                cache.obs_order_by_band[band_str] = {o: i for i, o in enumerate(obs_list)}
                cache._obs_to_band_pos.update((o, (band_str, i)) for i, o in enumerate(obs_list))
                cache._excluded_by_band[band_str] = np.zeros(obs_sorted.size, dtype=np.bool_)
                cache._first_excluded_pos[band_str] = int(obs_sorted.size)
            cache.transients_by_obs = _index_scene_transients(
                work["components"].observations, grid, layout, covering
            )
        return cache

    def visit_time(self, band: str, obs_idx: int, *, fallback: float) -> float:
        """Return authoritative ``ObsTable`` epoch for ``obs_idx`` in ``band``, else ``fallback``."""
        order_map = self.obs_order_by_band.get(band)
        pos = None if order_map is None else order_map.get(obs_idx)
        return fallback if pos is None else float(self.covering_by_band[band][0][pos])

    def band_metadata(
        self, work: Workspace, band: str, astrometric_error: float, cell_size_px: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], _F64Pair | None]:
        """Return cached per-band ``(bg_vars, zps, (err_e, err_n) | None)`` aligned with band visits."""
        var_zp = self._band_var_zp.get(band)
        if var_zp is None:
            var_zp = _visit_bg_variance_and_zp(work.survey_info.obstable, self.covering_by_band[band][1])
            self._band_var_zp[band] = var_zp
        if astrometric_error == 0.0:
            return var_zp[0], var_zp[1], None
        err_pair = self._band_astro.get(band)
        if err_pair is None:
            err_pair = cast(
                _F64Pair,
                draw_astrometric_error(
                    work.sampler,
                    self.covering_by_band[band][1],
                    self.grid.ra0,
                    self.grid.dec0,
                    pixel_scale=self.grid.native_pixel_scale,
                    astrometric_error=astrometric_error,
                    cell_size_px=cell_size_px,
                ),
            )
            self._band_astro[band] = err_pair
        return var_zp[0], var_zp[1], err_pair

    def update_detected_history(self, history: SceneHistory) -> None:
        """Incrementally mark newly archived detection ``obs_idx`` entries as excluded."""
        n_det = history.n_detections
        if n_det <= self.last_n_detections:
            return
        obs_vals, _ = history.detection_column_arrays(("obs_idx",))["obs_idx"]
        obs_to_bp = self._obs_to_band_pos
        for obs_id in obs_vals[self.last_n_detections :].tolist():
            hit = obs_to_bp.get(obs_id)
            if hit is not None:
                band, pos = hit
                self._excluded_by_band[band][pos] = True
                if pos < self._first_excluded_pos[band]:
                    self._first_excluded_pos[band] = pos
        self.last_n_detections = n_det

    def candidate_visits(self, band: str, cutoff_mjd: float) -> NDArray[np.int64]:
        """Return undetected covering visit indices in ``band`` strictly before ``cutoff_mjd``."""
        entry = self.covering_by_band.get(band)
        if entry is None:
            return _EMPTY_INT64
        band_times, band_obs = entry
        cut = int(np.searchsorted(band_times, cutoff_mjd, side="left"))
        if cut == 0:
            return _EMPTY_INT64
        if cut <= self._first_excluded_pos[band]:
            return band_obs[:cut]
        out = band_obs[:cut][~self._excluded_by_band[band][:cut]]
        out.flags.writeable = False
        return out


def _index_scene_transients(
    observations: pd.DataFrame,
    grid: SceneGrid,
    layout: tuple[int, int, int, int, int, int],
    covering: NDArray[np.int64],
) -> dict[int, _F64Triple]:
    """Index positive-flux covering transient rows by ``obs_idx`` in native pixel coordinates."""
    flux_all = observations["flux_perfect"].to_numpy(dtype=np.float64)
    pos_rows = np.flatnonzero(flux_all > 0.0)
    if pos_rows.size == 0:
        return {}
    obs_all = observations["obs_idx"].to_numpy(dtype=np.int64)
    obs_pos = obs_all[pos_rows]
    in_cov = _isin_sorted_int64(obs_pos, np.sort(covering))
    if not bool(np.any(in_cov)):
        return {}

    sel_rows = pos_rows[in_cov]
    sel_obs = obs_pos[in_cov]
    sel_flux = flux_all[sel_rows]
    sel_ra = observations["ra"].to_numpy(dtype=np.float64)[sel_rows]
    sel_dec = observations["dec"].to_numpy(dtype=np.float64)[sel_rows]
    x_e, y_n = sky_to_tangent(sel_ra, sel_dec, grid.ra0, grid.dec0)
    _, _, origin_i_nat, origin_j_nat, _, _ = layout
    native_scale = grid.native_pixel_scale
    i_c = x_e / native_scale - origin_i_nat
    j_c = y_n / native_scale - origin_j_nat

    order = np.argsort(sel_obs, kind="stable")
    s_obs = sel_obs[order]
    s_ic, s_jc, s_flux = i_c[order], j_c[order], sel_flux[order]
    starts, stops = _sorted_run_spans(s_obs)
    return {
        int(s_obs[st]): (s_ic[st:en], s_jc[st:en], s_flux[st:en])
        for st, en in zip(starts.tolist(), stops.tolist(), strict=True)
    }


def _add_visit_transients(
    img_v: NDArray[np.float64],
    transients: _F64Triple,
    psf: PSFModel,
    obs_idx: int,
    native_scale: float,
    *,
    half_width: int,
    canon_psf: NDArray[np.float64],
) -> None:
    """Add unit-normalized sub-pixel PSF stamps for visit transients into ``img_v`` in place."""
    ny_nat, nx_nat = img_v.shape
    i_coords, j_coords, fluxes = transients
    for ic, jc, flux in zip(i_coords.tolist(), j_coords.tolist(), fluxes.tolist(), strict=True):
        i0 = math.floor(ic + 0.5)
        j0 = math.floor(jc + 0.5)
        dj0, dj1 = max(0, j0 - half_width), min(ny_nat, j0 + half_width + 1)
        di0, di1 = max(0, i0 - half_width), min(nx_nat, i0 + half_width + 1)
        if dj0 >= dj1 or di0 >= di1:
            continue
        dx = (ic - i0) * native_scale
        dy = (jc - j0) * native_scale
        stamp = (
            canon_psf
            if dx == 0.0 and dy == 0.0
            else render_native_psf_stamp(
                psf, obs_idx, native_scale, half_width=half_width, center_offset=(dx, dy)
            )
        )
        img_v[dj0:dj1, di0:di1] += (
            flux
            * stamp[
                dj0 - (j0 - half_width) : dj1 - (j0 - half_width),
                di0 - (i0 - half_width) : di1 - (i0 - half_width),
            ]
        )


def _add_weighted_psf(
    sum_w_psf: NDArray[np.float64] | None,
    psf_half: int,
    canon_psf: NDArray[np.float64],
    half_v: int,
    weight: float,
) -> tuple[NDArray[np.float64], int]:
    """Add ``weight * canon_psf`` into ``sum_w_psf``, center-padding only when widening."""
    if sum_w_psf is None or psf_half < 0:
        return weight * canon_psf, half_v
    if half_v > psf_half:
        sum_w_psf = _center_pad_kernel(sum_w_psf, half_v)
        psf_half = half_v
    if half_v < psf_half:
        pad, size = psf_half - half_v, canon_psf.shape[0]
        sum_w_psf[pad : pad + size, pad : pad + size] += weight * canon_psf
    else:
        sum_w_psf += weight * canon_psf
    return sum_w_psf, psf_half


def _init_band_state(
    selected_arr: NDArray[np.int64],
    prev: _BandAccumulator | None,
    shape: tuple[int, int],
) -> tuple[_BandAccumState, NDArray[np.int64]]:
    """Return ``(state, delta_obs)`` extending strict-prefix ``prev`` or starting fresh."""
    if (
        prev is not None
        and selected_arr.size > prev.selected_obs_arr.size
        and np.array_equal(selected_arr[: prev.selected_obs_arr.size], prev.selected_obs_arr)
    ):
        state = _BandAccumState(
            selected_arr,
            prev.w_sum,
            prev.weights_raw,
            prev.sum_w_img,
            prev.sum_w2_var,
            prev.sum_w_psf,
            prev.psf_half,
            prev.sum_w_err_e,
            prev.sum_w_err_n,
            prev.sum_w_true_psf,
            prev.true_psf_half,
        )
        return state, selected_arr[prev.selected_obs_arr.size :]
    state = _BandAccumState(
        selected_arr,
        0.0,
        [],
        np.zeros(shape, dtype=np.float64),
        np.zeros(shape, dtype=np.float64),
        np.empty((0, 0), dtype=np.float64),
        -1,
        0.0,
        0.0,
    )
    return state, selected_arr


def _finalize_band_accumulator(
    state: _BandAccumState,
    cache: _SceneTemplateCache,
    astrometric_error: float,
    cell_size_px: int,
    psf_is_isotropic: bool,
    true_psf_is_isotropic: bool = False,
) -> _BandAccumulator:
    """Normalize running coadd state into a frozen ``Template`` and ``_BandAccumulator``."""
    grid = cache.grid
    _, _, origin_i_nat, origin_j_nat, _, _ = cache.layout
    w_sum = state.w_sum
    native_scale = grid.native_pixel_scale
    image = ImagePlane(
        np.asarray(state.sum_w_img / w_sum, dtype=np.float64),
        np.asarray(state.sum_w2_var / (w_sum * w_sum), dtype=np.float64),
        grid.ra0,
        grid.dec0,
        0.0,
        native_scale,
        origin_i_nat,
        origin_j_nat,
    )
    psf_kernel = np.asarray(state.sum_w_psf / float(state.sum_w_psf.sum()), dtype=np.float64)
    est_tpsf = TemplatePSF._from_trusted(psf_kernel, native_scale, is_isotropic=psf_is_isotropic)
    true_tpsf: TemplatePSF | None = None
    if state.sum_w_true_psf is not None:
        true_kernel = np.asarray(state.sum_w_true_psf / float(state.sum_w_true_psf.sum()), dtype=np.float64)
        true_tpsf = TemplatePSF._from_trusted(true_kernel, native_scale, is_isotropic=true_psf_is_isotropic)
    err_tmpl = (
        (0.0, 0.0) if astrometric_error == 0.0 else (state.sum_w_err_e / w_sum, state.sum_w_err_n / w_sum)
    )
    template = Template._from_trusted(
        image,
        est_tpsf,
        1.0 / w_sum,
        err_tmpl,
        tuple(state.selected_obs_arr.tolist()),
        tuple(w / w_sum for w in state.weights_raw),
        astrometric_error,
        cell_size_px,
        true_psf=true_tpsf,
    )
    return _BandAccumulator(
        state.selected_obs_arr,
        w_sum,
        state.weights_raw,
        state.sum_w_img,
        state.sum_w2_var,
        state.sum_w_psf,
        state.psf_half,
        state.sum_w_err_e,
        state.sum_w_err_n,
        state.sum_w_true_psf,
        state.true_psf_half,
        template=template,
    )


def _accumulate_visit_psfs(
    state: _BandAccumState,
    psf: PSFModel,
    psf_est: PSFModel,
    obs_idx: int,
    native_scale: float,
    true_canon_v: NDArray[np.float64],
    true_half_v: int,
    weight: float,
) -> None:
    """Update estimated and (when distinct) true PSF coadd sums for a single visit."""
    if psf_est is not psf:
        est_half_v = psf_native_half_width(psf_est, obs_idx, rotation=0.0)
        est_canon_v = render_native_psf_stamp(
            psf_est, obs_idx, native_scale, half_width=est_half_v, rotation=0.0
        )
        state.sum_w_psf, state.psf_half = _add_weighted_psf(
            state.sum_w_psf, state.psf_half, est_canon_v, est_half_v, weight
        )
        state.sum_w_true_psf, state.true_psf_half = _add_weighted_psf(
            state.sum_w_true_psf, state.true_psf_half, true_canon_v, true_half_v, weight
        )
    else:
        state.sum_w_psf, state.psf_half = _add_weighted_psf(
            state.sum_w_psf, state.psf_half, true_canon_v, true_half_v, weight
        )


def _accumulate_coadd_visits(
    work: Workspace,
    cache: _SceneTemplateCache,
    band: str,
    selected_arr: NDArray[np.int64],
    prev: _BandAccumulator | None,
    *,
    astrometric_error: float,
    cell_size_px: int,
) -> _BandAccumulator:
    """Extend a strict-prefix ``_BandAccumulator`` or rebuild from scratch for ``selected_arr``."""
    grid, layout = cache.grid, cache.layout
    native_scale = grid.native_pixel_scale
    state, delta = _init_band_state(selected_arr, prev, (layout[0], layout[1]))

    band_bg_vars, band_zps, band_err = cache.band_metadata(work, band, astrometric_error, cell_size_px)
    delta_list = delta.tolist()
    delta_pos = [cache.obs_order_by_band[band][o] for o in delta_list]
    if not all((bg := float(band_bg_vars[p])) > 0.0 and math.isfinite(bg) for p in delta_pos):
        raise ValueError("CoaddTemplates requires strictly positive finite visit background variance.")

    psf, static_light = work["psf"], work["static_light"]
    psf_est = psf.estimated
    track_true = psf_est is not psf
    static_fft = None if static_light is None else static_light.fourier(band)
    for obs_idx, pos in zip(delta_list, delta_pos, strict=True):
        bg_v, zp_v = float(band_bg_vars[pos]), float(band_zps[pos])
        w_v = 1.0 / bg_v
        true_half_v = psf_native_half_width(psf, obs_idx, rotation=0.0)
        true_canon_v = render_native_psf_stamp(
            psf, obs_idx, native_scale, half_width=true_half_v, rotation=0.0
        )
        img_v = _convolve_static_light_native(static_fft, psf, obs_idx, grid, layout)
        transients_v = cache.transients_by_obs.get(obs_idx)
        if transients_v is not None:
            _add_visit_transients(
                img_v,
                transients_v,
                psf,
                obs_idx,
                native_scale,
                half_width=true_half_v,
                canon_psf=true_canon_v,
            )
        var_v = bg_v + np.maximum(img_v, 0.0) * zp_v
        z_v = _draw_visit_unit_noise_grid(
            work.sampler,
            obs_idx,
            ra0=grid.ra0,
            dec0=grid.dec0,
            rotation=0.0,
            pixel_scale=native_scale,
            rel_i_2d=cache.rel_i_2d,
            rel_j_2d=cache.rel_j_2d,
            stream=TEMPLATE_NOISE_STREAM,
        )

        state.w_sum += w_v
        state.weights_raw.append(w_v)
        state.sum_w_img += w_v * (img_v + np.sqrt(var_v) * z_v)
        state.sum_w2_var += (w_v * w_v) * var_v
        _accumulate_visit_psfs(state, psf, psf_est, obs_idx, native_scale, true_canon_v, true_half_v, w_v)
        if band_err is not None:
            state.sum_w_err_e += w_v * float(band_err[0][pos])
            state.sum_w_err_n += w_v * float(band_err[1][pos])

    return _finalize_band_accumulator(
        state,
        cache,
        astrometric_error,
        cell_size_px,
        psf_est.is_isotropic,
        psf.is_isotropic if track_true else False,
    )


class CoaddTemplates(TemplatesStage):
    """Lazy per-visit stage building inverse-variance-weighted coadd templates.

    Selects undetected visits covering the scene strictly earlier than the active
    visit epoch, accumulates each visit's expected native image plus keyed visit
    noise weighted by inverse background variance ``w_v = 1 / bg_var_v``, and
    caches running unnormalized sums per band in a private ``scene``-lifetime
    workspace product for :math:`O(V)` incremental updates. Forward pixels use
    the true ``psf``; ``Template.psf`` stores the weighted ``psf.estimated``
    stamp, and ``Template.true_psf`` is ``None`` when ``psf.estimated is psf``
    or otherwise the weighted true ``psf`` stamp.

    Survey-specific subclasses override ``_select_visits(candidate_obs_idx, work)``
    to apply seeing, transparency, or release-calendar cuts while inheriting the
    same scene cache, noise keying, and incremental accumulator.

    Parameters
    ----------
    min_visits : int, default 1
        Minimum number of selected visits required to emit a :class:`Template`;
        fewer visits cause ``work["template"]`` to be set to ``None``. Must be
        a non-boolean integer ``>= 1``.
    astrometric_error : float, default 0.0
        Per-axis RMS astrometric error [arcsec] drawn per visit and detector cell
        when accumulating ``Template.err_tmpl``. Defaults to ``0.0`` (survey-neutral);
        must be finite and ``>= 0.0``.
    cell_size_px : int, default 4000
        Square boresight-centered detector-cell width [pixels] used for keyed
        astrometric error draws. Must be a non-boolean integer ``>= 1``.

    Attributes
    ----------
    scope : {'visit'}
        Executes per visit.
    on_demand : bool
        ``True``; runs only when a downstream stage reads ``"template"``.
    reads : tuple of str
        ``("components", "psf", "static_light", "history", "_coadd_template_cache")``.
    writes : tuple of (str or ProductSpec)
        ``("template", ProductSpec("_coadd_template_cache", lifetime="scene"))``.
    """

    scope: StageScope = "visit"
    on_demand: bool = True
    reads: tuple[str, ...] = ("components", "psf", "static_light", "history", _COADD_CACHE_PRODUCT)
    writes: tuple[str | ProductSpec, ...] = (
        "template",
        ProductSpec(_COADD_CACHE_PRODUCT, lifetime="scene"),
    )

    def __init__(
        self,
        *,
        min_visits: int = 1,
        astrometric_error: float = 0.0,
        cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
    ) -> None:
        self.min_visits: int = require_int(min_visits, name="min_visits", min_val=1)
        self.astrometric_error: float = require_float(
            astrometric_error, name="astrometric_error", min_val=0.0, strict_min=False
        )
        self.cell_size_px: int = require_int(cell_size_px, name="cell_size_px", min_val=1)

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate that ``survey_info.obstable`` supports coadd template assembly.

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
            If ``survey_info.obstable`` is empty, lacks uniform ``pixel_scale`` or valid
            PSF width metadata, lacks valid ``filter`` or finite ``time`` columns, lacks a
            finite strictly positive ``radius`` [deg], or fails pixel-variance validation.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        obstable = survey_info.obstable
        survey_name = survey_info.survey_name
        _survey_grid_summary(obstable, survey_name=survey_name)
        _unique_obstable_filters(obstable, survey_name=survey_name)
        _validate_obstable_float_col(obstable, "time", survey_name=survey_name, required=True)
        require_float(
            obstable.radius,
            name=f"Survey '{survey_name}' ObsTable 'radius'",
            min_val=0.0,
            strict_min=True,
            exc_type=CompatibilityError,
        )
        check_pixel_variance_compatibility(obstable, survey_name=survey_name)

    def _select_visits(self, candidate_obs_idx: NDArray[np.int64], work: Workspace) -> NDArray[np.int64]:
        """Select template visit indices from chronological undetected ``candidate_obs_idx``."""
        _ = work
        return candidate_obs_idx

    def _try_cached_template(
        self, cache: _SceneTemplateCache, visit: VisitContext, work: Workspace
    ) -> tuple[bool, Template | None]:
        """Return ``(True, cached_template)`` on a subclass fast-path hit, else ``(False, None)``."""
        _ = (cache, visit, work)
        return False, None

    def run(self, work: Workspace) -> None:
        """Build or incrementally extend the band's coadd :class:`Template` on ``work["template"]``.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace with an active visit supplying ``components``, ``psf``,
            ``static_light``, ``history``, ``survey_info``, ``sampler``, and ``image_cutout_size``.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None`` or ``survey_info.obstable`` lacks valid grid
            metadata when ``static_light`` is ``None``.
        ValueError
            If ``survey_info.obstable`` has invalid pixel-variance metadata for the
            band's covering visits or any selected visit has non-positive or non-finite
            background pixel variance when invoked without prior :meth:`check_compatibility`.
        """
        visit = work.visit
        if visit is None:
            raise CompatibilityError("CoaddTemplates requires an active visit context (work.visit is None).")
        cache = work[_COADD_CACHE_PRODUCT]
        if cache is None:
            cache = _SceneTemplateCache.from_workspace(work)
            work[_COADD_CACHE_PRODUCT] = cache

        band = visit.filter
        cache.update_detected_history(work["history"])
        hit, cached_tmpl = self._try_cached_template(cache, visit, work)
        if hit:
            work["template"] = cached_tmpl
            return
        cutoff_mjd = cache.visit_time(band, visit.obs_idx, fallback=visit.mjd)
        candidates = cache.candidate_visits(band, cutoff_mjd)
        selected = self._select_visits(candidates, work)
        if selected is candidates:
            selected_arr = selected
        elif len(selected) < self.min_visits:
            selected_arr = _EMPTY_INT64
        else:
            order_map = cache.obs_order_by_band[band]
            raw_obs = np.asarray(selected, dtype=np.int64).tolist()
            selected_arr = np.array(sorted(dict.fromkeys(raw_obs), key=order_map.__getitem__), dtype=np.int64)
            selected_arr.flags.writeable = False

        if selected_arr.size < self.min_visits:
            work["template"] = None
            return

        prev = cache.accumulators.get(band)
        if (
            prev is not None
            and selected_arr.size == prev.selected_obs_arr.size
            and np.array_equal(selected_arr, prev.selected_obs_arr)
        ):
            work["template"] = prev.template
            return

        acc = _accumulate_coadd_visits(
            work,
            cache,
            band,
            selected_arr,
            prev,
            astrometric_error=self.astrometric_error,
            cell_size_px=self.cell_size_px,
        )
        cache.accumulators[band] = acc
        work["template"] = acc.template
