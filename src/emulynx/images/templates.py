"""Template containers and native-scale PSF rendering and decimation helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from .._validation import coerce_float64_array, require_float, require_int
from ..exceptions import CompatibilityError
from ..stages import StageScope, TemplatesStage
from ..workspace import ProductSpec, PSFGridSpec, PSFModel, Workspace
from .grid import (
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
_PIXEL_SCALE_RTOL: float = 1e-12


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
    TypeError
        If ``pixel_scale`` is boolean or non-numeric.
    ValueError
        If ``kernel`` is not 2D square odd-sized, contains booleans or non-finite values,
        does not sum to ``1.0`` within ``1e-9``, or if ``pixel_scale`` is non-positive
        or non-finite.
    """

    kernel: NDArray[np.float64]
    pixel_scale: float

    def __post_init__(self) -> None:
        _set = object.__setattr__
        kernel_arr = np.array(coerce_float64_array(self.kernel, name="kernel"), dtype=np.float64, copy=True)
        if (
            kernel_arr.ndim != 2
            or kernel_arr.shape[0] != kernel_arr.shape[1]
            or kernel_arr.shape[0] < 1
            or kernel_arr.shape[0] % 2 == 0
        ):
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
            self.image.pixel_scale, self.psf.pixel_scale, rel_tol=_PIXEL_SCALE_RTOL, abs_tol=0.0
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
        if isinstance(self.err_tmpl, str | bytes) or len(self.err_tmpl) != 2:
            raise ValueError("err_tmpl must be a 2-tuple (d_east_arcsec, d_north_arcsec).")
        _set(
            self,
            "err_tmpl",
            (
                require_float(self.err_tmpl[0], name="err_tmpl[0]"),
                require_float(self.err_tmpl[1], name="err_tmpl[1]"),
            ),
        )
        if isinstance(self.obs_indices, str | bytes) or isinstance(self.weights, str | bytes):
            raise ValueError("obs_indices and weights must be tuples of indices and positive floats.")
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
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Rendered PSF stamp for obs_idx={obs_idx} has invalid sum {total}.")
    return np.asarray(stamp / total, dtype=np.float64)


def _center_pad_kernel(kernel: NDArray[np.float64], target_half: int) -> NDArray[np.float64]:
    """Center-pad an odd square kernel into shape ``(2*target_half + 1, 2*target_half + 1)``."""
    cur_size = kernel.shape[0]
    cur_half = (cur_size - 1) // 2
    if target_half == cur_half:
        return kernel
    if target_half < cur_half:
        raise ValueError(
            f"Cannot shrink kernel of half-width {cur_half} to smaller target_half {target_half}."
        )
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
        ValueError
            If the rendered native PSF stamp is non-finite or non-positive.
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
