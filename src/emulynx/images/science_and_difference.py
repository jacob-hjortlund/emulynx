"""Survey-neutral ``ScienceAndDifference`` visit stage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .._validation import require_float, require_int
from ..exceptions import CompatibilityError
from ..sampler import _read_obstable_floats, rotate_tangent_to_frame, sky_to_tangent, tangent_to_sky
from ..stages import ProductSpec, ScienceAndDifferenceStage, StageScope, _validate_obstable_float_col
from ._diffim import fit_alard_lupton_kernel, subtract_and_decorrelate
from ._resample import lanczos3_resample, lanczos3_resample_with_variance
from ._scene_index import PointSourceTriples, index_scene_point_sources
from ._science import build_science_image, synthesize_science_noiseless
from .astrometry import DEFAULT_DETECTOR_CELL_PX, draw_astrometric_error, draw_flux_scale_error
from .grid import (
    DECORR_BORDER_PX,
    MAX_ALARD_LUPTON_HALF_WIDTH_PX,
    ImagePlane,
    SceneGrid,
    _survey_grid_summary,
    scene_grid_for,
    visit_plane_layout,
)
from .noise import check_pixel_variance_compatibility
from .psf import render_native_psf_stamp, rotate_psf_kernel

if TYPE_CHECKING:
    from lightcurvelynx.survey_info import SurveyInfo

    from ..workspace import PSFModel, Workspace
    from .templates import Template

__all__ = [
    "ScienceAndDifference",
]

_SCIENCE_DIFF_CACHE_PRODUCT: str = "_science_diff_cache"
_MAX_ALARD_KERNEL_SIZE: int = 2 * MAX_ALARD_LUPTON_HALF_WIDTH_PX + 1
_MAX_FLUX_SCALE_ERROR: float = 0.1


def _require_bool(val: Any, *, name: str) -> bool:
    """Validate a strict Python ``bool`` scalar."""
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}.")
    return val


def _validate_odd_int(val: Any, *, name: str, min_val: int, max_val: int | None = None) -> int:
    """Validate a strict non-boolean odd integer within optional inclusive bounds."""
    ival = require_int(val, name=name, min_val=min_val, max_val=max_val)
    if ival % 2 == 0:
        raise ValueError(f"{name} must be odd, got {ival}.")
    return ival


def _validate_alard_sequences(
    deg_gauss: Sequence[int],
    sig_gauss: Sequence[float],
    gauss_beta: float,
) -> tuple[tuple[int, ...], tuple[float, ...], float]:
    """Validate Alard-Lupton degree tuple, sigma tuple, and geometric ratio ``gauss_beta``."""
    if isinstance(deg_gauss, str | bytes | bytearray | Mapping) or not isinstance(deg_gauss, Sequence):
        raise ValueError(f"alard_deg_gauss must be a sequence of ints, got {type(deg_gauss).__name__}.")
    if isinstance(sig_gauss, str | bytes | bytearray | Mapping) or not isinstance(sig_gauss, Sequence):
        raise ValueError(f"alard_sig_gauss must be a sequence of floats, got {type(sig_gauss).__name__}.")
    deg_tuple = tuple(require_int(d, name="alard_deg_gauss element", min_val=0) for d in deg_gauss)
    if not deg_tuple:
        raise ValueError("alard_deg_gauss must be non-empty.")
    sig_tuple = tuple(
        require_float(s, name="alard_sig_gauss element", min_val=0.0, strict_min=True, allow_inf=False)
        for s in sig_gauss
    )
    if len(sig_tuple) != len(deg_tuple):
        raise ValueError(
            f"alard_sig_gauss length ({len(sig_tuple)}) must match alard_deg_gauss ({len(deg_tuple)})."
        )
    if any(b <= a for a, b in zip(sig_tuple, sig_tuple[1:], strict=False)):
        raise ValueError("alard_sig_gauss must be strictly increasing.")
    min_beta = 1.0 if len(deg_tuple) > 1 else 0.0
    beta = require_float(
        gauss_beta, name="alard_gauss_beta", min_val=min_beta, strict_min=True, allow_inf=False
    )
    return deg_tuple, sig_tuple, beta


@dataclass(frozen=True)
class _SceneScienceDiffCache:
    """Scene-lifetime cache holding scene grid, component coordinates, and point-source index."""

    scene_grid: SceneGrid
    comp_ra: NDArray[np.float64]
    comp_dec: NDArray[np.float64]
    point_sources_by_obs: dict[int, PointSourceTriples]


def _get_or_build_cache(work: Workspace) -> _SceneScienceDiffCache:
    """Fetch or populate the private scene-lifetime cache for ``ScienceAndDifference``."""
    cache: _SceneScienceDiffCache | None = work[_SCIENCE_DIFF_CACHE_PRODUCT]
    if cache is not None:
        return cache
    static_light = work["static_light"]
    scene_grid = scene_grid_for(work) if static_light is None else static_light.grid
    components = work["components"]
    comp_ra = components.components["ra"].to_numpy(dtype=np.float64, copy=True)
    comp_dec = components.components["dec"].to_numpy(dtype=np.float64, copy=True)
    comp_ra.flags.writeable = False
    comp_dec.flags.writeable = False
    point_sources_by_obs = index_scene_point_sources(components.observations, scene_grid)
    cache = _SceneScienceDiffCache(
        scene_grid=scene_grid,
        comp_ra=comp_ra,
        comp_dec=comp_dec,
        point_sources_by_obs=point_sources_by_obs,
    )
    work[_SCIENCE_DIFF_CACHE_PRODUCT] = cache
    return cache


def _visit_pixel_coords(
    ra_v: float,
    dec_v: float,
    scene_grid: SceneGrid,
    ny: int,
    nx: int,
    origin_i: int,
    origin_j: int,
    pixel_scale: float,
    rotation: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute visit pixel sky coordinates and scene tangent-plane offsets once per visit."""
    x_vec = (origin_i + np.arange(nx, dtype=np.float64)) * pixel_scale
    y_vec = (origin_j + np.arange(ny, dtype=np.float64)) * pixel_scale
    x_f, y_f = np.meshgrid(x_vec, y_vec, indexing="xy")
    x_e_v, y_n_v = (x_f, y_f) if rotation == 0.0 else rotate_tangent_to_frame(x_f, y_f, -rotation)
    ra_grid, dec_grid = tangent_to_sky(x_e_v, y_n_v, ra_v, dec_v)
    x_e_scene, y_n_scene = sky_to_tangent(ra_grid, dec_grid, scene_grid.ra0, scene_grid.dec0)
    return x_e_scene, y_n_scene, ra_grid, dec_grid


def _warp_template(
    template: Template,
    x_e_scene: NDArray[np.float64],
    y_n_scene: NDArray[np.float64],
    ra_grid: NDArray[np.float64],
    dec_grid: NDArray[np.float64],
    scene_grid: SceneGrid,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lanczos3-warp template image and variance onto the visit grid honoring ``+err_tmpl``."""
    tmpl_plane = template.image
    if (tmpl_plane.ra0, tmpl_plane.dec0) == (scene_grid.ra0, scene_grid.dec0):
        x_t, y_t = x_e_scene, y_n_scene
    else:
        x_t, y_t = sky_to_tangent(ra_grid, dec_grid, tmpl_plane.ra0, tmpl_plane.dec0)
    err_e, err_n = template.err_tmpl
    i_tmpl = (x_t - err_e) / tmpl_plane.pixel_scale - tmpl_plane.origin_i
    j_tmpl = (y_t - err_n) / tmpl_plane.pixel_scale - tmpl_plane.origin_j
    if template.mean_variance == 0.0:
        warped_data = lanczos3_resample(tmpl_plane.data, j_tmpl, i_tmpl)
        warped_var = np.zeros(warped_data.shape, dtype=np.float64)
        warped_var.flags.writeable = False
        return warped_data, warped_var
    assert tmpl_plane.variance is not None
    return lanczos3_resample_with_variance(tmpl_plane.data, tmpl_plane.variance, j_tmpl, i_tmpl)


def _wrap_plane(
    data: NDArray[np.float64],
    variance: NDArray[np.float64],
    *,
    ra0: float,
    dec0: float,
    rotation: float,
    pixel_scale: float,
    origin_i: int,
    origin_j: int,
    bg_variance: float,
    valid_bounds: tuple[int, int, int, int],
) -> ImagePlane:
    """Wrap read-only image and variance arrays into a visit ``ImagePlane``."""
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=ra0,
        dec0=dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=origin_i,
        origin_j=origin_j,
        bg_variance=bg_variance,
        valid_bounds=valid_bounds,
    )


class ScienceAndDifference(ScienceAndDifferenceStage):
    """Survey-neutral lazy per-visit science-image and Alard-Lupton differencing stage.

    Synthesizes the noise-free visit science image by blending ``static_light`` and
    positive-flux point sources in oversampled Fourier space prior to PSF convolution,
    quintic B-spline resampling with forward astrometric offset ``+err_sci``, and
    pixel-keyed Gaussian noise addition. Warps ``work["template"]`` onto the exact
    same rotated visit pixel lattice via 6-tap Lanczos3 (with normalized ``L3^2``
    variance propagation, short-circuiting to exact zeros when
    ``template.mean_variance == 0.0``), fits a spatially constant Alard-Lupton
    matching kernel, applies optional keyed flux-scale error and LSST Fourier noise
    decorrelation, and writes aligned ``(science_image, warped_template,
    difference_image)`` planes sharing constant ``valid_bounds``.

    When ``work["template"]`` is ``None``, writes ``None`` to all three image products.

    Parameters
    ----------
    alard_deg_gauss : sequence of int, default (4, 2, 2)
        Non-empty sequence of non-negative polynomial degrees per Gaussian basis component.
    alard_sig_gauss : sequence of float, default (0.7, 1.5, 3.0)
        Strictly increasing positive fallback Gaussian sigmas [px] matching
        ``len(alard_deg_gauss)`` when template and science PSF widths are equal.
    alard_gauss_beta : float, default 2.0
        Geometric ratio between consecutive dynamic basis sigmas (``> 1.0`` when
        ``len(alard_deg_gauss) > 1``, else ``> 0.0``).
    alard_min_sig : float, default 0.7
        Minimum dynamic Gaussian sigma [px] for normal convolution (``> 0.0``).
    alard_min_sig_deconv : float, default 0.4
        Minimum dynamic Gaussian sigma [px] for deconvolution (``> 0.0``).
    kernel_size_fwhm_scaling : float, default 6.0
        Multiplier on the widest basis sigma determining odd kernel width (``> 0.0``).
    kernel_size_min : int, default 21
        Minimum odd matching-kernel width [px] (``>= 3``).
    kernel_size_max : int, default 35
        Maximum odd matching-kernel width [px] (``>= kernel_size_min`` and ``<= 35``).
    astrometric_error : float, default 0.0
        Per-axis RMS keyed science astrometric error [arcsec] (``>= 0.0``).
    flux_scale_error : float, default 0.0
        Fractional RMS keyed multiplicative flux-scale error in ``[0.0, 0.1]``.
    cell_size_px : int, default 4000
        Square boresight-centered detector-cell width [px] for keyed error draws (``>= 1``).
    do_decorrelation : bool, default False
        Whether to apply spatially constant LSST Fourier noise decorrelation when
        ``template.mean_variance > 0.0``.
    match_estimated_psf : bool, default False
        If ``True``, fit the Alard-Lupton kernel between ``(template.psf, psf.estimated)``;
        otherwise match ``(template.true_psf or template.psf, psf)``.

    Attributes
    ----------
    scope : {'visit'}
        Executes per visit.
    on_demand : bool
        ``True``; runs only when a downstream stage reads an output image product.
    reads : tuple of str
        ``("components", "psf", "static_light", "template", "_science_diff_cache")``.
    writes : tuple of (str or ProductSpec)
        ``("science_image", "warped_template", "difference_image",
        ProductSpec("_science_diff_cache", lifetime="scene"))``.
    """

    scope: StageScope = "visit"
    on_demand: bool = True
    reads: tuple[str, ...] = ("components", "psf", "static_light", "template", _SCIENCE_DIFF_CACHE_PRODUCT)
    writes: tuple[str | ProductSpec, ...] = (
        "science_image",
        "warped_template",
        "difference_image",
        ProductSpec(_SCIENCE_DIFF_CACHE_PRODUCT, lifetime="scene"),
    )

    def __init__(
        self,
        *,
        alard_deg_gauss: Sequence[int] = (4, 2, 2),
        alard_sig_gauss: Sequence[float] = (0.7, 1.5, 3.0),
        alard_gauss_beta: float = 2.0,
        alard_min_sig: float = 0.7,
        alard_min_sig_deconv: float = 0.4,
        kernel_size_fwhm_scaling: float = 6.0,
        kernel_size_min: int = 21,
        kernel_size_max: int = _MAX_ALARD_KERNEL_SIZE,
        astrometric_error: float = 0.0,
        flux_scale_error: float = 0.0,
        cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
        do_decorrelation: bool = False,
        match_estimated_psf: bool = False,
    ) -> None:
        deg_tuple, sig_tuple, beta = _validate_alard_sequences(
            alard_deg_gauss, alard_sig_gauss, alard_gauss_beta
        )
        kmin = _validate_odd_int(kernel_size_min, name="kernel_size_min", min_val=3)
        kmax = _validate_odd_int(
            kernel_size_max, name="kernel_size_max", min_val=kmin, max_val=_MAX_ALARD_KERNEL_SIZE
        )
        self._alard_deg_gauss: tuple[int, ...] = deg_tuple
        self._alard_sig_gauss: tuple[float, ...] = sig_tuple
        self._alard_gauss_beta: float = beta
        self._alard_min_sig: float = require_float(
            alard_min_sig, name="alard_min_sig", min_val=0.0, strict_min=True, allow_inf=False
        )
        self._alard_min_sig_deconv: float = require_float(
            alard_min_sig_deconv, name="alard_min_sig_deconv", min_val=0.0, strict_min=True, allow_inf=False
        )
        self._kernel_size_fwhm_scaling: float = require_float(
            kernel_size_fwhm_scaling,
            name="kernel_size_fwhm_scaling",
            min_val=0.0,
            strict_min=True,
            allow_inf=False,
        )
        self._kernel_size_min: int = kmin
        self._kernel_size_max: int = kmax
        self._astrometric_error: float = require_float(
            astrometric_error, name="astrometric_error", min_val=0.0, strict_min=False, allow_inf=False
        )
        self._flux_scale_error: float = require_float(
            flux_scale_error,
            name="flux_scale_error",
            min_val=0.0,
            max_val=_MAX_FLUX_SCALE_ERROR,
            strict_min=False,
            allow_inf=False,
        )
        self._cell_size_px: int = require_int(cell_size_px, name="cell_size_px", min_val=1)
        self._do_decorrelation: bool = _require_bool(do_decorrelation, name="do_decorrelation")
        self._match_estimated_psf: bool = _require_bool(match_estimated_psf, name="match_estimated_psf")

    @property
    def alard_deg_gauss(self) -> tuple[int, ...]:
        """Return polynomial degree per Gaussian Alard-Lupton basis component."""
        return self._alard_deg_gauss

    @property
    def alard_sig_gauss(self) -> tuple[float, ...]:
        """Return fallback Gaussian sigmas [px] when template and science PSF widths match."""
        return self._alard_sig_gauss

    @property
    def alard_gauss_beta(self) -> float:
        """Return geometric ratio between consecutive dynamic basis sigmas."""
        return self._alard_gauss_beta

    @property
    def alard_min_sig(self) -> float:
        """Return minimum dynamic Gaussian sigma [px] for normal convolution."""
        return self._alard_min_sig

    @property
    def alard_min_sig_deconv(self) -> float:
        """Return minimum dynamic Gaussian sigma [px] for deconvolution."""
        return self._alard_min_sig_deconv

    @property
    def kernel_size_fwhm_scaling(self) -> float:
        """Return multiplier on widest basis sigma controlling odd kernel size."""
        return self._kernel_size_fwhm_scaling

    @property
    def kernel_size_min(self) -> int:
        """Return minimum odd Alard-Lupton kernel width [px]."""
        return self._kernel_size_min

    @property
    def kernel_size_max(self) -> int:
        """Return maximum odd Alard-Lupton kernel width [px]."""
        return self._kernel_size_max

    @property
    def astrometric_error(self) -> float:
        """Return per-axis RMS keyed science astrometric error [arcsec]."""
        return self._astrometric_error

    @property
    def flux_scale_error(self) -> float:
        """Return fractional RMS keyed multiplicative flux-scale error."""
        return self._flux_scale_error

    @property
    def cell_size_px(self) -> int:
        """Return square boresight-centered detector-cell width [px]."""
        return self._cell_size_px

    @property
    def do_decorrelation(self) -> bool:
        """Return whether Fourier noise decorrelation is enabled when ``t > 0``."""
        return self._do_decorrelation

    @property
    def match_estimated_psf(self) -> bool:
        """Return whether kernel fitting uses estimated PSFs rather than true PSFs."""
        return self._match_estimated_psf

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate uniform pixel scale, pointing columns, optional rotation, and pixel variance.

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
            If ``survey_info.obstable`` is empty, lacks uniform ``pixel_scale``, valid
            PSF width metadata, finite ``ra`` / in-range ``dec``, optional finite
            ``rotation``, or valid strictly positive pixel background variance metadata.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        obstable = survey_info.obstable
        survey_name = survey_info.survey_name
        _survey_grid_summary(obstable, survey_name=survey_name)
        _validate_obstable_float_col(obstable, "ra", survey_name=survey_name, required=True)
        _validate_obstable_float_col(
            obstable, "dec", survey_name=survey_name, required=True, min_val=-90.0, max_val=90.0
        )
        _validate_obstable_float_col(obstable, "rotation", survey_name=survey_name, required=False)
        check_pixel_variance_compatibility(obstable, survey_name=survey_name)

    def _select_and_fit_kernel(
        self,
        template: Template,
        psf: PSFModel,
        obs_idx: int,
        pixel_scale: float,
        rotation: float,
    ) -> NDArray[np.float64]:
        """Select true or estimated PSF pair, align template PSF, and fit AL kernel."""
        if self._match_estimated_psf:
            sel_tpsf = template.psf
            sel_spsf = psf.estimated
        else:
            sel_tpsf = template.psf if template.true_psf is None else template.true_psf
            sel_spsf = psf
        tmpl_psf_kernel = (
            sel_tpsf.kernel
            if sel_tpsf.is_isotropic or (rotation % 360.0) == 0.0
            else rotate_psf_kernel(sel_tpsf.kernel, rotation)
        )
        sci_psf_kernel = render_native_psf_stamp(sel_spsf, obs_idx, pixel_scale, rotation=rotation)
        return fit_alard_lupton_kernel(
            tmpl_psf_kernel,
            sci_psf_kernel,
            deg_gauss=self._alard_deg_gauss,
            sig_gauss=self._alard_sig_gauss,
            gauss_beta=self._alard_gauss_beta,
            min_sig=self._alard_min_sig,
            min_sig_deconv=self._alard_min_sig_deconv,
            fwhm_scaling=self._kernel_size_fwhm_scaling,
            kernel_size_min=self._kernel_size_min,
            kernel_size_max=self._kernel_size_max,
        )

    def _draw_visit_errors(
        self, work: Workspace, obs_idx: int, scene_grid: SceneGrid, pixel_scale: float
    ) -> tuple[tuple[float, float], float]:
        """Draw keyed science astrometric and multiplicative flux-scale errors at scene center."""
        raw_err = draw_astrometric_error(
            work.sampler,
            obs_idx,
            scene_grid.ra0,
            scene_grid.dec0,
            pixel_scale=pixel_scale,
            astrometric_error=self._astrometric_error,
            cell_size_px=self._cell_size_px,
        )
        flux_scale = float(
            draw_flux_scale_error(
                work.sampler,
                obs_idx,
                scene_grid.ra0,
                scene_grid.dec0,
                pixel_scale=pixel_scale,
                flux_scale_error=self._flux_scale_error,
                cell_size_px=self._cell_size_px,
            )
        )
        return (float(raw_err[0]), float(raw_err[1])), flux_scale

    def run(self, work: Workspace) -> None:
        """Synthesize aligned science, warped-template, and difference image planes.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace with an active visit supplying ``components``, ``psf``,
            ``static_light``, ``template``, ``survey_info``, ``sampler``, and
            ``image_cutout_size``.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None``.
        """
        visit = work.visit
        if visit is None:
            raise CompatibilityError(
                "ScienceAndDifference requires an active visit context (work.visit is None)."
            )
        template = work["template"]
        if template is None:
            work["science_image"] = work["warped_template"] = work["difference_image"] = None
            return

        cache = _get_or_build_cache(work)
        scene_grid, obs_idx = cache.scene_grid, visit.obs_idx
        obstable = work.survey_info.obstable
        ra_v = float(_read_obstable_floats(obstable, "ra", [obs_idx])[0])
        dec_v = float(_read_obstable_floats(obstable, "dec", [obs_idx])[0])
        rotation, pixel_scale = visit.rotation, visit.pixel_scale
        border_px = (self._kernel_size_max // 2) + (DECORR_BORDER_PX if self._do_decorrelation else 0)
        ny, nx, origin_i, origin_j = visit_plane_layout(
            work.sampler,
            obs_idx,
            cache.comp_ra,
            cache.comp_dec,
            rotation=rotation,
            pixel_scale=pixel_scale,
            image_cutout_size=work.image_cutout_size,
            filter_border_px=border_px,
        )
        valid_bounds = (border_px, ny - border_px, border_px, nx - border_px)
        x_e, y_n, ra_grid, dec_grid = _visit_pixel_coords(
            ra_v, dec_v, scene_grid, ny, nx, origin_i, origin_j, pixel_scale, rotation
        )
        err_sci, flux_scale = self._draw_visit_errors(work, obs_idx, scene_grid, pixel_scale)
        psf = work["psf"]
        sci_noiseless = synthesize_science_noiseless(
            scene_grid,
            work["static_light"],
            psf,
            obs_idx,
            visit.filter,
            cache.point_sources_by_obs.get(obs_idx),
            x_e,
            y_n,
            err_sci,
        )
        plane_kw: dict[str, Any] = {
            "ra0": ra_v,
            "dec0": dec_v,
            "rotation": rotation,
            "pixel_scale": pixel_scale,
            "origin_i": origin_i,
            "origin_j": origin_j,
            "valid_bounds": valid_bounds,
        }
        science_image = build_science_image(
            work.sampler, obs_idx, science_noiseless=sci_noiseless, **plane_kw
        )
        assert science_image.variance is not None and science_image.bg_variance is not None
        warped_data, warped_var = _warp_template(template, x_e, y_n, ra_grid, dec_grid, scene_grid)
        kernel = self._select_and_fit_kernel(template, psf, obs_idx, pixel_scale, rotation)
        diff_data, diff_var, diff_bg_var = subtract_and_decorrelate(
            science_image.data,
            science_image.variance,
            science_image.bg_variance,
            warped_data,
            warped_var,
            template.mean_variance,
            kernel,
            flux_scale=flux_scale,
            do_decorrelation=self._do_decorrelation,
        )
        work["science_image"] = science_image
        work["warped_template"] = _wrap_plane(
            warped_data, warped_var, bg_variance=template.mean_variance, **plane_kw
        )
        work["difference_image"] = _wrap_plane(diff_data, diff_var, bg_variance=diff_bg_var, **plane_kw)
