"""Survey-neutral image-domain foundations with lazy optional ``[images]`` imports."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._lens_prep import LensSpec as LensSpec
    from ._render import StaticLightPlane as StaticLightPlane
    from .astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC as DEFAULT_ASTROMETRIC_ERROR_ARCSEC
    from .astrometry import DEFAULT_DETECTOR_CELL_PX as DEFAULT_DETECTOR_CELL_PX
    from .astrometry import FLUX_SCALE_STREAM as FLUX_SCALE_STREAM
    from .astrometry import detector_cell_indices as detector_cell_indices
    from .astrometry import draw_astrometric_error as draw_astrometric_error
    from .astrometry import draw_flux_scale_error as draw_flux_scale_error
    from .astrometry import rotate_tangent_to_frame as rotate_tangent_to_frame
    from .cutouts import Cutouts as Cutouts
    from .galaxy_light import GalaxyLight as GalaxyLight
    from .grid import ImagePlane as ImagePlane
    from .grid import SceneGrid as SceneGrid
    from .grid import build_scene_grid as build_scene_grid
    from .grid import compute_scene_reference as compute_scene_reference
    from .grid import scene_grid_for as scene_grid_for
    from .grid import visit_plane_layout as visit_plane_layout
    from .noise import SCIENCE_NOISE_STREAM as SCIENCE_NOISE_STREAM
    from .noise import TEMPLATE_NOISE_STREAM as TEMPLATE_NOISE_STREAM
    from .noise import check_pixel_variance_compatibility as check_pixel_variance_compatibility
    from .noise import draw_visit_pixel_noise as draw_visit_pixel_noise
    from .noise import visit_background_variance as visit_background_variance
    from .noise import visit_pixel_variance as visit_pixel_variance
    from .pixel_forced import PixelForced as PixelForced
    from .psf import Gaussian as Gaussian
    from .psf import Kolmogorov as Kolmogorov
    from .psf import Moffat as Moffat
    from .psf import PSFProfile as PSFProfile
    from .psf import RadialPSF as RadialPSF
    from .psf import RadialPSFModel as RadialPSFModel
    from .psf import UsePSF as UsePSF
    from .psf import psf_native_half_width as psf_native_half_width
    from .psf import psf_to_fourier as psf_to_fourier
    from .psf import render_native_psf_stamp as render_native_psf_stamp
    from .psf import rotate_psf_kernel as rotate_psf_kernel
    from .science_and_difference import ScienceAndDifference as ScienceAndDifference
    from .stamps import StampCCDData as StampCCDData
    from .stamps import StampCutout as StampCutout
    from .stamps import load_stamps as load_stamps
    from .static_light import StaticLight as StaticLight
    from .templates import CoaddTemplates as CoaddTemplates
    from .templates import PerfectTemplates as PerfectTemplates
    from .templates import Template as Template
    from .templates import TemplatePSF as TemplatePSF

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CoaddTemplates": (".templates", "CoaddTemplates"),
    "Cutouts": (".cutouts", "Cutouts"),
    "DEFAULT_ASTROMETRIC_ERROR_ARCSEC": (".astrometry", "DEFAULT_ASTROMETRIC_ERROR_ARCSEC"),
    "DEFAULT_DETECTOR_CELL_PX": (".astrometry", "DEFAULT_DETECTOR_CELL_PX"),
    "FLUX_SCALE_STREAM": (".astrometry", "FLUX_SCALE_STREAM"),
    "GalaxyLight": (".galaxy_light", "GalaxyLight"),
    "Gaussian": (".psf", "Gaussian"),
    "ImagePlane": (".grid", "ImagePlane"),
    "Kolmogorov": (".psf", "Kolmogorov"),
    "LensSpec": ("._lens_prep", "LensSpec"),
    "Moffat": (".psf", "Moffat"),
    "PSFProfile": (".psf", "PSFProfile"),
    "PerfectTemplates": (".templates", "PerfectTemplates"),
    "PixelForced": (".pixel_forced", "PixelForced"),
    "RadialPSF": (".psf", "RadialPSF"),
    "RadialPSFModel": (".psf", "RadialPSFModel"),
    "SCIENCE_NOISE_STREAM": (".noise", "SCIENCE_NOISE_STREAM"),
    "SceneGrid": (".grid", "SceneGrid"),
    "ScienceAndDifference": (".science_and_difference", "ScienceAndDifference"),
    "StampCCDData": (".stamps", "StampCCDData"),
    "StampCutout": (".stamps", "StampCutout"),
    "StaticLight": (".static_light", "StaticLight"),
    "StaticLightPlane": ("._render", "StaticLightPlane"),
    "TEMPLATE_NOISE_STREAM": (".noise", "TEMPLATE_NOISE_STREAM"),
    "Template": (".templates", "Template"),
    "TemplatePSF": (".templates", "TemplatePSF"),
    "UsePSF": (".psf", "UsePSF"),
    "build_scene_grid": (".grid", "build_scene_grid"),
    "check_pixel_variance_compatibility": (".noise", "check_pixel_variance_compatibility"),
    "compute_scene_reference": (".grid", "compute_scene_reference"),
    "detector_cell_indices": (".astrometry", "detector_cell_indices"),
    "draw_astrometric_error": (".astrometry", "draw_astrometric_error"),
    "draw_flux_scale_error": (".astrometry", "draw_flux_scale_error"),
    "draw_visit_pixel_noise": (".noise", "draw_visit_pixel_noise"),
    "load_stamps": (".stamps", "load_stamps"),
    "psf_native_half_width": (".psf", "psf_native_half_width"),
    "psf_to_fourier": (".psf", "psf_to_fourier"),
    "render_native_psf_stamp": (".psf", "render_native_psf_stamp"),
    "rotate_psf_kernel": (".psf", "rotate_psf_kernel"),
    "rotate_tangent_to_frame": (".astrometry", "rotate_tangent_to_frame"),
    "scene_grid_for": (".grid", "scene_grid_for"),
    "visit_background_variance": (".noise", "visit_background_variance"),
    "visit_pixel_variance": (".noise", "visit_pixel_variance"),
    "visit_plane_layout": (".grid", "visit_plane_layout"),
}

__all__: list[str] = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily import and cache a public symbol from ``emulynx.images``.

    Parameters
    ----------
    name : str
        Public attribute name declared in ``_LAZY_EXPORTS``.

    Returns
    -------
    Any
        Resolved attribute object, cached in this module's globals.

    Raises
    ------
    AttributeError
        If ``name`` is not exported by ``emulynx.images``.
    """
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module attributes including lazily exported public symbols.

    Returns
    -------
    list[str]
        Sorted attribute names exposed on ``emulynx.images``.
    """
    return sorted(set(globals()) | set(__all__))
