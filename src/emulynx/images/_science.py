"""Oversampled Fourier science-image synthesis and visit image-plane construction."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft2
from scipy.ndimage import map_coordinates

from ..sampler import KeyedSampler
from ..workspace import PSFModel
from ._render import StaticLightPlane
from ._scene_index import PointSourceTriples
from .grid import ImagePlane, SceneGrid
from .noise import SCIENCE_NOISE_STREAM, _draw_visit_unit_noise_grid, _visit_bg_variance_and_zp
from .psf import psf_to_fourier

__all__ = [
    "build_science_image",
    "synthesize_science_noiseless",
]


def _point_sources_to_rfft(
    scene_grid: SceneGrid,
    visit_sources: PointSourceTriples,
) -> NDArray[np.complex128]:
    """Evaluate Hermitian-symmetric oversampled ``rfft2`` phase ramps for visit point sources."""
    ny, nx = scene_grid.shape
    i_ov, j_ov, flux = visit_sources
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.rfftfreq(nx) * nx
    exp_y = np.exp((-2j * math.pi / ny) * j_ov[:, None] * ky[None, :])
    exp_x = np.exp((-2j * math.pi / nx) * i_ov[:, None] * kx[None, :])
    if ny % 2 == 0:
        exp_y[:, ny // 2] = np.cos(math.pi * j_ov)
    if nx % 2 == 0:
        exp_x[:, -1] = np.cos(math.pi * i_ov)
    return np.asarray((flux[:, None] * exp_y).T @ exp_x, dtype=np.complex128)


def synthesize_science_noiseless(
    scene_grid: SceneGrid,
    static_light: StaticLightPlane | None,
    psf: PSFModel,
    obs_idx: int,
    band: str,
    visit_sources: PointSourceTriples | None,
    x_e_scene: NDArray[np.float64],
    y_n_scene: NDArray[np.float64],
    err_sci: tuple[float, float],
) -> NDArray[np.float64]:
    """Synthesize a noise-free science image on a visit pixel grid via oversampled Fourier convolution.

    Blends ``static_light`` and all active ``visit_sources`` in oversampled Fourier space
    without mutating cached static-light buffers, convolves with the pixel-convolved visit
    PSF, scales from oversampled to native pixel flux units, and inverse-samples at
    ``(x_e_scene - err_sci[0], y_n_scene - err_sci[1])`` with quintic B-spline
    interpolation so sky objects shift forward by ``+err_sci``. Signed negative PSF wings
    are preserved without clipping.

    Parameters
    ----------
    scene_grid : SceneGrid
        North-up oversampled scene grid backing ``static_light`` and ``visit_sources``.
    static_light : StaticLightPlane or None
        Optional cached static galaxy light plane on ``scene_grid``.
    psf : PSFModel
        Bound visit PSF model supplying the true PSF via :func:`psf_to_fourier`.
    obs_idx : int
        Visit row index into the survey ``ObsTable``.
    band : str
        Survey filter band name for ``static_light.fourier(band)``.
    visit_sources : PointSourceTriples or None
        Optional ``(i_ov, j_ov, flux_njy)`` arrays of positive-flux point sources in
        oversampled ``scene_grid`` pixel coordinates.
    x_e_scene, y_n_scene : numpy.ndarray of float64
        2D visit-pixel tangent-plane coordinates [arcsec] relative to
        ``(scene_grid.ra0, scene_grid.dec0)`` (``+x`` East, ``+y`` North).
    err_sci : tuple of (float, float)
        Forward science astrometric error ``(d_east_arcsec, d_north_arcsec)`` [arcsec].

    Returns
    -------
    numpy.ndarray of float64
        Noise-free science image [nJy / native pixel] with shape ``x_e_scene.shape``.
    """
    active_sources = visit_sources if (visit_sources is not None and visit_sources[2].size > 0) else None
    if static_light is None and active_sources is None:
        return np.zeros(x_e_scene.shape, dtype=np.float64)

    static_fft = None if static_light is None else static_light.fourier(band)
    ps_fft = None if active_sources is None else _point_sources_to_rfft(scene_grid, active_sources)
    if static_fft is None:
        assert ps_fft is not None
        total_fft = ps_fft
    elif ps_fft is None:
        total_fft = static_fft
    else:
        total_fft = static_fft + ps_fft

    if not bool(np.any(total_fft)):
        return np.zeros(x_e_scene.shape, dtype=np.float64)

    psf_fft = psf_to_fourier(psf, obs_idx, scene_grid, convolve_pixel=True)
    ov = scene_grid.oversampling
    scene_ov = np.asarray(irfft2(total_fft * psf_fft, s=scene_grid.shape), dtype=np.float64)
    if ov != 1:
        scene_ov *= ov * ov

    i_ov = (x_e_scene - err_sci[0]) / scene_grid.pixel_scale - scene_grid.origin_i
    j_ov = (y_n_scene - err_sci[1]) / scene_grid.pixel_scale - scene_grid.origin_j
    return np.asarray(
        map_coordinates(scene_ov, [j_ov, i_ov], order=5, mode="constant", cval=0.0),
        dtype=np.float64,
    )


def build_science_image(
    sampler: KeyedSampler,
    obs_idx: int,
    *,
    ra0: float,
    dec0: float,
    rotation: float,
    pixel_scale: float,
    origin_i: int,
    origin_j: int,
    science_noiseless: NDArray[np.float64],
    valid_bounds: tuple[int, int, int, int] | None = None,
) -> ImagePlane:
    """Build a noisy science :class:`ImagePlane` with Poisson+background variance and keyed noise.

    Computes ``variance = bg_var + max(science_noiseless, 0.0) * zp`` from a single
    ``ObsTable`` lookup, draws unit-normal pixel noise under :data:`SCIENCE_NOISE_STREAM`
    on the visit's boresight-anchored rotated pixel lattice, adds scaled noise to the
    unclipped ``science_noiseless`` image, and marks both arrays read-only and
    C-contiguous.

    Parameters
    ----------
    sampler : KeyedSampler
        Stateless keyed sampler attached to the survey ``ObsTable``.
    obs_idx : int
        Visit row index into ``sampler.obstable``.
    ra0, dec0 : float
        Visit tangent-point sky coordinates [deg].
    rotation : float
        East-of-North visit frame rotation angle [deg].
    pixel_scale : float
        Native detector pixel scale [arcsec / pixel].
    origin_i, origin_j : int
        Integer pixel offsets along the visit frame column (``i``) and row (``j``) axes.
    science_noiseless : numpy.ndarray of float64
        2D noise-free expected science image [nJy / native pixel].
    valid_bounds : tuple of (int, int, int, int) or None, optional
        Optional valid interior pixel rectangle ``(j0, j1, i0, i1)``.

    Returns
    -------
    ImagePlane
        Frozen visit science image plane with read-only ``data`` [nJy / pixel],
        ``variance`` [(nJy / pixel)^2], analytical ``bg_variance``, and ``valid_bounds``.
    """
    noiseless = np.asarray(science_noiseless, dtype=np.float64)
    ny, nx = noiseless.shape
    bg_arr, zp_arr = _visit_bg_variance_and_zp(
        sampler._require_obstable(), np.array([obs_idx], dtype=np.int64)
    )
    bg_var = float(bg_arr[0])
    zp = float(zp_arr[0])
    sci_var = np.maximum(noiseless, 0.0)
    sci_var *= zp
    sci_var += bg_var
    sci_var = np.ascontiguousarray(sci_var, dtype=np.float64)

    rel_i_2d = np.broadcast_to((origin_i + np.arange(nx, dtype=np.int64))[None, :], (ny, nx))
    rel_j_2d = np.broadcast_to((origin_j + np.arange(ny, dtype=np.int64))[:, None], (ny, nx))
    unit_noise = _draw_visit_unit_noise_grid(
        sampler,
        obs_idx,
        ra0=ra0,
        dec0=dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        rel_i_2d=rel_i_2d,
        rel_j_2d=rel_j_2d,
        stream=SCIENCE_NOISE_STREAM,
    )
    sci_data = np.sqrt(sci_var)
    sci_data *= unit_noise
    sci_data += noiseless
    sci_data = np.ascontiguousarray(sci_data, dtype=np.float64)
    sci_data.flags.writeable = False
    sci_var.flags.writeable = False
    return ImagePlane(
        data=sci_data,
        variance=sci_var,
        ra0=ra0,
        dec0=dec0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=origin_i,
        origin_j=origin_j,
        bg_variance=bg_var,
        valid_bounds=valid_bounds,
    )
