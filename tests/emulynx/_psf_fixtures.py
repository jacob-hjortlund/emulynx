"""Shared deterministic PSF model helpers imported across image and survey tests."""

from __future__ import annotations

import math

import numpy as np
from lightcurvelynx.obstable.obs_table import ObsTable
from scipy.special import erf

from emulynx import PSFGridSpec, PSFModel
from emulynx.sampler import FWHM_TO_SIGMA, _resolve_obstable_column_values, rotate_tangent_to_frame

__all__ = ["DipolePSFModel", "EllipticalPSFModel", "NoisyEstimatedPSFModel"]


def _visit_rotation_deg(obstable: ObsTable, obs_idx: int) -> float:
    """Return visit East-of-North rotation [deg], defaulting to 0.0 when absent."""
    idx_arr = np.array([obs_idx], dtype=np.int64)
    return float(_resolve_obstable_column_values(obstable, "rotation", idx_arr, default=0.0)[0])


def _visit_pixel_scale(obstable: ObsTable, obs_idx: int) -> float:
    """Return native detector pixel scale [arcsec / px] for ``obs_idx``."""
    idx_arr = np.array([obs_idx], dtype=np.int64)
    vals = _resolve_obstable_column_values(obstable, "pixel_scale", idx_arr, min_val=0.0, strict_min=True)
    return float(vals[0])


def _rotate_covariance_to_sky(
    var_x_det: float, var_y_det: float, theta_v_deg: float
) -> tuple[float, float, float]:
    """Rotate diagonal detector-frame second moments into celestial ``(ixx, iyy, ixy)``."""
    rad = math.radians(theta_v_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    c2, s2 = c * c, s * s
    ixx = c2 * var_x_det + s2 * var_y_det
    iyy = s2 * var_x_det + c2 * var_y_det
    ixy = c * s * (var_y_det - var_x_det)
    return (ixx, iyy, ixy)


def _eval_gaussian_2d_component(
    x_d: np.ndarray,
    y_d: np.ndarray,
    *,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    amp: float,
    pixel_scale: float,
    convolve_pixel: bool,
) -> np.ndarray:
    """Evaluate a 2D separable Gaussian (optionally boxcar-integrated in detector frame)."""
    dx = x_d - cx
    dy = y_d - cy
    if not convolve_pixel:
        arg = -0.5 * ((dx * dx) / (sx * sx) + (dy * dy) / (sy * sy))
        return np.asarray(amp * np.exp(arg), dtype=np.float64)
    half_pix = 0.5 * pixel_scale
    inv_x = 1.0 / (math.sqrt(2.0) * sx)
    inv_y = 1.0 / (math.sqrt(2.0) * sy)
    gx = 0.5 * (erf((dx + half_pix) * inv_x) - erf((dx - half_pix) * inv_x))
    gy = 0.5 * (erf((dy + half_pix) * inv_y) - erf((dy - half_pix) * inv_y))
    return np.asarray(amp * (2.0 * math.pi * sx * sy) * gx * gy, dtype=np.float64)


def _detector_grid_coords(
    obstable: ObsTable, obs_idx: int, grid_spec: PSFGridSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Compute detector-frame coords ``r_det = R(theta_v - theta_grid)(r_grid - delta)``."""
    ny, nx = grid_spec.shape
    step = grid_spec.pixel_scale / grid_spec.oversampling
    dx, dy = grid_spec.center_offset
    x_g = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step - dx
    y_g = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step - dy
    yy_g, xx_g = np.meshgrid(y_g, x_g, indexing="ij")
    theta_v = _visit_rotation_deg(obstable, obs_idx)
    return rotate_tangent_to_frame(xx_g, yy_g, theta_v - grid_spec.rotation)


class EllipticalPSFModel(PSFModel):
    """Deterministic elliptical Gaussian PSF elongated along ``+y_det`` for PR 13 tests."""

    def __init__(
        self,
        obstable: ObsTable,
        *,
        sigma_x_arcsec: float = 0.25,
        sigma_y_arcsec: float = 0.50,
        fixed_half_width: int | None = None,
    ) -> None:
        self._obstable = obstable
        self._sigma_x = float(sigma_x_arcsec)
        self._sigma_y = float(sigma_y_arcsec)
        self._fixed_half_width = fixed_half_width

    def native_stamp_half_width(self, obs_idx: int, *, rotation: float = 0.0) -> int | None:
        """Return configured fixed native stamp half-width [px], or ``None``."""
        _ = (obs_idx, rotation)
        return self._fixed_half_width

    def max_native_support_half_width(self) -> int | None:
        """Return configured maximum native support half-width [px], or ``None``."""
        return self._fixed_half_width

    def effective_area(self, obs_idx: int) -> float:
        """Return analytical elliptical Gaussian effective area [native px^2]."""
        scale = _visit_pixel_scale(self._obstable, obs_idx)
        return 4.0 * math.pi * self._sigma_x * self._sigma_y / (scale * scale)

    def fwhm(self, obs_idx: int) -> float:
        """Return geometric-mean elliptical Gaussian FWHM [arcsec]."""
        _ = obs_idx
        return math.sqrt(self._sigma_x * self._sigma_y) / FWHM_TO_SIGMA

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Return celestial ``(ixx, iyy, ixy)`` second moments [arcsec^2]."""
        theta_v = _visit_rotation_deg(self._obstable, obs_idx)
        return _rotate_covariance_to_sky(self._sigma_x**2, self._sigma_y**2, theta_v)

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
        """Render unit-sum elliptical Gaussian PSF honoring ``grid_spec.rotation``."""
        x_d, y_d = _detector_grid_coords(self._obstable, obs_idx, grid_spec)
        img = _eval_gaussian_2d_component(
            x_d,
            y_d,
            cx=0.0,
            cy=0.0,
            sx=self._sigma_x,
            sy=self._sigma_y,
            amp=1.0,
            pixel_scale=grid_spec.pixel_scale,
            convolve_pixel=grid_spec.convolve_pixel,
        )
        return np.asarray(img / float(img.sum()), dtype=np.float64)


class DipolePSFModel(PSFModel):
    """Odd-parity dipole PSF along ``+y_det`` with unclipped signed negative wings."""

    def __init__(
        self,
        obstable: ObsTable,
        *,
        sigma_arcsec: float = 0.35,
        lobe_offset_arcsec: float = 0.45,
        lobe_amp: float = 0.25,
        neg_ring_amp: float = 0.04,
        fixed_half_width: int = 12,
    ) -> None:
        self._obstable = obstable
        self._sigma = float(sigma_arcsec)
        self._lobe_offset = float(lobe_offset_arcsec)
        self._lobe_amp = float(lobe_amp)
        self._neg_ring_amp = float(neg_ring_amp)
        self._fixed_half_width = int(fixed_half_width)

    def native_stamp_half_width(self, obs_idx: int, *, rotation: float = 0.0) -> int | None:
        """Return configured fixed native stamp half-width [px]."""
        _ = (obs_idx, rotation)
        return self._fixed_half_width

    def max_native_support_half_width(self) -> int | None:
        """Return configured maximum native support half-width [px]."""
        return self._fixed_half_width

    def effective_area(self, obs_idx: int) -> float:
        """Return core Gaussian effective area [native px^2]."""
        scale = _visit_pixel_scale(self._obstable, obs_idx)
        return 4.0 * math.pi * (self._sigma / scale) ** 2

    def fwhm(self, obs_idx: int) -> float:
        """Return core Gaussian FWHM [arcsec]."""
        _ = obs_idx
        return self._sigma / FWHM_TO_SIGMA

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Return positive-definite celestial second moments of the positive lobes [arcsec^2]."""
        theta_v = _visit_rotation_deg(self._obstable, obs_idx)
        w = self._lobe_amp
        var_x = self._sigma * self._sigma
        var_y = var_x + (w / ((1.0 + w) ** 2)) * (self._lobe_offset**2)
        return _rotate_covariance_to_sky(var_x, var_y, theta_v)

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
        """Render unit-sum dipole PSF with unclipped negative wings honoring ``grid_spec.rotation``."""
        x_d, y_d = _detector_grid_coords(self._obstable, obs_idx, grid_spec)
        ps, conv = grid_spec.pixel_scale, grid_spec.convolve_pixel
        core = _eval_gaussian_2d_component(
            x_d,
            y_d,
            cx=0.0,
            cy=0.0,
            sx=self._sigma,
            sy=self._sigma,
            amp=1.0,
            pixel_scale=ps,
            convolve_pixel=conv,
        )
        lobe = _eval_gaussian_2d_component(
            x_d,
            y_d,
            cx=0.0,
            cy=self._lobe_offset,
            sx=self._sigma,
            sy=self._sigma,
            amp=self._lobe_amp,
            pixel_scale=ps,
            convolve_pixel=conv,
        )
        wing = _eval_gaussian_2d_component(
            x_d,
            y_d,
            cx=0.0,
            cy=0.0,
            sx=2.0 * self._sigma,
            sy=2.0 * self._sigma,
            amp=-self._neg_ring_amp,
            pixel_scale=ps,
            convolve_pixel=conv,
        )
        img = core + lobe + wing
        return np.asarray(img / float(img.sum()), dtype=np.float64)


class NoisyEstimatedPSFModel(PSFModel):
    """Wrapper pairing distinct ``true_model`` and ``est_model`` PSFs for dual-PSF tests."""

    def __init__(self, true_model: PSFModel, est_model: PSFModel) -> None:
        self._true_model = true_model
        self._est_model = est_model

    @property
    def estimated(self) -> PSFModel:
        """Return the distinct estimated PSF model."""
        return self._est_model

    @property
    def is_isotropic(self) -> bool:
        """Delegate isotropy flag to ``true_model``."""
        return self._true_model.is_isotropic

    def native_stamp_half_width(self, obs_idx: int, *, rotation: float = 0.0) -> int | None:
        """Delegate native stamp half-width to ``true_model``."""
        return self._true_model.native_stamp_half_width(obs_idx, rotation=rotation)

    def max_native_support_half_width(self) -> int | None:
        """Delegate maximum native support half-width to ``true_model``."""
        return self._true_model.max_native_support_half_width()

    def effective_area(self, obs_idx: int) -> float:
        """Delegate effective area to ``true_model``."""
        return self._true_model.effective_area(obs_idx)

    def fwhm(self, obs_idx: int) -> float:
        """Delegate FWHM to ``true_model``."""
        return self._true_model.fwhm(obs_idx)

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Delegate adaptive moments to ``true_model``."""
        return self._true_model.adaptive_moments(obs_idx)

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> np.ndarray:
        """Delegate PSF rendering to ``true_model``."""
        return self._true_model.render(obs_idx, grid_spec)
