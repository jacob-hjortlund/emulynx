"""Shared pytest fixtures for image-domain unit and oracle tests."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from scipy.special import erf

from emulynx import GaussianPSFModel, PSFGridSpec, PSFModel, VisitContext
from emulynx.images import SceneGrid
from emulynx.images.psf import render_native_psf_stamp
from emulynx.sampler import FWHM_TO_SIGMA, _resolve_obstable_column_values, rotate_tangent_to_frame


class FakeStaticLightPlane:
    """Minimal duck-typed StaticLightPlane returning fixed oversampled FFTs without [images] deps."""

    def __init__(self, grid: SceneGrid, image_by_band: dict[str, np.ndarray]) -> None:
        self.grid = grid
        self._fft_by_band = {band: np.fft.rfft2(arr) for band, arr in image_by_band.items()}

    def fourier(self, band: str) -> np.ndarray:
        """Return precomputed rfft2 array for ``band``."""
        return self._fft_by_band[band]


def make_visit_context(obs_idx: int, mjd: float, band: str, *, pixel_scale: float = 0.2) -> VisitContext:
    """Build a minimal north-up ``VisitContext`` for template tests."""
    return VisitContext(
        obs_idx=obs_idx,
        mjd=mjd,
        filter=band,
        pixel_scale=pixel_scale,
        rotation=0.0,
        psf_sigma=None,
        sigma_f=None,
    )


def pa_diff_deg(a: float, b: float) -> float:
    """Return smallest angular difference between two position angles modulo 180 deg."""
    diff = abs(a - b) % 180.0
    return min(diff, 180.0 - diff)


def make_survey_from_obstable(obstable: ObsTable, *, survey_name: str = "none") -> SurveyInfo:
    """Build a lightweight unvalidated ``SurveyInfo`` wrapping ``obstable``."""
    return SurveyInfo(obstable, passbands=None, noise_model=None, survey_name=survey_name, validate=False)


def make_diagnostic_objects_frame(
    scene_id: int,
    ra: float,
    dec: float,
    **extra: Any,
) -> pd.DataFrame:
    """Build a single-row diagnostic ``objects`` DataFrame with standard typed core columns."""
    cols: dict[str, Any] = {
        "scene_id": np.array([scene_id], dtype=np.int64),
        "local_object_id": np.array([0], dtype=np.int64),
        "ra": np.array([ra], dtype=np.float64),
        "dec": np.array([dec], dtype=np.float64),
        "ra_err": np.array([0.0], dtype=np.float64),
        "dec_err": np.array([0.0], dtype=np.float64),
        "n_detections": np.array([0], dtype=np.int64),
        "first_mjd": np.array([60000.0], dtype=np.float64),
        "last_mjd": np.array([60000.0], dtype=np.float64),
    }
    for name, val in extra.items():
        if isinstance(val, str):
            cols[name] = pd.Series([val], dtype=pd.StringDtype())
        elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            cols[name] = np.array([val], dtype=np.int64)
        elif isinstance(val, (float, np.floating)):
            cols[name] = np.array([val], dtype=np.float64)
        else:
            cols[name] = val
    return pd.DataFrame(cols)


def eval_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless unit-variance Gaussian radial profile ``exp(-0.5 * u^2)``."""
    return np.asarray(np.exp(-0.5 * u * u), dtype=np.float64)


def _make_seeing_obstable(
    seeing: float = 0.8, *, pixel_scale: float = 0.2, rotation_deg: float = 0.0
) -> ObsTable:
    """Build a single-visit ObsTable with seeing, pixel scale, and optional rotation."""
    cols: dict[str, list[Any]] = {
        "ra": [180.0],
        "dec": [0.0],
        "time": [60000.0],
        "filter": ["r"],
        "seeing": [seeing],
    }
    if rotation_deg != 0.0:
        cols["rotation"] = [rotation_deg]
    return ObsTable(pd.DataFrame(cols), pixel_scale=pixel_scale, survey_name="psf_test_survey")


def make_noise_obstable(
    n_visits: int | None = None,
    *,
    ra: float | Sequence[float] = 180.0,
    dec: float | Sequence[float] = 0.0,
    seeing: float | Sequence[float] = 0.8,
    times: float | Sequence[float] | None = None,
    rotation: float | Sequence[float] | None = None,
    pixel_scale: float | Sequence[float] = 0.2,
    zp: float = 2.0,
    sky_bg_e: float = 100.0,
    read_noise: float = 5.0,
    dark_current: float = 0.05,
    survey_name: str = "img_test",
) -> ObsTable:
    """Build an ``ObsTable`` with pixel-variance and PSF metadata for image tests."""
    n = n_visits or max(
        (len(v) for v in (ra, dec, seeing, times, rotation, pixel_scale) if isinstance(v, Sequence)),
        default=1,
    )

    def _col(val: float | Sequence[float]) -> np.ndarray:
        return (
            np.asarray(val, dtype=np.float64)
            if isinstance(val, Sequence)
            else np.full(n, val, dtype=np.float64)
        )

    seeing_arr = _col(seeing)
    data: dict[str, Any] = {
        "ra": _col(ra),
        "dec": _col(dec),
        "time": 60000.0 + np.arange(n, dtype=np.float64) if times is None else _col(times),
        "filter": ["r"] * n,
        "seeing": seeing_arr,
    }
    if rotation is not None:
        data["rotation"] = _col(rotation)
    scale_val: float | np.ndarray = _col(pixel_scale) if isinstance(pixel_scale, Sequence) else pixel_scale
    data["psf_footprint"] = GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / scale_val) ** 2
    if isinstance(pixel_scale, Sequence):
        data["pixel_scale"] = scale_val
    return ObsTable(
        pd.DataFrame(data),
        **({} if isinstance(pixel_scale, Sequence) else {"pixel_scale": pixel_scale}),
        zp=zp,
        sky_bg_e=sky_bg_e,
        read_noise=read_noise,
        dark_current=dark_current,
        exptime=30.0,
        nexposure=1,
        zp_err_mag=0.0,
        survey_name=survey_name,
        radius=1.75,
    )


def _render_gaussian_psf(seeing_arcsec: float, *, pixel_scale: float = 0.2) -> np.ndarray:
    """Render a native pixel-convolved circular Gaussian PSF stamp for ``seeing_arcsec``."""
    return render_native_psf_stamp(
        GaussianPSFModel(_make_seeing_obstable(seeing_arcsec, pixel_scale=pixel_scale)),
        0,
        pixel_scale,
    )


def _make_scene_grid(
    ny: int, nx: int, *, oversampling: int = 2, native_pixel_scale: float = 0.2
) -> SceneGrid:
    """Build a centered even-sized SceneGrid for FFT PSF tests."""
    return SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_pixel_scale,
        oversampling=oversampling,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=0,
    )


def _assert_zero_shift_fft(
    psf_fft: np.ndarray,
    grid: SceneGrid,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """Assert read-only complex128 unit-DC zero-shift FFT across impulse positions."""
    assert psf_fft.dtype == np.complex128
    assert psf_fft.shape == (grid.ny, grid.nx // 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert float(np.max(np.abs(psf_fft.imag))) < 1e-12
    for j0, i0 in impulses:
        delta = np.zeros(grid.shape, dtype=np.float64)
        delta[j0, i0] = 1.0
        conv = np.fft.irfft2(np.fft.rfft2(delta) * psf_fft, s=grid.shape)
        assert np.unravel_index(int(np.argmax(conv)), conv.shape) == (j0, i0)
        assert float(conv.sum()) == pytest.approx(1.0, abs=1e-12)
        dj = (np.arange(grid.ny, dtype=np.float64) - j0 + grid.ny // 2) % grid.ny - grid.ny // 2
        di = (np.arange(grid.nx, dtype=np.float64) - i0 + grid.nx // 2) % grid.nx - grid.nx // 2
        assert abs(float(np.sum(conv * dj[:, None]))) < 1e-12
        assert abs(float(np.sum(conv * di[None, :]))) < 1e-12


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


@pytest.fixture
def make_seeing_obstable() -> Callable[..., ObsTable]:
    """Return a helper building a single-visit seeing-backed ``ObsTable``."""
    return _make_seeing_obstable


@pytest.fixture
def make_scene_grid() -> Callable[..., SceneGrid]:
    """Return a helper building a centered even-sized ``SceneGrid`` for FFT PSF tests."""
    return _make_scene_grid


@pytest.fixture
def assert_zero_shift_fft() -> Callable[..., None]:
    """Return an assertion helper checking unit-DC zero-shift FFT behavior."""
    return _assert_zero_shift_fft
