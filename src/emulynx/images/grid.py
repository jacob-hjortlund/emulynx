"""Image-plane container, north-up oversampled scene grid, and survey scale helpers."""

from __future__ import annotations

import math
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy import fft

from .._validation import coerce_float64_array, require_float, require_int
from ..components import ComponentTable
from ..exceptions import CompatibilityError
from ..hats_io import (
    _canonicalize_1d_sky_coords,
    _sky_to_unit_vectors_canon,
    canonicalize_sky_coords,
)
from ..sampler import (
    _MAX_LATTICE_COORD,
    _RAD_PER_ARCSEC,
    _read_obstable_positive_floats,
    compute_psf_sigma,
    rotate_tangent_to_frame,
    sky_to_tangent,
    tangent_to_sky,
)
from ..stages import _unique_obstable_filters
from ._resample import LANCZOS3_BORDER_PX

if TYPE_CHECKING:
    from ..sampler import KeyedSampler
    from ..workspace import Workspace

__all__ = [
    "ASTROMETRIC_MARGIN_PX",
    "CENTER_SLACK_PX",
    "DECORR_BORDER_PX",
    "MAX_ALARD_LUPTON_HALF_WIDTH_PX",
    "PSF_SUPPORT_SIGMA_MULTIPLIER",
    "SCENE_OVERSAMPLING",
    "ImagePlane",
    "SceneGrid",
    "build_scene_grid",
    "compute_scene_reference",
    "scene_grid_for",
    "visit_plane_layout",
]

MAX_ALARD_LUPTON_HALF_WIDTH_PX: int = 17
"""Maximum Alard-Lupton convolution kernel half-width [native pixels] (up to 35 px)."""

CENTER_SLACK_PX: int = 8
"""Extra slack margin [native pixels] around each component cutout center."""

DECORR_BORDER_PX: int = 8
"""Boundary margin [native pixels] reserved for Fourier noise decorrelation."""

ASTROMETRIC_MARGIN_PX: int = 2
"""Margin [native pixels] reserved for per-visit astrometric error displacement."""

SCENE_OVERSAMPLING: int = 2
"""Oversampling factor of the north-up scene grid relative to native pixel scale."""

PSF_SUPPORT_SIGMA_MULTIPLIER: float = 6.0
"""PSF padding half-width multiplier in units of max equal-area Gaussian ``sigma``."""

_ANTIPODAL_NORM_MIN: float = 1e-12
_POLE_COS_DEC_MIN: float = 1e-12
_UNIFORM_SCALE_RTOL: float = 1e-12

_SURVEY_GRID_CACHE: weakref.WeakKeyDictionary[ObsTable, tuple[int, float, float]] = (
    weakref.WeakKeyDictionary()
)


def _check_series_index_match(a: ArrayLike, b: ArrayLike) -> None:
    """Reject two pandas Series inputs whose indexes do not match."""
    if isinstance(a, pd.Series) and isinstance(b, pd.Series) and not a.index.equals(b.index):
        raise ValueError("Input coordinate Series must share identical indexes.")


def _normalize_tangent_point(ra0: float, dec0: float) -> tuple[float, float]:
    """Validate tangent point ``(ra0, dec0)`` [deg], preserving meridian ``ra0`` at poles."""
    ra_raw = require_float(ra0, name="ra0", allow_inf=False)
    dec_raw = require_float(dec0, name="dec0", min_val=-90.0, max_val=90.0, allow_inf=False)
    ra_norm = ra_raw % 360.0
    if ra_norm >= 360.0 or ra_norm == 0.0:
        ra_norm = 0.0
    dec_norm = 0.0 if dec_raw == 0.0 else dec_raw
    return ra_norm, dec_norm


def _coerce_finite_pair(
    a: ArrayLike, b: ArrayLike, *, name_a: str, name_b: str, label: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Coerce, broadcast, and validate finite ``float64`` coordinate pair arrays."""
    _check_series_index_match(a, b)
    a_arr, b_arr = np.broadcast_arrays(
        coerce_float64_array(a, name=name_a),
        coerce_float64_array(b, name=name_b),
    )
    if not (bool(np.all(np.isfinite(a_arr))) and bool(np.all(np.isfinite(b_arr)))):
        raise ValueError(f"{label} ({name_a}, {name_b}) must be finite.")
    return a_arr, b_arr


def _validate_unit_slice(slc: slice, length: int, *, name: str) -> tuple[int, int]:
    """Validate a unit-step slice against axis ``length`` and return ``(start, stop)``."""
    if slc.step not in (None, 1):
        raise ValueError(f"{name} must have unit step (None or 1), got step={slc.step!r}.")
    start, stop, _ = slc.indices(length)
    return start, stop


def _validate_valid_bounds(
    valid_bounds: tuple[int, int, int, int], ny: int, nx: int
) -> tuple[int, int, int, int]:
    """Validate 4-element ``(j0, j1, i0, i1)`` pixel bounds within ``(ny, nx)``."""
    j0, j1, i0, i1 = (
        require_int(v, name=name) for v, name in zip(valid_bounds, ("j0", "j1", "i0", "i1"), strict=True)
    )
    if not (0 <= j0 <= j1 <= ny and 0 <= i0 <= i1 <= nx):
        raise ValueError(f"valid_bounds {(j0, j1, i0, i1)} out of bounds for shape ({ny}, {nx}).")
    return (j0, j1, i0, i1)


class _TangentPlaneWCSMixin:
    """Shared tangent-plane WCS methods for ``ImagePlane`` and ``SceneGrid``."""

    if TYPE_CHECKING:

        @property
        def ra0(self) -> float: ...
        @property
        def dec0(self) -> float: ...
        @property
        def pixel_scale(self) -> float: ...
        @property
        def rotation(self) -> float: ...
        @property
        def origin_i(self) -> int: ...
        @property
        def origin_j(self) -> int: ...

    def pixel_to_plane(self, i: ArrayLike, j: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert 0-based pixel coordinates ``(i, j)`` to tangent-plane offsets [arcsec].

        For non-zero ``rotation`` (East of North), frame offsets
        ``((i + origin_i) * pixel_scale, (j + origin_j) * pixel_scale)`` are rotated
        into tangent-plane ``(x_east, y_north)`` via ``rotate_tangent_to_frame(..., -rotation)``.

        Parameters
        ----------
        i, j : array-like of float
            0-based pixel column (``i``) and row (``j``) coordinates.

        Returns
        -------
        x_arcsec, y_arcsec : tuple of numpy.ndarray of float64
            Tangent-plane offsets ``(x_east, y_north)`` [arcsec].

        Raises
        ------
        ValueError
            If any coordinate is non-finite or non-numeric, or Series indexes mismatch.
        """
        i_arr, j_arr = _coerce_finite_pair(i, j, name_a="i", name_b="j", label="Pixel coordinates")
        x_f = (i_arr + self.origin_i) * self.pixel_scale
        y_f = (j_arr + self.origin_j) * self.pixel_scale
        if self.rotation == 0.0:
            return np.asarray(x_f, dtype=np.float64), np.asarray(y_f, dtype=np.float64)
        return rotate_tangent_to_frame(x_f, y_f, -self.rotation)

    def plane_to_pixel(self, x: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert tangent-plane offsets ``(x, y)`` [arcsec] to 0-based pixel coordinates.

        For non-zero ``rotation`` (East of North), tangent-plane offsets
        ``(x_east, y_north)`` are rotated into frame offsets via
        ``rotate_tangent_to_frame(x, y, rotation)``.

        Parameters
        ----------
        x, y : array-like of float
            Tangent-plane offsets in arcseconds [arcsec] (``+x`` East, ``+y`` North).

        Returns
        -------
        i, j : tuple of numpy.ndarray of float64
            0-based pixel column (``i``) and row (``j``) coordinates, broadcast shape.

        Raises
        ------
        ValueError
            If any coordinate is non-finite or non-numeric, or Series indexes mismatch.
        """
        x_arr, y_arr = _coerce_finite_pair(x, y, name_a="x", name_b="y", label="Tangent-plane coordinates")
        if self.rotation == 0.0:
            x_f, y_f = x_arr, y_arr
        else:
            x_f, y_f = rotate_tangent_to_frame(x_arr, y_arr, self.rotation)
        return (
            np.asarray(x_f / self.pixel_scale - self.origin_i, dtype=np.float64),
            np.asarray(y_f / self.pixel_scale - self.origin_j, dtype=np.float64),
        )

    def sky_to_pixel(self, ra: ArrayLike, dec: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Project sky coordinates ``(ra, dec)`` [deg] to 0-based pixel coordinates.

        Parameters
        ----------
        ra, dec : array-like of float
            Right ascension and declination in degrees [deg] (``dec`` in ``[-90, 90]``).

        Returns
        -------
        i, j : tuple of numpy.ndarray of float64
            0-based pixel column (``i``) and row (``j``) coordinates, broadcast shape.

        Raises
        ------
        ValueError
            If sky coordinates are invalid, mismatched in index, or beyond 90 deg from ``(ra0, dec0)``.
        """
        _check_series_index_match(ra, dec)
        x, y = sky_to_tangent(ra, dec, self.ra0, self.dec0)
        return self.plane_to_pixel(x, y)

    def pixel_to_sky(self, i: ArrayLike, j: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Deproject 0-based pixel coordinates ``(i, j)`` back to sky ``(ra, dec)`` [deg].

        Parameters
        ----------
        i, j : array-like of float
            0-based pixel column (``i``) and row (``j``) coordinates.

        Returns
        -------
        ra_deg, dec_deg : tuple of numpy.ndarray of float64
            Sky coordinates in degrees [deg] (``ra_deg`` in ``[0, 360)``, ``dec_deg`` in ``[-90, 90]``).

        Raises
        ------
        ValueError
            If any coordinate is non-finite or non-numeric, or Series indexes mismatch.
        """
        x, y = self.pixel_to_plane(i, j)
        return tangent_to_sky(x, y, self.ra0, self.dec0)


@dataclass(frozen=True, eq=False)
class ImagePlane(_TangentPlaneWCSMixin):
    """2D image array paired with frozen tangent-plane WCS metadata (``(ny, nx)`` layout).

    ``data`` and ``variance`` are stored as read-only zero-copy views (frozen metadata;
    caller-owned ``float64`` arrays are not copied).

    Parameters
    ----------
    data : numpy.ndarray of float64
        2D non-empty image array ``data[j, i]`` [nJy / pixel].
    variance : numpy.ndarray of float64 or None
        Optional 2D variance array matching ``data.shape`` [(nJy / pixel)^2].
    ra0, dec0 : float
        Tangent-point sky coordinates [deg] (``ra0`` in ``[0, 360)``, ``dec0`` in ``[-90, 90]``).
    rotation : float
        East-of-North position-angle rotation [deg] (``0.0`` for north-up frames).
    pixel_scale : float
        Uniform strictly positive pixel scale [arcsec / pixel].
    origin_i, origin_j : int
        Integer pixel offsets along the frame column (``i``) and row (``j``) axes.
    bg_variance : float or None, optional
        Optional spatially constant background variance [(nJy / pixel)^2], or ``None``.
    valid_bounds : tuple of (int, int, int, int) or None, optional
        Optional valid pixel rectangle ``(j0, j1, i0, i1)`` with ``0 <= j0 <= j1 <= ny``
        and ``0 <= i0 <= i1 <= nx``; ``None`` means the entire plane is valid.
    """

    data: NDArray[np.float64]
    variance: NDArray[np.float64] | None
    ra0: float
    dec0: float
    rotation: float
    pixel_scale: float
    origin_i: int
    origin_j: int
    bg_variance: float | None = None
    valid_bounds: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        _set = object.__setattr__
        data_arr = coerce_float64_array(self.data, name="data")
        if data_arr.ndim != 2 or data_arr.shape[0] == 0 or data_arr.shape[1] == 0:
            raise ValueError(f"ImagePlane data must be non-empty 2D, got {data_arr.shape}.")
        data_view = data_arr.view()
        data_view.flags.writeable = False
        _set(self, "data", data_view)
        if self.variance is not None:
            var_arr = coerce_float64_array(self.variance, name="variance")
            if var_arr.shape != data_arr.shape:
                raise ValueError(f"variance shape {var_arr.shape} != data shape {data_arr.shape}.")
            var_view = var_arr.view()
            var_view.flags.writeable = False
            _set(self, "variance", var_view)
        ra0_c, dec0_c = _normalize_tangent_point(self.ra0, self.dec0)
        _set(self, "ra0", ra0_c)
        _set(self, "dec0", dec0_c)
        _set(self, "rotation", require_float(self.rotation, name="rotation"))
        _set(
            self,
            "pixel_scale",
            require_float(self.pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True),
        )
        _set(self, "origin_i", require_int(self.origin_i, name="origin_i"))
        _set(self, "origin_j", require_int(self.origin_j, name="origin_j"))
        if self.bg_variance is not None:
            _set(
                self,
                "bg_variance",
                require_float(self.bg_variance, name="bg_variance", min_val=0.0),
            )
        if self.valid_bounds is not None:
            _set(
                self,
                "valid_bounds",
                _validate_valid_bounds(self.valid_bounds, data_arr.shape[0], data_arr.shape[1]),
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Return image array shape ``(ny, nx)`` [pixels]."""
        return (self.data.shape[0], self.data.shape[1])

    @property
    def valid_slices(self) -> tuple[slice, slice]:
        """Return ``(row_slice, col_slice)`` covering the valid pixel region.

        Returns
        -------
        row_slice, col_slice : tuple of slice
            ``(slice(0, ny), slice(0, nx))`` when ``valid_bounds is None``, otherwise
            ``(slice(j0, j1), slice(i0, i1))``.
        """
        if self.valid_bounds is None:
            ny, nx = self.shape
            return (slice(0, ny), slice(0, nx))
        j0, j1, i0, i1 = self.valid_bounds
        return (slice(j0, j1), slice(i0, i1))

    def subplane(self, *, j_slice: slice, i_slice: slice) -> ImagePlane:
        """Extract a rectangular sub-image view with shifted pixel origins.

        Preserves ``bg_variance`` and intersects/shifts ``valid_bounds`` into subplane
        coordinates (``(0, 0, 0, 0)`` if disjoint; ``None`` if the full subplane is valid).

        Parameters
        ----------
        j_slice, i_slice : slice
            Non-empty unit-step row (``j``) and column (``i``) slices.

        Returns
        -------
        ImagePlane
            Sub-region view with ``(origin_i, origin_j)`` shifted by ``(i0, j0)``.

        Raises
        ------
        ValueError
            If either slice uses a non-unit step or selects zero pixels.
        """
        ny, nx = self.shape
        j0, j1 = _validate_unit_slice(j_slice, ny, name="j_slice")
        i0, i1 = _validate_unit_slice(i_slice, nx, name="i_slice")
        if self.valid_bounds is None:
            new_vb: tuple[int, int, int, int] | None = None
        else:
            j0_v, j1_v, i0_v, i1_v = self.valid_bounds
            sub_ny, sub_nx = j1 - j0, i1 - i0
            nj0 = max(0, min(sub_ny, j0_v - j0))
            nj1 = max(nj0, min(sub_ny, j1_v - j0))
            ni0 = max(0, min(sub_nx, i0_v - i0))
            ni1 = max(ni0, min(sub_nx, i1_v - i0))
            if nj0 == nj1 or ni0 == ni1:
                new_vb = (0, 0, 0, 0)
            elif (nj0, nj1, ni0, ni1) == (0, sub_ny, 0, sub_nx):
                new_vb = None
            else:
                new_vb = (nj0, nj1, ni0, ni1)
        return replace(
            self,
            data=self.data[j0:j1, i0:i1],
            variance=None if self.variance is None else self.variance[j0:j1, i0:i1],
            origin_i=self.origin_i + i0,
            origin_j=self.origin_j + j0,
            valid_bounds=new_vb,
        )

    def local_tan_cd(self, i: float, j: float) -> NDArray[np.float64]:
        """Compute the exact local gnomonic (TAN) WCS Jacobian ``CD`` [deg / pixel].

        Evaluates the closed-form 3D spherical-projection derivative at 0-based pixel
        ``(i, j)`` in the boresight meridian frame, capturing off-boresight gnomonic
        distortion and meridian convergence with
        ``det(CD) = (pixel_scale / 3600)**2 / rho**3 > 0`` (``+x`` East / increasing RA,
        ``+y`` North / increasing Dec). The returned matrix can be assigned directly to
        ``wcs.wcs.cd`` for a local FITS ``RA---TAN`` / ``DEC--TAN`` WCS centered at
        ``pixel_to_sky(i, j)`` with ``CRPIX = [i + 1, j + 1]``.

        Parameters
        ----------
        i, j : float
            0-based pixel column (``i``) and row (``j``) coordinates.

        Returns
        -------
        numpy.ndarray of float64
            ``(2, 2)`` local TAN ``CD`` matrix [deg / pixel] mapping ``(di, dj)`` to local
            ``(d_east, d_north)`` tangent-plane offsets in degrees.

        Raises
        ------
        ValueError
            If ``i`` or ``j`` is not a finite non-boolean real scalar, or if ``(i, j)`` maps
            to a celestial pole (``cos(dec) <= 1e-12``).
        """
        i_val = require_float(i, name="i")
        j_val = require_float(j, name="j")
        x_e, y_n = self.pixel_to_plane(i_val, j_val)
        xi = float(x_e) * _RAD_PER_ARCSEC
        eta = float(y_n) * _RAD_PER_ARCSEC

        d0 = math.radians(self.dec0)
        sd0, cd0 = math.sin(d0), math.cos(d0)
        rx = cd0 - eta * sd0
        ry = xi
        rz = sd0 + eta * cd0
        rho = math.hypot(1.0, xi, eta)
        rxy = math.hypot(rx, ry)
        if rxy <= _POLE_COS_DEC_MIN * rho:
            raise ValueError("local_tan_cd is undefined at the celestial poles.")

        ca, sa = rx / rxy, ry / rxy
        sd, cd_lat = rz / rho, rxy / rho
        inv_rho = 1.0 / rho
        m00 = ca * inv_rho
        m01 = sa * sd0 * inv_rho
        m10 = -(sd * sa) * inv_rho
        m11 = (sd * ca * sd0 + cd_lat * cd0) * inv_rho

        s_deg = self.pixel_scale / 3600.0
        theta = math.radians(self.rotation)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        return np.array(
            [
                [s_deg * (m00 * cos_t - m01 * sin_t), s_deg * (m00 * sin_t + m01 * cos_t)],
                [s_deg * (m10 * cos_t - m11 * sin_t), s_deg * (m10 * sin_t + m11 * cos_t)],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SceneGrid(_TangentPlaneWCSMixin):
    """Deterministic north-up oversampled tangent-plane grid for a scene.

    Parameters
    ----------
    ra0, dec0 : float
        Scene tangent-point sky coordinates [deg] (``ra0`` in ``[0, 360)``, ``dec0`` in ``[-90, 90]``).
    native_pixel_scale : float
        Survey native pixel scale [arcsec / pixel] (strictly positive).
    oversampling : int
        Integer oversampling factor relative to ``native_pixel_scale`` (``>= 1``).
    nx, ny : int
        Grid width and height in oversampled pixels (positive even integers).
    origin_i, origin_j : int
        Integer pixel offsets along ``+x`` (East) and ``+y`` (North).
    pad_native_px : int
        Non-negative effective padding half-width [native pixels] equal to
        ``half_native - ceil(sqrt(2) * r_comp_px)`` from :func:`build_scene_grid`
        (covering cutout margin, ``MAX_ALARD_LUPTON_HALF_WIDTH_PX + DECORR_BORDER_PX``,
        ``sqrt(2)`` rotation overhead, ``LANCZOS3_BORDER_PX``, ``ASTROMETRIC_MARGIN_PX``,
        and PSF support half-width).
    """

    ra0: float
    dec0: float
    native_pixel_scale: float
    oversampling: int
    nx: int
    ny: int
    origin_i: int
    origin_j: int
    pad_native_px: int

    def __post_init__(self) -> None:
        _set = object.__setattr__
        ra0_c, dec0_c = _normalize_tangent_point(self.ra0, self.dec0)
        scale = require_float(
            self.native_pixel_scale, name="native_pixel_scale", min_val=0.0, strict_min=True
        )
        nx, ny = require_int(self.nx, name="nx", min_val=2), require_int(self.ny, name="ny", min_val=2)
        if nx % 2 != 0 or ny % 2 != 0:
            raise ValueError(f"SceneGrid dimensions must be even, got (ny={ny}, nx={nx}).")
        _set(self, "ra0", ra0_c)
        _set(self, "dec0", dec0_c)
        _set(self, "native_pixel_scale", scale)
        _set(self, "oversampling", require_int(self.oversampling, name="oversampling", min_val=1))
        _set(self, "nx", nx)
        _set(self, "ny", ny)
        _set(self, "origin_i", require_int(self.origin_i, name="origin_i"))
        _set(self, "origin_j", require_int(self.origin_j, name="origin_j"))
        _set(self, "pad_native_px", require_int(self.pad_native_px, name="pad_native_px", min_val=0))

    @property
    def pixel_scale(self) -> float:
        """Return oversampled pixel scale ``native_pixel_scale / oversampling`` [arcsec / pixel]."""
        return self.native_pixel_scale / self.oversampling

    @property
    def shape(self) -> tuple[int, int]:
        """Return oversampled grid shape ``(ny, nx)`` [pixels]."""
        return (self.ny, self.nx)

    @property
    def rotation(self) -> float:
        """Return north-up grid position-angle rotation ``0.0`` [deg]."""
        return 0.0


def compute_scene_reference(ra_deg: ArrayLike, dec_deg: ArrayLike) -> tuple[float, float]:
    """Compute a permutation-invariant spherical-mean tangent point ``(ra0, dec0)`` [deg].

    Parameters
    ----------
    ra_deg, dec_deg : 1D array-like of float
        Non-empty equal-length sky coordinates [deg] (``dec_deg`` in ``[-90, 90]``).

    Returns
    -------
    ra0, dec0 : tuple of (float, float)
        Canonicalized scene reference position [deg] (``ra0`` in ``[0, 360)``, ``dec0`` in ``[-90, 90]``).

    Raises
    ------
    ValueError
        If inputs are empty, non-1D, mismatched in length, non-finite, out of range, or
        form an antipodal configuration (resultant norm ``<= 1e-12``).
    """
    _check_series_index_match(ra_deg, dec_deg)
    ra_c, dec_c = _canonicalize_1d_sky_coords(ra_deg, dec_deg, caller="compute_scene_reference")
    if ra_c.size == 0:
        raise ValueError("compute_scene_reference requires at least one coordinate.")
    if ra_c.size == 1:
        return float(ra_c[0]), float(dec_c[0])

    order = np.lexsort((dec_c, ra_c))
    vec_sum = np.sum(_sky_to_unit_vectors_canon(ra_c[order], dec_c[order]), axis=0)
    norm = float(np.linalg.norm(vec_sum))
    if norm <= _ANTIPODAL_NORM_MIN:
        raise ValueError("Scene coordinates have near-zero resultant vector (antipodal configuration).")
    vx, vy, vz = vec_sum / norm
    ra0_raw = math.degrees(math.atan2(float(vy), float(vx)))
    dec0_raw = math.degrees(math.atan2(float(vz), math.hypot(float(vx), float(vy))))
    ra0_c, dec0_c = canonicalize_sky_coords(ra0_raw, dec0_raw)
    return float(ra0_c), float(dec0_c)


def read_uniform_pixel_scale(obstable: ObsTable, *, survey_name: str) -> float:
    """Read and validate a uniform strictly positive ``pixel_scale`` [arcsec / pixel].

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table containing scalar, per-band, or per-row ``pixel_scale``.
    survey_name : str
        Survey name included in diagnostic error messages.

    Returns
    -------
    float
        Uniform native pixel scale [arcsec / pixel] (uniform within ``rel_tol=1e-12``).

    Raises
    ------
    CompatibilityError
        If ``pixel_scale`` is missing, ``obstable`` is empty, any value is invalid or
        non-positive, a per-band mapping lacks a ``filter`` Series, or values are non-uniform.
    """
    if "pixel_scale" not in obstable:
        raise CompatibilityError(f"Survey {survey_name!r} ObsTable is missing 'pixel_scale'.")
    if len(obstable) == 0:
        raise CompatibilityError(f"Survey {survey_name!r} ObsTable is empty; no uniform pixel_scale.")

    raw = obstable["pixel_scale"]
    if isinstance(raw, Mapping):
        if "filter" not in obstable or not isinstance(obstable["filter"], pd.Series):
            raise CompatibilityError(
                f"Survey {survey_name!r} per-band 'pixel_scale' requires a 'filter' column."
            )
        bands = _unique_obstable_filters(obstable, survey_name=survey_name)
        scales: list[float] = []
        for band in bands:
            if band not in raw:
                raise CompatibilityError(
                    f"Survey {survey_name!r} 'pixel_scale' mapping is missing filter {band!r}."
                )
            try:
                scales.append(
                    require_float(raw[band], name=f"pixel_scale[{band!r}]", min_val=0.0, strict_min=True)
                )
            except (ValueError, TypeError) as exc:
                raise CompatibilityError(f"Survey {survey_name!r} has invalid 'pixel_scale': {exc}") from exc
        lo, hi = min(scales), max(scales)
    else:
        is_scalar = pd.api.types.is_scalar(raw)
        idx = np.array([0], dtype=np.int64) if is_scalar else np.arange(len(obstable), dtype=np.int64)
        try:
            arr = _read_obstable_positive_floats(obstable, "pixel_scale", idx)
        except (ValueError, TypeError) as exc:
            raise CompatibilityError(f"Survey {survey_name!r} has invalid 'pixel_scale': {exc}") from exc
        if is_scalar:
            return float(arr[0])
        lo, hi = float(arr.min()), float(arr.max())

    if not math.isclose(lo, hi, rel_tol=_UNIFORM_SCALE_RTOL, abs_tol=0.0):
        raise CompatibilityError(
            f"Survey {survey_name!r} requires uniform 'pixel_scale', got [{lo}, {hi}] arcsec/pixel."
        )
    return lo


def _survey_grid_summary(obstable: ObsTable, *, survey_name: str) -> tuple[float, float]:
    """Return memoized ``(uniform_pixel_scale, max_psf_sigma_arcsec)`` for ``obstable``."""
    n_obs = len(obstable)
    cached = _SURVEY_GRID_CACHE.get(obstable)
    if cached is not None and cached[0] == n_obs:
        return cached[1], cached[2]
    pixel_scale = read_uniform_pixel_scale(obstable, survey_name=survey_name)
    try:
        sigmas = compute_psf_sigma(obstable, np.arange(n_obs, dtype=np.int64))
    except (ValueError, TypeError) as exc:
        raise CompatibilityError(f"Survey {survey_name!r} ObsTable has invalid PSF metadata: {exc}") from exc
    max_sigma = float(np.max(sigmas))
    _SURVEY_GRID_CACHE[obstable] = (n_obs, pixel_scale, max_sigma)
    return pixel_scale, max_sigma


def visit_plane_layout(
    sampler: KeyedSampler,
    obs_idx: int,
    comp_ra: ArrayLike,
    comp_dec: ArrayLike,
    *,
    rotation: float,
    pixel_scale: float,
    image_cutout_size: int,
    filter_border_px: int,
) -> tuple[int, int, int, int]:
    """Compute the visit-lattice bounding rectangle ``(ny, nx, origin_i, origin_j)`` for a scene.

    All scenes sharing a visit land on the exact same integer pixel lattice anchored at
    the visit pointing with orientation ``rotation`` (East of North). Each component sits
    at least ``ceil(image_cutout_size / 2) + 1 + CENTER_SLACK_PX`` native pixels inside
    ``valid_bounds`` after insetting by ``filter_border_px`` on every side. Guaranteed
    containment inside :func:`build_scene_grid` holds for
    ``filter_border_px <= MAX_ALARD_LUPTON_HALF_WIDTH_PX + DECORR_BORDER_PX`` (``25 px``)
    and standard wide-field focal-plane offsets.

    Parameters
    ----------
    sampler : KeyedSampler
        Sampler supplying visit pointing coordinates via ``sky_to_tangent``.
    obs_idx : int
        Visit index into ``sampler``'s attached ``ObsTable``.
    comp_ra, comp_dec : array-like of float
        Non-empty sky coordinates [deg] of active scene components.
    rotation : float
        East-of-North visit frame rotation angle [deg].
    pixel_scale : float
        Uniform strictly positive native pixel scale [arcsec / pixel].
    image_cutout_size : int
        Square image cutout width [native pixels] (``>= 1``).
    filter_border_px : int
        Kernel/decorrelation border margin [native pixels] (``>= 0``).

    Returns
    -------
    ny, nx, origin_i, origin_j : tuple of (int, int, int, int)
        Visit-plane array shape ``(ny, nx)`` and integer lattice origin offsets
        ``(origin_i, origin_j)`` [native pixels].

    Raises
    ------
    IndexError
        If ``obs_idx`` is outside ``[0, len(sampler.obstable))``.
    ValueError, TypeError
        If scalar parameters are invalid or boolean, component arrays are empty or
        have mismatched Series indexes, or projected/padded pixel coordinates are
        non-finite or exceed ``_MAX_LATTICE_COORD``.
    """
    obs_idx_i = require_int(obs_idx, name="obs_idx")
    obstable = sampler._require_obstable()
    n_obs = len(obstable)
    if obs_idx_i < 0 or obs_idx_i >= n_obs:
        raise IndexError(f"obs_idx must lie in [0, {n_obs}), got {obs_idx_i}.")
    cutout_sz = require_int(image_cutout_size, name="image_cutout_size", min_val=1)
    border_px = require_int(filter_border_px, name="filter_border_px", min_val=0)
    scale = require_float(pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True)
    rot = require_float(rotation, name="rotation")
    _check_series_index_match(comp_ra, comp_dec)
    x_e, y_n = sampler.sky_to_tangent(comp_ra, comp_dec, obs_idx_i)
    if x_e.size == 0:
        raise ValueError("visit_plane_layout requires at least one component.")
    x_f, y_f = rotate_tangent_to_frame(x_e, y_n, rot)
    i_b = x_f / scale
    j_b = y_f / scale
    if not (
        bool(np.all(np.abs(i_b) <= _MAX_LATTICE_COORD)) and bool(np.all(np.abs(j_b) <= _MAX_LATTICE_COORD))
    ):
        raise ValueError("Visit pixel coordinates are non-finite or exceed safe lattice range.")

    pad = math.ceil(cutout_sz / 2) + 1 + CENTER_SLACK_PX + border_px
    origin_i = math.floor(float(np.min(i_b))) - pad
    origin_j = math.floor(float(np.min(j_b))) - pad
    i_max = math.ceil(float(np.max(i_b))) + pad
    j_max = math.ceil(float(np.max(j_b))) + pad
    if max(abs(origin_i), abs(origin_j), abs(i_max), abs(j_max)) > _MAX_LATTICE_COORD:
        raise ValueError("Padded visit-plane lattice bounds exceed safe lattice range.")
    return (j_max - origin_j + 1, i_max - origin_i + 1, origin_i, origin_j)


def build_scene_grid(
    components: ComponentTable,
    survey_info: SurveyInfo,
    *,
    stamp_size: int | None = None,
    image_cutout_size: int | None = None,
    extra_psf_support_px: int = 0,
) -> SceneGrid:
    """Build the deterministic north-up 2x-oversampled ``SceneGrid`` for a scene.

    Uses ``SCENE_OVERSAMPLING = 2``, ``visit_border_px = MAX_ALARD_LUPTON_HALF_WIDTH_PX +
    DECORR_BORDER_PX``, ``cutout_half_px = ceil(cutout_size / 2) + 1 + CENTER_SLACK_PX``
    (or ``0`` when neither cutout argument is given),
    ``psf_support_px = max(ceil(6.0 * max_psf_sigma / pixel_scale), extra_psf_support_px)``,
    ``half_native = ceil(sqrt(2) * (r_comp_px + cutout_half_px + visit_border_px + 1)) +
    LANCZOS3_BORDER_PX + ASTROMETRIC_MARGIN_PX + psf_support_px``,
    and ``n_native = 2 * scipy.fft.next_fast_len(half_native + 1, real=True)`` so the
    grid is even, 5-smooth, and centers ``(0, 0)`` at ``(ny // 2, nx // 2)``. Guaranteed
    containment of :func:`visit_plane_layout` planes holds for
    ``filter_border_px <= MAX_ALARD_LUPTON_HALF_WIDTH_PX + DECORR_BORDER_PX`` (``25 px``)
    and standard wide-field focal-plane offsets.

    Parameters
    ----------
    components : ComponentTable
        Non-empty table of active components belonging to the scene.
    survey_info : SurveyInfo
        Survey metadata supplying uniform ``pixel_scale`` [arcsec / pixel] and PSF widths.
        ``survey_info.obstable`` is assumed immutable after first use (matching ``KeyedSampler``);
        the memoized summary is keyed weakly on ``obstable`` and invalidated only if its length changes.
    stamp_size : int or None, optional
        Output stamp width [native pixels], or ``None``. Mutually exclusive with
        ``image_cutout_size``.
    image_cutout_size : int or None, optional
        Effective image synthesis cutout width [native pixels], or ``None``. Mutually
        exclusive with ``stamp_size``.
    extra_psf_support_px : int, optional
        Lower bound on PSF support half-width [native pixels] (e.g., from an anisotropic
        or empirical PSF model), defaulting to ``0``.

    Returns
    -------
    SceneGrid
        Square, even, 5-smooth north-up oversampled scene grid.

    Raises
    ------
    ValueError, TypeError
        If ``components.components`` is empty, both ``stamp_size`` and ``image_cutout_size``
        are supplied, the cutout size is not a positive integer, or
        ``extra_psf_support_px`` is negative or non-integer.
    CompatibilityError
        If ``survey_info.obstable`` lacks valid uniform ``pixel_scale`` or PSF metadata.
    """
    if stamp_size is not None and image_cutout_size is not None:
        raise ValueError("Specify at most one of 'stamp_size' or 'image_cutout_size'.")
    if stamp_size is not None:
        resolved_cutout_size: int | None = require_int(stamp_size, name="stamp_size", min_val=1)
    elif image_cutout_size is not None:
        resolved_cutout_size = require_int(image_cutout_size, name="image_cutout_size", min_val=1)
    else:
        resolved_cutout_size = None
    extra_psf = require_int(extra_psf_support_px, name="extra_psf_support_px", min_val=0)

    ra_col = components.components["ra"].to_numpy(dtype=np.float64)
    dec_col = components.components["dec"].to_numpy(dtype=np.float64)
    ra0, dec0 = compute_scene_reference(ra_col, dec_col)
    pixel_scale, max_psf_sigma = _survey_grid_summary(
        survey_info.obstable, survey_name=survey_info.survey_name
    )
    x_comp, y_comp = sky_to_tangent(ra_col, dec_col, ra0, dec0)
    r_comp_px = float(np.max(np.hypot(x_comp, y_comp))) / pixel_scale
    psf_support_px = max(math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * max_psf_sigma / pixel_scale), extra_psf)
    cutout_half_px = (
        math.ceil(resolved_cutout_size / 2) + 1 + CENTER_SLACK_PX if resolved_cutout_size is not None else 0
    )
    visit_border_px = MAX_ALARD_LUPTON_HALF_WIDTH_PX + DECORR_BORDER_PX
    half_native = (
        math.ceil(math.sqrt(2.0) * (r_comp_px + cutout_half_px + visit_border_px + 1))
        + LANCZOS3_BORDER_PX
        + ASTROMETRIC_MARGIN_PX
        + psf_support_px
    )
    pad_native_px = half_native - math.ceil(math.sqrt(2.0) * r_comp_px)
    n_native = 2 * int(fft.next_fast_len(half_native + 1, real=True))
    nx = ny = SCENE_OVERSAMPLING * n_native
    return SceneGrid(
        ra0, dec0, pixel_scale, SCENE_OVERSAMPLING, nx, ny, -(nx // 2), -(ny // 2), pad_native_px
    )


def scene_grid_for(work: Workspace) -> SceneGrid:
    """Build the canonical ``SceneGrid`` for the active workspace scene.

    Reads ``work["components"]``, ``work.survey_info``, ``work.image_cutout_size``, and
    ``work["psf"].max_native_support_half_width() or 0`` and delegates to
    :func:`build_scene_grid`.

    Parameters
    ----------
    work : Workspace
        Active stage workspace providing ``components`` and ``psf`` products.

    Returns
    -------
    SceneGrid
        Square, even, 5-smooth north-up oversampled scene grid matching the workspace
        cutout width and PSF support bound.

    Raises
    ------
    WorkspaceAccessError
        If called outside a stage scope that declares reads on ``"components"`` and ``"psf"``.
    ValueError, TypeError, CompatibilityError
        Propagated from :func:`build_scene_grid` if workspace inputs are invalid.
    """
    extra_psf = work["psf"].max_native_support_half_width() or 0
    return build_scene_grid(
        work["components"],
        work.survey_info,
        image_cutout_size=work.image_cutout_size,
        extra_psf_support_px=extra_psf,
    )
