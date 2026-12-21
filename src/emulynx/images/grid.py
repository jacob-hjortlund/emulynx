"""Image-plane container, north-up oversampled scene grid, and survey scale helpers."""

from __future__ import annotations

import math
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy import fft

from .._validation import coerce_float64_array, is_missing_scalar, require_float, require_int
from ..components import ComponentTable
from ..exceptions import CompatibilityError
from ..hats_io import canonicalize_sky_coords, sky_to_unit_vectors
from ..sampler import _read_obstable_positive_floats, compute_psf_sigma, sky_to_tangent, tangent_to_sky

__all__ = [
    "MAX_ALARD_LUPTON_HALF_WIDTH_PX",
    "PSF_SUPPORT_SIGMA_MULTIPLIER",
    "SCENE_OVERSAMPLING",
    "ImagePlane",
    "SceneGrid",
    "build_scene_grid",
    "compute_scene_reference",
]

MAX_ALARD_LUPTON_HALF_WIDTH_PX: int = 17
"""Maximum Alard-Lupton convolution kernel half-width [native pixels] (up to 35 px)."""

SCENE_OVERSAMPLING: int = 2
"""Oversampling factor of the north-up scene grid relative to native pixel scale."""

PSF_SUPPORT_SIGMA_MULTIPLIER: float = 6.0
"""PSF padding half-width multiplier in units of max equal-area Gaussian ``sigma``."""

_ANTIPODAL_NORM_MIN: float = 1e-12
_UNIFORM_SCALE_RTOL: float = 1e-12

_SURVEY_GRID_CACHE: weakref.WeakKeyDictionary[ObsTable, tuple[float, float]] = weakref.WeakKeyDictionary()
_SURVEY_FILTER_CACHE: weakref.WeakKeyDictionary[ObsTable, tuple[str, ...] | None] = (
    weakref.WeakKeyDictionary()
)


def _canonicalize_scalar_sky_ref(ra0: float, dec0: float) -> tuple[float, float]:
    """Validate and canonicalize scalar tangent-point ``(ra0, dec0)`` coordinates [deg]."""
    ra_raw = require_float(ra0, name="ra0")
    dec_raw = require_float(dec0, name="dec0", min_val=-90.0, max_val=90.0)
    ra_c, dec_c = canonicalize_sky_coords(ra_raw, dec_raw)
    return float(ra_c), float(dec_c)


def _validate_unit_slice(slc: slice, length: int, *, name: str) -> tuple[int, int]:
    """Validate a non-empty unit-step slice against axis ``length`` and return ``(start, stop)``."""
    if slc.step not in (None, 1):
        raise ValueError(f"{name} must have unit step (None or 1), got step={slc.step!r}.")
    start, stop, _ = slc.indices(length)
    if stop <= start:
        raise ValueError(f"{name} must select at least one pixel, got {slc!r} for length {length}.")
    return start, stop


class _NorthUpWCSMixin:
    """Shared north-up tangent-plane WCS methods for ``ImagePlane`` and ``SceneGrid``."""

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

    def _check_north_up(self) -> None:
        """Raise ``NotImplementedError`` when ``rotation`` is non-zero."""
        if self.rotation != 0.0:
            raise NotImplementedError(
                f"Non-zero rotation ({self.rotation} deg) is not supported by north-up WCS methods."
            )

    def pixel_to_plane(self, i: ArrayLike, j: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert 0-based pixel coordinates ``(i, j)`` to tangent-plane offsets [arcsec].

        Uses ``+i = +x = East`` and ``+j = +y = North`` with
        ``x = (i + origin_i) * pixel_scale`` and ``y = (j + origin_j) * pixel_scale``.

        Parameters
        ----------
        i, j : array-like of float
            0-based pixel column (``+x``) and row (``+y``) coordinates.

        Returns
        -------
        x_arcsec, y_arcsec : tuple of numpy.ndarray of float64
            Tangent-plane offsets in arcseconds [arcsec], broadcast shape.

        Raises
        ------
        NotImplementedError
            If ``rotation != 0.0``.
        ValueError
            If any input coordinate is non-finite or non-numeric.
        """
        self._check_north_up()
        i_arr, j_arr = np.broadcast_arrays(
            coerce_float64_array(i, name="i"),
            coerce_float64_array(j, name="j"),
        )
        if not (bool(np.all(np.isfinite(i_arr))) and bool(np.all(np.isfinite(j_arr)))):
            raise ValueError("Pixel coordinates (i, j) must be finite.")
        x = (i_arr + self.origin_i) * self.pixel_scale
        y = (j_arr + self.origin_j) * self.pixel_scale
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def plane_to_pixel(self, x: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert tangent-plane offsets ``(x, y)`` [arcsec] to 0-based pixel coordinates.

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
        NotImplementedError
            If ``rotation != 0.0``.
        ValueError
            If any input coordinate is non-finite or non-numeric.
        """
        self._check_north_up()
        x_arr, y_arr = np.broadcast_arrays(
            coerce_float64_array(x, name="x"),
            coerce_float64_array(y, name="y"),
        )
        if not (bool(np.all(np.isfinite(x_arr))) and bool(np.all(np.isfinite(y_arr)))):
            raise ValueError("Tangent-plane coordinates (x, y) must be finite.")
        i = x_arr / self.pixel_scale - self.origin_i
        j = y_arr / self.pixel_scale - self.origin_j
        return np.asarray(i, dtype=np.float64), np.asarray(j, dtype=np.float64)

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
        NotImplementedError
            If ``rotation != 0.0``.
        ValueError
            If any sky coordinate is non-finite, out of range, or beyond 90 deg from ``(ra0, dec0)``.
        """
        self._check_north_up()
        x, y = sky_to_tangent(ra, dec, self.ra0, self.dec0)
        return self.plane_to_pixel(x, y)

    def pixel_to_sky(self, i: ArrayLike, j: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Deproject 0-based pixel coordinates ``(i, j)`` back to sky ``(ra, dec)`` [deg].

        Parameters
        ----------
        i, j : array-like of float
            0-based pixel column (``+x``) and row (``+y``) coordinates.

        Returns
        -------
        ra_deg, dec_deg : tuple of numpy.ndarray of float64
            Canonical sky coordinates in degrees [deg] (``ra_deg`` in ``[0, 360)``,
            ``dec_deg`` in ``[-90, 90]``).

        Raises
        ------
        NotImplementedError
            If ``rotation != 0.0``.
        ValueError
            If any input pixel coordinate is non-finite or non-numeric.
        """
        self._check_north_up()
        x, y = self.pixel_to_plane(i, j)
        return tangent_to_sky(x, y, self.ra0, self.dec0)


@dataclass(frozen=True, eq=False)
class ImagePlane(_NorthUpWCSMixin):
    """Immutable 2D image array paired with tangent-plane WCS metadata.

    Array layout is ``(ny, nx)`` indexed as ``data[j, i]`` with 0-based pixel centers,
    where ``+i = +x = East`` and ``+j = +y = North`` when ``rotation == 0.0``.

    Parameters
    ----------
    data : numpy.ndarray of float64
        2D non-empty image array with shape ``(ny, nx)`` [nJy / pixel].
    variance : numpy.ndarray of float64 or None
        Optional 2D per-pixel variance array with shape matching ``data`` [(nJy / pixel)^2].
    ra0 : float
        Tangent-point right ascension in degrees [deg], canonicalized into ``[0, 360)``.
    dec0 : float
        Tangent-point declination in degrees [deg] in ``[-90, 90]``.
    rotation : float
        Position-angle rotation in degrees [deg] (``0.0`` for north-up frames).
    pixel_scale : float
        Uniform pixel scale in arcseconds per pixel [arcsec / pixel] (strictly positive).
    origin_i : int
        Integer pixel offset along ``+x`` (column) such that ``x = (i + origin_i) * pixel_scale``.
    origin_j : int
        Integer pixel offset along ``+y`` (row) such that ``y = (j + origin_j) * pixel_scale``.
    """

    data: NDArray[np.float64]
    variance: NDArray[np.float64] | None
    ra0: float
    dec0: float
    rotation: float
    pixel_scale: float
    origin_i: int
    origin_j: int

    def __post_init__(self) -> None:
        data_arr = coerce_float64_array(self.data, name="data")
        if data_arr.ndim != 2 or data_arr.shape[0] == 0 or data_arr.shape[1] == 0:
            raise ValueError(f"ImagePlane data must be a non-empty 2D array, got shape {data_arr.shape}.")
        object.__setattr__(self, "data", data_arr)
        if self.variance is not None:
            var_arr = coerce_float64_array(self.variance, name="variance")
            if var_arr.shape != data_arr.shape:
                raise ValueError(
                    f"ImagePlane variance shape {var_arr.shape} must match data shape {data_arr.shape}."
                )
            object.__setattr__(self, "variance", var_arr)
        ra0_c, dec0_c = _canonicalize_scalar_sky_ref(self.ra0, self.dec0)
        object.__setattr__(self, "ra0", ra0_c)
        object.__setattr__(self, "dec0", dec0_c)
        object.__setattr__(self, "rotation", require_float(self.rotation, name="rotation"))
        object.__setattr__(
            self,
            "pixel_scale",
            require_float(self.pixel_scale, name="pixel_scale", min_val=0.0, strict_min=True),
        )
        object.__setattr__(self, "origin_i", require_int(self.origin_i, name="origin_i"))
        object.__setattr__(self, "origin_j", require_int(self.origin_j, name="origin_j"))

    @property
    def shape(self) -> tuple[int, int]:
        """Return image array shape ``(ny, nx)`` [pixels].

        Returns
        -------
        tuple of (int, int)
            Height ``ny`` and width ``nx`` in pixels.
        """
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    def subplane(self, *, j_slice: slice, i_slice: slice) -> ImagePlane:
        """Extract a rectangular sub-image with shifted pixel origins.

        Parameters
        ----------
        j_slice : slice
            Non-empty unit-step row (``+y`` / North) slice.
        i_slice : slice
            Non-empty unit-step column (``+x`` / East) slice.

        Returns
        -------
        ImagePlane
            View of the requested sub-region whose ``origin_i`` and ``origin_j`` are
            shifted by ``(i0, j0)`` so identical sky coordinates map to the same data values.

        Raises
        ------
        ValueError
            If either slice uses a non-unit step or selects zero pixels.
        """
        ny, nx = self.shape
        j0, j1 = _validate_unit_slice(j_slice, ny, name="j_slice")
        i0, i1 = _validate_unit_slice(i_slice, nx, name="i_slice")
        sub_var = None if self.variance is None else self.variance[j0:j1, i0:i1]
        return ImagePlane(
            data=self.data[j0:j1, i0:i1],
            variance=sub_var,
            ra0=self.ra0,
            dec0=self.dec0,
            rotation=self.rotation,
            pixel_scale=self.pixel_scale,
            origin_i=self.origin_i + i0,
            origin_j=self.origin_j + j0,
        )


@dataclass(frozen=True)
class SceneGrid(_NorthUpWCSMixin):
    """Deterministic north-up oversampled tangent-plane grid for a scene.

    Parameters
    ----------
    ra0 : float
        Scene tangent-point right ascension in degrees [deg], canonicalized into ``[0, 360)``.
    dec0 : float
        Scene tangent-point declination in degrees [deg] in ``[-90, 90]``.
    native_pixel_scale : float
        Survey native pixel scale in arcseconds per native pixel [arcsec / pixel] (``> 0``).
    oversampling : int
        Integer oversampling factor relative to ``native_pixel_scale`` (``>= 1``).
    nx : int
        Grid width in oversampled pixels (positive even integer).
    ny : int
        Grid height in oversampled pixels (positive even integer).
    origin_i : int
        Integer pixel offset along ``+x`` (column) such that ``x = (i + origin_i) * pixel_scale``.
    origin_j : int
        Integer pixel offset along ``+y`` (row) such that ``y = (j + origin_j) * pixel_scale``.
    pad_native_px : int
        Non-negative padding half-width in native pixels (kernel + PSF support).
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
        ra0_c, dec0_c = _canonicalize_scalar_sky_ref(self.ra0, self.dec0)
        object.__setattr__(self, "ra0", ra0_c)
        object.__setattr__(self, "dec0", dec0_c)
        object.__setattr__(
            self,
            "native_pixel_scale",
            require_float(self.native_pixel_scale, name="native_pixel_scale", min_val=0.0, strict_min=True),
        )
        object.__setattr__(
            self, "oversampling", require_int(self.oversampling, name="oversampling", min_val=1)
        )
        nx = require_int(self.nx, name="nx", min_val=2)
        ny = require_int(self.ny, name="ny", min_val=2)
        if nx % 2 != 0 or ny % 2 != 0:
            raise ValueError(f"SceneGrid dimensions must be even, got (ny={ny}, nx={nx}).")
        object.__setattr__(self, "nx", nx)
        object.__setattr__(self, "ny", ny)
        object.__setattr__(self, "origin_i", require_int(self.origin_i, name="origin_i"))
        object.__setattr__(self, "origin_j", require_int(self.origin_j, name="origin_j"))
        object.__setattr__(
            self, "pad_native_px", require_int(self.pad_native_px, name="pad_native_px", min_val=0)
        )

    @property
    def pixel_scale(self) -> float:
        """Return oversampled pixel scale [arcsec / pixel].

        Returns
        -------
        float
            ``native_pixel_scale / oversampling`` in arcseconds per oversampled pixel.
        """
        return self.native_pixel_scale / self.oversampling

    @property
    def shape(self) -> tuple[int, int]:
        """Return oversampled grid shape ``(ny, nx)`` [pixels].

        Returns
        -------
        tuple of (int, int)
            Height ``ny`` and width ``nx`` in oversampled pixels.
        """
        return (self.ny, self.nx)

    @property
    def rotation(self) -> float:
        """Return grid position-angle rotation [deg], always ``0.0`` (north-up).

        Returns
        -------
        float
            ``0.0`` degrees.
        """
        return 0.0


def compute_scene_reference(ra_deg: ArrayLike, dec_deg: ArrayLike) -> tuple[float, float]:
    """Compute a permutation-invariant spherical-mean tangent point ``(ra0, dec0)`` [deg].

    Canonicalizes coordinates, sorts by ``(ra, dec)`` before summing 3D unit vectors so
    arbitrary input permutations yield bit-identical floating-point results, and avoids
    RA=0/360 wraparound and polar coordinate singularities.

    Parameters
    ----------
    ra_deg, dec_deg : 1D array-like of float
        Non-empty equal-length sky coordinate arrays in degrees [deg]
        (``dec_deg`` in ``[-90, 90]``).

    Returns
    -------
    ra0, dec0 : tuple of (float, float)
        Canonicalized scene reference sky position in degrees [deg]
        (``ra0`` in ``[0, 360)``, ``dec0`` in ``[-90, 90]``).

    Raises
    ------
    ValueError
        If inputs are empty, non-1D, mismatched in length, non-finite, out of range, or
        form an antipodal configuration with near-zero resultant vector norm (``<= 1e-12``).
    """
    ra_arr = coerce_float64_array(ra_deg, name="ra_deg")
    dec_arr = coerce_float64_array(dec_deg, name="dec_deg")
    if ra_arr.ndim != 1 or dec_arr.ndim != 1:
        raise ValueError("compute_scene_reference expects 1D ra_deg and dec_deg arrays.")
    if ra_arr.shape[0] != dec_arr.shape[0]:
        raise ValueError(
            f"compute_scene_reference ra_deg and dec_deg lengths must match "
            f"({ra_arr.shape[0]} vs {dec_arr.shape[0]})."
        )
    if ra_arr.size == 0:
        raise ValueError("compute_scene_reference requires at least one coordinate.")

    ra_c, dec_c = canonicalize_sky_coords(ra_arr, dec_arr)
    order = np.lexsort((dec_c, ra_c))
    ra_s = ra_c[order]
    dec_s = dec_c[order]
    if ra_s.size == 1:
        return float(ra_s[0]), float(dec_s[0])

    vec_sum = np.sum(sky_to_unit_vectors(ra_s, dec_s), axis=0)
    norm = float(np.linalg.norm(vec_sum))
    if norm <= _ANTIPODAL_NORM_MIN:
        raise ValueError("Scene coordinates have near-zero resultant vector (antipodal configuration).")
    vx, vy, vz = vec_sum / norm
    ra0_raw = math.degrees(math.atan2(float(vy), float(vx)))
    dec0_raw = math.degrees(math.asin(max(-1.0, min(1.0, float(vz)))))
    ra0_c, dec0_c = canonicalize_sky_coords(ra0_raw, dec0_raw)
    return float(ra0_c), float(dec0_c)


def _survey_filter_names(obstable: ObsTable) -> tuple[str, ...] | None:
    """Return memoized sorted unique filter names for ``obstable``, or ``None`` if absent."""
    if obstable in _SURVEY_FILTER_CACHE:
        return _SURVEY_FILTER_CACHE[obstable]
    if "filter" not in obstable:
        _SURVEY_FILTER_CACHE[obstable] = None
        return None
    raw_filters = obstable.filters
    for flt in raw_filters:
        if is_missing_scalar(flt):
            raise ValueError("ObsTable 'filter' contains missing value.")
    names = tuple(sorted({str(flt) for flt in raw_filters}))
    _SURVEY_FILTER_CACHE[obstable] = names
    return names


def read_uniform_pixel_scale(obstable: ObsTable, *, survey_name: str) -> float:
    """Read and validate a uniform strictly positive ``pixel_scale`` [arcsec / pixel].

    Supports scalar survey values, per-band ``Mapping`` values (validated once per
    distinct filter), and per-row arrays/Series (requiring all rows to agree within
    ``rel_tol=1e-12``).

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table containing ``pixel_scale``.
    survey_name : str
        Survey name included in diagnostic error messages.

    Returns
    -------
    float
        Uniform pixel scale in arcseconds per native pixel [arcsec / pixel].

    Raises
    ------
    CompatibilityError
        If ``pixel_scale`` is missing, ``obstable`` is empty, any value is invalid or
        non-positive, a per-band mapping cannot be resolved, or values are non-uniform.
    """
    if "pixel_scale" not in obstable:
        raise CompatibilityError(
            f"Survey {survey_name!r} ObsTable is missing required 'pixel_scale' column or metadata."
        )
    if len(obstable) == 0:
        raise CompatibilityError(
            f"Survey {survey_name!r} ObsTable is empty; cannot determine uniform pixel_scale."
        )

    raw = obstable["pixel_scale"]
    try:
        if pd.api.types.is_scalar(raw):
            return float(
                _read_obstable_positive_floats(obstable, "pixel_scale", np.array([0], dtype=np.int64))[0]
            )
        if isinstance(raw, Mapping):
            if "filter" not in obstable:
                raise CompatibilityError(
                    f"Survey {survey_name!r} ObsTable has per-band 'pixel_scale' but is missing 'filter'."
                )
            rep_idx = np.flatnonzero(~obstable["filter"].duplicated().to_numpy()).astype(np.int64, copy=False)
            arr = _read_obstable_positive_floats(obstable, "pixel_scale", rep_idx)
        else:
            all_idx = np.arange(len(obstable), dtype=np.int64)
            arr = _read_obstable_positive_floats(obstable, "pixel_scale", all_idx)
    except ValueError as exc:
        raise CompatibilityError(f"Survey {survey_name!r} has invalid 'pixel_scale': {exc}") from exc

    lo = float(arr.min())
    hi = float(arr.max())
    if not math.isclose(lo, hi, rel_tol=_UNIFORM_SCALE_RTOL, abs_tol=0.0):
        raise CompatibilityError(
            f"Survey {survey_name!r} requires a uniform 'pixel_scale' across visits, "
            f"got values spanning [{lo}, {hi}] arcsec/pixel."
        )
    return lo


def _survey_grid_summary(obstable: ObsTable, *, survey_name: str) -> tuple[float, float]:
    """Return memoized ``(uniform_pixel_scale, max_psf_sigma_arcsec)`` for ``obstable``."""
    cached = _SURVEY_GRID_CACHE.get(obstable)
    if cached is not None:
        return cached
    pixel_scale = read_uniform_pixel_scale(obstable, survey_name=survey_name)
    try:
        sigmas = compute_psf_sigma(obstable, np.arange(len(obstable), dtype=np.int64))
    except ValueError as exc:
        raise CompatibilityError(f"Survey {survey_name!r} ObsTable has invalid PSF metadata: {exc}") from exc
    summary = (pixel_scale, float(np.max(sigmas)))
    _SURVEY_GRID_CACHE[obstable] = summary
    return summary


def build_scene_grid(
    components: ComponentTable,
    survey_info: SurveyInfo,
    *,
    stamp_size: int | None = None,
) -> SceneGrid:
    """Build the deterministic north-up 2x-oversampled ``SceneGrid`` for a scene.

    Uses locked constants (``SCENE_OVERSAMPLING = 2``, ``MAX_ALARD_LUPTON_HALF_WIDTH_PX = 17``,
    ``PSF_SUPPORT_SIGMA_MULTIPLIER = 6.0``) and chooses an even, 5-smooth FFT-friendly native
    size via ``n_native = 2 * scipy.fft.next_fast_len((2 * half_native + 2) // 2, real=True)``
    so the tangent point ``(0, 0)`` lies on exact integer pixel index ``(ny // 2, nx // 2)``.

    Parameters
    ----------
    components : ComponentTable
        Non-empty table of active components belonging to the scene.
    survey_info : SurveyInfo
        Survey metadata whose ``ObsTable`` supplies uniform ``pixel_scale`` [arcsec / pixel]
        and PSF width metadata.
    stamp_size : int or None, optional
        Output native stamp width in pixels [native pixels], or ``None`` for zero stamp margin.

    Returns
    -------
    SceneGrid
        Square, even, 5-smooth north-up oversampled scene grid.

    Raises
    ------
    ValueError
        If ``components.components`` is empty or ``stamp_size`` is non-positive.
    TypeError
        If ``stamp_size`` is a boolean or non-integer.
    CompatibilityError
        If ``survey_info.obstable`` lacks valid uniform ``pixel_scale`` or PSF width metadata.
    """
    if components.components.empty:
        raise ValueError("build_scene_grid requires a non-empty ComponentTable.")
    resolved_stamp_size = (
        None if stamp_size is None else require_int(stamp_size, name="stamp_size", min_val=1)
    )
    ra_col = components.components["ra"].to_numpy(dtype=np.float64)
    dec_col = components.components["dec"].to_numpy(dtype=np.float64)
    ra0, dec0 = compute_scene_reference(ra_col, dec_col)
    pixel_scale, max_psf_sigma = _survey_grid_summary(
        survey_info.obstable, survey_name=survey_info.survey_name
    )
    x_comp, y_comp = sky_to_tangent(ra_col, dec_col, ra0, dec0)
    r_comp_px = float(np.max(np.hypot(x_comp, y_comp))) / pixel_scale
    psf_support_px = math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * max_psf_sigma / pixel_scale)
    stamp_half_px = (resolved_stamp_size // 2) if resolved_stamp_size is not None else 0
    pad_native_px = MAX_ALARD_LUPTON_HALF_WIDTH_PX + psf_support_px
    half_native = math.ceil(math.sqrt(2.0) * (r_comp_px + stamp_half_px + pad_native_px))
    n_native = 2 * int(fft.next_fast_len((2 * half_native + 2) // 2, real=True))
    nx = ny = SCENE_OVERSAMPLING * n_native
    return SceneGrid(
        ra0=ra0,
        dec0=dec0,
        native_pixel_scale=pixel_scale,
        oversampling=SCENE_OVERSAMPLING,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=pad_native_px,
    )
