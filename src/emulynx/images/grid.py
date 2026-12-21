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

_SURVEY_GRID_CACHE: weakref.WeakKeyDictionary[ObsTable, tuple[int, float, float]] = (
    weakref.WeakKeyDictionary()
)


def _check_series_index_match(a: ArrayLike, b: ArrayLike) -> None:
    """Reject two pandas Series inputs whose indexes do not match."""
    if isinstance(a, pd.Series) and isinstance(b, pd.Series) and not a.index.equals(b.index):
        raise ValueError("Input coordinate Series must share identical indexes.")


def _canonicalize_scalar_sky_ref(ra0: float, dec0: float) -> tuple[float, float]:
    """Validate and canonicalize scalar tangent-point ``(ra0, dec0)`` coordinates [deg]."""
    ra_raw = require_float(ra0, name="ra0")
    dec_raw = require_float(dec0, name="dec0")
    ra_c, dec_c = canonicalize_sky_coords(ra_raw, dec_raw)
    return float(ra_c), float(dec_c)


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

        Parameters
        ----------
        i, j : array-like of float
            0-based pixel column (``+x`` East) and row (``+y`` North) coordinates.

        Returns
        -------
        x_arcsec, y_arcsec : tuple of numpy.ndarray of float64
            ``((i + origin_i) * pixel_scale, (j + origin_j) * pixel_scale)`` [arcsec].

        Raises
        ------
        NotImplementedError, ValueError
            If ``rotation != 0.0`` or any coordinate is non-finite/non-numeric.
        """
        self._check_north_up()
        i_arr, j_arr = _coerce_finite_pair(i, j, name_a="i", name_b="j", label="Pixel coordinates")
        return (
            np.asarray((i_arr + self.origin_i) * self.pixel_scale, dtype=np.float64),
            np.asarray((j_arr + self.origin_j) * self.pixel_scale, dtype=np.float64),
        )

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
        NotImplementedError, ValueError
            If ``rotation != 0.0`` or any coordinate is non-finite/non-numeric.
        """
        self._check_north_up()
        x_arr, y_arr = _coerce_finite_pair(x, y, name_a="x", name_b="y", label="Tangent-plane coordinates")
        return (
            np.asarray(x_arr / self.pixel_scale - self.origin_i, dtype=np.float64),
            np.asarray(y_arr / self.pixel_scale - self.origin_j, dtype=np.float64),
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
        NotImplementedError, ValueError
            If ``rotation != 0.0`` or sky coordinates are invalid / beyond 90 deg from ``(ra0, dec0)``.
        """
        _check_series_index_match(ra, dec)
        x, y = sky_to_tangent(ra, dec, self.ra0, self.dec0)
        return self.plane_to_pixel(x, y)

    def pixel_to_sky(self, i: ArrayLike, j: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Deproject 0-based pixel coordinates ``(i, j)`` back to sky ``(ra, dec)`` [deg].

        Parameters
        ----------
        i, j : array-like of float
            0-based pixel column (``+x`` East) and row (``+y`` North) coordinates.

        Returns
        -------
        ra_deg, dec_deg : tuple of numpy.ndarray of float64
            Sky coordinates in degrees [deg] (``ra_deg`` in ``[0, 360)``, ``dec_deg`` in ``[-90, 90]``).

        Raises
        ------
        NotImplementedError, ValueError
            If ``rotation != 0.0`` or any coordinate is non-finite/non-numeric.
        """
        x, y = self.pixel_to_plane(i, j)
        return tangent_to_sky(x, y, self.ra0, self.dec0)


@dataclass(frozen=True, eq=False)
class ImagePlane(_NorthUpWCSMixin):
    """Immutable 2D image array paired with tangent-plane WCS metadata (``(ny, nx)`` layout).

    Parameters
    ----------
    data : numpy.ndarray of float64
        2D non-empty image array ``data[j, i]`` [nJy / pixel].
    variance : numpy.ndarray of float64 or None
        Optional 2D variance array matching ``data.shape`` [(nJy / pixel)^2].
    ra0, dec0 : float
        Tangent-point sky coordinates [deg] (``ra0`` in ``[0, 360)``, ``dec0`` in ``[-90, 90]``).
    rotation : float
        Position-angle rotation [deg] (``0.0`` for north-up frames).
    pixel_scale : float
        Uniform strictly positive pixel scale [arcsec / pixel].
    origin_i, origin_j : int
        Integer pixel offsets along ``+x`` (East) and ``+y`` (North).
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
        ra0_c, dec0_c = _canonicalize_scalar_sky_ref(self.ra0, self.dec0)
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

    @property
    def shape(self) -> tuple[int, int]:
        """Return image array shape ``(ny, nx)`` [pixels]."""
        return (self.data.shape[0], self.data.shape[1])

    def subplane(self, *, j_slice: slice, i_slice: slice) -> ImagePlane:
        """Extract a rectangular sub-image view with shifted pixel origins.

        Parameters
        ----------
        j_slice, i_slice : slice
            Non-empty unit-step row (``+y`` North) and column (``+x`` East) slices.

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
        return replace(
            self,
            data=self.data[j0:j1, i0:i1],
            variance=None if self.variance is None else self.variance[j0:j1, i0:i1],
            origin_i=self.origin_i + i0,
            origin_j=self.origin_j + j0,
        )


@dataclass(frozen=True)
class SceneGrid(_NorthUpWCSMixin):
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
        Non-negative padding half-width [native pixels] (kernel + PSF support).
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
        ra0_c, dec0_c = _canonicalize_scalar_sky_ref(self.ra0, self.dec0)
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
        if "filter" not in obstable or not isinstance(flt_col := obstable["filter"], pd.Series):
            raise CompatibilityError(
                f"Survey {survey_name!r} per-band 'pixel_scale' requires a 'filter' column."
            )
        bands = obstable.filters
        if len(bands) == 0:
            bands = pd.unique(flt_col)
        scales: list[float] = []
        for band in bands:
            if pd.isna(band):
                raise CompatibilityError(f"Survey {survey_name!r} ObsTable 'filter' contains missing value.")
            if band not in raw:
                raise CompatibilityError(
                    f"Survey {survey_name!r} 'pixel_scale' mapping is missing filter {band!r}."
                )
            try:
                scales.append(
                    require_float(raw[band], name=f"pixel_scale[{band!r}]", min_val=0.0, strict_min=True)
                )
            except CompatibilityError:
                raise
            except (ValueError, TypeError) as exc:
                raise CompatibilityError(f"Survey {survey_name!r} has invalid 'pixel_scale': {exc}") from exc
        lo, hi = min(scales), max(scales)
    else:
        is_scalar = pd.api.types.is_scalar(raw)
        idx = np.array([0], dtype=np.int64) if is_scalar else np.arange(len(obstable), dtype=np.int64)
        try:
            arr = _read_obstable_positive_floats(obstable, "pixel_scale", idx)
        except CompatibilityError:
            raise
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
    except CompatibilityError:
        raise
    except (ValueError, TypeError) as exc:
        raise CompatibilityError(f"Survey {survey_name!r} ObsTable has invalid PSF metadata: {exc}") from exc
    summary = (pixel_scale, float(np.max(sigmas)))
    _SURVEY_GRID_CACHE[obstable] = (n_obs, summary[0], summary[1])
    return summary


def build_scene_grid(
    components: ComponentTable,
    survey_info: SurveyInfo,
    *,
    stamp_size: int | None = None,
) -> SceneGrid:
    """Build the deterministic north-up 2x-oversampled ``SceneGrid`` for a scene.

    Uses ``SCENE_OVERSAMPLING = 2``, ``MAX_ALARD_LUPTON_HALF_WIDTH_PX = 17``,
    ``PSF_SUPPORT_SIGMA_MULTIPLIER = 6.0``, and
    ``n_native = 2 * scipy.fft.next_fast_len(half_native + 1, real=True)`` so
    the grid is even, 5-smooth, and centers ``(0, 0)`` at ``(ny // 2, nx // 2)``.

    Parameters
    ----------
    components : ComponentTable
        Non-empty table of active components belonging to the scene.
    survey_info : SurveyInfo
        Survey metadata supplying uniform ``pixel_scale`` [arcsec / pixel] and PSF widths.
        ``survey_info.obstable`` is assumed immutable after first use (matching ``KeyedSampler``);
        the memoized summary is keyed weakly on ``obstable`` and invalidated only if its length changes.
    stamp_size : int or None, optional
        Output stamp width [native pixels], or ``None`` for zero stamp margin.

    Returns
    -------
    SceneGrid
        Square, even, 5-smooth north-up oversampled scene grid.

    Raises
    ------
    ValueError, TypeError
        If ``components.components`` is empty or ``stamp_size`` is not a positive integer.
    CompatibilityError
        If ``survey_info.obstable`` lacks valid uniform ``pixel_scale`` or PSF metadata.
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
    n_native = 2 * int(fft.next_fast_len(half_native + 1, real=True))
    nx = ny = SCENE_OVERSAMPLING * n_native
    return SceneGrid(
        ra0, dec0, pixel_scale, SCENE_OVERSAMPLING, nx, ny, -(nx // 2), -(ny // 2), pad_native_px
    )
