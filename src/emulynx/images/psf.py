"""PSF profile specifications, radial PSF rendering, ``UsePSF`` stage, and ``psf_to_fourier``."""

from __future__ import annotations

import functools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize

from .._validation import require_float, require_int
from ..exceptions import CompatibilityError
from ..sampler import check_psf_sigma_compatibility, rotate_tangent_to_frame
from ..stages import PSFStage
from ..workspace import GaussianPSFModel, PSFGridSpec, PSFModel, Workspace
from ._kolmogorov import KOLMOGOROV_C_A, eval_kolmogorov, kolmogorov_u_hm
from ._resample import LANCZOS3_BORDER_PX, lanczos3_resample
from .grid import PSF_SUPPORT_SIGMA_MULTIPLIER, SceneGrid

__all__ = [
    "Gaussian",
    "Kolmogorov",
    "Moffat",
    "PSFProfile",
    "RadialPSF",
    "RadialPSFModel",
    "UsePSF",
    "psf_native_half_width",
    "psf_to_fourier",
    "render_native_psf_stamp",
    "rotate_psf_kernel",
]

_ADAPTIVE_MOMENT_RTOL: float = 1e-11
_ADAPTIVE_MOMENT_MAX_ITER: int = 250
_ADAPTIVE_MOMENT_T_MAX: float = 40.0
_ADAPTIVE_MOMENT_CORE_SPLIT: float = 8.0
_RADIAL_PROBE_LINEAR: int = 65
_RADIAL_PROBE_PTS_PER_DECADE: int = 40
_RADIAL_QUAD_STEP: float = 4.0


def _radial_probe_grid(r_max: float) -> NDArray[np.float64]:
    """Build a sorted multi-scale probe grid on ``[0, r_max]`` with linear and log coverage."""
    u_lo = max(r_max * 1e-12, min(r_max * 1e-8, 1e-6))
    n_geom = int(math.ceil(math.log10(r_max / u_lo) * _RADIAL_PROBE_PTS_PER_DECADE)) + 1
    lin = np.linspace(0.0, r_max, _RADIAL_PROBE_LINEAR, dtype=np.float64)
    geom = np.geomspace(u_lo, r_max, n_geom, dtype=np.float64)
    return np.unique(np.concatenate([lin, geom]))


def _geometric_breakpoints(start: float, stop: float) -> list[float]:
    """Return strictly interior geometric breakpoints ``start * _RADIAL_QUAD_STEP**k`` in ``(0, stop)``."""
    pts: list[float] = []
    limit_hi = stop * (1.0 - 1e-12)
    u = start
    while u > 0.0 and u < limit_hi:
        pts.append(u)
        u *= _RADIAL_QUAD_STEP
    return pts


def _solve_radial_adaptive_moment(
    eval_scalar: Callable[[float], float],
    r_max: float,
    *,
    init_c_m: float,
    u_hm: float | None = None,
) -> float:
    """Solve the Hirata & Seljak (2003) dimensionless adaptive moment ``c_M`` on ``[0, r_max]``."""
    c_m = float(init_c_m)

    for _ in range(_ADAPTIVE_MOMENT_MAX_ITER):
        scale = math.sqrt(c_m)
        t_max = _ADAPTIVE_MOMENT_T_MAX if math.isinf(r_max) else min(r_max / scale, _ADAPTIVE_MOMENT_T_MAX)
        t_start = 1.0 if u_hm is None else min(1.0, u_hm / scale)
        pts = _geometric_breakpoints(t_start, min(t_max, _ADAPTIVE_MOMENT_CORE_SPLIT))
        if t_max * (1.0 - 1e-12) > _ADAPTIVE_MOMENT_CORE_SPLIT:
            pts.append(_ADAPTIVE_MOMENT_CORE_SPLIT)
        quad_pts = pts or None
        quad_limit = max(200, len(pts) + 100)

        def _num(t: float, _s: float = scale) -> float:
            return (t * t * t) * eval_scalar(_s * t) * math.exp(-0.5 * t * t)

        def _den(t: float, _s: float = scale) -> float:
            return t * eval_scalar(_s * t) * math.exp(-0.5 * t * t)

        num, _ = integrate.quad(_num, 0.0, t_max, epsabs=0.0, epsrel=1e-12, limit=quad_limit, points=quad_pts)
        den, _ = integrate.quad(_den, 0.0, t_max, epsabs=0.0, epsrel=1e-12, limit=quad_limit, points=quad_pts)
        if not (math.isfinite(den) and den > 0.0 and math.isfinite(num) and num > 0.0):
            raise ValueError("Adaptive moment integrals must be finite and positive.")
        c_next = c_m * (num / den)
        if abs(c_next - c_m) < _ADAPTIVE_MOMENT_RTOL * abs(c_next):
            return c_next
        c_m = c_next

    raise ValueError(
        f"Radial adaptive moment solver failed to converge within {_ADAPTIVE_MOMENT_MAX_ITER} iterations."
    )


@functools.lru_cache(maxsize=64)
def _gauss_legendre_nodes(order: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return cached read-only Gauss-Legendre ``(nodes, weights)`` mapped to ``[-0.5, 0.5]``."""
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(order)
    nodes = np.asarray(0.5 * raw_nodes, dtype=np.float64)
    weights = np.asarray(0.5 * raw_weights, dtype=np.float64)
    nodes.flags.writeable = False
    weights.flags.writeable = False
    return nodes, weights


def _integrate_pixels_gl(
    eval_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    y_pts: NDArray[np.float64],
    x_pts: NDArray[np.float64],
    s: float,
    pix_scale: float,
    order: int,
) -> NDArray[np.float64]:
    """Stream 2D ``order x order`` Gauss-Legendre pixel integrals over flattened ``(y_pts, x_pts)``."""
    nodes, weights = _gauss_legendre_nodes(order)
    inv_s = 1.0 / s
    y_nodes = y_pts[:, None] + (nodes * pix_scale)[None, :]
    y_nodes_sq = y_nodes * y_nodes
    acc = np.zeros(x_pts.shape[0], dtype=np.float64)
    for x_node, wx in zip(nodes, weights, strict=True):
        dx_c = x_pts + float(x_node) * pix_scale
        u_blk = np.sqrt(y_nodes_sq + (dx_c * dx_c)[:, None]) * inv_s
        vals = np.asarray(eval_fn(u_blk), dtype=np.float64)
        acc += float(wx) * (vals @ weights)
    return acc


def _eval_moffat(u: NDArray[np.float64], beta: float) -> NDArray[np.float64]:
    """Evaluate the dimensionless Moffat profile ``(1 + u^2)^(-beta)``."""
    return np.asarray(np.exp(-beta * np.log1p(u * u)), dtype=np.float64)


def _eval_moffat_scalar(u: float, beta: float) -> float:
    """Evaluate the scalar Moffat profile ``(1 + u^2)^(-beta)``."""
    return math.exp(-beta * math.log1p(u * u))


@functools.lru_cache(maxsize=64)
def _moffat_c_m(beta: float) -> float:
    """Return the cached dimensionless adaptive moment ``c_M`` for ``Moffat(beta)``."""
    return _solve_radial_adaptive_moment(
        functools.partial(_eval_moffat_scalar, beta=beta),
        math.inf,
        init_c_m=1.0 / (2.0 * beta - 1.0),
    )


@functools.lru_cache(maxsize=1)
def _kolmogorov_c_m() -> float:
    """Return the cached dimensionless adaptive moment ``c_M`` for ``Kolmogorov``."""
    u_hm = kolmogorov_u_hm()
    return _solve_radial_adaptive_moment(
        lambda u: float(eval_kolmogorov(u)),
        math.inf,
        init_c_m=(u_hm * u_hm) / (2.0 * math.log(2.0)),
        u_hm=u_hm,
    )


def _evaluate_radial_profile(
    profile_fn: Callable[[NDArray[np.float64]], ArrayLike],
    u: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate ``profile_fn(u)`` and validate matching shape and finite non-negative values."""
    vals = np.asarray(profile_fn(u), dtype=np.float64)
    if vals.shape != u.shape:
        raise ValueError(f"RadialPSF profile_fn must return shape {u.shape}, got {vals.shape}.")
    if not bool(np.all(np.isfinite(vals))) or bool(np.any(vals < 0.0)):
        raise ValueError("RadialPSF profile_fn must return finite non-negative values on [0, r_max].")
    return vals


class _TruncatedRadialEval:
    """Picklable radial evaluator normalized by ``f0`` and truncated to zero for ``u > r_max``."""

    def __init__(
        self,
        profile_fn: Callable[[NDArray[np.float64]], ArrayLike],
        f0: float,
        r_max: float,
    ) -> None:
        self._profile_fn = profile_fn
        self._f0 = f0
        self._r_max = r_max

    def __call__(self, u: ArrayLike) -> NDArray[np.float64]:
        u_arr = np.asarray(u, dtype=np.float64)
        inside = u_arr <= self._r_max
        if not bool(np.any(inside)):
            return np.zeros(u_arr.shape, dtype=np.float64)
        all_inside = bool(np.all(inside))
        u_1d = u_arr.ravel() if all_inside else u_arr[inside]
        norm = _evaluate_radial_profile(self._profile_fn, u_1d) / self._f0
        if all_inside:
            return np.asarray(norm.reshape(u_arr.shape), dtype=np.float64)
        out = np.zeros(u_arr.shape, dtype=np.float64)
        out[inside] = norm
        return out


class PSFProfile(ABC):
    """Abstract stateless, stdlib-picklable PSF profile specification."""

    @abstractmethod
    def bind(self, obstable: ObsTable) -> PSFModel:
        """Bind this profile specification to a survey ``ObsTable``.

        Parameters
        ----------
        obstable : ObsTable
            Survey observation table supplying visit PSF width metadata.

        Returns
        -------
        PSFModel
            Concrete per-visit PSF model for ``obstable``.
        """


class RadialPSFModel(PSFModel):
    """Equal-effective-area circularly symmetric radial PSF model.

    Delegates visit width extraction (``sigma_eq``) and ``effective_area`` directly
    to :class:`~emulynx.workspace.GaussianPSFModel`. The dimensionless radial profile
    ``eval_fn(u)`` (with ``u = r / s`` and ``eval_fn(0) == 1``) is scaled per visit
    by ``s = sigma_eq * sqrt(4 * pi / c_a)`` [arcsec].

    Parameters
    ----------
    obstable : ObsTable
        Survey observation table supplying ``psf_footprint``/``pixel_scale`` or ``seeing``.
    eval_fn : callable
        Stdlib-picklable vectorized radial evaluator ``eval_fn(u) -> ndarray`` for ``u >= 0``
        satisfying the non-negativity contract ``eval_fn(u) >= 0``.
    c_a : float
        Dimensionless effective-area constant ``I_1^2 / I_2`` (> 0, finite).
    u_hm : float
        Dimensionless half-maximum radius ``u`` where ``eval_fn(u) == 0.5`` (> 0, finite).
    c_m : float
        Dimensionless Hirata & Seljak (2003) adaptive-moment constant (> 0, finite).

    Raises
    ------
    ValueError
        If ``c_a``, ``u_hm``, or ``c_m`` is non-positive, non-finite, or boolean.
    """

    def __init__(
        self,
        obstable: ObsTable,
        *,
        eval_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        c_a: float,
        u_hm: float,
        c_m: float,
    ) -> None:
        self._gaussian = GaussianPSFModel(obstable)
        self._eval_fn = eval_fn
        c_a_val = require_float(c_a, name="c_a", min_val=0.0, strict_min=True)
        self._u_hm = require_float(u_hm, name="u_hm", min_val=0.0, strict_min=True)
        self._c_m = require_float(c_m, name="c_m", min_val=0.0, strict_min=True)
        self._scale_factor = math.sqrt(4.0 * math.pi / c_a_val)

    def _scale(self, obs_idx: int) -> float:
        """Return radial profile scale radius ``s`` [arcsec] for ``obs_idx``."""
        return self._gaussian._sigma(obs_idx) * self._scale_factor

    @property
    def is_isotropic(self) -> bool:
        """Return ``True`` because circular radial PSFs are rotationally symmetric."""
        return True

    def effective_area(self, obs_idx: int) -> float:
        """Return PSF effective area ``A_PSF`` [native pixel^2] for visit ``obs_idx``.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        float
            Effective PSF area in native pixel^2.
        """
        return self._gaussian.effective_area(obs_idx)

    def fwhm(self, obs_idx: int) -> float:
        """Return true profile FWHM ``2 * u_hm * s`` [arcsec] for visit ``obs_idx``.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        float
            PSF full width at half maximum in arcseconds.
        """
        return 2.0 * self._u_hm * self._scale(obs_idx)

    def adaptive_moments(self, obs_idx: int) -> tuple[float, float, float]:
        """Return circular PSF adaptive second moments ``(m, m, 0.0)`` [arcsec^2].

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.

        Returns
        -------
        ixx, iyy, ixy : tuple of (float, float, float)
            Adaptive second moments ``(c_m * s^2, c_m * s^2, 0.0)`` in arcsec^2.
        """
        s = self._scale(obs_idx)
        m = self._c_m * s * s
        return (m, m, 0.0)

    def render(self, obs_idx: int, grid_spec: PSFGridSpec) -> NDArray[np.float64]:
        """Render a unit-sum 2D radial PSF image for visit ``obs_idx`` on ``grid_spec``.

        Uses streamed ``q x q`` 2D Gauss-Legendre pixel convolution when
        ``grid_spec.convolve_pixel`` is True: ``q = 9`` (if ``fwhm < 1.5 * pixel_scale``)
        or ``q = 5`` on core pixels, and ``4 x 4`` Gauss-Legendre in far wings.

        Parameters
        ----------
        obs_idx : int
            Visit index into the survey's ``ObsTable``.
        grid_spec : PSFGridSpec
            Target rendering grid geometry and native-pixel convolution flag.

        Returns
        -------
        numpy.ndarray of float64
            2D array of shape ``grid_spec.shape`` normalized to unit sum.

        Raises
        ------
        ValueError
            If the rendered image contains non-finite values, negative weights, or
            non-positive total weight.
        """
        s = self._scale(obs_idx)
        ny, nx = grid_spec.shape
        pix_scale = grid_spec.pixel_scale
        step = pix_scale / grid_spec.oversampling
        dx, dy = grid_spec.center_offset

        x = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * step - dx
        y = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * step - dy
        r = np.hypot(y[:, None], x[None, :])

        if not grid_spec.convolve_pixel:
            img = np.asarray(self._eval_fn(r / s), dtype=np.float64)
        else:
            fwhm_val = 2.0 * self._u_hm * s
            q = 9 if fwhm_val < 1.5 * pix_scale else 5
            core = r <= max(4.0 * s, 3.0 * fwhm_val) + pix_scale
            img = np.empty((ny, nx), dtype=np.float64)
            if bool(np.any(~core)):
                j_wing, i_wing = np.nonzero(~core)
                img[j_wing, i_wing] = _integrate_pixels_gl(
                    self._eval_fn, y[j_wing], x[i_wing], s, pix_scale, 4
                )
            if bool(np.any(core)):
                j_core, i_core = np.nonzero(core)
                img[j_core, i_core] = _integrate_pixels_gl(
                    self._eval_fn, y[j_core], x[i_core], s, pix_scale, q
                )

        total = float(img.sum())
        if not math.isfinite(total) or total <= 0.0 or float(img.min()) < 0.0:
            raise ValueError(
                "Rendered RadialPSFModel must have finite non-negative entries and positive total weight."
            )
        return np.asarray(img / total, dtype=np.float64)


@dataclass(frozen=True)
class Gaussian(PSFProfile):
    """Equal-effective-area circular Gaussian PSF profile delegating to ``GaussianPSFModel``."""

    def bind(self, obstable: ObsTable) -> GaussianPSFModel:
        """Return a :class:`~emulynx.workspace.GaussianPSFModel` bound to ``obstable``.

        Parameters
        ----------
        obstable : ObsTable
            Survey observation table supplying visit PSF width metadata.

        Returns
        -------
        GaussianPSFModel
            Gaussian PSF model bound to ``obstable``.
        """
        return GaussianPSFModel(obstable)


@dataclass(frozen=True)
class Moffat(PSFProfile):
    """Equal-effective-area circular Moffat PSF profile ``f(u) = (1 + u^2)^(-beta)``.

    Parameters
    ----------
    beta : float, default 2.5
        Moffat power-law index (> 1.0, finite).

    Raises
    ------
    ValueError
        If ``beta`` is ``<= 1.0``, non-finite, or boolean.
    """

    beta: float = 2.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "beta", require_float(self.beta, name="beta", min_val=1.0, strict_min=True))

    def bind(self, obstable: ObsTable) -> RadialPSFModel:
        """Bind this Moffat profile to ``obstable``.

        Parameters
        ----------
        obstable : ObsTable
            Survey observation table supplying visit PSF width metadata.

        Returns
        -------
        RadialPSFModel
            Equal-effective-area Moffat PSF model bound to ``obstable``.
        """
        beta = self.beta
        c_a = math.pi * (2.0 * beta - 1.0) / ((beta - 1.0) ** 2)
        u_hm = math.sqrt(math.expm1(math.log(2.0) / beta))
        return RadialPSFModel(
            obstable,
            eval_fn=functools.partial(_eval_moffat, beta=beta),
            c_a=c_a,
            u_hm=u_hm,
            c_m=_moffat_c_m(beta),
        )


@dataclass(frozen=True)
class Kolmogorov(PSFProfile):
    """Equal-effective-area circular Kolmogorov atmospheric PSF profile.

    Evaluates a cached Hankel transform of the Kolmogorov optical transfer
    function ``exp(-k^(5/3))`` spliced continuously at ``u = 75`` onto the
    asymptotic ``u^(-11/3)`` power-law tail, with Parseval-exact effective-area
    constant ``c_A = 10 * pi * 2^(6/5) / (3 * Gamma(6/5))``.
    """

    def bind(self, obstable: ObsTable) -> RadialPSFModel:
        """Bind this Kolmogorov profile to ``obstable``.

        Parameters
        ----------
        obstable : ObsTable
            Survey observation table supplying visit PSF width metadata.

        Returns
        -------
        RadialPSFModel
            Equal-effective-area Kolmogorov PSF model bound to ``obstable``.
        """
        return RadialPSFModel(
            obstable,
            eval_fn=eval_kolmogorov,
            c_a=KOLMOGOROV_C_A,
            u_hm=kolmogorov_u_hm(),
            c_m=_kolmogorov_c_m(),
        )


class RadialPSF(PSFProfile):
    """Equal-effective-area circular PSF built from a custom radial callable.

    Normalizes ``profile_fn(u)`` by ``profile_fn(0.0)`` and truncates strictly to
    ``0.0`` for dimensionless radii ``u > r_max`` without invoking ``profile_fn``
    outside ``[0, r_max]``. Effective-area constant ``c_A = I_1^2 / I_2``,
    first half-maximum crossing ``u_hm``, and adaptive-moment constant ``c_M`` are
    solved eagerly at construction time so :meth:`bind` is O(1).

    Parameters
    ----------
    profile_fn : callable
        Stdlib-picklable top-level callable representing a smooth (e.g., analytic or
        spline-tabulated) radial profile, vectorized over 1D ``float64`` ndarrays of
        dimensionless radii ``u >= 0`` and returning finite non-negative intensities
        of matching 1D shape, with ``profile_fn(0.0) > 0`` and
        ``profile_fn(r_max) < 0.5 * profile_fn(0.0)``.
    r_max : float, default 25.0
        Dimensionless truncation radius ``u_max`` (> 0, finite); the physical cutoff
        radius for a visit with scale ``s`` is ``s * r_max`` [arcsec].

    Raises
    ------
    TypeError
        If ``profile_fn`` is not callable.
    ValueError
        If ``r_max`` is non-positive, non-finite, or boolean; if ``profile_fn``
        returns mismatched shapes, non-finite values, or negative values on
        ``[0, r_max]``; if ``profile_fn(0.0) <= 0`` or
        ``profile_fn(r_max) >= 0.5 * profile_fn(0.0)``; if the effective-area
        integral ``I_2`` is non-positive or non-finite; or if the adaptive-moment
        fixed-point iteration fails to converge.
    """

    def __init__(
        self,
        profile_fn: Callable[[NDArray[np.float64]], ArrayLike],
        *,
        r_max: float = 25.0,
    ) -> None:
        if not callable(profile_fn):
            raise TypeError(f"RadialPSF profile_fn must be callable, got {type(profile_fn).__name__}.")
        r_max_val = require_float(r_max, name="r_max", min_val=0.0, strict_min=True)

        probe_u = _radial_probe_grid(r_max_val)
        probe_vals = _evaluate_radial_profile(profile_fn, probe_u)

        f0 = float(probe_vals[0])
        if f0 <= 0.0:
            raise ValueError(f"RadialPSF profile_fn(0.0) must be > 0, got {f0}.")
        f_end = float(probe_vals[-1])
        if f_end >= 0.5 * f0:
            raise ValueError(
                f"RadialPSF profile_fn(r_max)={f_end} must be < 0.5 * profile_fn(0.0)={0.5 * f0}."
            )

        eval_fn = _TruncatedRadialEval(profile_fn, f0, r_max_val)

        def _eval_scalar(u: float) -> float:
            return float(eval_fn(np.array([u], dtype=np.float64))[0])

        norm_vals = probe_vals / f0
        idx = int(np.flatnonzero(norm_vals <= 0.5)[0])
        u_hi = float(probe_u[idx])
        u_hm = float(
            optimize.brentq(
                lambda u: _eval_scalar(u) - 0.5,
                float(probe_u[idx - 1]),
                u_hi,
                xtol=min(1e-12, 1e-12 * u_hi),
                rtol=1e-12,
            )
        )

        pts = _geometric_breakpoints(u_hm, r_max_val)
        quad_pts = pts or None
        quad_limit = max(200, len(pts) + 100)
        i1, _ = integrate.quad(
            lambda u: u * _eval_scalar(u),
            0.0,
            r_max_val,
            epsabs=0.0,
            epsrel=1e-11,
            limit=quad_limit,
            points=quad_pts,
        )
        i2, _ = integrate.quad(
            lambda u: u * (_eval_scalar(u) ** 2),
            0.0,
            r_max_val,
            epsabs=0.0,
            epsrel=1e-11,
            limit=quad_limit,
            points=quad_pts,
        )
        i1 = 2.0 * math.pi * i1
        i2 = 2.0 * math.pi * i2
        if not (math.isfinite(i2) and i2 > 0.0):
            raise ValueError("RadialPSF integrals must yield finite positive c_A.")
        c_a = (i1 * i1) / i2

        c_m = _solve_radial_adaptive_moment(
            _eval_scalar, r_max_val, init_c_m=(u_hm * u_hm) / (2.0 * math.log(2.0)), u_hm=u_hm
        )

        self._profile_fn = profile_fn
        self._r_max = r_max_val
        self._eval_fn = eval_fn
        self._c_a = c_a
        self._u_hm = u_hm
        self._c_m = c_m

    @property
    def profile_fn(self) -> Callable[[NDArray[np.float64]], ArrayLike]:
        """Return the user-supplied radial profile callable."""
        return self._profile_fn

    @property
    def r_max(self) -> float:
        """Return the dimensionless truncation radius ``r_max``."""
        return self._r_max

    def bind(self, obstable: ObsTable) -> RadialPSFModel:
        """Bind this custom radial PSF profile to ``obstable``.

        Parameters
        ----------
        obstable : ObsTable
            Survey observation table supplying visit PSF width metadata.

        Returns
        -------
        RadialPSFModel
            Equal-effective-area custom radial PSF model bound to ``obstable``.
        """
        return RadialPSFModel(
            obstable,
            eval_fn=self._eval_fn,
            c_a=self._c_a,
            u_hm=self._u_hm,
            c_m=self._c_m,
        )


class UsePSF(PSFStage):
    """Per-scene stage binding a :class:`PSFProfile` into ``work["psf"]``.

    Parameters
    ----------
    profile : PSFProfile
        Stateless, stdlib-picklable PSF profile specification.

    Raises
    ------
    TypeError
        If ``profile`` is not a :class:`PSFProfile` instance.
    """

    def __init__(self, profile: PSFProfile) -> None:
        if not isinstance(profile, PSFProfile):
            raise TypeError(f"UsePSF profile must be a PSFProfile instance, got {type(profile).__name__}.")
        self._profile = profile

    @property
    def profile(self) -> PSFProfile:
        """Return the configured :class:`PSFProfile` specification."""
        return self._profile

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Verify that ``survey_info.obstable`` provides valid PSF width metadata.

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
            If ``survey_info.obstable`` lacks valid PSF width metadata.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        try:
            check_psf_sigma_compatibility(survey_info.obstable)
        except ValueError as exc:
            raise CompatibilityError(str(exc)) from exc

    def run(self, work: Workspace) -> None:
        """Bind the configured profile to ``work.survey_info.obstable`` in ``work["psf"]``.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace receiving the bound :class:`PSFModel`.
        """
        work["psf"] = self._profile.bind(work.survey_info.obstable)


def psf_native_half_width(psf: PSFModel, obs_idx: int, *, rotation: float = 0.0) -> int:
    """Return the canonical native-pixel odd-stamp PSF half-width [px] for ``obs_idx``.

    Uses ``psf.native_stamp_half_width(obs_idx, rotation=rotation)`` when the model
    declares a finite support bound; otherwise computes
    ``max(1, ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * sigma_px) + 1)`` from the
    equal-effective-area Gaussian width ``sigma_px = sqrt(effective_area / (4 * pi))``.

    Parameters
    ----------
    psf : PSFModel
        Bound PSF model providing ``native_stamp_half_width`` and ``effective_area``.
    obs_idx : int
        Visit index into the survey's ``ObsTable``.
    rotation : float, default 0.0
        Target grid East-of-North rotation angle [deg].

    Returns
    -------
    int
        Strictly positive stamp half-width ``H`` [native pixels] defining a
        ``(2 * H + 1, 2 * H + 1)`` odd stamp.

    Raises
    ------
    TypeError
        If ``psf.native_stamp_half_width`` returns a non-integer or boolean value.
    ValueError
        If ``psf.native_stamp_half_width`` returns a value less than 1.
    """
    native_half = psf.native_stamp_half_width(obs_idx, rotation=rotation)
    if native_half is not None:
        return require_int(native_half, name="native_stamp_half_width", min_val=1)
    sigma_px = math.sqrt(psf.effective_area(obs_idx) / (4.0 * math.pi))
    return max(1, math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * sigma_px) + 1)


def render_native_psf_stamp(
    psf: PSFModel,
    obs_idx: int,
    native_pixel_scale: float,
    *,
    half_width: int | None = None,
    rotation: float = 0.0,
    center_offset: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Render a unit-sum read-only odd native-scale pixel-convolved PSF stamp.

    Preserves signed negative wing pixels without clipping.

    Parameters
    ----------
    psf : PSFModel
        Bound PSF model providing ``render``, ``native_stamp_half_width``, and
        ``effective_area``.
    obs_idx : int
        Visit index into the survey's ``ObsTable``.
    native_pixel_scale : float
        Native detector pixel scale [arcsec / px] (> 0, finite).
    half_width : int or None, optional
        Explicit stamp half-width [native pixels] (>= 1). When ``None``, determined
        via :func:`psf_native_half_width`.
    rotation : float, default 0.0
        Target grid East-of-North rotation angle [deg].
    center_offset : tuple of (float, float), default (0.0, 0.0)
        Subpixel PSF center shift ``(dx, dy)`` [arcsec] relative to stamp center.

    Returns
    -------
    numpy.ndarray of float64
        Read-only 2D array of shape ``(2 * H + 1, 2 * H + 1)`` normalized to unit sum.

    Raises
    ------
    TypeError
        If ``half_width`` (or ``psf.native_stamp_half_width``) is non-integer or boolean.
    ValueError
        If ``half_width < 1``, ``PSFGridSpec`` validation fails, or the rendered stamp
        does not match ``(2 * H + 1, 2 * H + 1)`` or has non-finite or non-positive total
        weight.
    """
    h = (
        psf_native_half_width(psf, obs_idx, rotation=rotation)
        if half_width is None
        else require_int(half_width, name="half_width", min_val=1)
    )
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
                rotation=rotation,
            ),
        ),
        dtype=np.float64,
    )
    if stamp.shape != (size, size):
        raise ValueError(f"PSFModel.render returned shape {stamp.shape}, expected {(size, size)}.")
    total = float(stamp.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Rendered native PSF stamp must have finite positive total weight, got {total}.")
    out = np.asarray(stamp / total, dtype=np.float64)
    out.flags.writeable = False
    return out


def rotate_psf_kernel(kernel: NDArray[np.float64], rotation_deg: float) -> NDArray[np.float64]:
    """Rotate a north-up odd square PSF kernel East of North using Lanczos3 resampling.

    Exact multiples of ``90`` degrees take zero-blur bit-identical copy/``np.rot90`` fast
    paths matching :func:`~emulynx.sampler.rotate_tangent_to_frame` in ``(row=y, col=x)``
    indexing (``+90`` deg maps ``+y_north`` to ``-x_frame`` via ``np.rot90(..., k=-1)``).
    General angles expand the odd output bounding box to
    ``ceil(in_half * (|cos(rot)| + |sin(rot)|)) + LANCZOS3_BORDER_PX``, inverse-map
    output offsets via ``rotate_tangent_to_frame(u, v, -rot)``, resample with
    zero-padded separable Lanczos3 interpolation, preserve signed negative wings without
    clipping, and renormalize to unit sum.

    Parameters
    ----------
    kernel : numpy.ndarray of float64
        Finite 2D square odd PSF kernel of shape ``(2 * H + 1, 2 * H + 1)`` in the
        north-up sky frame.
    rotation_deg : float
        East-of-North rotation angle [deg] (finite, non-boolean).

    Returns
    -------
    numpy.ndarray of float64
        Read-only rotated PSF kernel. Exact multiples of ``90`` degrees preserve input
        shape and values bit-identically; general angles return a unit-sum odd square
        array of shape ``(2 * out_half + 1, 2 * out_half + 1)`` with signed wings
        preserved.

    Raises
    ------
    ValueError
        If ``rotation_deg`` is non-finite or boolean; if ``kernel`` is not 2D, square,
        odd-sized, or finite; or if a general-angle rotated kernel has non-finite or
        non-positive total weight.
    """
    rot = require_float(rotation_deg, name="rotation_deg", allow_inf=False)
    arr = np.asarray(kernel, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D square odd PSF kernel, got shape {arr.shape}.")
    ny, nx = arr.shape
    if ny != nx or ny % 2 == 0:
        raise ValueError(f"Expected a square odd PSF kernel, got shape {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("PSF kernel must contain only finite values.")

    angle = rot % 360.0
    if angle == 0.0:
        out = arr.copy()
        out.flags.writeable = False
        return out
    if angle in (90.0, 180.0, 270.0):
        k = -1 if angle == 90.0 else (2 if angle == 180.0 else 1)
        out = np.array(np.rot90(arr, k=k), dtype=np.float64, order="C", copy=True)
        out.flags.writeable = False
        return out

    in_half = ny // 2
    rad = math.radians(rot)
    out_half = math.ceil(in_half * (abs(math.cos(rad)) + abs(math.sin(rad)))) + LANCZOS3_BORDER_PX
    coords = np.arange(-out_half, out_half + 1, dtype=np.float64)
    u, v = np.meshgrid(coords, coords)
    x_sky, y_sky = rotate_tangent_to_frame(u, v, -rot)
    out_raw = lanczos3_resample(arr, y_sky + in_half, x_sky + in_half)
    total = float(np.sum(out_raw))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Rotated PSF kernel must have finite positive total weight, got {total}.")
    out = np.asarray(out_raw / total, dtype=np.float64)
    out.flags.writeable = False
    return out


def psf_to_fourier(
    psf: PSFModel,
    obs_idx: int,
    grid: SceneGrid,
    *,
    convolve_pixel: bool = True,
    stamp_half_px: int | None = None,
) -> NDArray[np.complex128]:
    """Render a visit PSF on a compact odd stamp and return its zero-shift ``rfft2``.

    The PSF is rendered on an odd ``(2 * half + 1, 2 * half + 1)`` stamp clamped to
    ``<= min(grid.ny, grid.nx) - 1``, truncated at the stamp boundary and normalized to
    unit sum (DC gain ``1.0``), placed centered on ``(grid.ny // 2, grid.nx // 2)`` in a
    zero-padded ``float64`` array, shifted via ``np.fft.ifftshift``, and transformed with
    ``np.fft.rfft2``. On even-sized :class:`SceneGrid` instances this guarantees exact
    zero centroid shift across spatial frequencies.

    Parameters
    ----------
    psf : PSFModel
        Bound PSF model providing ``native_stamp_half_width``, ``effective_area``, and
        ``render``.
    obs_idx : int
        Visit index into the survey's ``ObsTable``.
    grid : SceneGrid
        Even-sized north-up oversampled scene grid supplying target FFT geometry and scales.
    convolve_pixel : bool, default True
        Whether to convolve the PSF with the native detector pixel response once.
    stamp_half_px : int or None, optional
        Explicit PSF stamp half-width [oversampled pixels], clamped to
        ``(min(grid.ny, grid.nx) - 1) // 2``. When ``None``, honors
        ``psf.native_stamp_half_width(obs_idx, rotation=0.0) * grid.oversampling`` if
        provided; otherwise sizes automatically from ``PSF_SUPPORT_SIGMA_MULTIPLIER``
        times the equal-effective-area Gaussian ``sigma``.

    Returns
    -------
    numpy.ndarray of complex128
        Read-only half-complex FFT array of shape ``(grid.ny, grid.nx // 2 + 1)`` with
        unit DC gain at index ``(0, 0)``.

    Raises
    ------
    TypeError
        If ``stamp_half_px`` (or ``psf.native_stamp_half_width``) is not a non-boolean
        integer.
    ValueError
        If ``stamp_half_px`` (or ``psf.native_stamp_half_width``) is less than 1, or if
        ``psf.render`` fails.
    """
    max_half = (min(grid.ny, grid.nx) - 1) // 2
    if stamp_half_px is None:
        native_half = psf.native_stamp_half_width(obs_idx, rotation=0.0)
        if native_half is not None:
            half = min(
                max_half,
                require_int(native_half, name="native_stamp_half_width", min_val=1) * grid.oversampling,
            )
        else:
            sigma_eq = math.sqrt(psf.effective_area(obs_idx) / (4.0 * math.pi)) * grid.native_pixel_scale
            margin = grid.oversampling if convolve_pixel else 0
            raw_half = math.ceil(PSF_SUPPORT_SIGMA_MULTIPLIER * sigma_eq / grid.pixel_scale) + margin
            half = min(max_half, raw_half)
    else:
        half = min(require_int(stamp_half_px, name="stamp_half_px", min_val=1), max_half)

    stamp_size = 2 * half + 1
    stamp = psf.render(
        obs_idx,
        PSFGridSpec(
            shape=(stamp_size, stamp_size),
            pixel_scale=grid.native_pixel_scale,
            oversampling=grid.oversampling,
            convolve_pixel=convolve_pixel,
        ),
    )
    padded = np.zeros(grid.shape, dtype=np.float64)
    cy, cx = grid.ny // 2, grid.nx // 2
    padded[cy - half : cy + half + 1, cx - half : cx + half + 1] = stamp
    out = np.asarray(np.fft.rfft2(np.fft.ifftshift(padded)), dtype=np.complex128)
    out.flags.writeable = False
    return out
