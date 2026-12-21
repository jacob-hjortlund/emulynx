"""Tabulated Hankel-transform engine for the circular Kolmogorov atmospheric PSF."""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import j0

__all__ = [
    "KOLMOGOROV_C_A",
    "eval_kolmogorov",
    "kolmogorov_u_hm",
]

_K_MAX: float = 9.5
_GL_ORDER: int = 512
_U_SPLIT: float = 0.5
_N_LIN: int = 256
_N_LOG: int = 1792
_U_MAX: float = 75.0
_CHUNK_SIZE: int = 256

KOLMOGOROV_C_A: float = (10.0 * math.pi * (2.0 ** (6.0 / 5.0))) / (3.0 * math.gamma(6.0 / 5.0))


@functools.lru_cache(maxsize=1)
def _build_table() -> tuple[CubicSpline, float, float]:
    """Build and cache the Kolmogorov log-profile spline, half-max radius, and splice value."""
    u_grid = np.concatenate(
        [
            np.linspace(0.0, _U_SPLIT, _N_LIN, dtype=np.float64),
            np.geomspace(_U_SPLIT, _U_MAX, _N_LOG + 1, dtype=np.float64)[1:],
        ]
    )
    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(_GL_ORDER)
    # Exact substitution k = s^3 maps k * exp(-k^(5/3)) dk -> 3 * s^5 * exp(-s^5) ds,
    # eliminating the k^(8/3) branch-point singularity at k = 0 for full GL accuracy.
    s_max = _K_MAX ** (1.0 / 3.0)
    s = 0.5 * s_max * (raw_nodes + 1.0)
    w_s = 0.5 * s_max * raw_weights
    k = s * s * s
    w_k = w_s * 3.0 * (s**5) * np.exp(-(s**5))

    f_raw = np.empty_like(u_grid, dtype=np.float64)
    for start in range(0, u_grid.shape[0], _CHUNK_SIZE):
        sl = slice(start, start + _CHUNK_SIZE)
        f_raw[sl] = np.dot(j0(np.outer(u_grid[sl], k)), w_k)

    f_grid = f_raw / float(f_raw[0])
    log_spline = CubicSpline(u_grid, np.log(f_grid), bc_type=((1, 0.0), "not-a-knot"))
    u_hm = float(brentq(lambda u: math.exp(float(log_spline(u))) - 0.5, 0.5, 3.0))
    f_tail = math.exp(float(log_spline(_U_MAX)))
    return log_spline, u_hm, f_tail


def kolmogorov_u_hm() -> float:
    """Return the dimensionless half-maximum radius ``u_hm`` where ``f(u_hm) == 0.5``.

    Returns
    -------
    float
        Dimensionless half-maximum radius ``u_hm`` (approximately ``1.46035``) solving
        ``eval_kolmogorov(u_hm) == 0.5``.
    """
    _, u_hm, _ = _build_table()
    return u_hm


def eval_kolmogorov(u: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Evaluate the normalized Kolmogorov radial PSF ``f(u) = P(u) / P(0)`` for ``u >= 0``.

    Evaluates a cached 2048-point cubic log-spline of the Hankel transform of
    ``exp(-k^(5/3))`` for ``u <= 75.0`` and splices continuously onto the asymptotic
    ``u^(-11/3)`` power law ``f(75) * (75 / u)^(11/3)`` for ``u > 75.0``.

    Parameters
    ----------
    u : float or numpy.ndarray of float64
        Dimensionless radius ``u = r / s`` (``u >= 0``), scalar or arbitrary shape.

    Returns
    -------
    numpy.ndarray of float64
        Normalized PSF values preserving the shape of ``np.asarray(u, dtype=np.float64)``.
    """
    log_spline, _, f_tail = _build_table()
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim == 0:
        u_val = float(u_arr)
        if u_val <= _U_MAX:
            return np.asarray(math.exp(float(log_spline(u_val))), dtype=np.float64)
        return np.asarray(f_tail * (_U_MAX / u_val) ** (11.0 / 3.0), dtype=np.float64)

    in_table = u_arr <= _U_MAX
    if bool(np.all(in_table)):
        return np.asarray(np.exp(log_spline(u_arr)), dtype=np.float64)

    out = np.empty_like(u_arr, dtype=np.float64)
    if bool(np.any(in_table)):
        out[in_table] = np.exp(log_spline(u_arr[in_table]))
    tail = ~in_table
    out[tail] = f_tail * (_U_MAX / u_arr[tail]) ** (11.0 / 3.0)
    return out
