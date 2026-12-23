"""Survey-neutral PSF photometry and naive circular aperture flux helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .grid import ImagePlane
from .psf import psf_native_half_width, render_native_psf_stamp

if TYPE_CHECKING:
    from ..workspace import PSFModel

__all__ = [
    "PSFStampPlacement",
    "evaluate_psf_photometry",
    "naive_circular_aperture_flux",
    "prepare_psf_stamp",
]

_EMPTY_2D: NDArray[np.float64] = np.empty((0, 0), dtype=np.float64)
_EMPTY_2D.flags.writeable = False


class PSFStampPlacement(NamedTuple):
    """Clipped native PSF stamp placement and precomputed least-squares weights.

    Caches the rendered unit-sum PSF stamp, clipped squared weights ``p2 = p * p``,
    and denominator ``denom = sum(p2)`` once per source so multi-plane evaluation
    across difference, science, and matched-template planes avoids redundant work.

    Attributes
    ----------
    stamp : numpy.ndarray of float64
        Read-only rendered odd native PSF stamp of shape ``(2 * H + 1, 2 * H + 1)``,
        or empty ``(0, 0)`` array when ``ndata == 0``.
    p2 : numpy.ndarray of float64
        Read-only squared clipped PSF weights ``p * p`` of shape ``(j1 - j0, i1 - i0)``.
    denom : float
        Sum of squared clipped PSF weights ``sum(p2)`` (``0.0`` when ``ndata == 0``).
    j0, j1 : int
        Row slice bounds ``[j0, j1)`` [px] on the target ``ImagePlane``.
    i0, i1 : int
        Column slice bounds ``[i0, i1)`` [px] on the target ``ImagePlane``.
    pj0, pj1 : int
        Matching row slice bounds ``[pj0, pj1)`` [px] inside ``stamp``.
    pi0, pi1 : int
        Matching column slice bounds ``[pi0, pi1)`` [px] inside ``stamp``.
    ndata : int
        Number of clipped pixels ``(j1 - j0) * (i1 - i0)`` inside ``valid_slices``.
    """

    stamp: NDArray[np.float64]
    p2: NDArray[np.float64]
    denom: float
    j0: int
    j1: int
    i0: int
    i1: int
    pj0: int
    pj1: int
    pi0: int
    pi1: int
    ndata: int


_EMPTY_PLACEMENT = PSFStampPlacement(_EMPTY_2D, _EMPTY_2D, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0)


def prepare_psf_stamp(
    psf_est: PSFModel,
    obs_idx: int,
    plane: ImagePlane,
    x_c: float,
    y_c: float,
    *,
    half_width: int | None = None,
) -> PSFStampPlacement:
    """Render and clip a native PSF stamp centered at ``(x_c, y_c)`` on ``plane``.

    Anchors the odd stamp at ``(floor(x_c + 0.5), floor(y_c + 0.5))`` with subpixel
    shift ``((x_c - ix) * pixel_scale, (y_c - iy) * pixel_scale)`` [arcsec] and
    intersects the stamp box with ``plane.valid_slices`` before rendering so
    off-plane or non-finite coordinates return an empty placement (``ndata == 0``)
    without calling ``psf_est.render``.

    Parameters
    ----------
    psf_est : PSFModel
        Estimated visit PSF model supporting native rendering and width queries.
    obs_idx : int
        Visit index into the survey's ``ObsTable``.
    plane : ImagePlane
        Target image plane supplying ``pixel_scale``, ``rotation``, and ``valid_slices``.
    x_c, y_c : float
        Image-local 0-based column (``x_c``) and row (``y_c``) center coordinates [px].
    half_width : int or None, optional
        Explicit stamp half-width ``H`` [native px]. When ``None``, computed via
        :func:`~emulynx.images.psf.psf_native_half_width`.

    Returns
    -------
    PSFStampPlacement
        Placement bundle holding the read-only stamp, clipped ``p2``, ``denom``,
        matching image/stamp slices, and clipped pixel count ``ndata``.
    """
    if not (math.isfinite(x_c) and math.isfinite(y_c)):
        return _EMPTY_PLACEMENT
    ix = math.floor(x_c + 0.5)
    iy = math.floor(y_c + 0.5)
    h = psf_native_half_width(psf_est, obs_idx, rotation=plane.rotation) if half_width is None else half_width

    vj, vi = plane.valid_slices
    j_lo, j_hi = int(vj.start), int(vj.stop)
    i_lo, i_hi = int(vi.start), int(vi.stop)
    sj0, sj1 = iy - h, iy + h + 1
    si0, si1 = ix - h, ix + h + 1
    j0, j1 = max(sj0, j_lo), min(sj1, j_hi)
    i0, i1 = max(si0, i_lo), min(si1, i_hi)
    if j0 >= j1 or i0 >= i1:
        return _EMPTY_PLACEMENT

    offset = ((x_c - ix) * plane.pixel_scale, (y_c - iy) * plane.pixel_scale)
    stamp = render_native_psf_stamp(
        psf_est,
        obs_idx,
        plane.pixel_scale,
        half_width=h,
        rotation=plane.rotation,
        center_offset=offset,
    )
    pj0, pj1 = j0 - sj0, j1 - sj0
    pi0, pi1 = i0 - si0, i1 - si0
    p = stamp[pj0:pj1, pi0:pi1]
    p2 = p * p
    p2.flags.writeable = False
    denom = float(np.sum(p2))
    ndata = (j1 - j0) * (i1 - i0)
    return PSFStampPlacement(stamp, p2, denom, j0, j1, i0, i1, pj0, pj1, pi0, pi1, ndata)


def evaluate_psf_photometry(
    plane: ImagePlane,
    placement: PSFStampPlacement,
    *,
    compute_chi2: bool = False,
) -> tuple[float, float, float]:
    """Evaluate unweighted linear least-squares PSF photometry on ``plane``.

    Computes ``flux = sum(d * p) / sum(p**2)``,
    ``fluxerr = sqrt(sum(p**2 * v)) / sum(p**2)``, and optionally
    ``chi2 = sum((d - flux * p)**2 / v)`` using the precomputed clipped placement.
    Negative variance or non-finite data/variance returns ``(nan, nan, nan)``.
    Zero variance (finite data) preserves finite ``flux`` and ``fluxerr`` (``0.0``
    when all ``v == 0``) while setting ``chi2`` to ``nan``.

    Parameters
    ----------
    plane : ImagePlane
        Target image plane with ``data`` [nJy / px] and non-``None`` ``variance``
        [(nJy / px)^2].
    placement : PSFStampPlacement
        Precomputed stamp placement returned by :func:`prepare_psf_stamp`.
        ``plane`` must share the pixel grid shape, ``pixel_scale``, ``rotation``,
        and ``valid_slices`` of the plane passed to :func:`prepare_psf_stamp`.
    compute_chi2 : bool, default False
        When ``True`` and every pixel in the clipped box has ``v > 0``, compute
        the fit chi-squared; otherwise return ``nan`` for ``chi2``.

    Returns
    -------
    tuple[float, float, float]
        ``(flux, fluxerr, chi2)`` in ``[nJy, nJy, dimensionless]``.

    Raises
    ------
    ValueError
        If ``plane.variance`` is ``None``.
    """
    if plane.variance is None:
        raise ValueError("evaluate_psf_photometry requires plane.variance to be set.")
    if placement.ndata == 0 or not (math.isfinite(placement.denom) and placement.denom > 0.0):
        return (np.nan, np.nan, np.nan)

    d = plane.data[placement.j0 : placement.j1, placement.i0 : placement.i1]
    v = plane.variance[placement.j0 : placement.j1, placement.i0 : placement.i1]
    p = placement.stamp[placement.pj0 : placement.pj1, placement.pi0 : placement.pi1]
    if bool(np.any(v < 0.0)):
        return (np.nan, np.nan, np.nan)

    denom = placement.denom
    flux = float(np.sum(d * p)) / denom
    var_sum = float(np.sum(placement.p2 * v))
    fluxerr = math.sqrt(var_sum) / denom
    if not (math.isfinite(flux) and math.isfinite(fluxerr)):
        return (np.nan, np.nan, np.nan)

    if not compute_chi2:
        return (flux, fluxerr, np.nan)
    if bool(np.all(v > 0.0)):
        resid = d - flux * p
        return (flux, fluxerr, float(np.sum((resid * resid) / v)))
    return (flux, fluxerr, np.nan)


def naive_circular_aperture_flux(
    plane: ImagePlane,
    x_c: float,
    y_c: float,
    radius: float,
) -> tuple[float, float]:
    """Compute unweighted whole-pixel circular aperture flux matching LSST ``computeNaiveFlux``.

    Sums pixels whose centers satisfy ``(i - x_c)**2 + (j - y_c)**2 <= radius**2``
    with error ``sqrt(sum(v))``. Returns ``(nan, nan)`` when the circle extends
    outside ``plane.valid_slices`` using strict half-pixel edges
    (``x_c - r < i_lo - 0.5``, ``x_c + r > i_hi - 0.5``, ``y_c - r < j_lo - 0.5``,
    or ``y_c + r > j_hi - 0.5``), so exact tangency at ``i_lo - 0.5``,
    ``i_hi - 0.5``, ``j_lo - 0.5``, or ``j_hi - 0.5`` succeeds (matching Design
    Spec §4.2, differing from LSST ``Box2I::EXPAND`` only on that measure-zero
    equality boundary). Also returns ``(nan, nan)`` when ``radius <= 0``, the
    aperture selects zero pixels, any selected pixel has negative variance, or
    coordinates, radius, data, or variance are non-finite.

    Parameters
    ----------
    plane : ImagePlane
        Target image plane with ``data`` [nJy / px] and non-``None`` ``variance``
        [(nJy / px)^2].
    x_c, y_c : float
        Image-local 0-based column (``x_c``) and row (``y_c``) aperture center [px].
    radius : float
        Circular aperture radius [px]; non-positive values return ``(nan, nan)``.

    Returns
    -------
    tuple[float, float]
        ``(ap_flux, ap_fluxerr)`` in ``[nJy, nJy]``.

    Raises
    ------
    ValueError
        If ``plane.variance`` is ``None``.
    """
    if plane.variance is None:
        raise ValueError("naive_circular_aperture_flux requires plane.variance to be set.")
    if not (math.isfinite(x_c) and math.isfinite(y_c) and math.isfinite(radius) and radius > 0.0):
        return (np.nan, np.nan)

    vj, vi = plane.valid_slices
    j_lo, j_hi = int(vj.start), int(vj.stop)
    i_lo, i_hi = int(vi.start), int(vi.stop)
    if (
        x_c - radius < i_lo - 0.5
        or x_c + radius > i_hi - 0.5
        or y_c - radius < j_lo - 0.5
        or y_c + radius > j_hi - 0.5
    ):
        return (np.nan, np.nan)

    sj0 = math.ceil(y_c - radius)
    sj1 = math.floor(y_c + radius) + 1
    si0 = math.ceil(x_c - radius)
    si1 = math.floor(x_c + radius) + 1

    dy = np.arange(sj0, sj1, dtype=np.float64)[:, None] - y_c
    dx = np.arange(si0, si1, dtype=np.float64)[None, :] - x_c
    mask = (dx * dx + dy * dy) <= radius * radius
    if not bool(np.any(mask)):
        return (np.nan, np.nan)

    d_sel = plane.data[sj0:sj1, si0:si1][mask]
    v_sel = plane.variance[sj0:sj1, si0:si1][mask]
    if bool(np.any(v_sel < 0.0)):
        return (np.nan, np.nan)

    ap_flux = float(np.sum(d_sel))
    var_sum = float(np.sum(v_sel))
    if not (math.isfinite(ap_flux) and math.isfinite(var_sum)):
        return (np.nan, np.nan)
    return (ap_flux, math.sqrt(var_sum))
