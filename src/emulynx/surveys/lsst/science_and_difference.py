"""LSST Science Pipelines science-image and Alard-Lupton differencing preset stage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from ...images.science_and_difference import ScienceAndDifference as BaseScienceAndDifference

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray

__all__ = ["ScienceAndDifference"]


class ScienceAndDifference(BaseScienceAndDifference):
    """LSST Alert Production science-image and Alard-Lupton differencing stage.

    Subclasses :class:`emulynx.images.ScienceAndDifference` with defaults aligned to
    LSST Science Pipelines ``AlardLuptonSubtractTask`` and ``DecorrelateALKernelTask``:
    a 27-basis Gaussian-polynomial kernel (degrees ``(4, 2, 2)``, fallback sigmas
    ``(0.7, 1.5, 3.0)`` px, geometric ratio ``beta = 2.0``, dynamic bounds
    ``21..35`` odd px), spatially constant Fourier noise decorrelation enabled,
    keyed per-cell RMS astrometric error ``0.010`` arcsec, and keyed per-cell
    multiplicative flux-scale error ``0.005`` across ``4000`` px detector cells.
    Emits aligned ``(science_image, warped_template, matched_template,
    difference_image)`` planes sharing constant ``valid_bounds``.
    ``matched_template`` stores the flux-scaled PSF-matched template
    ``K_eff * warped_template`` prior to decorrelation (variance
    ``max(0, K_eff**2 * V_warp)``, ``bg_variance = mean_variance * sum(K_eff**2)``,
    exact zeros for noiseless templates), aligned with LSST
    ``AlardLuptonSubtractTask`` ``matchedTemplate`` / ``template_matched``.

    Parameters
    ----------
    alard_deg_gauss : sequence of int or numpy.ndarray, default (4, 2, 2)
        Non-empty sequence of non-negative polynomial degrees per Gaussian basis
        component, matching LSST ``PsfMatchConfigAL.alardDegGauss``.
    alard_sig_gauss : sequence of float or numpy.ndarray, default (0.7, 1.5, 3.0)
        Strictly increasing positive fallback Gaussian sigmas [px] matching
        ``len(alard_deg_gauss)`` when template and science PSF widths are equal
        (LSST ``PsfMatchConfigAL.alardSigGauss``).
    alard_gauss_beta : float, default 2.0
        Geometric ratio between consecutive dynamic basis sigmas (``> 1.0`` when
        ``len(alard_deg_gauss) > 1``, else ``> 0.0``).
    alard_min_sig : float, default 0.7
        Minimum dynamic Gaussian sigma [px] for normal convolution (``> 0.0``).
    alard_min_sig_deconv : float, default 0.4
        Minimum dynamic Gaussian sigma [px] for deconvolution (``> 0.0``).
    kernel_size_fwhm_scaling : float, default 6.0
        Multiplier on the widest basis sigma determining odd kernel width (``> 0.0``).
    kernel_size_min : int, default 21
        Minimum odd matching-kernel width [px] (``>= 3`` and ``<= 35``).
    kernel_size_max : int, default 35
        Maximum odd matching-kernel width [px] (``>= kernel_size_min`` and ``<= 35``).
    astrometric_error : float, default 0.010
        Per-axis RMS keyed science astrometric error [arcsec] (``>= 0.0``).
    flux_scale_error : float, default 0.005
        Fractional RMS keyed multiplicative flux-scale error in ``[0.0, 0.1]``.
    cell_size_px : int, default 4000
        Square boresight-centered detector-cell width [px] for keyed error draws
        (``>= 1``).
    do_decorrelation : bool, default True
        Whether to apply spatially constant LSST Fourier noise decorrelation
        (``DecorrelateALKernelTask``) when ``template.mean_variance > 0.0``.
    match_estimated_psf : bool, default False
        If ``True``, fit the Alard-Lupton kernel between ``(template.psf, psf.estimated)``;
        otherwise match ``(template.true_psf or template.psf, psf)``.

    Raises
    ------
    TypeError
        If any integer argument is boolean or non-integer, or if ``do_decorrelation``
        or ``match_estimated_psf`` is not a strict ``bool``.
    ValueError
        If any numeric or Alard-Lupton sequence argument is non-finite, even-sized,
        not strictly increasing, mismatched in length, or out of bounds.
    """

    def __init__(
        self,
        *,
        alard_deg_gauss: Sequence[int] | NDArray[np.integer[Any]] = (4, 2, 2),
        alard_sig_gauss: Sequence[float] | NDArray[np.floating[Any] | np.integer[Any]] = (0.7, 1.5, 3.0),
        alard_gauss_beta: float = 2.0,
        alard_min_sig: float = 0.7,
        alard_min_sig_deconv: float = 0.4,
        kernel_size_fwhm_scaling: float = 6.0,
        kernel_size_min: int = 21,
        kernel_size_max: int = 35,
        astrometric_error: float = DEFAULT_ASTROMETRIC_ERROR_ARCSEC,
        flux_scale_error: float = 0.005,
        cell_size_px: int = DEFAULT_DETECTOR_CELL_PX,
        do_decorrelation: bool = True,
        match_estimated_psf: bool = False,
    ) -> None:
        super().__init__(
            alard_deg_gauss=alard_deg_gauss,
            alard_sig_gauss=alard_sig_gauss,
            alard_gauss_beta=alard_gauss_beta,
            alard_min_sig=alard_min_sig,
            alard_min_sig_deconv=alard_min_sig_deconv,
            kernel_size_fwhm_scaling=kernel_size_fwhm_scaling,
            kernel_size_min=kernel_size_min,
            kernel_size_max=kernel_size_max,
            astrometric_error=astrometric_error,
            flux_scale_error=flux_scale_error,
            cell_size_px=cell_size_px,
            do_decorrelation=do_decorrelation,
            match_estimated_psf=match_estimated_psf,
        )
