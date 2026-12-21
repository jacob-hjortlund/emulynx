"""LSST size-based extendedness measurement stage ``Extendedness``."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..._validation import coerce_float64_array, require_float, series_to_int64
from ...batch import BatchWorkspace
from ...exceptions import CompatibilityError
from ...stages import MeasurementStage
from ...workspace import ColumnSpec, ProductSpec, Workspace
from ._common import _require_optional_frame

__all__ = [
    "Extendedness",
]


def _compute_extendedness_values(
    detections: pd.DataFrame,
    pixel_scale: float | NDArray[np.float64],
    *,
    exponent: float,
) -> NDArray[np.float64]:
    """Compute per-row ``extendedness`` [dimensionless] from second moments and ``pixel_scale``."""
    n_det = len(detections)
    ixx = coerce_float64_array(detections["ixx"], name="detections.ixx")
    iyy = coerce_float64_array(detections["iyy"], name="detections.iyy")
    ixx_psf = coerce_float64_array(detections["ixx_psf"], name="detections.ixx_psf")
    iyy_psf = coerce_float64_array(detections["iyy_psf"], name="detections.iyy_psf")

    ok = np.flatnonzero(np.isfinite(ixx) & np.isfinite(iyy) & np.isfinite(ixx_psf) & np.isfinite(iyy_psf))
    ext = np.full(n_det, np.nan, dtype=np.float64)
    if ok.size == 0:
        return ext
    ps_ok = pixel_scale[ok] if isinstance(pixel_scale, np.ndarray) else pixel_scale
    inv_ps2 = 1.0 / (ps_ok * ps_ok)
    t_obj = (ixx[ok] + iyy[ok]) * inv_ps2
    t_psf = (ixx_psf[ok] + iyy_psf[ok]) * inv_ps2
    pos = t_psf > 0.0
    if bool(np.any(pos)):
        chi = (t_obj[pos] - t_psf[pos]) / np.power(t_psf[pos], exponent)
        ext[ok[pos]] = -np.expm1(-0.5 * chi * chi)
    return ext


class Extendedness(MeasurementStage):
    """LSST size-based extendedness stage mirroring ``base_ClassificationSizeExtendedness``.

    Computes continuous extendedness in ``[0, 1]`` from measured detection and PSF
    adaptive second moments (stored in ``arcsec^2``) converted to ``pixel^2`` via
    ``work.visit.pixel_scale`` [arcsec/px]:

    .. math::

        \\chi = \\frac{T - T_{\\mathrm{PSF}}}{T_{\\mathrm{PSF}}^{\\mathrm{exponent}}},
        \\qquad
        \\mathrm{extendedness} = 1 - \\exp\\!\\left(-\\tfrac{1}{2}\\chi^2\\right)

    where :math:`T = (I_{xx} + I_{yy}) / s_{\\mathrm{pix}}^2` and
    :math:`T_{\\mathrm{PSF}} = (I_{xx,\\mathrm{PSF}} + I_{yy,\\mathrm{PSF}}) / s_{\\mathrm{pix}}^2`.

    Parameters
    ----------
    exponent : float, default 0.5
        Finite exponent [dimensionless] applied to :math:`T_{\\mathrm{PSF}}` in the
        likelihood normalization (matching LSST
        ``SingleFrameClassificationSizeExtendednessConfig.exponent``).

    Raises
    ------
    ValueError
        If ``exponent`` is boolean, non-numeric, ``NaN``, or ``+/-inf``.

    Notes
    -----
    Because :math:`\\chi^2` is symmetric around :math:`T = T_{\\mathrm{PSF}}` (matching
    LSST ``SingleFrameClassificationSizeExtendednessPlugin``), noisy point-source
    detections with :math:`T < T_{\\mathrm{PSF}}` also produce positive
    ``extendedness > 0``. Rows with non-finite moments or :math:`T_{\\mathrm{PSF}} \\le 0`
    yield ``NaN`` without emitting warnings.
    """

    reads: tuple[str, ...] = ("detections",)
    writes: tuple[str | ProductSpec, ...] = ("detections",)
    provides_columns: Mapping[str, tuple[str, ...]] = {}
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "detections": ("ixx", "iyy", "ixx_psf", "iyy_psf"),
    }
    columns: tuple[ColumnSpec, ...] = (ColumnSpec("extendedness", "detection", np.float64),)

    def __init__(self, exponent: float = 0.5) -> None:
        self._exponent: float = require_float(exponent, name="exponent")

    @property
    def exponent(self) -> float:
        """Return the finite PSF trace normalization exponent [dimensionless]."""
        return self._exponent

    def run(self, work: Workspace) -> None:
        """Compute size-based ``extendedness`` from detection and PSF second moments.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections`` (with second moments
            in ``arcsec^2``) and visit metadata with ``pixel_scale`` [arcsec/px].

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None``.
        TypeError
            If ``work["detections"]`` is neither ``None`` nor a ``pandas.DataFrame``.
        ValueError
            If any required moment column contains boolean or non-numeric values.
        """
        visit = work.visit
        if visit is None:
            raise CompatibilityError("Extendedness requires an active visit context (work.visit is None).")
        pixel_scale = visit.pixel_scale

        detections = _require_optional_frame(work, "detections")
        if detections is None:
            work["detections"] = None
            return

        n_det = len(detections)
        if n_det == 0:
            out_empty = detections.copy(deep=False)
            out_empty["extendedness"] = np.empty(0, dtype=np.float64)
            work["detections"] = out_empty
            return

        ext = _compute_extendedness_values(detections, pixel_scale, exponent=self._exponent)
        out_det = detections.copy(deep=True)
        out_det["extendedness"] = ext
        work["detections"] = out_det

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Compute size-based ``extendedness`` across all scenes and visits in ``batch["detections"]``.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene, multi-visit batch workspace containing ``detections``
            with second moments in ``arcsec^2`` and ``obs_idx`` visit indices.

        Raises
        ------
        CompatibilityError
            If the survey ``ObsTable`` lacks valid positive finite ``pixel_scale`` [arcsec/px].
        TypeError
            If ``batch["detections"]`` is neither ``None`` nor a ``pandas.DataFrame``.
        ValueError
            If ``obs_idx`` is invalid or any required moment column contains boolean or
            non-numeric values.
        """
        detections = _require_optional_frame(batch, "detections")
        if detections is None:
            batch["detections"] = None
            return
        if len(detections) == 0:
            out_empty = detections.copy(deep=False)
            out_empty["extendedness"] = np.empty(0, dtype=np.float64)
            batch["detections"] = out_empty
            return

        obs_idx = series_to_int64(detections["obs_idx"], name="detections.obs_idx")
        pixel_scale, _, _ = batch.context.visit_metadata(obs_idx)
        ext = _compute_extendedness_values(detections, pixel_scale, exponent=self._exponent)
        out_det = detections.copy(deep=False)
        out_det["extendedness"] = ext
        batch["detections"] = out_det
