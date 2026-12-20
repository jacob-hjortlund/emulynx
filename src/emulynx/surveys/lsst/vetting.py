"""LSST per-visit real/bogus reliability vetting step."""

from __future__ import annotations

from ..._validation import require_float
from ...vetting import ConstantVettingModel, VettingModel, VettingStep

__all__ = [
    "ReliabilityStep",
]


class ReliabilityStep(VettingStep):
    """LSST real/bogus reliability vetting step writing and filtering ``"score"``.

    Wraps a numeric-output :class:`~emulynx.vetting.VettingModel` under the LSST
    Alert Production reliability contract: writes detection column ``"score"``
    [dimensionless] and filters detections with ``score < min_score``. When
    ``model`` is ``None``, defaults to :class:`~emulynx.vetting.ConstantVettingModel`
    emitting ``1.0`` for every detection. Any custom numeric ``VettingModel`` whose
    ``required_features`` reference upstream detection columns (such as ``"snr"``)
    is forwarded directly through :class:`~emulynx.vetting.VettingStep`.

    Parameters
    ----------
    model : VettingModel, optional
        Stateless numeric-output per-detection vetting model. Defaults to
        ``ConstantVettingModel(1.0)`` when ``None``. Boolean and non-numeric
        output dtypes are rejected.
    min_score : float, default 0.5
        Inclusive minimum finite reliability score [dimensionless] required for
        a detection to survive filtering (``score >= min_score``). Booleans,
        ``None``, ``NaN``, and ``+/-inf`` are rejected.
    aperture_radius : float, default 12.0
        Circular aperture radius in pixels [px] (matching LSST 12-pixel
        ``base_CircularApertureFlux_12_0``, i.e. 2.4 arcsec at 0.2 arcsec/px).
        Must be finite and strictly positive; stored for upcoming PR 9
        aperture-ratio feature extraction (does not yet alter scores in PR 6).
    name : str, default "lsst.reliability"
        Non-empty step identifier (no outer whitespace) keying this step's
        per-detection random streams.

    Raises
    ------
    TypeError
        If ``model`` is neither ``None`` nor a :class:`~emulynx.vetting.VettingModel`.
    ValueError
        If ``min_score`` is non-finite, ``None``, or boolean; ``aperture_radius``
        is non-finite, non-positive, ``None``, or boolean; ``name`` is invalid;
        or ``model.output_dtype`` is boolean or non-numeric.
    """

    def __init__(
        self,
        model: VettingModel | None = None,
        min_score: float = 0.5,
        aperture_radius: float = 12.0,
        *,
        name: str = "lsst.reliability",
    ) -> None:
        valid_min_score = require_float(min_score, name="min_score")
        valid_aperture = require_float(aperture_radius, name="aperture_radius", min_val=0.0, strict_min=True)
        resolved_model: VettingModel = ConstantVettingModel(1.0) if model is None else model
        super().__init__(
            name=name,
            model=resolved_model,
            column="score",
            action="filter",
            min_score=valid_min_score,
        )
        self._aperture_radius: float = valid_aperture

    @property
    def aperture_radius(self) -> float:
        """Return the configured circular aperture radius in pixels [px]."""
        return self._aperture_radius
