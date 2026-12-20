"""LSST tabular alert production pipeline preset ``LSSTAlertEmulator``."""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...hats_io import DEFAULT_MAX_HATS_ORDER
from ...pipeline_emulator import PipelineEmulator
from ...scenes import FriendsOfFriendsScenes
from ...tabular import (
    GaussianCandidates,
    GaussianDetection,
    GaussianForced,
    GaussianMeasurement,
)
from ...vetting import VettingModel, VettingStage
from .association import BipartiteAssociation, NearestNeighbourAssociation
from .extendedness import Extendedness
from .forced import ForcedSelection
from .object_update import ObjectUpdate
from .summaries import LSST_BANDS
from .vetting import ReliabilityStep

__all__ = [
    "LSSTAlertEmulator",
]

_RELIABILITY_THRESHOLD_CUTOFF = datetime.date(2026, 2, 25)  # ap_pipe PR #255 (48bf19d / 1106b87, w.2026.09)
_BIPARTITE_ASSOC_CUTOFF = datetime.date(2026, 6, 25)  # ap_association PR #358 (d691909, w.2026.26)
_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class _LSSTVersionDefaults:
    """Resolved historical LSST defaults for associator selection and reliability threshold."""

    use_bipartite: bool
    min_score: float


def _resolve_lsst_version(version: str | datetime.date | None) -> _LSSTVersionDefaults:
    """Resolve historical LSST version key (``None``, ``'latest'``, ISO date, or ``date``)."""
    if version is None:
        return _LSSTVersionDefaults(use_bipartite=True, min_score=0.5)
    if isinstance(version, datetime.datetime):
        raise TypeError(
            "version must be None, 'latest', a strict ISO 'YYYY-MM-DD' string, or datetime.date "
            "(not datetime.datetime; pass .date())."
        )
    if isinstance(version, datetime.date):
        v_date = version
    elif isinstance(version, str):
        if version == "latest":
            return _LSSTVersionDefaults(use_bipartite=True, min_score=0.5)
        try:
            if not _ISO_DATE_RE.fullmatch(version):
                raise ValueError
            v_date = datetime.date.fromisoformat(version)
        except ValueError as exc:
            raise ValueError(
                f"version must be 'latest' or a strict ISO 'YYYY-MM-DD' calendar date, got {version!r}."
            ) from exc
    else:
        raise TypeError(
            "version must be None, 'latest', a strict ISO 'YYYY-MM-DD' string, or datetime.date, "
            f"got {type(version).__name__}."
        )
    min_score = 0.1 if v_date < _RELIABILITY_THRESHOLD_CUTOFF else 0.5
    use_bipartite = v_date >= _BIPARTITE_ASSOC_CUTOFF
    return _LSSTVersionDefaults(use_bipartite=use_bipartite, min_score=min_score)


def _build_lsst_association(
    defaults: _LSSTVersionDefaults,
    *,
    radius: float,
    position_sigma_floor: float | None,
    position_sigma_fallback: float | None,
    new_object_min_score: float,
) -> BipartiteAssociation | NearestNeighbourAssociation:
    """Build the versioned LSST association stage and reject bipartite-only args on NN versions."""
    if defaults.use_bipartite:
        kwargs: dict[str, float] = {
            "radius": radius,
            "new_object_min_score": new_object_min_score,
        }
        if position_sigma_floor is not None:
            kwargs["position_sigma_floor"] = position_sigma_floor
        if position_sigma_fallback is not None:
            kwargs["position_sigma_fallback"] = position_sigma_fallback
        return BipartiteAssociation(**kwargs)
    if position_sigma_floor is not None or position_sigma_fallback is not None:
        raise ValueError(
            "position_sigma_floor and position_sigma_fallback only apply to bipartite association "
            "(version >= '2026-06-25' or 'latest')."
        )
    return NearestNeighbourAssociation(radius=radius, new_object_min_score=new_object_min_score)


class LSSTAlertEmulator(PipelineEmulator):
    """Tabular LSST Alert Production pipeline preset built purely from public stages.

    Assembles the 10-stage circular-Gaussian LSST alert pipeline with zero hidden rules
    outside its constituent public stages:

    1. :class:`~emulynx.scenes.FriendsOfFriendsScenes`
    2. :class:`~emulynx.tabular.GaussianCandidates`
    3. :class:`~emulynx.tabular.GaussianDetection`
    4. :class:`~emulynx.tabular.GaussianMeasurement`
    5. :class:`Extendedness`
    6. :class:`~emulynx.vetting.VettingStage` containing :class:`ReliabilityStep`
    7. :class:`BipartiteAssociation` (or :class:`NearestNeighbourAssociation` when
       ``version < "2026-06-25"``)
    8. :class:`ObjectUpdate`
    9. :class:`ForcedSelection`
    10. :class:`~emulynx.tabular.GaussianForced`

    Parameters
    ----------
    deblend : bool, default False
        If ``False``, merge touching grown footprints and emit one detection per
        footprint at its highest-significance peak; if ``True``, emit one detection
        per thresholded peak.
    version : str or datetime.date, optional
        Historical LSST Alert Production version selector: ``None`` or ``"latest"``
        (default), a strict ISO-8601 calendar date string ``"YYYY-MM-DD"``, or a
        ``datetime.date`` instance (``datetime.datetime`` is rejected). Dates compare
        against LSST Science Pipelines repository merge-to-``main`` milestone dates
        (local commit dates, not Prompt Processing deployment timestamps):

        - ``< 2026-02-25`` (pre-``ap_pipe`` PR #255 / ``w.2026.09``): sets default
          ``min_score=0.1`` (vs. ``0.5`` from ``2026-02-25`` onward). Note that
          ``forced_min_score`` remains ``0.5`` unless explicitly overridden, so
          detections scoring in ``[0.1, 0.5)`` pass vetting and update objects
          without counting toward :class:`ForcedSelection`.
        - ``< 2026-06-25`` (pre-``ap_association`` PR #358 / ``w.2026.26``): selects
          :class:`NearestNeighbourAssociation` instead of :class:`BipartiteAssociation`.

        Explicit keyword arguments override version defaults.
    vetting_model : VettingModel, optional
        Stateless numeric-output per-detection vetting model forwarded directly to
        :class:`ReliabilityStep`. Defaults to ``ConstantVettingModel(1.0)`` when
        ``None``.
    diff_noise_factor : float or mapping of str to float, default 1.0
        Difference-image tabular noise multiplier ``kappa_b`` [dimensionless]
        applied to ``work.visit.sigma_f`` (strictly positive scalar or per-band
        mapping).
    interaction_radius : float, default 10.0
        Friends-of-friends scene linking radius in arcseconds [arcsec] (``> 0``).
    max_rows_per_region : int, default 100_000
        Soft target maximum active component rows per HATS HEALPix region [count]
        (``>= 1``).
    margin : float, optional
        HATS sky border margin in arcseconds [arcsec] for whole-scene evaluation.
        Defaults to ``interaction_radius`` when ``None``.
    max_order : int, default 10
        Maximum HEALPix order in ``[0, 10]`` [dimensionless] for HATS region
        alignment.
    detection_threshold : float, default 5.0
        Minimum noisy detection significance ``S(c) + n(c)`` [dimensionless]
        (``> 0``).
    footprint_grow_nsigma : float, default 2.4
        Footprint dilation radius in units of PSF ``sigma`` [dimensionless]
        (``>= 0``).
    max_centroid_shift : float, default 5.0
        Maximum centroid climb distance and astrometric uncertainty saturation cap
        in pixels [px]. Must be strictly positive (``> 0``).
    aperture_radius : float, default 12.0
        Circular aperture photometry radius in pixels [px] (``> 0``; 2.4 arcsec at
        LSST's 0.2 arcsec/px scale), forwarded to both ``GaussianMeasurement``
        (which uses it to compute ``ap_flux``/``ap_fluxerr``) and
        ``ReliabilityStep`` (which stores it for upcoming PR 9 aperture-ratio
        feature extraction).
    extendedness_exponent : float, default 0.5
        Finite PSF second-moment trace normalization exponent [dimensionless]
        forwarded to :class:`Extendedness`.
    min_score : float, optional
        Inclusive minimum finite reliability score [dimensionless] enforced by
        :class:`ReliabilityStep`. When ``None``, uses the ``version`` default
        (``0.1`` for ``version < "2026-02-25"``; ``0.5`` otherwise).
    stamp_size : int, default 51
        Square cutout width in pixels [px] (``>= 1``).
    association_radius : float, default 1.0
        Maximum great-circle separation in arcseconds [arcsec] (``> 0``) for
        detection-to-object matching.
    position_sigma_floor : float, optional
        Minimum combined per-axis astrometric uncertainty floor in arcseconds
        [arcsec] (``> 0``) used in :class:`BipartiteAssociation` NLL scoring.
        Defaults to ``0.05`` when ``None`` for bipartite versions; passing a
        non-``None`` value with ``version < "2026-06-25"`` raises ``ValueError``.
    position_sigma_fallback : float, optional
        Fallback per-row astrometric uncertainty in arcseconds [arcsec] (``> 0``)
        substituted by :class:`BipartiteAssociation` when an individual detection or
        object lacks a finite positive error inside an error-bearing connected
        component. Defaults to ``0.2`` when ``None`` for bipartite versions; passing
        a non-``None`` value with ``version < "2026-06-25"`` raises ``ValueError``.
    new_object_min_score : float, default 0.1
        Inclusive minimum finite reliability score [dimensionless] required for an
        unmatched detection to spawn a new catalog object.
    history_window : float, default 360.0
        Trailing sliding history window duration in days [d] (finite ``>= 0.0`` or
        ``+inf``) shared by :class:`ObjectUpdate` and :class:`ForcedSelection`.
    bands : sequence of str, default ("u", "g", "r", "i", "z", "y")
        Ordered non-empty sequence of unique survey filter names forwarded to
        :class:`ObjectUpdate` for per-band ``{band}_flux_*`` object columns.
    forced_history_threshold : int, default 2
        Minimum number of qualifying in-window detections [count] (``>= 1``)
        required for an object to receive forced photometry in a visit.
    forced_min_score : float, default 0.5
        Inclusive minimum finite detection reliability score [dimensionless] for a
        detection to count toward ``forced_history_threshold``. Remains ``0.5`` even
        when ``version < "2026-02-25"`` lowers ``min_score`` to ``0.1`` unless
        explicitly overridden.

    Raises
    ------
    TypeError
        If ``version`` is a ``datetime.datetime`` or an unsupported type.
    ValueError
        If ``version`` is not ``"latest"`` or a valid strict ``"YYYY-MM-DD"`` date,
        if ``position_sigma_floor`` or ``position_sigma_fallback`` is explicitly
        passed for a pre-``2026-06-25`` version, or if any stage parameter is
        invalid.

    Notes
    -----
    **APDB Column Correspondence**

    The table below maps ``emulynx`` output columns to LSST Alert Production
    Database (APDB) tables and columns:

    ==================================  ===================================================================
    ``emulynx`` Output                  APDB Table & Columns
    ==================================  ===================================================================
    Object top-level columns            ``DiaObject``: ``diaObjectId`` (``object_id``), ``ra``, ``dec``,
                                        ``raErr`` (``ra_err``), ``decErr`` (``dec_err``),
                                        ``nDiaSources`` (``n_detections``),
                                        ``firstDiaSourceMjdTai`` (``first_mjd``),
                                        ``lastDiaSourceMjdTai`` (``last_mjd``), and per-band
                                        ``{band}_psfFluxMean`` (``{band}_flux_mean``),
                                        ``{band}_psfFluxMeanErr`` (``{band}_flux_mean_err``),
                                        ``{band}_psfFluxNdata`` (``{band}_flux_ndata``),
                                        ``{band}_psfFluxSigma`` (``{band}_flux_sigma``),
                                        ``{band}_psfFluxMin`` (``{band}_flux_min``),
                                        ``{band}_psfFluxMax`` (``{band}_flux_max``),
                                        ``{band}_psfFluxMaxSlope`` (``{band}_flux_max_slope``),
                                        ``{band}_psfFluxErrMean`` (``{band}_flux_err_mean``)
    ``lightcurve`` (``detected=True``)  ``DiaSource``: ``midpointMjdTai`` (``mjd``), ``band`` (``filter``),
                                        ``ra``, ``dec``, ``raErr`` (``ra_err``), ``decErr`` (``dec_err``),
                                        ``psfFlux`` (``flux``), ``psfFluxErr`` (``fluxerr``), ``snr``,
                                        ``apFlux`` (``ap_flux``), ``apFluxErr`` (``ap_fluxerr``),
                                        ``ixx``, ``iyy``, ``ixy``, ``ixxPSF`` (``ixx_psf``),
                                        ``iyyPSF`` (``iyy_psf``), ``ixyPSF`` (``ixy_psf``),
                                        ``extendedness``, ``reliability`` (``score``); plus compact
                                        alert-time ``DiaObject`` deltas (``obj_ra``, ``obj_dec``,
                                        ``obj_ra_err``, ``obj_dec_err``, ``obj_n_detections``,
                                        ``band_flux_*``)
    ``lightcurve`` (forced rows)        ``DiaForcedSource``: ``midpointMjdTai`` (``mjd``),
                                        ``band`` (``filter``), ``ra``/``dec`` (``obj_ra``/``obj_dec``),
                                        ``psfFlux`` (``forced_flux``), ``psfFluxErr`` (``forced_fluxerr``)
    ``band_updates`` (nested)           Sparse cross-band sliding-window aging updates (``obs_idx``,
                                        ``mjd``, ``filter``, ``flux_*``) paired with ``lightcurve`` alert
                                        deltas so :func:`~emulynx.surveys.lsst.expand_object_state`
                                        reconstructs the exact per-alert ``DiaObject`` snapshot table
    ==================================  ===================================================================

    **Documented Differences from LSST APDB**

    - Both ``emulynx`` (``ra_err``, ``dec_err`` in arcseconds [arcsec]) and Rubin
      APDB (``raErr``, ``decErr`` in degrees [deg]) represent on-sky tangent-plane
      uncertainties (``dRA * cos(Dec)``, ``dDec``), differing only in units
      (``apdb_deg = emulynx_arcsec / 3600.0`` with no extra ``cos(dec)`` factor).
    - ``object_id`` is ``emulynx``'s deterministic HEALPix-encoded identifier
      rather than an APDB sequence ID.
    - No ``diaSourceId`` column is emitted, and pixel/centroid quality-flag
      rejection (e.g. ``slot_Centroid_flag``) is not emulated.
    - ``ra_dec_Cov``, ``{band}_scienceFluxMean/MeanErr``, and
      ``{band}_fpFluxMean/MeanErr`` are not emulated.
    """

    def __init__(
        self,
        deblend: bool = False,
        *,
        version: str | datetime.date | None = None,
        vetting_model: VettingModel | None = None,
        diff_noise_factor: float | Mapping[str, float] = 1.0,
        interaction_radius: float = 10.0,
        max_rows_per_region: int = 100_000,
        margin: float | None = None,
        max_order: int = DEFAULT_MAX_HATS_ORDER,
        detection_threshold: float = 5.0,
        footprint_grow_nsigma: float = 2.4,
        max_centroid_shift: float = 5.0,
        aperture_radius: float = 12.0,
        extendedness_exponent: float = 0.5,
        min_score: float | None = None,
        stamp_size: int = 51,
        association_radius: float = 1.0,
        position_sigma_floor: float | None = None,
        position_sigma_fallback: float | None = None,
        new_object_min_score: float = 0.1,
        history_window: float = 360.0,
        bands: Sequence[str] = LSST_BANDS,
        forced_history_threshold: int = 2,
        forced_min_score: float = 0.5,
    ) -> None:
        defaults = _resolve_lsst_version(version)
        resolved_min_score = defaults.min_score if min_score is None else min_score
        assoc = _build_lsst_association(
            defaults,
            radius=association_radius,
            position_sigma_floor=position_sigma_floor,
            position_sigma_fallback=position_sigma_fallback,
            new_object_min_score=new_object_min_score,
        )

        super().__init__(
            [
                FriendsOfFriendsScenes(
                    interaction_radius,
                    max_rows_per_region=max_rows_per_region,
                    margin=margin,
                    max_order=max_order,
                ),
                GaussianCandidates(),
                GaussianDetection(
                    threshold=detection_threshold,
                    footprint_grow_nsigma=footprint_grow_nsigma,
                    max_centroid_shift=max_centroid_shift,
                    deblend=deblend,
                ),
                GaussianMeasurement(
                    aperture_radius=aperture_radius,
                    max_centroid_shift=max_centroid_shift,
                ),
                Extendedness(exponent=extendedness_exponent),
                VettingStage(
                    [
                        ReliabilityStep(
                            vetting_model,
                            min_score=resolved_min_score,
                            aperture_radius=aperture_radius,
                        )
                    ]
                ),
                assoc,
                ObjectUpdate(history_window=history_window, bands=bands),
                ForcedSelection(
                    history_threshold=forced_history_threshold,
                    min_score=forced_min_score,
                    history_window=history_window,
                ),
                GaussianForced(),
            ],
            stamp_size=stamp_size,
            diff_noise_factor=diff_noise_factor,
        )
