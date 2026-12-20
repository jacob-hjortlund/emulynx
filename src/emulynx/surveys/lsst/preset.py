"""LSST tabular alert production pipeline preset ``LSSTAlertEmulator``."""

from __future__ import annotations

from collections.abc import Mapping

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
from .association import BipartiteAssociation
from .forced import ForcedSelection
from .object_update import ObjectUpdate
from .vetting import ReliabilityStep

__all__ = [
    "LSSTAlertEmulator",
]


class LSSTAlertEmulator(PipelineEmulator):
    """Tabular LSST Alert Production pipeline preset built purely from public stages.

    Assembles the 9-stage circular-Gaussian LSST alert pipeline with zero hidden rules
    outside its constituent public stages:

    1. :class:`~emulynx.scenes.FriendsOfFriendsScenes`
    2. :class:`~emulynx.tabular.GaussianCandidates`
    3. :class:`~emulynx.tabular.GaussianDetection`
    4. :class:`~emulynx.tabular.GaussianMeasurement`
    5. :class:`~emulynx.vetting.VettingStage` containing :class:`ReliabilityStep`
    6. :class:`BipartiteAssociation`
    7. :class:`ObjectUpdate`
    8. :class:`ForcedSelection`
    9. :class:`~emulynx.tabular.GaussianForced`

    Parameters
    ----------
    deblend : bool, default False
        If ``False``, merge touching grown footprints and emit one detection per
        footprint at its highest-significance peak; if ``True``, emit one detection
        per thresholded peak.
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
        feature extraction without directly using it in PR 6).
    min_score : float, default 0.5
        Inclusive minimum finite reliability score [dimensionless] enforced by
        :class:`ReliabilityStep`.
    stamp_size : int, default 51
        Square cutout width in pixels [px] (``>= 1``).
    association_radius : float, default 1.0
        Maximum great-circle separation in arcseconds [arcsec] (``> 0``) for
        detection-to-object matching in :class:`BipartiteAssociation`.
    position_sigma_floor : float, default 0.05
        Minimum combined per-axis astrometric uncertainty floor in arcseconds
        [arcsec] (``> 0``) used in bipartite NLL scoring.
    position_sigma_fallback : float, default 0.2
        Fallback per-row astrometric uncertainty in arcseconds [arcsec] (``> 0``)
        substituted when an individual detection or object lacks a finite positive
        error inside an error-bearing connected component.
    new_object_min_score : float, default 0.1
        Inclusive minimum finite reliability score [dimensionless] required for an
        unmatched detection to spawn a new catalog object.
    history_window : float, default 360.0
        Trailing sliding history window duration in days [d] (finite ``>= 0.0`` or
        ``+inf``) shared by :class:`ObjectUpdate` and :class:`ForcedSelection`.
    forced_history_threshold : int, default 2
        Minimum number of qualifying in-window detections [count] (``>= 1``)
        required for an object to receive forced photometry in a visit.
    forced_min_score : float, default 0.5
        Inclusive minimum finite detection reliability score [dimensionless] for a
        detection to count toward ``forced_history_threshold``.

    Notes
    -----
    **APDB Column Correspondence**

    The table below maps ``emulynx`` output columns to LSST Alert Production
    Database (APDB) tables and columns. Columns marked *forthcoming* are planned
    for the full DIAObject record update (PR 7) and are not yet emitted by this
    preset:

    ==================================  ===================================================================
    ``emulynx`` Output                  APDB Table & Columns
    ==================================  ===================================================================
    Object top-level columns            ``DiaObject``: ``diaObjectId`` (``object_id``), ``ra``, ``dec``,
                                        ``raErr`` (``ra_err``), ``decErr`` (``dec_err``),
                                        ``nDiaSources`` (``n_detections``),
                                        ``firstDiaSourceMjdTai`` (``first_mjd``),
                                        ``lastDiaSourceMjdTai`` (``last_mjd``);
                                        *forthcoming (PR 7)*: per-band ``{band}_flux_*`` summaries and
                                        nested ``band_updates``
    ``lightcurve`` (``detected=True``)  ``DiaSource``: ``midpointMjdTai`` (``mjd``), ``band`` (``filter``),
                                        ``ra``, ``dec``, ``raErr`` (``ra_err``), ``decErr`` (``dec_err``),
                                        ``psfFlux`` (``flux``), ``psfFluxErr`` (``fluxerr``), ``snr``,
                                        ``apFlux`` (``ap_flux``), ``apFluxErr`` (``ap_fluxerr``),
                                        ``ixx``, ``iyy``, ``ixy``, ``ixxPSF`` (``ixx_psf``),
                                        ``iyyPSF`` (``iyy_psf``), ``ixyPSF`` (``ixy_psf``),
                                        ``reliability`` (``score``);
                                        *forthcoming (PR 7)*: ``extendedness``
    ``lightcurve`` (forced rows)        ``DiaForcedSource``: ``midpointMjdTai`` (``mjd``),
                                        ``band`` (``filter``), ``ra``/``dec`` (``obj_ra``/``obj_dec``),
                                        ``psfFlux`` (``forced_flux``), ``psfFluxErr`` (``forced_fluxerr``)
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
    - ``ra_dec_Cov`` and ``{band}_scienceFluxMean`` are not emulated.
    """

    def __init__(
        self,
        deblend: bool = False,
        *,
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
        min_score: float = 0.5,
        stamp_size: int = 51,
        association_radius: float = 1.0,
        position_sigma_floor: float = 0.05,
        position_sigma_fallback: float = 0.2,
        new_object_min_score: float = 0.1,
        history_window: float = 360.0,
        forced_history_threshold: int = 2,
        forced_min_score: float = 0.5,
    ) -> None:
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
                VettingStage(
                    [
                        ReliabilityStep(
                            vetting_model,
                            min_score=min_score,
                            aperture_radius=aperture_radius,
                        )
                    ]
                ),
                BipartiteAssociation(
                    radius=association_radius,
                    position_sigma_floor=position_sigma_floor,
                    position_sigma_fallback=position_sigma_fallback,
                    new_object_min_score=new_object_min_score,
                ),
                ObjectUpdate(history_window=history_window),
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
