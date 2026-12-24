"""LSST image-domain alert production pipeline preset ``LSSTImageAlertEmulator``."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from ..._validation import require_bool
from ...hats_io import DEFAULT_MAX_HATS_ORDER
from ...images.cutouts import Cutouts
from ...images.pixel_forced import PixelForced
from ...images.psf import UsePSF
from ...images.static_light import StaticLight
from ...pipeline_emulator import PipelineEmulator
from ...scenes import FriendsOfFriendsScenes
from ...stages import Stage, StaticLightStage, TemplatesStage
from ...tabular import GaussianCandidates
from ...vetting import VettingModel, VettingStage
from .extendedness import Extendedness
from .forced import ForcedSelection
from .object_update import ObjectUpdate
from .pixel_detection import PixelDetection
from .pixel_measurement import PixelMeasurement
from .preset import _build_lsst_association, _resolve_lsst_version
from .science_and_difference import ScienceAndDifference
from .summaries import LSST_BANDS
from .templates import Templates
from .vetting import ReliabilityStep

if TYPE_CHECKING:
    from ...images._lens_prep import LensSpec
    from ...images.psf import PSFProfile

__all__ = [
    "LSSTImageAlertEmulator",
]


class _UnsetType:
    """Sentinel distinguishing omitted ``stamp_quantization_divisor`` from explicit ``None``."""

    def __repr__(self) -> str:
        """Return a readable sentinel representation for Sphinx and ``inspect.signature``."""
        return "<unset>"


_UNSET: Final[_UnsetType] = _UnsetType()

_LSST_MIN_CUTOUT_SIZE: Final[int] = 30
_LSST_MAX_CUTOUT_SIZE: Final[int] = 102
_LSST_QUANTIZATION_DIVISOR: Final[float] = 16.0


def _resolve_light_stage(
    light: Mapping[str, Mapping[str, str]] | None,
    lenses: Mapping[str, LensSpec] | None,
    lens_wrappers: Mapping[str, str] | None,
) -> StaticLightStage:
    """Build ``StaticLight`` or an empty ``StaticLightStage``, rejecting orphaned lens arguments."""
    if light is None:
        if lenses is not None or lens_wrappers is not None:
            raise ValueError("lenses and lens_wrappers cannot be provided when light is None.")
        return StaticLightStage()
    return StaticLight(light, lenses=lenses, lens_wrappers=lens_wrappers)


def _resolve_templates_stage(templates: TemplatesStage | None) -> TemplatesStage:
    """Return the supplied ``TemplatesStage`` or default ``Templates(min_visits=1)``."""
    if templates is None:
        return Templates(min_visits=1)
    if not isinstance(templates, TemplatesStage):
        raise TypeError(f"templates must be a TemplatesStage or None, got {type(templates).__name__}.")
    return templates


def _resolve_cutouts_stage(
    stamps: bool | Cutouts,
    *,
    min_cutout_size: int | None,
    max_cutout_size: int | None,
    include_forced_stamps: bool | None,
    forced_cutout_size: int | None,
    stamp_quantization_divisor: float | None | _UnsetType,
    stamp_compact_variance: bool | None,
) -> Cutouts | None:
    """Validate ``stamps`` and override kwargs, returning a configured ``Cutouts`` stage or ``None``."""
    overrides = [
        name
        for name, is_set in (
            ("min_cutout_size", min_cutout_size is not None),
            ("max_cutout_size", max_cutout_size is not None),
            ("include_forced_stamps", include_forced_stamps is not None),
            ("forced_cutout_size", forced_cutout_size is not None),
            ("stamp_quantization_divisor", not isinstance(stamp_quantization_divisor, _UnsetType)),
            ("stamp_compact_variance", stamp_compact_variance is not None),
        )
        if is_set
    ]

    if isinstance(stamps, Cutouts):
        if overrides:
            raise ValueError(f"Stamp override kwargs {overrides} cannot be combined with a Cutouts instance.")
        return stamps

    enable_stamps = require_bool(stamps, name="stamps")
    if not enable_stamps:
        if overrides:
            raise ValueError(f"Stamp override kwargs {overrides} cannot be combined with stamps=False.")
        return None

    qdiv = (
        _LSST_QUANTIZATION_DIVISOR
        if isinstance(stamp_quantization_divisor, _UnsetType)
        else stamp_quantization_divisor
    )
    return Cutouts(
        min_cutout_size=_LSST_MIN_CUTOUT_SIZE if min_cutout_size is None else min_cutout_size,
        max_cutout_size=_LSST_MAX_CUTOUT_SIZE if max_cutout_size is None else max_cutout_size,
        size_col="bbox_size",
        include_forced=False if include_forced_stamps is None else include_forced_stamps,
        forced_cutout_size=forced_cutout_size,
        quantization_divisor=qdiv,
        compact_variance=True if stamp_compact_variance is None else stamp_compact_variance,
    )


class LSSTImageAlertEmulator(PipelineEmulator):
    """Image-domain LSST Alert Production pipeline preset built from public stages.

    Assembles the 14-stage pixel-domain LSST alert pipeline (or 15 stages when
    cutout export is enabled) with zero hidden rules outside its constituent
    public stages:

    1. :class:`~emulynx.scenes.FriendsOfFriendsScenes`
    2. :class:`~emulynx.images.UsePSF`
    3. :class:`~emulynx.images.StaticLight` (or empty
       :class:`~emulynx.stages.StaticLightStage` when ``light is None``)
    4. :class:`~emulynx.tabular.GaussianCandidates` (``min_snr=2.0``)
    5. :class:`Templates` (``min_visits=1`` unless ``templates`` is provided)
    6. :class:`ScienceAndDifference`
    7. :class:`PixelDetection`
    8. :class:`PixelMeasurement`
    9. :class:`Extendedness`
    10. :class:`~emulynx.vetting.VettingStage` containing :class:`ReliabilityStep`
    11. :class:`BipartiteAssociation` (or :class:`NearestNeighbourAssociation` when
        ``version < "2026-06-25"``)
    12. :class:`ObjectUpdate`
    13. :class:`ForcedSelection`
    14. :class:`~emulynx.images.PixelForced` (``include_science_flux=True``)
    15. Optional :class:`~emulynx.images.Cutouts` (when ``stamps=True`` or a
        custom :class:`~emulynx.images.Cutouts` instance is supplied)

    Parameters
    ----------
    psf : PSFProfile
        Per-visit PSF profile forwarded directly to :class:`~emulynx.images.UsePSF`.
    light : mapping of str to mapping of str to str, optional
        Optional class-to-node role specification (``"sky"``, ``"lens"``, or
        ``"lensed"``) forwarded to :class:`~emulynx.images.StaticLight`. When
        ``None``, an empty :class:`~emulynx.stages.StaticLightStage` is used.
    lenses : mapping of str to LensSpec, optional
        Optional per-class gravitational-lens specifications forwarded to
        :class:`~emulynx.images.StaticLight`. Rejected when ``light is None``.
    lens_wrappers : mapping of str to str, optional
        Optional per-class wrapper node labels forwarded to
        :class:`~emulynx.images.StaticLight`. Rejected when ``light is None``.
    templates : TemplatesStage, optional
        Custom template-generation stage (e.g.
        :class:`~emulynx.images.PerfectTemplates`). Defaults to
        ``Templates(min_visits=1)`` when ``None``.
    vetting_model : VettingModel, optional
        Stateless numeric-output per-detection vetting model forwarded directly to
        :class:`ReliabilityStep`. Defaults to ``ConstantVettingModel(1.0)`` when
        ``None``.
    stamps : bool or Cutouts, default False
        Whether to append the default LSST variable-size
        :class:`~emulynx.images.Cutouts` stage (``True``), omit cutouts (``False``),
        or append the supplied :class:`~emulynx.images.Cutouts` instance directly.
        Enabling cutouts (``stamps=True`` or a :class:`~emulynx.images.Cutouts`
        instance) sets ``Cutouts.requires_output_path = True``, so ``output_path``
        must be supplied to ``emulate()`` / ``emulate_products()``.
    min_cutout_size : int, optional
        Override minimum square cutout width in pixels [px] when ``stamps=True``
        (LSST default: ``30``). Rejected when ``stamps`` is ``False`` or a
        :class:`~emulynx.images.Cutouts` instance.
    max_cutout_size : int, optional
        Override maximum square cutout width in pixels [px] when ``stamps=True``
        (LSST default: ``102``). Rejected when ``stamps`` is ``False`` or a
        :class:`~emulynx.images.Cutouts` instance.
    include_forced_stamps : bool, optional
        Override whether unshadowed forced rows also receive cutouts when
        ``stamps=True`` (LSST default: ``False``). Rejected when ``stamps`` is
        ``False`` or a :class:`~emulynx.images.Cutouts` instance.
    forced_cutout_size : int, optional
        Override fixed square forced-cutout width in pixels [px] when
        ``stamps=True`` (defaults to ``min_cutout_size``). Rejected when
        ``stamps`` is ``False`` or a :class:`~emulynx.images.Cutouts` instance.
    stamp_quantization_divisor : float or None, optional
        Override ``int16`` flux quantization divisor [dimensionless] when
        ``stamps=True`` (emulator storage default: ``16.0``; pass ``None`` for
        unquantized ``float32`` flux). Rejected when ``stamps`` is ``False`` or a
        :class:`~emulynx.images.Cutouts` instance.
    stamp_compact_variance : bool, optional
        Override whether variance cutout planes use scaled ``float16`` when
        ``stamps=True`` (emulator storage default: ``True``; ``False`` stores
        unquantized ``float32``). Rejected when ``stamps`` is ``False`` or a
        :class:`~emulynx.images.Cutouts` instance.
    deblend : bool, default False
        If ``False``, emit only the highest-``|S|`` peak per merged grown
        footprint; if ``True``, emit all peaks up to the area cap.
    version : str or datetime.date, optional
        Historical LSST Alert Production version selector: ``None`` or ``"latest"``
        (default), a strict ISO-8601 calendar date string ``"YYYY-MM-DD"``, or a
        ``datetime.date`` instance (``datetime.datetime`` is rejected). Dates
        compare against LSST Science Pipelines merge-to-``main`` milestones:

        - ``< 2026-02-25`` (pre-``ap_pipe`` PR #255 / ``w.2026.09``): sets default
          ``min_score=0.1`` (vs. ``0.5`` from ``2026-02-25`` onward).
        - ``< 2026-06-25`` (pre-``ap_association`` PR #358 / ``w.2026.26``):
          selects :class:`NearestNeighbourAssociation` instead of
          :class:`BipartiteAssociation`.

        Explicit keyword arguments override version defaults.
    interaction_radius : float, default 16.0
        Friends-of-friends scene linking radius in arcseconds [arcsec] (``> 0``).
    max_rows_per_region : int, default 5_000
        Soft target maximum active component rows per HATS HEALPix region [count]
        (``>= 1``).
    margin : float, optional
        HATS sky border margin in arcseconds [arcsec] for whole-scene evaluation.
        Defaults to ``interaction_radius`` when ``None``.
    max_order : int, default 10
        Maximum HEALPix order in ``[0, 10]`` [dimensionless] for HATS region
        alignment.
    detection_threshold : float, default 5.0
        Minimum bipolar pixel-detection significance ``|S|`` [sigma] (``> 0``).
    footprint_grow_nsigma : float, default 2.4
        Isotropic footprint dilation multiplier in units of PSF ``sigma``
        [dimensionless] (``>= 0``).
    max_centroid_shift : float, default 5.0
        Maximum radial centroid shift cap in pixels [px] (``>= 0``; ``0.0``
        disables the cap).
    aperture_radius : float, default 12.0
        Circular aperture photometry radius in pixels [px] (``> 0``; 2.4 arcsec at
        LSST's 0.2 arcsec/px scale), forwarded to both :class:`PixelMeasurement`
        and :class:`ReliabilityStep`.
    extendedness_exponent : float, default 0.5
        Finite PSF second-moment trace normalization exponent [dimensionless]
        forwarded to :class:`Extendedness`.
    min_score : float, optional
        Inclusive minimum finite reliability score [dimensionless] enforced by
        :class:`ReliabilityStep`. When ``None``, uses the ``version`` default
        (``0.1`` for ``version < "2026-02-25"``; ``0.5`` otherwise).
    stamp_size : int, default 51
        Base square image cutout width in pixels [px] (``>= 1``). When a
        :class:`~emulynx.images.Cutouts` stage is appended (``stamps=True`` or a
        custom :class:`~emulynx.images.Cutouts` instance),
        :attr:`image_cutout_size` expands to
        ``max(stamp_size, cutouts.required_image_cutout_size(stamp_size=stamp_size))``
        (which includes ``forced_cutout_size`` when forced cutouts are enabled).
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
        detection to count toward ``forced_history_threshold``.

    Raises
    ------
    TypeError
        If ``psf`` is not a :class:`~emulynx.images.PSFProfile`, ``templates`` is
        not a :class:`~emulynx.stages.TemplatesStage` or ``None``, ``stamps`` is
        not a ``bool`` or :class:`~emulynx.images.Cutouts`, or ``version`` has an
        unsupported type.
    ValueError
        If any stamp override keyword argument is supplied when ``stamps=False`` or
        when ``stamps`` is a :class:`~emulynx.images.Cutouts` instance, if
        ``lenses`` or ``lens_wrappers`` is supplied with ``light=None``, if
        ``version`` is invalid, if bipartite-only arguments are supplied on a
        pre-``2026-06-25`` version, or if any constituent stage rejects its
        parameters.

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
                                        ``ra_dec_Cov`` (``ra_dec_cov``), ``psfFlux`` (``flux``),
                                        ``psfFluxErr`` (``fluxerr``), ``snr``, ``psfChi2`` (``psf_chi2``),
                                        ``psfNdata`` (``psf_ndata``), ``scienceFlux`` (``science_flux``),
                                        ``scienceFluxErr`` (``science_fluxerr``),
                                        ``templateFlux`` (``template_flux``),
                                        ``templateFluxErr`` (``template_fluxerr``),
                                        ``apFlux`` (``ap_flux``), ``apFluxErr`` (``ap_fluxerr``),
                                        ``ixx``, ``iyy``, ``ixy``, ``ixxPSF`` (``ixx_psf``),
                                        ``iyyPSF`` (``iyy_psf``), ``ixyPSF`` (``ixy_psf``),
                                        ``bboxSize`` (``bbox_size``), ``extendedness``,
                                        ``reliability`` (``score``); optional ``stamp_id`` /
                                        ``cutout_size`` referencing ``<survey>_aux/`` Parquet cutouts;
                                        plus compact alert-time ``DiaObject`` deltas (``obj_ra``,
                                        ``obj_dec``, ``obj_ra_err``, ``obj_dec_err``,
                                        ``obj_n_detections``, ``band_flux_*``)
    ``lightcurve`` (forced rows)        ``DiaForcedSource``: ``midpointMjdTai`` (``mjd``),
                                        ``band`` (``filter``), ``ra``/``dec`` (``obj_ra``/``obj_dec``),
                                        ``psfFlux`` (``forced_flux``), ``psfFluxErr`` (``forced_fluxerr``),
                                        ``scienceFlux`` (``forced_science_flux``),
                                        ``scienceFluxErr`` (``forced_science_fluxerr``); optional
                                        ``stamp_id`` / ``cutout_size`` when ``include_forced_stamps=True``
    ``band_updates`` (nested)           Sparse cross-band sliding-window aging updates (``obs_idx``,
                                        ``mjd``, ``filter``, ``flux_*``) paired with ``lightcurve`` alert
                                        deltas so :func:`~emulynx.surveys.lsst.expand_object_state`
                                        reconstructs the exact per-alert ``DiaObject`` snapshot table
    ==================================  ===================================================================

    **Documented Differences from LSST APDB**

    - Both ``emulynx`` (``ra_err``, ``dec_err`` [arcsec], ``ra_dec_cov``
      [arcsec^2]) and Rubin APDB (``raErr``, ``decErr`` [deg], ``ra_dec_Cov``
      [deg^2]) represent on-sky tangent-plane values (``dRA * cos(Dec)``,
      ``dDec``), differing only in units (``apdb_deg = emulynx_arcsec / 3600.0``
      and ``apdb_deg2 = emulynx_arcsec2 / 3600.0**2`` with no extra ``cos(Dec)``
      factor).
    - ``object_id`` is ``emulynx``'s deterministic HEALPix-encoded identifier
      rather than an APDB sequence ID, and no ``diaSourceId`` column is emitted.
    - Cutouts are stored compactly in ``<survey>_aux/`` region Parquet files and
      loaded via :func:`~emulynx.images.load_stamps` rather than inline pixel
      columns; pixel/mask flag planes are omitted.
    - Aperture corrections are omitted from photometry measurements.
    - Adaptive second moments (``ixx``, ``iyy``, ``ixy``) are rotated into
      celestial ``(East, North)`` coordinates (preserving ``arcsec^2`` units and
      object-vs.-PSF parity at nonzero visit rotation), whereas Rubin's
      ``DiaSource.yaml`` currently scales detector HSM moments by scalar
      ``pixScale**2``.
    - ``DiaObject.ra_dec_Cov`` (only per-detection ``ra_dec_cov`` is emitted),
      ``{band}_scienceFluxMean/MeanErr``, and ``{band}_fpFluxMean/MeanErr``
      object summaries are not emulated.
    """

    def __init__(
        self,
        psf: PSFProfile,
        light: Mapping[str, Mapping[str, str]] | None = None,
        *,
        lenses: Mapping[str, LensSpec] | None = None,
        lens_wrappers: Mapping[str, str] | None = None,
        templates: TemplatesStage | None = None,
        vetting_model: VettingModel | None = None,
        stamps: bool | Cutouts = False,
        min_cutout_size: int | None = None,
        max_cutout_size: int | None = None,
        include_forced_stamps: bool | None = None,
        forced_cutout_size: int | None = None,
        stamp_quantization_divisor: float | None | _UnsetType = _UNSET,
        stamp_compact_variance: bool | None = None,
        deblend: bool = False,
        version: str | datetime.date | None = None,
        interaction_radius: float = 16.0,
        max_rows_per_region: int = 5_000,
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
        light_stage = _resolve_light_stage(light, lenses, lens_wrappers)
        templates_stage = _resolve_templates_stage(templates)
        cutouts_stage = _resolve_cutouts_stage(
            stamps,
            min_cutout_size=min_cutout_size,
            max_cutout_size=max_cutout_size,
            include_forced_stamps=include_forced_stamps,
            forced_cutout_size=forced_cutout_size,
            stamp_quantization_divisor=stamp_quantization_divisor,
            stamp_compact_variance=stamp_compact_variance,
        )
        defaults = _resolve_lsst_version(version)
        resolved_min_score = defaults.min_score if min_score is None else min_score
        assoc = _build_lsst_association(
            defaults,
            radius=association_radius,
            position_sigma_floor=position_sigma_floor,
            position_sigma_fallback=position_sigma_fallback,
            new_object_min_score=new_object_min_score,
        )

        stages: list[Stage] = [
            FriendsOfFriendsScenes(
                interaction_radius,
                max_rows_per_region=max_rows_per_region,
                margin=margin,
                max_order=max_order,
            ),
            UsePSF(psf),
            light_stage,
            GaussianCandidates(min_snr=2.0),
            templates_stage,
            ScienceAndDifference(),
            PixelDetection(
                detection_threshold=detection_threshold,
                footprint_grow_nsigma=footprint_grow_nsigma,
                deblend=deblend,
            ),
            PixelMeasurement(
                max_centroid_shift=max_centroid_shift,
                aperture_radius=aperture_radius,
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
            PixelForced(include_science_flux=True),
        ]
        if cutouts_stage is not None:
            stages.append(cutouts_stage)

        super().__init__(stages, stamp_size=stamp_size)
