"""Closed-form circular-Gaussian tabular forced-photometry stage ``GaussianForced``."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .._validation import series_to_int64
from ..hats_io import _canonicalize_1d_sky_coords
from ..stages import ForcedPhotometryStage
from ..workspace import ProductSpec, Workspace, empty_forced_frame
from ._common import (
    _eval_flux_map,
    _extract_visit_positive_components,
    _require_tabular_visit,
    _sigma_f_array,
    _TabularStageMixin,
)

__all__ = [
    "GaussianForced",
]


class GaussianForced(_TabularStageMixin, ForcedPhotometryStage):
    """Per-visit circular-Gaussian PSF forced-photometry stage on the shared visit noise field.

    Projects each target's canonical sky coordinates ``(obj_ra, obj_dec)`` [deg] to
    tangent-plane coordinates ``p`` [arcsec], evaluates the summed noise-free
    circular-Gaussian PSF flux map
    ``F_0(p) = sum_k F_k * exp(-|p - u_k|^2 / (4 * sigma^2))`` [nJy] for component
    positions ``u_k`` [arcsec], fluxes ``F_k`` [nJy], and PSF width ``sigma`` [arcsec],
    computes ``forced_fluxerr = sigma_F(F_0(p))`` [nJy], and adds correlated visit noise
    ``forced_flux = F_0(p) + forced_fluxerr * n(p)`` [nJy] drawn from the same
    continuous visit noise field used by detection and measurement stages. On zero-flux
    visits (no positive-flux scene components), ``F_0(p) == 0.0`` and targets receive
    pure sky-background noise ``sigma_F(0) * n(p)`` [nJy].

    Notes
    -----
    All positive-flux components in the active visit are summed into ``F_0(p)``
    before evaluating ``sigma_F`` and adding visit noise (blending before noise).
    This stage is completely stateless, survey-neutral, and stdlib-picklable.
    """

    reads: tuple[str, ...] = ("components", "forced_targets")
    writes: tuple[str | ProductSpec, ...] = ("forced",)
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "forced_targets": ("local_object_id", "obj_ra", "obj_dec"),
    }

    def run(self, work: Workspace) -> None:
        """Evaluate closed-form PSF forced photometry at ``work["forced_targets"]`` positions.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``components``,
            ``forced_targets``, and visit metadata.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` lacks valid PSF width [arcsec], pixel scale
            [arcsec/px], rotation [deg], or deterministic ``sigma_f`` [nJy].
        TypeError
            If ``work["forced_targets"]`` is neither a ``pandas.DataFrame`` nor
            ``None``.
        ValueError
            If required columns (``local_object_id``, ``obj_ra``, ``obj_dec``)
            are missing, object IDs are non-integer or null, target coordinates
            are non-finite or out of range, or ``sigma_f`` returns invalid errors.
        """
        visit, sigma, sigma_f = _require_tabular_visit(work, stage_name="GaussianForced")
        forced_targets = work["forced_targets"]
        if forced_targets is None:
            work["forced"] = empty_forced_frame()
            return
        if not isinstance(forced_targets, pd.DataFrame):
            raise TypeError(
                "work['forced_targets'] must be a pandas.DataFrame or None, "
                f"got {type(forced_targets).__name__}."
            )
        if len(forced_targets) == 0:
            work["forced"] = empty_forced_frame()
            return

        for req_col in ("local_object_id", "obj_ra", "obj_dec"):
            if req_col not in forced_targets.columns:
                raise ValueError(f"GaussianForced requires column {req_col!r} on forced_targets.")

        oids = series_to_int64(forced_targets["local_object_id"], name="forced_targets.local_object_id")
        obj_ra, obj_dec = _canonicalize_1d_sky_coords(
            forced_targets["obj_ra"], forced_targets["obj_dec"], caller="GaussianForced"
        )

        px, py = work.sampler.sky_to_tangent(obj_ra, obj_dec, visit.obs_idx)
        comps = _extract_visit_positive_components(work, obs_idx=visit.obs_idx)
        f0 = _eval_flux_map(px, py, *comps, sigma)
        forced_fluxerr = _sigma_f_array(sigma_f, f0)
        n_val = work.sampler.noise_field_tangent(px, py, visit.obs_idx)
        forced_flux = f0 + forced_fluxerr * n_val

        n_targets = oids.shape[0]
        work["forced"] = pd.DataFrame(
            {
                "scene_id": np.full(n_targets, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n_targets, visit.obs_idx, dtype=np.int64),
                "local_object_id": oids,
                "obj_ra": obj_ra,
                "obj_dec": obj_dec,
                "forced_flux": forced_flux,
                "forced_fluxerr": forced_fluxerr,
            }
        )
