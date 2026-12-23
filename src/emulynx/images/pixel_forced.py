"""Survey-neutral ``PixelForced`` per-visit forced-photometry stage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .._validation import require_bool
from ..stages import ForcedPhotometryStage
from ..workspace import ColumnSpec, ProductSpec, empty_forced_frame
from ._photometry import evaluate_psf_photometry, prepare_psf_stamp
from .psf import psf_native_half_width

if TYPE_CHECKING:
    from ..workspace import Workspace

__all__ = [
    "PixelForced",
]

_EMPTY_FORCED_NO_SCI: pd.DataFrame = empty_forced_frame()
_EMPTY_FORCED_WITH_SCI: pd.DataFrame = _EMPTY_FORCED_NO_SCI.assign(
    forced_science_flux=pd.Series([], dtype=np.float64),
    forced_science_fluxerr=pd.Series([], dtype=np.float64),
)
_READS_NO_SCI: tuple[str, ...] = ("forced_targets", "psf", "difference_image")
_READS_WITH_SCI: tuple[str, ...] = ("forced_targets", "psf", "difference_image", "science_image")
_SCIENCE_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("forced_science_flux", "forced", np.float64),
    ColumnSpec("forced_science_fluxerr", "forced", np.float64),
)


class PixelForced(ForcedPhotometryStage):
    """Per-visit image-domain PSF forced-photometry stage.

    Evaluates unweighted linear least-squares PSF photometry at every target's
    canonical sky coordinates ``(obj_ra, obj_dec)`` [deg] on
    ``work["difference_image"]`` (and optionally on ``work["science_image"]``
    using the exact same prepared PSF stamp placement) with ``work["psf"].estimated``.
    Rows whose coordinates are non-finite, outside ``[-90, 90]`` deg in declination,
    or outside ``difference_image.valid_slices`` are preserved with ``NaN`` fluxes
    and uncertainties.

    Parameters
    ----------
    include_science_flux : bool, default True
        When ``True``, also read ``work["science_image"]`` and emit
        ``forced_science_flux`` and ``forced_science_fluxerr`` [nJy] alongside
        core ``forced_flux`` and ``forced_fluxerr`` [nJy].

    Raises
    ------
    TypeError
        If ``include_science_flux`` is not a boolean scalar.
    """

    writes: tuple[str | ProductSpec, ...] = ("forced",)
    reads_columns: Mapping[str, tuple[str, ...]] = {
        "forced_targets": ("scene_id", "obs_idx", "local_object_id", "obj_ra", "obj_dec"),
    }

    def __init__(self, *, include_science_flux: bool = True) -> None:
        enabled = require_bool(include_science_flux, name="include_science_flux")
        self._include_science_flux: bool = enabled
        self.reads: tuple[str, ...] = _READS_WITH_SCI if enabled else _READS_NO_SCI
        self.columns: tuple[ColumnSpec, ...] = _SCIENCE_COLUMNS if enabled else ()

    @property
    def include_science_flux(self) -> bool:
        """Return whether direct science-image forced photometry columns are emitted."""
        return self._include_science_flux

    def run(self, work: Workspace) -> None:
        """Measure PSF forced photometry at ``work["forced_targets"]`` positions.

        Short-circuits to a fresh typed empty ``forced`` DataFrame without reading
        ``psf``, ``difference_image``, or ``science_image`` when ``forced_targets``
        is empty, and without reading ``psf`` or ``science_image`` when
        ``difference_image`` is ``None``.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``forced_targets`` and visit
            image products (``psf``, ``difference_image``, and optionally
            ``science_image``).

        Raises
        ------
        ValueError
            If a target plane has ``variance=None``.
        """
        empty_tpl = _EMPTY_FORCED_WITH_SCI if self._include_science_flux else _EMPTY_FORCED_NO_SCI
        targets = work["forced_targets"]
        if len(targets) == 0:
            work["forced"] = empty_tpl.copy(deep=True)
            return
        diff_plane = work["difference_image"]
        if diff_plane is None:
            work["forced"] = empty_tpl.copy(deep=True)
            return

        visit = work.visit
        assert visit is not None
        obs_idx = visit.obs_idx
        psf_est = work["psf"].estimated
        sci_plane = work["science_image"] if self._include_science_flux else None
        half_width = psf_native_half_width(psf_est, obs_idx, rotation=diff_plane.rotation)

        n = len(targets)
        ra = targets["obj_ra"].to_numpy(dtype=np.float64, copy=False)
        dec = targets["obj_dec"].to_numpy(dtype=np.float64, copy=False)
        valid = np.isfinite(ra) & np.isfinite(dec) & (dec >= -90.0) & (dec <= 90.0)
        x_arr = np.full(n, np.nan, dtype=np.float64)
        y_arr = np.full(n, np.nan, dtype=np.float64)
        if bool(np.any(valid)):
            x_arr[valid], y_arr[valid] = diff_plane.sky_to_pixel(ra[valid], dec[valid])

        f_diff = np.full(n, np.nan, dtype=np.float64)
        fe_diff = np.full(n, np.nan, dtype=np.float64)
        f_sci = np.full(n, np.nan, dtype=np.float64) if self._include_science_flux else None
        fe_sci = np.full(n, np.nan, dtype=np.float64) if self._include_science_flux else None

        for k in np.flatnonzero(valid):
            placement = prepare_psf_stamp(
                psf_est,
                obs_idx,
                diff_plane,
                float(x_arr[k]),
                float(y_arr[k]),
                half_width=half_width,
            )
            f_diff[k], fe_diff[k], _ = evaluate_psf_photometry(diff_plane, placement)
            if sci_plane is not None:
                assert f_sci is not None and fe_sci is not None
                f_sci[k], fe_sci[k], _ = evaluate_psf_photometry(sci_plane, placement)

        data: dict[str, NDArray[Any]] = {
            "scene_id": targets["scene_id"].to_numpy(dtype=np.int64, copy=False),
            "obs_idx": targets["obs_idx"].to_numpy(dtype=np.int64, copy=False),
            "local_object_id": targets["local_object_id"].to_numpy(dtype=np.int64, copy=False),
            "obj_ra": ra,
            "obj_dec": dec,
            "forced_flux": f_diff,
            "forced_fluxerr": fe_diff,
        }
        if f_sci is not None and fe_sci is not None:
            data["forced_science_flux"] = f_sci
            data["forced_science_fluxerr"] = fe_sci
        work["forced"] = pd.DataFrame(data, copy=True)
