"""Shared positive-flux point-source indexing helpers for image synthesis and templates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .._validation import _isin_sorted_int64, _sorted_run_spans
from ..sampler import sky_to_tangent
from .grid import SceneGrid

__all__ = [
    "PointSourceTriples",
    "index_scene_point_sources",
]

PointSourceTriples = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


def index_scene_point_sources(
    observations: pd.DataFrame,
    grid: SceneGrid,
    *,
    pixel_scale: float | None = None,
    origin_i: int | None = None,
    origin_j: int | None = None,
    covering: NDArray[np.int64] | None = None,
) -> dict[int, PointSourceTriples]:
    """Index positive-flux observation rows by ``obs_idx`` in tangent-plane pixel coordinates.

    Filters strictly to rows with ``flux_perfect > 0.0`` (and optionally ``obs_idx``
    present in ``covering``), sorts stably by ``obs_idx``, and groups contiguous
    read-only ``float64`` views ``(i_coords, j_coords, fluxes)`` per visit. Defaults
    to the oversampled ``grid`` pixel scale and origin when overrides are ``None``.

    Parameters
    ----------
    observations : pandas.DataFrame
        Component observations table containing ``obs_idx``, ``ra`` [deg],
        ``dec`` [deg], and ``flux_perfect`` [nJy].
    grid : SceneGrid
        Scene tangent-plane grid supplying ``(ra0, dec0)`` and default oversampled
        ``pixel_scale``, ``origin_i``, and ``origin_j``.
    pixel_scale : float or None, optional
        Output pixel scale [arcsec / pixel]; defaults to ``grid.pixel_scale``.
    origin_i : int or None, optional
        Integer frame origin offset along ``+x`` (East) [pixels]; defaults to
        ``grid.origin_i``.
    origin_j : int or None, optional
        Integer frame origin offset along ``+y`` (North) [pixels]; defaults to
        ``grid.origin_j``.
    covering : numpy.ndarray of int64 or None, optional
        Optional 1D array of covering ``obs_idx`` values to retain; ``None`` keeps
        all positive-flux observations.

    Returns
    -------
    dict of int to tuple of numpy.ndarray
        Mapping ``obs_idx -> (i_coords, j_coords, fluxes)`` where each array is a
        read-only contiguous ``float64`` view preserving original row order within
        each visit.
    """
    if covering is not None and covering.size == 0:
        return {}
    flux_all = observations["flux_perfect"].to_numpy(dtype=np.float64)
    pos_rows = np.flatnonzero(flux_all > 0.0)
    if pos_rows.size == 0:
        return {}
    obs_pos = observations["obs_idx"].to_numpy(dtype=np.int64)[pos_rows]
    if covering is not None:
        in_cov = _isin_sorted_int64(obs_pos, np.sort(covering))
        if not bool(np.any(in_cov)):
            return {}
        sel_rows = pos_rows[in_cov]
        sel_obs = obs_pos[in_cov]
    else:
        sel_rows = pos_rows
        sel_obs = obs_pos

    order = np.argsort(sel_obs, kind="stable")
    s_obs = sel_obs[order]
    s_rows = sel_rows[order]
    s_flux = np.ascontiguousarray(flux_all[s_rows], dtype=np.float64)
    sel_ra = observations["ra"].to_numpy(dtype=np.float64)[s_rows]
    sel_dec = observations["dec"].to_numpy(dtype=np.float64)[s_rows]
    x_e, y_n = sky_to_tangent(sel_ra, sel_dec, grid.ra0, grid.dec0)
    scale = grid.pixel_scale if pixel_scale is None else pixel_scale
    orig_i = grid.origin_i if origin_i is None else origin_i
    orig_j = grid.origin_j if origin_j is None else origin_j
    s_ic = np.ascontiguousarray(x_e / scale - orig_i, dtype=np.float64)
    s_jc = np.ascontiguousarray(y_n / scale - orig_j, dtype=np.float64)
    for arr in (s_ic, s_jc, s_flux):
        arr.flags.writeable = False

    starts, stops = _sorted_run_spans(s_obs)
    return {
        int(s_obs[st]): (s_ic[st:en], s_jc[st:en], s_flux[st:en])
        for st, en in zip(starts.tolist(), stops.tolist(), strict=True)
    }
