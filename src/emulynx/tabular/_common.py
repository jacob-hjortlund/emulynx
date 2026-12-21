"""Shared Gaussian PSF surface math, canonicalization, and tabular compatibility checks."""

from __future__ import annotations

import functools
import math
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.noise_models.base_noise_models import FluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from .._validation import coerce_float64_array
from ..batch import BatchWorkspace
from ..exceptions import CompatibilityError
from ..sampler import (
    KeyedSampler,
    check_psf_sigma_compatibility,
)
from ..stages import _validate_obstable_float_col
from ..workspace import VisitContext, Workspace, empty_detections_frame

APERTURE_NOISE_DRAW_NAME: str = "emulynx.tabular.aperture_noise"
"""Reserved draw name for independent circular-aperture noise draws."""

MOMENT_NOISE_DRAW_NAME: str = "emulynx.tabular.moment_noise"
"""Reserved draw name for correlated adaptive-moment noise draws."""

_COMPAT_TEST_FLUXES: tuple[float, ...] = (0.0, 100.0, 10_000.0)
_FLUX_EVAL_CHUNK_SIZE: int = 4096

_EMPTY_F64: NDArray[np.float64] = np.empty(0, dtype=np.float64)
_EMPTY_F64.flags.writeable = False
_EMPTY_COMPONENTS: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] = (
    _EMPTY_F64,
    _EMPTY_F64,
    _EMPTY_F64,
)

# Thread-local 1-entry scene/visit caches keyed by weakref to the active Workspace;
# each thread retains at most one scene's positive-component arrays until the next scene or thread exit.
_VISIT_COMP_CACHE = threading.local()


class _DisjointSet:
    """Path-compressed disjoint-set (union-find) structure with deterministic minimum-index roots."""

    def __init__(self, size: int) -> None:
        """Initialize ``size`` singleton sets ``0..size-1``."""
        self.parent: list[int] = list(range(size))

    def add_labels(self, count: int) -> int:
        """Append ``count`` new singleton sets and return the first new label index."""
        start = len(self.parent)
        self.parent.extend(range(start, start + count))
        return start

    def find(self, a: int) -> int:
        """Return the canonical representative root of element ``a``."""
        parent = self.parent
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            nxt = parent[a]
            parent[a] = root
            a = nxt
        return root

    def union(self, a: int, b: int) -> int:
        """Merge sets containing ``a`` and ``b``, returning the smaller canonical root."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb

    def groups(self) -> dict[int, list[int]]:
        """Return a mapping from each canonical root to its sorted member indices."""
        out: dict[int, list[int]] = {}
        for idx in range(len(self.parent)):
            out.setdefault(self.find(idx), []).append(idx)
        return out


def _eval_checked_noise_error(
    noise_model: FluxNoiseModel,
    obstable: ObsTable,
    flux_in: NDArray[np.float64],
    idx_in: NDArray[np.int64],
    *,
    survey_name: str,
    stage_name: str,
    label: str,
) -> NDArray[np.float64]:
    """Evaluate ``noise_model.compute_flux_error`` and check 1D shape, finiteness, and positivity."""
    try:
        err = np.array(
            noise_model.compute_flux_error(flux_in, obs_table=obstable, indices=idx_in),
            dtype=np.float64,
            copy=True,
        )
    except Exception as exc:
        raise CompatibilityError(
            f"{stage_name} failed probing {label} noise_model errors for survey '{survey_name}': {exc}"
        ) from exc
    if err.shape != flux_in.shape:
        raise CompatibilityError(
            f"{stage_name} requires noise_model.compute_flux_error to preserve 1D input shape."
        )
    if not (bool(np.all(np.isfinite(err))) and bool(np.all(err > 0.0))):
        raise CompatibilityError(
            f"{stage_name} requires finite strictly positive {label} errors for survey '{survey_name}'."
        )
    return err


def _probe_noise_model_compatibility(
    noise_model: FluxNoiseModel,
    obstable: ObsTable,
    *,
    survey_name: str,
    stage_name: str,
) -> None:
    """Probe all-visit zero-flux positivity, determinism, batch independence, and monotonicity."""
    n_obs = len(obstable)
    if n_obs == 0:
        return

    check = functools.partial(
        _eval_checked_noise_error,
        noise_model,
        obstable,
        survey_name=survey_name,
        stage_name=stage_name,
    )

    # Verify all visits return finite strictly positive background (zero-flux) errors at build time.
    check(np.zeros(n_obs, dtype=np.float64), np.arange(n_obs, dtype=np.int64), label="zero-flux")

    # Probe determinism, elementwise independence, and physical monotonicity on sample visits.
    sample_obs = sorted({0, n_obs // 2, n_obs - 1})
    n_flux = len(_COMPAT_TEST_FLUXES)
    indices = np.repeat(np.array(sample_obs, dtype=np.int64), n_flux)
    fluxes = np.tile(np.array(_COMPAT_TEST_FLUXES, dtype=np.float64), len(sample_obs))

    err1 = check(fluxes, indices, label="flux")
    err2 = check(fluxes, indices, label="flux")
    if not np.array_equal(err1, err2):
        raise CompatibilityError(
            f"{stage_name} requires a deterministic FluxNoiseModel for survey '{survey_name}' "
            "(two identical calls to compute_flux_error returned different values)."
        )
    err_rev = check(fluxes[::-1], indices[::-1], label="flux")
    err_single = check(
        np.array([_COMPAT_TEST_FLUXES[1]], dtype=np.float64),
        np.array([sample_obs[0]], dtype=np.int64),
        label="flux",
    )
    if not np.array_equal(err_rev, err1[::-1]) or float(err_single[0]) != float(err1[1]):
        raise CompatibilityError(
            f"{stage_name} requires an elementwise, batch-composition-independent FluxNoiseModel "
            f"for survey '{survey_name}'."
        )

    for s_idx in range(len(sample_obs)):
        base = s_idx * n_flux
        e0, e1, e2 = float(err1[base]), float(err1[base + 1]), float(err1[base + 2])
        if not (e0 <= e1 <= e2):
            raise CompatibilityError(
                f"{stage_name} requires non-decreasing sigma_F(F) for survey '{survey_name}' "
                f"(got {e0}, {e1}, {e2} at fluxes {_COMPAT_TEST_FLUXES})."
            )
        snr1 = _COMPAT_TEST_FLUXES[1] / e1
        snr2 = _COMPAT_TEST_FLUXES[2] / e2
        if not (snr1 > 0.0 and snr2 > snr1):
            raise CompatibilityError(
                f"{stage_name} requires strictly increasing F / sigma_F(F) for survey '{survey_name}' "
                f"(got S({int(_COMPAT_TEST_FLUXES[1])})={snr1}, S({int(_COMPAT_TEST_FLUXES[2])})={snr2})."
            )


def _check_tabular_compatibility(survey_info: SurveyInfo, *, stage_name: str) -> None:
    """Validate ObsTable geometry, PSF width, and deterministic monotonic noise model."""
    if not isinstance(survey_info, SurveyInfo):
        raise CompatibilityError(
            f"{stage_name} requires a SurveyInfo instance, got {type(survey_info).__name__}."
        )
    obstable = survey_info.obstable
    survey_name = survey_info.survey_name
    noise_model = survey_info.noise_model
    if noise_model is None:
        raise CompatibilityError(
            f"{stage_name} requires a deterministic survey_info.noise_model for survey '{survey_name}'."
        )

    _validate_obstable_float_col(
        obstable, "pixel_scale", survey_name=survey_name, min_val=0.0, strict_min=True
    )
    _validate_obstable_float_col(obstable, "ra", survey_name=survey_name)
    _validate_obstable_float_col(obstable, "dec", survey_name=survey_name, min_val=-90.0, max_val=90.0)
    _validate_obstable_float_col(obstable, "rotation", survey_name=survey_name, required=False)

    try:
        check_psf_sigma_compatibility(obstable)
    except (TypeError, ValueError) as exc:
        raise CompatibilityError(
            f"Survey '{survey_name}' has invalid or missing PSF width metadata for {stage_name}: {exc}"
        ) from exc

    try:
        noise_model.check_compatibility(obstable, fail_on_incompatible=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise CompatibilityError(
            f"Noise model for survey '{survey_name}' is incompatible with ObsTable for {stage_name}: {exc}"
        ) from exc

    _probe_noise_model_compatibility(noise_model, obstable, survey_name=survey_name, stage_name=stage_name)


class _TabularStageMixin:
    """Shared ``check_compatibility`` mixin for circular-Gaussian tabular stages."""

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Verify that ``survey_info`` has valid PSF metadata and a deterministic noise model.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Unused square cutout width [px] from the ``Stage`` protocol.
        output_path : pathlib.Path, optional
            Unused output directory from the ``Stage`` protocol.
        group_cols : mapping of str to str, optional
            Unused grouping column mapping from the ``Stage`` protocol.
        class_labels : sequence of str, optional
            Unused active class labels from the ``Stage`` protocol.

        Raises
        ------
        CompatibilityError
            If ``survey_info`` lacks valid pointing/pixel-scale/PSF metadata or a
            deterministic, elementwise, strictly positive, monotonic ``FluxNoiseModel``.

        Notes
        -----
        Determinism, elementwise independence, and physical monotonicity are probed on
        representative visits (first, middle, last) and fluxes ``(0, 100, 10_000)`` nJy,
        alongside an all-visit zero-flux positivity check.
        """
        _ = (stamp_size, output_path, group_cols, class_labels)
        _check_tabular_compatibility(survey_info, stage_name=type(self).__name__)


def _require_tabular_visit(
    work: Workspace, *, stage_name: str
) -> tuple[VisitContext, float, Callable[[ArrayLike], NDArray[np.float64]]]:
    """Validate and unpack ``(visit, psf_sigma, sigma_f)`` from an active ``Workspace``."""
    visit = work.visit
    if visit is None:
        raise CompatibilityError(f"{stage_name} requires an active visit context (work.visit is None).")
    if visit.psf_sigma is None or not math.isfinite(visit.psf_sigma) or visit.psf_sigma <= 0.0:
        raise CompatibilityError(f"{stage_name} requires a finite positive work.visit.psf_sigma [arcsec].")
    if visit.sigma_f is None:
        raise CompatibilityError(f"{stage_name} requires work.visit.sigma_f (a deterministic noise_model).")
    if not math.isfinite(visit.pixel_scale) or visit.pixel_scale <= 0.0:
        raise CompatibilityError(f"{stage_name} requires a finite positive work.visit.pixel_scale.")
    if not math.isfinite(visit.rotation):
        raise CompatibilityError(f"{stage_name} requires a finite work.visit.rotation [deg].")
    return visit, float(visit.psf_sigma), visit.sigma_f


def _sigma_f_array(
    sigma_f: Callable[[ArrayLike], NDArray[np.float64]],
    flux_arr: ArrayLike,
) -> NDArray[np.float64]:
    """Invoke ``sigma_f`` with a 1D float64 array and verify finite strictly positive output."""
    arr = np.asarray(flux_arr, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.ravel()
    if flat.size == 0:
        return np.empty(orig_shape, dtype=np.float64)
    err = np.asarray(sigma_f(flat), dtype=np.float64)
    if err.shape != flat.shape:
        raise ValueError(f"sigma_f returned shape {err.shape}, expected {flat.shape}.")
    if not (bool(np.all(np.isfinite(err))) and bool(np.all(err > 0.0))):
        raise ValueError("sigma_f must return finite strictly positive flux errors [nJy].")
    return np.asarray(err.reshape(orig_shape), dtype=np.float64)


def _sigma_f_scalar(sigma_f: Callable[[ArrayLike], NDArray[np.float64]], flux_val: float) -> float:
    """Invoke ``sigma_f`` for one scalar flux using a length-1 1D float64 array."""
    out = _sigma_f_array(sigma_f, np.array([flux_val], dtype=np.float64))
    return float(out[0])


def _canonicalize_components(
    comp_x: ArrayLike,
    comp_y: ArrayLike,
    comp_flux: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Filter positive fluxes, sort canonically by ``(x, y)``, and collapse exact duplicates via ``fsum``."""
    x_arr = coerce_float64_array(comp_x, name="comp_x")
    y_arr = coerce_float64_array(comp_y, name="comp_y")
    f_arr = coerce_float64_array(comp_flux, name="comp_flux")
    if x_arr.ndim != 1 or y_arr.ndim != 1 or f_arr.ndim != 1:
        raise ValueError("Component arrays comp_x, comp_y, and comp_flux must be 1D.")
    if not (x_arr.shape[0] == y_arr.shape[0] == f_arr.shape[0]):
        raise ValueError(
            "Component arrays comp_x, comp_y, and comp_flux must have matching lengths "
            f"({x_arr.shape[0]}, {y_arr.shape[0]}, {f_arr.shape[0]})."
        )
    if x_arr.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    if not (
        bool(np.all(np.isfinite(x_arr)))
        and bool(np.all(np.isfinite(y_arr)))
        and bool(np.all(np.isfinite(f_arr)))
    ):
        raise ValueError("Component coordinates and fluxes must be finite.")
    if bool(np.any(f_arr < 0.0)):
        raise ValueError("Component fluxes must be non-negative.")

    pos = f_arr > 0.0
    if not bool(np.any(pos)):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    xp = np.where(x_arr[pos] == 0.0, 0.0, x_arr[pos])
    yp = np.where(y_arr[pos] == 0.0, 0.0, y_arr[pos])
    fp = f_arr[pos]

    if xp.size == 1:
        return (
            xp.astype(np.float64, copy=True),
            yp.astype(np.float64, copy=True),
            fp.astype(np.float64, copy=True),
        )

    order = np.lexsort((fp, yp, xp))
    xs = xp[order]
    ys = yp[order]
    fs = fp[order]

    same_prev = (xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1])
    if not bool(np.any(same_prev)):
        return xs, ys, fs

    ux_list: list[float] = []
    uy_list: list[float] = []
    uf_list: list[float] = []
    n = xs.size
    start = 0
    while start < n:
        end = start + 1
        while end < n and xs[end] == xs[start] and ys[end] == ys[start]:
            end += 1
        ux_list.append(float(xs[start]))
        uy_list.append(float(ys[start]))
        uf_list.append(math.fsum(fs[start:end].tolist()))
        start = end
    return (
        np.array(ux_list, dtype=np.float64),
        np.array(uy_list, dtype=np.float64),
        np.array(uf_list, dtype=np.float64),
    )


def _group_positive_obs_by_visit(
    obs: pd.DataFrame,
) -> dict[int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
    """Group positive-flux ``(ra, dec, flux)`` arrays by ``obs_idx`` in one pass."""
    if len(obs) == 0:
        return {}
    obs_idx_col = obs["obs_idx"].to_numpy(dtype=np.int64)
    flux_col = obs["flux_perfect"].to_numpy(dtype=np.float64)
    pos_mask = flux_col > 0.0
    if not bool(np.any(pos_mask)):
        return {}

    pos_obs = obs_idx_col[pos_mask]
    pos_ra = obs["ra"].to_numpy(dtype=np.float64)[pos_mask]
    pos_dec = obs["dec"].to_numpy(dtype=np.float64)[pos_mask]
    pos_flux = flux_col[pos_mask]
    if pos_obs.size == 1:
        return {int(pos_obs[0]): (pos_ra, pos_dec, pos_flux)}

    order = np.argsort(pos_obs, kind="mergesort")
    sorted_obs = pos_obs[order]
    sorted_ra = pos_ra[order]
    sorted_dec = pos_dec[order]
    sorted_flux = pos_flux[order]

    uniq_obs, starts = np.unique(sorted_obs, return_index=True)
    ends = np.empty(uniq_obs.size, dtype=np.intp)
    ends[:-1] = starts[1:]
    ends[-1] = sorted_obs.size
    return {
        int(uniq_obs[g]): (
            sorted_ra[starts[g] : ends[g]],
            sorted_dec[starts[g] : ends[g]],
            sorted_flux[starts[g] : ends[g]],
        )
        for g in range(uniq_obs.size)
    }


def _extract_visit_positive_components_uncached(
    obs: pd.DataFrame,
    sampler: Any,
    obs_idx: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Extract read-only canonical tangent-plane components for one visit without caching."""
    if len(obs) == 0:
        return _EMPTY_COMPONENTS
    obs_idx_col = obs["obs_idx"].to_numpy(dtype=np.int64)
    flux_col = obs["flux_perfect"].to_numpy(dtype=np.float64)
    obs_mask = (obs_idx_col == obs_idx) & (flux_col > 0.0)
    if not bool(np.any(obs_mask)):
        return _EMPTY_COMPONENTS
    ra = obs["ra"].to_numpy(dtype=np.float64)[obs_mask]
    dec = obs["dec"].to_numpy(dtype=np.float64)[obs_mask]
    flux = flux_col[obs_mask]
    cx, cy = sampler.sky_to_tangent(ra, dec, obs_idx)
    res = _canonicalize_components(cx, cy, flux)
    if res[0].size == 0:
        return _EMPTY_COMPONENTS
    for arr in res:
        arr.flags.writeable = False
    return res


def _extract_visit_positive_components(
    work: Workspace,
    *,
    obs_idx: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Extract read-only canonical tangent-plane ``(x, y, flux)`` for positive-flux components."""
    comp_table = work["components"]
    obs = comp_table.observations
    obs_len = len(obs)
    sampler = work.sampler
    obs_key = int(obs_idx)

    visit_entry = getattr(_VISIT_COMP_CACHE, "visit_entry", None)
    if visit_entry is not None:
        v_work_ref, v_comp_ref, v_obs_ref, v_obs_len, v_sampler_ref, v_obs_idx, v_res = visit_entry
        if (
            v_obs_idx == obs_key
            and v_obs_len == obs_len
            and v_work_ref() is work
            and v_comp_ref() is comp_table
            and v_obs_ref() is obs
            and v_sampler_ref() is sampler
        ):
            return v_res

    scene_entry = getattr(_VISIT_COMP_CACHE, "scene_entry", None)
    if (
        scene_entry is not None
        and scene_entry[3] == obs_len
        and scene_entry[0]() is work
        and scene_entry[1]() is comp_table
        and scene_entry[2]() is obs
    ):
        work_ref, comp_ref, obs_ref, _, by_obs = scene_entry
        try:
            sampler_ref = weakref.ref(sampler)
        except TypeError:
            return _extract_visit_positive_components_uncached(obs, sampler, obs_key)
    else:
        try:
            work_ref = weakref.ref(work)
            comp_ref = weakref.ref(comp_table)
            obs_ref = weakref.ref(obs)
            sampler_ref = weakref.ref(sampler)
        except TypeError:
            return _extract_visit_positive_components_uncached(obs, sampler, obs_key)
        by_obs = _group_positive_obs_by_visit(obs)
        _VISIT_COMP_CACHE.scene_entry = (work_ref, comp_ref, obs_ref, obs_len, by_obs)

    visit_obs = by_obs.get(obs_key)
    if visit_obs is None:
        res = _EMPTY_COMPONENTS
    else:
        ra, dec, flux = visit_obs
        cx, cy = sampler.sky_to_tangent(ra, dec, obs_key)
        res = _canonicalize_components(cx, cy, flux)
        if res[0].size == 0:
            res = _EMPTY_COMPONENTS
        else:
            for arr in res:
                arr.flags.writeable = False

    _VISIT_COMP_CACHE.visit_entry = (work_ref, comp_ref, obs_ref, obs_len, sampler_ref, obs_key, res)
    return res


def _eval_flux_map_scalar(
    x: float,
    y: float,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
) -> float:
    """Evaluate scalar noise-free circular-Gaussian PSF flux ``F_0(x, y)``."""
    if comp_flux.size == 0:
        return 0.0
    inv_4s2 = 1.0 / (4.0 * sigma * sigma)
    dx = x - comp_x
    dy = y - comp_y
    return float((comp_flux * np.exp(-(dx * dx + dy * dy) * inv_4s2)).sum())


def _eval_flux_map(
    x: ArrayLike,
    y: ArrayLike,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
) -> NDArray[np.float64]:
    """Evaluate noise-free circular-Gaussian PSF flux map ``F_0(x, y)`` using per-query sums."""
    x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    out_shape = x_arr.shape
    if x_arr.size == 0 or comp_flux.size == 0:
        return np.zeros(out_shape, dtype=np.float64)

    inv_4s2 = 1.0 / (4.0 * sigma * sigma)
    xf = x_arr.ravel()
    yf = y_arr.ravel()
    n_pts = xf.size
    out = np.empty(n_pts, dtype=np.float64)
    chunk = max(1, min(_FLUX_EVAL_CHUNK_SIZE, max(1, (256 * 1024) // max(1, comp_flux.size))))
    for start in range(0, n_pts, chunk):
        stop = min(start + chunk, n_pts)
        dx = xf[start:stop, None] - comp_x[None, :]
        dy = yf[start:stop, None] - comp_y[None, :]
        w = comp_flux[None, :] * np.exp(-(dx * dx + dy * dy) * inv_4s2)
        out[start:stop] = np.sum(w, axis=-1)
    return np.asarray(out.reshape(out_shape), dtype=np.float64)


def _eval_flux_map_derivatives_scalar(
    x: float,
    y: float,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
) -> tuple[float, float, float, float, float, float]:
    """Evaluate scalar ``(F_0, gx, gy, hxx, hyy, hxy)`` of the Gaussian PSF flux surface."""
    if comp_flux.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    s2 = 2.0 * sigma * sigma
    inv_s2 = 1.0 / s2
    inv_2s2 = 0.5 * inv_s2
    dx = x - comp_x
    dy = y - comp_y
    w = comp_flux * np.exp(-(dx * dx + dy * dy) * inv_2s2)
    f0 = float(w.sum())
    wdx = w * dx
    wdy = w * dy
    gx = -float(wdx.sum()) * inv_s2
    gy = -float(wdy.sum()) * inv_s2
    hxx = float((w * (dx * dx * inv_s2 - 1.0)).sum()) * inv_s2
    hyy = float((w * (dy * dy * inv_s2 - 1.0)).sum()) * inv_s2
    hxy = float((wdx * dy).sum()) * (inv_s2 * inv_s2)
    return f0, gx, gy, hxx, hyy, hxy


def _eval_flux_map_derivatives(
    x: ArrayLike,
    y: ArrayLike,
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate shape-preserving ``(F_0, gx, gy, hxx, hyy, hxy)`` arrays on the tangent plane."""
    x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    out_shape = x_arr.shape
    if x_arr.size == 0 or comp_flux.size == 0:
        z = np.zeros(out_shape, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy()

    s2 = 2.0 * sigma * sigma
    inv_s2 = 1.0 / s2
    inv_2s2 = 0.5 * inv_s2
    inv_s2_sq = inv_s2 * inv_s2

    xf = x_arr.ravel()
    yf = y_arr.ravel()
    n_pts = xf.size
    f0 = np.empty(n_pts, dtype=np.float64)
    gx = np.empty(n_pts, dtype=np.float64)
    gy = np.empty(n_pts, dtype=np.float64)
    hxx = np.empty(n_pts, dtype=np.float64)
    hyy = np.empty(n_pts, dtype=np.float64)
    hxy = np.empty(n_pts, dtype=np.float64)

    chunk = max(1, min(_FLUX_EVAL_CHUNK_SIZE, max(1, (128 * 1024) // max(1, comp_flux.size))))
    for start in range(0, n_pts, chunk):
        stop = min(start + chunk, n_pts)
        dx = xf[start:stop, None] - comp_x[None, :]
        dy = yf[start:stop, None] - comp_y[None, :]
        w = comp_flux[None, :] * np.exp(-(dx * dx + dy * dy) * inv_2s2)
        wdx = w * dx
        wdy = w * dy
        f0[start:stop] = np.sum(w, axis=-1)
        gx[start:stop] = -np.sum(wdx, axis=-1) * inv_s2
        gy[start:stop] = -np.sum(wdy, axis=-1) * inv_s2
        hxx[start:stop] = np.sum(w * (dx * dx * inv_s2 - 1.0), axis=-1) * inv_s2
        hyy[start:stop] = np.sum(w * (dy * dy * inv_s2 - 1.0), axis=-1) * inv_s2
        hxy[start:stop] = np.sum(wdx * dy, axis=-1) * inv_s2_sq

    return (
        np.asarray(f0.reshape(out_shape), dtype=np.float64),
        np.asarray(gx.reshape(out_shape), dtype=np.float64),
        np.asarray(gy.reshape(out_shape), dtype=np.float64),
        np.asarray(hxx.reshape(out_shape), dtype=np.float64),
        np.asarray(hyy.reshape(out_shape), dtype=np.float64),
        np.asarray(hxy.reshape(out_shape), dtype=np.float64),
    )


def _sym2x2_eigh(a: float, b: float, d: float) -> tuple[float, float, float, float, float, float]:
    """Compute eigenvalues ``lam1 <= lam2`` and orthonormal eigenvectors of ``[[a, b], [b, d]]``."""
    m = 0.5 * (a + d)
    p = 0.5 * (a - d)
    r = math.hypot(p, b)
    lam1 = m - r
    lam2 = m + r
    if r == 0.0:
        return lam1, lam2, 1.0, 0.0, 0.0, 1.0
    if p >= 0.0:
        vx = p + r
        vy = b
        norm = math.hypot(vx, vy)
        v2x = vx / norm
        v2y = vy / norm
        v1x = -v2y
        v1y = v2x
    else:
        vx = p - r
        vy = b
        norm = math.hypot(vx, vy)
        v1x = vx / norm
        v1y = vy / norm
        v2x = -v1y
        v2y = v1x
    return lam1, lam2, v1x, v1y, v2x, v2y


def _build_empty_tabular_detections_frame() -> pd.DataFrame:
    """Build the empty ``detections`` template DataFrame including ``_draw_cell_*`` columns."""
    df = empty_detections_frame()
    df["_draw_cell_i"] = pd.Series([], dtype=np.int64)
    df["_draw_cell_j"] = pd.Series([], dtype=np.int64)
    df["_draw_slot"] = pd.Series([], dtype=np.int64)
    return df


_EMPTY_TABULAR_DET_FRAME: pd.DataFrame = _build_empty_tabular_detections_frame()


def _empty_tabular_detections_frame() -> pd.DataFrame:
    """Return an empty ``detections`` DataFrame including tabular ``_draw_cell_*`` key columns."""
    return _EMPTY_TABULAR_DET_FRAME.copy(deep=True)


def _require_tabular_batch(
    batch: BatchWorkspace,
    *,
    stage_name: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate survey ``noise_model`` and chunk visit metadata for a batched tabular stage."""
    ctx = batch.context
    if ctx.survey_info.noise_model is None:
        raise CompatibilityError(f"{stage_name} requires a deterministic survey_info.noise_model.")
    ps, rot, psf = ctx.visit_metadata(ctx._obs_idx_col)
    if psf is None:
        raise CompatibilityError(f"{stage_name} requires a finite positive psf_sigma [arcsec].")
    return ps, rot, psf


def _project_positive_components_batch(
    comp_ra: NDArray[np.float64],
    comp_dec: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    obs_idx: NDArray[np.int64],
    sampler: KeyedSampler,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project positive-flux component coordinates to tangent plane, leaving zero-flux rows at origin."""
    n = comp_flux.shape[0]
    comp_x = np.zeros(n, dtype=np.float64)
    comp_y = np.zeros(n, dtype=np.float64)
    pos = comp_flux > 0.0
    if bool(np.any(pos)):
        comp_x[pos], comp_y[pos] = sampler.sky_to_tangent(comp_ra[pos], comp_dec[pos], obs_idx[pos])
    return comp_x, comp_y


def _eval_k1_flux_batch(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate elementwise ``K = 1`` noise-free Gaussian PSF flux ``F_0(x, y)``."""
    inv_4s2 = 1.0 / (4.0 * sigma * sigma)
    dx = x - comp_x
    dy = y - comp_y
    pos = comp_flux > 0.0
    vals = np.where(pos, comp_flux * np.exp(-(dx * dx + dy * dy) * inv_4s2), 0.0)
    return np.asarray(vals, dtype=np.float64)


def _eval_k1_flux_derivatives_batch(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    comp_x: NDArray[np.float64],
    comp_y: NDArray[np.float64],
    comp_flux: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate elementwise ``K = 1`` ``(F_0, gx, gy, hxx, hyy, hxy)`` matching the scalar kernel."""
    inv_s2 = 1.0 / (2.0 * sigma * sigma)
    inv_2s2 = 0.5 * inv_s2
    dx = x - comp_x
    dy = y - comp_y
    pos = comp_flux > 0.0
    w = np.where(pos, comp_flux * np.exp(-(dx * dx + dy * dy) * inv_2s2), 0.0)
    wdx = w * dx
    wdy = w * dy
    gx = np.where(pos, -wdx * inv_s2, 0.0)
    gy = np.where(pos, -wdy * inv_s2, 0.0)
    hxx = np.where(pos, (w * (dx * dx * inv_s2 - 1.0)) * inv_s2, 0.0)
    hyy = np.where(pos, (w * (dy * dy * inv_s2 - 1.0)) * inv_s2, 0.0)
    hxy = np.where(pos, (wdx * dy) * (inv_s2 * inv_s2), 0.0)
    return (
        np.asarray(w, dtype=np.float64),
        np.asarray(gx, dtype=np.float64),
        np.asarray(gy, dtype=np.float64),
        np.asarray(hxx, dtype=np.float64),
        np.asarray(hyy, dtype=np.float64),
        np.asarray(hxy, dtype=np.float64),
    )


def _sym2x2_eigh_batch(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    d: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute elementwise eigenvalues ``lam1 <= lam2`` and eigenvectors of ``[[a, b], [b, d]]``."""
    m = 0.5 * (a + d)
    p = 0.5 * (a - d)
    r = np.hypot(p, b)
    lam1 = m - r
    lam2 = m + r
    is_zero = r == 0.0
    pos_p = p >= 0.0

    vx_pos = p + r
    norm_pos = np.where(is_zero | ~pos_p, 1.0, np.hypot(vx_pos, b))
    v2x_p = vx_pos / norm_pos
    v2y_p = b / norm_pos

    vx_neg = p - r
    norm_neg = np.where(is_zero | pos_p, 1.0, np.hypot(vx_neg, b))
    v1x_n = vx_neg / norm_neg
    v1y_n = b / norm_neg

    v1x = np.where(is_zero, 1.0, np.where(pos_p, -v2y_p, v1x_n))
    v1y = np.where(is_zero, 0.0, np.where(pos_p, v2x_p, v1y_n))
    v2x = np.where(is_zero, 0.0, np.where(pos_p, v2x_p, -v1y_n))
    v2y = np.where(is_zero, 1.0, np.where(pos_p, v2y_p, v1x_n))
    return lam1, lam2, v1x, v1y, v2x, v2y
