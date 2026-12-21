"""Survey-neutral batched execution context, guarded workspace, and compact visit metadata cache."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    _not_in_sorted_int64,
    coerce_float64_array,
    coerce_int64_array,
    require_float,
    require_int,
    require_nonempty_str,
    series_to_int64,
)
from .components import ComponentTable
from .exceptions import CompatibilityError, WorkspaceAccessError
from .sampler import KeyedSampler, _compute_psf_sigma_validated, _probe_and_update_compact_cache
from .workspace import FRAMEWORK_READONLY_PRODUCTS, STANDARD_PRODUCTS, ProductLifetime

__all__ = [
    "DEFAULT_BATCH_MAX_OBS",
    "BatchContext",
    "BatchWorkspace",
]

DEFAULT_BATCH_MAX_OBS: int = 65_536
"""Default target max observation rows (and scenes) per batched chunk in ``PipelineEmulator.run_scenes``."""

_UNSET: Any = object()


def _method_owner(cls: type[Any], method_name: str) -> type[Any] | None:
    """Return the most-derived class in ``cls.__mro__`` defining ``method_name`` in ``__dict__``."""
    for base in cls.__mro__:
        if method_name in base.__dict__:
            return base
    return None


def _validate_diff_noise_factor(
    diff_noise_factor: float | Mapping[str, float],
) -> float | dict[str, float]:
    """Validate scalar or per-band difference-image noise multiplier ``kappa_b``."""
    if isinstance(diff_noise_factor, Mapping):
        if not diff_noise_factor:
            raise ValueError("diff_noise_factor mapping must be non-empty.")
        return {
            require_nonempty_str(band, name="diff_noise_factor band key"): require_float(
                val, name=f"diff_noise_factor[{band!r}]", min_val=0.0, strict_min=True
            )
            for band, val in diff_noise_factor.items()
        }
    return require_float(diff_noise_factor, name="diff_noise_factor", min_val=0.0, strict_min=True)


def _lookup_band_kappa(
    diff_noise_factor: Mapping[str, float],
    band: str,
    *,
    survey_name: str = "",
) -> float:
    """Look up per-band ``kappa_b`` in O(1) or raise a consistent ``CompatibilityError``."""
    val = diff_noise_factor.get(band)
    if val is None:
        survey_desc = f" for survey '{survey_name}'" if survey_name else ""
        raise CompatibilityError(
            f"PipelineEmulator.diff_noise_factor{survey_desc} is missing entry for filter {band!r}."
        )
    return float(val)


def _kappa_for_bands(
    diff_noise_factor: float | Mapping[str, float],
    filters: Sequence[str] | NDArray[Any] | pd.Series,
    *,
    survey_name: str = "",
    expected_len: int | None = None,
) -> float | NDArray[np.float64]:
    """Resolve scalar or per-row difference-image noise factor ``kappa_b`` for ``filters``."""
    if not isinstance(diff_noise_factor, Mapping):
        return float(diff_noise_factor)
    if isinstance(filters, str | bytes | bytearray):
        raise TypeError("filters must be a 1D sequence, ndarray, or Series of band names, not str/bytes.")
    arr = np.asarray(filters, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"filters must be 1D, got shape {arr.shape}.")
    n = arr.shape[0]
    if expected_len is not None and n != expected_len:
        raise ValueError(f"filters length ({n}) must match obs_idx length ({expected_len}).")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    codes_raw, uniques = pd.factorize(arr, sort=False)
    codes = np.asarray(codes_raw, dtype=np.intp)
    if int(np.min(codes)) < 0:
        survey_desc = f" for survey '{survey_name}'" if survey_name else ""
        raise CompatibilityError(f"Missing filter value while resolving diff_noise_factor{survey_desc}.")
    lut = np.empty(len(uniques), dtype=np.float64)
    for i, raw_band in enumerate(uniques.tolist()):
        lut[i] = _lookup_band_kappa(diff_noise_factor, str(raw_band), survey_name=survey_name)
    return np.asarray(lut[codes], dtype=np.float64)


def _eval_validated_flux_error(
    survey_info: SurveyInfo,
    flux_arr: NDArray[np.float64],
    obs_arr: NDArray[np.int64],
    *,
    kappa: float | NDArray[np.float64] = 1.0,
    context: str,
) -> NDArray[np.float64]:
    """Evaluate ``noise_model.compute_flux_error``, apply ``kappa``, and validate positivity."""
    noise_model = survey_info.noise_model
    sname = survey_info.survey_name
    if noise_model is None:
        raise CompatibilityError(f"Survey '{sname}' has noise_model=None; cannot compute {context}.")
    raw = np.asarray(
        noise_model.compute_flux_error(flux_arr, obs_table=survey_info.obstable, indices=obs_arr),
        dtype=np.float64,
    )
    if raw.shape != obs_arr.shape:
        raise CompatibilityError(
            f"Survey '{sname}' noise_model.compute_flux_error returned shape {raw.shape}, "
            f"expected {obs_arr.shape}."
        )
    out = raw if isinstance(kappa, float) and kappa == 1.0 else np.asarray(kappa * raw, dtype=np.float64)
    if not (bool(np.all(np.isfinite(out))) and bool(np.all(out > 0.0))):
        raise CompatibilityError(
            f"Survey '{sname}' {context} must return finite strictly positive flux errors [nJy]."
        )
    return out


class _VisitMetaCache:
    """Per-region compact sorted queried-visit cache for pixel scale, rotation, and unscaled sigma_0."""

    def __init__(self, survey_info: SurveyInfo, sampler: KeyedSampler) -> None:
        self._survey_info: SurveyInfo = survey_info
        self._sampler: KeyedSampler = sampler
        self._obs_idx: NDArray[np.int64] | None = None
        self._pixel_scale: NDArray[np.float64] | None = None
        self._rotation: NDArray[np.float64] | None = None
        self._sigma_0_obs_idx: NDArray[np.int64] | None = None
        self._sigma_0_raw: NDArray[np.float64] | None = None

    def _fetch_pixel_scale_and_rotation(
        self, idx: NDArray[np.int64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Read and validate finite positive ``pixel_scale`` and finite ``rotation`` for ``idx``."""
        obstable = self._survey_info.obstable
        sname = self._survey_info.survey_name
        if "pixel_scale" not in obstable:
            raise CompatibilityError(f"Survey '{sname}' ObsTable is missing required column 'pixel_scale'.")
        ps = coerce_float64_array(
            obstable.get_value_per_row("pixel_scale", indices=idx),
            name="pixel_scale",
            exc_type=CompatibilityError,
        )
        if not (bool(np.all(np.isfinite(ps))) and bool(np.all(ps > 0.0))):
            raise CompatibilityError(
                f"Survey '{sname}' ObsTable 'pixel_scale' values must be finite and strictly positive."
            )
        if "rotation" in obstable:
            rot = coerce_float64_array(
                obstable.get_value_per_row("rotation", indices=idx, default=0.0),
                name="rotation",
                exc_type=CompatibilityError,
            )
            if not bool(np.all(np.isfinite(rot))):
                raise CompatibilityError(f"Survey '{sname}' ObsTable 'rotation' values must be finite.")
        else:
            rot = np.zeros(idx.size, dtype=np.float64)
        return ps, rot

    def _fetch_sigma_0_raw(self, idx: NDArray[np.int64]) -> tuple[NDArray[np.float64]]:
        """Compute and validate unscaled zero-flux background errors for ``idx``."""
        return (
            _eval_validated_flux_error(
                self._survey_info,
                np.zeros(idx.size, dtype=np.float64),
                idx,
                context="sigma_0",
            ),
        )

    def visit_metadata(
        self, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Return ``(pixel_scale, rotation, psf_sigma)`` arrays aligned with 1D ``obs_idx``."""
        idx = coerce_int64_array(obs_idx, name="obs_idx", ndim=1)
        obstable = self._survey_info.obstable
        has_psf = "psf_footprint" in obstable or "seeing" in obstable
        if idx.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), (empty.copy() if has_psf else None)
        n_obs = len(obstable)
        if int(np.min(idx)) < 0 or int(np.max(idx)) >= n_obs:
            raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")

        new_idx, new_vals, pos = _probe_and_update_compact_cache(
            idx, self._obs_idx, (self._pixel_scale, self._rotation), self._fetch_pixel_scale_and_rotation
        )
        self._obs_idx = new_idx
        self._pixel_scale, self._rotation = new_vals[0], new_vals[1]
        ps_out = self._pixel_scale[pos]
        rot_out = self._rotation[pos]

        psf_out: NDArray[np.float64] | None
        if not has_psf:
            psf_out = None
        else:
            try:
                psf_out = (
                    self._sampler._lookup_visit_sigma(idx)
                    if self._sampler._obstable is not None
                    else _compute_psf_sigma_validated(obstable, idx)
                )
            except ValueError as exc:
                raise CompatibilityError(
                    f"Survey '{self._survey_info.survey_name}' has invalid PSF width metadata: {exc}"
                ) from exc
        return ps_out, rot_out, psf_out

    def sigma_0_raw(self, obs_arr: NDArray[np.int64]) -> NDArray[np.float64]:
        """Return cached unscaled zero-flux background errors [nJy] for validated non-empty ``obs_arr``."""
        new_idx, new_vals, pos = _probe_and_update_compact_cache(
            obs_arr, self._sigma_0_obs_idx, (self._sigma_0_raw,), self._fetch_sigma_0_raw
        )
        self._sigma_0_obs_idx = new_idx
        self._sigma_0_raw = new_vals[0]
        return self._sigma_0_raw[pos]


def _sorted_unique_index(
    keys: NDArray[np.int64],
    *,
    dup_msg: str,
) -> tuple[NDArray[np.int64], NDArray[np.int64] | None]:
    """Validate unique 1D ``int64`` ``keys`` and return ``(sorted_keys, order | None)``."""
    if keys.size <= 1 or bool(np.all(keys[1:] > keys[:-1])):
        return keys, None
    order = np.argsort(keys, kind="mergesort").astype(np.int64, copy=False)
    sorted_keys = keys[order]
    if bool(np.any(sorted_keys[1:] == sorted_keys[:-1])):
        raise ValueError(dup_msg)
    return sorted_keys, order


def _validate_csr_inputs(
    components: ComponentTable,
    scene_ids: ArrayLike,
    obs_scene_ids: ArrayLike,
    scene_obs_offsets: ArrayLike,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Validate and copy chunk ``scene_ids``, ``obs_scene_ids``, CSR offsets, and per-obs slots."""
    sids = np.array(coerce_int64_array(scene_ids, name="scene_ids", ndim=1), dtype=np.int64, copy=True)
    obs_sids = np.array(
        coerce_int64_array(obs_scene_ids, name="obs_scene_ids", ndim=1), dtype=np.int64, copy=True
    )
    offsets = np.array(
        coerce_int64_array(scene_obs_offsets, name="scene_obs_offsets", ndim=1), dtype=np.int64, copy=True
    )
    n_scenes, n_obs = int(sids.shape[0]), int(obs_sids.shape[0])
    if len(components.components) != n_scenes:
        raise ValueError(
            f"len(scene_ids) ({n_scenes}) must match len(components.components) "
            f"({len(components.components)})."
        )
    if len(components.observations) != n_obs:
        raise ValueError(
            f"len(obs_scene_ids) ({n_obs}) must match len(components.observations) "
            f"({len(components.observations)})."
        )
    if offsets.shape[0] != n_scenes + 1:
        raise ValueError(
            f"len(scene_obs_offsets) ({offsets.shape[0]}) must equal len(scene_ids) + 1 ({n_scenes + 1})."
        )
    if int(offsets[0]) != 0 or int(offsets[-1]) != n_obs or bool(np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("scene_obs_offsets must be non-decreasing starting at 0 and ending at n_obs.")
    obs_slots = np.repeat(np.arange(n_scenes, dtype=np.int64), np.diff(offsets))
    if n_obs > 0 and not np.array_equal(obs_sids, sids[obs_slots]):
        raise ValueError("obs_scene_ids does not match scene_ids and scene_obs_offsets.")
    sids.flags.writeable = False
    obs_sids.flags.writeable = False
    offsets.flags.writeable = False
    return sids, obs_sids, offsets, obs_slots


class BatchContext:
    """Read-only batch execution context for one chunk of one-component scenes.

    Provides vectorized visit metadata and noise-model error evaluation backed by a
    compact per-region queried-visit cache, plus O(log N) scene and observation
    indexing that preserves exact chronological ordering even when ``scene_ids`` are
    shuffled or ``obs_idx`` is non-monotonic in MJD. Raw ``components`` are intentionally
    kept private so stages read component sky coordinates and fluxes exclusively through
    guarded :class:`BatchWorkspace` accessors.

    Parameters
    ----------
    components : ComponentTable
        Chunk ``ComponentTable`` with one component per scene in ``scene_ids`` order and
        contiguous per-scene chronological ``observations`` spans.
    scene_ids : 1D array-like of int
        Unique survey-level scene identifiers matching ``components.components`` 1-to-1.
    obs_scene_ids : 1D array-like of int
        Per-observation scene identifier aligned with ``components.observations``.
    scene_obs_offsets : 1D array-like of int
        CSR offsets of length ``len(scene_ids) + 1`` delineating each scene's contiguous
        observation slice ``[offsets[s], offsets[s + 1])``.
    survey_info : SurveyInfo
        Active survey metadata, observation table, passbands, and noise model.
    sampler : KeyedSampler
        Stateless survey keyed sampler (must never be keyed by ``scene_id``).
    stamp_size : int
        Square cutout width in pixels [px] (strictly positive).
    region : tuple of (int, int)
        Diagnostic ``(healpix_order, healpix_pixel)`` identifier for the active region.
    diff_noise_factor : float or mapping of str to float, default 1.0
        Difference-image tabular noise multiplier ``kappa_b`` [dimensionless] applied to
        ``sigma_f`` and ``sigma_0``.
    stage_dir : pathlib.Path, optional
        Auxiliary per-survey directory for stage-owned region files, or ``None``.
    visit_meta_cache : _VisitMetaCache, optional
        Optional shared per-region compact visit-metadata cache reused across chunks.

    Raises
    ------
    ValueError
        If ``scene_ids`` contains duplicates, lengths or CSR offsets are inconsistent,
        or observations contain duplicate ``(scene_id, obs_idx)`` pairs.
    """

    def __init__(
        self,
        *,
        components: ComponentTable,
        scene_ids: ArrayLike,
        obs_scene_ids: ArrayLike,
        scene_obs_offsets: ArrayLike,
        survey_info: SurveyInfo,
        sampler: KeyedSampler,
        stamp_size: int,
        region: tuple[int, int],
        diff_noise_factor: float | Mapping[str, float] = 1.0,
        stage_dir: Path | None = None,
        visit_meta_cache: _VisitMetaCache | None = None,
    ) -> None:
        sids, obs_sids, offsets, obs_slots = _validate_csr_inputs(
            components, scene_ids, obs_scene_ids, scene_obs_offsets
        )
        sorted_sids, sorted_to_slot = _sorted_unique_index(
            sids, dup_msg="BatchContext scene_ids must be unique."
        )
        n_obs = int(obs_sids.shape[0])

        obs_df = components.observations
        obs_idx_col = series_to_int64(obs_df["obs_idx"], name="observations.obs_idx")
        obs_mjd_col = coerce_float64_array(obs_df["mjd"], name="observations.mjd")
        obs_filter_col = obs_df["filter"].astype(str).to_numpy(dtype=object)
        obs_flux_col = coerce_float64_array(obs_df["flux_perfect"], name="observations.flux_perfect")
        comp_ra = coerce_float64_array(components.components["ra"], name="components.ra")
        comp_dec = coerce_float64_array(components.components["dec"], name="components.dec")

        n_table_obs = len(survey_info.obstable)
        if n_obs > 0:
            min_oi, max_oi = int(obs_idx_col.min()), int(obs_idx_col.max())
            if min_oi < 0 or max_oi >= n_table_obs:
                raise ValueError(
                    f"Scene observation obs_idx values must lie in [0, {n_table_obs}), "
                    f"got range [{min_oi}, {max_oi}]."
                )
            if not bool(np.all(np.isfinite(obs_mjd_col))):
                bad_i = int(np.flatnonzero(~np.isfinite(obs_mjd_col))[0])
                raise ValueError(
                    f"Scene observation mjd must be finite for obs_idx={int(obs_idx_col[bad_i])}, "
                    f"got {float(obs_mjd_col[bad_i])}."
                )
        obs_stride = max(1, n_table_obs)
        sorted_packed, key_to_obs_pos = _sorted_unique_index(
            obs_slots * obs_stride + obs_idx_col,
            dup_msg="BatchContext observations contain duplicate (scene_id, obs_idx) entries.",
        )

        validated_kappa = _validate_diff_noise_factor(diff_noise_factor)
        obs_kappa_col: NDArray[np.float64] | None = None
        if isinstance(validated_kappa, dict) and survey_info.noise_model is not None:
            obs_kappa_col = np.asarray(
                _kappa_for_bands(validated_kappa, obs_filter_col, survey_name=survey_info.survey_name),
                dtype=np.float64,
            )

        self._components: ComponentTable = components
        self._scene_ids: NDArray[np.int64] = sids
        self._obs_scene_ids: NDArray[np.int64] = obs_sids
        self._obs_scene_slots: NDArray[np.int64] = obs_slots
        self._scene_obs_offsets: NDArray[np.int64] = offsets
        self._sorted_scene_ids: NDArray[np.int64] = sorted_sids
        self._sorted_to_slot: NDArray[np.int64] | None = sorted_to_slot
        self._obs_stride: int = obs_stride
        self._sorted_packed: NDArray[np.int64] = sorted_packed
        self._key_to_obs_pos: NDArray[np.int64] | None = key_to_obs_pos
        self._obs_idx_col: NDArray[np.int64] = obs_idx_col
        self._obs_mjd_col: NDArray[np.float64] = obs_mjd_col
        scene_is_chronological = np.ones(sids.shape[0], dtype=np.bool_)
        if n_obs > 1:
            bad_trans = (obs_slots[1:] == obs_slots[:-1]) & ~(
                (obs_mjd_col[1:] > obs_mjd_col[:-1])
                | ((obs_mjd_col[1:] == obs_mjd_col[:-1]) & (obs_idx_col[1:] > obs_idx_col[:-1]))
            )
            if bool(np.any(bad_trans)):
                scene_is_chronological[obs_slots[1:][bad_trans]] = False
        scene_is_chronological.flags.writeable = False
        self._scene_is_chronological: NDArray[np.bool_] = scene_is_chronological
        self._obs_is_chronological: bool = bool(scene_is_chronological.all())
        self._obs_filter_col: NDArray[Any] = obs_filter_col
        self._obs_flux_col: NDArray[np.float64] = obs_flux_col
        self._obs_kappa_col: NDArray[np.float64] | None = obs_kappa_col
        self._comp_ra: NDArray[np.float64] = comp_ra
        self._comp_dec: NDArray[np.float64] = comp_dec
        self._survey_info: SurveyInfo = survey_info
        self._sampler: KeyedSampler = sampler
        self._stamp_size: int = require_int(stamp_size, name="stamp_size", min_val=1, exc_type=ValueError)
        self._region: tuple[int, int] = (
            require_int(region[0], name="region[0]"),
            require_int(region[1], name="region[1]"),
        )
        self._diff_noise_factor: float | dict[str, float] = validated_kappa
        self._stage_dir: Path | None = stage_dir
        self._visit_meta_cache: _VisitMetaCache = (
            visit_meta_cache if visit_meta_cache is not None else _VisitMetaCache(survey_info, sampler)
        )

    @property
    def scene_ids(self) -> NDArray[np.int64]:
        """Return read-only 1D ``int64`` scene IDs in chunk order."""
        return self._scene_ids

    @property
    def obs_scene_ids(self) -> NDArray[np.int64]:
        """Return read-only 1D ``int64`` scene IDs aligned with chunk observations."""
        return self._obs_scene_ids

    @property
    def scene_obs_offsets(self) -> NDArray[np.int64]:
        """Return read-only 1D ``int64`` CSR observation offsets of length ``n_scenes + 1``."""
        return self._scene_obs_offsets

    @property
    def survey_info(self) -> SurveyInfo:
        """Return the active survey's ``SurveyInfo``."""
        return self._survey_info

    @property
    def sampler(self) -> KeyedSampler:
        """Return the survey's stateless :class:`~emulynx.sampler.KeyedSampler`."""
        return self._sampler

    @property
    def stamp_size(self) -> int:
        """Return the emulator's square cutout width in pixels [px]."""
        return self._stamp_size

    @property
    def region(self) -> tuple[int, int]:
        """Return the diagnostic ``(healpix_order, healpix_pixel)`` region identifier."""
        return self._region

    @property
    def stage_dir(self) -> Path | None:
        """Return the survey-scoped auxiliary directory for stage files, or ``None``."""
        return self._stage_dir

    @property
    def n_scenes(self) -> int:
        """Return the number of one-component scenes in this chunk."""
        return int(self._scene_ids.shape[0])

    @property
    def n_obs(self) -> int:
        """Return the total number of component observation rows in this chunk."""
        return int(self._obs_scene_ids.shape[0])

    def _scene_slots(self, scene_id: ArrayLike) -> NDArray[np.int64]:
        """Map 1D ``scene_id`` values to 0-based chunk slot indices, rejecting unknown IDs."""
        sids = coerce_int64_array(scene_id, name="scene_id", ndim=1)
        if sids.size == 0:
            return np.empty(0, dtype=np.int64)
        if self._sorted_scene_ids.size == 0:
            raise ValueError(f"Unknown scene_id values: {np.unique(sids).tolist()}.")
        pos = np.searchsorted(self._sorted_scene_ids, sids)
        safe_pos = np.minimum(pos, self._sorted_scene_ids.size - 1)
        missing = (pos >= self._sorted_scene_ids.size) | (self._sorted_scene_ids[safe_pos] != sids)
        if bool(np.any(missing)):
            raise ValueError(f"Unknown scene_id values: {np.unique(sids[missing]).tolist()}.")
        if self._sorted_to_slot is None:
            return np.asarray(pos, dtype=np.int64)
        return np.asarray(self._sorted_to_slot[pos], dtype=np.int64)

    def _obs_positions_for_slots(
        self, slots: NDArray[np.int64], obs_arr: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Map pre-resolved ``(scene_slot, obs_idx)`` pairs to chronological observation positions."""
        n = slots.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if self._sorted_packed.size == 0:
            return np.full(n, -1, dtype=np.int64)
        in_range = (obs_arr >= 0) & (obs_arr < self._obs_stride)
        q_packed = np.where(in_range, slots * self._obs_stride + obs_arr, -1)
        pos = np.searchsorted(self._sorted_packed, q_packed)
        safe_pos = np.minimum(pos, self._sorted_packed.size - 1)
        matched = in_range & (pos < self._sorted_packed.size) & (self._sorted_packed[safe_pos] == q_packed)
        if self._key_to_obs_pos is None:
            return np.asarray(np.where(matched, safe_pos, -1), dtype=np.int64)
        return np.asarray(np.where(matched, self._key_to_obs_pos[safe_pos], -1), dtype=np.int64)

    def _resolve_row_slots_and_obs(
        self, scene_id: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Validate aligned ``(scene_id, obs_idx)`` arrays and return ``(scene_slots, obs_arr)``."""
        slots = self._scene_slots(scene_id)
        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", ndim=1)
        if slots.shape[0] != obs_arr.shape[0]:
            raise ValueError(
                f"scene_id length ({slots.shape[0]}) must match obs_idx length ({obs_arr.shape[0]})."
            )
        return slots, obs_arr

    def _obs_positions_for_rows(self, scene_id: ArrayLike, obs_idx: ArrayLike) -> NDArray[np.int64]:
        """Map aligned ``(scene_id, obs_idx)`` rows to positions in ``observations`` (``-1`` if absent)."""
        slots, obs_arr = self._resolve_row_slots_and_obs(scene_id, obs_idx)
        return self._obs_positions_for_slots(slots, obs_arr)

    def _require_present_obs_positions_for_slots(
        self, slots: NDArray[np.int64], obs_arr: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Map pre-resolved ``(scene_slot, obs_idx)`` pairs to observation positions, rejecting absences."""
        obs_pos = self._obs_positions_for_slots(slots, obs_arr)
        if obs_pos.size > 0 and bool(np.any(obs_pos < 0)):
            raise ValueError("Requested (scene_id, obs_idx) pair is absent from chunk observations.")
        return obs_pos

    def _require_present_obs_positions(self, scene_id: ArrayLike, obs_idx: ArrayLike) -> NDArray[np.int64]:
        """Map ``(scene_id, obs_idx)`` rows to observation positions, rejecting absent pairs."""
        slots, obs_arr = self._resolve_row_slots_and_obs(scene_id, obs_idx)
        return self._require_present_obs_positions_for_slots(slots, obs_arr)

    def _component_for_rows(
        self, scene_id: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Look up ``(comp_ra, comp_dec, comp_flux)`` [deg, deg, nJy] aligned with ``(scene_id, obs_idx)``."""
        slots, obs_arr = self._resolve_row_slots_and_obs(scene_id, obs_idx)
        n = slots.shape[0]
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), empty.copy()
        obs_pos = self._obs_positions_for_slots(slots, obs_arr)
        comp_ra = self._comp_ra[slots]
        comp_dec = self._comp_dec[slots]
        if self._obs_flux_col.size == 0:
            comp_flux = np.zeros(n, dtype=np.float64)
        else:
            comp_flux = np.where(obs_pos >= 0, self._obs_flux_col[np.maximum(obs_pos, 0)], 0.0)
        return comp_ra, comp_dec, np.asarray(comp_flux, dtype=np.float64)

    def filters_for_rows(self, scene_id: ArrayLike, obs_idx: ArrayLike) -> NDArray[Any]:
        """Return authoritative component observation filter strings aligned with ``(scene_id, obs_idx)``.

        Parameters
        ----------
        scene_id : 1D array-like of int
            Scene identifiers present in this chunk.
        obs_idx : 1D array-like of int
            Visit indices into ``survey_info.obstable`` matching ``scene_id`` length.

        Returns
        -------
        numpy.ndarray of object
            1D array of filter strings taken from ``components.observations["filter"]``.

        Raises
        ------
        ValueError
            If any ``scene_id`` is unknown, lengths disagree, or any ``(scene_id, obs_idx)``
            pair is absent from this chunk's component observations.
        """
        obs_pos = self._require_present_obs_positions(scene_id, obs_idx)
        return np.empty(0, dtype=object) if obs_pos.size == 0 else self._obs_filter_col[obs_pos]

    def visit_metadata(
        self, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Look up per-visit ``(pixel_scale, rotation, psf_sigma)`` arrays for ``obs_idx``.

        Parameters
        ----------
        obs_idx : 1D array-like of int
            Visit indices into ``survey_info.obstable``.

        Returns
        -------
        pixel_scale : numpy.ndarray of float64
            Detector pixel scales in arcseconds per pixel [arcsec / px].
        rotation : numpy.ndarray of float64
            Visit sky rotation angles in degrees [deg] (``0.0`` if absent on ``ObsTable``).
        psf_sigma : numpy.ndarray of float64 or None
            Equal-effective-area circular Gaussian PSF widths in arcseconds [arcsec],
            delegated to ``sampler``, or ``None`` if neither ``psf_footprint`` nor
            ``seeing`` is present on ``ObsTable``.

        Raises
        ------
        ValueError
            If any ``obs_idx`` lies outside ``[0, len(survey_info.obstable))``.
        CompatibilityError
            If ``pixel_scale``, ``rotation``, or PSF width metadata on queried visits is invalid.
        """
        return self._visit_meta_cache.visit_metadata(obs_idx)

    def _resolve_kappa(
        self,
        obs_arr: NDArray[np.int64],
        filters: Sequence[str] | NDArray[Any] | pd.Series | None,
    ) -> float | NDArray[np.float64]:
        """Resolve scalar or per-row ``kappa_b`` from authoritative ``filters`` or ``ObsTable``."""
        if not isinstance(self._diff_noise_factor, dict):
            return self._diff_noise_factor
        sname = self._survey_info.survey_name
        if filters is None:
            obstable = self._survey_info.obstable
            if "filter" not in obstable:
                raise CompatibilityError(
                    f"Per-band diff_noise_factor for survey '{sname}' requires explicit 'filters' "
                    "or an ObsTable 'filter' column."
                )
            resolved_filters: Sequence[str] | NDArray[Any] | pd.Series = np.asarray(
                obstable.get_value_per_row("filter", indices=obs_arr), dtype=object
            )
        else:
            resolved_filters = filters
        return _kappa_for_bands(
            self._diff_noise_factor, resolved_filters, survey_name=sname, expected_len=obs_arr.shape[0]
        )

    def _kappa_for_obs_pos(
        self, obs_pos: NDArray[np.int64] | NDArray[np.bool_]
    ) -> float | NDArray[np.float64]:
        """Return pre-resolved scalar or per-row ``kappa_b`` indexed by chunk observation positions."""
        if self._obs_kappa_col is not None:
            return self._obs_kappa_col[obs_pos]
        assert isinstance(self._diff_noise_factor, float)
        return self._diff_noise_factor

    def _validate_obs_for_noise(self, obs_idx: ArrayLike, *, context: str) -> NDArray[np.int64]:
        """Validate ``noise_model`` availability and 1D ``obs_idx`` bounds."""
        if self._survey_info.noise_model is None:
            raise CompatibilityError(
                f"Survey '{self._survey_info.survey_name}' has noise_model=None; cannot evaluate {context}."
            )
        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", ndim=1)
        if obs_arr.size > 0:
            n_obs = len(self._survey_info.obstable)
            if int(np.min(obs_arr)) < 0 or int(np.max(obs_arr)) >= n_obs:
                raise ValueError(f"obs_idx values must lie in [0, {n_obs}).")
        return obs_arr

    def _sigma_f_for_kappa(
        self,
        flux_arr: NDArray[np.float64],
        obs_arr: NDArray[np.int64],
        kappa: float | NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate scaled flux uncertainty ``kappa * sigma_F(flux)`` for pre-validated arrays."""
        if obs_arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return _eval_validated_flux_error(
            self._survey_info, flux_arr, obs_arr, kappa=kappa, context="sigma_f"
        )

    def _sigma_0_for_kappa(
        self,
        obs_arr: NDArray[np.int64],
        kappa: float | NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate scaled background uncertainty ``kappa * sigma_F(0)`` for pre-validated arrays."""
        if obs_arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.asarray(kappa * self._visit_meta_cache.sigma_0_raw(obs_arr), dtype=np.float64)

    def sigma_f(
        self,
        flux: ArrayLike,
        obs_idx: ArrayLike,
        *,
        filters: Sequence[str] | NDArray[Any] | pd.Series | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate scaled tabular flux uncertainty ``kappa_b * sigma_F(flux)`` [nJy].

        Parameters
        ----------
        flux : float or 1D array-like of float
            Noise-free fluxes in nanoJanskys [nJy] (scalar or 1D matching ``obs_idx``).
        obs_idx : 1D array-like of int
            Visit indices into ``survey_info.obstable``.
        filters : sequence of str, numpy.ndarray, or pandas.Series, optional
            Authoritative per-row filter strings (used when ``diff_noise_factor`` is a
            per-band mapping; falls back to ``ObsTable["filter"]`` if omitted).

        Returns
        -------
        numpy.ndarray of float64
            Finite, strictly positive scaled flux uncertainties in nanoJanskys [nJy].

        Raises
        ------
        CompatibilityError
            If ``survey_info.noise_model`` is ``None``, a per-band factor is missing,
            or the noise model returns non-finite or non-positive errors.
        ValueError
            If shapes disagree or ``obs_idx`` is out of bounds.
        """
        obs_arr = self._validate_obs_for_noise(obs_idx, context="sigma_f")
        flux_arr = coerce_float64_array(flux, name="flux")
        if flux_arr.ndim == 0:
            flux_arr = np.full(obs_arr.shape, float(flux_arr), dtype=np.float64)
        elif flux_arr.ndim != 1 or flux_arr.shape != obs_arr.shape:
            raise ValueError(f"flux shape {flux_arr.shape} must match obs_idx shape {obs_arr.shape}.")
        if obs_arr.size == 0:
            return np.empty(0, dtype=np.float64)
        kappa = self._resolve_kappa(obs_arr, filters)
        return self._sigma_f_for_kappa(flux_arr, obs_arr, kappa)

    def sigma_0(
        self,
        obs_idx: ArrayLike,
        *,
        filters: Sequence[str] | NDArray[Any] | pd.Series | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate scaled background (zero-flux) uncertainty ``kappa_b * sigma_F(0)`` [nJy].

        Uses the compact per-region cached unscaled background errors multiplied by the
        authoritative per-row band factor ``kappa_b`` (zero cross-scene filter caching).

        Parameters
        ----------
        obs_idx : 1D array-like of int
            Visit indices into ``survey_info.obstable``.
        filters : sequence of str, numpy.ndarray, or pandas.Series, optional
            Authoritative per-row filter strings (used when ``diff_noise_factor`` is a
            per-band mapping; falls back to ``ObsTable["filter"]`` if omitted).

        Returns
        -------
        numpy.ndarray of float64
            Finite, strictly positive scaled zero-flux uncertainties in nanoJanskys [nJy].

        Raises
        ------
        CompatibilityError
            If ``survey_info.noise_model`` is ``None`` or a per-band factor is missing.
        ValueError
            If ``obs_idx`` is out of bounds or ``filters`` length disagrees.
        """
        obs_arr = self._validate_obs_for_noise(obs_idx, context="sigma_0")
        if obs_arr.size == 0:
            return np.empty(0, dtype=np.float64)
        kappa = self._resolve_kappa(obs_arr, filters)
        return self._sigma_0_for_kappa(obs_arr, kappa)


@dataclass(frozen=True)
class _BatchActiveFrame:
    """Stack frame tracking the active batched stage and its declared read/write permissions."""

    stage_index: int
    stage: Any
    reads: frozenset[str]
    writes: frozenset[str]


class BatchWorkspace:
    """Guarded multi-scene, multi-visit product container for batched stage execution.

    Mirrors :class:`~emulynx.workspace.Workspace` access control: enforces declared
    ``reads`` and ``writes`` inside an active stage scope, rejects writes to read-only
    framework products (``"components"``, ``"history"``), rejects ``batch["history"]``
    reads, guards :meth:`component_for_rows` behind ``"components" in reads``, and
    deep-copies read-only ``pandas.DataFrame`` products.

    Parameters
    ----------
    context : BatchContext
        Read-only batch execution context describing the chunk and survey metadata.
    product_lifetimes : mapping of str to {'visit', 'scene'}, optional
        Lifetime registry for all standard and custom products in the emulator.
    """

    def __init__(
        self,
        context: BatchContext,
        *,
        product_lifetimes: Mapping[str, ProductLifetime] | None = None,
    ) -> None:
        self._context: BatchContext = context
        lifetimes: dict[str, ProductLifetime] = {
            name: spec.lifetime for name, spec in STANDARD_PRODUCTS.items()
        }
        if product_lifetimes is not None:
            lifetimes.update(product_lifetimes)
        self._product_lifetimes: dict[str, ProductLifetime] = lifetimes
        self._products: dict[str, Any] = {"components": context._components}
        self._stage_stack: list[_BatchActiveFrame] = []
        self._last_modified_stage: dict[str, int] = {}
        self._modified_stages: dict[str, set[int]] = {}
        self._initial_empty_objects: pd.DataFrame | None = None
        self._active_scene_ids: NDArray[np.int64] = context.scene_ids
        self._fallback_scene_ids: set[int] = set()

    @property
    def context(self) -> BatchContext:
        """Return the chunk's read-only :class:`BatchContext`."""
        return self._context

    @property
    def survey_info(self) -> SurveyInfo:
        """Return the active survey's ``SurveyInfo``."""
        return self._context.survey_info

    @property
    def sampler(self) -> KeyedSampler:
        """Return the survey's stateless :class:`~emulynx.sampler.KeyedSampler`."""
        return self._context.sampler

    @property
    def stamp_size(self) -> int:
        """Return the emulator's square cutout width in pixels [px]."""
        return self._context.stamp_size

    @property
    def region(self) -> tuple[int, int]:
        """Return the diagnostic ``(healpix_order, healpix_pixel)`` region identifier."""
        return self._context.region

    @property
    def stage_dir(self) -> Path | None:
        """Return the survey-scoped auxiliary directory for stage files, or ``None``."""
        return self._context.stage_dir

    @property
    def active_scene_ids(self) -> NDArray[np.int64]:
        """Return read-only 1D ``int64`` scene IDs currently active in this batch chunk."""
        return self._active_scene_ids

    @property
    def fallback_scene_ids(self) -> frozenset[int]:
        """Return immutable set of chunk ``scene_id`` values marked for per-scene loop fallback."""
        return frozenset(self._fallback_scene_ids)

    def mark_fallback(self, scene_ids: ArrayLike) -> None:
        """Route ``scene_ids`` to canonical per-scene loop fallback and prune their batch rows.

        Immediately removes marked scenes from :attr:`active_scene_ids`, adds them to
        :attr:`fallback_scene_ids`, and drops their rows from every currently populated
        ``pandas.DataFrame`` product carrying a ``"scene_id"`` column (releasing buffers
        via ``.take([]).reset_index(drop=True)`` on full depletion while preserving
        column schemas and dtypes). Does not alter :meth:`last_modified_stage`.

        Parameters
        ----------
        scene_ids : 1D array-like of int
            Chunk ``scene_id`` values to route back to the per-scene loop. Duplicate
            or already-marked identifiers are handled idempotently.

        Raises
        ------
        ValueError
            If ``scene_ids`` is not 1D integer-valued or contains any ``scene_id``
            absent from this chunk's :attr:`context`.
        """
        ids = coerce_int64_array(scene_ids, name="scene_ids", ndim=1)
        if ids.size == 0:
            return
        _ = self._context._scene_slots(ids)
        fb_sorted = np.unique(ids)
        self._fallback_scene_ids.update(fb_sorted.tolist())

        keep_active = _not_in_sorted_int64(self._active_scene_ids, fb_sorted)
        updated_active = self._active_scene_ids[keep_active]
        updated_active.flags.writeable = False
        self._active_scene_ids = updated_active

        for prod_name, val in list(self._products.items()):
            if prod_name == "components" or not isinstance(val, pd.DataFrame):
                continue
            if "scene_id" not in val.columns or len(val) == 0:
                continue
            row_sids = series_to_int64(val["scene_id"], name=f"{prod_name}.scene_id")
            keep_rows = _not_in_sorted_int64(row_sids, fb_sorted)
            if bool(keep_rows.all()):
                continue
            if not bool(keep_rows.any()):
                self._products[prod_name] = val.take([]).reset_index(drop=True)
            else:
                self._products[prod_name] = val.iloc[np.flatnonzero(keep_rows)].reset_index(drop=True)

    def _current_frame(self) -> _BatchActiveFrame:
        """Return the active batched stage stack frame or raise ``WorkspaceAccessError``."""
        if not self._stage_stack:
            raise WorkspaceAccessError(
                "BatchWorkspace products and helpers may only be accessed while a stage is executing."
            )
        return self._stage_stack[-1]

    @contextmanager
    def _stage_scope(
        self,
        stage_index: int,
        stage: Any,
        *,
        reads: frozenset[str],
        writes: frozenset[str],
    ) -> Iterator[None]:
        """Push an active batched stage permission frame and pop it cleanly on exit."""
        frame = _BatchActiveFrame(stage_index, stage, reads, writes)
        self._stage_stack.append(frame)
        try:
            yield
            if "objects" in frame.writes and self._initial_empty_objects is None:
                objs = self._products.get("objects")
                if isinstance(objs, pd.DataFrame):
                    self._initial_empty_objects = objs.take([]).reset_index(drop=True)
        finally:
            self._stage_stack.pop()

    def _raw_product_or_unset(self, name: str) -> Any:
        """Read a batch product directly for framework orchestration (``_UNSET`` if never written)."""
        return self._products.get(name, _UNSET)

    def _raw_product(self, name: str) -> Any:
        """Read a batch product directly for framework orchestration (``None`` if unset)."""
        val = self._raw_product_or_unset(name)
        return None if val is _UNSET else val

    def _record_modification(self, product_name: str, stage_index: int) -> None:
        """Record that stage ``stage_index`` wrote or accessed mutable product ``product_name``."""
        self._last_modified_stage[product_name] = stage_index
        self._modified_stages.setdefault(product_name, set()).add(stage_index)

    def _modified_stage_count(self, product_name: str) -> int:
        """Return the number of distinct stage indices that modified ``product_name``."""
        return len(self._modified_stages.get(product_name, ()))

    def last_modified_stage(self, product_name: str) -> int:
        """Return the highest stage index that wrote or mutably accessed ``product_name``.

        Parameters
        ----------
        product_name : str
            Workspace product name to query.

        Returns
        -------
        int
            Stage index of the latest write or mutable read, or ``-1`` if unmodified.
        """
        return self._last_modified_stage.get(product_name, -1)

    def was_modified_after_self(self, product_name: str) -> bool:
        """Return True if a stage strictly after the active stage modified ``product_name``.

        Parameters
        ----------
        product_name : str
            Workspace product name to query.

        Returns
        -------
        bool
            True if a downstream stage wrote or mutably accessed ``product_name``.

        Raises
        ------
        WorkspaceAccessError
            If called outside an active stage scope.
        """
        return self._last_modified_stage.get(product_name, -1) > self._current_frame().stage_index

    def component_for_rows(
        self, scene_id: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Look up one-component ``(ra, dec, flux_perfect)`` aligned with ``(scene_id, obs_idx)``.

        Requires ``"components"`` in the active stage's declared ``reads``.

        Parameters
        ----------
        scene_id : 1D array-like of int
            Scene identifiers present in this chunk.
        obs_idx : 1D array-like of int
            Visit indices into ``survey_info.obstable`` matching ``scene_id`` length.

        Returns
        -------
        comp_ra : numpy.ndarray of float64
            Component right ascensions in degrees [deg].
        comp_dec : numpy.ndarray of float64
            Component declinations in degrees [deg].
        comp_flux : numpy.ndarray of float64
            Noise-free component fluxes in nanoJanskys [nJy] (``0.0`` where the scene
            has no observation at ``obs_idx``).

        Raises
        ------
        WorkspaceAccessError
            If called outside an active stage scope or without ``"components"`` in ``reads``.
        ValueError
            If any ``scene_id`` is unknown or array lengths disagree.
        """
        frame = self._current_frame()
        if "components" not in frame.reads:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to read 'components' via "
                "component_for_rows() without declaring 'components' in reads."
            )
        return self._context._component_for_rows(scene_id, obs_idx)

    def __getitem__(self, name: str) -> Any:
        """Read a declared batch workspace product.

        Parameters
        ----------
        name : str
            Product name declared in the active stage's ``reads``.

        Returns
        -------
        Any
            Stored product value (deep-copied for read-only ``pandas.DataFrame`` products
            not in the active stage's ``writes``; ``None`` for unset scene-lifetime products).

        Raises
        ------
        WorkspaceAccessError
            If called outside an active stage scope, if ``name == "history"``, if ``name``
            was not declared in ``reads``, or if an unwritten visit-lifetime product is read.
        """
        frame = self._current_frame()
        if name == "history":
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} cannot read batch['history']; "
                "batched stages operate directly on multi-visit chunk tables."
            )
        if name not in frame.reads:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to read undeclared product {name!r}."
            )
        val = self._products.get(name, _UNSET)
        if val is _UNSET:
            if self._product_lifetimes.get(name) == "scene":
                return None
            raise WorkspaceAccessError(
                f"Visit-lifetime product {name!r} was never written by an earlier stage in this batch."
            )
        if isinstance(val, pd.DataFrame) and name not in frame.writes:
            return val.copy(deep=True)
        if name in frame.writes and val is not None:
            self._record_modification(name, frame.stage_index)
        return val

    def __setitem__(self, name: str, value: Any) -> None:
        """Write a declared batch workspace product.

        Parameters
        ----------
        name : str
            Product name declared in the active stage's ``writes``.
        value : Any
            Product value (may be ``None``).

        Raises
        ------
        WorkspaceAccessError
            If called outside an active stage scope, if ``name`` is a read-only framework
            product (``"components"`` or ``"history"``), or if ``name`` is not in ``writes``.
        """
        frame = self._current_frame()
        if name in FRAMEWORK_READONLY_PRODUCTS:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} cannot write read-only framework product {name!r}."
            )
        if name not in frame.writes:
            raise WorkspaceAccessError(
                f"Stage {frame.stage.__class__.__name__} attempted to write undeclared product {name!r}."
            )
        self._products[name] = value
        self._record_modification(name, frame.stage_index)
