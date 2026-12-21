"""Survey-neutral per-visit detection vetting framework and constant vetting model."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    coerce_int64_array,
    has_default_range_index,
    normalize_str_mapping,
    normalize_str_tuple,
    require_float,
    require_nonempty_str,
    series_to_int64,
)
from .batch import BatchContext, BatchWorkspace, _method_owner
from .exceptions import CompatibilityError, WorkspaceAccessError
from .sampler import (
    _TABULAR_DRAW_KEY_COLUMNS,
    KeyedSampler,
    _has_duplicate_scene_obs,
    _resolve_tabular_draw_keys,
    _resolve_tabular_draw_keys_batch,
    _validate_unique_draw_keys,
)
from .stages import BaseVettingStage
from .workspace import (
    ColumnSpec,
    Workspace,
    coerce_column_to_dtype,
    empty_detections_frame,
)

__all__ = [
    "VETTING_DRAW_NAME_PREFIX",
    "ConstantVettingModel",
    "DetectionDraws",
    "VettingAction",
    "VettingModel",
    "VettingStage",
    "VettingStep",
]

VETTING_DRAW_NAME_PREFIX: str = "emulynx.vetting."
"""Reserved draw-name prefix for per-detection vetting random streams."""

VettingAction = Literal["filter", "record"]

_IMAGE_DRAW_KEY_COLS: tuple[str, str] = ("_peak_px_i", "_peak_px_j")
_VALID_ACTIONS: frozenset[str] = frozenset({"filter", "record"})


def _validate_step_identifier(value: Any, *, label: str) -> str:
    """Validate ``value`` as a non-empty string without leading or trailing whitespace."""
    return require_nonempty_str(value, name=label, reject_outer_ws=True)


def _format_vetting_draw_name(
    step_name: str,
    *,
    kind: Literal["u", "n", "s"],
    subkey: str | None = None,
) -> str:
    """Encode ``(kind, step_name, subkey)`` bijectively under ``VETTING_DRAW_NAME_PREFIX``."""
    valid_step = _validate_step_identifier(step_name, label="step_name")
    if subkey is None:
        return f"{VETTING_DRAW_NAME_PREFIX}{kind}:{len(valid_step)}:{valid_step}"
    valid_sub = _validate_step_identifier(subkey, label="subkey")
    return f"{VETTING_DRAW_NAME_PREFIX}{kind}:{len(valid_step)}:{valid_step}:{len(valid_sub)}:{valid_sub}"


def _freeze_int64_array(arr: NDArray[np.int64], *, copy: bool = True) -> NDArray[np.int64]:
    """Return an owned, C-contiguous, read-only 1D ``int64`` NumPy array."""
    out = np.array(arr, dtype=np.int64, copy=copy, order="C")
    out.flags.writeable = False
    return out


class DetectionDraws:
    """Immutable per-detection keyed draw handle bound to a vetting step and visit(s).

    Wraps :class:`~emulynx.sampler.KeyedSampler` with owned read-only ``int64``
    detection draw keys so every :class:`VettingModel` receives independent,
    execution-invariant random streams across both tabular
    ``(_draw_cell_i, _draw_cell_j, _draw_slot)`` and image ``(_peak_px_i, _peak_px_j)``
    paths, as well as single-visit scalar and multi-visit 1D ``obs_idx`` batches.
    :meth:`uniform`, :meth:`normal`, and :meth:`seeds` are domain-separated by kind
    and mutually independent even when ``subkey=None``.

    Parameters
    ----------
    sampler : KeyedSampler
        Survey keyed sampler supplying deterministic hashed draws.
    step_name : str
        Non-empty vetting step identifier (no leading/trailing whitespace).
    obs_idx : int or 1D array-like of int
        Non-negative visit row index (scalar or 1D array matching ``key_coords`` length).
    key_coords : sequence of 1D array-like of int
        Non-empty sequence of equal-length 1D signed ``int64`` key coordinate arrays
        (negative spatial coordinates are permitted).
    """

    def __init__(
        self,
        sampler: KeyedSampler,
        *,
        step_name: str,
        obs_idx: int | np.integer[Any] | ArrayLike,
        key_coords: Sequence[ArrayLike],
    ) -> None:
        if not isinstance(sampler, KeyedSampler):
            raise TypeError(f"sampler must be a KeyedSampler instance, got {type(sampler).__name__}.")
        valid_step = _validate_step_identifier(step_name, label="step_name")
        if isinstance(key_coords, str | bytes | bytearray) or not isinstance(key_coords, Sequence):
            raise TypeError("key_coords must be a non-empty sequence of 1D integer coordinate arrays.")
        if len(key_coords) == 0:
            raise ValueError("key_coords must contain at least one 1D integer coordinate array.")

        frozen_coords: list[NDArray[np.int64]] = []
        n: int | None = None
        for idx, raw_coord in enumerate(key_coords):
            c_arr = coerce_int64_array(raw_coord, name=f"key_coords[{idx}]", ndim=1)
            if n is None:
                n = int(c_arr.shape[0])
            elif int(c_arr.shape[0]) != n:
                raise ValueError(f"All key_coords arrays must have equal length ({c_arr.shape[0]} vs {n}).")
            frozen_coords.append(_freeze_int64_array(c_arr))
        assert n is not None

        obs_arr = coerce_int64_array(obs_idx, name="obs_idx", ndim=1, allow_scalar=True)
        obs_stored: int | NDArray[np.int64]
        if obs_arr.ndim == 0:
            obs_scalar = int(obs_arr.item())
            if obs_scalar < 0:
                raise ValueError(f"obs_idx must be non-negative, got {obs_scalar}.")
            obs_stored = obs_scalar
        else:
            if int(obs_arr.shape[0]) != n:
                raise ValueError(
                    f"1D obs_idx length ({obs_arr.shape[0]}) must match key_coords length ({n})."
                )
            if n > 0 and int(np.min(obs_arr)) < 0:
                raise ValueError("obs_idx values must be non-negative.")
            obs_stored = _freeze_int64_array(obs_arr)

        self._sampler: KeyedSampler = sampler
        self._step_name: str = valid_step
        self._obs_idx: int | NDArray[np.int64] = obs_stored
        self._key_coords: tuple[NDArray[np.int64], ...] = tuple(frozen_coords)
        self._n: int = n

    @classmethod
    def _from_frozen(
        cls,
        sampler: KeyedSampler,
        *,
        step_name: str,
        obs_idx: int | NDArray[np.int64],
        key_coords: tuple[NDArray[np.int64], ...],
        n: int,
    ) -> DetectionDraws:
        """Construct a ``DetectionDraws`` instance directly from owned read-only arrays."""
        obj = cls.__new__(cls)
        obj._sampler = sampler
        obj._step_name = step_name
        obj._obs_idx = obs_idx
        obj._key_coords = key_coords
        obj._n = n
        return obj

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore pickled state and re-freeze owned NumPy coordinate arrays as read-only."""
        self.__dict__.update(state)
        if isinstance(self._obs_idx, np.ndarray):
            self._obs_idx.flags.writeable = False
        for arr in self._key_coords:
            arr.flags.writeable = False

    def __len__(self) -> int:
        """Return the number of detections represented by this handle."""
        return self._n

    @property
    def step_name(self) -> str:
        """Return the bound vetting step identifier."""
        return self._step_name

    @property
    def sampler(self) -> KeyedSampler:
        """Return the underlying survey :class:`~emulynx.sampler.KeyedSampler`."""
        return self._sampler

    @property
    def obs_idx(self) -> int | NDArray[np.int64]:
        """Return the scalar visit index or read-only 1D ``int64`` visit-index array."""
        return self._obs_idx

    @property
    def key_coords(self) -> tuple[NDArray[np.int64], ...]:
        """Return the read-only 1D ``int64`` key coordinate arrays."""
        return self._key_coords

    def uniform(self, subkey: str | None = None) -> NDArray[np.float64]:
        """Draw independent per-detection ``Uniform[0, 1)`` variates.

        Parameters
        ----------
        subkey : str, optional
            Optional non-empty stream discriminator (no outer whitespace).

        Returns
        -------
        numpy.ndarray of float64
            1D array of shape ``(len(self),)`` with values strictly in ``[0.0, 1.0)``.
        """
        draw_name = _format_vetting_draw_name(self._step_name, kind="u", subkey=subkey)
        return self._sampler._uniform(draw_name, self._obs_idx, *self._key_coords)

    def normal(self, subkey: str | None = None) -> NDArray[np.float64]:
        """Draw independent per-detection standard normal ``N(0, 1)`` variates.

        Parameters
        ----------
        subkey : str, optional
            Optional non-empty stream discriminator (no outer whitespace).

        Returns
        -------
        numpy.ndarray of float64
            1D array of shape ``(len(self),)`` of finite standard normal variates.
        """
        draw_name = _format_vetting_draw_name(self._step_name, kind="n", subkey=subkey)
        return self._sampler._normal(draw_name, self._obs_idx, *self._key_coords)

    def seeds(self, subkey: str | None = None) -> NDArray[np.uint64]:
        """Draw independent per-detection 64-bit unsigned integer seeds.

        Parameters
        ----------
        subkey : str, optional
            Optional non-empty stream discriminator (no outer whitespace).

        Returns
        -------
        numpy.ndarray of uint64
            1D array of shape ``(len(self),)`` of deterministic ``uint64`` seeds.
        """
        draw_name = _format_vetting_draw_name(self._step_name, kind="s", subkey=subkey)
        return self._sampler._seeds(draw_name, self._obs_idx, *self._key_coords)

    def with_step_name(self, step_name: str) -> DetectionDraws:
        """Return a new ``DetectionDraws`` sharing frozen keys bound to ``step_name``.

        Parameters
        ----------
        step_name : str
            Non-empty vetting step identifier (no outer whitespace).

        Returns
        -------
        DetectionDraws
            New immutable handle bound to ``step_name`` with identical keys.
        """
        valid_step = _validate_step_identifier(step_name, label="step_name")
        return type(self)._from_frozen(
            self._sampler,
            step_name=valid_step,
            obs_idx=self._obs_idx,
            key_coords=self._key_coords,
            n=self._n,
        )

    def _normalize_slice_selector(self, selector: ArrayLike) -> NDArray[np.bool_] | NDArray[np.int64]:
        """Validate ``selector`` into a 1D boolean mask or bounded non-negative ``int64`` indices."""
        mask: NDArray[np.bool_] | None = None
        if isinstance(selector, np.ndarray) and selector.dtype == np.bool_:
            if selector.ndim != 1:
                raise ValueError(f"selector must be 1D, got shape {selector.shape}.")
            mask = selector
        elif isinstance(selector, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
            if pd.api.types.is_bool_dtype(selector.dtype):
                ser = selector if isinstance(selector, pd.Series) else pd.Series(selector)
                if bool(ser.isna().any()):
                    raise ValueError("selector cannot contain null values.")
                mask = ser.to_numpy(dtype=np.bool_)
        elif (
            isinstance(selector, list | tuple)
            and selector
            and all(isinstance(v, bool | np.bool_) for v in selector)
        ):
            mask = np.array(selector, dtype=np.bool_)

        if mask is not None:
            if mask.shape != (self._n,):
                raise ValueError(
                    f"Boolean selector length ({mask.shape[0]}) must match len(self) ({self._n})."
                )
            return mask

        idx_arr = coerce_int64_array(selector, name="selector", ndim=1)
        if idx_arr.size > 0 and (int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= self._n):
            raise ValueError(
                f"Integer selector indices out of bounds: must lie in [0, {self._n}) "
                "(negative indices are rejected)."
            )
        return idx_arr

    def slice(self, selector: ArrayLike) -> DetectionDraws:
        """Return a new ``DetectionDraws`` restricted to rows selected by ``selector``.

        Parameters
        ----------
        selector : 1D array-like of bool or int
            1D boolean mask of length ``len(self)`` or 1D non-negative integer
            positional indices in ``[0, len(self))`` (negative indices rejected).

        Returns
        -------
        DetectionDraws
            New immutable handle backed by sliced read-only coordinate arrays.
        """
        idx_arr = self._normalize_slice_selector(selector)
        sliced_coords = tuple(_freeze_int64_array(c[idx_arr], copy=False) for c in self._key_coords)
        new_n = int(idx_arr.sum()) if idx_arr.dtype == np.bool_ else int(idx_arr.shape[0])
        new_obs: int | NDArray[np.int64] = (
            _freeze_int64_array(self._obs_idx[idx_arr], copy=False)
            if isinstance(self._obs_idx, np.ndarray)
            else self._obs_idx
        )
        return type(self)._from_frozen(
            self._sampler,
            step_name=self._step_name,
            obs_idx=new_obs,
            key_coords=sliced_coords,
            n=new_n,
        )


class VettingModel(ABC):
    """Abstract base class for stateless per-detection vetting models.

    Subclasses must be stateless across calls, stdlib-picklable for process executors,
    draw all randomness exclusively through ``draws`` in :meth:`evaluate`, and
    evaluate each detection row independently of row order and sibling rows.
    """

    @property
    @abstractmethod
    def output_dtype(self) -> Any:
        """Return the normalized output dtype produced by :meth:`evaluate`."""

    @property
    def required_features(self) -> tuple[str, ...]:
        """Return feature column names required in ``features`` passed to :meth:`evaluate`."""
        return ()

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate survey metadata and run context against this model's requirements.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.
        output_path : pathlib.Path, optional
            Output directory when writing files, or ``None`` for in-memory runs.
        group_cols : mapping of str to str, optional
            Resolved per-class ``group_cols`` mapping for the run.
        class_labels : sequence of str, optional
            Active class labels present in the run's simulation inputs.
        """
        return None

    @abstractmethod
    def evaluate(
        self,
        features: pd.DataFrame,
        draws: DetectionDraws,
    ) -> pd.Series | NDArray[Any]:
        """Compute one scalar score or boolean decision per detection row.

        Parameters
        ----------
        features : pandas.DataFrame
            Per-detection feature table of length ``len(draws)`` indexed by
            ``RangeIndex(len(draws))``.
        draws : DetectionDraws
            Immutable per-detection keyed draw handle bound to the active step.

        Returns
        -------
        pandas.Series or numpy.ndarray
            1D output of length ``len(draws)`` matching :attr:`output_dtype`. If a
            ``pandas.Series`` is returned, its index must equal ``features.index``.
        """

    def can_run_batch(self) -> bool:
        """Return whether this model safely supports multi-scene, multi-visit batch evaluation.

        Returns
        -------
        bool
            ``True`` iff ``evaluate_batch`` is implemented on a subclass and is at least
            as specialized in the MRO as ``evaluate``.
        """
        cls = type(self)
        batch_owner = _method_owner(cls, "evaluate_batch")
        if batch_owner is None or batch_owner is VettingModel:
            return False
        eval_owner = _method_owner(cls, "evaluate")
        return eval_owner is None or issubclass(batch_owner, eval_owner)

    def evaluate_batch(
        self,
        features: pd.DataFrame,
        draws: DetectionDraws,
    ) -> pd.Series | NDArray[Any]:
        """Compute one scalar score or boolean decision per row across a multi-visit batch.

        Parameters
        ----------
        features : pandas.DataFrame
            Per-detection feature table of length ``len(draws)`` indexed by
            ``RangeIndex(len(draws))``.
        draws : DetectionDraws
            Immutable multi-visit per-detection keyed draw handle bound to the active step.

        Returns
        -------
        pandas.Series or numpy.ndarray
            1D output of length ``len(draws)`` matching :attr:`output_dtype`.

        Raises
        ------
        NotImplementedError
            Always raised on the base class until overridden by a batch-capable subclass.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.evaluate_batch(features, draws) is not implemented."
        )


class ConstantVettingModel(VettingModel):
    """Vetting model emitting either a constant finite score or keyed Bernoulli booleans.

    Parameters
    ----------
    score : float, optional
        Constant finite scalar score [dimensionless] returned for every detection
        (defaults to ``1.0`` when both ``score`` and ``pass_rate`` are ``None``).
        Mutually exclusive with ``pass_rate``; booleans are rejected.
    pass_rate : float, optional
        Fixed Bernoulli pass probability in ``[0.0, 1.0]`` evaluated via
        ``draws.uniform() < pass_rate`` (deterministic ``False`` at ``0.0`` and
        ``True`` at ``1.0``). Mutually exclusive with ``score``.
    """

    def __init__(
        self,
        score: float | None = None,
        *,
        pass_rate: float | None = None,
    ) -> None:
        if score is not None and pass_rate is not None:
            raise ValueError("Specify either 'score' or 'pass_rate' on ConstantVettingModel, not both.")
        if pass_rate is not None:
            self._score: float | None = None
            self._pass_rate: float | None = require_float(
                pass_rate, name="pass_rate", min_val=0.0, max_val=1.0
            )
        else:
            raw_score = 1.0 if score is None else score
            self._score = require_float(raw_score, name="score")
            self._pass_rate = None

    @property
    def score(self) -> float | None:
        """Return the constant scalar score, or ``None`` in ``pass_rate`` mode."""
        return self._score

    @property
    def pass_rate(self) -> float | None:
        """Return the Bernoulli pass probability in ``[0.0, 1.0]``, or ``None`` in score mode."""
        return self._pass_rate

    @property
    def output_dtype(self) -> Any:
        """Return ``np.dtype(np.float64)`` in score mode or ``pd.BooleanDtype()`` in pass-rate mode."""
        return pd.BooleanDtype() if self._pass_rate is not None else np.dtype(np.float64)

    def evaluate(
        self,
        features: pd.DataFrame,
        draws: DetectionDraws,
    ) -> pd.Series | NDArray[Any]:
        """Evaluate constant scores or keyed Bernoulli pass/fail decisions for all rows.

        Parameters
        ----------
        features : pandas.DataFrame
            Per-detection feature table of length ``len(draws)``.
        draws : DetectionDraws
            Immutable per-detection keyed draw handle.

        Returns
        -------
        numpy.ndarray of float64 or pandas.Series of BooleanDtype
            Constant score array (score mode) or nullable boolean Series preserving
            ``features.index`` (pass-rate mode).
        """
        if not isinstance(features, pd.DataFrame):
            raise TypeError(f"features must be a pandas.DataFrame, got {type(features).__name__}.")
        if not isinstance(draws, DetectionDraws):
            raise TypeError(f"draws must be a DetectionDraws instance, got {type(draws).__name__}.")
        n = len(draws)
        if len(features) != n:
            raise ValueError(f"features length ({len(features)}) must match len(draws) ({n}).")

        if self._pass_rate is not None:
            return pd.Series(draws.uniform() < self._pass_rate, dtype=pd.BooleanDtype(), index=features.index)

        assert self._score is not None
        return np.full(n, self._score, dtype=np.float64)

    def evaluate_batch(
        self,
        features: pd.DataFrame,
        draws: DetectionDraws,
    ) -> pd.Series | NDArray[Any]:
        """Evaluate constant scores or keyed Bernoulli pass/fail decisions across a batch.

        Parameters
        ----------
        features : pandas.DataFrame
            Per-detection feature table of length ``len(draws)``.
        draws : DetectionDraws
            Immutable multi-visit per-detection keyed draw handle.

        Returns
        -------
        numpy.ndarray of float64 or pandas.Series of BooleanDtype
            Constant score array (score mode) or nullable boolean Series preserving
            ``features.index`` (pass-rate mode).
        """
        return self.evaluate(features, draws)

    def __repr__(self) -> str:
        """Return an unambiguous string representation of this model."""
        if self._pass_rate is not None:
            return f"ConstantVettingModel(pass_rate={self._pass_rate!r})"
        return f"ConstantVettingModel(score={self._score!r})"


def _indexes_match(actual: pd.Index, expected: pd.Index) -> bool:
    """Return True if ``actual`` is an integer-dtype index equal to ``expected``."""
    return bool(pd.api.types.is_integer_dtype(actual.dtype) and actual.equals(expected))


def _check_1d_container(raw: Any, *, expected_index: pd.Index, label: str) -> None:
    """Validate 1D length and integer-dtype index alignment for a Series, ndarray, or sequence."""
    if isinstance(raw, pd.Series):
        if len(raw) != len(expected_index):
            raise ValueError(f"{label} length ({len(raw)}) != expected ({len(expected_index)}).")
        if not _indexes_match(raw.index, expected_index):
            raise ValueError(f"{label} Series has mismatched index (must align with detections.index).")
        return
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"{label} must be 1D, got shape {raw.shape}.")
    elif not (isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray)):
        raise TypeError(f"{label} must be a 1D array, Series, or sequence, got {type(raw).__name__}.")
    if len(raw) != len(expected_index):
        raise ValueError(f"{label} length ({len(raw)}) != expected ({len(expected_index)}).")


def _coerce_step_output(
    raw_values: Any,
    *,
    expected_index: pd.Index,
    spec: ColumnSpec,
    step_name: str,
) -> pd.Series:
    """Validate model output shape/index alignment and coerce strictly to ``spec.dtype``."""
    dtype = spec.dtype
    if (
        type(raw_values) is np.ndarray
        and raw_values.ndim == 1
        and raw_values.shape[0] == len(expected_index)
        and isinstance(dtype, np.dtype)
        and raw_values.dtype == dtype
    ):
        return pd.Series(raw_values.copy(), dtype=dtype, index=expected_index)
    _check_1d_container(raw_values, expected_index=expected_index, label=f"VettingStep {step_name!r} output")
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_integer_dtype(dtype):
        if isinstance(raw_values, pd.Series | np.ndarray):
            if pd.api.types.is_float_dtype(raw_values.dtype):
                raise TypeError(
                    f"VettingStep {step_name!r} column {spec.name!r}: floating dtype "
                    f"{raw_values.dtype} is not allowed for {dtype} output."
                )
            if raw_values.dtype == object and any(
                isinstance(v, float | np.floating) for v in raw_values.tolist()
            ):
                raise TypeError(
                    f"VettingStep {step_name!r} column {spec.name!r}: floating values (including NaN) "
                    f"are not allowed for {dtype} output."
                )
        elif any(isinstance(v, float | np.floating) for v in raw_values):
            raise TypeError(
                f"VettingStep {step_name!r} column {spec.name!r}: floating values (including NaN) "
                f"are not allowed for {dtype} output."
            )
    if isinstance(raw_values, np.ndarray):
        coerced_in: Any = raw_values.copy()
    elif isinstance(raw_values, pd.Series):
        coerced_in = raw_values.copy(deep=True)
    else:
        coerced_in = raw_values
    try:
        return coerce_column_to_dtype(coerced_in, dtype, index=expected_index)
    except (TypeError, ValueError, OverflowError) as exc:
        raise type(exc)(f"VettingStep {step_name!r} column {spec.name!r}: {exc}") from exc


def _validate_filter_mask(
    mask_raw: Any,
    *,
    expected_index: pd.Index,
    step_name: str,
) -> NDArray[np.bool_]:
    """Validate that ``filter_mask`` returned a non-null 1D boolean mask aligned with ``expected_index``."""
    _check_1d_container(
        mask_raw, expected_index=expected_index, label=f"VettingStep {step_name!r} filter_mask"
    )
    if isinstance(mask_raw, pd.Series):
        if not pd.api.types.is_bool_dtype(mask_raw.dtype):
            raise TypeError(f"VettingStep {step_name!r} filter_mask must be boolean, got {mask_raw.dtype}.")
        if bool(mask_raw.isna().any()):
            raise TypeError(f"VettingStep {step_name!r} filter_mask must not contain null values.")
        return np.ascontiguousarray(mask_raw.to_numpy(dtype=np.bool_), dtype=np.bool_)
    if isinstance(mask_raw, np.ndarray):
        if mask_raw.dtype != np.bool_:
            raise TypeError(
                f"VettingStep {step_name!r} filter_mask must have boolean dtype, got {mask_raw.dtype}."
            )
        return np.ascontiguousarray(mask_raw, dtype=np.bool_)
    if not all(isinstance(item, bool | np.bool_) for item in mask_raw):
        raise TypeError(f"VettingStep {step_name!r} filter_mask entries must be non-null booleans.")
    return np.array(mask_raw, dtype=np.bool_)


def _merge_str_mapping(
    dst: dict[str, list[str]],
    src: Mapping[str, tuple[str, ...]],
    *,
    skip_detections: set[str] | None = None,
) -> None:
    """Merge deduplicated ``{key: values}`` entries from ``src`` into ``dst`` preserving order."""
    for key, vals in src.items():
        for val in vals:
            if skip_detections is not None and key == "detections" and val in skip_detections:
                continue
            bucket = dst.setdefault(key, [])
            if val not in bucket:
                bucket.append(val)


class VettingStep:
    """Concrete base class and protocol for one ordered step inside ``VettingStage``.

    Pairs a stateless :class:`VettingModel`, an output detection column declared as a
    :class:`~emulynx.workspace.ColumnSpec`, and an action (``'filter'`` or ``'record'``).
    Subclasses may override :attr:`reads`, :attr:`reads_columns`, :meth:`extract_features`,
    :meth:`filter_mask`, or :meth:`check_compatibility`.

    Parameters
    ----------
    name : str
        Non-empty step identifier (no outer whitespace) keying this step's random
        streams. Independent steps across multiple ``VettingStage`` instances must
        use globally distinct ``name`` values.
    model : VettingModel
        Stateless per-detection vetting model evaluated on features and keyed draws.
    column : str, optional
        Output column name written onto ``detections``. Defaults to ``name``.
    action : {'filter', 'record'}, default 'filter'
        Whether to drop failing detections (``'filter'``) or only record the output
        column (``'record'``).
    min_score : int or float, optional
        Inclusive lower threshold applied to numeric outputs when ``action == 'filter'``
        (``>= min_score`` survives; ``NaN``/``pd.NA``/``None``/``±inf`` fail). Exact
        Python integers are preserved for 64-bit integer columns. Must be ``None`` when
        ``action == 'record'`` or when ``model.output_dtype`` is boolean.
    feature_columns : sequence of str, optional
        Detection columns extracted by default :meth:`extract_features` and added to
        ``reads_columns['detections']``. Defaults to ``model.required_features`` on base
        ``VettingStep``.

    Attributes
    ----------
    reads : tuple of str
        Auxiliary workspace product names declared by this step.
    reads_columns : mapping of str to tuple of str
        Upstream column requirements per read product.
    params : mapping of str to tuple of str
        Per-class component parameter patterns forwarded to ``PipelineEmulator``.
    group_invariant_params : mapping of str to tuple of str
        Per-class group-invariant parameter patterns forwarded to ``PipelineEmulator``.
    """

    reads: tuple[str, ...] = ()
    reads_columns: Mapping[str, tuple[str, ...]] = {}
    params: Mapping[str, tuple[str, ...]] = {}
    group_invariant_params: Mapping[str, tuple[str, ...]] = {}

    def __init__(
        self,
        name: str,
        model: VettingModel,
        *,
        column: str | None = None,
        action: VettingAction = "filter",
        min_score: int | float | None = None,
        feature_columns: Sequence[str] = (),
    ) -> None:
        valid_name = _validate_step_identifier(name, label="VettingStep.name")
        if not isinstance(model, VettingModel):
            raise TypeError(f"model must be a VettingModel instance, got {type(model).__name__}.")
        req_features = normalize_str_tuple(
            model.required_features, name=f"VettingModel ({valid_name}) required_features", deduplicate=True
        )
        col_spec = ColumnSpec(valid_name if column is None else column, "detection", model.output_dtype)
        if not isinstance(action, str) or action not in _VALID_ACTIONS:
            raise ValueError(f"action must be one of {sorted(_VALID_ACTIONS)}, got {action!r}.")

        is_bool_out = bool(pd.api.types.is_bool_dtype(col_spec.dtype))
        is_num_out = not is_bool_out and bool(
            pd.api.types.is_integer_dtype(col_spec.dtype) or pd.api.types.is_float_dtype(col_spec.dtype)
        )
        custom_filter = type(self).filter_mask is not VettingStep.filter_mask

        parsed_min: int | float | None = None
        if min_score is not None:
            if isinstance(min_score, int | np.integer) and not isinstance(min_score, bool | np.bool_):
                parsed_min = int(min_score)
            else:
                parsed_min = require_float(min_score, name="min_score")
            if action == "record":
                raise ValueError("min_score cannot be set when action='record'.")
            if is_bool_out:
                raise ValueError("min_score cannot be set for a boolean-output VettingModel.")
            if not is_num_out:
                raise ValueError(
                    f"min_score requires a numeric-output VettingModel, got output dtype {col_spec.dtype!r}."
                )
        elif action == "filter" and not is_bool_out and not custom_filter:
            raise ValueError(
                "action='filter' requires min_score for non-boolean models "
                "(or a VettingStep subclass overriding filter_mask)."
            )

        feat_cols = normalize_str_tuple(
            feature_columns, name=f"VettingStep ({valid_name}) feature_columns", deduplicate=True
        )
        if type(self).extract_features is VettingStep.extract_features:
            if not feat_cols and req_features:
                feat_cols = req_features
            elif req_features:
                missing_req = [f for f in req_features if f not in feat_cols]
                if missing_req:
                    raise ValueError(
                        f"VettingStep {valid_name!r} feature_columns is missing model.required_features: "
                        f"{missing_req}."
                    )

        step_label = f"VettingStep ({valid_name})"
        inst_reads = normalize_str_tuple(self.reads, name=f"{step_label} reads", deduplicate=True)
        inst_reads_cols = normalize_str_mapping(
            self.reads_columns, name=f"{step_label} reads_columns", deduplicate=True
        )
        if feat_cols:
            inst_reads_cols["detections"] = tuple(
                dict.fromkeys((*inst_reads_cols.get("detections", ()), *feat_cols))
            )
        inst_params = normalize_str_mapping(self.params, name=f"{step_label} params", deduplicate=True)
        inst_inv_params = normalize_str_mapping(
            self.group_invariant_params, name=f"{step_label} group_invariant_params", deduplicate=True
        )

        self._name: str = valid_name
        self._model: VettingModel = model
        self._column_spec: ColumnSpec = col_spec
        self._action: VettingAction = action  # type: ignore[assignment]
        self._min_score: int | float | None = parsed_min
        self._feature_columns: tuple[str, ...] = feat_cols
        self.reads = inst_reads
        self.reads_columns = inst_reads_cols
        self.params = inst_params
        self.group_invariant_params = inst_inv_params

    @property
    def name(self) -> str:
        """Return the survey-wide step identifier keying this step's draw streams."""
        return self._name

    @property
    def model(self) -> VettingModel:
        """Return the bound :class:`VettingModel`."""
        return self._model

    @property
    def column(self) -> str:
        """Return the output column name written onto ``detections``."""
        return self._column_spec.name

    @property
    def column_spec(self) -> ColumnSpec:
        """Return the validated ``ColumnSpec`` declared for this step's output column."""
        return self._column_spec

    @property
    def action(self) -> VettingAction:
        """Return the step action (``'filter'`` or ``'record'``)."""
        return self._action

    @property
    def min_score(self) -> int | float | None:
        """Return the inclusive numeric filter threshold, or ``None``."""
        return self._min_score

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return the detection columns extracted by default :meth:`extract_features`."""
        return self._feature_columns

    def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
        """Extract per-detection model input features from ``detections`` and ``work``.

        Subclasses receive a read-only step-scoped workspace view ``work`` permitting
        access only to products in ``self.reads`` (never ``work["detections"]``) and a
        copy of the surviving ``detections`` DataFrame indexed by
        ``RangeIndex(len(detections))``. Returned DataFrames must preserve integer-dtype
        positional alignment with ``detections.index``.

        Parameters
        ----------
        work : Workspace-like read-only view
            Step-scoped read-only workspace view exposing visit/survey context and
            declared auxiliary products.
        detections : pandas.DataFrame
            Surviving detection rows indexed by ``RangeIndex(len(detections))``.

        Returns
        -------
        pandas.DataFrame
            Feature DataFrame of length ``len(detections)`` aligned with ``detections.index``.
        """
        if not self._feature_columns:
            return pd.DataFrame(index=detections.index.copy())
        missing = [c for c in self._feature_columns if c not in detections.columns]
        if missing:
            raise ValueError(
                f"VettingStep {self._name!r} is missing required detection feature columns: {missing}."
            )
        return detections.loc[:, list(self._feature_columns)].copy(deep=True)

    def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
        """Compute the boolean keep mask for detections when ``action == 'filter'``.

        Boolean outputs keep ``True``; integer outputs compare non-null values exactly
        against ``min_score`` (or ``math.ceil(min_score)`` for float thresholds) with
        no float64 rounding or overflow; floating outputs keep finite values
        ``>= min_score``.

        Parameters
        ----------
        values : pandas.Series
            Validated, coerced step output Series aligned with ``detections.index``.
        detections : pandas.DataFrame
            Active detection table (including the newly attached step output column).

        Returns
        -------
        numpy.ndarray of bool
            1D boolean mask of length ``len(values)`` where ``True`` marks surviving rows.
        """
        dtype = self._column_spec.dtype
        if pd.api.types.is_bool_dtype(dtype):
            return np.ascontiguousarray(values.fillna(False).to_numpy(dtype=np.bool_), dtype=np.bool_)

        if self._min_score is None:
            raise ValueError(
                f"VettingStep {self._name!r} default filter_mask requires min_score for numeric "
                f"output dtype {dtype!r}."
            )
        if pd.api.types.is_integer_dtype(dtype):
            min_int = self._min_score if isinstance(self._min_score, int) else math.ceil(self._min_score)
            np_dt = np.dtype(
                dtype.pyarrow_dtype.to_pandas_dtype()
                if isinstance(dtype, pd.ArrowDtype)
                else getattr(dtype, "numpy_dtype", dtype)
            )
            info = np.iinfo(np_dt)
            if min_int > int(info.max):
                return np.zeros(len(values), dtype=np.bool_)
            notna = values.notna().to_numpy(dtype=np.bool_)
            if min_int <= int(info.min) or not bool(np.any(notna)):
                return np.ascontiguousarray(notna, dtype=np.bool_)
            out = np.zeros(len(values), dtype=np.bool_)
            out[notna] = values.loc[notna].to_numpy(dtype=np_dt) >= np_dt.type(min_int)
            return out

        arr = values.to_numpy(dtype=np.float64, na_value=np.nan)
        return np.asarray(np.isfinite(arr) & (arr >= float(self._min_score)), dtype=np.bool_)

    def can_run_batch(self, ctx: BatchContext) -> bool:
        """Return whether this step safely supports multi-scene, multi-visit batch evaluation.

        Parameters
        ----------
        ctx : BatchContext
            Read-only batch execution context for the current chunk.

        Returns
        -------
        bool
            ``True`` iff the bound model supports batch evaluation and MRO overrides of
            ``extract_features`` and ``filter_mask`` are matched by batch counterparts.
        """
        _ = ctx
        if not self._model.can_run_batch():
            return False
        cls = type(self)
        ext_owner = _method_owner(cls, "extract_features")
        ext_batch_owner = _method_owner(cls, "extract_features_batch")
        if ext_owner is None or ext_batch_owner is None or not issubclass(ext_batch_owner, ext_owner):
            return False
        flt_owner = _method_owner(cls, "filter_mask")
        flt_batch_owner = _method_owner(cls, "filter_mask_batch")
        return (
            flt_owner is not None and flt_batch_owner is not None and issubclass(flt_batch_owner, flt_owner)
        )

    def extract_features_batch(
        self,
        batch: _StepBatchWorkspaceView,
        detections: pd.DataFrame,
    ) -> pd.DataFrame:
        """Extract per-detection model input features across a multi-scene, multi-visit batch.

        Parameters
        ----------
        batch : _StepBatchWorkspaceView
            Step-scoped read-only batch workspace view exposing ``context``, survey metadata,
            ``component_for_rows`` (when ``'components'`` is declared in ``reads``), and
            declared auxiliary products.
        detections : pandas.DataFrame
            Surviving detection rows indexed by ``RangeIndex(len(detections))``.

        Returns
        -------
        pandas.DataFrame
            Feature DataFrame of length ``len(detections)`` aligned with ``detections.index``.
        """
        return VettingStep.extract_features(self, batch, detections)

    def filter_mask_batch(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
        """Compute the boolean keep mask across a multi-visit batch when ``action == 'filter'``.

        Parameters
        ----------
        values : pandas.Series
            Validated, coerced step output Series aligned with ``detections.index``.
        detections : pandas.DataFrame
            Active detection table (including the newly attached step output column).

        Returns
        -------
        numpy.ndarray of bool
            1D boolean mask of length ``len(values)`` where ``True`` marks surviving rows.
        """
        return self.filter_mask(values, detections)

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Delegate compatibility validation to the bound :class:`VettingModel`.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.
        output_path : pathlib.Path, optional
            Output directory when writing files, or ``None`` for in-memory runs.
        group_cols : mapping of str to str, optional
            Resolved per-class ``group_cols`` mapping for the run.
        class_labels : sequence of str, optional
            Active class labels present in the run's simulation inputs.
        """
        self._model.check_compatibility(
            survey_info,
            stamp_size=stamp_size,
            output_path=output_path,
            group_cols=group_cols,
            class_labels=class_labels,
        )

    def __repr__(self) -> str:
        """Return an unambiguous string representation of this vetting step."""
        return (
            f"{self.__class__.__name__}(name={self._name!r}, column={self.column!r}, "
            f"action={self._action!r}, min_score={self._min_score!r}, model={self._model!r})"
        )


def _step_view_read(
    source: Workspace | BatchWorkspace,
    name: str,
    *,
    step_name: str,
    allowed_reads: frozenset[str],
    method_label: str,
    source_label: str,
) -> Any:
    """Read a declared auxiliary product from ``source`` with read-only isolation for arrays/Series."""
    if name == "detections":
        raise WorkspaceAccessError(
            f"VettingStep {step_name!r} {method_label} cannot read {source_label}['detections']; "
            "read active detection rows from the 'detections' parameter instead."
        )
    if name not in allowed_reads:
        raise WorkspaceAccessError(
            f"VettingStep {step_name!r} attempted to read undeclared product {name!r}."
        )
    val = source[name]
    if isinstance(val, np.ndarray):
        view = val.view()
        view.flags.writeable = False
        return view
    if isinstance(val, pd.Series):
        return val.copy(deep=True)
    return val


class _StepWorkspaceView:
    """Read-only workspace proxy restricting a ``VettingStep`` to its own declared reads."""

    def __init__(self, work: Workspace, *, step_name: str, allowed_reads: frozenset[str]) -> None:
        """Bind a step-scoped read-only view over ``work``."""
        self._work = work
        self._step_name = step_name
        self._allowed_reads = allowed_reads

    @property
    def visit(self) -> Any:
        """Return the active visit context."""
        return self._work.visit

    @property
    def survey_info(self) -> SurveyInfo:
        """Return the active survey metadata."""
        return self._work.survey_info

    @property
    def sampler(self) -> KeyedSampler:
        """Return the survey keyed sampler."""
        return self._work.sampler

    @property
    def stamp_size(self) -> int:
        """Return the emulator stamp width in pixels."""
        return self._work.stamp_size

    @property
    def scene(self) -> Any:
        """Return the diagnostic scene context."""
        return self._work.scene

    @property
    def stage_dir(self) -> Path | None:
        """Return the auxiliary stage output directory, or ``None``."""
        return self._work.stage_dir

    def __getitem__(self, name: str) -> Any:
        """Read a declared auxiliary product (read-only view for arrays), rejecting ``'detections'``."""
        return _step_view_read(
            self._work,
            name,
            step_name=self._step_name,
            allowed_reads=self._allowed_reads,
            method_label="extract_features",
            source_label="work",
        )

    def __setitem__(self, name: str, value: Any) -> None:
        """Reject any workspace product write inside ``VettingStep.extract_features``."""
        raise WorkspaceAccessError(
            f"VettingStep {self._step_name!r} extract_features is read-only and cannot write "
            f"workspace product {name!r}."
        )

    def defer_payload(self, stage_key: str, row_ref: Any, payload: Any) -> None:
        """Reject deferred payload registration inside ``VettingStep.extract_features``."""
        raise WorkspaceAccessError(
            f"VettingStep {self._step_name!r} extract_features cannot register deferred payloads "
            f"({stage_key!r})."
        )

    def add_nested_rows(self, table_name: str, rows: Any) -> None:
        """Reject nested row appends inside ``VettingStep.extract_features``."""
        raise WorkspaceAccessError(
            f"VettingStep {self._step_name!r} extract_features cannot append nested rows to {table_name!r}."
        )


class _StepBatchWorkspaceView:
    """Read-only batch workspace proxy restricting a ``VettingStep`` to its own declared reads."""

    def __init__(
        self,
        batch: BatchWorkspace,
        *,
        step_name: str,
        allowed_reads: frozenset[str],
    ) -> None:
        """Bind a step-scoped read-only view over ``batch``."""
        self._batch = batch
        self._step_name = step_name
        self._allowed_reads = allowed_reads

    @property
    def context(self) -> BatchContext:
        """Return the read-only batch execution context."""
        return self._batch.context

    @property
    def survey_info(self) -> SurveyInfo:
        """Return the active survey metadata."""
        return self._batch.survey_info

    @property
    def sampler(self) -> KeyedSampler:
        """Return the survey keyed sampler."""
        return self._batch.sampler

    @property
    def stamp_size(self) -> int:
        """Return the emulator stamp width in pixels."""
        return self._batch.stamp_size

    @property
    def region(self) -> tuple[int, int]:
        """Return the active ``(order, pixel)`` region identifier."""
        return self._batch.region

    @property
    def stage_dir(self) -> Path | None:
        """Return the auxiliary stage output directory, or ``None``."""
        return self._batch.stage_dir

    def __getitem__(self, name: str) -> Any:
        """Read a declared auxiliary product (read-only view for arrays), rejecting ``'detections'``."""
        return _step_view_read(
            self._batch,
            name,
            step_name=self._step_name,
            allowed_reads=self._allowed_reads,
            method_label="extract_features_batch",
            source_label="batch",
        )

    def component_for_rows(
        self, scene_id: ArrayLike, obs_idx: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Look up ``(comp_ra, comp_dec, comp_flux)`` when ``'components'`` is declared in ``reads``."""
        if "components" not in self._allowed_reads:
            raise WorkspaceAccessError(
                f"VettingStep {self._step_name!r} attempted to call component_for_rows without "
                "declaring 'components' in reads."
            )
        return self._batch.component_for_rows(scene_id, obs_idx)

    def __setitem__(self, name: str, value: Any) -> None:
        """Reject any batch workspace product write inside ``VettingStep.extract_features_batch``."""
        raise WorkspaceAccessError(
            f"VettingStep {self._step_name!r} extract_features_batch is read-only and cannot write "
            f"workspace product {name!r}."
        )


def _check_draw_key_columns_structure(det_df: pd.DataFrame) -> Literal["tabular", "image", "none"]:
    """Validate detection draw-key column presence and reject mixed or partial key families."""
    tab_present = [col for col in _TABULAR_DRAW_KEY_COLUMNS if col in det_df.columns]
    img_present = [col for col in _IMAGE_DRAW_KEY_COLS if col in det_df.columns]
    if tab_present and img_present:
        raise ValueError(
            "Detections table cannot contain both tabular (_draw_cell_*) and image (_peak_px_*) "
            "draw-key columns."
        )
    if 0 < len(tab_present) < len(_TABULAR_DRAW_KEY_COLUMNS):
        missing = [col for col in _TABULAR_DRAW_KEY_COLUMNS if col not in det_df.columns]
        raise ValueError(f"Detections table has partial tabular draw-key columns; missing {missing}.")
    if 0 < len(img_present) < len(_IMAGE_DRAW_KEY_COLS):
        missing = [col for col in _IMAGE_DRAW_KEY_COLS if col not in det_df.columns]
        raise ValueError(f"Detections table has partial image draw-key columns; missing {missing}.")
    return "tabular" if tab_present else ("image" if img_present else "none")


def _extract_detection_draw_keys(
    det_df: pd.DataFrame,
    *,
    work: Workspace,
    key_mode: Literal["tabular", "image", "none"],
) -> tuple[NDArray[np.int64], ...]:
    """Extract, validate, or derive per-scene-visit integer draw keys for ``det_df``."""
    if key_mode == "image":
        px_i, px_j = (
            series_to_int64(det_df[col], name=f"Detections draw-key column {col!r}")
            for col in _IMAGE_DRAW_KEY_COLS
        )
        _validate_unique_draw_keys((px_i, px_j), label="(_peak_px_i, _peak_px_j)")
        return (px_i, px_j)

    visit = work.visit
    assert visit is not None
    ci, cj, slot, derived = _resolve_tabular_draw_keys(
        det_df,
        sampler=work.sampler,
        obs_idx=visit.obs_idx,
        psf_sigma=visit.psf_sigma,
        context="VettingStage",
    )
    if derived:
        det_df["_draw_cell_i"] = ci
        det_df["_draw_cell_j"] = cj
        det_df["_draw_slot"] = slot
    return (ci, cj, slot)


def _extract_detection_draw_keys_batch(
    det_df: pd.DataFrame,
    *,
    batch: BatchWorkspace,
    scene_slots: NDArray[np.int64],
    obs_idx: NDArray[np.int64],
    key_mode: Literal["tabular", "image", "none"],
) -> tuple[NDArray[np.int64], ...]:
    """Extract, validate, or derive integer draw keys scoped strictly per ``(scene_id, obs_idx)``."""
    ctx = batch.context
    if key_mode == "image":
        px_i, px_j = (
            series_to_int64(det_df[col], name=f"Detections draw-key column {col!r}")
            for col in _IMAGE_DRAW_KEY_COLS
        )
        if _has_duplicate_scene_obs(scene_slots, obs_idx, ctx._obs_stride):
            _validate_unique_draw_keys((scene_slots, obs_idx, px_i, px_j), label="(_peak_px_i, _peak_px_j)")
        return (px_i, px_j)

    psf_sigma: NDArray[np.float64] | None = None
    if key_mode == "none":
        _, _, psf_sigma = ctx.visit_metadata(obs_idx)
    ci, cj, slot, derived, _ = _resolve_tabular_draw_keys_batch(
        det_df,
        scene_slots=scene_slots,
        obs_idx=obs_idx,
        obs_stride=ctx._obs_stride,
        psf_sigma=psf_sigma,
        sampler=batch.sampler,
        context="VettingStage",
    )
    if derived:
        det_df["_draw_cell_i"] = ci
        det_df["_draw_cell_j"] = cj
        det_df["_draw_slot"] = slot
    return (ci, cj, slot)


class VettingStage(BaseVettingStage):
    """Per-visit vetting stage executing an ordered sequence of :class:`VettingStep` objects.

    Aggregates step product reads, intra-stage-chained ``reads_columns``, stage-added
    ``ColumnSpec`` declarations, ``params``, and ``group_invariant_params`` into fixed
    ``Stage`` attributes validated by :class:`~emulynx.pipeline_emulator.PipelineEmulator`.

    Each detection's random draw is keyed strictly by its visit geometry key
    (``(_draw_cell_i, _draw_cell_j, _draw_slot)`` in the tabular path or
    ``(_peak_px_i, _peak_px_j)`` in the image path) and the step's ``name``, so
    adding, removing, or reordering steps—or dropping sibling detections—never alters
    an unaffected detection's draws. Keyless custom detections derive and persist
    tabular keys on each non-empty visit in the first non-empty ``VettingStage``.

    Parameters
    ----------
    steps : sequence of VettingStep, optional
        Ordered sequence of vetting steps applied sequentially to surviving detections
        (defaults to an empty tuple, acting as a no-op stage).
    """

    def __init__(self, steps: Sequence[VettingStep] = ()) -> None:
        if isinstance(steps, str | bytes | bytearray) or not isinstance(steps, Sequence):
            raise TypeError("VettingStage requires a sequence of VettingStep instances.")
        steps_tuple = tuple(steps)
        for idx, step in enumerate(steps_tuple):
            if not isinstance(step, VettingStep):
                raise TypeError(
                    f"VettingStage step at index {idx} must be a VettingStep instance, "
                    f"got {type(step).__name__}."
                )

        seen_names: set[str] = set()
        seen_cols: set[str] = set()
        merged_reads: list[str] = ["detections"]
        step_allowed_reads: list[frozenset[str]] = []
        merged_reads_cols: dict[str, list[str]] = {}
        produced_det_cols: set[str] = set()
        merged_params: dict[str, list[str]] = {}
        merged_inv: dict[str, list[str]] = {}

        for step in steps_tuple:
            if step.name in seen_names:
                raise ValueError(f"Duplicate VettingStep name {step.name!r} inside VettingStage.")
            seen_names.add(step.name)
            if step.column in seen_cols:
                raise ValueError(f"Duplicate VettingStep output column {step.column!r} inside VettingStage.")
            seen_cols.add(step.column)

            step_label = f"VettingStep {step.name!r}"
            s_reads = normalize_str_tuple(step.reads, name=f"{step_label} reads", deduplicate=True)
            step_allowed_reads.append(frozenset(prod for prod in s_reads if prod != "detections"))
            merged_reads.extend(s_reads)

            s_reads_cols = normalize_str_mapping(
                step.reads_columns, name=f"{step_label} reads_columns", deduplicate=True
            )
            if type(step).extract_features is VettingStep.extract_features and step.feature_columns:
                det_cols = tuple(dict.fromkeys((*s_reads_cols.get("detections", ()), *step.feature_columns)))
                s_reads_cols = {**s_reads_cols, "detections": det_cols}
            step_readable = {"detections", *s_reads}
            for prod in s_reads_cols:
                if prod == "history":
                    raise ValueError(
                        f"{step_label} cannot declare reads_columns on container product 'history'; "
                        "declare column requirements on 'detections' instead."
                    )
                if prod not in step_readable:
                    raise ValueError(
                        f"{step_label} declares reads_columns for product {prod!r}, which is not "
                        "in its 'reads'."
                    )
            _merge_str_mapping(merged_reads_cols, s_reads_cols, skip_detections=produced_det_cols)
            _merge_str_mapping(
                merged_params,
                normalize_str_mapping(step.params, name=f"{step_label} params", deduplicate=True),
            )
            _merge_str_mapping(
                merged_inv,
                normalize_str_mapping(
                    step.group_invariant_params,
                    name=f"{step_label} group_invariant_params",
                    deduplicate=True,
                ),
            )
            produced_det_cols.add(step.column)

        empty_index = pd.RangeIndex(0)
        self._steps: tuple[VettingStep, ...] = steps_tuple
        self._step_allowed_reads: tuple[frozenset[str], ...] = tuple(step_allowed_reads)
        self._empty_step_cols: tuple[tuple[str, pd.Series], ...] = tuple(
            (step.column, coerce_column_to_dtype([], step.column_spec.dtype, index=empty_index))
            for step in steps_tuple
        )
        self.reads = tuple(dict.fromkeys(merged_reads))
        self.writes = ("detections",)
        self.provides_columns = {}
        self.columns = tuple(step.column_spec for step in steps_tuple)
        self.reads_columns = {prod: tuple(cols) for prod, cols in merged_reads_cols.items()}
        self.params = {cls_k: tuple(pats) for cls_k, pats in merged_params.items()}
        self.group_invariant_params = {cls_k: tuple(pats) for cls_k, pats in merged_inv.items()}

    @property
    def steps(self) -> tuple[VettingStep, ...]:
        """Return the immutable tuple of ordered vetting steps."""
        return self._steps

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Validate ``survey_info`` and delegate compatibility checks to every step.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata, observation table, passbands, and noise model.
        stamp_size : int, optional
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.
        output_path : pathlib.Path, optional
            Output directory when writing files, or ``None`` for in-memory runs.
        group_cols : mapping of str to str, optional
            Resolved per-class ``group_cols`` mapping for the run.
        class_labels : sequence of str, optional
            Active class labels present in the run's simulation inputs.
        """
        if not isinstance(survey_info, SurveyInfo):
            raise CompatibilityError(
                f"VettingStage requires a SurveyInfo instance, got {type(survey_info).__name__}."
            )
        for step in self._steps:
            step.check_compatibility(
                survey_info,
                stamp_size=stamp_size,
                output_path=output_path,
                group_cols=group_cols,
                class_labels=class_labels,
            )

    def can_run_batch(self, ctx: BatchContext) -> bool:
        """Return whether this stage and all configured steps support batch evaluation.

        Parameters
        ----------
        ctx : BatchContext
            Read-only batch execution context for the current chunk.

        Returns
        -------
        bool
            ``True`` iff this stage class supports batch execution and every configured
            :class:`VettingStep` returns ``True`` from :meth:`VettingStep.can_run_batch`.
        """
        return super().can_run_batch(ctx) and all(step.can_run_batch(ctx) for step in self._steps)

    def _attach_empty_step_columns(self, df: pd.DataFrame, start_idx: int = 0) -> None:
        """Attach typed zero-row Series for steps from ``start_idx`` onward onto an empty DataFrame."""
        for col, empty_ser in self._empty_step_cols[start_idx:]:
            df[col] = empty_ser.copy(deep=True)

    @staticmethod
    def _validate_extracted_features(
        features: Any,
        det_df: pd.DataFrame,
        step: VettingStep,
        *,
        method_label: str,
    ) -> pd.DataFrame:
        """Validate shape, index alignment, and required columns returned by a feature extractor."""
        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                f"VettingStep {step.name!r} {method_label} must return a pandas.DataFrame, "
                f"got {type(features).__name__}."
            )
        if len(features) != len(det_df):
            raise ValueError(
                f"VettingStep {step.name!r} {method_label} returned {len(features)} rows, "
                f"expected {len(det_df)}."
            )
        if not _indexes_match(features.index, det_df.index):
            raise ValueError(
                f"VettingStep {step.name!r} {method_label} returned DataFrame with mismatched index "
                "(must preserve detections.index positionally)."
            )
        missing_req = [col for col in step.model.required_features if col not in features.columns]
        if missing_req:
            raise ValueError(
                f"VettingStep {step.name!r} {method_label} omitted model.required_features: {missing_req}."
            )
        return features

    def _extract_and_validate_step_features(
        self,
        source: Workspace | BatchWorkspace,
        det_df: pd.DataFrame,
        step_idx: int,
        *,
        is_batch: bool,
    ) -> pd.DataFrame:
        """Extract loop or batch features for step ``step_idx`` via a read-only view and validate."""
        step = self._steps[step_idx]
        allowed = self._step_allowed_reads[step_idx]
        if is_batch:
            assert isinstance(source, BatchWorkspace)
            step_view: Any = _StepBatchWorkspaceView(source, step_name=step.name, allowed_reads=allowed)
            is_default = type(step).extract_features_batch is VettingStep.extract_features_batch
            det_arg = det_df if is_default else det_df.copy(deep=True)
            features = step.extract_features_batch(step_view, det_arg)
            method_label = "extract_features_batch"
        else:
            assert isinstance(source, Workspace)
            step_view = _StepWorkspaceView(source, step_name=step.name, allowed_reads=allowed)
            is_default = type(step).extract_features is VettingStep.extract_features
            det_arg = det_df if is_default else det_df.copy(deep=True)
            features = step.extract_features(step_view, det_arg)
            method_label = "extract_features"
        return self._validate_extracted_features(features, det_df, step, method_label=method_label)

    def _prepare_detections(
        self, detections: Any, *, source_name: str
    ) -> tuple[pd.DataFrame, Literal["tabular", "image", "none"]]:
        """Validate ``detections`` container, draw-key structure, and output-column collisions."""
        if detections is None:
            detections = empty_detections_frame()
        elif not isinstance(detections, pd.DataFrame):
            raise TypeError(
                f"{source_name}['detections'] must be a pandas.DataFrame or None, "
                f"got {type(detections).__name__}."
            )
        key_mode = _check_draw_key_columns_structure(detections)
        for step in self._steps:
            if step.column in detections.columns:
                raise ValueError(
                    f"VettingStep {step.name!r} output column {step.column!r} already exists on detections."
                )
        det_df = detections.copy(deep=True)
        if not has_default_range_index(det_df.index):
            det_df = det_df.reset_index(drop=True)
        return det_df, key_mode

    def _run_vetting_steps(
        self,
        det_df: pd.DataFrame,
        cur_draws: DetectionDraws,
        *,
        source: Workspace | BatchWorkspace,
        is_batch: bool,
    ) -> pd.DataFrame:
        """Execute all configured vetting steps sequentially on ``det_df`` in loop or batch mode."""
        for step_idx, step in enumerate(self._steps):
            if len(det_df) == 0:
                self._attach_empty_step_columns(det_df, step_idx)
                break

            features = self._extract_and_validate_step_features(source, det_df, step_idx, is_batch=is_batch)
            step_draws = cur_draws.with_step_name(step.name)
            raw_values = (
                step.model.evaluate_batch(features, step_draws)
                if is_batch
                else step.model.evaluate(features, step_draws)
            )
            typed_series = _coerce_step_output(
                raw_values, expected_index=det_df.index, spec=step.column_spec, step_name=step.name
            )
            det_df[step.column] = typed_series

            if step.action != "filter":
                continue
            filter_fn = step.filter_mask_batch if is_batch else step.filter_mask
            is_default_filter = (
                type(step).filter_mask_batch is VettingStep.filter_mask_batch
                if is_batch
                else type(step).filter_mask is VettingStep.filter_mask
            )
            if is_default_filter:
                keep_raw = filter_fn(typed_series, det_df)
            else:
                det_copy = det_df.copy(deep=True)
                keep_raw = filter_fn(det_copy[step.column].copy(deep=True), det_copy)

            keep_mask = _validate_filter_mask(keep_raw, expected_index=det_df.index, step_name=step.name)
            if bool(keep_mask.all()):
                continue
            if not bool(keep_mask.any()):
                det_df = det_df.take([]).reset_index(drop=True)
                continue
            det_df = det_df.loc[keep_mask].reset_index(drop=True)
            if step_idx + 1 < len(self._steps):
                cur_draws = cur_draws.slice(keep_mask)
        return det_df

    def run(self, work: Workspace) -> None:
        """Score and optionally filter ``work["detections"]`` through all vetting steps.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections`` and visit context.
        """
        visit = work.visit
        if visit is None:
            raise CompatibilityError("VettingStage requires an active visit context (work.visit is None).")

        det_df, key_mode = self._prepare_detections(work["detections"], source_name="work")
        if len(det_df) == 0:
            self._attach_empty_step_columns(det_df)
            work["detections"] = det_df
            return
        if not self._steps:
            work["detections"] = det_df
            return

        key_coords = _extract_detection_draw_keys(det_df, work=work, key_mode=key_mode)
        cur_draws = DetectionDraws(
            work.sampler,
            step_name=self._steps[0].name,
            obs_idx=visit.obs_idx,
            key_coords=key_coords,
        )
        work["detections"] = self._run_vetting_steps(det_df, cur_draws, source=work, is_batch=False)

    def run_batch(self, batch: BatchWorkspace) -> None:
        """Score and optionally filter ``batch["detections"]`` across all scenes and visits.

        Parameters
        ----------
        batch : BatchWorkspace
            Guarded multi-scene, multi-visit batch workspace containing ``detections``
            and any step-declared auxiliary products.
        """
        det_df, key_mode = self._prepare_detections(batch["detections"], source_name="batch")
        if len(det_df) == 0:
            self._attach_empty_step_columns(det_df)
            batch["detections"] = det_df
            return
        if not self._steps:
            batch["detections"] = det_df
            return

        det_sids = series_to_int64(det_df["scene_id"], name="Detections column 'scene_id'")
        det_obs = series_to_int64(det_df["obs_idx"], name="Detections column 'obs_idx'")
        det_slots = batch.context._scene_slots(det_sids)
        key_coords = _extract_detection_draw_keys_batch(
            det_df,
            batch=batch,
            scene_slots=det_slots,
            obs_idx=det_obs,
            key_mode=key_mode,
        )
        cur_draws = DetectionDraws(
            batch.sampler,
            step_name=self._steps[0].name,
            obs_idx=det_obs,
            key_coords=key_coords,
        )
        batch["detections"] = self._run_vetting_steps(det_df, cur_draws, source=batch, is_batch=True)
