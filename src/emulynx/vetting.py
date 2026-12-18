"""Survey-neutral per-visit detection vetting framework and constant vetting model."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    coerce_int64_array,
    normalize_str_mapping,
    normalize_str_tuple,
    require_float,
    require_nonempty_str,
    series_to_int64,
)
from .exceptions import CompatibilityError, WorkspaceAccessError
from .sampler import (
    _TABULAR_DRAW_KEY_COLUMNS,
    KeyedSampler,
    _resolve_tabular_draw_keys,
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

    The three primitive accessors :meth:`uniform`, :meth:`normal`, and :meth:`seeds`
    are domain-separated by primitive kind and therefore mutually independent even when
    called with the default ``subkey=None``. Models requiring multiple independent draws
    of the same primitive should pass distinct ``subkey`` strings or seed local
    per-detection generators from :meth:`seeds`.

    Parameters
    ----------
    sampler : KeyedSampler
        Survey keyed sampler supplying deterministic hashed draws.
    step_name : str
        Non-empty vetting step identifier (no leading/trailing whitespace) mixed into
        every draw stream.
    obs_idx : int or 1D array-like of int
        Non-negative visit row index (scalar for a single visit, or 1D array matching
        the length of ``key_coords`` for multi-visit batches).
    key_coords : sequence of 1D array-like of int
        Non-empty sequence of equal-length 1D signed ``int64`` key coordinate arrays
        (e.g., ``(cell_i, cell_j, slot)`` or ``(px_i, px_j)``). Negative spatial
        coordinates are permitted.

    Raises
    ------
    TypeError
        If ``sampler`` is not a ``KeyedSampler``, ``key_coords`` is not a non-string
        sequence, or ``obs_idx`` / ``key_coords`` contain booleans or non-integers.
    OverflowError
        If ``obs_idx`` or any coordinate lies outside signed ``int64`` range.
    ValueError
        If ``step_name`` is invalid, ``key_coords`` is empty or has mismatched/non-1D
        shapes, ``obs_idx`` is negative or has mismatched length, or any entry is null.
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
        """Return the number of detections represented by this handle.

        Returns
        -------
        int
            Detection count ``N >= 0``.
        """
        return self._n

    @property
    def step_name(self) -> str:
        """Return the bound vetting step identifier.

        Returns
        -------
        str
            Non-empty step identifier mixed into all draw streams.
        """
        return self._step_name

    @property
    def sampler(self) -> KeyedSampler:
        """Return the underlying survey :class:`~emulynx.sampler.KeyedSampler`.

        Returns
        -------
        KeyedSampler
            Underlying stateless keyed sampler.
        """
        return self._sampler

    @property
    def obs_idx(self) -> int | NDArray[np.int64]:
        """Return the bound scalar visit index or read-only 1D ``int64`` visit-index array.

        Returns
        -------
        int or numpy.ndarray of int64
            Scalar visit index (single-visit mode) or read-only 1D ``int64`` array
            of length ``N`` (multi-visit batch mode).
        """
        return self._obs_idx

    @property
    def key_coords(self) -> tuple[NDArray[np.int64], ...]:
        """Return the read-only 1D ``int64`` key coordinate arrays.

        Returns
        -------
        tuple of numpy.ndarray of int64
            Read-only owned 1D ``int64`` arrays of per-detection integer coordinates.
        """
        return self._key_coords

    def uniform(self, subkey: str | None = None) -> NDArray[np.float64]:
        """Draw independent per-detection ``Uniform[0, 1)`` variates.

        Parameters
        ----------
        subkey : str, optional
            Optional non-empty stream discriminator (no leading/trailing whitespace)
            for models needing multiple independent uniform draws per detection.

        Returns
        -------
        numpy.ndarray of float64
            1D array of shape ``(len(self),)`` with values strictly in ``[0.0, 1.0)``.

        Raises
        ------
        ValueError
            If ``subkey`` is provided and is non-string, empty, or has leading/trailing
            whitespace.
        """
        draw_name = _format_vetting_draw_name(self._step_name, kind="u", subkey=subkey)
        return self._sampler._uniform(draw_name, self._obs_idx, *self._key_coords)

    def normal(self, subkey: str | None = None) -> NDArray[np.float64]:
        """Draw independent per-detection standard normal ``N(0, 1)`` variates.

        Parameters
        ----------
        subkey : str, optional
            Optional non-empty stream discriminator (no leading/trailing whitespace)
            for models needing multiple independent normal draws per detection.

        Returns
        -------
        numpy.ndarray of float64
            1D array of shape ``(len(self),)`` of finite standard normal variates.

        Raises
        ------
        ValueError
            If ``subkey`` is provided and is non-string, empty, or has leading/trailing
            whitespace.
        """
        draw_name = _format_vetting_draw_name(self._step_name, kind="n", subkey=subkey)
        return self._sampler._normal(draw_name, self._obs_idx, *self._key_coords)

    def seeds(self, subkey: str | None = None) -> NDArray[np.uint64]:
        """Draw independent per-detection 64-bit unsigned integer seeds.

        Parameters
        ----------
        subkey : str, optional
            Optional non-empty stream discriminator (no leading/trailing whitespace)
            for models needing multiple independent seed streams per detection.

        Returns
        -------
        numpy.ndarray of uint64
            1D array of shape ``(len(self),)`` of deterministic ``uint64`` seeds.

        Raises
        ------
        ValueError
            If ``subkey`` is provided and is non-string, empty, or has leading/trailing
            whitespace.
        """
        draw_name = _format_vetting_draw_name(self._step_name, kind="s", subkey=subkey)
        return self._sampler._seeds(draw_name, self._obs_idx, *self._key_coords)

    def with_step_name(self, step_name: str) -> DetectionDraws:
        """Return a new ``DetectionDraws`` sharing frozen keys but bound to ``step_name``.

        Parameters
        ----------
        step_name : str
            Non-empty vetting step identifier (no leading/trailing whitespace).

        Returns
        -------
        DetectionDraws
            New immutable handle bound to ``step_name`` with identical keys.

        Raises
        ------
        ValueError
            If ``step_name`` is non-string, empty, or has leading/trailing whitespace.
        """
        valid_step = _validate_step_identifier(step_name, label="step_name")
        return type(self)._from_frozen(
            self._sampler,
            step_name=valid_step,
            obs_idx=self._obs_idx,
            key_coords=self._key_coords,
            n=self._n,
        )

    def _check_bool_mask(self, mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """Validate 1D boolean mask length matches ``len(self)``."""
        if mask.shape != (self._n,):
            raise ValueError(f"Boolean selector length ({mask.shape[0]}) must match len(self) ({self._n}).")
        return mask

    def _normalize_slice_selector(self, selector: ArrayLike) -> NDArray[np.bool_] | NDArray[np.int64]:
        """Validate ``selector`` into a 1D boolean mask or bounded non-negative ``int64`` indices."""
        if isinstance(selector, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
            ser = selector if isinstance(selector, pd.Series) else pd.Series(selector)
            if pd.api.types.is_bool_dtype(ser.dtype):
                if bool(ser.isna().any()):
                    raise ValueError("selector cannot contain null values.")
                return self._check_bool_mask(ser.to_numpy(dtype=np.bool_))
            if ser.dtype == object:
                items = ser.tolist()
                if items and all(isinstance(v, bool | np.bool_) for v in items):
                    return self._check_bool_mask(np.array(items, dtype=np.bool_))
        elif isinstance(selector, list | tuple):
            if selector and all(isinstance(v, bool | np.bool_) for v in selector):
                return self._check_bool_mask(np.array(selector, dtype=np.bool_))
        elif isinstance(selector, np.ndarray):
            if selector.ndim != 1:
                raise ValueError(f"selector must be 1D, got shape {selector.shape}.")
            if selector.dtype == np.bool_:
                return self._check_bool_mask(selector)
            if selector.dtype == object:
                items = selector.tolist()
                if items and all(isinstance(v, bool | np.bool_) for v in items):
                    return self._check_bool_mask(np.array(items, dtype=np.bool_))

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
            Either a 1D boolean mask of length ``len(self)`` or a 1D sequence/array of
            non-negative integer positional indices in ``[0, len(self))`` (negative
            wraparound indices are rejected).

        Returns
        -------
        DetectionDraws
            New immutable handle backed by sliced read-only coordinate arrays.

        Raises
        ------
        TypeError
            If ``selector`` is a string/bytes or contains floats or mixed bool/int entries.
        ValueError
            If ``selector`` is not 1D, contains nulls, a boolean mask has wrong length,
            or any integer index lies outside ``[0, len(self))``.
        OverflowError
            If an integer selector contains values outside signed ``int64`` range.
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
    draw all randomness exclusively through the ``draws`` argument of :meth:`evaluate`,
    and evaluate each detection row independently of row order and sibling rows.
    """

    @property
    @abstractmethod
    def output_dtype(self) -> Any:
        """Return the normalized output dtype produced by :meth:`evaluate`.

        Returns
        -------
        Any
            Output dtype normalized via :func:`~emulynx.workspace.normalize_output_dtype`
            (e.g., ``np.dtype(np.float64)`` or ``pd.BooleanDtype()``).
        """

    @property
    def required_features(self) -> tuple[str, ...]:
        """Return feature column names required in ``features`` passed to :meth:`evaluate`.

        Returns
        -------
        tuple of str
            Ordered required feature column names (empty by default).
        """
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
            Immutable per-detection keyed draw handle bound to the active vetting step.

        Returns
        -------
        pandas.Series or numpy.ndarray
            1D output of length ``len(draws)`` matching :attr:`output_dtype`. If a
            ``pandas.Series`` is returned, its index must equal ``features.index``.
        """


class ConstantVettingModel(VettingModel):
    """Vetting model emitting either a constant finite score or keyed Bernoulli booleans.

    Parameters
    ----------
    score : float, optional
        Constant finite scalar score [dimensionless] returned for every detection
        (defaults to ``1.0`` when both ``score`` and ``pass_rate`` are ``None``).
        Mutually exclusive with ``pass_rate``; booleans are rejected (use
        ``pass_rate=1.0`` or ``pass_rate=0.0`` for deterministic boolean outputs).
    pass_rate : float, optional
        Fixed Bernoulli pass probability in ``[0.0, 1.0]`` evaluated via
        ``draws.uniform() < pass_rate`` (yielding exact deterministic ``False`` at
        ``0.0`` and ``True`` at ``1.0``). Mutually exclusive with ``score``.

    Raises
    ------
    ValueError
        If both ``score`` and ``pass_rate`` are supplied, if either value is boolean,
        non-numeric, or non-finite, or if ``pass_rate`` lies outside ``[0.0, 1.0]``.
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
        """Return the constant scalar score, or ``None`` in ``pass_rate`` mode.

        Returns
        -------
        float or None
            Configured finite score, or ``None``.
        """
        return self._score

    @property
    def pass_rate(self) -> float | None:
        """Return the Bernoulli pass probability in ``[0.0, 1.0]``, or ``None`` in score mode.

        Returns
        -------
        float or None
            Configured pass probability, or ``None``.
        """
        return self._pass_rate

    @property
    def output_dtype(self) -> Any:
        """Return ``np.dtype(np.float64)`` in score mode or ``pd.BooleanDtype()`` in pass-rate mode.

        Returns
        -------
        numpy.dtype or pandas.BooleanDtype
            Normalized output dtype for this model.
        """
        if self._pass_rate is not None:
            return pd.BooleanDtype()
        return np.dtype(np.float64)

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
            Constant score array (score mode) or nullable boolean pass/fail Series
            preserving ``features.index`` (pass-rate mode).

        Raises
        ------
        TypeError
            If ``features`` is not a ``pandas.DataFrame`` or ``draws`` is not a
            ``DetectionDraws`` instance.
        ValueError
            If ``len(features) != len(draws)``.
        """
        if not isinstance(features, pd.DataFrame):
            raise TypeError(f"features must be a pandas.DataFrame, got {type(features).__name__}.")
        if not isinstance(draws, DetectionDraws):
            raise TypeError(f"draws must be a DetectionDraws instance, got {type(draws).__name__}.")
        n = len(draws)
        if len(features) != n:
            raise ValueError(f"features length ({len(features)}) must match len(draws) ({n}).")

        if self._pass_rate is not None:
            u = draws.uniform()
            return pd.Series(u < self._pass_rate, dtype=pd.BooleanDtype(), index=features.index)

        assert self._score is not None
        return np.full(n, self._score, dtype=np.float64)

    def __repr__(self) -> str:
        """Return an unambiguous string representation of this model.

        Returns
        -------
        str
            Representation showing either ``score=...`` or ``pass_rate=...``.
        """
        if self._pass_rate is not None:
            return f"ConstantVettingModel(pass_rate={self._pass_rate!r})"
        return f"ConstantVettingModel(score={self._score!r})"


def _is_boolean_output_dtype(dtype: Any) -> bool:
    """Return True if ``dtype`` is a nullable pandas or PyArrow boolean output dtype."""
    if isinstance(dtype, pd.BooleanDtype):
        return True
    return isinstance(dtype, pd.ArrowDtype) and bool(pa.types.is_boolean(dtype.pyarrow_dtype))


def _is_integer_output_dtype(dtype: Any) -> bool:
    """Return True if ``dtype`` is a non-boolean pandas, NumPy, or PyArrow integer dtype."""
    if isinstance(dtype, pd.ArrowDtype):
        return bool(pa.types.is_integer(dtype.pyarrow_dtype))
    return bool(pd.api.types.is_integer_dtype(dtype))


def _is_numeric_output_dtype(dtype: Any) -> bool:
    """Return True if ``dtype`` is a non-boolean real integer or floating output dtype."""
    if _is_integer_output_dtype(dtype):
        return True
    if isinstance(dtype, pd.ArrowDtype):
        return bool(pa.types.is_floating(dtype.pyarrow_dtype))
    return bool(pd.api.types.is_float_dtype(dtype))


def _integer_numpy_dtype(dtype: Any) -> np.dtype[Any]:
    """Return the underlying NumPy integer dtype for a pandas, Arrow, or NumPy integer dtype."""
    if isinstance(dtype, pd.ArrowDtype):
        return np.dtype(dtype.pyarrow_dtype.to_pandas_dtype())
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        return np.dtype(dtype.numpy_dtype)
    return np.dtype(dtype)


def _integer_dtype_bounds(dtype: Any) -> tuple[int, int]:
    """Return exact inclusive ``(min_val, max_val)`` integer bounds for ``dtype``."""
    info = np.iinfo(_integer_numpy_dtype(dtype))
    return int(info.min), int(info.max)


def _indexes_match(actual: pd.Index, expected: pd.Index) -> bool:
    """Return True if ``actual`` is an integer-dtype index equal to ``expected``."""
    return bool(pd.api.types.is_integer_dtype(actual.dtype) and actual.equals(expected))


def _validate_int_items(items: Sequence[Any], *, lo: int, hi: int, dtype: Any, step_name: str) -> None:
    """Validate that non-missing elements in ``items`` are strict integers within ``[lo, hi]``."""
    for item in items:
        if item is None or item is pd.NA:
            continue
        if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
            raise TypeError(f"VettingStep {step_name!r} declares integer output, got {type(item).__name__}.")
        ival = int(item)
        if ival < lo or ival > hi:
            raise OverflowError(
                f"VettingStep {step_name!r} integer value {ival} exceeds dtype {dtype} bounds [{lo}, {hi}]."
            )


def _validate_bool_mask_items(items: Sequence[Any], *, step_name: str) -> NDArray[np.bool_]:
    """Validate that every entry in ``items`` is a non-null Python or NumPy boolean."""
    for item in items:
        if not isinstance(item, bool | np.bool_):
            raise TypeError(
                f"VettingStep {step_name!r} filter_mask entries must be bool, got {type(item).__name__}."
            )
    return np.array(items, dtype=np.bool_)


def _check_1d_container(raw: Any, *, expected_index: pd.Index, label: str) -> None:
    """Validate 1D length and integer-dtype index alignment for a Series, ndarray, or sequence."""
    n_rows = len(expected_index)
    if isinstance(raw, pd.Series):
        if len(raw) != n_rows:
            raise ValueError(f"{label} length ({len(raw)}) != expected ({n_rows}).")
        if not _indexes_match(raw.index, expected_index):
            raise ValueError(f"{label} Series has mismatched index (must align with detections.index).")
    elif isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"{label} must be 1D, got shape {raw.shape}.")
        if raw.shape[0] != n_rows:
            raise ValueError(f"{label} length ({raw.shape[0]}) != expected ({n_rows}).")
    elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
        if len(raw) != n_rows:
            raise ValueError(f"{label} length ({len(raw)}) != expected ({n_rows}).")
    else:
        raise TypeError(f"{label} must be a 1D array, Series, or sequence, got {type(raw).__name__}.")


def _coerce_step_output(
    raw_values: Any,
    *,
    expected_index: pd.Index,
    spec: ColumnSpec,
    step_name: str,
) -> pd.Series:
    """Validate model output shape, index alignment, strict type/range safety, and coerce dtype."""
    _check_1d_container(raw_values, expected_index=expected_index, label=f"VettingStep {step_name!r} output")
    n_rows = len(expected_index)
    dtype = spec.dtype
    is_arr_or_ser = isinstance(raw_values, np.ndarray | pd.Series)

    if _is_boolean_output_dtype(dtype):
        fast_bool = (isinstance(raw_values, np.ndarray) and raw_values.dtype == np.bool_) or (
            isinstance(raw_values, pd.Series)
            and (raw_values.dtype == np.bool_ or _is_boolean_output_dtype(raw_values.dtype))
        )
        if not fast_bool:
            if is_arr_or_ser and raw_values.dtype != object:
                raise TypeError(
                    f"VettingStep {step_name!r} declares boolean output, got dtype {raw_values.dtype}."
                )
            items = raw_values.tolist() if is_arr_or_ser else raw_values
            for item in items:
                if item is not None and item is not pd.NA and not isinstance(item, bool | np.bool_):
                    raise TypeError(
                        f"VettingStep {step_name!r} declares boolean output, got {type(item).__name__}."
                    )
    elif _is_integer_output_dtype(dtype):
        lo, hi = _integer_dtype_bounds(dtype)
        if isinstance(raw_values, np.ndarray) and raw_values.dtype.kind in ("i", "u"):
            if n_rows > 0 and (int(np.min(raw_values)) < lo or int(np.max(raw_values)) > hi):
                raise OverflowError(
                    f"VettingStep {step_name!r} integer output exceeds dtype {dtype} bounds [{lo}, {hi}]."
                )
        elif isinstance(raw_values, pd.Series) and _is_integer_output_dtype(raw_values.dtype):
            valid = raw_values.dropna()
            if len(valid) > 0 and (int(valid.min()) < lo or int(valid.max()) > hi):
                raise OverflowError(
                    f"VettingStep {step_name!r} integer output exceeds dtype {dtype} bounds [{lo}, {hi}]."
                )
        else:
            if is_arr_or_ser and raw_values.dtype != object:
                raise TypeError(
                    f"VettingStep {step_name!r} declares integer output, got dtype {raw_values.dtype}."
                )
            items = raw_values.tolist() if is_arr_or_ser else raw_values
            _validate_int_items(items, lo=lo, hi=hi, dtype=dtype, step_name=step_name)
    elif _is_numeric_output_dtype(dtype):
        fast_num = (isinstance(raw_values, np.ndarray) and raw_values.dtype.kind in ("f", "i", "u")) or (
            isinstance(raw_values, pd.Series) and _is_numeric_output_dtype(raw_values.dtype)
        )
        if not fast_num:
            if is_arr_or_ser and raw_values.dtype != object:
                raise TypeError(
                    f"VettingStep {step_name!r} declares numeric float output, got dtype {raw_values.dtype}."
                )
            items = raw_values.tolist() if is_arr_or_ser else raw_values
            for item in items:
                if item is None or item is pd.NA:
                    continue
                if isinstance(item, bool | np.bool_) or not isinstance(
                    item, int | float | np.integer | np.floating
                ):
                    raise TypeError(
                        f"VettingStep {step_name!r} declares numeric float output, got {type(item).__name__}."
                    )

    return coerce_column_to_dtype(raw_values, dtype, index=expected_index)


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
        if bool(mask_raw.isna().any()):
            raise TypeError(f"VettingStep {step_name!r} filter_mask cannot contain null/NA values.")
        if pd.api.types.is_bool_dtype(mask_raw.dtype) or _is_boolean_output_dtype(mask_raw.dtype):
            return np.ascontiguousarray(mask_raw.to_numpy(dtype=np.bool_), dtype=np.bool_)
        if mask_raw.dtype != object:
            raise TypeError(
                f"VettingStep {step_name!r} filter_mask must be boolean, got Series dtype {mask_raw.dtype}."
            )
        return _validate_bool_mask_items(mask_raw.tolist(), step_name=step_name)
    if isinstance(mask_raw, np.ndarray):
        if mask_raw.dtype == np.bool_:
            return np.ascontiguousarray(mask_raw, dtype=np.bool_)
        if mask_raw.dtype != object:
            raise TypeError(
                f"VettingStep {step_name!r} filter_mask must have boolean dtype, got {mask_raw.dtype}."
            )
        return _validate_bool_mask_items(mask_raw.tolist(), step_name=step_name)
    return _validate_bool_mask_items(mask_raw, step_name=step_name)


class VettingStep:
    """Concrete base class and protocol for one ordered step inside ``VettingStage``.

    Each step pairs a stateless :class:`VettingModel`, an output detection column
    declared as a :class:`~emulynx.workspace.ColumnSpec`, and an action
    (``'filter'`` to drop failing detections or ``'record'`` to record the column
    without dropping rows). Subclasses such as survey-specific reliability steps
    override :attr:`reads`, :attr:`reads_columns`, :meth:`extract_features`,
    :meth:`filter_mask`, or :meth:`check_compatibility`.

    Parameters
    ----------
    name : str
        Non-empty step identifier (no leading/trailing whitespace) used as the
        survey-wide random-stream key. Independent steps across multiple
        ``VettingStage`` instances in the same ``PipelineEmulator`` must use
        globally distinct ``name`` values.
    model : VettingModel
        Stateless per-detection vetting model evaluated on extracted features and
        keyed draws.
    column : str, optional
        Output column name written onto ``detections`` (and emitted on nested
        ``lightcurve`` rows). Defaults to ``name``.
    action : {'filter', 'record'}, default 'filter'
        Whether to drop failing detections (``'filter'``) or only record the output
        column (``'record'``).
    min_score : int or float, optional
        Inclusive lower threshold applied to numeric outputs when
        ``action == 'filter'`` (values ``>= min_score`` survive; ``NaN``, ``pd.NA``,
        ``None``, and ``±inf`` fail). Exact Python integers are preserved without
        float64 rounding for 64-bit integer columns. Must be ``None`` when
        ``action == 'record'`` or when ``model.output_dtype`` is boolean.
    feature_columns : sequence of str, optional
        Detection columns extracted by default :meth:`extract_features` and added
        to ``reads_columns['detections']``. When omitted on base ``VettingStep``,
        automatically defaults to ``model.required_features``.

    Attributes
    ----------
    reads : tuple of str
        Auxiliary workspace product names declared by this step (snapshotted at
        ``VettingStep.__init__`` and re-snapshotted when passed to ``VettingStage``,
        allowing subclasses to refine declarations after ``super().__init__()``).
    reads_columns : mapping of str to tuple of str
        Upstream column requirements per read product (automatically includes
        ``feature_columns`` under ``'detections'``).
    params : mapping of str to tuple of str
        Per-class component parameter patterns forwarded to ``PipelineEmulator``.
    group_invariant_params : mapping of str to tuple of str
        Per-class group-invariant parameter patterns forwarded to ``PipelineEmulator``.

    Raises
    ------
    TypeError
        If ``model`` is not a :class:`VettingModel`.
    ValueError
        If ``name``, ``column``, ``action``, ``min_score``, ``feature_columns``,
        or ``model.required_features`` fails validation.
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

        is_bool_out = _is_boolean_output_dtype(col_spec.dtype)
        is_num_out = _is_numeric_output_dtype(col_spec.dtype)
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
            if len(feat_cols) == 0 and len(req_features) > 0:
                feat_cols = req_features
            elif len(req_features) > 0:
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
        if len(feat_cols) > 0:
            existing_det_cols = list(inst_reads_cols.get("detections", ()))
            for fc in feat_cols:
                if fc not in existing_det_cols:
                    existing_det_cols.append(fc)
            inst_reads_cols["detections"] = tuple(existing_det_cols)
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
        """Return the survey-wide step identifier keying this step's draw streams.

        Returns
        -------
        str
            Non-empty step identifier.
        """
        return self._name

    @property
    def model(self) -> VettingModel:
        """Return the bound :class:`VettingModel`.

        Returns
        -------
        VettingModel
            Stateless vetting model evaluated by this step.
        """
        return self._model

    @property
    def column(self) -> str:
        """Return the output column name written onto ``detections``.

        Returns
        -------
        str
            Output detection column name.
        """
        return self._column_spec.name

    @property
    def column_spec(self) -> ColumnSpec:
        """Return the validated ``ColumnSpec`` declared for this step's output column.

        Returns
        -------
        ColumnSpec
            Detection-level ``ColumnSpec`` with normalized output dtype.
        """
        return self._column_spec

    @property
    def action(self) -> VettingAction:
        """Return the step action (``'filter'`` or ``'record'``).

        Returns
        -------
        {'filter', 'record'}
            Action applied after scoring detections.
        """
        return self._action

    @property
    def min_score(self) -> int | float | None:
        """Return the inclusive numeric filter threshold, or ``None``.

        Returns
        -------
        int, float, or None
            Configured threshold preserving exact Python ``int`` when supplied as an integer.
        """
        return self._min_score

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return the detection columns extracted by default :meth:`extract_features`.

        Returns
        -------
        tuple of str
            Ordered detection feature column names.
        """
        return self._feature_columns

    def extract_features(self, work: Any, detections: pd.DataFrame) -> pd.DataFrame:
        """Extract per-detection model input features from ``detections`` and ``work``.

        Subclasses overriding this method receive a read-only step-scoped workspace view
        ``work`` permitting access only to products declared in ``self.reads`` (never
        ``work["detections"]``) and a copy of the active surviving ``detections``
        DataFrame indexed by ``RangeIndex(len(detections))``. Borrowed auxiliary
        workspace products (such as :class:`~emulynx.components.ComponentTable`) are
        shared for performance and must be treated as immutable by subclasses. Returned
        DataFrames must preserve integer-dtype positional alignment with
        ``detections.index``.

        Parameters
        ----------
        work : Workspace-like read-only view
            Read-only step workspace view exposing ``visit``, ``survey_info``,
            ``sampler``, ``stamp_size``, ``scene``, ``stage_dir``, and ``work[prod]``
            for auxiliary products declared in ``self.reads``.
        detections : pandas.DataFrame
            Surviving detection rows indexed by ``RangeIndex(len(detections))``.

        Returns
        -------
        pandas.DataFrame
            Feature DataFrame of length ``len(detections)`` with index equal to
            ``detections.index``.

        Raises
        ------
        ValueError
            If any column in :attr:`feature_columns` is absent from ``detections``.
        """
        if len(self._feature_columns) == 0:
            return pd.DataFrame(index=detections.index)
        missing = [c for c in self._feature_columns if c not in detections.columns]
        if missing:
            raise ValueError(
                f"VettingStep {self._name!r} is missing required detection feature columns: {missing}."
            )
        return detections.loc[:, list(self._feature_columns)].copy(deep=True)

    def filter_mask(self, values: pd.Series, detections: pd.DataFrame) -> NDArray[np.bool_]:
        """Compute the boolean keep mask for detections when ``action == 'filter'``.

        Boolean outputs keep strictly ``True`` (failing ``False``, ``pd.NA``, and
        ``None``). Integer outputs compare non-null values as exact Python integers
        against ``min_score`` (or ``math.ceil(min_score)`` for float thresholds) with
        no float64 rounding or overflow. Floating outputs keep strictly finite values
        ``>= min_score`` (failing ``NaN``, ``pd.NA``, ``None``, and ``±inf``).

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
        if _is_boolean_output_dtype(dtype):
            return np.ascontiguousarray(values.fillna(False).to_numpy(dtype=np.bool_), dtype=np.bool_)

        if self._min_score is None:
            raise ValueError(
                f"VettingStep {self._name!r} default filter_mask requires min_score for numeric "
                f"output dtype {dtype!r}."
            )
        if _is_integer_output_dtype(dtype):
            min_int = self._min_score if isinstance(self._min_score, int) else math.ceil(self._min_score)
            lo, hi = _integer_dtype_bounds(dtype)
            if min_int > hi:
                return np.zeros(len(values), dtype=np.bool_)
            if min_int <= lo:
                return np.ascontiguousarray(values.notna().to_numpy(dtype=np.bool_), dtype=np.bool_)
            notna = values.notna().to_numpy(dtype=np.bool_)
            out = np.zeros(len(values), dtype=np.bool_)
            if bool(np.any(notna)):
                np_dt = _integer_numpy_dtype(dtype)
                raw_valid = values.loc[notna].to_numpy(dtype=np_dt)
                out[notna] = raw_valid >= np_dt.type(min_int)
            return out

        arr = values.to_numpy(dtype=np.float64, na_value=np.nan)
        return np.asarray(np.isfinite(arr) & (arr >= float(self._min_score)), dtype=np.bool_)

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
        """Return an unambiguous string representation of this vetting step.

        Returns
        -------
        str
            Representation summarizing step name, column, action, threshold, and model.
        """
        return (
            f"{self.__class__.__name__}(name={self._name!r}, column={self.column!r}, "
            f"action={self._action!r}, min_score={self._min_score!r}, model={self._model!r})"
        )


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
        if name == "detections":
            raise WorkspaceAccessError(
                f"VettingStep {self._step_name!r} extract_features cannot read work['detections']; "
                "read active detection rows from the 'detections' parameter instead."
            )
        if name not in self._allowed_reads:
            raise WorkspaceAccessError(
                f"VettingStep {self._step_name!r} attempted to read undeclared product {name!r}."
            )
        val = self._work[name]
        if isinstance(val, np.ndarray):
            view = val.view()
            view.flags.writeable = False
            return view
        if isinstance(val, pd.Series):
            return val.copy(deep=True)
        return val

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
        cols: list[NDArray[np.int64]] = []
        for col_name in _IMAGE_DRAW_KEY_COLS:
            raw_col = det_df[col_name]
            if not isinstance(raw_col, pd.Series):
                raise ValueError(f"Detections table contains duplicate {col_name!r} columns.")
            cols.append(series_to_int64(raw_col, name=f"Detections draw-key column {col_name!r}"))
        _validate_unique_draw_keys(cols, label="(_peak_px_i, _peak_px_j)")
        return (cols[0], cols[1])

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
    tabular keys on each non-empty visit, in the first ``VettingStage`` with at least
    one step (requiring ``ra``, ``dec``, finite positive ``psf_sigma``, and
    ``ObsTable``); custom detection stages that need invariance to upstream sibling
    drops before vetting must emit stable draw keys explicitly. Independent steps
    across multiple ``VettingStage`` instances in the same ``PipelineEmulator`` must
    use globally distinct ``step.name`` values.

    Parameters
    ----------
    steps : sequence of VettingStep, optional
        Ordered sequence of vetting steps applied sequentially to surviving detections
        (defaults to an empty tuple, acting as a no-op stage).

    Raises
    ------
    TypeError
        If ``steps`` is a string/bytes or not a sequence, or if any element is not a
        :class:`VettingStep` instance.
    ValueError
        If two steps share the same ``name`` or ``column``, or if any step declares
        invalid ``reads``, ``reads_columns``, ``params``, or ``group_invariant_params``.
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
        merged_reads_set: set[str] = {"detections"}
        step_allowed_reads: list[frozenset[str]] = []
        merged_reads_cols_buf: dict[str, list[str]] = {}
        produced_det_cols: set[str] = set()
        merged_params_buf: dict[str, list[str]] = {}
        merged_inv_buf: dict[str, list[str]] = {}

        for step in steps_tuple:
            if step.name in seen_names:
                raise ValueError(f"Duplicate VettingStep name {step.name!r} inside VettingStage.")
            seen_names.add(step.name)
            if step.column in seen_cols:
                raise ValueError(f"Duplicate VettingStep output column {step.column!r} inside VettingStage.")
            seen_cols.add(step.column)

            step_label = f"VettingStep {step.name!r}"
            s_reads = normalize_str_tuple(step.reads, name=f"{step_label} reads", deduplicate=True)
            allowed_aux: set[str] = set()
            for prod in s_reads:
                if prod != "detections":
                    allowed_aux.add(prod)
                if prod not in merged_reads_set:
                    merged_reads_set.add(prod)
                    merged_reads.append(prod)
            step_allowed_reads.append(frozenset(allowed_aux))

            s_reads_cols = normalize_str_mapping(
                step.reads_columns, name=f"{step_label} reads_columns", deduplicate=True
            )
            if type(step).extract_features is VettingStep.extract_features and step.feature_columns:
                existing_det_cols = list(s_reads_cols.get("detections", ()))
                for fc in step.feature_columns:
                    if fc not in existing_det_cols:
                        existing_det_cols.append(fc)
                s_reads_cols = {**s_reads_cols, "detections": tuple(existing_det_cols)}
            step_readable = {"detections"} | set(s_reads)
            for prod, req_cols in s_reads_cols.items():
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
                for col in req_cols:
                    if prod == "detections" and col in produced_det_cols:
                        continue
                    bucket = merged_reads_cols_buf.setdefault(prod, [])
                    if col not in bucket:
                        bucket.append(col)

            s_params = normalize_str_mapping(step.params, name=f"{step_label} params", deduplicate=True)
            for cls_k, pats in s_params.items():
                bucket = merged_params_buf.setdefault(cls_k, [])
                for pat in pats:
                    if pat not in bucket:
                        bucket.append(pat)

            s_inv = normalize_str_mapping(
                step.group_invariant_params, name=f"{step_label} group_invariant_params", deduplicate=True
            )
            for cls_k, pats in s_inv.items():
                bucket = merged_inv_buf.setdefault(cls_k, [])
                for pat in pats:
                    if pat not in bucket:
                        bucket.append(pat)

            produced_det_cols.add(step.column)

        self._steps: tuple[VettingStep, ...] = steps_tuple
        self._step_allowed_reads: tuple[frozenset[str], ...] = tuple(step_allowed_reads)
        self.reads = tuple(merged_reads)
        self.writes = ("detections",)
        self.provides_columns = {}
        self.columns = tuple(step.column_spec for step in steps_tuple)
        self.reads_columns = {prod: tuple(cols) for prod, cols in merged_reads_cols_buf.items()}
        self.params = {cls_k: tuple(pats) for cls_k, pats in merged_params_buf.items()}
        self.group_invariant_params = {cls_k: tuple(pats) for cls_k, pats in merged_inv_buf.items()}

    @property
    def steps(self) -> tuple[VettingStep, ...]:
        """Return the immutable tuple of ordered vetting steps.

        Returns
        -------
        tuple of VettingStep
            Steps executed sequentially on surviving detections.
        """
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

        Raises
        ------
        CompatibilityError
            If ``survey_info`` is not a ``SurveyInfo`` or any step's compatibility
            check fails.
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

    def _attach_empty_step_columns(self, df: pd.DataFrame, steps: Sequence[VettingStep]) -> None:
        """Attach typed zero-row Series for each step in ``steps`` onto an empty DataFrame."""
        empty_index = pd.RangeIndex(0)
        for step in steps:
            df[step.column] = coerce_column_to_dtype([], step.column_spec.dtype, index=empty_index)

    def run(self, work: Workspace) -> None:
        """Score and optionally filter ``work["detections"]`` through all vetting steps.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace containing ``detections`` and visit context.

        Raises
        ------
        CompatibilityError
            If ``work.visit`` is ``None`` or keyless detections lack PSF/ObsTable metadata.
        TypeError
            If ``work["detections"]`` is neither a ``pandas.DataFrame`` nor ``None``, or
            if a step's model/mask returns an invalid type.
        ValueError
            If draw-key columns are mixed, partial, invalid, or duplicated, if a step's
            output column already exists on ``detections``, or if a step hook returns a
            misaligned or missing-feature frame/Series.
        WorkspaceAccessError
            If a step's ``extract_features`` attempts an undeclared workspace read or write.
        """
        visit = work.visit
        if visit is None:
            raise CompatibilityError("VettingStage requires an active visit context (work.visit is None).")

        detections = work["detections"]
        if detections is None:
            out = empty_detections_frame()
            self._attach_empty_step_columns(out, self._steps)
            work["detections"] = out
            return
        if not isinstance(detections, pd.DataFrame):
            raise TypeError(
                f"work['detections'] must be a pandas.DataFrame or None, got {type(detections).__name__}."
            )

        key_mode = _check_draw_key_columns_structure(detections)
        for step in self._steps:
            if step.column in detections.columns:
                raise ValueError(
                    f"VettingStep {step.name!r} output column {step.column!r} already exists on detections."
                )

        if len(detections) == 0:
            out = detections.reset_index(drop=True)
            self._attach_empty_step_columns(out, self._steps)
            work["detections"] = out
            return

        det_df = detections.reset_index(drop=True)
        if len(self._steps) == 0:
            work["detections"] = det_df
            return

        key_coords = _extract_detection_draw_keys(det_df, work=work, key_mode=key_mode)
        cur_draws = DetectionDraws(
            work.sampler,
            step_name=self._steps[0].name,
            obs_idx=visit.obs_idx,
            key_coords=key_coords,
        )

        for step_idx, step in enumerate(self._steps):
            if len(det_df) == 0:
                self._attach_empty_step_columns(det_df, self._steps[step_idx:])
                break

            step_work = _StepWorkspaceView(
                work,
                step_name=step.name,
                allowed_reads=self._step_allowed_reads[step_idx],
            )
            det_arg = (
                det_df
                if type(step).extract_features is VettingStep.extract_features
                else det_df.copy(deep=True)
            )
            features = step.extract_features(step_work, det_arg)
            if not isinstance(features, pd.DataFrame):
                raise TypeError(
                    f"VettingStep {step.name!r} extract_features must return a pandas.DataFrame, "
                    f"got {type(features).__name__}."
                )
            if len(features) != len(det_df):
                raise ValueError(
                    f"VettingStep {step.name!r} extract_features returned {len(features)} rows, "
                    f"expected {len(det_df)}."
                )
            if not _indexes_match(features.index, det_df.index):
                raise ValueError(
                    f"VettingStep {step.name!r} extract_features returned DataFrame with mismatched index "
                    "(must preserve detections.index positionally)."
                )
            missing_req = [col for col in step.model.required_features if col not in features.columns]
            if missing_req:
                raise ValueError(
                    f"VettingStep {step.name!r} extract_features omitted model.required_features: "
                    f"{missing_req}."
                )

            raw_values = step.model.evaluate(features, cur_draws.with_step_name(step.name))
            typed_series = _coerce_step_output(
                raw_values,
                expected_index=det_df.index,
                spec=step.column_spec,
                step_name=step.name,
            )
            det_df[step.column] = typed_series

            if step.action == "filter":
                if type(step).filter_mask is VettingStep.filter_mask:
                    keep_raw = step.filter_mask(typed_series, det_df)
                else:
                    det_copy = det_df.copy(deep=True)
                    keep_raw = step.filter_mask(det_copy[step.column].copy(deep=True), det_copy)
                keep_mask = _validate_filter_mask(
                    keep_raw,
                    expected_index=det_df.index,
                    step_name=step.name,
                )
                det_df = det_df.loc[keep_mask].reset_index(drop=True)
                if step_idx + 1 < len(self._steps):
                    cur_draws = cur_draws.slice(keep_mask)

        work["detections"] = det_df
