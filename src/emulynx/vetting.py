"""Survey-neutral per-visit detection vetting framework and constant vetting model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from ._validation import coerce_int64_array, require_float, require_nonempty_str
from .sampler import KeyedSampler

__all__ = [
    "VETTING_DRAW_NAME_PREFIX",
    "ConstantVettingModel",
    "DetectionDraws",
    "VettingModel",
]

VETTING_DRAW_NAME_PREFIX: str = "emulynx.vetting."
"""Reserved draw-name prefix for per-detection vetting random streams."""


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
