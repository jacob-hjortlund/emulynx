"""In-memory multi-region catalog emulation entry point and default emulator registry."""

from __future__ import annotations

import inspect
import multiprocessing
import multiprocessing.pool
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.spectrograph import Spectrograph
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils.parallelization_utils import JoblibExecutor, assert_safe_executor
from nested_pandas import NestedFrame
from numpy.typing import NDArray
from tqdm import tqdm

from ._validation import coerce_int64_array, require_int, require_nonempty_str
from .components import (
    DEFAULT_CLASS_LABEL,
    ClassRound,
    ComponentTable,
    SimulationRounds,
    build_component_table,
    simulation_rounds_to_class_rounds,
)
from .hats_io import partition_sky
from .pipeline_emulator import PipelineEmulator, SceneExecutionResult
from .sampler import KeyedSampler, seed_from_rng
from .schema import assemble_region_output

__all__ = [
    "emulate_products",
    "get_default_emulator",
    "register_default_emulator",
]

_DEFAULT_EMULATOR_FACTORIES: dict[str, Callable[[], PipelineEmulator]] = {}


def _normalize_survey_key(survey_name: str, *, label: str = "survey_name") -> str:
    """Validate and normalize a survey name via ``.strip().lower()``."""
    return require_nonempty_str(survey_name, name=label, type_exc=TypeError).strip().lower()


def register_default_emulator(
    survey_name: str,
    factory: Callable[[], PipelineEmulator],
    *,
    overwrite: bool = False,
) -> None:
    """Register a zero-argument factory producing the default ``PipelineEmulator`` for a survey.

    Parameters
    ----------
    survey_name : str
        Survey name key (normalized via ``survey_name.strip().lower()`` to match
        ``lightcurvelynx.SurveyInfo.survey_name``).
    factory : callable
        Zero-argument callable returning a fresh :class:`~emulynx.PipelineEmulator`
        instance whenever invoked.
    overwrite : bool, default False
        If False, registering a survey name that already has a default factory raises
        ``ValueError``. Pass ``True`` to replace an existing registration.

    Raises
    ------
    TypeError
        If ``survey_name`` is not a string or ``factory`` is not callable.
    ValueError
        If ``survey_name`` is empty/whitespace or already registered with
        ``overwrite=False``.
    """
    key = _normalize_survey_key(survey_name)
    if not callable(factory):
        raise TypeError(f"factory for survey '{key}' must be callable, got {type(factory).__name__}.")
    if key in _DEFAULT_EMULATOR_FACTORIES and not overwrite:
        raise ValueError(
            f"Default emulator for survey '{key}' is already registered; pass overwrite=True to replace it."
        )
    _DEFAULT_EMULATOR_FACTORIES[key] = factory


def get_default_emulator(survey_name: str) -> PipelineEmulator | None:
    """Return a fresh default ``PipelineEmulator`` for ``survey_name``, or ``None``.

    Parameters
    ----------
    survey_name : str
        Survey name key (normalized via ``survey_name.strip().lower()``).

    Returns
    -------
    PipelineEmulator or None
        Fresh ``PipelineEmulator`` produced by the registered factory, or ``None``
        if no default emulator is registered for ``survey_name``.

    Raises
    ------
    TypeError
        If ``survey_name`` is not a string or if the registered factory does not
        return a :class:`~emulynx.PipelineEmulator`.
    ValueError
        If ``survey_name`` is empty or whitespace-only.
    """
    key = _normalize_survey_key(survey_name)
    factory = _DEFAULT_EMULATOR_FACTORIES.get(key)
    if factory is None:
        return None
    emulator = factory()
    if not isinstance(emulator, PipelineEmulator):
        raise TypeError(
            f"Default emulator factory for survey '{key}' returned {type(emulator).__name__}, "
            "expected PipelineEmulator."
        )
    return emulator


def _is_path_like(value: Any) -> bool:
    """Return True if ``value`` is a ``str`` or ``os.PathLike`` file-path input."""
    return isinstance(value, str | os.PathLike)


def _is_path_sequence(value: Any) -> bool:
    """Return True if ``value`` is a non-empty sequence of path-like entries."""
    return (
        isinstance(value, Sequence)
        and not isinstance(value, str | bytes | bytearray | pd.DataFrame)
        and len(value) > 0
        and all(_is_path_like(item) for item in value)
    )


def _normalize_single_class_value(value: Any, *, class_label: str) -> tuple[ClassRound, ...]:
    """Validate and normalize one class entry into a tuple of ``ClassRound`` instances."""
    if _is_path_like(value) or _is_path_sequence(value):
        raise NotImplementedError(
            f"File-path inputs for class '{class_label}' require Parquet I/O, which is not yet "
            "supported in emulate_products; pass in-memory NestedFrame, ClassRound, or "
            "SimulationRounds objects."
        )
    if isinstance(value, pd.DataFrame):
        return (ClassRound((value,)),)
    if isinstance(value, ClassRound):
        return (value,)
    if isinstance(value, SimulationRounds):
        return simulation_rounds_to_class_rounds(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        raise TypeError(
            f"Bare sequence input for class '{class_label}' is ambiguous between parts of one "
            "round and multiple simulation rounds; wrap parts in ClassRound((part0, part1, ...)) "
            "or multiple rounds in SimulationRounds((round0, round1, ...))."
        )
    raise TypeError(
        f"Unsupported results input for class '{class_label}': expected DataFrame, ClassRound, "
        f"or SimulationRounds, got {type(value).__name__}."
    )


def _normalize_results_and_group_cols(
    results: Any,
    group_cols: str | Mapping[str, str] | None,
) -> tuple[dict[str, tuple[ClassRound, ...]], dict[str, str]]:
    """Normalize ``results`` and ``group_cols`` into canonical per-class mappings."""
    if _is_path_like(results) or _is_path_sequence(results):
        raise NotImplementedError(
            "File-path inputs require Parquet I/O, which is not yet supported in emulate_products; "
            "pass in-memory NestedFrame, ClassRound, or SimulationRounds objects."
        )

    is_mapping = isinstance(results, Mapping)
    normalized_results: dict[str, tuple[ClassRound, ...]] = {}
    if is_mapping:
        if len(results) == 0:
            raise ValueError("results mapping must contain at least one class entry.")
        for raw_label, raw_val in results.items():
            label_str = require_nonempty_str(raw_label, name="results class_label")
            normalized_results[label_str] = _normalize_single_class_value(raw_val, class_label=label_str)
    else:
        normalized_results[DEFAULT_CLASS_LABEL] = _normalize_single_class_value(
            results, class_label=DEFAULT_CLASS_LABEL
        )

    resolved_group_cols: dict[str, str] = {}
    if group_cols is None:
        return normalized_results, resolved_group_cols
    if isinstance(group_cols, str):
        if is_mapping:
            raise TypeError(
                "Bare string group_cols is only supported for single-class non-mapping results; "
                "pass a mapping {class_label: group_col} when results is a dict."
            )
        resolved_group_cols[DEFAULT_CLASS_LABEL] = require_nonempty_str(group_cols, name="group_cols")
        return normalized_results, resolved_group_cols
    if isinstance(group_cols, Mapping):
        unknown_keys: list[str] = []
        for cls_key, col_name in group_cols.items():
            cls_str = require_nonempty_str(cls_key, name="group_cols key")
            col_str = require_nonempty_str(col_name, name=f"group_cols[{cls_str!r}]")
            if cls_str not in normalized_results:
                unknown_keys.append(cls_str)
            else:
                resolved_group_cols[cls_str] = col_str
        if unknown_keys:
            raise ValueError(
                f"group_cols references unknown class label(s) {sorted(unknown_keys)}; "
                f"available classes: {sorted(normalized_results.keys())}."
            )
        return normalized_results, resolved_group_cols
    raise TypeError(f"group_cols must be None, str, or Mapping[str, str], got {type(group_cols).__name__}.")


def _normalize_survey_list(survey_info: SurveyInfo | Sequence[SurveyInfo]) -> list[SurveyInfo]:
    """Validate and normalize ``survey_info`` into a duplicate-free list of ``SurveyInfo``."""
    if isinstance(survey_info, SurveyInfo):
        survey_list = [survey_info]
    elif isinstance(survey_info, Sequence) and not isinstance(survey_info, str | bytes | bytearray):
        survey_list = list(survey_info)
    else:
        raise TypeError(
            f"survey_info must be a SurveyInfo or sequence of SurveyInfo, got {type(survey_info).__name__}."
        )

    if len(survey_list) == 0:
        raise ValueError("survey_info must contain at least one SurveyInfo.")

    seen_names: set[str] = set()
    for idx, info in enumerate(survey_list):
        if not isinstance(info, SurveyInfo):
            raise TypeError(f"survey_info[{idx}] must be a SurveyInfo instance, got {type(info).__name__}.")
        key = _normalize_survey_key(info.survey_name, label=f"survey_info[{idx}].survey_name")
        if key in seen_names:
            raise ValueError(f"Duplicate survey_name '{key}' in survey_info.")
        seen_names.add(key)
    return survey_list


class _SceneTableSlicer:
    """Pre-indexed O(scene size) slicer over a survey ``ComponentTable``."""

    def __init__(self, comp_table: ComponentTable) -> None:
        self._comp_table = comp_table
        comp_tids = comp_table.components["truth_id"].to_numpy(dtype=np.int64)
        self._tid_to_comp_pos: dict[int, int] = {int(tid): i for i, tid in enumerate(comp_tids.tolist())}
        obs_tids = comp_table.observations["truth_id"].to_numpy(dtype=np.int64)
        self._obs_starts = np.searchsorted(obs_tids, comp_tids, side="left")
        self._obs_stops = np.searchsorted(obs_tids, comp_tids, side="right")
        self._param_pos_by_cls: dict[str, dict[int, int]] = {
            cls_label: {int(tid): i for i, tid in enumerate(df.index.tolist())}
            for cls_label, df in comp_table.params.items()
        }

    def slice_scene(self, scene_truth_ids: list[int]) -> ComponentTable:
        """Return a ``ComponentTable`` for ascending ``scene_truth_ids`` in O(scene rows)."""
        comp_positions = [self._tid_to_comp_pos[tid] for tid in scene_truth_ids]
        scene_comps = self._comp_table.components.iloc[comp_positions].reset_index(drop=True)

        if len(comp_positions) == 1:
            pos0 = comp_positions[0]
            scene_obs = self._comp_table.observations.iloc[
                int(self._obs_starts[pos0]) : int(self._obs_stops[pos0])
            ].reset_index(drop=True)
        else:
            comp_pos_arr = np.asarray(comp_positions, dtype=np.int64)
            starts = self._obs_starts[comp_pos_arr]
            lengths = self._obs_stops[comp_pos_arr] - starts
            total_obs = int(np.sum(lengths))
            if total_obs == 0:
                scene_obs = self._comp_table.observations.iloc[:0].reset_index(drop=True)
            else:
                nonzero = lengths > 0
                nz_starts = starts[nonzero]
                nz_lengths = lengths[nonzero]
                if nz_starts.size == 1:
                    s0 = int(nz_starts[0])
                    scene_obs = self._comp_table.observations.iloc[s0 : s0 + int(nz_lengths[0])].reset_index(
                        drop=True
                    )
                else:
                    offsets = np.cumsum(nz_lengths) - nz_lengths
                    obs_idx_arr = np.repeat(nz_starts - offsets, nz_lengths) + np.arange(
                        total_obs, dtype=np.int64
                    )
                    scene_obs = self._comp_table.observations.iloc[obs_idx_arr].reset_index(drop=True)

        scene_params: dict[str, pd.DataFrame] = {}
        if self._comp_table.params:
            if len(comp_positions) == 1:
                cls_str = str(scene_comps["class_label"].iloc[0])
                if cls_str in self._comp_table.params:
                    row_pos = self._param_pos_by_cls[cls_str][scene_truth_ids[0]]
                    scene_params[cls_str] = self._comp_table.params[cls_str].iloc[[row_pos]]
            else:
                for cls_label in scene_comps["class_label"].unique().tolist():
                    cls_str = str(cls_label)
                    if cls_str not in self._comp_table.params:
                        continue
                    cls_pos_map = self._param_pos_by_cls[cls_str]
                    cls_tids = scene_comps.loc[scene_comps["class_label"] == cls_str, "truth_id"].tolist()
                    cls_rows = [cls_pos_map[int(tid)] for tid in cls_tids]
                    scene_params[cls_str] = self._comp_table.params[cls_str].iloc[cls_rows]

        return ComponentTable(
            survey_idx=self._comp_table.survey_idx,
            components=scene_comps,
            observations=scene_obs,
            params=scene_params,
        )


def _group_scene_truth_ids(
    emulator: PipelineEmulator,
    components_df: pd.DataFrame,
) -> tuple[list[list[int]], NDArray[np.int64]]:
    """Group component ``truth_id`` values into canonical scenes and return per-row scene IDs."""
    ra = components_df["ra"].to_numpy(dtype=np.float64)
    dec = components_df["dec"].to_numpy(dtype=np.float64)
    raw_labels = emulator.scene_stage.group(ra, dec)
    labels = coerce_int64_array(raw_labels, name=f"{type(emulator.scene_stage).__name__}.group()", ndim=1)
    if len(labels) != len(components_df):
        raise ValueError(
            f"{type(emulator.scene_stage).__name__}.group() must return a 1D integer array of "
            f"length {len(components_df)}, got length {len(labels)}."
        )

    if len(components_df) == 0:
        return [], np.empty(0, dtype=np.int64)

    truth_ids = components_df["truth_id"].to_numpy(dtype=np.int64)
    buckets: dict[int, list[tuple[int, int]]] = {}
    for pos, (label_val, tid) in enumerate(zip(labels.tolist(), truth_ids.tolist(), strict=True)):
        buckets.setdefault(int(label_val), []).append((int(tid), pos))

    sorted_groups = sorted(buckets.items(), key=lambda item: (min(t for t, _ in item[1]), item[0]))
    scene_groups: list[list[int]] = []
    component_scene_ids = np.empty(len(components_df), dtype=np.int64)
    for sid, (_, pairs) in enumerate(sorted_groups):
        pairs.sort(key=lambda pair: pair[0])
        scene_groups.append([tid for tid, _ in pairs])
        for _, pos in pairs:
            component_scene_ids[pos] = sid
    return scene_groups, component_scene_ids


@dataclass(frozen=True)
class _RegionTask:
    """Self-contained, stdlib-picklable payload for emulating one HEALPix region."""

    region: tuple[int, int]
    scene_entries: tuple[tuple[int, tuple[int, ...]], ...]
    region_components: ComponentTable
    emulator: PipelineEmulator
    survey_info: SurveyInfo
    master_seed: int
    stage_dir: Path | None = None


def _run_region_task(task: _RegionTask) -> tuple[tuple[int, int], NestedFrame]:
    """Execute all complete scenes in one region, apply border filtering, and finalize stages."""
    sampler = KeyedSampler(
        seed=task.master_seed,
        survey_name=task.survey_info.survey_name,
        obstable=task.survey_info.obstable,
    )
    slicer = _SceneTableSlicer(task.region_components)
    scene_results: list[SceneExecutionResult] = []
    for scene_id, scene_truth_ids in task.scene_entries:
        scene_comp = slicer.slice_scene(list(scene_truth_ids))
        res = task.emulator.run_scene(
            scene_comp,
            scene_id=scene_id,
            region=task.region,
            survey_info=task.survey_info,
            sampler=sampler,
            stage_dir=task.stage_dir,
        )
        scene_results.append(res)

    frame, payloads_by_stage = assemble_region_output(
        scene_results,
        declared_columns=task.emulator.declared_columns,
        obstable=task.survey_info.obstable,
        stamp_size=task.emulator.stamp_size,
        region=task.region,
        n_stages=len(task.emulator.stages),
        margin=task.emulator.scene_stage.margin,
    )
    for stage_idx in range(1, len(task.emulator.stages)):
        task.emulator.stages[stage_idx].finalize_region(
            payloads_by_stage[stage_idx],
            stage_dir=task.stage_dir,
            region=task.region,
        )
    return task.region, frame


def _validate_executor_and_num_jobs(executor: Any, num_jobs: int | None) -> int | None:
    """Validate ``executor`` and ``num_jobs`` arguments upfront before launching workers."""
    if executor is not None and num_jobs is not None:
        raise ValueError("Pass either 'executor' or 'num_jobs', not both.")

    if executor is not None:
        if not (hasattr(executor, "map") and callable(executor.map)):
            raise TypeError(f"executor must provide a callable .map() method, got {type(executor).__name__}.")
        assert_safe_executor(executor)
        if isinstance(executor, multiprocessing.pool.ThreadPool):
            raise ValueError(
                "multiprocessing.pool.ThreadPool is not supported; use a process-based executor."
            )
        if isinstance(executor, multiprocessing.pool.Pool):
            mp_ctx = getattr(executor, "_ctx", None)
            start_method = (
                mp_ctx.get_start_method()
                if mp_ctx is not None and callable(getattr(mp_ctx, "get_start_method", None))
                else multiprocessing.get_start_method()
            )
            if start_method == "fork":
                raise ValueError(
                    "multiprocessing.Pool with 'fork' start method is not supported; use 'spawn' "
                    "or 'forkserver'."
                )
        if isinstance(executor, JoblibExecutor):
            parallel = executor.parallel
            backend_obj = getattr(parallel, "_backend", None)
            b_name = type(backend_obj).__name__ if backend_obj is not None else ""
            if b_name == "ThreadingBackend" or (
                b_name != "SequentialBackend" and bool(getattr(backend_obj, "uses_threads", False))
            ):
                raise ValueError(
                    "JoblibExecutor with a threading backend is not supported; use 'loky' or "
                    "another process-based backend."
                )
            if b_name == "MultiprocessingBackend":
                backend_kwargs = getattr(parallel, "_backend_kwargs", None)
                ctx = backend_kwargs.get("context") if isinstance(backend_kwargs, Mapping) else None
                start_method = (
                    ctx.get_start_method()
                    if ctx is not None and callable(getattr(ctx, "get_start_method", None))
                    else multiprocessing.get_start_method()
                )
                if start_method == "fork":
                    raise ValueError(
                        "JoblibExecutor with a 'fork' multiprocessing backend is not supported; use 'loky' "
                        "or a 'spawn'/'forkserver' multiprocessing context."
                    )
        return None

    if num_jobs is not None:
        return require_int(num_jobs, name="num_jobs", min_val=1)
    return None


def _map_accepts_pure(executor: Any) -> bool:
    """Return True if ``executor.map`` explicitly declares a ``pure`` keyword parameter."""
    try:
        sig = inspect.signature(executor.map)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("pure")
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _execute_region_tasks(
    tasks: Sequence[_RegionTask],
    *,
    executor: Any,
    num_jobs: int | None,
    progress_bar: bool,
    survey_name: str,
) -> list[tuple[tuple[int, int], NestedFrame]]:
    """Dispatch region tasks through ``executor``, auto ``JoblibExecutor``, or serial loop."""
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []

    def _collect_mapped(active_executor: Any) -> list[tuple[tuple[int, int], NestedFrame]]:
        """Execute tasks via ``active_executor.map`` and unwrap any Future items."""
        if _map_accepts_pure(active_executor):
            raw_results = active_executor.map(_run_region_task, tasks, pure=False)
        else:
            raw_results = active_executor.map(_run_region_task, tasks)
        collected: list[tuple[tuple[int, int], NestedFrame]] = []
        with tqdm(
            total=n_tasks,
            desc=f"Emulating {survey_name}",
            unit="region",
            disable=not progress_bar,
        ) as pbar:
            for item in raw_results:
                val = item.result() if hasattr(item, "result") and callable(item.result) else item
                collected.append(val)
                pbar.update(1)
        return collected

    if executor is not None:
        return _collect_mapped(executor)

    if num_jobs is not None and num_jobs > 1 and n_tasks > 1:
        n_workers = min(num_jobs, n_tasks)
        with joblib.Parallel(
            n_jobs=n_workers,
            backend="loky",
            mmap_mode="c",
            return_as="generator",
        ) as parallel:
            return _collect_mapped(JoblibExecutor(parallel))

    results: list[tuple[tuple[int, int], NestedFrame]] = []
    with tqdm(
        total=n_tasks,
        desc=f"Emulating {survey_name}",
        unit="region",
        disable=not progress_bar,
    ) as pbar:
        for task in tasks:
            results.append(_run_region_task(task))
            pbar.update(1)
    return results


def emulate_products(
    results: (
        pd.DataFrame
        | ClassRound
        | SimulationRounds
        | Mapping[str, pd.DataFrame | ClassRound | SimulationRounds]
    ),
    survey_info: SurveyInfo | Sequence[SurveyInfo],
    *,
    emulators: Mapping[str, PipelineEmulator] | None = None,
    surveys: Sequence[str] | None = None,
    group_cols: str | Mapping[str, str] | None = None,
    rng: int | np.integer[Any] | np.random.Generator | None = None,
    executor: Any = None,
    num_jobs: int | None = None,
    progress_bar: bool = True,
) -> dict[str, NestedFrame]:
    """Emulate survey catalog products from in-memory ``simulate_lightcurves`` outputs.

    Parameters
    ----------
    results : pandas.DataFrame, ClassRound, SimulationRounds, or mapping of str to those
        In-memory ``lightcurvelynx.simulate_lightcurves`` output(s). Single-class inputs
        (a bare ``NestedFrame``/``DataFrame``, ``ClassRound``, or ``SimulationRounds``)
        are assigned :data:`~emulynx.DEFAULT_CLASS_LABEL` (``"default"``). Multi-class
        populations are passed as ``{class_label: NestedFrame | ClassRound | SimulationRounds}``.
    survey_info : lightcurvelynx.SurveyInfo or sequence of SurveyInfo
        Full survey specification(s) in the exact order passed to ``simulate_lightcurves``
        so each active survey preserves its original ``survey_idx``.
    emulators : mapping of str to PipelineEmulator, optional
        Explicit mapping of survey names (case-insensitive) to ``PipelineEmulator``
        instances. Surveys absent from ``emulators`` fall back to
        :func:`get_default_emulator`; surveys with neither an explicit nor default
        emulator are skipped.
    surveys : sequence of str, optional
        Optional subset of survey names (case-insensitive) to emulate. Unknown survey
        names not present in ``survey_info`` raise ``ValueError``.
    group_cols : str or mapping of str to str, optional
        Optional ``'<node>.<param>'`` column identifying physical systems per class
        (for example, ``"lens.system_id"`` for strongly lensed systems). A bare string
        is accepted only for single-class non-mapping ``results``; mapping inputs require
        a ``{class_label: col_name}`` dict.
    rng : int, numpy.integer, or numpy.random.Generator, optional
        Random seed or NumPy generator used to derive one master seed for all active
        surveys. Each survey receives an independent keyed stream via
        :class:`~emulynx.KeyedSampler`.
    executor : Any, optional
        Optional parallel executor exposing ``.map(fn, iterable)`` (such as
        ``ProcessPoolExecutor`` with ``spawn``/``forkserver``,
        ``lightcurvelynx.utils.parallelization_utils.JoblibExecutor``, or a
        single-thread-per-process Dask ``Client``). Mutually exclusive with
        ``num_jobs``.
    num_jobs : int, optional
        Optional positive worker count. When ``executor is None`` and ``num_jobs > 1``
        with multiple regions, creates a ``loky``-backed ``JoblibExecutor``. Mutually
        exclusive with ``executor``.
    progress_bar : bool, default True
        Whether to display a ``tqdm`` progress bar over sky regions when emulating a
        survey with one or more regions.

    Returns
    -------
    dict of str to nested_pandas.NestedFrame
        Mapping from each active ``SurveyInfo.survey_name`` to its canonical emulated
        catalog ``NestedFrame`` sorted by ascending ``object_id`` (one row per surviving
        catalog object, or a 0-row ``NestedFrame`` with full canonical + stage-added
        schema when no objects survive).

    Raises
    ------
    NotImplementedError
        If file-path inputs are passed (Parquet/file-backed I/O lands in a later PR).
    TypeError
        If ``results``, ``survey_info``, ``emulators``, ``surveys``, ``group_cols``,
        ``rng``, ``executor``, ``num_jobs``, or ``SceneStage.group()`` outputs have
        invalid types.
    ValueError
        If ``survey_info`` is empty or has duplicate ``survey_name`` values, if
        ``surveys`` contains an unknown survey name, if ``emulators`` has case-colliding
        keys, if ``group_cols`` references an unknown class label, if both ``executor``
        and ``num_jobs`` are passed, if ``executor`` is unsafe or ``num_jobs <= 0``,
        or if component-table / HATS partition validation fails.
    CompatibilityError
        If any active survey fails upfront ``PipelineEmulator.check_compatibility`` checks.
    RegionBorderError
        If any produced catalog object has invalid coordinates or lies farther than
        ``SceneStage.margin`` from every component of its scene.
    """
    resolved_num_jobs = _validate_executor_and_num_jobs(executor, num_jobs)
    survey_list = _normalize_survey_list(survey_info)
    normalized_results, resolved_group_cols = _normalize_results_and_group_cols(results, group_cols)

    known_survey_keys = {info.survey_name.strip().lower() for info in survey_list}
    requested_surveys: set[str] | None = None
    if surveys is not None:
        if isinstance(surveys, str | bytes | bytearray) or not isinstance(surveys, Sequence):
            raise TypeError("surveys must be a sequence of survey name strings, not a bare string.")
        requested_surveys = {_normalize_survey_key(s, label="surveys entry") for s in surveys}
        unknown_surveys = sorted(requested_surveys - known_survey_keys)
        if unknown_surveys:
            raise ValueError(
                f"Unknown survey name(s) in surveys: {unknown_surveys}; "
                f"available surveys: {sorted(known_survey_keys)}."
            )

    normalized_emulators: dict[str, PipelineEmulator] | None = None
    if emulators is not None:
        if not isinstance(emulators, Mapping):
            raise TypeError(
                f"emulators must be a Mapping[str, PipelineEmulator], got {type(emulators).__name__}."
            )
        normalized_emulators = {}
        for raw_key, emu in emulators.items():
            key = _normalize_survey_key(raw_key, label="emulators key")
            if not isinstance(emu, PipelineEmulator):
                raise TypeError(
                    f"emulators[{raw_key!r}] must be a PipelineEmulator instance, got {type(emu).__name__}."
                )
            if key in normalized_emulators:
                raise ValueError(
                    f"Duplicate survey key '{key}' in emulators after case-insensitive normalization."
                )
            normalized_emulators[key] = emu

    active_surveys: list[tuple[int, SurveyInfo, PipelineEmulator]] = []
    for survey_idx, info in enumerate(survey_list):
        key = info.survey_name.strip().lower()
        if requested_surveys is not None and key not in requested_surveys:
            continue
        if isinstance(info.passbands, Spectrograph):
            continue
        resolved_emu = normalized_emulators.get(key) if normalized_emulators is not None else None
        if resolved_emu is None:
            resolved_emu = get_default_emulator(key)
        if resolved_emu is None:
            continue
        active_surveys.append((survey_idx, info, resolved_emu))

    active_class_labels = tuple(sorted(normalized_results.keys()))
    for _, info, emu in active_surveys:
        emu.check_compatibility(
            info,
            output_path=None,
            group_cols=resolved_group_cols,
            class_labels=active_class_labels,
        )

    master_seed = seed_from_rng(rng)

    outputs: dict[str, NestedFrame] = {}
    for survey_idx, info, emu in active_surveys:
        comp_table = build_component_table(
            normalized_results,
            survey_idx=survey_idx,
            group_cols=resolved_group_cols,
            params=emu._merged_params,
            group_invariant_params=emu._merged_group_invariant_params,
        )
        scene_groups, component_scene_ids = _group_scene_truth_ids(emu, comp_table.components)

        if len(comp_table) == 0:
            empty_frame, _ = assemble_region_output(
                [],
                declared_columns=emu.declared_columns,
                obstable=info.obstable,
                stamp_size=emu.stamp_size,
                region=(0, 0),
                n_stages=len(emu.stages),
            )
            outputs[info.survey_name] = empty_frame
            continue

        partition = partition_sky(
            comp_table.components["ra"].to_numpy(dtype=np.float64),
            comp_table.components["dec"].to_numpy(dtype=np.float64),
            component_scene_ids,
            max_rows_per_region=emu.scene_stage.max_rows_per_region,
            margin=emu.scene_stage.margin,
            max_order=emu.scene_stage.max_order,
        )

        single_region = len(partition.regions) == 1
        slicer = None if single_region else _SceneTableSlicer(comp_table)
        tasks: list[_RegionTask] = []
        for reg in partition.regions:
            reg_sids = partition.region_scene_ids[reg]
            scene_entries = tuple((sid, tuple(scene_groups[sid])) for sid in reg_sids)
            if single_region:
                reg_comp_table = comp_table
            else:
                assert slicer is not None
                reg_tids = sorted({tid for _, tids in scene_entries for tid in tids})
                reg_comp_table = slicer.slice_scene(reg_tids)
            tasks.append(
                _RegionTask(
                    region=reg,
                    scene_entries=scene_entries,
                    region_components=reg_comp_table,
                    emulator=emu,
                    survey_info=info,
                    master_seed=master_seed,
                    stage_dir=None,
                )
            )

        region_outputs = _execute_region_tasks(
            tasks,
            executor=executor,
            num_jobs=resolved_num_jobs,
            progress_bar=progress_bar,
            survey_name=info.survey_name,
        )
        # Sort explicitly by (order, pixel) so unordered executors preserve ascending object_id,
        # and verify returned regions match submitted tasks one-to-one.
        region_outputs.sort(key=lambda pair: pair[0])
        expected_regions = [task.region for task in tasks]
        returned_regions = [reg for reg, _ in region_outputs]
        if returned_regions != expected_regions:
            raise RuntimeError(
                f"Executor returned mismatched regions for survey '{info.survey_name}': "
                f"expected {len(expected_regions)} unique regions ({expected_regions[:5]}), "
                f"got {len(returned_regions)} ({returned_regions[:5]})."
            )
        sorted_frames = [frame for _, frame in region_outputs]

        if len(sorted_frames) == 1:
            outputs[info.survey_name] = sorted_frames[0]
        else:
            outputs[info.survey_name] = pd.concat(sorted_frames, ignore_index=True)

    return outputs
