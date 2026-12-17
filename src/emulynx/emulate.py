"""In-memory single-region catalog emulation entry point and default emulator registry."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.spectrograph import Spectrograph
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from tqdm import tqdm

from .components import (
    DEFAULT_CLASS_LABEL,
    ClassRound,
    ComponentTable,
    SimulationRounds,
    build_component_table,
    simulation_rounds_to_class_rounds,
)
from .pipeline_emulator import PipelineEmulator, SceneExecutionResult
from .sampler import KeyedSampler, seed_from_rng
from .schema import assemble_region_output
from .workspace import _deep_copy_dataframe

__all__ = [
    "emulate_products",
    "get_default_emulator",
    "register_default_emulator",
]

_DEFAULT_EMULATOR_FACTORIES: dict[str, Callable[[], PipelineEmulator]] = {}


def _normalize_survey_key(survey_name: str, *, label: str = "survey_name") -> str:
    """Validate and normalize a survey name via ``.strip().lower()``."""
    if not isinstance(survey_name, str):
        raise TypeError(f"{label} must be a string, got {type(survey_name).__name__}.")
    key = survey_name.strip().lower()
    if not key:
        raise ValueError(f"{label} must be a non-empty string.")
    return key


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
            if not isinstance(raw_label, str) or not raw_label.strip():
                raise ValueError(
                    f"All class_label keys in results must be non-empty strings, got {raw_label!r}."
                )
            normalized_results[raw_label] = _normalize_single_class_value(raw_val, class_label=raw_label)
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
        if not group_cols.strip():
            raise ValueError("group_cols column name must be a non-empty string.")
        resolved_group_cols[DEFAULT_CLASS_LABEL] = group_cols
        return normalized_results, resolved_group_cols
    if isinstance(group_cols, Mapping):
        unknown_keys: list[str] = []
        for cls_key, col_name in group_cols.items():
            if not isinstance(cls_key, str) or not cls_key.strip():
                raise ValueError(f"group_cols keys must be non-empty strings, got {cls_key!r}.")
            if not isinstance(col_name, str) or not col_name.strip():
                raise ValueError(f"group_cols value for class '{cls_key}' must be a non-empty string.")
            if cls_key not in normalized_results:
                unknown_keys.append(cls_key)
            else:
                resolved_group_cols[cls_key] = col_name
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
    """Pre-indexed O(scene size) slicer over a survey ``ComponentTable``.

    Avoids scanning the full ``observations`` DataFrame per scene (which would be
    quadratic under 1-component-per-scene default grouping).
    """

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
            obs_positions = [
                row_pos
                for comp_pos in comp_positions
                for row_pos in range(int(self._obs_starts[comp_pos]), int(self._obs_stops[comp_pos]))
            ]
            scene_obs = self._comp_table.observations.iloc[obs_positions].reset_index(drop=True)

        scene_params: dict[str, pd.DataFrame] = {}
        active_classes = scene_comps["class_label"].unique().tolist()
        for cls_label in active_classes:
            cls_str = str(cls_label)
            if cls_str not in self._comp_table.params:
                continue
            cls_pos_map = self._param_pos_by_cls[cls_str]
            cls_tids = scene_comps.loc[scene_comps["class_label"] == cls_str, "truth_id"].tolist()
            cls_rows = [cls_pos_map[int(tid)] for tid in cls_tids]
            scene_params[cls_str] = _deep_copy_dataframe(self._comp_table.params[cls_str].iloc[cls_rows])

        return ComponentTable(
            survey_idx=self._comp_table.survey_idx,
            components=scene_comps,
            observations=scene_obs,
            params=scene_params,
        )


def _group_scene_truth_ids(
    emulator: PipelineEmulator,
    components_df: pd.DataFrame,
) -> list[list[int]]:
    """Group active component ``truth_id`` values into scenes sorted by minimum ``truth_id``."""
    ra = components_df["ra"].to_numpy(dtype=np.float64)
    dec = components_df["dec"].to_numpy(dtype=np.float64)
    raw_labels = emulator.scene_stage.group(ra, dec)
    labels = np.asarray(raw_labels)

    if labels.ndim != 1 or len(labels) != len(components_df):
        raise ValueError(
            f"{type(emulator.scene_stage).__name__}.group() must return a 1D integer array of "
            f"length {len(components_df)}, got shape {labels.shape}."
        )
    if labels.dtype == np.bool_ or not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(
            f"{type(emulator.scene_stage).__name__}.group() must return integer scene labels, "
            f"got dtype {labels.dtype}."
        )

    if len(components_df) == 0:
        return []

    truth_ids = components_df["truth_id"].to_numpy(dtype=np.int64)
    buckets: dict[int, list[int]] = {}
    for label_val, tid in zip(labels.tolist(), truth_ids.tolist(), strict=True):
        buckets.setdefault(int(label_val), []).append(int(tid))

    sorted_groups = sorted(buckets.items(), key=lambda item: (min(item[1]), item[0]))
    return [sorted(tids) for _, tids in sorted_groups]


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
    progress_bar : bool, default True
        Whether to display a ``tqdm`` progress bar over scenes when emulating a survey
        with one or more scenes.

    Returns
    -------
    dict of str to nested_pandas.NestedFrame
        Mapping from each active ``SurveyInfo.survey_name`` to its canonical emulated
        catalog ``NestedFrame`` (one row per surviving catalog object, or a 0-row
        ``NestedFrame`` with full canonical + stage-added schema when no objects survive).

    Raises
    ------
    NotImplementedError
        If file-path inputs are passed (Parquet/file-backed I/O lands in a later PR).
    TypeError
        If ``results``, ``survey_info``, ``emulators``, ``surveys``, ``group_cols``,
        ``rng``, or ``SceneStage.group()`` outputs have invalid types.
    ValueError
        If ``survey_info`` is empty or has duplicate ``survey_name`` values, if
        ``surveys`` contains an unknown survey name, if ``emulators`` has case-colliding
        keys, if ``group_cols`` references an unknown class label, or if component-table
        validation fails.
    CompatibilityError
        If any active survey fails upfront ``PipelineEmulator.check_compatibility`` checks.
    """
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

    region = (0, 0)
    outputs: dict[str, NestedFrame] = {}
    for survey_idx, info, emu in active_surveys:
        comp_table = build_component_table(
            normalized_results,
            survey_idx=survey_idx,
            group_cols=resolved_group_cols,
            params=emu._merged_params,
            group_invariant_params=emu._merged_group_invariant_params,
        )
        scene_groups = _group_scene_truth_ids(emu, comp_table.components)
        slicer = _SceneTableSlicer(comp_table)
        sampler = KeyedSampler(seed=master_seed, survey_name=info.survey_name, obstable=info.obstable)

        scene_iter: Any = enumerate(scene_groups)
        if progress_bar and len(scene_groups) > 0:
            scene_iter = tqdm(
                scene_iter,
                total=len(scene_groups),
                desc=f"Emulating {info.survey_name}",
            )

        scene_results: list[SceneExecutionResult] = []
        for scene_id, scene_truth_ids in scene_iter:
            scene_comp = slicer.slice_scene(scene_truth_ids)
            res = emu.run_scene(
                scene_comp,
                scene_id=scene_id,
                region=region,
                survey_info=info,
                sampler=sampler,
                stage_dir=None,
            )
            scene_results.append(res)

        frame, payloads_by_stage = assemble_region_output(
            scene_results,
            declared_columns=emu.declared_columns,
            obstable=info.obstable,
            stamp_size=emu.stamp_size,
            region=region,
            n_stages=len(emu.stages),
        )
        for stage_idx in range(1, len(emu.stages)):
            emu.stages[stage_idx].finalize_region(
                payloads_by_stage[stage_idx],
                stage_dir=None,
                region=region,
            )
        outputs[info.survey_name] = frame

    return outputs
