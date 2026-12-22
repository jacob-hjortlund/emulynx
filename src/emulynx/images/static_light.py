"""Lazy per-scene ``StaticLight`` stage for rendering noise-free static galaxy light."""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from .._validation import require_float, require_nonempty_str
from ..exceptions import CompatibilityError
from ..sampler import sky_to_tangent
from ..stages import StaticLightStage, _unique_obstable_filters
from ..workspace import Workspace
from ._lens_prep import LensSpec, _PreparedLens, prepare_lens
from ._optional import import_cloudpickle
from ._render import StaticLightPlane, _ComponentJob, _GalaxyJob, _LensedPayload, _MorphParams
from ._sersic import (
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    SERSIC_Q_MAX,
    SERSIC_Q_MIN,
    ParsedGalaxySchema,
    parse_galaxy_columns,
    validate_galaxy_identifier,
)
from .grid import SceneGrid, _survey_grid_summary, build_scene_grid

__all__ = ["StaticLight"]

_VALID_ROLES: frozenset[str] = frozenset({"sky", "lens", "lensed"})
_SURVEY_FILTER_CACHE: weakref.WeakKeyDictionary[ObsTable, tuple[int, tuple[str, ...]]] = (
    weakref.WeakKeyDictionary()
)


def _normalize_light(
    light: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, dict[str, str]], set[str], set[str]]:
    """Validate and normalize class-to-node role maps, returning lens-role and lensed class sets."""
    if not isinstance(light, Mapping):
        raise TypeError(f"StaticLight light must be a Mapping, got {type(light).__name__}.")
    normalized_light: dict[str, dict[str, str]] = {}
    lens_role_classes: set[str] = set()
    lensed_classes: set[str] = set()
    for cls_raw, role_map in light.items():
        cls = require_nonempty_str(cls_raw, name="light class label")
        if not isinstance(role_map, Mapping):
            raise TypeError(f"light[{cls!r}] must be a Mapping, got {type(role_map).__name__}.")
        norm_roles: dict[str, str] = {}
        for node_raw, role_raw in role_map.items():
            node_label = validate_galaxy_identifier(node_raw, name=f"light[{cls!r}] node label")
            if not isinstance(role_raw, str) or role_raw not in _VALID_ROLES:
                allowed = tuple(sorted(_VALID_ROLES))
                raise ValueError(
                    f"light[{cls!r}][{node_label!r}] role must be one of {allowed}, got {role_raw!r}."
                )
            norm_roles[node_label] = role_raw
            if role_raw in ("lens", "lensed"):
                lens_role_classes.add(cls)
            if role_raw == "lensed":
                lensed_classes.add(cls)
        normalized_light[cls] = dict(sorted(norm_roles.items()))
    return dict(sorted(normalized_light.items())), lens_role_classes, lensed_classes


def _resolve_lenses_and_wrappers(
    normalized_light: Mapping[str, Mapping[str, str]],
    lens_role_classes: set[str],
    lensed_classes: set[str],
    lenses: Mapping[str, LensSpec] | None,
    lens_wrappers: Mapping[str, str] | None,
) -> tuple[dict[str, _PreparedLens], dict[str, str]]:
    """Validate and resolve ``lenses`` and wrapper node labels for all lens/lensed classes."""
    norm_lenses: dict[str, LensSpec] = {}
    if lenses is not None:
        if not isinstance(lenses, Mapping):
            raise TypeError(f"StaticLight lenses must be a Mapping, got {type(lenses).__name__}.")
        for cls_raw, spec in lenses.items():
            cls = require_nonempty_str(cls_raw, name="lenses class label")
            if cls not in normalized_light:
                raise ValueError(f"lenses contains class {cls!r} not present in light.")
            if cls not in lensed_classes:
                raise ValueError(f"lenses[{cls!r}] is unused because class {cls!r} has no 'lensed' role.")
            if not isinstance(spec, LensSpec):
                raise TypeError(f"lenses[{cls!r}] must be a LensSpec, got {type(spec).__name__}.")
            norm_lenses[cls] = spec
    if missing_lenses := sorted(lensed_classes - norm_lenses.keys()):
        raise ValueError(
            f"StaticLight requires lenses entries for classes with 'lensed' role: {missing_lenses}."
        )

    explicit_wrappers: dict[str, str] = {}
    if lens_wrappers is not None:
        if not isinstance(lens_wrappers, Mapping):
            raise TypeError(
                f"StaticLight lens_wrappers must be a Mapping, got {type(lens_wrappers).__name__}."
            )
        for cls_raw, wrapper_raw in lens_wrappers.items():
            cls = require_nonempty_str(cls_raw, name="lens_wrappers class label")
            if cls not in normalized_light:
                raise ValueError(f"lens_wrappers contains class {cls!r} not present in light.")
            if cls not in lens_role_classes:
                raise ValueError(
                    f"lens_wrappers[{cls!r}] is unused because class {cls!r} has no 'lens' or 'lensed' role."
                )
            explicit_wrappers[cls] = validate_galaxy_identifier(wrapper_raw, name=f"lens_wrappers[{cls!r}]")

    resolved_wrappers: dict[str, str] = {}
    missing_wrappers: list[str] = []
    for cls in sorted(lens_role_classes):
        explicit = explicit_wrappers.get(cls)
        from_spec = norm_lenses[cls].wrapper_node if cls in norm_lenses else None
        if explicit is not None and from_spec is not None and explicit != from_spec:
            raise ValueError(
                f"Conflicting wrapper node for class {cls!r}: lens_wrappers[{cls!r}]={explicit!r} "
                f"vs lenses[{cls!r}].wrapper_node={from_spec!r}."
            )
        wrapper_label = explicit if explicit is not None else from_spec
        if wrapper_label is None:
            missing_wrappers.append(cls)
            continue
        if wrapper_label in normalized_light[cls]:
            raise ValueError(
                f"Wrapper node for class {cls!r} ({wrapper_label!r}) cannot match a galaxy node label in "
                f"light[{cls!r}]."
            )
        resolved_wrappers[cls] = wrapper_label
    if missing_wrappers:
        raise ValueError(
            "StaticLight requires a wrapper node (via lens_wrappers or LensSpec.wrapper_node) "
            f"for classes with 'lens' or 'lensed' role: {missing_wrappers}."
        )
    prepared = {cls: prepare_lens(spec) for cls, spec in sorted(norm_lenses.items())}
    return prepared, resolved_wrappers


def _survey_filter_names(obstable: ObsTable) -> tuple[str, ...]:
    """Return sorted unique non-empty filter names from the live ``ObsTable['filter']`` column."""
    if "filter" not in obstable:
        return ()
    raw = obstable["filter"]
    if isinstance(raw, str):
        if not raw.strip():
            return ()
        return _unique_obstable_filters(
            obstable, survey_name=str(obstable.survey_values.get("survey_name") or "")
        )
    if not isinstance(raw, pd.Series):
        return ()
    length = len(raw)
    cached = _SURVEY_FILTER_CACHE.get(obstable)
    if cached is not None and cached[0] == length:
        return cached[1]
    survey_name = str(obstable.survey_values.get("survey_name") or "")
    bands = tuple(sorted(_unique_obstable_filters(obstable, survey_name=survey_name)))
    _SURVEY_FILTER_CACHE[obstable] = (length, bands)
    return bands


def _deduplicate_group_truth_ids(class_comp_df: pd.DataFrame) -> list[int]:
    """Return the first ``truth_id`` per unique ``group_id`` in ascending ``truth_id`` order."""
    if len(class_comp_df) == 1:
        return [int(class_comp_df["truth_id"].iloc[0])]
    first = class_comp_df.drop_duplicates(subset=["group_id"], keep="first")
    return [int(tid) for tid in first["truth_id"].tolist()]


def _extract_role_center(
    row: pd.Series,
    role: str,
    node_label: str,
    ra_col: str,
    dec_col: str,
) -> tuple[float, float]:
    """Extract finite ``(ra, dec)`` [deg] center for a ``'sky'``, ``'lens'``, or ``'lensed'`` galaxy."""
    ctx = f"{node_label} ({role})"
    ra = require_float(row[ra_col], name=f"{ctx} {ra_col}")
    dec = require_float(row[dec_col], name=f"{ctx} {dec_col}")
    return ra, dec


def _extract_morph_params(row: pd.Series, cols: Mapping[str, str]) -> _MorphParams:
    """Extract and validate one Sersic morphology parameter tuple from ``row``."""
    return _MorphParams(
        n=require_float(row[cols["n"]], name=cols["n"], min_val=SERSIC_N_MIN, max_val=SERSIC_N_MAX),
        r_eff=require_float(row[cols["r_eff"]], name=cols["r_eff"], min_val=0.0, strict_min=True),
        q=require_float(row[cols["q"]], name=cols["q"], min_val=SERSIC_Q_MIN, max_val=SERSIC_Q_MAX),
        pa_deg=require_float(row[cols["pa"]], name=cols["pa"]),
    )


def _extract_component_jobs(row: pd.Series, schema: ParsedGalaxySchema) -> tuple[_ComponentJob, ...]:
    """Extract validated ``_ComponentJob`` specs for every component of one galaxy row."""
    jobs: list[_ComponentJob] = []
    for comp in schema.components:
        fluxes = {
            band: require_float(row[col], name=col, min_val=0.0) for band, col in comp.flux_cols.items()
        }
        if comp.achromatic:
            morph: _MorphParams | dict[str, _MorphParams] = _extract_morph_params(
                row, {p: c for p, c in comp.morph_cols.items() if isinstance(c, str)}
            )
        else:
            morph = {
                band: _extract_morph_params(
                    row, {p: c[band] if isinstance(c, dict) else c for p, c in comp.morph_cols.items()}
                )
                for band in comp.flux_cols
            }
        jobs.append(_ComponentJob(name=comp.name, fluxes=fluxes, morph=morph))
    return tuple(jobs)


def _build_param_patterns(
    light: Mapping[str, Mapping[str, str]],
    lens_wrappers: Mapping[str, str],
    prepared_lenses: Mapping[str, _PreparedLens],
) -> dict[str, tuple[str, ...]]:
    """Build the ``params`` mapping of sorted unique per-class parameter patterns."""
    params: dict[str, tuple[str, ...]] = {}
    for cls, role_map in light.items():
        pats = [f"{node}.*" for node in role_map]
        wrapper = lens_wrappers.get(cls)
        if wrapper is not None:
            pats.extend((f"{wrapper}.lens_ra", f"{wrapper}.lens_dec"))
        prepared = prepared_lenses.get(cls)
        if prepared is not None:
            pats.extend(prepared.dynamic_param_columns)
        if pats:
            params[cls] = tuple(sorted(set(pats)))
    return params


def _build_galaxy_job(
    row: pd.Series,
    *,
    cls: str,
    node_label: str,
    role: str,
    wrapper: str | None,
    schema: ParsedGalaxySchema,
    grid: SceneGrid,
    prepared: _PreparedLens | None,
) -> _GalaxyJob:
    """Build one unlensed or strong-lensed ``_GalaxyJob`` from a validated component row."""
    if role == "lensed":
        assert prepared is not None and wrapper is not None
        lens_ra, lens_dec = _extract_role_center(
            row, "lens", wrapper, f"{wrapper}.lens_ra", f"{wrapper}.lens_dec"
        )
        ra_gal, dec_gal = _extract_role_center(
            row, role, node_label, f"{node_label}.ra_gal", f"{node_label}.dec_gal"
        )
        lens_x, lens_y = sky_to_tangent(lens_ra, lens_dec, grid.ra0, grid.dec0)
        src_x, src_y = sky_to_tangent(ra_gal, dec_gal, lens_ra, lens_dec)
        param_values = tuple(require_float(row[col], name=col) for col in prepared.dynamic_param_columns)
        cx, cy = float(lens_x), float(lens_y)
        payload: _LensedPayload | None = _LensedPayload(
            prepared_lens=prepared,
            param_values=param_values,
            lens_x=cx,
            lens_y=cy,
            src_rel_lens_x=float(src_x),
            src_rel_lens_y=float(src_y),
        )
    else:
        ra_col, dec_col = (
            (f"{node_label}.ra_gal", f"{node_label}.dec_gal")
            if role == "sky"
            else (f"{wrapper}.lens_ra", f"{wrapper}.lens_dec")
        )
        ra, dec = _extract_role_center(row, role, node_label, ra_col, dec_col)
        cx_arr, cy_arr = sky_to_tangent(ra, dec, grid.ra0, grid.dec0)
        cx, cy, payload = float(cx_arr), float(cy_arr), None
    return _GalaxyJob(
        node_label=node_label,
        class_label=cls,
        cx=cx,
        cy=cy,
        components=_extract_component_jobs(row, schema),
        lens_payload=payload,
    )


class StaticLight(StaticLightStage):
    """Lazy per-scene stage rendering noise-free static galaxy light onto the scene grid.

    Declares ``scope = "scene"``, ``on_demand = True``, ``reads = ("components",)``, and
    ``writes = ("static_light",)``. Constructing or importing this stage without ``lenses``
    never imports optional ``[images]`` dependencies (including ``cloudpickle``).

    Parameters
    ----------
    light : Mapping[str, Mapping[str, str]]
        Mapping from simulation class label to ``{node_label: role}`` where each
        ``node_label`` matches an explicit :class:`~emulynx.images.GalaxyLight`
        label and ``role`` is ``"sky"``, ``"lens"``, or ``"lensed"``. An empty
        mapping is valid.
    lenses : Mapping[str, LensSpec] or None, optional
        Mapping from class label to :class:`~emulynx.images.LensSpec` supplying the
        ``caustics`` lens and column bindings. Required for every class with at least
        one ``"lensed"`` role; unused or extraneous keys are rejected.
    lens_wrappers : Mapping[str, str] or None, optional
        Mapping from class label to the strong-lens wrapper node label supplying
        ``<wrapper>.lens_ra`` and ``<wrapper>.lens_dec`` [deg]. Required for every
        class with a ``"lens"`` or ``"lensed"`` role unless supplied via
        ``LensSpec.wrapper_node``; conflicts, unused, and extraneous keys are rejected.

    Raises
    ------
    ImportError
        If a provided ``LensSpec`` requires optional ``[images]`` dependencies
        (``caustics``, ``caskade``, ``torch``) that are not installed.
    TypeError
        If ``light``, any class role map, ``lenses``, or ``lens_wrappers`` is not a
        ``Mapping``, any ``lenses`` value is not a :class:`~emulynx.images.LensSpec`,
        or a ``LensSpec.lens`` is not a ray-tracing ``caskade.Module``.
    ValueError
        If any class label, node label, or wrapper label is invalid, any role is not
        ``"sky"``, ``"lens"``, or ``"lensed"``, ``lenses`` omits a ``"lensed"`` class
        or has unused/extraneous keys, wrapper labels conflict, are missing, unused,
        extraneous, or collide with a node label in ``light[cls]``, or lens preparation
        fails validation in ``prepare_lens``.
    CompatibilityError
        If a provided ``LensSpec`` targets a non-``"torch"`` ``caustics`` backend.
    """

    reads: tuple[str, ...] = ("components",)

    def __init__(
        self,
        light: Mapping[str, Mapping[str, str]],
        *,
        lenses: Mapping[str, LensSpec] | None = None,
        lens_wrappers: Mapping[str, str] | None = None,
    ) -> None:
        norm_light, lens_role_classes, lensed_classes = _normalize_light(light)
        prepared_lenses, norm_wrappers = _resolve_lenses_and_wrappers(
            norm_light, lens_role_classes, lensed_classes, lenses, lens_wrappers
        )
        self._light: dict[str, dict[str, str]] = norm_light
        self._lens_wrappers: dict[str, str] = norm_wrappers
        self._prepared_lenses: dict[str, _PreparedLens] = prepared_lenses
        self.params = _build_param_patterns(norm_light, norm_wrappers, prepared_lenses)
        self.group_invariant_params = self.params.copy()

    def __getstate__(self) -> dict[str, Any]:
        """Serialize stage state, cloudpickling prepared lenses only when present."""
        state = self.__dict__.copy()
        if self._prepared_lenses:
            cloudpickle = import_cloudpickle()
            state["_prepared_lenses"] = {
                cls: dataclasses.replace(prep, stored_lens=cloudpickle.dumps(prep.stored_lens))
                for cls, prep in self._prepared_lenses.items()
            }
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore stage state, unpickling cloudpickled lenses only when present."""
        self.__dict__.update(state)
        if self._prepared_lenses:
            cloudpickle = import_cloudpickle()
            self._prepared_lenses = {
                cls: dataclasses.replace(prep, stored_lens=cloudpickle.loads(prep.stored_lens))
                for cls, prep in self._prepared_lenses.items()
            }

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Verify survey pixel scale, PSF metadata, and required ``group_cols`` for lens classes.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Square cutout width in pixels [px] (unused).
        output_path : pathlib.Path, optional
            Output directory path (unused).
        group_cols : mapping of str to str, optional
            Resolved per-class grouping column mapping. Required for every active
            class carrying a ``"lens"`` or ``"lensed"`` role.
        class_labels : sequence of str, optional
            Active class labels present in the run. When provided, inactive classes
            absent from ``class_labels`` skip the ``group_cols`` requirement.

        Raises
        ------
        CompatibilityError
            If ``survey_info.obstable`` lacks a uniform positive finite ``pixel_scale``
            [arcsec / pixel], has invalid/missing PSF width metadata, or omits
            ``group_cols[cls]`` for any active class with a ``"lens"`` or ``"lensed"`` role.
        """
        _ = (stamp_size, output_path)
        _survey_grid_summary(survey_info.obstable, survey_name=survey_info.survey_name)

        if class_labels is None:
            active_lens_classes = sorted(self._lens_wrappers)
        else:
            active_set = set(class_labels)
            active_lens_classes = sorted(cls for cls in self._lens_wrappers if cls in active_set)
        for cls in active_lens_classes:
            if group_cols is None or not group_cols.get(cls):
                raise CompatibilityError(
                    f"StaticLight class {cls!r} has a 'lens' or 'lensed' role and requires "
                    f"group_cols[{cls!r}]."
                )

    def run(self, work: Workspace) -> None:
        """Build a lazy ``StaticLightPlane`` for active ``'sky'``, ``'lens'``, and ``'lensed'`` galaxies.

        Reads ``work["components"]``, builds the deterministic north-up oversampled
        :class:`~emulynx.images.SceneGrid`, deduplicates each class by ``group_id`` using
        the first ``truth_id`` in canonical ascending order, validates finite fluxes,
        morphology, role centers, and dynamic lens parameters, projects sky positions via
        ``sky_to_tangent``, and writes a lazy :class:`~emulynx.images.StaticLightPlane`
        to ``work["static_light"]`` without importing optional ``[images]`` dependencies.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace supplying ``components``, ``survey_info``, and
            ``stamp_size``, and receiving ``static_light``.

        Raises
        ------
        KeyError
            If an active configured class is missing from ``components.params``, or a
            required galaxy flux, morphology, role-center, or lens parameter column is
            missing.
        ValueError
            If any galaxy flux, morphology parameter, lens parameter, or sky coordinate
            is non-finite or out of bounds, or if a node's columns fail galaxy schema
            parsing.
        CompatibilityError
            If ``work.survey_info.obstable`` lacks valid uniform ``pixel_scale`` or PSF
            metadata needed to build the scene grid.
        """
        components = work["components"]
        grid = build_scene_grid(components, work.survey_info, stamp_size=work.stamp_size)
        survey_bands = _survey_filter_names(work.survey_info.obstable)

        jobs: list[_GalaxyJob] = []
        for cls, role_map in self._light.items():
            if not role_map:
                continue
            class_comp_df = components.components.loc[components.components["class_label"] == cls]
            if class_comp_df.empty:
                continue
            cls_params = components.params[cls]
            rep_tids = _deduplicate_group_truth_ids(class_comp_df)
            wrapper = self._lens_wrappers.get(cls)
            prepared = self._prepared_lenses.get(cls)
            cols = [str(c) for c in cls_params.columns]
            schemas = {node_label: parse_galaxy_columns(cols, node_label) for node_label in role_map}
            for tid in rep_tids:
                row = cls_params.loc[tid]
                for node_label, role in role_map.items():
                    jobs.append(
                        _build_galaxy_job(
                            row,
                            cls=cls,
                            node_label=node_label,
                            role=role,
                            wrapper=wrapper,
                            schema=schemas[node_label],
                            grid=grid,
                            prepared=prepared,
                        )
                    )

        work["static_light"] = StaticLightPlane(
            grid=grid,
            jobs=tuple(jobs),
            survey_name=work.survey_info.survey_name,
            survey_bands=survey_bands,
        )
