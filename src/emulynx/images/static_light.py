"""Lazy per-scene ``StaticLight`` stage for rendering noise-free static galaxy light."""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from .._validation import require_float, require_nonempty_str
from ..exceptions import CompatibilityError
from ..sampler import check_psf_sigma_compatibility, sky_to_tangent
from ..stages import StaticLightStage
from ..workspace import Workspace
from ._render import StaticLightPlane, _ComponentJob, _GalaxyJob, _MorphParams
from ._sersic import (
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    SERSIC_Q_MAX,
    SERSIC_Q_MIN,
    ParsedGalaxySchema,
    parse_galaxy_columns,
    validate_galaxy_identifier,
)
from .grid import build_scene_grid, read_uniform_pixel_scale

__all__ = ["StaticLight"]

_VALID_ROLES: frozenset[str] = frozenset({"sky", "lens"})
_SURVEY_FILTER_CACHE: weakref.WeakKeyDictionary[ObsTable, tuple[object, int, int, tuple[str, ...]]] = (
    weakref.WeakKeyDictionary()
)


def _normalize_light_and_wrappers(
    light: Mapping[str, Mapping[str, str]],
    lens_wrappers: Mapping[str, str] | None,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Validate and normalize class-to-node role maps and required lens wrapper labels."""
    if not isinstance(light, Mapping):
        raise TypeError(f"StaticLight light must be a Mapping, got {type(light).__name__}.")
    normalized_light: dict[str, dict[str, str]] = {}
    lens_classes: set[str] = set()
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
            if role_raw == "lens":
                lens_classes.add(cls)
        normalized_light[cls] = dict(sorted(norm_roles.items()))

    resolved_wrappers: dict[str, str] = {}
    if lens_wrappers is not None:
        if not isinstance(lens_wrappers, Mapping):
            raise TypeError(
                f"StaticLight lens_wrappers must be a Mapping, got {type(lens_wrappers).__name__}."
            )
        for cls_raw, wrapper_raw in lens_wrappers.items():
            cls = require_nonempty_str(cls_raw, name="lens_wrappers class label")
            if cls not in normalized_light:
                raise ValueError(f"lens_wrappers contains class {cls!r} not present in light.")
            if cls not in lens_classes:
                raise ValueError(
                    f"lens_wrappers[{cls!r}] is unused because class {cls!r} has no 'lens' role."
                )
            wrapper_label = validate_galaxy_identifier(wrapper_raw, name=f"lens_wrappers[{cls!r}]")
            if wrapper_label in normalized_light[cls]:
                raise ValueError(
                    f"lens_wrappers[{cls!r}] ({wrapper_label!r}) cannot match a galaxy node label in "
                    f"light[{cls!r}]."
                )
            resolved_wrappers[cls] = wrapper_label

    missing_wrappers = sorted(lens_classes - resolved_wrappers.keys())
    if missing_wrappers:
        raise ValueError(
            f"StaticLight requires lens_wrappers entries for classes with 'lens' role: {missing_wrappers}."
        )
    return dict(sorted(normalized_light.items())), dict(sorted(resolved_wrappers.items()))


def _filter_column_token(series: pd.Series) -> tuple[object, int, int]:
    """Return an O(1) identity token tied to the live backing buffer of ``series``."""
    vals = series._values
    if isinstance(vals, np.ndarray):
        base = vals.base if vals.base is not None else vals
        return (base, int(vals.ctypes.data), vals.size)
    return (vals, 0, len(vals))


def _survey_filter_names(obstable: ObsTable) -> tuple[str, ...]:
    """Return sorted unique non-empty filter names from the live ``ObsTable['filter']`` column."""
    if "filter" not in obstable:
        return ()
    raw = obstable["filter"]
    if isinstance(raw, str):
        return (raw,) if raw.strip() else ()
    if not isinstance(raw, pd.Series):
        return ()
    base, data_ptr, length = _filter_column_token(raw)
    cached = _SURVEY_FILTER_CACHE.get(obstable)
    if cached is not None and cached[0] is base and cached[1] == data_ptr and cached[2] == length:
        return cached[3]
    bands = tuple(sorted({str(v) for v in pd.unique(raw) if not pd.isna(v) and str(v).strip()}))
    _SURVEY_FILTER_CACHE[obstable] = (base, data_ptr, length, bands)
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
    """Extract and validate finite ``(ra, dec)`` [deg] center for a ``'sky'`` or ``'lens'`` galaxy."""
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
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Build separate ``params`` and ``group_invariant_params`` dicts of sorted tuples."""
    params: dict[str, tuple[str, ...]] = {}
    group_inv: dict[str, tuple[str, ...]] = {}
    for cls, role_map in light.items():
        pats = [f"{node}.*" for node in role_map]
        wrapper = lens_wrappers.get(cls)
        if wrapper is not None:
            pats.extend((f"{wrapper}.lens_ra", f"{wrapper}.lens_dec"))
        if pats:
            sorted_pats = tuple(sorted(pats))
            params[cls] = sorted_pats
            group_inv[cls] = sorted_pats
    return params, group_inv


class StaticLight(StaticLightStage):
    """Lazy per-scene stage rendering noise-free static galaxy light onto the scene grid.

    Declares ``scope = "scene"``, ``on_demand = True``, ``reads = ("components",)``, and
    ``writes = ("static_light",)``. Constructing or importing this stage never imports
    optional ``[images]`` dependencies.

    Parameters
    ----------
    light : Mapping[str, Mapping[str, str]]
        Mapping from simulation class label to ``{node_label: role}`` where each
        ``node_label`` matches an explicit :class:`~emulynx.images.GalaxyLight`
        label and ``role`` is ``"sky"`` or ``"lens"``. An empty mapping is valid.
    lens_wrappers : Mapping[str, str] or None, optional
        Mapping from class label to the strong-lens wrapper node label supplying
        ``<wrapper>.lens_ra`` and ``<wrapper>.lens_dec`` [deg]. Required for every
        class with at least one ``"lens"`` role; unused or extraneous keys are rejected.

    Raises
    ------
    TypeError
        If ``light``, any class role map, or ``lens_wrappers`` is not a ``Mapping``.
    ValueError
        If any class label, node label, or wrapper label is invalid, any role is not
        ``"sky"`` or ``"lens"``, ``lens_wrappers`` omits a class with a ``"lens"`` role,
        or ``lens_wrappers`` contains an unused, extraneous, or node-colliding label.
    """

    reads: tuple[str, ...] = ("components",)

    def __init__(
        self,
        light: Mapping[str, Mapping[str, str]],
        *,
        lens_wrappers: Mapping[str, str] | None = None,
    ) -> None:
        norm_light, norm_wrappers = _normalize_light_and_wrappers(light, lens_wrappers)
        self._light: dict[str, dict[str, str]] = norm_light
        self._lens_wrappers: dict[str, str] = norm_wrappers
        params, group_inv = _build_param_patterns(norm_light, norm_wrappers)
        self.params = params
        self.group_invariant_params = group_inv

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
            class carrying a ``"lens"`` role.
        class_labels : sequence of str, optional
            Active class labels present in the run. When provided, inactive classes
            absent from ``class_labels`` skip the ``group_cols`` requirement.

        Raises
        ------
        CompatibilityError
            If ``survey_info.obstable`` lacks a uniform positive finite ``pixel_scale``
            [arcsec / pixel], has invalid/missing PSF width metadata, or omits
            ``group_cols[cls]`` for any active class with a ``"lens"`` role.
        """
        _ = (stamp_size, output_path)
        read_uniform_pixel_scale(survey_info.obstable, survey_name=survey_info.survey_name)
        try:
            check_psf_sigma_compatibility(survey_info.obstable)
        except (ValueError, TypeError) as exc:
            raise CompatibilityError(
                f"Survey {survey_info.survey_name!r} has invalid PSF width metadata: {exc}"
            ) from exc

        if class_labels is None:
            active_lens_classes = sorted(self._lens_wrappers)
        else:
            active_set = set(class_labels)
            active_lens_classes = sorted(cls for cls in self._lens_wrappers if cls in active_set)
        for cls in active_lens_classes:
            if group_cols is None or not group_cols.get(cls):
                raise CompatibilityError(
                    f"StaticLight class {cls!r} has a 'lens' role and requires group_cols[{cls!r}]."
                )

    def run(self, work: Workspace) -> None:
        """Build a lazy ``StaticLightPlane`` for all active ``'sky'`` and ``'lens'`` galaxies.

        Reads ``work["components"]``, builds the deterministic north-up oversampled
        :class:`~emulynx.images.SceneGrid`, deduplicates each class by ``group_id`` using
        the first ``truth_id`` in canonical ascending order, validates finite fluxes,
        morphology, and role centers, projects sky positions via ``sky_to_tangent``, and
        writes a lazy :class:`~emulynx.images.StaticLightPlane` to ``work["static_light"]``
        without importing optional ``[images]`` dependencies.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace supplying ``components``, ``survey_info``, and
            ``stamp_size``, and receiving ``static_light``.

        Raises
        ------
        KeyError
            If an active configured class is missing from ``components.params``, or a
            required galaxy flux, morphology, or role-center column is missing.
        ValueError
            If any galaxy flux, morphology parameter, or sky coordinate is non-finite or
            out of bounds, or if a node's columns fail galaxy schema parsing.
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
            cols = [str(c) for c in cls_params.columns]
            schemas = {node_label: parse_galaxy_columns(cols, node_label) for node_label in role_map}
            center_cols = {
                node_label: (
                    (f"{node_label}.ra_gal", f"{node_label}.dec_gal")
                    if role == "sky"
                    else (f"{wrapper}.lens_ra", f"{wrapper}.lens_dec")
                )
                for node_label, role in role_map.items()
            }
            for tid in rep_tids:
                row = cls_params.loc[tid]
                for node_label, role in role_map.items():
                    ra_col, dec_col = center_cols[node_label]
                    ra, dec = _extract_role_center(row, role, node_label, ra_col, dec_col)
                    cx, cy = sky_to_tangent(ra, dec, grid.ra0, grid.dec0)
                    jobs.append(
                        _GalaxyJob(
                            node_label=node_label,
                            class_label=cls,
                            role=role,
                            cx=float(cx),
                            cy=float(cy),
                            components=_extract_component_jobs(row, schemas[node_label]),
                        )
                    )

        work["static_light"] = StaticLightPlane(
            grid=grid,
            jobs=tuple(jobs),
            survey_name=work.survey_info.survey_name,
            survey_bands=survey_bands,
        )
