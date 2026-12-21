"""Lazy per-scene ``StaticLight`` stage metadata and compatibility validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from lightcurvelynx.survey_info import SurveyInfo

from .._validation import require_nonempty_str
from ..exceptions import CompatibilityError
from ..sampler import check_psf_sigma_compatibility
from ..stages import StaticLightStage
from ..workspace import Workspace
from ._sersic import validate_galaxy_identifier
from .grid import read_uniform_pixel_scale

__all__ = ["StaticLight"]

_VALID_ROLES: frozenset[str] = frozenset({"sky", "lens"})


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
            resolved_wrappers[cls] = validate_galaxy_identifier(wrapper_raw, name=f"lens_wrappers[{cls!r}]")

    missing_wrappers = sorted(lens_classes - resolved_wrappers.keys())
    if missing_wrappers:
        raise ValueError(
            f"StaticLight requires lens_wrappers entries for classes with 'lens' role: {missing_wrappers}."
        )
    return dict(sorted(normalized_light.items())), dict(sorted(resolved_wrappers.items()))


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
        or ``lens_wrappers`` contains an unused or extraneous class key.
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
        """Execute static galaxy light rendering for the scene.

        Parameters
        ----------
        work : Workspace
            Per-scene workspace supplying ``components`` and receiving ``static_light``.

        Raises
        ------
        NotImplementedError
            Always raised until scene rendering is implemented.
        """
        _ = work
        raise NotImplementedError("StaticLight.run(work) is not yet implemented.")
