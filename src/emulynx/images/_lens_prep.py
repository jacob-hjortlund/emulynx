"""Strong-lens specification and lazy ``caustics``/``caskade`` lens preparation helpers."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..exceptions import CompatibilityError
from ._optional import import_caskade, import_caustics, import_torch
from ._sersic import validate_galaxy_identifier

__all__ = ["LensSpec", "extract_lens_centers", "prepare_lens"]

_NO_DAG_HINT: str = "never pass DAG nodes, callables, or numeric objects"


def _validate_token(val: Any, *, name: str, hint: str = "") -> str:
    """Validate a non-empty string with no whitespace, raising TypeError on non-str."""
    if not isinstance(val, str):
        raise TypeError(f"{name} must be a string{f' ({hint})' if hint else ''}, got {type(val).__name__}.")
    if not val or any(ch.isspace() for ch in val):
        raise ValueError(f"{name} must be a non-empty string without whitespace, got {val!r}.")
    return val


def _validate_col_ref(val: Any, *, key: str, system_node: str | None) -> str:
    """Validate one mapping value as ``'<node>.<col>'`` or short ``'<col>'``."""
    col = _validate_token(val, name=f"LensSpec lens_parameters[{key!r}]", hint=_NO_DAG_HINT)
    if "*" in col:
        raise ValueError(f"Wildcard '*' is forbidden in lens_parameters[{key!r}], got {col!r}.")
    node_part, sep, col_part = col.partition(".")
    if sep:
        if not node_part or not col_part or "." in col_part:
            raise ValueError(
                f"Invalid ref {col!r} for lens_parameters[{key!r}]; use '<node>.<col>' or '<col>'."
            )
    elif system_node is None:
        raise ValueError(f"Short ref {col!r} for lens_parameters[{key!r}] requires system_node.")
    return col


@dataclass(frozen=True)
class LensSpec:
    """Strong-lens specification binding a ``caustics`` lens to string table columns.

    Performs strict string-only validation at construction without importing optional
    ``[images]`` packages (``caustics``, ``caskade``, ``torch``).

    Parameters
    ----------
    lens : Any
        ``caustics`` lens model (e.g., ``SIE`` or ``SinglePlane``); never mutated.
    lens_parameters : Mapping[str, str] or Sequence[str]
        Mapping from ``"<mod>.<param>"`` to ``"<node>.<col>"`` or ``"<col>"``, or a
        non-string sequence mapped to ``"<system_node>.<mod>_<param>"``.
    system_node : str or None, optional
        Upstream lens system node label; auto-maps ``"<lens.name>.z_s"`` unless overridden.
    wrapper_node : str or None, optional
        Optional wrapper node supplying ``<wrapper>.lens_ra`` and ``<wrapper>.lens_dec`` [deg].

    Raises
    ------
    TypeError
        If ``lens_parameters`` is invalid or contains non-``str`` entries.
    ValueError
        If ``lens`` is ``None``, keys/refs are malformed, sequence keys repeat, or ``system_node`` is missing.
    """

    lens: Any
    lens_parameters: Mapping[str, str] | Sequence[str]
    system_node: str | None = None
    wrapper_node: str | None = None

    def __post_init__(self) -> None:
        if self.lens is None:
            raise ValueError("LensSpec lens must not be None.")
        if self.system_node is not None:
            validate_galaxy_identifier(self.system_node, name="system_node")
        if self.wrapper_node is not None:
            validate_galaxy_identifier(self.wrapper_node, name="wrapper_node")

        raw = self.lens_parameters
        if isinstance(raw, Mapping):
            norm_map = {
                (k := _validate_token(kr, name="lens_parameters key")): _validate_col_ref(
                    vr, key=k, system_node=self.system_node
                )
                for kr, vr in raw.items()
            }
            object.__setattr__(self, "lens_parameters", norm_map)
        elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
            items = tuple(_validate_token(e, name="lens_parameters entry", hint=_NO_DAG_HINT) for e in raw)
            if len(set(items)) != len(items):
                raise ValueError("LensSpec lens_parameters sequence must not contain duplicate keys.")
            if items and self.system_node is None:
                raise ValueError("LensSpec requires system_node for non-empty sequence lens_parameters.")
            object.__setattr__(self, "lens_parameters", items)
        else:
            raise TypeError(
                f"lens_parameters must be Mapping[str, str] or Sequence[str], got {type(raw).__name__}."
            )


_CoordRef = tuple[int | None, float, int | None]


@dataclass(frozen=True)
class _PreparedLens:
    """Prepared CPU float64 copy of a caustics lens with parameter order and center metadata."""

    stored_lens: Any
    dynamic_param_columns: tuple[str, ...]
    center_refs: tuple[tuple[_CoordRef, _CoordRef], ...]
    has_component_centers: bool


def _lens_param_index(lens: Any, caskade: Any) -> dict[str, Any]:
    """Map every non-pointer ``caskade.Param`` of ``lens`` to ``'<module.name>.<key>'``."""
    index: dict[str, Any] = {}
    for node in lens.topological_ordering():
        if isinstance(node, caskade.Module):
            for key, child in node.children.items():
                if isinstance(child, caskade.Param) and not child.pointer:
                    full_key = f"{node.name}.{key}"
                    if (existing := index.get(full_key)) is not None and existing is not child:
                        raise ValueError(f"Duplicate param key {full_key!r}; give modules distinct `name=`.")
                    index[full_key] = child
    return index


def _resolve_lens_param_map(spec: LensSpec, lens_name: str, index: Mapping[str, Any]) -> dict[str, str]:
    """Resolve ``LensSpec`` parameter entries and automatic ``z_s`` into ``{lens_key: col}``."""
    z_s_key = f"{lens_name}.z_s"
    if isinstance(spec.lens_parameters, Mapping):
        resolved = {k: v if "." in v else f"{spec.system_node}.{v}" for k, v in spec.lens_parameters.items()}
    else:
        if z_s_key in spec.lens_parameters:
            raise ValueError(
                f"Sequence lens_parameters cannot include {z_s_key!r}; pass a mapping to override."
            )
        resolved = {k: f"{spec.system_node}.{k.replace('.', '_')}" for k in spec.lens_parameters}

    if spec.system_node is not None and z_s_key in index and z_s_key not in resolved:
        resolved[z_s_key] = f"{spec.system_node}.z_s"
    return resolved


def _resolve_center_coord(param: Any, dyn_idx: Mapping[int, int], topo_idx: Mapping[int, int]) -> _CoordRef:
    """Resolve a sub-lens ``x0``/``y0`` Param to ``(dyn_idx, static_val, ptr_topo_idx)``."""
    pid = id(param)
    if pid in dyn_idx:
        return dyn_idx[pid], 0.0, None
    if param.pointer and any(id(n) in dyn_idx for n in param.topological_ordering()):
        return None, 0.0, topo_idx[pid]
    return None, float(param.value), None


def _extract_center_refs(
    stored_lens: Any, caskade: Any, dyn_idx: Mapping[int, int]
) -> tuple[tuple[_CoordRef, _CoordRef], ...]:
    """Extract fallback ``(x0, y0)`` center lookups for all sub-modules owning both params."""
    topo = stored_lens.topological_ordering()
    topo_idx = {id(node): idx for idx, node in enumerate(topo)}
    refs: list[tuple[_CoordRef, _CoordRef]] = []
    for node in topo:
        if isinstance(node, caskade.Module):
            x0_p, y0_p = node.children.get("x0"), node.children.get("y0")
            if isinstance(x0_p, caskade.Param) and isinstance(y0_p, caskade.Param):
                refs.append(
                    (
                        _resolve_center_coord(x0_p, dyn_idx, topo_idx),
                        _resolve_center_coord(y0_p, dyn_idx, topo_idx),
                    )
                )
    return tuple(refs)


def _eval_coord(ref: _CoordRef, param_values: Sequence[float], topo: Sequence[Any] | None) -> float:
    """Evaluate one ``_CoordRef`` tuple to a float coordinate [arcsec]."""
    dyn_idx, static_val, ptr_idx = ref
    if ptr_idx is not None and topo is not None:
        return float(topo[ptr_idx].value)
    return float(param_values[dyn_idx]) if dyn_idx is not None else static_val


def _deepcopy_detached_lens(lens: Any, caskade: Any, torch: Any) -> Any:
    """Deep-copy ``lens`` isolating upward ``_parents`` links and detaching all ``Param`` tensors."""
    memo: dict[int, Any] = {}
    for node in lens.topological_ordering():
        if hasattr(node, "_parents"):
            memo[id(node._parents)] = set()
        if isinstance(node, caskade.Param) and not node.pointer:
            for val in (node.value, *node.valid):
                if isinstance(val, torch.Tensor):
                    memo[id(val)] = val.detach().clone()
    copied = copy.deepcopy(lens, memo)
    for node in copied.topological_ordering():
        for child in node.children.values():
            child.parents.add(node)
    return copied


def prepare_lens(spec: LensSpec) -> _PreparedLens:
    """Validate and deep-copy a ``caustics`` lens onto CPU ``torch.float64`` for rendering.

    Parameters
    ----------
    spec : LensSpec
        Validated lens specification containing the ``caustics`` lens and column mapping.

    Returns
    -------
    _PreparedLens
        Frozen container with the prepared CPU ``float64`` copy, ordered dynamic column
        names, fallback sub-lens center refs, and ``component_centers`` flag.

    Raises
    ------
    ImportError
        If optional ``[images]`` dependencies (``caustics``, ``caskade``, ``torch``) are missing.
    CompatibilityError
        If ``caustics.backend.backend`` is not ``"torch"``.
    TypeError
        If ``spec.lens`` is not a ray-tracing ``caskade.Module``.
    ValueError
        If module names collide, mapped keys are unknown, ``"<lens.name>.z_s"`` is in a
        sequence, shared params conflict, any unmapped param has ``value is None``, or any
        unindexed/orphan dynamic ``Param`` remains unreachable from module children.
    """
    caustics = import_caustics()
    if caustics.backend.backend != "torch":
        raise CompatibilityError(f"Strong lensing requires torch backend, got {caustics.backend.backend!r}.")

    caskade, torch = import_caskade(), import_torch()
    if not isinstance(spec.lens, caskade.Module) or not callable(getattr(spec.lens, "raytrace", None)):
        raise TypeError(
            f"LensSpec lens must be a caustics Module with raytrace(), got {type(spec.lens).__name__}."
        )

    index = _lens_param_index(spec.lens, caskade)
    resolved_map = _resolve_lens_param_map(spec, spec.lens.name, index)
    if unknown := sorted(set(resolved_map) - set(index)):
        raise ValueError(f"Unknown lens parameter key(s) {unknown}. Available keys: {sorted(index)}.")

    mapped_ids: dict[int, tuple[str, str]] = {}
    for key, col in resolved_map.items():
        pid = id(index[key])
        if (prev := mapped_ids.get(pid)) is not None and prev[1] != col:
            raise ValueError(f"Shared Param {prev[0]!r}/{key!r} conflicts: {prev[1]!r} vs {col!r}.")
        mapped_ids[pid] = (key, col)

    if unset := sorted(k for k, p in index.items() if p.value is None and id(p) not in mapped_ids):
        raise ValueError(f"Unmapped lens parameter(s) {unset} have value=None. Available: {sorted(index)}.")

    stored_lens = _deepcopy_detached_lens(spec.lens, caskade, torch)
    stored_index = _lens_param_index(stored_lens, caskade)
    col_by_id = {id(stored_index[key]): col for key, col in resolved_map.items()}
    for pid, param in {id(p): p for p in stored_index.values()}.items():
        if pid in col_by_id:
            param.to_dynamic()
        else:
            param.to_static()

    with torch.no_grad():
        stored_lens.to(device="cpu", dtype=torch.float64)
    dynamic_params = tuple(stored_lens.dynamic_params)
    if unindexed := [p.name for p in dynamic_params if id(p) not in col_by_id]:
        raise ValueError(f"Unindexed/orphan dynamic Param(s) {unindexed} cannot be bound by LensSpec.")
    dynamic_idx_by_id = {id(p): idx for idx, p in enumerate(dynamic_params)}
    return _PreparedLens(
        stored_lens=stored_lens,
        dynamic_param_columns=tuple(col_by_id[id(p)] for p in dynamic_params),
        center_refs=_extract_center_refs(stored_lens, caskade, dynamic_idx_by_id),
        has_component_centers=callable(getattr(stored_lens, "component_centers", None)),
    )


def extract_lens_centers(
    prepared: _PreparedLens, param_values: Sequence[float], x_params: Any
) -> list[tuple[float, float]]:
    """Extract sub-lens component centers ``(x0, y0)`` [arcsec] for singularity avoidance.

    Parameters
    ----------
    prepared : _PreparedLens
        Prepared lens returned by :func:`prepare_lens`.
    param_values : Sequence[float]
        Dynamic parameter scalar values matching ``prepared.dynamic_param_columns``.
    x_params : Any
        Backend tensor matching ``prepared.stored_lens.dynamic_params``; ignored when static.

    Returns
    -------
    list of tuple of (float, float)
        Sub-lens centers ``[(x0_k, y0_k), ...]`` in lens-plane coordinates [arcsec].
    """
    stored = prepared.stored_lens
    if prepared.has_component_centers:
        raw = (
            stored.component_centers(params=x_params)
            if prepared.dynamic_param_columns
            else stored.component_centers()
        )
        arr = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
        return [(float(row[0]), float(row[1])) for row in arr]
    if any(x0[2] is not None or y0[2] is not None for x0, y0 in prepared.center_refs):
        caskade = import_caskade()
        topo = stored.topological_ordering()
        with caskade.ActiveContext(stored):
            if prepared.dynamic_param_columns:
                stored.fill_params(x_params)
            return [
                (_eval_coord(x0, param_values, topo), _eval_coord(y0, param_values, topo))
                for x0, y0 in prepared.center_refs
            ]
    return [
        (_eval_coord(x0, param_values, None), _eval_coord(y0, param_values, None))
        for x0, y0 in prepared.center_refs
    ]
