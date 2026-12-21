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
    if "." in col:
        node_part, _, col_part = col.partition(".")
        if not node_part or not col_part or "." in col_part:
            raise ValueError(
                f"LensSpec lens_parameters[{key!r}] must be '<node>.<col>' or '<col>', got {col!r}."
            )
    elif system_node is None:
        raise ValueError(
            f"LensSpec lens_parameters[{key!r}]={col!r} omits '<node>.' and requires system_node."
        )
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
        Mapping from ``"<mod>.<param>"`` to ``"<node>.<col>"`` or short ``"<col>"``, or a
        non-string sequence of lens keys mapped to ``"<system_node>.<mod>_<param>"``.
    system_node : str or None, optional
        Upstream lens system node label (e.g., ``CausticsStrongLensSystem``). Required for
        non-empty sequences and short column names; auto-maps ``"<lens.name>.z_s"`` to
        ``"<system_node>.z_s"`` unless explicitly overridden in a mapping.
    wrapper_node : str or None, optional
        Optional wrapper node label supplying ``<wrapper>.lens_ra`` and ``<wrapper>.lens_dec`` [deg].

    Raises
    ------
    TypeError
        If ``lens_parameters`` is not a ``Mapping`` or non-string ``Sequence``, or has non-``str`` items.
    ValueError
        If ``lens`` is ``None``, identifiers/column refs are malformed, sequence keys repeat,
        or ``system_node`` is missing when required.
    """

    lens: Any
    lens_parameters: Mapping[str, str] | Sequence[str]
    system_node: str | None = None
    wrapper_node: str | None = None

    def __post_init__(self) -> None:
        if self.lens is None:
            raise ValueError("LensSpec lens must not be None.")
        sys_node = (
            validate_galaxy_identifier(self.system_node, name="system_node")
            if self.system_node is not None
            else None
        )
        wrap_node = (
            validate_galaxy_identifier(self.wrapper_node, name="wrapper_node")
            if self.wrapper_node is not None
            else None
        )
        object.__setattr__(self, "system_node", sys_node)
        object.__setattr__(self, "wrapper_node", wrap_node)

        raw = self.lens_parameters
        if isinstance(raw, Mapping):
            norm_map = {
                (k := _validate_token(kr, name="LensSpec lens_parameters key")): _validate_col_ref(
                    vr, key=k, system_node=sys_node
                )
                for kr, vr in raw.items()
            }
            object.__setattr__(self, "lens_parameters", norm_map)
        elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
            items = tuple(
                _validate_token(entry, name="LensSpec lens_parameters entry", hint=_NO_DAG_HINT)
                for entry in raw
            )
            if len(set(items)) != len(items):
                raise ValueError("LensSpec lens_parameters sequence must not contain duplicate keys.")
            if items and sys_node is None:
                raise ValueError("LensSpec requires system_node for non-empty sequence lens_parameters.")
            object.__setattr__(self, "lens_parameters", items)
        else:
            raise TypeError(
                "LensSpec lens_parameters must be a Mapping[str, str] or non-string Sequence[str], "
                f"got {type(raw).__name__}."
            )


@dataclass(frozen=True)
class _CenterRef:
    """Dynamic/pointer index or static coordinate [arcsec] for one sub-lens ``(x0, y0)``."""

    x0_idx: int | None
    x0_val: float
    y0_idx: int | None
    y0_val: float
    x0_ptr_idx: int | None = None
    y0_ptr_idx: int | None = None


@dataclass(frozen=True)
class _PreparedLens:
    """Prepared CPU float64 copy of a caustics lens with parameter order and center metadata."""

    stored_lens: Any
    dynamic_param_columns: tuple[str, ...]
    center_refs: tuple[_CenterRef, ...]
    has_component_centers: bool


def _lens_param_index(lens: Any, caskade: Any) -> dict[str, Any]:
    """Map every non-pointer ``caskade.Param`` of ``lens`` to ``'<module.name>.<key>'``."""
    index: dict[str, Any] = {}
    for node in lens.topological_ordering():
        if isinstance(node, caskade.Module):
            for key, child in node.children.items():
                if isinstance(child, caskade.Param) and not child.pointer:
                    full_key = f"{node.name}.{key}"
                    existing = index.get(full_key)
                    if existing is not None and existing is not child:
                        raise ValueError(
                            f"Two different parameters share key {full_key!r}; give modules distinct `name=`."
                        )
                    index.setdefault(full_key, child)
    return index


def _resolve_lens_param_map(spec: LensSpec, lens_name: str, index: Mapping[str, Any]) -> dict[str, str]:
    """Resolve ``LensSpec`` parameter entries and automatic ``z_s`` into ``{lens_key: col}``."""
    z_s_key = f"{lens_name}.z_s"
    if isinstance(spec.lens_parameters, Mapping):
        resolved = {k: v if "." in v else f"{spec.system_node}.{v}" for k, v in spec.lens_parameters.items()}
    else:
        if z_s_key in spec.lens_parameters:
            raise ValueError(
                f"Sequence lens_parameters may not include {z_s_key!r}; it auto-maps to "
                f"'{spec.system_node}.z_s'. Pass a mapping to override it."
            )
        resolved = {k: f"{spec.system_node}.{k.replace('.', '_')}" for k in spec.lens_parameters}
        if len(set(resolved.values())) != len(resolved):
            raise ValueError("Sequence lens_parameters contains keys colliding on the same column name.")

    if spec.system_node is not None and z_s_key in index and z_s_key not in resolved:
        auto_zs = f"{spec.system_node}.z_s"
        if not isinstance(spec.lens_parameters, Mapping) and auto_zs in resolved.values():
            raise ValueError(f"Sequence lens_parameters collides with auto-mapped {auto_zs!r}.")
        resolved[z_s_key] = auto_zs
    return resolved


def _scalar_float(val: Any) -> float:
    """Convert a scalar Python/NumPy/Torch value to ``float``, detaching tensors if needed."""
    return float(val.detach() if hasattr(val, "detach") else val)


def _resolve_center_coord(
    param: Any, dynamic_idx_by_id: Mapping[int, int], topo_idx_by_id: Mapping[int, int]
) -> tuple[int | None, float, int | None]:
    """Resolve a sub-lens ``x0``/``y0`` Param to ``(dyn_idx, static_val, ptr_topo_idx)``."""
    pid = id(param)
    if pid in dynamic_idx_by_id:
        return dynamic_idx_by_id[pid], 0.0, None
    if not param.pointer:
        return None, _scalar_float(param.value), None
    if any(id(node) in dynamic_idx_by_id for node in param.topological_ordering()):
        return None, 0.0, topo_idx_by_id[pid]
    val = param.value
    if val is None:
        return None, 0.0, topo_idx_by_id[pid]
    return None, _scalar_float(val), None


def _extract_center_refs(
    stored_lens: Any, caskade: Any, dynamic_idx_by_id: Mapping[int, int]
) -> tuple[_CenterRef, ...]:
    """Extract fallback ``(x0, y0)`` center lookups for all sub-modules owning both params."""
    topo = stored_lens.topological_ordering()
    topo_idx_by_id = {id(node): idx for idx, node in enumerate(topo)}
    refs: list[_CenterRef] = []
    for node in topo:
        if not isinstance(node, caskade.Module):
            continue
        x0_p, y0_p = node.children.get("x0"), node.children.get("y0")
        if not (isinstance(x0_p, caskade.Param) and isinstance(y0_p, caskade.Param)):
            continue
        x0_idx, x0_val, x0_ptr = _resolve_center_coord(x0_p, dynamic_idx_by_id, topo_idx_by_id)
        y0_idx, y0_val, y0_ptr = _resolve_center_coord(y0_p, dynamic_idx_by_id, topo_idx_by_id)
        refs.append(_CenterRef(x0_idx, x0_val, y0_idx, y0_val, x0_ptr, y0_ptr))
    return tuple(refs)


def _resolve_ref_pair(
    ref: _CenterRef, param_values: Sequence[float], topo: Sequence[Any] | None
) -> tuple[float, float]:
    """Resolve one ``_CenterRef`` pair to ``(x0, y0)`` [arcsec]."""
    x0 = (
        _scalar_float(topo[ref.x0_ptr_idx].value)
        if ref.x0_ptr_idx is not None and topo is not None
        else (float(param_values[ref.x0_idx]) if ref.x0_idx is not None else ref.x0_val)
    )
    y0 = (
        _scalar_float(topo[ref.y0_ptr_idx].value)
        if ref.y0_ptr_idx is not None and topo is not None
        else (float(param_values[ref.y0_idx]) if ref.y0_idx is not None else ref.y0_val)
    )
    return x0, y0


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
        If ``spec`` is not a :class:`LensSpec` or ``spec.lens`` is not a ray-tracing ``caskade.Module``.
    ValueError
        If module names collide, mapped keys are unknown, ``"<lens.name>.z_s"`` is in a
        sequence, shared params conflict, or any unmapped param has ``value is None``.
    """
    if not isinstance(spec, LensSpec):
        raise TypeError(f"prepare_lens expects a LensSpec, got {type(spec).__name__}.")

    caustics = import_caustics()
    if caustics.backend.backend != "torch":
        raise CompatibilityError(
            "StaticLight strong lensing requires CASKADE_BACKEND='torch' "
            f"(caustics backend == 'torch'), got {caustics.backend.backend!r}."
        )

    caskade, torch = import_caskade(), import_torch()
    if not isinstance(spec.lens, caskade.Module) or not callable(getattr(spec.lens, "raytrace", None)):
        raise TypeError(
            f"LensSpec lens must be a caustics lens Module with raytrace(), got {type(spec.lens).__name__}."
        )

    index = _lens_param_index(spec.lens, caskade)
    resolved_map = _resolve_lens_param_map(spec, spec.lens.name, index)
    if unknown := sorted(set(resolved_map) - set(index)):
        raise ValueError(f"Unknown lens parameter key(s) {unknown}. Available keys: {sorted(index)}.")

    mapped_ids: dict[int, tuple[str, str]] = {}
    for key, col in resolved_map.items():
        pid = id(index[key])
        if (prev := mapped_ids.get(pid)) is not None and prev[1] != col:
            raise ValueError(
                f"Shared Param {prev[0]!r}/{key!r} maps to conflicting columns {prev[1]!r} and {col!r}."
            )
        mapped_ids[pid] = (key, col)

    if unset := sorted(k for k, p in index.items() if p.value is None and id(p) not in mapped_ids):
        raise ValueError(f"Unmapped lens parameter(s) {unset} have value=None. Available: {sorted(index)}.")

    stored_lens = copy.deepcopy(spec.lens)
    stored_index = _lens_param_index(stored_lens, caskade)
    col_by_id = {id(stored_index[key]): col for key, col in resolved_map.items()}
    unique_params = {id(p): p for p in stored_index.values()}
    for pid, param in unique_params.items():
        param.to_dynamic() if pid in col_by_id else param.to_static()

    with torch.no_grad():
        stored_lens.to(device="cpu", dtype=torch.float64)
    for param in unique_params.values():
        val = param.value
        if isinstance(val, torch.Tensor) and val.requires_grad:
            param.value = val.detach()
    dynamic_params = tuple(stored_lens.dynamic_params)
    dynamic_idx_by_id = {id(p): idx for idx, p in enumerate(dynamic_params)}
    return _PreparedLens(
        stored_lens=stored_lens,
        dynamic_param_columns=tuple(col_by_id[id(p)] for p in dynamic_params),
        center_refs=_extract_center_refs(stored_lens, caskade, dynamic_idx_by_id),
        has_component_centers=callable(getattr(stored_lens, "component_centers", None)),
    )


def extract_lens_centers(
    prepared: _PreparedLens,
    param_values: Sequence[float],
    x_params: Any,
) -> list[tuple[float, float]]:
    """Extract sub-lens component centers ``(x0, y0)`` [arcsec] for singularity avoidance.

    Parameters
    ----------
    prepared : _PreparedLens
        Prepared lens returned by :func:`prepare_lens`.
    param_values : Sequence[float]
        Dynamic parameter scalar values ordered identically to ``prepared.dynamic_param_columns``.
    x_params : Any
        Backend tensor sequence (or 1D tensor) matching ``prepared.stored_lens.dynamic_params``;
        ignored when ``prepared.dynamic_param_columns`` is empty.

    Returns
    -------
    list of tuple of (float, float)
        Sub-lens component centers ``[(x0_k, y0_k), ...]`` in lens-plane coordinates [arcsec].
    """
    if prepared.has_component_centers:
        raw = (
            prepared.stored_lens.component_centers(params=x_params)
            if prepared.dynamic_param_columns
            else prepared.stored_lens.component_centers()
        )
        arr = np.asarray(raw.detach().cpu() if hasattr(raw, "detach") else raw, dtype=np.float64).reshape(
            -1, 2
        )
        return [(float(row[0]), float(row[1])) for row in arr]
    if any(ref.x0_ptr_idx is not None or ref.y0_ptr_idx is not None for ref in prepared.center_refs):
        caskade = import_caskade()
        topo = prepared.stored_lens.topological_ordering()
        with caskade.ActiveContext(prepared.stored_lens):
            if prepared.dynamic_param_columns:
                prepared.stored_lens.fill_params(x_params if x_params is not None else param_values)
            return [_resolve_ref_pair(ref, param_values, topo) for ref in prepared.center_refs]
    return [_resolve_ref_pair(ref, param_values, None) for ref in prepared.center_refs]
