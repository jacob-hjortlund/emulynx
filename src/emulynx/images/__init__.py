"""Survey-neutral image-domain foundations with lazy optional ``[images]`` imports."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .grid import ImagePlane as ImagePlane
    from .grid import SceneGrid as SceneGrid
    from .grid import build_scene_grid as build_scene_grid
    from .grid import compute_scene_reference as compute_scene_reference

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ImagePlane": (".grid", "ImagePlane"),
    "SceneGrid": (".grid", "SceneGrid"),
    "build_scene_grid": (".grid", "build_scene_grid"),
    "compute_scene_reference": (".grid", "compute_scene_reference"),
}

__all__: list[str] = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily import and cache a public symbol from ``emulynx.images``.

    Parameters
    ----------
    name : str
        Public attribute name declared in ``_LAZY_EXPORTS``.

    Returns
    -------
    Any
        Resolved attribute object, cached in this module's globals.

    Raises
    ------
    AttributeError
        If ``name`` is not exported by ``emulynx.images``.
    """
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module attributes including lazily exported public symbols.

    Returns
    -------
    list[str]
        Sorted attribute names exposed on ``emulynx.images``.
    """
    return sorted(set(globals()) | set(__all__))
