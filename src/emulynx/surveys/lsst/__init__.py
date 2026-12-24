"""LSST Alert Production pipeline stages, preset, and default survey registration."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ...emulate import register_default_emulator
from .association import BipartiteAssociation, NearestNeighbourAssociation
from .extendedness import Extendedness
from .forced import ForcedSelection
from .object_update import ObjectUpdate
from .preset import LSSTAlertEmulator
from .summaries import expand_object_state
from .vetting import ReliabilityStep

if TYPE_CHECKING:
    from .image_preset import LSSTImageAlertEmulator as LSSTImageAlertEmulator
    from .pixel_detection import PixelDetection as PixelDetection
    from .pixel_measurement import PixelMeasurement as PixelMeasurement
    from .science_and_difference import ScienceAndDifference as ScienceAndDifference
    from .templates import Templates as Templates

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LSSTImageAlertEmulator": (".image_preset", "LSSTImageAlertEmulator"),
    "PixelDetection": (".pixel_detection", "PixelDetection"),
    "PixelMeasurement": (".pixel_measurement", "PixelMeasurement"),
    "ScienceAndDifference": (".science_and_difference", "ScienceAndDifference"),
    "Templates": (".templates", "Templates"),
}

__all__ = [
    "BipartiteAssociation",
    "Extendedness",
    "ForcedSelection",
    "LSSTAlertEmulator",
    "LSSTImageAlertEmulator",
    "NearestNeighbourAssociation",
    "ObjectUpdate",
    "PixelDetection",
    "PixelMeasurement",
    "ReliabilityStep",
    "ScienceAndDifference",
    "Templates",
    "expand_object_state",
]

register_default_emulator("lsst", LSSTAlertEmulator, overwrite=True)


def __getattr__(name: str) -> Any:
    """Lazily import and cache a public symbol from ``emulynx.surveys.lsst``."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module attributes including lazily exported public symbols."""
    return sorted(set(globals()) | set(__all__))
