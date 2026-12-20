"""LSST Alert Production pipeline stages, preset, and default survey registration."""

from __future__ import annotations

from ...emulate import register_default_emulator
from .association import BipartiteAssociation, NearestNeighbourAssociation
from .extendedness import Extendedness
from .forced import ForcedSelection
from .object_update import ObjectUpdate
from .preset import LSSTAlertEmulator
from .summaries import expand_object_state
from .vetting import ReliabilityStep

__all__ = [
    "BipartiteAssociation",
    "Extendedness",
    "ForcedSelection",
    "LSSTAlertEmulator",
    "NearestNeighbourAssociation",
    "ObjectUpdate",
    "ReliabilityStep",
    "expand_object_state",
]

register_default_emulator("lsst", LSSTAlertEmulator, overwrite=True)
