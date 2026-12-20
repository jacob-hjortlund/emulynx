"""LSST Alert Production pipeline stages, preset, and default survey registration."""

from __future__ import annotations

from ...emulate import register_default_emulator
from .association import BipartiteAssociation, NearestNeighbourAssociation
from .forced import ForcedSelection
from .object_update import ObjectUpdate
from .preset import LSSTAlertEmulator
from .vetting import ReliabilityStep

__all__ = [
    "BipartiteAssociation",
    "ForcedSelection",
    "LSSTAlertEmulator",
    "NearestNeighbourAssociation",
    "ObjectUpdate",
    "ReliabilityStep",
]

register_default_emulator("lsst", LSSTAlertEmulator, overwrite=True)
