"""Custom exception hierarchy for the ``emulynx`` pipeline framework."""

from __future__ import annotations

__all__ = [
    "CompatibilityError",
    "EmulynxError",
    "PipelineOrderError",
    "RegionBorderError",
    "WorkspaceAccessError",
]


class EmulynxError(Exception):
    """Base exception for all ``emulynx`` framework and pipeline errors."""


class PipelineOrderError(EmulynxError, ValueError):
    """Raised when ``PipelineEmulator`` stage ordering, products, or columns are invalid."""


class CompatibilityError(EmulynxError, ValueError):
    """Raised when a survey ``ObsTable``, ``noise_model``, or run context is incompatible with a stage."""


class WorkspaceAccessError(EmulynxError, RuntimeError):
    """Raised when a stage violates declared workspace product, nested-table, or lifecycle contracts."""


class RegionBorderError(EmulynxError, RuntimeError):
    """Raised when a produced object cannot be safely assigned to a sky region.

    Triggered during border enforcement if an object's final ``(ra, dec)`` is
    non-finite, has ``dec`` outside ``[-90, 90]`` degrees, belongs to a scene
    with zero components, or lies farther than ``SceneStage.margin`` from every
    component of its scene (preventing silent object loss across unallocated sky
    pixels).
    """
