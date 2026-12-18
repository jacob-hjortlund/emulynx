"""Custom exception hierarchy for the ``emulynx`` pipeline framework."""

from __future__ import annotations

__all__ = [
    "CompatibilityError",
    "EmulynxError",
    "PipelineOrderError",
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
