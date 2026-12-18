"""Tests for emulynx custom exception hierarchy."""

from __future__ import annotations

import pickle

import pytest

from emulynx.exceptions import (
    CompatibilityError,
    EmulynxError,
    PipelineOrderError,
    RegionBorderError,
    WorkspaceAccessError,
)


def test_exception_inheritance_and_builtin_compatibility() -> None:
    """Custom exceptions inherit from EmulynxError and expected built-in exception types."""
    assert issubclass(EmulynxError, Exception)
    assert issubclass(PipelineOrderError, EmulynxError)
    assert issubclass(PipelineOrderError, ValueError)
    assert issubclass(CompatibilityError, EmulynxError)
    assert issubclass(CompatibilityError, ValueError)
    assert issubclass(WorkspaceAccessError, EmulynxError)
    assert issubclass(WorkspaceAccessError, RuntimeError)
    assert issubclass(RegionBorderError, EmulynxError)
    assert issubclass(RegionBorderError, RuntimeError)


@pytest.mark.parametrize(
    "exc_cls",
    [EmulynxError, PipelineOrderError, CompatibilityError, WorkspaceAccessError, RegionBorderError],
)
def test_exceptions_pickle_round_trip(exc_cls: type[EmulynxError]) -> None:
    """All custom exception classes survive stdlib pickle round-trips with message intact."""
    err = exc_cls("stage 'StubStage' failed on product 'detections'")
    restored = pickle.loads(pickle.dumps(err))
    assert type(restored) is exc_cls
    assert str(restored) == str(err)
