"""Lazy import helpers for optional ``emulynx[images]`` dependencies."""

import importlib
from typing import Any


def _import_optional(pkg_name: str, purpose: str) -> Any:
    """Import an optional ``[images]`` dependency, rewriting missing top-level imports."""
    try:
        return importlib.import_module(pkg_name)
    except ModuleNotFoundError as exc:
        if exc.name == pkg_name:
            raise ImportError(
                f"{pkg_name} is required for {purpose}. Install with: pip install 'emulynx[images]'."
            ) from exc
        raise


def import_astrophot() -> Any:
    """Import ``astrophot`` lazily for image rendering."""
    return _import_optional("astrophot", "image rendering")


def import_torch() -> Any:
    """Import ``torch`` lazily for image rendering and strong lensing."""
    return _import_optional("torch", "image rendering and strong lensing")


def import_caustics() -> Any:
    """Import ``caustics`` lazily for strong-lens image rendering."""
    return _import_optional("caustics", "strong-lens image rendering")


def import_caskade() -> Any:
    """Import ``caskade`` lazily for strong-lens backend checks."""
    return _import_optional("caskade", "strong-lens backend checks")


def import_cloudpickle() -> Any:
    """Import ``cloudpickle`` lazily for pickling strong-lens image stages."""
    return _import_optional("cloudpickle", "pickling strong-lens image stages")
