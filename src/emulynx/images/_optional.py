"""Lazy import helpers for optional ``emulynx[images]`` dependencies."""

from typing import Any


def import_astrophot() -> Any:
    """Import ``astrophot`` lazily for image rendering.

    Returns
    -------
    module
        The imported ``astrophot`` module.

    Raises
    ------
    ImportError
        If ``astrophot`` is not installed.
    """
    try:
        import astrophot
    except ImportError as exc:
        raise ImportError(
            "astrophot is required for image rendering. Install with: pip install 'emulynx[images]'."
        ) from exc
    return astrophot


def import_torch() -> Any:
    """Import ``torch`` lazily for image rendering and strong lensing.

    Returns
    -------
    module
        The imported ``torch`` module.

    Raises
    ------
    ImportError
        If ``torch`` is not installed.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for image rendering and strong lensing. "
            "Install with: pip install 'emulynx[images]'."
        ) from exc
    return torch


def import_caustics() -> Any:
    """Import ``caustics`` lazily for strong-lens image rendering.

    Returns
    -------
    module
        The imported ``caustics`` module.

    Raises
    ------
    ImportError
        If ``caustics`` is not installed.
    """
    try:
        import caustics
    except ImportError as exc:
        raise ImportError(
            "caustics is required for strong-lens image rendering. "
            "Install with: pip install 'emulynx[images]'."
        ) from exc
    return caustics


def import_caskade() -> Any:
    """Import ``caskade`` lazily for strong-lens backend checks.

    Returns
    -------
    module
        The imported ``caskade`` module.

    Raises
    ------
    ImportError
        If ``caskade`` is not installed.
    """
    try:
        import caskade
    except ImportError as exc:
        raise ImportError(
            "caskade is required for strong-lens backend checks. Install with: pip install 'emulynx[images]'."
        ) from exc
    return caskade


def import_cloudpickle() -> Any:
    """Import ``cloudpickle`` lazily for pickling strong-lens image stages.

    Returns
    -------
    module
        The imported ``cloudpickle`` module.

    Raises
    ------
    ImportError
        If ``cloudpickle`` is not installed.
    """
    try:
        import cloudpickle
    except ImportError as exc:
        raise ImportError(
            "cloudpickle is required for pickling strong-lens image stages. "
            "Install with: pip install 'emulynx[images]'."
        ) from exc
    return cloudpickle
