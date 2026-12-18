"""Closed-form circular-Gaussian tabular emulation stages and public calibration helpers."""

from .candidates import GaussianCandidates, find_gaussian_candidates

__all__ = [
    "GaussianCandidates",
    "find_gaussian_candidates",
]
