"""Pure-NumPy Sersic profile formulas, bounds, and galaxy column schema parsing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaincinv

from emulynx._validation import require_nonempty_str

__all__ = [
    "MORPH_PARAMS",
    "RESERVED_GALAXY_FIELDS",
    "SERSIC_N_MAX",
    "SERSIC_N_MIN",
    "SERSIC_Q_MAX",
    "SERSIC_Q_MIN",
    "ParsedComponentSchema",
    "ParsedGalaxySchema",
    "parse_galaxy_columns",
    "sersic_b_n",
    "sersic_truncation_radius",
    "sersic_unit_flux_ie",
    "validate_galaxy_identifier",
]

SERSIC_N_MIN: float = 0.36
SERSIC_N_MAX: float = 8.0
SERSIC_Q_MIN: float = 0.01
SERSIC_Q_MAX: float = 1.0
MORPH_PARAMS: tuple[str, ...] = ("n", "r_eff", "q", "pa")
RESERVED_GALAXY_FIELDS: frozenset[str] = frozenset({"ra_gal", "dec_gal", "offset_ra", "offset_dec"})

# Ciotti & Bertin (1999) eq. (18) Horner coefficients, matching AstroPhot 1.0.0 exactly.
_B_N_C1: float = 4.0 / 405.0
_B_N_C2: float = 46.0 / 25515.0
_B_N_C3: float = 131.0 / 1148175.0
_B_N_C4: float = -2194697.0 / 30690717750.0


def _horner_b_n(n: Any) -> Any:
    """Evaluate the Ciotti & Bertin (1999) eq. (18) Horner polynomial for scalar or array n."""
    x = 1.0 / n
    return 2.0 * n - 1.0 / 3.0 + x * (_B_N_C1 + x * (_B_N_C2 + x * (_B_N_C3 + _B_N_C4 * x)))


@overload
def sersic_b_n(n: float) -> float: ...


@overload
def sersic_b_n(n: NDArray[np.float64]) -> NDArray[np.float64]: ...


def sersic_b_n(n: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Compute the Sersic ``b_n`` constant via the Ciotti & Bertin (1999) expansion.

    Matches AstroPhot 1.0.0's ``sersic_n_to_b(n)`` polynomial identically.

    Parameters
    ----------
    n : float or numpy.ndarray of float64
        Sersic index ``n > 0`` (typically in ``[0.36, 8.0]``).

    Returns
    -------
    float or numpy.ndarray of float64
        Dimensionless Sersic scale constant ``b_n`` matching the input scalar/array kind.
    """
    if isinstance(n, np.ndarray):
        return np.asarray(_horner_b_n(np.asarray(n, dtype=np.float64)), dtype=np.float64)
    return float(_horner_b_n(float(n)))


def sersic_unit_flux_ie(n: float, r_eff: float, q: float) -> float:
    """Compute effective surface brightness ``I_e`` for a unit-total-flux elliptical Sersic profile.

    Parameters
    ----------
    n : float
        Sersic index ``n > 0``.
    r_eff : float
        Semi-major effective (half-light) radius [arcsec], ``r_eff > 0``.
    q : float
        Axis ratio ``b / a`` in ``(0, 1]``.

    Returns
    -------
    float
        Effective surface brightness ``I_e`` [unit flux / arcsec^2] such that the
        2D integral over the plane equals ``1.0`` using :func:`sersic_b_n`.
    """
    n_f = float(n)
    r_f = float(r_eff)
    q_f = float(q)
    b_n = float(sersic_b_n(n_f))
    log_ie = (
        2.0 * n_f * math.log(b_n)
        - b_n
        - math.log(2.0 * math.pi * q_f * n_f * r_f * r_f)
        - math.lgamma(2.0 * n_f)
    )
    return math.exp(log_ie)


def sersic_truncation_radius(n: float, r_eff: float, *, flux_fraction: float = 1.0 - 1e-4) -> float:
    """Compute the semi-major elliptical radius enclosing ``flux_fraction`` of a Sersic profile.

    Parameters
    ----------
    n : float
        Sersic index ``n > 0``.
    r_eff : float
        Semi-major effective (half-light) radius [arcsec], ``r_eff > 0``.
    flux_fraction : float, optional
        Enclosed total flux fraction strictly in ``(0, 1)``. Defaults to ``1.0 - 1e-4``.

    Returns
    -------
    float
        Semi-major truncation radius [arcsec] enclosing ``flux_fraction`` of total flux.

    Raises
    ------
    ValueError
        If ``flux_fraction`` does not lie strictly in ``(0, 1)``.
    """
    if not (0.0 < flux_fraction < 1.0):
        raise ValueError(f"flux_fraction must lie strictly in (0, 1), got {flux_fraction!r}.")
    n_f = float(n)
    b_n = float(sersic_b_n(n_f))
    return float(r_eff) * float(gammaincinv(2.0 * n_f, flux_fraction) / b_n) ** n_f


def validate_galaxy_identifier(val: Any, *, name: str, is_component: bool = False) -> str:
    """Validate a galaxy node label, band token, or component name for unambiguous parsing.

    Parameters
    ----------
    val : Any
        Candidate identifier value.
    name : str
        Argument name used in error messages.
    is_component : bool, optional
        When ``True``, also reject reserved galaxy output names and morphology suffixes
        (``_n``, ``_r_eff``, ``_q``, ``_pa``). Defaults to ``False``.

    Returns
    -------
    str
        Validated identifier string unchanged.

    Raises
    ------
    ValueError
        If ``val`` is not a non-empty string, contains whitespace, ``"."``, or ``"_flux_"``,
        starts with ``"flux_"`` or ends with ``"_flux"``, or (when ``is_component=True``)
        collides with reserved fields or morphology suffixes.
    """
    ident = require_nonempty_str(val, name=name)
    if any(ch.isspace() for ch in ident):
        raise ValueError(f"{name} must not contain whitespace, got {ident!r}.")
    if "." in ident:
        raise ValueError(f"{name} must not contain '.', got {ident!r}.")
    if "_flux_" in ident or ident.startswith("flux_") or ident.endswith("_flux"):
        raise ValueError(
            f"{name} must not contain '_flux_', start with 'flux_', or end with '_flux', got {ident!r}."
        )
    if is_component:
        if ident in RESERVED_GALAXY_FIELDS:
            raise ValueError(f"{name} must not match reserved galaxy field {ident!r}.")
        for param in MORPH_PARAMS:
            if ident.endswith(f"_{param}"):
                raise ValueError(f"{name} must not end with '_{param}', got {ident!r}.")
    return ident


@dataclass(frozen=True)
class ParsedComponentSchema:
    """Parsed flux and morphology column mapping for a single galaxy component.

    Attributes
    ----------
    name : str
        Canonical component name.
    flux_cols : dict[str, str]
        Mapping from band key to full ``"<node>.<comp>_flux_<band>"`` column name.
    morph_cols : dict[str, str | dict[str, str]]
        Mapping from morphology parameter (``"n"``, ``"r_eff"``, ``"q"``, ``"pa"``) to either
        a band-independent full column name or a per-band mapping covering all flux bands.
    achromatic : bool
        ``True`` if all four morphology parameters are band-independent.
    """

    name: str
    flux_cols: dict[str, str]
    morph_cols: dict[str, str | dict[str, str]]
    achromatic: bool


@dataclass(frozen=True)
class ParsedGalaxySchema:
    """Parsed multi-component galaxy column schema for one ``GalaxyLight`` node.

    Attributes
    ----------
    node_label : str
        Node label prefix whose ``"<node_label>.*"`` columns were parsed.
    components : tuple[ParsedComponentSchema, ...]
        Component schemas in canonical sorted component-name order.
    """

    node_label: str
    components: tuple[ParsedComponentSchema, ...]


def parse_galaxy_columns(columns: Sequence[str], node_label: str) -> ParsedGalaxySchema:
    """Parse ``"<node_label>.*"`` columns into an unambiguous multi-component galaxy schema.

    Parameters
    ----------
    columns : Sequence[str]
        Available parameter/table column names (may include unrelated nodes or reserved fields).
    node_label : str
        ``GalaxyLight`` node label prefix (without trailing ``"."``).

    Returns
    -------
    ParsedGalaxySchema
        Parsed component schemas sorted canonically by component name (with sorted band keys).

    Raises
    ------
    ValueError
        If ``node_label`` or any discovered component/band token is invalid, no flux columns
        exist for ``node_label``, any column matches multiple galaxy fields, or any component
        has missing, incomplete, or conflicting morphology columns.
    """
    node = validate_galaxy_identifier(node_label, name="node_label")
    prefix = f"{node}."
    local_to_full = {col[len(prefix) :]: col for col in columns if col.startswith(prefix)}
    claimed: set[str] = set()

    def claim(col: str) -> str:
        if col in claimed:
            raise ValueError(f"Ambiguous column {col!r} on node {node!r} matches multiple galaxy fields.")
        claimed.add(col)
        return col

    comp_flux_cols: dict[str, dict[str, str]] = {}
    for suffix, full_col in local_to_full.items():
        if "_flux_" not in suffix:
            continue
        comp_raw, _, band_raw = suffix.partition("_flux_")
        comp = validate_galaxy_identifier(comp_raw, name="component name", is_component=True)
        band = validate_galaxy_identifier(band_raw, name="band")
        comp_flux_cols.setdefault(comp, {})[band] = claim(full_col)

    if not comp_flux_cols:
        raise ValueError(f"No galaxy flux columns found for node {node!r}.")

    parsed_components: list[ParsedComponentSchema] = []
    for comp in sorted(comp_flux_cols):
        flux_cols = dict(sorted(comp_flux_cols[comp].items()))
        bands = tuple(flux_cols)
        morph_cols: dict[str, str | dict[str, str]] = {}
        for param in MORPH_PARAMS:
            base_key = f"{comp}_{param}"
            has_shared = base_key in local_to_full
            per_band = {
                b: local_to_full[f"{base_key}_{b}"] for b in bands if f"{base_key}_{b}" in local_to_full
            }
            if has_shared and per_band:
                raise ValueError(
                    f"Component {comp!r} on node {node!r} defines both band-independent "
                    f"{local_to_full[base_key]!r} and per-band columns for {param!r}."
                )
            if has_shared:
                morph_cols[param] = claim(local_to_full[base_key])
            elif len(per_band) == len(bands):
                morph_cols[param] = {b: claim(col) for b, col in per_band.items()}
            elif per_band:
                missing = [b for b in bands if b not in per_band]
                raise ValueError(
                    f"Component {comp!r} on node {node!r} is missing per-band {param!r} "
                    f"column(s) for band(s) {missing}."
                )
            else:
                raise ValueError(
                    f"Component {comp!r} on node {node!r} is missing required morphology "
                    f"column {prefix + base_key!r} (or per-band equivalents)."
                )
        parsed_components.append(
            ParsedComponentSchema(
                name=comp,
                flux_cols=flux_cols,
                morph_cols=morph_cols,
                achromatic=all(isinstance(v, str) for v in morph_cols.values()),
            )
        )

    return ParsedGalaxySchema(node_label=node, components=tuple(parsed_components))
