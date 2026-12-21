"""Unit tests for pure-NumPy Sersic helpers and galaxy column parsing."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammainc

from emulynx.images._sersic import (
    MORPH_PARAMS,
    RESERVED_GALAXY_FIELDS,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    SERSIC_Q_MAX,
    SERSIC_Q_MIN,
    ParsedComponentSchema,
    ParsedGalaxySchema,
    parse_galaxy_columns,
    sersic_b_n,
    sersic_truncation_radius,
    sersic_unit_flux_ie,
    validate_galaxy_identifier,
)


def _sersic_radial_integrand(r: float, n: float, r_eff: float, q: float, i_e: float, b_n: float) -> float:
    """Evaluate 2 * pi * q * r * I(r) for an elliptical Sersic profile."""
    return 2.0 * math.pi * q * r * i_e * math.exp(-b_n * ((r / r_eff) ** (1.0 / n) - 1.0))


def test_sersic_math_formulas_and_truncation() -> None:
    """Verify b_n, unit-flux I_e normalization, and truncation radius against numerical integrals."""
    assert (SERSIC_N_MIN, SERSIC_N_MAX) == (0.36, 8.0)
    assert (SERSIC_Q_MIN, SERSIC_Q_MAX) == (0.01, 1.0)
    assert MORPH_PARAMS == ("n", "r_eff", "q", "pa")
    assert isinstance(RESERVED_GALAXY_FIELDS, frozenset)
    assert set(RESERVED_GALAXY_FIELDS) == {"ra_gal", "dec_gal", "offset_ra", "offset_dec"}

    n_vals = np.array([0.36, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    b_arr = sersic_b_n(n_vals)
    assert isinstance(b_arr, np.ndarray)
    assert b_arr.dtype == np.float64
    assert b_arr.shape == n_vals.shape

    for n_f, b_from_arr in zip(n_vals.tolist(), b_arr.tolist(), strict=True):
        b_scalar = sersic_b_n(n_f)
        assert isinstance(b_scalar, float)
        assert b_scalar == b_from_arr
        # Exact Ciotti & Bertin (1999) 4-term polynomial peaks at ~1.26e-4 enclosed-flux error at n = 0.5.
        tol = 1.5e-4 if n_f == 0.5 else 1e-4
        assert float(gammainc(2.0 * n_f, b_scalar)) == pytest.approx(0.5, abs=tol)

    cases = [
        (0.36, 0.15, 0.4),
        (0.5, 0.5, 1.0),
        (1.0, 1.2, 0.6),
        (2.0, 0.8, 0.3),
        (4.0, 0.3, 0.8),
        (8.0, 2.0, 0.2),
    ]
    for n, r_eff, q in cases:
        b_n = sersic_b_n(n)
        i_e = sersic_unit_flux_ie(n, r_eff, q)
        r_trunc = sersic_truncation_radius(n, r_eff, flux_fraction=0.9999)

        # Integrate in two pieces split at r_eff so adaptive quad resolves steep high-n cores cleanly.
        inner, _ = quad(
            _sersic_radial_integrand, 0.0, r_eff, args=(n, r_eff, q, i_e, b_n), epsabs=0.0, epsrel=1e-12
        )
        mid, _ = quad(
            _sersic_radial_integrand, r_eff, r_trunc, args=(n, r_eff, q, i_e, b_n), epsabs=0.0, epsrel=1e-12
        )
        outer, _ = quad(
            _sersic_radial_integrand, r_trunc, np.inf, args=(n, r_eff, q, i_e, b_n), epsabs=0.0, epsrel=1e-12
        )
        assert inner + mid + outer == pytest.approx(1.0, rel=1e-10)
        assert inner + mid == pytest.approx(0.9999, rel=1e-7)

    with pytest.raises(ValueError, match="flux_fraction"):
        sersic_truncation_radius(1.0, 0.5, flux_fraction=1.0)
    with pytest.raises(ValueError, match="flux_fraction"):
        sersic_truncation_radius(1.0, 0.5, flux_fraction=0.0)
    with pytest.raises(ValueError, match="flux_fraction"):
        sersic_truncation_radius(1.0, 0.5, flux_fraction=math.nan)


@pytest.mark.parametrize(
    "bad_ident",
    ["", "   ", "a b", "a\tb", " a", "a ", "a.b", "a_flux_b", "_flux_", 123, None],
)
def test_validate_galaxy_identifier_rejects_invalid_tokens(bad_ident: object) -> None:
    """Reject non-strings, empty strings, whitespace, dots, and '_flux_' markers."""
    with pytest.raises(ValueError):
        validate_galaxy_identifier(bad_ident, name="ident")
    with pytest.raises(ValueError):
        validate_galaxy_identifier(bad_ident, name="component", is_component=True)


@pytest.mark.parametrize(
    "bad_comp",
    ["ra_gal", "dec_gal", "offset_ra", "offset_dec", "bulge_n", "disk_r_eff", "bar_q", "core_pa"],
)
def test_validate_galaxy_identifier_rejects_reserved_and_morph_suffixes(bad_comp: str) -> None:
    """Reject reserved fields and morphology suffixes for component names only."""
    assert validate_galaxy_identifier(bad_comp, name="ident") == bad_comp
    with pytest.raises(ValueError):
        validate_galaxy_identifier(bad_comp, name="component", is_component=True)


def test_validate_galaxy_identifier_and_parse_galaxy_columns() -> None:
    """Verify multi-component, mixed-achromatic, and survey-prefixed column schema parsing."""
    assert validate_galaxy_identifier("host_1", name="node_label") == "host_1"
    assert validate_galaxy_identifier("disk_inner", name="component", is_component=True) == "disk_inner"
    assert validate_galaxy_identifier("lsst_r", name="band") == "lsst_r"

    columns = [
        "sn.z",
        "host2.halo_flux_r",
        "host.ra_gal",
        "host.dec_gal",
        "host.offset_ra",
        "host.offset_dec",
        # Mixed component: band-independent n/q/pa, band-varying r_eff (placed before bulge to test sorting).
        "host.disk_flux_lsst_r",
        "host.disk_flux_r",
        "host.disk_n",
        "host.disk_r_eff_r",
        "host.disk_r_eff_lsst_r",
        "host.disk_q",
        "host.disk_pa",
        # Prefix-overlapping achromatic component.
        "host.disk_inner_flux_r",
        "host.disk_inner_n",
        "host.disk_inner_r_eff",
        "host.disk_inner_q",
        "host.disk_inner_pa",
        # Fully chromatic component with underscore-containing survey band names.
        "host.bulge_flux_lsst_r",
        "host.bulge_flux_lsst_i",
        "host.bulge_n_lsst_r",
        "host.bulge_n_lsst_i",
        "host.bulge_r_eff_lsst_r",
        "host.bulge_r_eff_lsst_i",
        "host.bulge_q_lsst_r",
        "host.bulge_q_lsst_i",
        "host.bulge_pa_lsst_r",
        "host.bulge_pa_lsst_i",
    ]
    schema = parse_galaxy_columns(columns, "host")
    assert schema == ParsedGalaxySchema(
        node_label="host",
        components=(
            ParsedComponentSchema(
                name="bulge",
                flux_cols={"lsst_i": "host.bulge_flux_lsst_i", "lsst_r": "host.bulge_flux_lsst_r"},
                morph_cols={
                    "n": {"lsst_i": "host.bulge_n_lsst_i", "lsst_r": "host.bulge_n_lsst_r"},
                    "r_eff": {"lsst_i": "host.bulge_r_eff_lsst_i", "lsst_r": "host.bulge_r_eff_lsst_r"},
                    "q": {"lsst_i": "host.bulge_q_lsst_i", "lsst_r": "host.bulge_q_lsst_r"},
                    "pa": {"lsst_i": "host.bulge_pa_lsst_i", "lsst_r": "host.bulge_pa_lsst_r"},
                },
                achromatic=False,
            ),
            ParsedComponentSchema(
                name="disk",
                flux_cols={"lsst_r": "host.disk_flux_lsst_r", "r": "host.disk_flux_r"},
                morph_cols={
                    "n": "host.disk_n",
                    "r_eff": {"lsst_r": "host.disk_r_eff_lsst_r", "r": "host.disk_r_eff_r"},
                    "q": "host.disk_q",
                    "pa": "host.disk_pa",
                },
                achromatic=False,
            ),
            ParsedComponentSchema(
                name="disk_inner",
                flux_cols={"r": "host.disk_inner_flux_r"},
                morph_cols={
                    "n": "host.disk_inner_n",
                    "r_eff": "host.disk_inner_r_eff",
                    "q": "host.disk_inner_q",
                    "pa": "host.disk_inner_pa",
                },
                achromatic=True,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (["host.ra_gal", "host.dec_gal"], "No galaxy flux columns"),
        (
            ["host.disk_flux_r", "host.disk_n", "host.disk_r_eff", "host.disk_q"],
            "pa",
        ),
        (
            [
                "host.disk_flux_r",
                "host.disk_flux_i",
                "host.disk_n",
                "host.disk_r_eff_r",
                "host.disk_q",
                "host.disk_pa",
            ],
            "r_eff",
        ),
        (
            [
                "host.disk_flux_r",
                "host.disk_n",
                "host.disk_n_r",
                "host.disk_r_eff",
                "host.disk_q",
                "host.disk_pa",
            ],
            "both",
        ),
        (
            ["host.bad_n_flux_r", "host.bad_n_n", "host.bad_n_r_eff", "host.bad_n_q", "host.bad_n_pa"],
            "component",
        ),
        (
            ["host.disk_flux_", "host.disk_n", "host.disk_r_eff", "host.disk_q", "host.disk_pa"],
            "band",
        ),
    ],
)
def test_parse_galaxy_columns_rejects_incomplete_or_ambiguous_schemas(columns: list[str], match: str) -> None:
    """Raise ValueError on missing flux, missing/incomplete/conflicting morph, or invalid tokens."""
    with pytest.raises(ValueError, match=match):
        parse_galaxy_columns(columns, "host")
