"""Unit tests for pure-NumPy Sersic helpers and galaxy column parsing."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.base_models import ParameterizedNode
from lightcurvelynx.math_nodes.given_sampler import GivenValueList
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from scipy.integrate import quad
from scipy.special import gammainc
from scipy.stats import kstest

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
from emulynx.sampler import tangent_to_sky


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


def _disk_comp(
    flux: dict[str, Any] | None = None, *, n: Any = 1.0, r_eff: Any = 0.5, q: Any = 0.6, pa_deg: Any = 35.0
) -> dict[str, Any]:
    """Build a minimal single-component GalaxyLight spec dict."""
    return {
        "flux": {"r": 100.0, "i": 150.0} if flux is None else flux,
        "n": n,
        "r_eff": r_eff,
        "q": q,
        "pa": pa_deg,
    }


def _d(
    flux: dict[str, Any] | None = None, *, n: Any = 1.0, r_eff: Any = 0.5, q: Any = 0.6, pa_deg: Any = 35.0
) -> dict[str, dict[str, Any]]:
    """Build a single-disk components mapping for concise parameterized tests."""
    return {"disk": _disk_comp(flux, n=n, r_eff=r_eff, q=q, pa_deg=pa_deg)}


def _pa_diff_deg(a_deg: float, b_deg: float) -> float:
    """Return shortest unsigned angular difference modulo 180 degrees."""
    return abs(((a_deg - b_deg + 90.0) % 180.0) - 90.0)


@pytest.mark.parametrize("num_samples", [1, 32])
def test_galaxy_light_all_four_modes_scalar_and_vectorized(num_samples: int) -> None:
    """Verify all 4 positioning modes at scalar and vectorized GraphState sizes."""
    from emulynx.images import GalaxyLight

    ra0, dec0, dx, dy = 180.0, -25.0, 0.4, -0.3
    nodes = {
        "follow": GalaxyLight(
            _d(), ra=ra0, dec=dec0, offset="follow_light", offset_band="r", node_label="host"
        ),
        "offset": GalaxyLight(_d(), ra=ra0, dec=dec0, offset=(dx, dy), node_label="host"),
        "centre": GalaxyLight(_d(), centre=(ra0, dec0), node_label="host"),
        "lens": GalaxyLight(_d(), centre=None, offset=None, node_label="host"),
    }
    for mode, node in nodes.items():
        state = node.sample_parameters(num_samples=num_samples, rng_info=np.random.default_rng(7))
        assert [c.name for c in parse_galaxy_columns(state.get_all_params_names(), "host").components] == [
            "disk"
        ]
        vals = {k: node.get_param(state, k) for k in ("ra_gal", "dec_gal", "offset_ra", "offset_dec")}
        for v in vals.values():
            assert (
                isinstance(v, float)
                if num_samples == 1
                else isinstance(v, np.ndarray) and v.dtype == np.float64 and v.shape == (num_samples,)
            )
        if mode in ("follow", "offset"):
            ox = np.asarray(vals["offset_ra"])
            oy = np.asarray(vals["offset_dec"])
            exp_ra, exp_dec = tangent_to_sky(-ox, -oy, ra0, dec0)
            np.testing.assert_allclose(vals["ra_gal"], exp_ra, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(vals["dec_gal"], exp_dec, rtol=0.0, atol=1e-12)
            if mode == "offset":
                np.testing.assert_allclose(vals["offset_ra"], dx)
                np.testing.assert_allclose(vals["offset_dec"], dy)
        elif mode == "centre":
            np.testing.assert_allclose(vals["ra_gal"], ra0)
            np.testing.assert_allclose(vals["dec_gal"], dec0)
            assert np.all(np.isnan(vals["offset_ra"])) and np.all(np.isnan(vals["offset_dec"]))
        else:
            assert all(np.all(np.isnan(v)) for v in vals.values())


def test_galaxy_light_node_linked_band_varying_and_survey_disambiguated() -> None:
    """Support linked upstream/RNG inputs, band-varying morphology, and <survey>_<band> keys."""
    from emulynx.images import GalaxyLight

    up = ParameterizedNode(node_label="cat")
    up.add_parameter("flux_r", 250.0)
    up.add_parameter("r_eff_r", 0.08)
    host = GalaxyLight(
        _d(
            flux={"lsst_r": up.flux_r, "lsst_i": NumpyRandomFunc("uniform", low=100.0, high=200.0)},
            n=NumpyRandomFunc("uniform", low=0.8, high=1.5),
            r_eff={"lsst_r": up.r_eff_r, "lsst_i": 5.0},
        ),
        bands=("lsst_r", "lsst_i"),
        ra=10.0,
        dec=5.0,
        offset="follow_light",
        offset_band="lsst_r",
        node_label="host",
    )
    state = host.sample_parameters(num_samples=200, rng_info=np.random.default_rng(11))
    comp = parse_galaxy_columns(state.get_all_params_names(), "host").components[0]
    assert not comp.achromatic
    assert comp.flux_cols == {"lsst_i": "host.disk_flux_lsst_i", "lsst_r": "host.disk_flux_lsst_r"}
    assert comp.morph_cols["r_eff"] == {
        "lsst_i": "host.disk_r_eff_lsst_i",
        "lsst_r": "host.disk_r_eff_lsst_r",
    }
    np.testing.assert_array_equal(host.get_param(state, "disk_flux_lsst_r"), 250.0)
    assert np.all(host.get_param(state, "disk_flux_lsst_i") >= 100.0)
    # follow_light must draw radii from offset_band="lsst_r" (r_eff=0.08), not lsst_i (r_eff=5.0).
    assert (
        float(np.median(np.hypot(host.get_param(state, "offset_ra"), host.get_param(state, "offset_dec"))))
        < 0.5
    )


def test_galaxy_light_init_validation_and_mode_exclusivity() -> None:
    """Reject invalid schemas, duplicate/bare bands, and conflicting positioning modes."""
    from emulynx.images import GalaxyLight

    d = _d()
    c = {"centre": (0.0, 0.0)}
    cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
        ({}, c),
        ({"bulge_n": _disk_comp()}, c),
        (d, {"bands": [], **c}),
        (d, {"bands": ["r", "r"], **c}),
        (d, {"bands": "ri", **c}),
        (d, {"bands": ["r", "g"], **c}),
        ({"disk": _disk_comp(), "bar": _disk_comp(flux={"r": 1.0})}, c),
        (_d(r_eff={"r": 0.5}), c),
        (d, {**c, "ra": 1.0}),
        (d, {**c, "offset": (0.0, 0.0)}),
        (d, {**c, "offset_band": "r"}),
        (d, {"ra": 1.0, "dec": 2.0, "offset": (0.0, 0.0), "offset_band": "r"}),
        (d, {"centre": None, "offset": None, "ra": 1.0}),
        (d, {"centre": None, "offset": None, "offset_band": "r"}),
        (d, {"ra": 1.0, "dec": 2.0, "offset": "follow_light"}),
        (d, {"ra": 1.0, "dec": 2.0, "offset": "follow_light", "offset_band": "g"}),
        (d, {"ra": 1.0, "offset": (0.0, 0.0)}),
        (d, {}),
        (d, {"centre": (1.0,), "node_label": "host"}),
        (d, {**c, "node_label": "bad.label"}),
    ]
    for comps, extra in cases:
        with pytest.raises(ValueError):
            GalaxyLight(comps, **extra)


def test_galaxy_light_compute_bounds_validation() -> None:
    """Reject out-of-bounds morphology, negative/bool fluxes, zero offset_band flux, and invalid dec."""
    from emulynx.images import GalaxyLight

    c = {"centre": (0.0, 0.0)}
    cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (_d(n=0.2), c),
        (_d(n=9.0), c),
        (_d(q=0.0), c),
        (_d(q=1.2), c),
        (_d(r_eff=0.0), c),
        (_d(r_eff=-0.5), c),
        (_d(flux={"r": -1.0, "i": 1.0}), c),
        (_d(pa_deg=math.nan), c),
        (_d(flux={"r": True, "i": 1.0}), c),
        (
            _d(flux={"r": 0.0, "i": 10.0}),
            {"ra": 0.0, "dec": 0.0, "offset": "follow_light", "offset_band": "r"},
        ),
        (_d(), {"centre": (0.0, 95.0)}),
        (_d(), {"ra": 0.0, "dec": 95.0, "offset": (0.1, 0.2)}),
    ]
    for comps, extra in cases:
        node = GalaxyLight(comps, node_label="host", **extra)
        with pytest.raises(ValueError):
            node.sample_parameters(num_samples=4, rng_info=np.random.default_rng(3))


def test_galaxy_light_follow_light_ks_radial_flux_share_and_pa_oracle() -> None:
    """Verify follow_light component share, KS elliptical Sersic CDF, and sky-frame PA moments."""
    from emulynx.images import GalaxyLight

    n_draws = 8000
    mix = GalaxyLight(
        {
            "bulge": _disk_comp(flux={"r": 30.0}, n=0.5, r_eff=0.01, q=1.0, pa_deg=0.0),
            "disk": _disk_comp(flux={"r": 70.0}, n=0.5, r_eff=10.0, q=1.0, pa_deg=0.0),
        },
        ra=120.0,
        dec=-10.0,
        offset="follow_light",
        offset_band="r",
        node_label="mix",
    )
    mix_state = mix.sample_parameters(num_samples=n_draws, rng_info=np.random.default_rng(42))
    r_mix = np.hypot(mix.get_param(mix_state, "offset_ra"), mix.get_param(mix_state, "offset_dec"))
    assert abs(float(np.mean(r_mix < 0.5)) - 0.30) < 4.0 * math.sqrt(0.30 * 0.70 / n_draws)

    q, r_eff = 0.35, 0.8
    for n_s in (1.0, 4.0):
        b_n = sersic_b_n(n_s)
        for pa_deg in (0.0, 35.0, 125.0):
            node = GalaxyLight(
                _d(flux={"r": 100.0}, n=n_s, r_eff=r_eff, q=q, pa_deg=pa_deg),
                ra=120.0,
                dec=-10.0,
                offset="follow_light",
                offset_band="r",
                node_label="gal",
            )
            state = node.sample_parameters(
                num_samples=n_draws, rng_info=np.random.default_rng(100 + int(pa_deg) + int(10 * n_s))
            )
            dx, dy = node.get_param(state, "offset_ra"), node.get_param(state, "offset_dec")
            pa_rad = math.radians(pa_deg)
            r_ell = np.hypot(
                dx * math.sin(pa_rad) + dy * math.cos(pa_rad),
                (dx * math.cos(pa_rad) - dy * math.sin(pa_rad)) / q,
            )
            assert (
                kstest(
                    r_ell, lambda r, _n=n_s, _b=b_n: gammainc(2.0 * _n, _b * (r / r_eff) ** (1.0 / _n))
                ).pvalue
                > 0.01
            )
            # Elliptical-radius trimming keeps heavy-tailed n=4 moments low-variance with zero PA bias.
            core = r_ell <= np.quantile(r_ell, 0.90)
            cxx, cyy = float(np.mean(dx[core] ** 2)), float(np.mean(dy[core] ** 2))
            cxy = float(np.mean(dx[core] * dy[core]))
            assert _pa_diff_deg(math.degrees(0.5 * math.atan2(2.0 * cxy, cyy - cxx)) % 180.0, pa_deg) < 3.0


def test_galaxy_light_lightcurvelynx_resolved_strong_lens_and_arrow(tmp_path: Path) -> None:
    """Verify cycle-free DAG, 0/1/multi-image expansion, Arrow NaN round-trip, and lazy imports."""
    from emulynx.images import GalaxyLight

    obs = ObsTable(
        pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.7]}),
        radius=1.75,
        pixel_scale=0.2,
        survey_name="none",
    )
    pb = Passband(np.array([[5000.0, 1.0], [7000.0, 1.0]]), survey="none", filter_name="r")
    si = SurveyInfo(obs, passbands=PassbandGroup([pb]), noise_model=None, survey_name="none", validate=False)
    sim_kw = dict(survey_info=si, apply_saturation=False, progress_bar=False)

    sn = ConstantSEDModel(brightness=100.0, ra=180.0, dec=0.0, redshift=0.2, t0=60000.0, node_label="sn")
    host = GalaxyLight(
        _d(flux={"r": 50.0}), ra=sn.ra, dec=sn.dec, offset="follow_light", offset_band="r", node_label="host"
    )
    sn.add_parameter("host", host.ra_gal)
    sn_res = simulate_lightcurves(sn, num_samples=2, rng=np.random.default_rng(1), **sim_kw)
    assert len(sn_res) == 2 and "host.ra_gal" in sn_res["params"].iloc[0]

    src = ConstantSEDModel(brightness=200.0, ra=180.0, dec=0.0, redshift=0.5, t0=60000.0, node_label="src")
    lh = GalaxyLight(
        _d(flux={"r": 80.0}),
        ra=src.ra,
        dec=src.dec,
        offset="follow_light",
        offset_band="r",
        node_label="lensed_host",
    )
    lg = GalaxyLight(
        {"bulge": _disk_comp(flux={"r": 120.0}, n=4.0)}, centre=None, offset=None, node_label="lens_gal"
    )
    src.add_parameter("lensed_host", lh.ra_gal)
    src.add_parameter("lens_gal", lg.ra_gal)
    gv = lambda vals: GivenValueList(np.array(vals), stateful=False)  # noqa: E731
    lens_model = ResolvedStrongLensModel(
        src,
        source_x=0.1,
        source_y=-0.05,
        image_x=gv([[0.0, 0.0], [0.4, 0.0], [0.5, -0.5]]),
        image_y=gv([[0.0, 0.0], [0.1, 0.0], [0.2, -0.2]]),
        macro_magnifications=gv([[0.0, 0.0], [2.0, 0.0], [3.0, 2.0]]),
        time_delays=gv([[0.0, 0.0], [0.0, 0.0], [0.0, 2.0]]),
        num_images=gv([0, 1, 2]),
        node_label="lens",
    )
    state = lens_model.sample_parameters(num_samples=3, rng_info=np.random.default_rng(2))
    assert state.num_samples == 3
    np.testing.assert_array_equal(state["lens.system_id"], [1, 2, 2])
    assert (
        len(
            simulate_lightcurves(
                lens_model, num_samples=3, batch_size=3, rng=np.random.default_rng(2), **sim_kw
            )
        )
        == 3
    )

    cols = [c for c in state.get_all_params_names() if c.startswith(("lensed_host.", "lens_gal."))]
    out_path = tmp_path / "galaxy_params.parquet"
    df = pd.DataFrame({c: np.asarray(state[c], dtype=np.float64) for c in cols})
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_path)
    loaded = pq.read_table(out_path).to_pandas()
    assert len(loaded) == 3 and loaded["lensed_host.ra_gal"].iloc[1] == loaded["lensed_host.ra_gal"].iloc[2]
    assert loaded["lensed_host.ra_gal"].notna().all()
    for col in ("lens_gal.ra_gal", "lens_gal.dec_gal", "lens_gal.offset_ra", "lens_gal.offset_dec"):
        assert loaded[col].dtype == np.float64 and loaded[col].isna().all()

    code = (
        "import sys; sys.modules['cloudpickle'] = None; from emulynx.images import GalaxyLight; "
        "bad = [p for p in ('astrophot', 'caustics', 'caskade', 'photutils', 'torch') if p in sys.modules]; "
        "assert not bad, bad; assert sys.modules['cloudpickle'] is None"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
