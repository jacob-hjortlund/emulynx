"""Unit tests for pure-NumPy Sersic helpers, galaxy column parsing, and GalaxyLight."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lightcurvelynx.base_models import ParameterizedNode
from lightcurvelynx.math_nodes.given_sampler import GivenValueList
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from scipy.integrate import quad
from scipy.special import gammainc
from scipy.stats import kstest

from emulynx.images._sersic import (
    ParsedComponentSchema,
    ParsedGalaxySchema,
    parse_galaxy_columns,
    sersic_b_n,
    sersic_truncation_radius,
    sersic_unit_flux_ie,
    validate_galaxy_identifier,
)
from emulynx.sampler import sky_to_tangent

_POS_FIELDS = ("ra_gal", "dec_gal", "offset_ra", "offset_dec")


def _sersic_radial_integrand(r: float, n: float, r_eff: float, q: float, i_e: float, b_n: float) -> float:
    """Evaluate 2 * pi * q * r * I(r) for an elliptical Sersic profile."""
    return 2.0 * math.pi * q * r * i_e * math.exp(-b_n * ((r / r_eff) ** (1.0 / n) - 1.0))


def test_sersic_math_formulas_and_truncation() -> None:
    """Verify b_n, unit-flux I_e normalization, and truncation radius against numerical integrals."""
    n_vals = np.array([0.36, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    b_arr = sersic_b_n(n_vals)
    assert isinstance(b_arr, np.ndarray) and b_arr.dtype == np.float64 and b_arr.shape == n_vals.shape

    for n_f, b_from_arr in zip(n_vals.tolist(), b_arr.tolist(), strict=True):
        b_scalar = sersic_b_n(n_f)
        assert isinstance(b_scalar, float) and b_scalar == b_from_arr
        # Ciotti & Bertin (1999) 4-term polynomial peaks at ~1.26e-4 enclosed-flux error at n = 0.5.
        tol = 1.5e-4 if n_f == 0.5 else 1e-4
        assert float(gammainc(2.0 * n_f, b_scalar)) == pytest.approx(0.5, abs=tol)

    for n, r_eff, q in (
        (0.36, 0.15, 0.4),
        (0.5, 0.5, 1.0),
        (1.0, 1.2, 0.6),
        (2.0, 0.8, 0.3),
        (4.0, 0.3, 0.8),
        (8.0, 2.0, 0.2),
    ):
        b_n, i_e = sersic_b_n(n), sersic_unit_flux_ie(n, r_eff, q)
        r_trunc = sersic_truncation_radius(n, r_eff, flux_fraction=0.9999)
        # Split at r_eff so adaptive quad resolves steep high-n cores cleanly.
        inner, mid, outer = (
            quad(_sersic_radial_integrand, a, b, args=(n, r_eff, q, i_e, b_n), epsabs=0.0, epsrel=1e-12)[0]
            for a, b in ((0.0, r_eff), (r_eff, r_trunc), (r_trunc, np.inf))
        )
        assert inner + mid + outer == pytest.approx(1.0, rel=1e-10)
        assert inner + mid == pytest.approx(0.9999, rel=1e-7)

    for bad_ff in (1.0, math.nan):
        with pytest.raises(ValueError, match="flux_fraction"):
            sersic_truncation_radius(1.0, 0.5, flux_fraction=bad_ff)


def test_validate_galaxy_identifier_rejects_invalid_and_reserved() -> None:
    """Reject malformed tokens for all names, and reserved/morph suffixes for components only."""
    bad = [
        ("", "non-empty"),
        ("a b", "whitespace"),
        ("a.b", r"\."),
        ("a_flux_b", "_flux_"),
        ("disk_flux", "_flux"),
        ("flux_r", "flux_"),
        (123, "non-empty"),
    ]
    for tok, match in bad:
        for is_comp in (False, True):
            with pytest.raises(ValueError, match=match):
                validate_galaxy_identifier(tok, name="ident", is_component=is_comp)
    comp_only = [
        ("ra_gal", "reserved"),
        ("offset_dec", "reserved"),
        ("bulge_n", "_n"),
        ("disk_r_eff", "_r_eff"),
        ("bar_q", "_q"),
        ("core_pa", "_pa"),
    ]
    for comp, match in comp_only:
        assert validate_galaxy_identifier(comp, name="ident") == comp
        with pytest.raises(ValueError, match=match):
            validate_galaxy_identifier(comp, name="component", is_component=True)


def _comp_schema(
    name: str, bands: tuple[str, ...], *, chromatic: tuple[str, ...] = ()
) -> ParsedComponentSchema:
    """Build an expected ParsedComponentSchema for compact schema assertions."""
    sb = sorted(bands)
    return ParsedComponentSchema(
        name=name,
        flux_cols={b: f"host.{name}_flux_{b}" for b in sb},
        morph_cols={
            p: ({b: f"host.{name}_{p}_{b}" for b in sb} if p in chromatic else f"host.{name}_{p}")
            for p in ("n", "r_eff", "q", "pa")
        },
        achromatic=not chromatic,
    )


def _cols_for(comp: str, bands: tuple[str, ...], *morph: str) -> list[str]:
    """Expand host.<comp>_flux_<band> and morphology columns for schema failure cases."""
    return [f"host.{comp}_flux_{b}" for b in bands] + [f"host.{comp}_{m}" for m in morph]


def test_validate_galaxy_identifier_and_parse_galaxy_columns() -> None:
    """Verify multi-component, mixed-achromatic, and survey-prefixed column schema parsing."""
    assert validate_galaxy_identifier("host_1", name="node_label") == "host_1"
    assert validate_galaxy_identifier("disk_inner", name="component", is_component=True) == "disk_inner"
    assert validate_galaxy_identifier("lsst_r", name="band") == "lsst_r"

    bulge = _comp_schema("bulge", ("lsst_r", "lsst_i"), chromatic=("n", "r_eff", "q", "pa"))
    disk = _comp_schema("disk", ("lsst_r", "r"), chromatic=("r_eff",))
    inner = _comp_schema("disk_inner", ("r",))
    columns = ["sn.z", "host2.halo_flux_r", *(f"host.{f}" for f in _POS_FIELDS)]
    for s in (disk, inner, bulge):
        columns.extend(s.flux_cols.values())
        for v in s.morph_cols.values():
            columns.extend(v.values() if isinstance(v, dict) else [v])
    assert parse_galaxy_columns(columns, "host") == ParsedGalaxySchema("host", (bulge, disk, inner))


def test_parse_galaxy_columns_rejects_incomplete_or_ambiguous_schemas() -> None:
    """Raise ValueError on missing flux, missing/incomplete/conflicting morph, or invalid tokens."""
    sh = ("n", "r_eff", "q", "pa")
    cases = [
        (["host.ra_gal", "host.dec_gal"], "No galaxy flux columns"),
        (_cols_for("disk", ("r",), "n", "r_eff", "q"), "pa"),
        (_cols_for("disk", ("r", "i"), "n", "r_eff_r", "q", "pa"), "r_eff"),
        (_cols_for("disk", ("r",), "n", "n_r", "r_eff", "q", "pa"), "both"),
        (_cols_for("bad_n", ("r",), *sh), "component"),
        (_cols_for("disk", ("",), *sh), "band"),
        (_cols_for("disk", ("flux_r",), *sh), "flux_"),
        (_cols_for("flux_r", ("i",), *sh), "flux_"),
        (
            _cols_for("disk", ("inner_q",), "n_inner_q", "r_eff_inner_q", "q_inner_q", "pa_inner_q")
            + _cols_for("disk_n_inner", ("inner_q",), "n", "r_eff", "pa"),
            r"host\.disk_n_inner_q",
        ),
    ]
    for columns, match in cases:
        with pytest.raises(ValueError, match=match):
            parse_galaxy_columns(columns, "host")


def _comp(flux: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    """Build a minimal GalaxyLight component spec dict."""
    base: dict[str, Any] = {
        "flux": {"r": 100.0, "i": 150.0} if flux is None else flux,
        "n": 1.0,
        "r_eff": 0.5,
        "q": 0.6,
        "pa": 35.0,
    }
    return {**base, **kw}


def _d(flux: dict[str, Any] | None = None, **kw: Any) -> dict[str, dict[str, Any]]:
    """Build a single-disk components mapping for concise parameterized tests."""
    return {"disk": _comp(flux, **kw)}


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
        vals = {k: node.get_param(state, k) for k in _POS_FIELDS}
        for v in vals.values():
            ok = (
                isinstance(v, float)
                if num_samples == 1
                else isinstance(v, np.ndarray) and v.dtype == np.float64 and v.shape == (num_samples,)
            )
            assert ok
        if mode in ("follow", "offset"):
            inv_dx, inv_dy = sky_to_tangent(vals["ra_gal"], vals["dec_gal"], ra0, dec0)
            np.testing.assert_allclose(inv_dx, -np.asarray(vals["offset_ra"]), rtol=0.0, atol=1e-10)
            np.testing.assert_allclose(inv_dy, -np.asarray(vals["offset_dec"]), rtol=0.0, atol=1e-10)
            if mode == "offset":
                np.testing.assert_allclose(vals["offset_ra"], dx)
                np.testing.assert_allclose(vals["offset_dec"], dy)
                assert np.all(np.asarray(vals["ra_gal"]) < ra0) and np.all(np.asarray(vals["dec_gal"]) > dec0)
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

    d, c = _d(), {"centre": (0.0, 0.0)}
    fl = {"ra": 1.0, "dec": 2.0, "offset": "follow_light"}
    bad_init: list[tuple[dict[str, Any], dict[str, Any]]] = [
        ({}, c),
        ({"bulge_n": _comp()}, c),
        (d, {"bands": [], **c}),
        (d, {"bands": ["r", "r"], **c}),
        (d, {"bands": "ri", **c}),
        (d, {"bands": ["r", "g"], **c}),
        ({"disk": _comp(), "bar": _comp(flux={"r": 1.0})}, c),
        (_d(r_eff={"r": 0.5}), c),
        (d, {**c, "ra": 1.0}),
        (d, {**c, "offset": (0.0, 0.0)}),
        (d, {"ra": 1.0, "dec": 2.0, "offset": (0.0, 0.0), "offset_band": "r"}),
        (d, {"centre": None, "offset": None, "ra": 1.0}),
        (d, fl),
        (d, {**fl, "offset_band": "g"}),
        (d, {"ra": 1.0, "offset": (0.0, 0.0)}),
        (d, {}),
        (d, {"centre": (1.0,), "node_label": "host"}),
        (d, {**c, "node_label": "bad.label"}),
    ]
    for comps, extra in bad_init:
        with pytest.raises(ValueError):
            GalaxyLight(comps, **extra)


def test_galaxy_light_rejects_grammar_collisions() -> None:
    """Reject '_flux'/'flux_' identifiers and cross-component parameter key collisions."""
    from emulynx.images import GalaxyLight

    with pytest.raises(ValueError, match="_flux"):
        GalaxyLight({"disk_flux": _comp()}, centre=(0.0, 0.0), node_label="host")
    with pytest.raises(ValueError, match="flux_"):
        GalaxyLight(_d(flux={"flux_r": 10.0}), centre=(0.0, 0.0), node_label="host")
    colliding = {
        "disk": _comp(flux={"inner_q": 10.0}, n={"inner_q": 1.0}),
        "disk_n_inner": _comp(flux={"inner_q": 20.0}),
    }
    with pytest.raises(ValueError, match=r"disk_n_inner_q.*host|host.*disk_n_inner_q"):
        GalaxyLight(colliding, centre=(0.0, 0.0), node_label="host")
    shared_ambiguous = {"disk": _comp(flux={"inner_q": 10.0}), "disk_n_inner": _comp(flux={"inner_q": 20.0})}
    with pytest.raises(ValueError, match="both"):
        GalaxyLight(shared_ambiguous, centre=(0.0, 0.0), node_label="host")


@pytest.mark.parametrize("num_samples", [1, 3])
def test_galaxy_light_arrow_float64_contract_with_int_inputs(num_samples: int) -> None:
    """Emit native Arrow float64 for positional fields even when given integer constants or nodes."""
    from emulynx.images import GalaxyLight

    up = ParameterizedNode(node_label="int_src")
    for k, v in (("ra_i", 180), ("dec_i", 0), ("dx_i", 0), ("dy_i", 0)):
        up.add_parameter(k, v)
    nodes = [
        GalaxyLight(_d(), centre=(180, 0), node_label="host"),
        GalaxyLight(_d(), ra=180, dec=0, offset=(0, 0), node_label="host"),
        GalaxyLight(_d(), centre=(up.ra_i, up.dec_i), node_label="host"),
        GalaxyLight(_d(), ra=180, dec=0, offset=(up.dx_i, up.dy_i), node_label="host"),
        GalaxyLight(_d(), ra=180, dec=0, offset="follow_light", offset_band="r", node_label="host"),
        GalaxyLight(_d(), centre=None, offset=None, node_label="host"),
    ]
    for node in nodes:
        struct_arr = node.sample_parameters(
            num_samples=num_samples, rng_info=np.random.default_rng(5)
        ).to_pyarrow_struct_array()
        for f in _POS_FIELDS:
            col = f"host.{f}"
            assert pa.types.is_float64(struct_arr.field(col).type), f"{col}: {struct_arr.field(col).type}"


def test_galaxy_light_pickle_round_trip() -> None:
    """Stdlib pickle round-trip reproduces identical sample_parameters across all four modes."""
    from emulynx.images import GalaxyLight

    nodes = [
        GalaxyLight(_d(), ra=180.0, dec=-25.0, offset="follow_light", offset_band="r", node_label="host"),
        GalaxyLight(_d(), ra=180.0, dec=-25.0, offset=(0.4, -0.3), node_label="host"),
        GalaxyLight(_d(), centre=(180.0, -25.0), node_label="host"),
        GalaxyLight(_d(), centre=None, offset=None, node_label="host"),
    ]
    for node in nodes:
        restored = pickle.loads(pickle.dumps(node))
        assert restored.sample_parameters(num_samples=8, rng_info=np.random.default_rng(19)) == (
            node.sample_parameters(num_samples=8, rng_info=np.random.default_rng(19))
        )


def test_galaxy_light_compute_bounds_validation() -> None:
    """Reject out-of-bounds morphology, negative/bool fluxes, zero offset_band flux, and invalid dec."""
    from emulynx.images import GalaxyLight

    c = {"centre": (0.0, 0.0)}
    bad_compute: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (_d(n=None), c),
        (_d(n=0.2), c),
        (_d(n=9.0), c),
        (_d(q=0.0), c),
        (_d(q=1.2), c),
        (_d(r_eff=0.0), c),
        (_d(flux={"r": -1.0, "i": 1.0}), c),
        (_d(pa=math.nan), c),
        (_d(flux={"r": True, "i": 1.0}), c),
        (
            _d(flux={"r": 0.0, "i": 10.0}),
            {"ra": 0.0, "dec": 0.0, "offset": "follow_light", "offset_band": "r"},
        ),
        (_d(), {"centre": (0.0, 95.0)}),
        (_d(), {"ra": 0.0, "dec": 95.0, "offset": (0.1, 0.2)}),
    ]
    for comps, extra in bad_compute:
        with pytest.raises(ValueError, match="host"):
            GalaxyLight(comps, node_label="host", **extra).sample_parameters(
                num_samples=4, rng_info=np.random.default_rng(3)
            )
    off_node = GalaxyLight(_d(), ra=0.0, dec=0.0, offset=(0.2, 0.3), node_label="host")
    off_state = off_node.sample_parameters(num_samples=1, rng_info=np.random.default_rng(3))
    with pytest.raises(ValueError, match="host"):
        off_node.compute(off_state, offset_ra=math.nan)
    assert off_node.get_param(off_state, "offset_ra") == 0.2


def test_galaxy_light_follow_light_ks_radial_flux_share_and_pa_oracle() -> None:
    """Verify follow_light component share, KS elliptical Sersic CDF, and sky-frame PA moments."""
    from emulynx.images import GalaxyLight

    n_draws = 8000
    fl_kw: dict[str, Any] = dict(ra=120.0, dec=-10.0, offset="follow_light", offset_band="r")
    mix_comps = {
        "bulge": _comp({"r": 30.0}, n=0.5, r_eff=0.01, q=1.0, pa=0.0),
        "disk": _comp({"r": 70.0}, n=0.5, r_eff=10.0, q=1.0, pa=0.0),
    }
    mix = GalaxyLight(mix_comps, node_label="mix", **fl_kw)
    mix_state = mix.sample_parameters(num_samples=n_draws, rng_info=np.random.default_rng(42))
    r_mix = np.hypot(mix.get_param(mix_state, "offset_ra"), mix.get_param(mix_state, "offset_dec"))
    assert abs(float(np.mean(r_mix < 0.5)) - 0.30) < 4.0 * math.sqrt(0.30 * 0.70 / n_draws)

    q, r_eff = 0.35, 0.8
    for n_s in (1.0, 4.0):
        b_n = sersic_b_n(n_s)
        for pa_deg in (0.0, 35.0, 125.0):
            node = GalaxyLight(
                _d({"r": 100.0}, n=n_s, r_eff=r_eff, q=q, pa=pa_deg), node_label="gal", **fl_kw
            )
            seed = 100 + int(pa_deg) + int(10 * n_s)
            state = node.sample_parameters(num_samples=n_draws, rng_info=np.random.default_rng(seed))
            dx, dy = node.get_param(state, "offset_ra"), node.get_param(state, "offset_dec")
            pa_rad = math.radians(pa_deg)
            r_ell = np.hypot(
                dx * math.sin(pa_rad) + dy * math.cos(pa_rad),
                (dx * math.cos(pa_rad) - dy * math.sin(pa_rad)) / q,
            )
            cdf = lambda r, _n=n_s, _b=b_n: gammainc(2.0 * _n, _b * (r / r_eff) ** (1.0 / _n))  # noqa: E731
            assert kstest(r_ell, cdf).pvalue > 0.01
            # Elliptical-radius trimming keeps heavy-tailed n=4 moments low-variance with zero PA bias.
            core = r_ell <= np.quantile(r_ell, 0.90)
            cxx, cyy = float(np.mean(dx[core] ** 2)), float(np.mean(dy[core] ** 2))
            cxy = float(np.mean(dx[core] * dy[core]))
            assert _pa_diff_deg(math.degrees(0.5 * math.atan2(2.0 * cxy, cyy - cxx)) % 180.0, pa_deg) < 3.0


def test_galaxy_light_lightcurvelynx_resolved_strong_lens_and_arrow(
    tmp_path: Path, make_survey_info: Callable[..., SurveyInfo]
) -> None:
    """Verify cycle-free DAG, 0/1/multi-image expansion, and native Arrow float64 round-trip."""
    from emulynx.images import GalaxyLight

    si = make_survey_info(name="none", n_visits=1, filters=["r"], seeing=0.7, noise_err=None)
    si.obstable.radius = 1.75
    sim_kw = dict(survey_info=si, apply_saturation=False, progress_bar=False)

    sn = ConstantSEDModel(brightness=100.0, ra=180.0, dec=0.0, redshift=0.2, t0=60000.0, node_label="sn")
    host = GalaxyLight(
        _d(flux={"r": 50.0}), ra=sn.ra, dec=sn.dec, offset="follow_light", offset_band="r", node_label="host"
    )
    sn.add_parameter("host", host.ra_gal)
    sn_res = simulate_lightcurves(sn, num_samples=2, rng=np.random.default_rng(1), **sim_kw)
    assert len(sn_res) == 2 and "host.ra_gal" in sn_res["params"].iloc[0]

    src = ConstantSEDModel(brightness=200.0, ra=180.0, dec=0.0, redshift=0.5, t0=60000.0, node_label="src")
    fl = dict(ra=src.ra, dec=src.dec, offset="follow_light", offset_band="r")
    lh = GalaxyLight(_d({"r": 80.0}), node_label="lensed_host", **fl)
    lg = GalaxyLight({"bulge": _comp({"r": 120.0}, n=4.0)}, centre=None, offset=None, node_label="lens_gal")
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
    lens_res = simulate_lightcurves(
        lens_model, num_samples=3, batch_size=3, rng=np.random.default_rng(2), **sim_kw
    )
    params = lens_res["params"]
    assert len(lens_res) == 3 and params.iloc[1]["lensed_host.ra_gal"] == params.iloc[2]["lensed_host.ra_gal"]
    lens_cols = tuple(f"lens_gal.{f}" for f in _POS_FIELDS)
    struct_arr = state.to_pyarrow_struct_array()
    cols = [c for c in state.get_all_params_names() if c.startswith(("lensed_host.", "lens_gal."))]
    out_path = tmp_path / "galaxy_params.parquet"
    pq.write_table(pa.table({c: struct_arr.field(c) for c in cols}), out_path)
    loaded = pq.read_table(out_path)
    assert len(loaded) == 3 and loaded["lensed_host.ra_gal"].null_count == 0
    assert loaded["lensed_host.ra_gal"][1].as_py() == loaded["lensed_host.ra_gal"][2].as_py()
    pa_type = params.dtype.pyarrow_dtype
    for col in lens_cols:
        assert pa.types.is_float64(pa_type.field(col).type) and all(math.isnan(r[col]) for r in params)
        assert pa.types.is_float64(struct_arr.field(col).type)
        assert pa.types.is_float64(loaded.schema.field(col).type) and np.all(np.isnan(loaded[col].to_numpy()))
