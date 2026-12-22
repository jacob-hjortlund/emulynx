"""Unit tests for ``emulynx.surveys.lsst.templates.Templates``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike

import emulynx as elx
from emulynx import Stage, StaticLightStage, VisitContext, Workspace
from emulynx import images as img
from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError
from emulynx.images import Gaussian, Template, UsePSF
from emulynx.images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from emulynx.images.templates import _COADD_CACHE_PRODUCT
from emulynx.surveys.lsst.templates import LSST_DEFAULT_EXT_COEFF, Templates
from emulynx.workspace import STANDARD_CORE_COLUMNS


def _make_lsst_survey(
    *,
    filters: Sequence[str] = ("r", "r"),
    times: Sequence[float] | None = None,
    seeing: ArrayLike | None = None,
    psf_footprint: ArrayLike | None = None,
    airmass: ArrayLike | None = None,
    ext_coeff: Any = None,
    eff_time_zp_scale: ArrayLike | None = None,
    pixel_scale: float = 0.2,
    radius: float = 1.75,
    survey_name: str = "lsst",
    survey_values: Mapping[str, Any] | None = None,
    extra_cols: Mapping[str, ArrayLike] | None = None,
    make_passbands: Any,
) -> SurveyInfo:
    """Build a lightweight ``SurveyInfo`` carrying pixel-variance metadata for template tests."""
    n = len(filters)
    data: dict[str, Any] = {
        "ra": np.full(n, 180.0, dtype=np.float64),
        "dec": np.full(n, 0.0, dtype=np.float64),
        "time": np.arange(n, dtype=np.float64) + 60000.0 if times is None else np.asarray(times, float),
        "filter": list(filters),
        "rotation": np.zeros(n, dtype=np.float64),
    }
    if seeing is not None:
        data["seeing"] = np.asarray(seeing, dtype=np.float64)
    if psf_footprint is not None:
        data["psf_footprint"] = np.asarray(psf_footprint, dtype=np.float64)
    if airmass is not None:
        data["airmass"] = np.asarray(airmass, dtype=np.float64)
    if ext_coeff is not None:
        data["ext_coeff"] = np.asarray(ext_coeff, dtype=np.float64)
    if eff_time_zp_scale is not None:
        data["effTimeZeroPointScale"] = np.asarray(eff_time_zp_scale, dtype=np.float64)
    if extra_cols is not None:
        data.update({k: np.asarray(v, dtype=np.float64) for k, v in extra_cols.items()})

    sv: dict[str, Any] = {
        "pixel_scale": pixel_scale,
        "zp": 1.0,
        "sky_bg_e": 100.0,
        "read_noise": 5.0,
        "dark_current": 0.0,
        "exptime": 30.0,
        "nexposure": 2,
    }
    if survey_values is not None:
        sv.update(survey_values)

    obstable = ObsTable(
        pd.DataFrame(data),
        radius=radius,
        survey_name=survey_name,
        **sv,
    )
    band_names = tuple(dict.fromkeys(filters)) or ("r",)
    info = SurveyInfo(
        obstable=obstable,
        passbands=make_passbands(band_names, survey=survey_name),
        noise_model=None,
        survey_name=survey_name,
        validate=False,
    )
    return info


def test_lsst_templates_constructor_defaults_and_validation() -> None:
    """Verify default parameter values, ``ext_coeff`` normalization, and argument validation."""
    assert LSST_DEFAULT_EXT_COEFF == {
        "u": 0.458,
        "g": 0.208,
        "r": 0.122,
        "i": 0.074,
        "z": 0.057,
        "y": 0.095,
    }

    stage = Templates()
    assert stage.min_visits == 1
    assert stage.max_seeing == 1.4
    assert stage.min_eff_time_zp_scale == 0.75
    assert stage.release_interval == 365.25
    assert stage.release_lag == 365.25
    assert stage.survey_start is None
    assert stage.quantile_max == 0.33
    assert stage.n_visits_min == 12
    assert stage.pre_release_max_visits == 12
    assert stage.ext_coeff is None
    assert stage.astrometric_error == 0.010
    assert stage.astrometric_error == DEFAULT_ASTROMETRIC_ERROR_ARCSEC
    assert stage.cell_size_px == 4000
    assert stage.cell_size_px == DEFAULT_DETECTOR_CELL_PX

    scalar_stage = Templates(ext_coeff=-0.122, survey_start=60000.0)
    assert scalar_stage.ext_coeff == pytest.approx(0.122)
    assert scalar_stage.survey_start == 60000.0

    src_map = {"r": -0.122, "g": 0.208}
    map_stage = Templates(ext_coeff=MappingProxyType(src_map))
    assert type(map_stage.ext_coeff) is dict
    assert map_stage.ext_coeff == {"r": 0.122, "g": 0.208}
    src_map["r"] = 9.9
    assert map_stage.ext_coeff["r"] == 0.122


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"min_visits": 0}, ValueError),
        ({"min_visits": True}, TypeError),
        ({"max_seeing": 0.0}, ValueError),
        ({"max_seeing": -1.0}, ValueError),
        ({"max_seeing": float("nan")}, ValueError),
        ({"max_seeing": True}, ValueError),
        ({"min_eff_time_zp_scale": -0.1}, ValueError),
        ({"min_eff_time_zp_scale": float("inf")}, ValueError),
        ({"min_eff_time_zp_scale": False}, ValueError),
        ({"release_interval": 0.0}, ValueError),
        ({"release_interval": float("nan")}, ValueError),
        ({"release_lag": -1.0}, ValueError),
        ({"release_lag": float("inf")}, ValueError),
        ({"survey_start": float("nan")}, ValueError),
        ({"survey_start": float("-inf")}, ValueError),
        ({"survey_start": True}, ValueError),
        ({"quantile_max": 0.0}, ValueError),
        ({"quantile_max": 1.01}, ValueError),
        ({"quantile_max": float("nan")}, ValueError),
        ({"quantile_max": True}, ValueError),
        ({"n_visits_min": 0}, ValueError),
        ({"n_visits_min": True}, TypeError),
        ({"pre_release_max_visits": 0}, ValueError),
        ({"pre_release_max_visits": False}, TypeError),
        ({"astrometric_error": -0.001}, ValueError),
        ({"astrometric_error": True}, ValueError),
        ({"cell_size_px": 0}, ValueError),
        ({"cell_size_px": True}, TypeError),
        ({"ext_coeff": True}, ValueError),
        ({"ext_coeff": float("nan")}, ValueError),
        ({"ext_coeff": float("inf")}, ValueError),
        ({"ext_coeff": {"": 0.1}}, ValueError),
        ({"ext_coeff": {1: 0.1}}, ValueError),
        ({"ext_coeff": {"r": True}}, ValueError),
        ({"ext_coeff": {"r": float("nan")}}, ValueError),
    ],
)
def test_lsst_templates_constructor_rejects_invalid_args(
    kwargs: dict[str, Any], exc_type: type[Exception]
) -> None:
    """Reject booleans, non-finite floats, invalid keys, and out-of-range constructor args."""
    with pytest.raises(exc_type):
        Templates(**kwargs)


def test_lsst_templates_seeing_cut_exact_boundary(make_passbands: Any) -> None:
    """Verify exact seeing boundary on seeing-only tables, footprint formula, and NaN rejection."""
    stage = Templates()

    # Seeing-only table (no psf_footprint): exact 1.4 passes, 1.401 fails, zero ULP drift.
    info_seeing = _make_lsst_survey(
        filters=("r", "r", "r"),
        seeing=(1.4, 1.401, 0.8),
        airmass=(1.0, 1.0, 1.0),
        make_passbands=make_passbands,
    )
    stage.check_compatibility(info_seeing)
    kept_idx, kept_seeing = stage._filter_quality_and_seeing(
        info_seeing.obstable, np.array([0, 1, 2], dtype=np.int64), "r"
    )
    np.testing.assert_array_equal(kept_idx, np.array([0, 2], dtype=np.int64))
    assert kept_seeing[0] == 1.4
    assert kept_seeing[1] == 0.8

    # Empty obs_idx fast path.
    empty_idx, empty_seeing = stage._filter_quality_and_seeing(
        info_seeing.obstable, np.empty(0, dtype=np.int64), "r"
    )
    assert empty_idx.dtype == np.int64 and empty_idx.size == 0
    assert empty_seeing.dtype == np.float64 and empty_seeing.size == 0

    # psf_footprint table uses pixel_scale * sqrt(psf_footprint * 2 * ln(2) / pi).
    pixel_scale = 0.2
    factor = 2.0 * math.log(2.0) / math.pi
    raw_fp = np.array([15.0, 20.0, 120.0], dtype=np.float64)
    expected_fwhm = pixel_scale * np.sqrt(raw_fp * factor)
    assert expected_fwhm[0] < 1.4 < expected_fwhm[2]
    info_fp = _make_lsst_survey(
        filters=("r", "r", "r"),
        psf_footprint=raw_fp,
        seeing=(9.9, 9.9, 0.1),  # Must be ignored when psf_footprint is present.
        airmass=(1.0, 1.0, 1.0),
        pixel_scale=pixel_scale,
        make_passbands=make_passbands,
    )
    stage.check_compatibility(info_fp)
    fp_idx, fp_seeing = stage._filter_quality_and_seeing(
        info_fp.obstable, np.array([0, 1, 2], dtype=np.int64), "r"
    )
    np.testing.assert_array_equal(fp_idx, np.array([0, 1], dtype=np.int64))
    np.testing.assert_array_equal(fp_seeing, expected_fwhm[:2])

    # NaN or non-positive seeing / psf_footprint rejected upfront in check_compatibility.
    for bad_seeing in ((float("nan"), 0.8), (0.0, 0.8), (-0.5, 0.8)):
        bad_info = _make_lsst_survey(
            filters=("r", "r"),
            seeing=bad_seeing,
            airmass=(1.0, 1.0),
            make_passbands=make_passbands,
        )
        with pytest.raises(CompatibilityError):
            stage.check_compatibility(bad_info)

    for bad_fp in ((float("nan"), 10.0), (0.0, 10.0)):
        bad_fp_info = _make_lsst_survey(
            filters=("r", "r"),
            psf_footprint=bad_fp,
            airmass=(1.0, 1.0),
            make_passbands=make_passbands,
        )
        with pytest.raises(CompatibilityError):
            stage.check_compatibility(bad_fp_info)


def test_lsst_templates_transparency_cut_exact_and_four_tier_precedence(
    make_passbands: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact ZP cutoff and strict 4-tier effTimeZeroPointScale / ext_coeff precedence."""
    # Exact clear-sky boundary: d = |k| * (airmass - 1) = 0.156 passes, 0.157 fails.
    exact_stage = Templates(ext_coeff=1.0)
    info_exact = _make_lsst_survey(
        filters=("r", "r", "r"),
        seeing=(0.8, 0.8, 0.8),
        airmass=(1.0, 1.156, 1.157),
        make_passbands=make_passbands,
    )
    exact_stage.check_compatibility(info_exact)
    kept_idx, _ = exact_stage._filter_quality_and_seeing(
        info_exact.obstable, np.array([0, 1, 2], dtype=np.int64), "r"
    )
    np.testing.assert_array_equal(kept_idx, np.array([0, 1], dtype=np.int64))

    # Tier 0: direct effTimeZeroPointScale succeeds without airmass or ext_coeff.
    tier0_stage = Templates()
    info_tier0 = _make_lsst_survey(
        filters=("J", "J", "J"),  # Unknown band is fine because ext_coeff is unused.
        seeing=(0.8, 0.8, 0.8),
        eff_time_zp_scale=(0.75, 0.749, 1.0),
        make_passbands=make_passbands,
    )
    assert "airmass" not in info_tier0.obstable
    assert "ext_coeff" not in info_tier0.obstable
    tier0_stage.check_compatibility(info_tier0)
    t0_idx, _ = tier0_stage._filter_quality_and_seeing(
        info_tier0.obstable, np.array([0, 1, 2], dtype=np.int64), "J"
    )
    np.testing.assert_array_equal(t0_idx, np.array([0, 2], dtype=np.int64))

    for bad_zp in ((-0.01, 1.0), (float("nan"), 1.0), (float("inf"), 1.0)):
        bad_t0 = _make_lsst_survey(
            filters=("r", "r"),
            seeing=(0.8, 0.8),
            eff_time_zp_scale=bad_zp,
            make_passbands=make_passbands,
        )
        with pytest.raises(CompatibilityError):
            tier0_stage.check_compatibility(bad_t0)

    # Tier 1: explicit scalar/mapping overrides ObsTable ext_coeff (abs(k) applied).
    info_override = _make_lsst_survey(
        filters=("r", "r"),
        seeing=(0.8, 0.8),
        airmass=(1.1, 1.4),
        ext_coeff=(-10.0, -10.0),  # Would reject both if not overridden.
        make_passbands=make_passbands,
    )
    for explicit in (0.5, -0.5, {"r": 0.5}, {"r": -0.5}):
        t1_stage = Templates(ext_coeff=explicit)
        t1_stage.check_compatibility(info_override)
        # d = 0.5 * (1.1 - 1.0) = 0.05 passes; d = 0.5 * 0.4 = 0.2 fails.
        t1_idx, _ = t1_stage._filter_quality_and_seeing(
            info_override.obstable, np.array([0, 1], dtype=np.int64), "r"
        )
        np.testing.assert_array_equal(t1_idx, np.array([0], dtype=np.int64))

    # Incomplete explicit mapping raises CompatibilityError (no silent partial fallback).
    info_two_band = _make_lsst_survey(
        filters=("r", "g"),
        seeing=(0.8, 0.8),
        airmass=(1.1, 1.1),
        ext_coeff=(-0.1, -0.2),
        make_passbands=make_passbands,
    )
    incomplete_stage = Templates(ext_coeff={"r": 0.122})
    with pytest.raises(CompatibilityError, match="g"):
        incomplete_stage.check_compatibility(info_two_band)
    with pytest.raises(CompatibilityError, match="g"):
        incomplete_stage._filter_quality_and_seeing(
            info_two_band.obstable, np.array([1], dtype=np.int64), "g"
        )

    # Tier 2: ObsTable ext_coeff (negative scalar, mapping, per-row Series) overrides defaults.
    t2_stage = Templates()
    info_t2_scalar = _make_lsst_survey(
        filters=("r", "r"),
        seeing=(0.8, 0.8),
        airmass=(1.1, 1.2),  # With default r=0.122 both pass; with |k|=1.0 only idx 0 passes.
        survey_values={"ext_coeff": -1.0},
        make_passbands=make_passbands,
    )
    t2_stage.check_compatibility(info_t2_scalar)
    t2_s_idx, _ = t2_stage._filter_quality_and_seeing(
        info_t2_scalar.obstable, np.array([0, 1], dtype=np.int64), "r"
    )
    np.testing.assert_array_equal(t2_s_idx, np.array([0], dtype=np.int64))

    info_t2_map = _make_lsst_survey(
        filters=("r", "r", "g"),
        seeing=(0.8, 0.8, 0.8),
        airmass=(1.1, 1.2, 1.2),
        survey_values={"ext_coeff": {"r": -1.0, "g": -0.2}},
        make_passbands=make_passbands,
    )
    t2_stage.check_compatibility(info_t2_map)
    t2_m_idx, _ = t2_stage._filter_quality_and_seeing(
        info_t2_map.obstable, np.array([0, 1], dtype=np.int64), "r"
    )
    np.testing.assert_array_equal(t2_m_idx, np.array([0], dtype=np.int64))

    info_t2_col = _make_lsst_survey(
        filters=("r", "r"),
        seeing=(0.8, 0.8),
        airmass=(1.2, 1.2),
        ext_coeff=(-1.0, -0.1),  # d=0.2 fails, d=0.02 passes.
        make_passbands=make_passbands,
    )
    t2_stage.check_compatibility(info_t2_col)
    t2_c_idx, _ = t2_stage._filter_quality_and_seeing(
        info_t2_col.obstable, np.array([0, 1], dtype=np.int64), "r"
    )
    np.testing.assert_array_equal(t2_c_idx, np.array([1], dtype=np.int64))

    # Tier 3: fallback to LSST_DEFAULT_EXT_COEFF for u..y; unknown band rejected.
    t3_stage = Templates()
    info_t3 = _make_lsst_survey(
        filters=("u", "z"),
        seeing=(0.8, 0.8),
        airmass=(1.4, 1.4),  # u: 0.458*0.4=0.1832 (fail); z: 0.057*0.4=0.0228 (pass).
        make_passbands=make_passbands,
    )
    t3_stage.check_compatibility(info_t3)
    u_idx, _ = t3_stage._filter_quality_and_seeing(info_t3.obstable, np.array([0], dtype=np.int64), "u")
    z_idx, _ = t3_stage._filter_quality_and_seeing(info_t3.obstable, np.array([1], dtype=np.int64), "z")
    assert u_idx.size == 0
    np.testing.assert_array_equal(z_idx, np.array([1], dtype=np.int64))

    info_unknown = _make_lsst_survey(
        filters=("J", "r"),
        seeing=(0.8, 0.8),
        airmass=(1.0, 1.0),
        make_passbands=make_passbands,
    )
    with pytest.raises(CompatibilityError, match="J"):
        t3_stage.check_compatibility(info_unknown)
    with pytest.raises(CompatibilityError, match="J"):
        t3_stage._filter_quality_and_seeing(info_unknown.obstable, np.array([0], dtype=np.int64), "J")

    # Missing, < 1.0, or NaN airmass rejected when Tier 0 is absent.
    info_no_airmass = _make_lsst_survey(
        filters=("r", "r"),
        seeing=(0.8, 0.8),
        make_passbands=make_passbands,
    )
    with pytest.raises(CompatibilityError, match="airmass"):
        t3_stage.check_compatibility(info_no_airmass)

    for bad_am in ((0.99, 1.0), (float("nan"), 1.0), (float("inf"), 1.0)):
        bad_am_info = _make_lsst_survey(
            filters=("r", "r"),
            seeing=(0.8, 0.8),
            airmass=bad_am,
            make_passbands=make_passbands,
        )
        with pytest.raises(CompatibilityError, match="airmass"):
            t3_stage.check_compatibility(bad_am_info)

    # Scalar and mapping ext_coeff paths never scan obstable["filter"].
    orig_getitem = ObsTable.__getitem__
    filter_reads: list[str] = []

    def _spy_getitem(self: ObsTable, key: Any) -> Any:
        if key == "filter":
            filter_reads.append(key)
        return orig_getitem(self, key)

    monkeypatch.setattr(ObsTable, "__getitem__", _spy_getitem)
    Templates(ext_coeff=0.5)._filter_quality_and_seeing(
        info_override.obstable, np.array([0, 1], dtype=np.int64), "r"
    )
    Templates(ext_coeff={"r": 0.5})._filter_quality_and_seeing(
        info_override.obstable, np.array([0, 1], dtype=np.int64), "r"
    )
    t2_stage._filter_quality_and_seeing(info_t2_scalar.obstable, np.array([0, 1], dtype=np.int64), "r")
    t2_stage._filter_quality_and_seeing(info_t2_map.obstable, np.array([0, 1], dtype=np.int64), "r")
    t3_stage._filter_quality_and_seeing(info_t3.obstable, np.array([0], dtype=np.int64), "u")
    assert filter_reads == []


@pytest.fixture
def lsst_template_runner(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_passbands: Any,
) -> Callable[..., tuple[Workspace, Callable[..., Template | None]]]:
    """Build a workspace and ``run_visit(stage, obs_idx)`` helper for ``lsst.Templates``."""

    def _build(
        times: Sequence[float],
        seeing: ArrayLike | None = None,
        *,
        airmass: ArrayLike | None = None,
    ) -> tuple[Workspace, Callable[..., Template | None]]:
        n = len(times)
        info = _make_lsst_survey(
            filters=("r",) * n,
            times=times,
            seeing=np.full(n, 0.8) if seeing is None else seeing,
            airmass=np.ones(n) if airmass is None else airmass,
            make_passbands=make_passbands,
        )
        obs = info.obstable
        comp = build_component_table(
            {"SNIa": make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(0, float(times[0]), 0.0, "r")])])},
            survey_idx=0,
        )
        work = make_workspace(
            components=comp, survey_info=info, extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"}
        )
        run_stage_in_workspace(work, UsePSF(Gaussian()), stage_idx=0)
        run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)

        def _run_visit(stage: Templates, obs_idx: int, *, mjd: float | None = None) -> Template | None:
            work._set_visit(
                VisitContext(
                    obs_idx,
                    float(obs["time"].iloc[obs_idx]) if mjd is None else mjd,
                    str(obs["filter"].iloc[obs_idx]),
                    0.2,
                    0.0,
                    None,
                    None,
                )
            )
            run_stage_in_workspace(work, stage, stage_idx=2)
            with work._stage_scope(
                3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}
            ):
                return work["template"]  # type: ignore[no-any-return]

        return work, _run_visit

    return _build


def test_lsst_templates_release_boundaries_exact_nextafter_and_non_dyadic(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
) -> None:
    """Pin exact, ``nextafter``, non-dyadic (365.1, lag=0), and ``survey_start`` release boundaries."""
    t0 = 60000.0
    default_stage, nd_stage = Templates(), Templates(release_interval=365.1, release_lag=0.0)
    assert default_stage._release_number(t0, t0) < 1 and (60365.1 - t0) / 365.1 < 1.0
    for stage, interval, lag in ((default_stage, 365.25, 365.25), (nd_stage, 365.1, 0.0)):
        for n in (1, 2, 3):
            b = t0 + n * interval + lag
            assert stage._release_number(np.nextafter(b, -np.inf), t0) == n - 1
            assert stage._release_number(b, t0) == n
            assert stage._release_number(np.nextafter(b, np.inf), t0) == n

    # Full run(work) across DR1/DR2 exact and nextafter boundaries (including VisitContext mjd drift).
    b1, b2 = t0 + 365.25 + 365.25, t0 + 2.0 * 365.25 + 365.25
    _, run_visit = lsst_template_runner(
        [
            t0,
            t0 + 500.0,
            np.nextafter(b1, -np.inf),
            b1,
            np.nextafter(b1, np.inf),
            np.nextafter(b2, -np.inf),
            b2,
        ]
    )
    for obs_idx, expected_obs in ((2, (0, 1)), (3, (0,)), (4, (0,)), (5, (0,)), (6, (0, 1, 2))):
        tmpl = run_visit(default_stage, obs_idx)
        assert tmpl is not None and tmpl.obs_indices == expected_obs
    drifted = run_visit(default_stage, 3, mjd=float(np.nextafter(b1, -np.inf)))
    assert drifted is not None and drifted.obs_indices == (0,)

    # Non-dyadic release_interval=365.1, release_lag=0.0: active visit never enters its own template.
    b1_nd = t0 + 365.1
    _, run_nd = lsst_template_runner(
        [t0, t0 + 200.0, np.nextafter(b1_nd, -np.inf), b1_nd, np.nextafter(b1_nd, np.inf)]
    )
    for obs_idx, expected_obs in ((2, (0, 1)), (3, (0, 1, 2)), (4, (0, 1, 2))):
        tmpl = run_nd(nd_stage, obs_idx)
        assert tmpl is not None and tmpl.obs_indices == expected_obs

    # survey_start override prevents calendar shift on a trimmed ObsTable starting at t0 + 200.
    _, run_trimmed = lsst_template_runner([t0 + 200.0, t0 + 500.0, b1])
    shifted, anchored = run_trimmed(Templates(), 2), run_trimmed(Templates(survey_start=t0), 2)
    assert shifted is not None and shifted.obs_indices == (0, 1)
    assert anchored is not None and anchored.obs_indices == (0,)


def test_lsst_templates_pre_release_and_active_release_quantile_selection(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
) -> None:
    """Verify pre-release max=12 tie-breaking, active-release quantile counts, and empty/min_visits None."""
    t0 = 60000.0
    # Pre-release: 16 earlier visits (0/1 fail cuts), 14 pass with a 0.90" tie split at slot 12.
    pre_seeing = [
        1.45,
        0.70,
        0.90,
        0.60,
        0.90,
        0.80,
        0.90,
        0.95,
        0.85,
        0.75,
        0.65,
        0.90,
        0.90,
        0.90,
        0.55,
        0.88,
        0.80,
    ]
    pre_airmass = [1.0, 2.5, *([1.0] * 15)]  # idx 0 fails seeing (>1.4), idx 1 fails transparency.
    _, run_pre = lsst_template_runner(
        [t0 + 10.0 * i for i in range(16)] + [t0 + 600.0], pre_seeing, airmass=pre_airmass
    )
    tmpl_pre = run_pre(Templates(), 16)
    expected_pre = tuple(sorted(sorted(range(2, 16), key=lambda i: (pre_seeing[i], i))[:12]))
    assert 12 in expected_pre and 13 not in expected_pre
    assert tmpl_pre is not None and len(tmpl_pre.obs_indices) == 12 and tmpl_pre.obs_indices == expected_pre

    # Active release quantile counts across N = 5, 12, 36, 37, 38 -> 5, 12, 12, 12, 13.
    stage = Templates()
    for n_y1, expected_k in ((5, 5), (12, 12), (36, 12), (37, 12), (38, 13)):
        y1_seeing = [0.60 + 0.02 * (i // 2) for i in range(n_y1)][::-1]
        times = [*(t0 + 5.0 * i for i in range(n_y1)), t0 + 365.25, t0 + 500.0, t0 + 750.0]
        _, run_q = lsst_template_runner(times, [*y1_seeing, 0.50, 0.50, 0.80])
        tmpl_q = run_q(stage, len(times) - 1)
        expected_q = tuple(sorted(sorted(range(n_y1), key=lambda i: (y1_seeing[i], i))[:expected_k]))
        assert (
            tmpl_q is not None and len(tmpl_q.obs_indices) == expected_k and tmpl_q.obs_indices == expected_q
        )

    # Empty active release (Y1 fail, Y2 pass) -> None (no pre-release fallback); < min_visits -> None.
    _, run_empty = lsst_template_runner(
        [t0, t0 + 50.0, t0 + 400.0, t0 + 450.0, t0 + 750.0], (1.60, 1.50, 0.70, 0.75, 0.80)
    )
    assert run_empty(stage, 4) is None
    _, run_few = lsst_template_runner([t0, t0 + 10.0, t0 + 750.0], (0.80, 0.85, 0.80))
    assert run_few(Templates(min_visits=3), 2) is None


def test_lsst_templates_active_release_o1_selection_cache(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O(1) active-release selection caching across 50 visits and < cutoff invalidation."""
    t0, n_y1, n_dr1 = 60000.0, 20, 50
    times = [t0 + 5.0 * i for i in range(n_y1)] + [t0 + 740.0 + float(j) for j in range(n_dr1 + 2)]
    seeing = [0.60 + 0.03 * i for i in range(n_y1)] + [0.85] * (n_dr1 + 2)
    work, run_visit = lsst_template_runner(times, seeing)

    counts = {"filter": 0, "time_bounds": 0}
    orig_filter, orig_tb = Templates._filter_quality_and_seeing, ObsTable.time_bounds

    def _spy_filter(
        self: Templates, obstable: ObsTable, obs_idx: np.ndarray, band: str
    ) -> tuple[np.ndarray, np.ndarray]:
        counts["filter"] += 1
        return orig_filter(self, obstable, obs_idx, band)

    def _spy_tb(self: ObsTable) -> tuple[float, float]:
        counts["time_bounds"] += 1
        return orig_tb(self)

    monkeypatch.setattr(Templates, "_filter_quality_and_seeing", _spy_filter)
    monkeypatch.setattr(ObsTable, "time_bounds", _spy_tb)

    stage = Templates()
    for j in range(n_dr1):
        obs_idx = n_y1 + j
        tmpl = run_visit(stage, obs_idx)
        assert tmpl is not None and tmpl.obs_indices == tuple(range(12))
        if j % 10 == 0:
            work._history._append_visit(
                VisitContext(obs_idx, times[obs_idx], "r", 0.2, 0.0, None, None),
                pd.DataFrame({"flux": [100.0]}),
                None,
                None,
                scene_id=0,
            )
    assert counts == {"filter": 1, "time_bounds": 1}

    # Synthetic detection with mjd < cutoff_mjd invalidates cache, drops obs_idx=0, then re-caches.
    work._history._append_visit(
        VisitContext(0, times[0], "r", 0.2, 0.0, None, None),
        pd.DataFrame({"flux": [100.0]}),
        None,
        None,
        scene_id=0,
    )
    tmpl_after = run_visit(stage, n_y1 + n_dr1)
    tmpl_cached = run_visit(stage, n_y1 + n_dr1 + 1)
    assert counts == {"filter": 2, "time_bounds": 1}
    assert tmpl_after is not None and tmpl_after.obs_indices == tuple(range(1, 13))
    assert tmpl_cached is not None and tmpl_cached.obs_indices == tuple(range(1, 13))


_TMPL_COLS = ("tmpl_n_obs", "tmpl_flux_sum", "tmpl_mean_var", "tmpl_center_var", "tmpl_err_e", "tmpl_err_n")


class _TemplateSummaryConsumer(Stage):
    """Picklable consumer recording ``Template`` summaries into alerts and objects."""

    scope, writes = "visit", ("detections", "objects")
    provides_columns = {p: STANDARD_CORE_COLUMNS[p] for p in ("detections", "objects")}
    columns = tuple(
        elx.ColumnSpec(c, "detection", int if i == 0 else float) for i, c in enumerate(_TMPL_COLS)
    )

    def __init__(self, *, read_template: bool = True, alert_after_mjd: float = 60700.0) -> None:
        self.read_template, self.alert_after_mjd = read_template, alert_after_mjd
        self.reads = ("components", "history", "template") if read_template else ("components", "history")

    def run(self, work: Workspace) -> None:
        assert work.visit is not None
        mjd = float(work.visit.mjd)
        tmpl = work["template"] if self.read_template else None
        if mjd < self.alert_after_mjd:
            return
        c0 = work["components"].components.iloc[0]
        sid, ra, dec = work.scene.scene_id, float(c0["ra"]), float(c0["dec"])
        vals: tuple[Any, ...] = (0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if tmpl is not None:
            assert tmpl.image.variance is not None
            cv = float(tmpl.image.variance[-tmpl.image.origin_j, -tmpl.image.origin_i])
            vals = (
                len(tmpl.obs_indices),
                float(tmpl.image.data.sum()),
                float(tmpl.mean_variance),
                cv,
                *map(float, tmpl.err_tmpl),
            )
        det: dict[str, Any] = {c: [0.0] for c in STANDARD_CORE_COLUMNS["detections"][2:-1]}
        det |= {
            "scene_id": [sid],
            "obs_idx": [work.visit.obs_idx],
            "ra": [ra],
            "dec": [dec],
            "flux": [vals[1]],
            "local_object_id": pd.Series([0], dtype="Int64"),
        }
        work["detections"] = pd.DataFrame(det | {k: [v] for k, v in zip(_TMPL_COLS, vals, strict=True)})
        n_det = work["history"].n_detections + 1
        obj_v = (sid, 0, ra, dec, 0.0, 0.0, n_det, mjd, mjd)
        work["objects"] = pd.DataFrame(
            {k: [v] for k, v in zip(STANDARD_CORE_COLUMNS["objects"], obj_v, strict=True)}
        )


def test_lsst_templates_dr1_to_dr2_shared_noise_and_covariance(
    make_nested_frame: Any, comp_row: Any, obs_dict: Any, run_stage_in_workspace: Any, make_passbands: Any
) -> None:
    """DR1 subset of DR2 shares bit-identical visit noise and matches analytical cross-covariance."""
    t0, y1, y2 = 60000.0, np.arange(10.0), np.arange(30.0)
    times = np.r_[t0 + 10.0 * y1, t0 + 370.0 + 10.0 * y2, t0 + 740.0, t0 + 1100.0]
    seeing = np.r_[0.60 + 0.01 * y1, 0.90 + 0.01 * y2, 0.80, 0.80]
    extra = {
        "sky_bg_e": np.r_[300.0 + 25.0 * y1, 400.0 + 15.0 * y2, 500.0, 500.0],
        "zp": np.r_[1.0 + 0.03 * y1, 0.9 + 0.02 * y2, 1.0, 1.0],
    }
    info = _make_lsst_survey(
        filters=("r",) * 42,
        times=times,
        seeing=seeing,
        airmass=np.ones(42),
        extra_cols=extra,
        make_passbands=make_passbands,
    )
    obs = info.obstable
    comp = build_component_table(
        {"SNIa": make_nested_frame([comp_row(0, 180.0, 0.0, [obs_dict(40, float(times[40]), 0.0, "r")])])},
        survey_idx=0,
    )
    sampler = elx.sampler.KeyedSampler(seed=7, survey_name="lsst", obstable=obs)
    work = Workspace(
        comp,
        info,
        sampler,
        stamp_size=127,
        scene=elx.SceneContext(0, (0, 0)),
        product_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
    )
    run_stage_in_workspace(work, UsePSF(img.Moffat(beta=2.5)), stage_idx=0)
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
    stage = Templates()

    def _run(obs_idx: int) -> Template:
        work._set_visit(VisitContext(obs_idx, float(times[obs_idx]), "r", 0.2, 0.0, None, None))
        run_stage_in_workspace(work, stage, stage_idx=2)
        with work._stage_scope(
            3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}
        ):
            assert isinstance(tmpl := work["template"], Template)
            return tmpl

    dr1 = _run(40)
    snap1, dr2 = dr1.image.data.copy(), _run(41)
    np.testing.assert_array_equal(dr1.image.data, snap1)
    assert dr1.obs_indices == tuple(range(10)) and dr2.obs_indices == (*range(10), 10, 11, 12)
    bg_v = np.array([float(img.visit_background_variance(obs, v)) for v in dr2.obs_indices])
    w = 1.0 / bg_v
    w1_sum, w2_sum = float(w[:10].sum()), float(w.sum())
    extra_n = sum(
        w[k]
        * math.sqrt(bg_v[k])
        * img.draw_visit_pixel_noise(sampler, v, dr2.image, stream=img.TEMPLATE_NOISE_STREAM)
        for k, v in enumerate(dr2.obs_indices)
        if v not in dr1.obs_indices
    )
    assert float(np.max(np.abs(w1_sum * dr1.image.data - w2_sum * dr2.image.data + extra_n))) < 1e-11
    cov = np.cov(dr1.image.data.ravel(), dr2.image.data.ravel(), ddof=1)
    exp_cov = float(np.sum((w[:10] / w1_sum) * (w[:10] / w2_sum) * bg_v[:10]))
    pairs = (
        (float(cov[0, 1]), exp_cov),
        (float(cov[0, 0]), dr1.mean_variance),
        (float(cov[1, 1]), dr2.mean_variance),
    )
    assert all(abs(g - e) / e <= 0.05 for g, e in pairs)


def test_lsst_templates_pipeline_emulator_e2e_lazy_and_spawn_pool_invariance(
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_passbands: Any,
    spawn_pool: Any,
    assert_emulated_catalogs_equal: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E PipelineEmulator checks on_demand laziness and bit-exact serial/spawn_pool/reorder parity."""
    times = [60000.0, 60010.0, 60020.0, 60740.0] * 2
    coords = {"ra": [180.0] * 4 + [190.0] * 4, "dec": [0.0] * 4 + [5.0] * 4}
    info = _make_lsst_survey(
        filters=("r",) * 8,
        times=times,
        seeing=np.full(8, 0.8),
        airmass=np.ones(8),
        extra_cols=coords,
        make_passbands=make_passbands,
    )
    nf = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(i, times[i], 0.0, "r") for i in range(4)]),
            comp_row(1, 190.0, 5.0, [obs_dict(i, times[i], 0.0, "r") for i in range(4, 8)]),
        ]
    )
    calls: list[int] = []
    orig_run = Templates.run

    def _spy_run(self: Templates, work: Workspace) -> None:
        assert work.visit is not None
        calls.append(work.visit.obs_idx)
        orig_run(self, work)

    monkeypatch.setattr(Templates, "run", _spy_run)
    prefix = [elx.SceneStage(), UsePSF(img.Moffat(beta=2.5)), StaticLightStage(), Templates()]
    em_kw: dict[str, Any] = {"rng": 11, "progress_bar": False}
    emu_lazy = elx.PipelineEmulator([*prefix, _TemplateSummaryConsumer(read_template=False)], stamp_size=31)
    cat_lazy = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu_lazy}, **em_kw)["lsst"]
    assert calls == [] and int(cat_lazy["lightcurve"].iloc[0]["tmpl_n_obs"].max()) == 0
    emu = elx.PipelineEmulator([*prefix, _TemplateSummaryConsumer(read_template=True)], stamp_size=31)
    cat_ser = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert len(calls) == 8 and all(
        int(cat_ser["lightcurve"].iloc[k]["tmpl_n_obs"].iloc[0]) == 3
        and float(cat_ser["lightcurve"].iloc[k]["tmpl_err_e"].iloc[0]) != 0.0
        for k in (0, 1)
    )
    monkeypatch.undo()
    assert_emulated_catalogs_equal(
        elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, executor=spawn_pool, **em_kw)[
            "lsst"
        ],
        cat_ser,
    )
    nf_rev = nf.iloc[::-1].reset_index(drop=True)
    assert_emulated_catalogs_equal(
        elx.emulate_products({"SNIa": nf_rev}, info, emulators={"lsst": emu}, **em_kw)["lsst"],
        cat_ser,
        ignore_object_id_and_order=True,
    )


def test_lsst_templates_pipeline_emulator_with_astrophot_static_light(
    make_nested_frame: Any, comp_row: Any, obs_dict: Any, make_passbands: Any
) -> None:
    """E2E with astrophot StaticLight verifies host flux, mean_variance, and core Poisson variance."""
    pytest.importorskip("astrophot")
    pytest.importorskip("torch")
    times = [60000.0, 60010.0, 60020.0, 60740.0]
    sv = {"zp": 0.25, "sky_bg_e": 10.0, "read_noise": 1.0}
    info = _make_lsst_survey(
        filters=("r",) * 4,
        times=times,
        seeing=(0.75, 0.85, 0.95, 0.80),
        airmass=np.ones(4),
        survey_values=sv,
        make_passbands=make_passbands,
    )
    keys = ("disk_flux_r", "disk_n", "disk_r_eff", "disk_q", "disk_pa", "ra_gal", "dec_gal")
    params = {f"host.{k}": [v] for k, v in zip(keys, (5000.0, 1.0, 0.4, 0.8, 25.0, 180.0, 0.0), strict=True)}
    nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(i, times[i], 0.0, "r") for i in range(4)])], params=params
    )
    stages = [
        elx.SceneStage(),
        UsePSF(img.Moffat()),
        img.StaticLight({"sn": {"host": "sky"}}),
        Templates(),
        _TemplateSummaryConsumer(),
    ]
    emu = elx.PipelineEmulator(stages, stamp_size=31)
    row = (
        elx.emulate_products({"sn": nf}, info, emulators={"lsst": emu}, rng=3, progress_bar=False)["lsst"][
            "lightcurve"
        ]
        .iloc[0]
        .iloc[0]
    )
    exp_mv = 1.0 / sum(1.0 / float(img.visit_background_variance(info.obstable, v)) for v in (0, 1, 2))
    assert int(row["tmpl_n_obs"]) == 3 and float(row["tmpl_flux_sum"]) == pytest.approx(5000.0, rel=0.10)
    assert float(row["tmpl_mean_var"]) == pytest.approx(exp_mv, rel=1e-12) and float(
        row["tmpl_center_var"]
    ) > float(row["tmpl_mean_var"])
