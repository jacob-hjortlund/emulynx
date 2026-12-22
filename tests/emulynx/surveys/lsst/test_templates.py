"""Unit tests for ``emulynx.surveys.lsst.templates.Templates``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike

from emulynx.exceptions import CompatibilityError
from emulynx.images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from emulynx.surveys.lsst.templates import LSST_DEFAULT_EXT_COEFF, Templates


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
