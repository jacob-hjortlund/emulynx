"""Unit and oracle tests for shared ObsTable pixel-variance helpers in emulynx.images.noise."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.noise_models.noise_utils import poisson_bandflux_std
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx.exceptions import CompatibilityError
from emulynx.images import (
    Gaussian,
    check_pixel_variance_compatibility,
    visit_background_variance,
    visit_pixel_variance,
)
from emulynx.images import noise as noise_mod
from emulynx.workspace import PSFGridSpec


def _make_noise_obstable(
    *,
    df_overrides: dict[str, Any] | None = None,
    survey_kwargs: dict[str, Any] | None = None,
    n_rows: int = 2,
    drop_cols: tuple[str, ...] = (),
    include_psf: bool = False,
) -> ObsTable:
    """Build a compact ObsTable with configurable per-row, per-band, or scalar noise metadata."""
    data: dict[str, Any] = {
        "ra": [180.0 + 0.1 * i for i in range(n_rows)],
        "dec": [0.0] * n_rows,
        "time": [60000.0 + float(i) for i in range(n_rows)],
        "filter": ["g" if i % 2 == 0 else "r" for i in range(n_rows)],
        "zp": [2.0 + 0.5 * i for i in range(n_rows)],
        "sky_bg_e": [100.0 + 50.0 * i for i in range(n_rows)],
        "read_noise": [5.0 + float(i) for i in range(n_rows)],
        "dark_current": [0.02 + 0.01 * i for i in range(n_rows)],
        "exptime": [30.0] * n_rows,
    }
    if include_psf:
        seeing = np.array([0.8 + 0.2 * i for i in range(n_rows)], dtype=np.float64)
        data["seeing"] = seeing
        data["psf_footprint"] = GAUSS_EFF_AREA2FWHM_SQ * (seeing / 0.2) ** 2
    if df_overrides:
        data.update(df_overrides)
    for col in drop_cols:
        data.pop(col, None)
    table = pd.DataFrame(data)
    kwargs: dict[str, Any] = {"survey_name": "noise_test"}
    if include_psf:
        kwargs["pixel_scale"] = 0.2
    if survey_kwargs:
        kwargs.update(survey_kwargs)
    return ObsTable(table, **kwargs)


@pytest.mark.parametrize(
    ("mode", "extra_df", "extra_survey", "exp_nexp"),
    [
        ("nexposure_1", {"nexposure": [1, 1]}, {}, (1.0, 1.0)),
        ("nexposure_2_snap", {"nexposure": [2, 2]}, {}, (2.0, 2.0)),
        ("exposure_count_fallback", {"exposure_count": [2, 3]}, {}, (2.0, 3.0)),
        ("nexposure_precedence", {"nexposure": [2, 1], "exposure_count": [5, 5]}, {}, (2.0, 1.0)),
        ("default_1", {}, {}, (1.0, 1.0)),
        (
            "per_band_mapping",
            {},
            {
                "zp": {"g": 1.8, "r": 2.4},
                "sky_bg_e": {"g": 90.0, "r": 180.0},
                "read_noise": {"g": 4.0, "r": 6.0},
                "dark_current": {"g": 0.01, "r": 0.03},
                "exptime": {"g": 15.0, "r": 30.0},
                "nexposure": {"g": 1.0, "r": 2.0},
            },
            (1.0, 2.0),
        ),
    ],
)
def test_visit_pixel_variance_matches_lightcurvelynx_poisson_bandflux_std(
    mode: str,
    extra_df: dict[str, Any],
    extra_survey: dict[str, Any],
    exp_nexp: tuple[float, float],
) -> None:
    """visit_pixel_variance matches lightcurvelynx poisson_bandflux_std**2 with negative clamping."""
    drop_cols = tuple(extra_survey.keys())
    obstable = _make_noise_obstable(
        df_overrides=extra_df,
        survey_kwargs=extra_survey,
        drop_cols=drop_cols,
        n_rows=2,
    )
    img = np.array([[-50.0, -1e-6, 0.0], [10.5, 250.0, 1e4]], dtype=np.float64)
    img_orig = img.copy()

    for idx in range(2):
        band = "g" if idx == 0 else "r"
        zp = extra_survey["zp"][band] if "zp" in extra_survey else float(obstable["zp"].iloc[idx])
        sky = (
            extra_survey["sky_bg_e"][band]
            if "sky_bg_e" in extra_survey
            else float(obstable["sky_bg_e"].iloc[idx])
        )
        rn = (
            extra_survey["read_noise"][band]
            if "read_noise" in extra_survey
            else float(obstable["read_noise"].iloc[idx])
        )
        dc = (
            extra_survey["dark_current"][band]
            if "dark_current" in extra_survey
            else float(obstable["dark_current"].iloc[idx])
        )
        texp = (
            extra_survey["exptime"][band]
            if "exptime" in extra_survey
            else float(obstable["exptime"].iloc[idx])
        )
        clamped = np.maximum(img, 0.0)
        expected_var = (
            np.asarray(
                poisson_bandflux_std(
                    clamped,
                    total_exposure_time=texp,
                    exposure_count=exp_nexp[idx],
                    psf_footprint=1.0,
                    sky=sky,
                    zp=zp,
                    readout_noise=rn,
                    dark_current=dc,
                    zp_err_mag=0.0,
                ),
                dtype=np.float64,
            )
            ** 2
        )
        actual_var = visit_pixel_variance(obstable, idx, img)
        assert actual_var.dtype == np.float64
        assert actual_var.shape == img.shape
        np.testing.assert_allclose(actual_var, expected_var, rtol=1e-13, atol=0.0, err_msg=mode)
        # Negative pixels clamp to 0.0 and return pure background variance.
        pure_bg = visit_background_variance(obstable, idx)
        np.testing.assert_allclose(actual_var[0, :2], pure_bg, rtol=1e-14, atol=0.0, err_msg=mode)
    np.testing.assert_array_equal(img, img_orig)


def test_visit_pixel_variance_rejects_bad_inputs() -> None:
    """visit_pixel_variance rejects non-finite or bool images and invalid scalar obs_idx."""
    obstable = _make_noise_obstable(n_rows=2)
    valid_img = np.ones((2, 2), dtype=np.float64)

    for bad_img in (
        np.array([[np.nan, 0.0]], dtype=np.float64),
        np.array([[np.inf, 0.0]], dtype=np.float64),
        np.array([[-np.inf, 0.0]], dtype=np.float64),
        np.array([[True, False]]),
    ):
        with pytest.raises(ValueError):
            visit_pixel_variance(obstable, 0, bad_img)

    with pytest.raises(TypeError):
        visit_pixel_variance(obstable, True, valid_img)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        visit_pixel_variance(obstable, 2, valid_img)
    with pytest.raises(IndexError):
        visit_pixel_variance(obstable, -1, valid_img)


def test_visit_background_variance_scalar_and_vector() -> None:
    """visit_background_variance handles scalar/vector indices, exact 0.0, and rejects bad obs_idx."""
    obstable = _make_noise_obstable(
        df_overrides={
            "zp": [2.5, 3.0],
            "sky_bg_e": [0.0, 100.0],
            "read_noise": [0.0, 5.0],
            "dark_current": [0.0, 0.02],
            "exptime": [30.0, 30.0],
            "nexposure": [2, 2],
        },
        n_rows=2,
    )
    v0 = visit_background_variance(obstable, 0)
    assert type(v0) is float
    assert v0 == 0.0

    v1 = visit_background_variance(obstable, np.int64(1))
    assert type(v1) is float
    expected_1 = (100.0 + 25.0 * 2.0 + 0.02 * 30.0) * 9.0
    assert v1 == pytest.approx(expected_1, rel=1e-14, abs=0.0)

    vec = visit_background_variance(obstable, np.array([1, 0, 1], dtype=np.int64))
    assert isinstance(vec, np.ndarray) and vec.dtype == np.float64 and vec.shape == (3,)
    np.testing.assert_allclose(vec, [expected_1, 0.0, expected_1], rtol=1e-14, atol=0.0)

    empty = visit_background_variance(obstable, [])
    assert isinstance(empty, np.ndarray) and empty.dtype == np.float64 and empty.shape == (0,)

    for bad_bool in (True, np.bool_(False)):
        with pytest.raises(TypeError):
            visit_background_variance(obstable, bad_bool)
    for bad_oob in (-1, 2, np.array([-1]), np.array([0, 2])):
        with pytest.raises(IndexError):
            visit_background_variance(obstable, bad_oob)


@pytest.mark.parametrize("obs_idx", [0, 1, 2])
def test_discrete_matched_filter_variance_oracle(obs_idx: int) -> None:
    """Matched-filter faint variance equals bg_var/sum(P^2) and matches PoissonFluxNoiseModel <= 2%."""
    obstable = _make_noise_obstable(
        df_overrides={"nexposure": [2, 2, 2], "zp_err_mag": [0.0, 0.0, 0.0]},
        n_rows=3,
        include_psf=True,
    )
    psf_model = Gaussian().bind(obstable)
    psf = psf_model.render(
        obs_idx, PSFGridSpec(shape=(51, 51), pixel_scale=0.2, oversampling=1, convolve_pixel=True)
    )
    assert float(psf.sum()) == pytest.approx(1.0, abs=1e-12)

    zp = float(obstable["zp"].iloc[obs_idx])
    sky = float(obstable["sky_bg_e"].iloc[obs_idx])
    rn = float(obstable["read_noise"].iloc[obs_idx])
    dc = float(obstable["dark_current"].iloc[obs_idx])
    texp = float(obstable["exptime"].iloc[obs_idx])
    nexp = float(obstable["nexposure"].iloc[obs_idx])
    true_bg_var = (sky + rn * rn * nexp + dc * texp) * zp * zp

    sum_p2 = float(np.sum(psf * psf))
    matched_filter_var = float(np.sum(psf * psf * true_bg_var) / (sum_p2 * sum_p2))
    helper_bg_var = visit_background_variance(obstable, obs_idx)
    assert isinstance(helper_bg_var, float)
    helper_mf_var = helper_bg_var / sum_p2
    assert helper_mf_var == pytest.approx(matched_filter_var, rel=1e-14, abs=0.0)

    lcl_std = float(
        PoissonFluxNoiseModel().compute_flux_error(
            np.array([0.0], dtype=np.float64),
            obs_table=obstable,
            indices=np.array([obs_idx], dtype=np.int64),
        )[0]
    )
    assert np.sqrt(helper_mf_var) == pytest.approx(lcl_std, rel=0.02, abs=0.0)


def test_check_pixel_variance_compatibility_accepts_minimal_valid_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check_pixel_variance_compatibility succeeds without noise_model, psf_footprint, or zp_err_mag."""
    obstable_default = _make_noise_obstable(n_rows=2, survey_kwargs={"zp_err_mag": None})
    assert "zp_err_mag" not in obstable_default
    check_pixel_variance_compatibility(obstable_default, survey_name="minimal")

    obstable_exp_count = _make_noise_obstable(df_overrides={"exposure_count": [2, 1]}, n_rows=2)
    check_pixel_variance_compatibility(obstable_exp_count, survey_name="exp_count")

    obstable_mapping = _make_noise_obstable(
        drop_cols=("zp", "sky_bg_e", "read_noise"),
        survey_kwargs={
            "zp": {"g": 2.0, "r": 2.5},
            "sky_bg_e": {"g": 80.0, "r": 120.0},
            "read_noise": 5.0,
        },
        n_rows=2,
    )

    def _forbid_scan(*args: object, **kwargs: object) -> None:
        pytest.fail("get_value_per_row must not be called by check_pixel_variance_compatibility")

    monkeypatch.setattr(obstable_mapping, "get_value_per_row", _forbid_scan)
    calls: list[str] = []
    real_resolver: Callable[..., Any] = noise_mod._resolve_obstable_column_values

    def _spy_resolver(obstable: ObsTable, col_name: str, idx_arr: Any, **kwargs: Any) -> Any:
        calls.append(col_name)
        assert idx_arr is None
        return real_resolver(obstable, col_name, idx_arr, **kwargs)

    monkeypatch.setattr(noise_mod, "_resolve_obstable_column_values", _spy_resolver)
    check_pixel_variance_compatibility(obstable_mapping, survey_name="mapping")
    assert calls == ["zp", "sky_bg_e", "read_noise", "dark_current", "exptime", "exposure_count"]


def test_check_pixel_variance_compatibility_overflow_zp_without_warning() -> None:
    """Extreme finite zp raises CompatibilityError cleanly without emitting RuntimeWarning."""
    obstable_ovf = _make_noise_obstable(df_overrides={"zp": [1e200, 2.0]}, n_rows=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(CompatibilityError, match="non-finite"):
            check_pixel_variance_compatibility(obstable_ovf, survey_name="overflow_zp")


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("empty", {"n_rows": 0}),
        ("missing_zp", {"drop_cols": ("zp",)}),
        ("missing_sky_bg_e", {"drop_cols": ("sky_bg_e",)}),
        ("missing_read_noise", {"drop_cols": ("read_noise",)}),
        ("missing_dark_current", {"drop_cols": ("dark_current",)}),
        ("missing_exptime", {"drop_cols": ("exptime",)}),
        ("zero_zp", {"df_overrides": {"zp": [0.0, 2.0]}}),
        ("nan_zp", {"df_overrides": {"zp": [np.nan, 2.0]}}),
        ("neg_sky", {"df_overrides": {"sky_bg_e": [-1.0, 100.0]}}),
        ("inf_exptime", {"df_overrides": {"exptime": [np.inf, 30.0]}}),
        ("zero_nexposure", {"df_overrides": {"nexposure": [0, 1]}}),
        ("zero_exposure_count", {"df_overrides": {"exposure_count": [0, 2]}}),
        (
            "zero_total_bg_var_row",
            {
                "df_overrides": {
                    "sky_bg_e": [0.0, 100.0],
                    "read_noise": [0.0, 5.0],
                    "dark_current": [0.0, 0.02],
                }
            },
        ),
    ],
)
def test_check_pixel_variance_compatibility_rejects_invalid_tables(
    label: str, kwargs: dict[str, Any]
) -> None:
    """check_pixel_variance_compatibility rejects empty, missing, invalid, or zero-variance ObsTables."""
    obstable = _make_noise_obstable(**kwargs)
    with pytest.raises(CompatibilityError, match=r".+"):
        check_pixel_variance_compatibility(obstable, survey_name=label)
