"""Tests for PSFProfile, RadialPSFModel, Gaussian, Moffat, and UsePSF."""

from __future__ import annotations

import math
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError
from emulynx.images import Gaussian, Moffat, PSFProfile, RadialPSFModel, SceneGrid, UsePSF, psf_to_fourier
from emulynx.sampler import compute_psf_sigma
from emulynx.workspace import GaussianPSFModel, PSFGridSpec


@pytest.mark.parametrize("obs_idx", [0, 2, 4])
@pytest.mark.parametrize("convolve_pixel", [False, True])
def test_gaussian_profile_delegates_to_gaussian_psf_model(
    simple_obstable: ObsTable, obs_idx: int, convolve_pixel: bool
) -> None:
    """Gaussian().bind(obstable) returns GaussianPSFModel with identical outputs."""
    profile = Gaussian()
    assert isinstance(profile, PSFProfile)
    model = profile.bind(simple_obstable)
    ref = GaussianPSFModel(simple_obstable)
    assert isinstance(model, GaussianPSFModel)

    assert model.effective_area(obs_idx) == ref.effective_area(obs_idx)
    assert model.fwhm(obs_idx) == ref.fwhm(obs_idx)
    assert model.adaptive_moments(obs_idx) == ref.adaptive_moments(obs_idx)

    grid_spec = PSFGridSpec(
        shape=(24, 24),
        pixel_scale=0.2,
        oversampling=2,
        convolve_pixel=convolve_pixel,
        center_offset=(0.03, -0.05),
    )
    np.testing.assert_array_equal(model.render(obs_idx, grid_spec), ref.render(obs_idx, grid_spec))


@pytest.mark.parametrize("obs_idx", [0, 2])
def test_moffat_effective_area_fwhm_and_adaptive_moments(
    simple_obstable: ObsTable, seeing_only_obstable: ObsTable, obs_idx: int
) -> None:
    """Moffat(beta=2.5) matches effective area, closed-form FWHM, and adaptive-moment ratio."""
    beta = 2.5
    profile = Moffat(beta=beta)
    c_a = math.pi * (2.0 * beta - 1.0) / ((beta - 1.0) ** 2)
    u_hm = math.sqrt(2.0 ** (1.0 / beta) - 1.0)

    # Table with psf_footprint + pixel_scale
    model_fp = profile.bind(simple_obstable)
    assert isinstance(model_fp, RadialPSFModel)
    sigma_eq_fp = float(compute_psf_sigma(simple_obstable, [obs_idx])[0])
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=[obs_idx])[0])
    assert model_fp.effective_area(obs_idx) == pytest.approx(expected_area, rel=1e-12, abs=0.0)
    expected_fwhm_fp = 2.0 * u_hm * sigma_eq_fp * math.sqrt(4.0 * math.pi / c_a)
    assert model_fp.fwhm(obs_idx) == pytest.approx(expected_fwhm_fp, rel=1e-12, abs=0.0)
    gauss_fwhm_fp = GaussianPSFModel(simple_obstable).fwhm(obs_idx)
    assert model_fp.fwhm(obs_idx) / gauss_fwhm_fp == pytest.approx(0.7201, abs=1e-3)
    ixx, iyy, ixy = model_fp.adaptive_moments(obs_idx)
    assert ixx == iyy
    assert ixy == 0.0
    assert (2.0 * ixx) / (2.0 * sigma_eq_fp**2) == pytest.approx(0.7010, abs=1e-3)

    # Seeing-only table (no psf_footprint or pixel_scale)
    model_s = profile.bind(seeing_only_obstable)
    sigma_eq_s = float(compute_psf_sigma(seeing_only_obstable, [obs_idx])[0])
    expected_fwhm_s = 2.0 * u_hm * sigma_eq_s * math.sqrt(4.0 * math.pi / c_a)
    assert model_s.fwhm(obs_idx) == pytest.approx(expected_fwhm_s, rel=1e-12, abs=0.0)
    ixx_s, iyy_s, ixy_s = model_s.adaptive_moments(obs_idx)
    assert ixx_s == iyy_s and ixy_s == 0.0
    assert (2.0 * ixx_s) / (2.0 * sigma_eq_s**2) == pytest.approx(0.7010, abs=1e-3)


@pytest.mark.parametrize("bad_beta", [1.0, 0.5, 0.0, -2.0, float("nan"), float("inf"), float("-inf"), True])
def test_moffat_rejects_invalid_beta(bad_beta: Any) -> None:
    """Moffat rejects beta <= 1.0, non-finite values, and booleans."""
    with pytest.raises(ValueError):
        Moffat(beta=bad_beta)


@pytest.mark.parametrize(
    ("seeing", "convolve_pixel", "oversampling"),
    [
        (0.8, False, 2),
        (0.8, True, 2),  # well-sampled (q=5)
        (0.25, True, 2),  # undersampled: fwhm < 1.5 * pixel_scale (q=9)
    ],
)
def test_radial_psf_model_render_convolve_pixel_oracle(
    seeing: float, convolve_pixel: bool, oversampling: int
) -> None:
    """Moffat(beta=200.0) matches GaussianPSFModel in midpoint, q=5, and q=9 pixel-convolved modes."""
    table = pd.DataFrame(
        {
            "ra": [180.0],
            "dec": [0.0],
            "time": [60000.0],
            "filter": ["r"],
            "seeing": [seeing],
        }
    )
    obstable = ObsTable(table, pixel_scale=0.2, survey_name="oracle_survey")
    grid_spec = PSFGridSpec(
        shape=(32, 32),
        pixel_scale=0.2,
        oversampling=oversampling,
        convolve_pixel=convolve_pixel,
        center_offset=(0.04, -0.07),
    )

    moffat_img = Moffat(beta=200.0).bind(obstable).render(0, grid_spec)
    gauss_img = GaussianPSFModel(obstable).render(0, grid_spec)

    assert moffat_img.dtype == np.float64
    assert moffat_img.shape == grid_spec.shape
    assert abs(float(moffat_img.sum()) - 1.0) < 1e-12
    assert float(np.max(np.abs(moffat_img - gauss_img))) < 5e-3


def test_use_psf_stage_workspace_compatibility_and_pickle(
    simple_survey_info: SurveyInfo,
    seeing_only_obstable: ObsTable,
    make_workspace: Any,
    run_stage_in_workspace: Any,
) -> None:
    """UsePSF updates work['psf'], validates profile/compatibility, and round-trips via stdlib pickle."""
    stage = UsePSF(Moffat(beta=2.5))
    assert stage.scope == "scene"
    assert stage.writes == ("psf",)
    assert stage.on_demand is False

    with pytest.raises(TypeError):
        UsePSF("not_a_profile")  # type: ignore[arg-type]

    # Compatibility passes on seeing-only table and wraps missing metadata as CompatibilityError.
    seeing_info = SurveyInfo(
        seeing_only_obstable, passbands=None, noise_model=None, survey_name="none", validate=False
    )
    stage.check_compatibility(seeing_info)

    bad_table = pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]})
    bad_info = SurveyInfo(
        ObsTable(bad_table, survey_name="missing_psf"),
        passbands=None,
        noise_model=None,
        survey_name="none",
        validate=False,
    )
    with pytest.raises(CompatibilityError):
        stage.check_compatibility(bad_info)

    # Workspace execution replaces work["psf"] with RadialPSFModel.
    work = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work, stage)
    psf_model = work._get_internal("psf")
    assert isinstance(psf_model, RadialPSFModel)

    # Stdlib pickle round-trip of both UsePSF and RadialPSFModel reproduces render bit-identically.
    restored_stage = pickle.loads(pickle.dumps(stage))
    work_restored = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work_restored, restored_stage)
    restored_model = work_restored._get_internal("psf")
    restored_direct = pickle.loads(pickle.dumps(psf_model))
    grid_spec = PSFGridSpec(shape=(21, 21), pixel_scale=0.2, oversampling=2, convolve_pixel=True)
    expected_render = psf_model.render(1, grid_spec)
    np.testing.assert_array_equal(restored_model.render(1, grid_spec), expected_render)
    np.testing.assert_array_equal(restored_direct.render(1, grid_spec), expected_render)


def test_radial_psf_model_far_wings_match_midpoint_and_normalize() -> None:
    """Far-wing pixels beyond core radius use midpoint evaluation and stay continuous."""
    table = pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.6]})
    obstable = ObsTable(table, pixel_scale=0.2, survey_name="wing_survey")
    model = Moffat(beta=2.5).bind(obstable)
    # 51x51 native grid spans [-5.0, 5.0] arcsec, well beyond core radius (~1.73 arcsec).
    spec_conv = PSFGridSpec(shape=(51, 51), pixel_scale=0.2, oversampling=1, convolve_pixel=True)
    spec_mid = PSFGridSpec(shape=(51, 51), pixel_scale=0.2, oversampling=1, convolve_pixel=False)
    img_conv = model.render(0, spec_conv)
    img_mid = model.render(0, spec_mid)
    assert abs(float(img_conv.sum()) - 1.0) < 1e-12
    assert float(np.max(np.abs(img_conv[0, :] / img_conv[-1, :] - 1.0))) < 1e-12
    # Corner far-wing ratio to midpoint stays close (only differs by tiny global normalization shift).
    assert img_conv[0, 0] == pytest.approx(img_mid[0, 0], rel=2e-2)


def _assert_zero_shift_fft(
    psf_fft: np.ndarray,
    grid: SceneGrid,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """Assert read-only complex128 unit-DC zero-shift FFT across impulse positions."""
    assert psf_fft.dtype == np.complex128
    assert psf_fft.shape == (grid.ny, grid.nx // 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert float(np.max(np.abs(psf_fft.imag))) < 1e-12
    for j0, i0 in impulses:
        delta = np.zeros(grid.shape, dtype=np.float64)
        delta[j0, i0] = 1.0
        conv = np.fft.irfft2(np.fft.rfft2(delta) * psf_fft, s=grid.shape)
        assert np.unravel_index(int(np.argmax(conv)), conv.shape) == (j0, i0)
        assert float(conv.sum()) == pytest.approx(1.0, abs=1e-12)
        dj = (np.arange(grid.ny, dtype=np.float64) - j0 + grid.ny // 2) % grid.ny - grid.ny // 2
        di = (np.arange(grid.nx, dtype=np.float64) - i0 + grid.nx // 2) % grid.nx - grid.nx // 2
        assert abs(float(np.sum(conv * dj[:, None]))) < 1e-12
        assert abs(float(np.sum(conv * di[None, :]))) < 1e-12


@pytest.mark.parametrize("profile", [Gaussian(), Moffat(beta=2.5)])
def test_psf_to_fourier_zero_centroid_shift_and_dc_gain(profile: PSFProfile) -> None:
    """psf_to_fourier preserves unit DC gain and gives <1e-12 px shift on centered and off-center impulses."""
    table = pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.8]})
    psf = profile.bind(ObsTable(table, pixel_scale=0.2, survey_name="fft_survey"))
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=128,
        ny=128,
        origin_i=-64,
        origin_j=-64,
        pad_native_px=0,
    )
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=True)
    _assert_zero_shift_fft(psf_fft, grid, ((64, 64), (41, 83)))


@pytest.mark.parametrize("profile", [Gaussian(), Moffat(beta=2.5)])
def test_psf_to_fourier_clamps_support_on_compact_grid(profile: PSFProfile) -> None:
    """Compact even grid clamps odd PSF stamp to <= min(ny, nx) - 1 and validates stamp_half_px."""
    table = pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [1.2]})
    psf = profile.bind(ObsTable(table, pixel_scale=0.2, survey_name="compact_fft_survey"))
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=32,
        ny=32,
        origin_i=-16,
        origin_j=-16,
        pad_native_px=0,
    )
    psf_fft = psf_to_fourier(psf, 0, grid, convolve_pixel=True)
    _assert_zero_shift_fft(psf_fft, grid, ((16, 16), (11, 21)))
    # Wide seeing (6 * sigma_eq / 0.1 ~ 31 px) and explicit stamp_half_px=40 both clamp to max_half=15.
    np.testing.assert_array_equal(
        psf_fft, psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=15)
    )
    np.testing.assert_array_equal(
        psf_fft, psf_to_fourier(psf, 0, grid, convolve_pixel=True, stamp_half_px=40)
    )


@pytest.mark.parametrize(
    ("bad_half", "exc_type"),
    [(0, ValueError), (-1, ValueError), (True, TypeError), (False, TypeError)],
)
def test_psf_to_fourier_rejects_invalid_stamp_half_px(bad_half: Any, exc_type: type[Exception]) -> None:
    """psf_to_fourier rejects non-positive and boolean stamp_half_px."""
    table = pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.8]})
    psf = Gaussian().bind(ObsTable(table, pixel_scale=0.2, survey_name="bad_half_survey"))
    grid = SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=0.2,
        oversampling=2,
        nx=32,
        ny=32,
        origin_i=-16,
        origin_j=-16,
        pad_native_px=0,
    )
    with pytest.raises(exc_type):
        psf_to_fourier(psf, 0, grid, stamp_half_px=bad_half)
