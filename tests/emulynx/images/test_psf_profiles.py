"""Tests for tabulated Kolmogorov and custom radial PSF profiles."""

from __future__ import annotations

import math
import pickle
from typing import Any

import numpy as np
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from scipy import integrate, special

from emulynx.images import Kolmogorov, PSFProfile, RadialPSFModel, SceneGrid, UsePSF, psf_to_fourier
from emulynx.images._kolmogorov import KOLMOGOROV_C_A, _build_table, eval_kolmogorov, kolmogorov_u_hm
from emulynx.sampler import FWHM_TO_SIGMA, compute_psf_sigma
from emulynx.workspace import PSFGridSpec


def _make_scene_grid(
    ny: int, nx: int, *, oversampling: int = 2, native_pixel_scale: float = 0.2
) -> SceneGrid:
    """Build a centered even-sized SceneGrid for FFT PSF tests."""
    return SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_pixel_scale,
        oversampling=oversampling,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=0,
    )


def _kolmogorov_quad_oracle(u: float) -> float:
    """Integrate the exact normalized Kolmogorov Hankel transform on ``[0, 12]`` via ``quad``."""
    i0_exact = 0.6 * math.gamma(6.0 / 5.0)
    n_zeros = max(1, int(12.0 * u / math.pi) + 2)
    zeros = special.jn_zeros(0, n_zeros) / u
    pts = [0.0, *(float(z) for z in zeros if z < 12.0), 12.0]
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        val, _ = integrate.quad(
            lambda k, _u=u: k * float(special.j0(k * _u)) * math.exp(-(k ** (5.0 / 3.0))),
            a,
            b,
            epsabs=1e-17,
            epsrel=1e-13,
        )
        total += val
    return total / i0_exact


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


def test_kolmogorov_table_accuracy_positivity_monotonicity_and_splice() -> None:
    """Tabulated Kolmogorov engine matches quad oracle, stays positive/monotone, and splices cleanly."""
    expected_c_a = (10.0 * math.pi * (2.0 ** (6.0 / 5.0))) / (3.0 * math.gamma(6.0 / 5.0))
    assert float(KOLMOGOROV_C_A) == pytest.approx(expected_c_a, rel=1e-15, abs=0.0)
    assert float(eval_kolmogorov(0.0)) == pytest.approx(1.0, rel=0.0, abs=1e-15)
    assert float(eval_kolmogorov(kolmogorov_u_hm())) == pytest.approx(0.5, rel=0.0, abs=1e-12)

    # 1. Direct high-precision quad comparison at representative radii across [0.1, 60.0]
    probe_u = np.array([0.1, 1.0, 5.0, 20.0, 60.0], dtype=np.float64)
    oracle = np.array([_kolmogorov_quad_oracle(float(u)) for u in probe_u], dtype=np.float64)
    got_vec = eval_kolmogorov(probe_u)
    assert got_vec.dtype == np.float64
    assert got_vec.shape == probe_u.shape
    np.testing.assert_allclose(got_vec, oracle, rtol=1e-10, atol=0.0)
    for u_val, ref_val in zip(probe_u, oracle, strict=True):
        got_scalar = eval_kolmogorov(float(u_val))
        assert got_scalar.shape == ()
        assert got_scalar.dtype == np.float64
        assert float(got_scalar) == pytest.approx(float(ref_val), rel=1e-10, abs=0.0)

    # Shape preservation across 2D, 3D, empty, pure-tail, and mixed table/tail arrays
    mixed = np.array([[0.0, 1.5, 75.0], [80.0, 150.0, 300.0]], dtype=np.float64)
    got_mixed = eval_kolmogorov(mixed)
    assert got_mixed.shape == (2, 3)
    assert got_mixed.dtype == np.float64
    assert eval_kolmogorov(mixed.reshape(1, 2, 3)).shape == (1, 2, 3)
    assert eval_kolmogorov(np.empty((0, 4), dtype=np.float64)).shape == (0, 4)
    tail_arr = np.array([100.0, 200.0], dtype=np.float64)
    np.testing.assert_allclose(
        eval_kolmogorov(tail_arr),
        np.array([float(eval_kolmogorov(100.0)), float(eval_kolmogorov(200.0))]),
        rtol=0.0,
        atol=0.0,
    )

    # 2. Strict positivity and strict monotonicity on 10,000 points + all knot midpoints on [0, 75]
    spline, _, _ = _build_table()
    knots = spline.x
    assert knots.shape == (2048,)
    assert float(knots[0]) == 0.0
    assert float(knots[-1]) == 75.0
    midpoints = 0.5 * (knots[:-1] + knots[1:])
    dense_u = np.unique(np.concatenate([np.linspace(0.0, 75.0, 10_000, dtype=np.float64), midpoints]))
    dense_vals = eval_kolmogorov(dense_u)
    assert bool(np.all(dense_vals > 0.0))
    assert bool(np.all(np.diff(dense_vals) < 0.0))

    # 3. Exact C^0 continuity at u = 75.0 and asymptotic u^(-11/3) tail behavior
    f_at_75 = float(eval_kolmogorov(75.0))
    f_just_above = float(eval_kolmogorov(75.0 + 1e-9))
    assert f_just_above < f_at_75
    assert abs(f_just_above - f_at_75) / f_at_75 < 1e-10

    f_100 = float(eval_kolmogorov(100.0))
    f_200 = float(eval_kolmogorov(200.0))
    assert f_200 / f_100 == pytest.approx(2.0 ** (-11.0 / 3.0), rel=1e-14, abs=0.0)

    # Analytical Kolmogorov asymptotic expansion: f(u) ~ C_asymp * u^(-11/3) + C_2 * u^(-16/3).
    # At u = 75, the exact second term adds +5.26e-3 relative to leading-order C_asymp.
    i0_exact = 0.6 * math.gamma(6.0 / 5.0)
    c_asymp = (-(2.0 ** (8.0 / 3.0)) * math.gamma(11.0 / 6.0) / math.gamma(-5.0 / 6.0)) / i0_exact
    c_2 = (0.5 * (2.0 ** (13.0 / 3.0)) * math.gamma(8.0 / 3.0) / math.gamma(-5.0 / 3.0)) / i0_exact
    tail_coeff = f_200 * (200.0 ** (11.0 / 3.0))
    assert tail_coeff == pytest.approx(c_asymp, rel=6e-3, abs=0.0)
    two_term_at_75 = c_asymp * (75.0 ** (-11.0 / 3.0)) + c_2 * (75.0 ** (-16.0 / 3.0))
    assert f_at_75 == pytest.approx(two_term_at_75, rel=1e-4, abs=0.0)


@pytest.mark.parametrize("convolve_pixel", [False, True])
def test_kolmogorov_profile_area_fwhm_moments_and_fft(
    simple_obstable: ObsTable,
    seeing_only_obstable: ObsTable,
    simple_survey_info: SurveyInfo,
    make_workspace: Any,
    run_stage_in_workspace: Any,
    convolve_pixel: bool,
) -> None:
    """Kolmogorov matches equal-area, FWHM, adaptive-moment, render, FFT, and pickle contracts."""
    profile = Kolmogorov()
    assert isinstance(profile, PSFProfile)

    # Equal-area, FWHM, and adaptive moments on psf_footprint-backed and seeing-only ObsTables
    model_fp = profile.bind(simple_obstable)
    assert isinstance(model_fp, RadialPSFModel)
    sigma_eq = float(compute_psf_sigma(simple_obstable, [0])[0])
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=[0])[0])
    assert model_fp.effective_area(0) == pytest.approx(expected_area, rel=1e-12, abs=0.0)
    assert model_fp.fwhm(0) / (sigma_eq / FWHM_TO_SIGMA) == pytest.approx(0.86, abs=0.02)
    ixx, iyy, ixy = model_fp.adaptive_moments(0)
    assert ixx == iyy and ixy == 0.0
    assert (2.0 * ixx) / (2.0 * sigma_eq**2) == pytest.approx(0.8206, abs=2e-3)

    model_seeing = profile.bind(seeing_only_obstable)
    sigma_eq_s = float(compute_psf_sigma(seeing_only_obstable, [0])[0])
    assert model_seeing.fwhm(0) / (sigma_eq_s / FWHM_TO_SIGMA) == pytest.approx(0.86, abs=0.02)
    ixx_s, iyy_s, ixy_s = model_seeing.adaptive_moments(0)
    assert ixx_s == iyy_s and ixy_s == 0.0
    assert (2.0 * ixx_s) / (2.0 * sigma_eq_s**2) == pytest.approx(0.8206, abs=2e-3)

    # Unit-sum symmetric render
    grid_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=2, convolve_pixel=convolve_pixel)
    img = model_fp.render(0, grid_spec)
    assert img.dtype == np.float64
    assert img.shape == (31, 31)
    assert float(img.min()) >= 0.0
    assert float(img.sum()) == pytest.approx(1.0, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(img, img[::-1, :], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(img, img[:, ::-1], rtol=0.0, atol=1e-15)

    # Zero-shift FFT on standard and compact even SceneGrids
    for ny, nx, impulses in [
        (128, 128, ((64, 64), (41, 83))),
        (32, 32, ((16, 16), (11, 21))),
    ]:
        grid = _make_scene_grid(ny, nx)
        psf_fft = psf_to_fourier(model_fp, 0, grid, convolve_pixel=convolve_pixel)
        _assert_zero_shift_fft(psf_fft, grid, impulses)

    # Stdlib pickle round-trip of UsePSF(Kolmogorov()) and bound RadialPSFModel
    stage = UsePSF(profile)
    restored_stage = pickle.loads(pickle.dumps(stage))
    work = make_workspace(survey_info=simple_survey_info)
    run_stage_in_workspace(work, restored_stage)
    restored_from_stage = work._get_internal("psf")
    assert isinstance(restored_from_stage, RadialPSFModel)
    restored_direct = pickle.loads(pickle.dumps(model_fp))
    np.testing.assert_array_equal(restored_from_stage.render(0, grid_spec), img)
    np.testing.assert_array_equal(restored_direct.render(0, grid_spec), img)
