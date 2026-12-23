"""Tests for survey-neutral PSF photometry and naive circular aperture helpers."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from emulynx import GaussianPSFModel, PSFModel
from emulynx.images import ImagePlane
from emulynx.images._photometry import (
    evaluate_psf_photometry,
    naive_circular_aperture_flux,
    prepare_psf_stamp,
)
from emulynx.images.psf import psf_native_half_width, render_native_psf_stamp

from .conftest import DipolePSFModel, EllipticalPSFModel, _make_seeing_obstable


def _make_plane(
    data: np.ndarray,
    variance: np.ndarray | None,
    *,
    pixel_scale: float = 0.2,
    rotation: float = 0.0,
    valid_bounds: tuple[int, int, int, int] | None = None,
) -> ImagePlane:
    """Build an ``ImagePlane`` with fixed tangent point for photometry unit tests."""
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=180.0,
        dec0=0.0,
        rotation=rotation,
        pixel_scale=pixel_scale,
        origin_i=0,
        origin_j=0,
        valid_bounds=valid_bounds,
    )


def _make_psf_model(kind: str, *, pixel_scale: float = 0.2) -> tuple[PSFModel, float]:
    """Build a test PSF model and corresponding image-plane rotation angle [deg]."""
    if kind == "gaussian":
        obs = _make_seeing_obstable(seeing=0.8, pixel_scale=pixel_scale)
        return GaussianPSFModel(obs), 0.0
    if kind == "elliptical":
        obs = _make_seeing_obstable(seeing=0.8, pixel_scale=pixel_scale, rotation_deg=0.0)
        model = EllipticalPSFModel(obs, sigma_x_arcsec=0.24, sigma_y_arcsec=0.40)
        # Distinct non-zero plane rotation verifies rotation forwarding to render_native_psf_stamp.
        return model, 37.0
    obs = _make_seeing_obstable(seeing=0.8, pixel_scale=pixel_scale)
    dipole = DipolePSFModel(
        obs,
        sigma_arcsec=0.35,
        lobe_offset_arcsec=0.45,
        lobe_amp=0.25,
        neg_ring_amp=0.04,
        fixed_half_width=12,
    )
    return dipole, 15.0


@pytest.mark.parametrize("kind", ["gaussian", "elliptical", "dipole"])
def test_psf_photometry_subpixel_recovery_and_reused_stamp(kind: str) -> None:
    """Recover exact flux, error, chi2, and ndata at subpixel position and reuse placement."""
    pixel_scale = 0.2
    psf, rotation = _make_psf_model(kind, pixel_scale=pixel_scale)
    h = psf_native_half_width(psf, 0, rotation=rotation)
    x_c, y_c = 25.3, 24.7
    ix, iy = math.floor(x_c + 0.5), math.floor(y_c + 0.5)
    offset = ((x_c - ix) * pixel_scale, (y_c - iy) * pixel_scale)
    true_stamp = render_native_psf_stamp(
        psf, 0, pixel_scale, half_width=h, rotation=rotation, center_offset=offset
    )

    true_flux = 1234.5
    ny, nx = 51, 51
    data = np.zeros((ny, nx), dtype=np.float64)
    data[iy - h : iy + h + 1, ix - h : ix + h + 1] = true_flux * true_stamp
    rng = np.random.default_rng(101)
    var = rng.uniform(4.0, 25.0, size=(ny, nx))
    plane = _make_plane(data, var, pixel_scale=pixel_scale, rotation=rotation)

    placement = prepare_psf_stamp(psf, 0, plane, x_c, y_c)
    assert placement.ndata == (2 * h + 1) ** 2
    assert not placement.stamp.flags.writeable
    assert not placement.p2.flags.writeable
    if kind == "dipole":
        assert float(placement.stamp.min()) < 0.0
    if kind == "gaussian":
        p_clip = placement.stamp[placement.pj0 : placement.pj1, placement.pi0 : placement.pi1]
        ii = np.arange(placement.i0, placement.i1, dtype=np.float64)[None, :]
        jj = np.arange(placement.j0, placement.j1, dtype=np.float64)[:, None]
        assert float(np.sum(ii * p_clip)) == pytest.approx(x_c, abs=1e-6)
        assert float(np.sum(jj * p_clip)) == pytest.approx(y_c, abs=1e-6)

        # Localized residual on heterogeneous variance confirms unweighted LSQ flux and nonzero chi2.
        pert_data = data.copy()
        pert_data[iy, ix] += 50.0
        pert_var = var.copy()
        pert_var[iy, ix] = 100.0
        pert_var[iy, ix + 1] = 1.0
        pert_plane = _make_plane(pert_data, pert_var, pixel_scale=pixel_scale, rotation=rotation)
        d_pert = pert_data[placement.j0 : placement.j1, placement.i0 : placement.i1]
        v_pert = pert_var[placement.j0 : placement.j1, placement.i0 : placement.i1]
        exp_flux = float(np.sum(d_pert * p_clip)) / float(np.sum(p_clip * p_clip))
        exp_ivw = float(np.sum(d_pert * p_clip / v_pert)) / float(np.sum(p_clip * p_clip / v_pert))
        exp_chi2 = float(np.sum(((d_pert - exp_flux * p_clip) ** 2) / v_pert))
        pert_flux, _, pert_chi2 = evaluate_psf_photometry(pert_plane, placement, compute_chi2=True)
        assert pert_flux == pytest.approx(exp_flux, rel=1e-12)
        assert abs(pert_flux - exp_ivw) > 1.0
        assert pert_chi2 > 0.0 and pert_chi2 == pytest.approx(exp_chi2, rel=1e-12)

    flux, fluxerr, chi2 = evaluate_psf_photometry(plane, placement, compute_chi2=True)
    v_box = var[iy - h : iy + h + 1, ix - h : ix + h + 1]
    expected_err = math.sqrt(float(np.sum(true_stamp**2 * v_box))) / float(np.sum(true_stamp**2))
    assert type(flux) is float and type(fluxerr) is float and type(chi2) is float
    assert flux == pytest.approx(true_flux, rel=1e-12)
    assert fluxerr == pytest.approx(expected_err, rel=1e-12)
    assert chi2 == pytest.approx(0.0, abs=1e-12)

    flux_no_chi2, err_no_chi2, chi2_omitted = evaluate_psf_photometry(plane, placement)
    assert flux_no_chi2 == flux
    assert err_no_chi2 == fluxerr
    assert type(chi2_omitted) is float and math.isnan(chi2_omitted)

    scaled_plane = _make_plane(2.5 * data, var, pixel_scale=pixel_scale, rotation=rotation)
    s_flux, s_err, s_chi2 = evaluate_psf_photometry(scaled_plane, placement, compute_chi2=True)
    assert s_flux == pytest.approx(2.5 * true_flux, rel=1e-12)
    assert s_err == pytest.approx(expected_err, rel=1e-12)
    assert s_chi2 == pytest.approx(0.0, abs=1e-12)


def test_psf_photometry_fixed_centroid_mc_chi2_oracle() -> None:
    """Verify unbiased flux, error calibration, and reduced chi2 across 400 white-noise trials."""
    pixel_scale = 0.2
    psf = GaussianPSFModel(_make_seeing_obstable(seeing=0.8, pixel_scale=pixel_scale))
    h = psf_native_half_width(psf, 0)
    x_c, y_c = 22.3, 21.7
    ix, iy = math.floor(x_c + 0.5), math.floor(y_c + 0.5)
    offset = ((x_c - ix) * pixel_scale, (y_c - iy) * pixel_scale)
    true_stamp = render_native_psf_stamp(psf, 0, pixel_scale, half_width=h, center_offset=offset)

    ny, nx = 45, 45
    valid_bounds = (5, 40, 5, 40)
    true_flux = 500.0
    v_bg = 9.0
    sigma_bg = math.sqrt(v_bg)
    var = np.full((ny, nx), v_bg, dtype=np.float64)
    signal = np.zeros((ny, nx), dtype=np.float64)
    signal[iy - h : iy + h + 1, ix - h : ix + h + 1] = true_flux * true_stamp

    base_plane = _make_plane(signal, var, pixel_scale=pixel_scale, valid_bounds=valid_bounds)
    placement = prepare_psf_stamp(psf, 0, base_plane, x_c, y_c)
    assert placement.ndata == (2 * h + 1) ** 2

    n_trials = 400
    rng = np.random.default_rng(20261223)
    fluxes = np.empty(n_trials, dtype=np.float64)
    fluxerrs = np.empty(n_trials, dtype=np.float64)
    chi2s = np.empty(n_trials, dtype=np.float64)
    for k in range(n_trials):
        noisy = signal + rng.normal(0.0, sigma_bg, size=(ny, nx))
        plane = _make_plane(noisy, var, pixel_scale=pixel_scale, valid_bounds=valid_bounds)
        fluxes[k], fluxerrs[k], chi2s[k] = evaluate_psf_photometry(plane, placement, compute_chi2=True)

    expected_err = float(fluxerrs[0])
    assert np.allclose(fluxerrs, expected_err, rtol=1e-15, atol=0.0)
    assert abs(float(np.mean(fluxes)) - true_flux) < 4.0 * expected_err / math.sqrt(n_trials)
    assert abs(float(np.std(fluxes, ddof=1)) - expected_err) / expected_err < 0.12
    dof = placement.ndata - 1
    chi2_red_mean = float(np.mean(chi2s / dof))
    assert abs(chi2_red_mean - 1.0) < 4.0 * math.sqrt(2.0 / (n_trials * dof)) + 0.01


def test_psf_photometry_clipping_and_variance_policies() -> None:
    """Test valid-bounds clipping, off-plane skip, variance edge policies, and missing variance."""
    pixel_scale = 0.2
    psf = GaussianPSFModel(_make_seeing_obstable(seeing=0.8, pixel_scale=pixel_scale))
    h = psf_native_half_width(psf, 0)
    ny, nx = 50, 50
    valid_bounds = (10, 40, 10, 40)

    # Clipped source near valid_bounds corner ignores garbage outside valid_bounds.
    x_c, y_c = 12.3, 11.7
    ix, iy = math.floor(x_c + 0.5), math.floor(y_c + 0.5)
    offset = ((x_c - ix) * pixel_scale, (y_c - iy) * pixel_scale)
    full_stamp = render_native_psf_stamp(psf, 0, pixel_scale, half_width=h, center_offset=offset)
    true_flux = 321.0
    data = np.full((ny, nx), 1e9, dtype=np.float64)
    data[10:40, 10:40] = 0.0
    j0, j1 = max(iy - h, 10), min(iy + h + 1, 40)
    i0, i1 = max(ix - h, 10), min(ix + h + 1, 40)
    pj0, pj1 = j0 - (iy - h), j1 - (iy - h)
    pi0, pi1 = i0 - (ix - h), i1 - (ix - h)
    data[j0:j1, i0:i1] = true_flux * full_stamp[pj0:pj1, pi0:pi1]
    var = np.full((ny, nx), 4.0, dtype=np.float64)

    clipped_plane = _make_plane(data, var, pixel_scale=pixel_scale, valid_bounds=valid_bounds)
    clipped_placement = prepare_psf_stamp(psf, 0, clipped_plane, x_c, y_c)
    assert 0 < clipped_placement.ndata < (2 * h + 1) ** 2
    c_flux, c_err, c_chi2 = evaluate_psf_photometry(clipped_plane, clipped_placement, compute_chi2=True)
    p_clip = full_stamp[pj0:pj1, pi0:pi1]
    exp_clip_err = math.sqrt(float(np.sum(p_clip**2 * 4.0))) / float(np.sum(p_clip**2))
    assert c_flux == pytest.approx(true_flux, rel=1e-12)
    assert c_err == pytest.approx(exp_clip_err, rel=1e-12)
    assert c_chi2 == pytest.approx(0.0, abs=1e-12)

    # Off-plane and non-finite centroids return ndata=0 without invoking psf.render.
    with patch.object(psf, "render", wraps=psf.render) as render_spy:
        for bad_x, bad_y, hw in (
            (-100.0, 25.0, None),
            (25.0, 200.0, h),
            (np.nan, 25.0, None),
            (25.0, np.inf, None),
        ):
            empty = prepare_psf_stamp(psf, 0, clipped_plane, bad_x, bad_y, half_width=hw)
            assert empty.ndata == 0
            out = evaluate_psf_photometry(clipped_plane, empty, compute_chi2=True)
            assert all(type(v) is float and math.isnan(v) for v in out)
        assert render_spy.call_count == 0

    # Zero variance everywhere (PerfectTemplates policy): finite flux, fluxerr == 0.0, chi2 is NaN.
    zero_var_plane = _make_plane(data, np.zeros_like(var), pixel_scale=pixel_scale, valid_bounds=valid_bounds)
    z_flux, z_err, z_chi2 = evaluate_psf_photometry(zero_var_plane, clipped_placement, compute_chi2=True)
    assert z_flux == pytest.approx(true_flux, rel=1e-12)
    assert z_err == 0.0
    assert math.isnan(z_chi2)

    # Partial zero variance: finite flux and fluxerr > 0, chi2 is NaN.
    partial_var = var.copy()
    partial_var[j0, i0] = 0.0
    partial_plane = _make_plane(data, partial_var, pixel_scale=pixel_scale, valid_bounds=valid_bounds)
    p_flux, p_err, p_chi2 = evaluate_psf_photometry(partial_plane, clipped_placement, compute_chi2=True)
    exp_p_err = math.sqrt(float(np.sum(p_clip**2 * partial_var[j0:j1, i0:i1]))) / float(np.sum(p_clip**2))
    assert p_flux == pytest.approx(true_flux, rel=1e-12)
    assert p_err == pytest.approx(exp_p_err, rel=1e-12) and p_err > 0.0
    assert math.isnan(p_chi2)

    # Negative variance or non-finite data/variance returns (NaN, NaN, NaN) while ndata stays populated.
    neg_var = var.copy()
    neg_var[j0, i0] = -1.0
    nan_data = data.copy()
    nan_data[j0, i0] = np.nan
    inf_data = data.copy()
    inf_data[j0, i0] = np.inf
    nan_var = var.copy()
    nan_var[j0, i0] = np.nan
    inf_var = var.copy()
    inf_var[j0, i0] = np.inf
    for bad_plane in (
        _make_plane(data, neg_var, pixel_scale=pixel_scale, valid_bounds=valid_bounds),
        _make_plane(nan_data, var, pixel_scale=pixel_scale, valid_bounds=valid_bounds),
        _make_plane(inf_data, var, pixel_scale=pixel_scale, valid_bounds=valid_bounds),
        _make_plane(data, nan_var, pixel_scale=pixel_scale, valid_bounds=valid_bounds),
        _make_plane(data, inf_var, pixel_scale=pixel_scale, valid_bounds=valid_bounds),
    ):
        out = evaluate_psf_photometry(bad_plane, clipped_placement, compute_chi2=True)
        assert all(type(v) is float and math.isnan(v) for v in out)

    # Missing variance always raises ValueError (even for empty placement).
    no_var_plane = _make_plane(data, None, pixel_scale=pixel_scale, valid_bounds=valid_bounds)
    empty_placement = prepare_psf_stamp(psf, 0, clipped_plane, -100.0, 25.0)
    with pytest.raises(ValueError, match="variance"):
        evaluate_psf_photometry(no_var_plane, clipped_placement)
    with pytest.raises(ValueError, match="variance"):
        evaluate_psf_photometry(no_var_plane, empty_placement)


def test_naive_circular_aperture_flux_exact_and_truncation() -> None:
    """Match brute-force unweighted circular sum and enforce exact valid-bounds truncation."""
    ny, nx = 50, 52
    valid_bounds = (5, 45, 7, 47)
    j_lo, j_hi, i_lo, i_hi = valid_bounds
    rng = np.random.default_rng(7)
    data = np.full((ny, nx), 1e9, dtype=np.float64)
    var = np.full((ny, nx), -99.0, dtype=np.float64)
    data[j_lo:j_hi, i_lo:i_hi] = rng.normal(10.0, 3.0, size=(j_hi - j_lo, i_hi - i_lo))
    var[j_lo:j_hi, i_lo:i_hi] = rng.uniform(1.0, 16.0, size=(j_hi - j_lo, i_hi - i_lo))
    plane = _make_plane(data, var, valid_bounds=valid_bounds)
    radius = 12.0

    def _brute_force(xc: float, yc: float) -> tuple[float, float]:
        f_sum = 0.0
        v_sum = 0.0
        for j in range(j_lo, j_hi):
            for i in range(i_lo, i_hi):
                if (i - xc) ** 2 + (j - yc) ** 2 <= radius * radius:
                    f_sum += float(data[j, i])
                    v_sum += float(var[j, i])
        return f_sum, math.sqrt(v_sum)

    for xc, yc in (
        (25.0, 25.0),
        (25.3, 24.7),
        (i_lo + 11.5, 25.0),
        (i_hi - 12.5, 25.0),
        (25.0, j_lo + 11.5),
        (25.0, j_hi - 12.5),
    ):
        exp_f, exp_err = _brute_force(xc, yc)
        got_f, got_err = naive_circular_aperture_flux(plane, xc, yc, radius)
        assert type(got_f) is float and type(got_err) is float
        assert got_f == pytest.approx(exp_f, rel=1e-13)
        assert got_err == pytest.approx(exp_err, rel=1e-13)

    for bad_xc, bad_yc, bad_r in (
        (i_lo + 11.49, 25.0, radius),
        (i_hi - 12.49, 25.0, radius),
        (25.0, j_lo + 11.49, radius),
        (25.0, j_hi - 12.49, radius),
        (np.nan, 25.0, radius),
        (25.0, np.inf, radius),
        (25.0, 25.0, np.nan),
        (25.0, 25.0, 0.0),
        (25.0, 25.0, -1e-16),
        (25.0, 25.0, -1.0),
        (25.5, 25.5, 0.1),
    ):
        got_f, got_err = naive_circular_aperture_flux(plane, bad_xc, bad_yc, bad_r)
        assert math.isnan(got_f) and math.isnan(got_err)

    # Negative variance outside the circle (corner of bbox) must not reject the aperture.
    corner_neg_var = var.copy()
    corner_neg_var[25 - 12, 25 - 12] = -5.0
    corner_plane = _make_plane(data, corner_neg_var, valid_bounds=valid_bounds)
    exp_f, exp_err = _brute_force(25.0, 25.0)
    got_f, got_err = naive_circular_aperture_flux(corner_plane, 25.0, 25.0, radius)
    assert got_f == pytest.approx(exp_f, rel=1e-13)
    assert got_err == pytest.approx(exp_err, rel=1e-13)

    # Negative variance or non-finite data/variance inside circle returns (NaN, NaN).
    neg_var = var.copy()
    neg_var[25, 25] = -1.0
    nan_data = data.copy()
    nan_data[25, 25] = np.nan
    inf_var = var.copy()
    inf_var[25, 25] = np.inf
    for bad_plane in (
        _make_plane(data, neg_var, valid_bounds=valid_bounds),
        _make_plane(nan_data, var, valid_bounds=valid_bounds),
        _make_plane(data, inf_var, valid_bounds=valid_bounds),
    ):
        got_f, got_err = naive_circular_aperture_flux(bad_plane, 25.0, 25.0, radius)
        assert math.isnan(got_f) and math.isnan(got_err)

    # Zero variance inside valid circle produces finite flux and zero error.
    zero_plane = _make_plane(data, np.zeros_like(var), valid_bounds=valid_bounds)
    zf, zerr = naive_circular_aperture_flux(zero_plane, 25.0, 25.0, radius)
    assert zf == pytest.approx(exp_f, rel=1e-13) and zerr == 0.0

    # Missing variance raises ValueError.
    no_var_plane = _make_plane(data, None, valid_bounds=valid_bounds)
    with pytest.raises(ValueError, match="variance"):
        naive_circular_aperture_flux(no_var_plane, 25.0, 25.0, radius)
