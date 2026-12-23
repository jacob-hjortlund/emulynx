"""Tests for deterministic stamp_id hashing and float32-scaled cutout codecs."""

from __future__ import annotations

import numpy as np
import pytest

from emulynx.images._stamp_format import (
    compute_stamp_id,
    decode_flux_plane,
    decode_var_plane,
    encode_flux_plane,
    encode_var_plane,
)


def test_compute_stamp_id_determinism_domain_separation_and_canonical_sky() -> None:
    """Verify 63-bit determinism, uniqueness, domain separation, and canonical sky wrapping."""
    sids = [compute_stamp_id(is_detection=True, obs_idx=3, peak_px=(i, 2 * i)) for i in range(200)]
    assert all(isinstance(sid, int) and 0 <= sid <= (1 << 63) - 1 for sid in sids)
    assert len(set(sids)) == 200
    assert any(sid > (1 << 53) for sid in sids)

    det_peak = compute_stamp_id(is_detection=True, obs_idx=7, peak_px=(12, 34))
    det_peak_dup = compute_stamp_id(is_detection=True, obs_idx=7, peak_px=(12, 34))
    det_peak_pref = compute_stamp_id(is_detection=True, obs_idx=7, peak_px=(12, 34), global_xy=(12.0, 34.0))
    det_xy = compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(12.0, 34.0))
    det_xy_dup = compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(12.0, 34.0))
    det_other_obs = compute_stamp_id(is_detection=True, obs_idx=8, peak_px=(12, 34))
    forced = compute_stamp_id(is_detection=False, obs_idx=7, sky_deg=(12.0, 34.0))
    forced_same_xy_det = compute_stamp_id(
        is_detection=True, obs_idx=7, peak_px=(12, 34), sky_deg=(12.0, 34.0)
    )

    assert det_peak == det_peak_dup == det_peak_pref == forced_same_xy_det
    assert det_xy == det_xy_dup
    assert len({det_peak, det_xy, det_other_obs, forced}) == 4

    # Canonical sky equivalence: 360 == 0 == -0 and poles ignore RA.
    eq_ra0 = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(0.0, -0.0))
    eq_ra_neg0 = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(-0.0, 0.0))
    eq_ra360 = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(360.0, 0.0))
    assert eq_ra0 == eq_ra_neg0 == eq_ra360

    north_a = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(45.0, 90.0))
    north_b = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(180.0, 90.0))
    south_a = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(10.0, -90.0))
    south_b = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(250.0, -90.0))
    assert north_a == north_b
    assert south_a == south_b
    assert north_a != south_a

    with pytest.raises(ValueError, match="peak_px or global_xy"):
        compute_stamp_id(is_detection=True, obs_idx=0)
    with pytest.raises(ValueError, match="sky_deg"):
        compute_stamp_id(is_detection=False, obs_idx=0)


@pytest.mark.parametrize(
    ("bg_var", "peak"),
    [
        (100.0, 20.0),  # sky-dominated faint source
        (100.0, 1e7),  # bright-source dynamic-range dominated
        (25.0, -5e5),  # negative peak
        (0.0, 1234.5),  # zero-noise (PerfectTemplates)
    ],
)
def test_flux_codec_int16_bounds_regimes(bg_var: float, peak: float) -> None:
    """Verify int16 flux codec error bound across sky, bright, negative, and zero-noise planes."""
    rng = np.random.default_rng(1416)
    size = 15
    noise_sigma = np.sqrt(bg_var) if bg_var > 0.0 else 1.0
    plane = rng.normal(0.0, noise_sigma, size=(size, size)).astype(np.float64)
    plane[size // 2, size // 2] = peak

    raw, scale = encode_flux_plane(plane, bg_variance=bg_var, quantization_divisor=16.0)
    assert isinstance(scale, np.float32)
    assert len(raw) == size * size * 2

    decoded = decode_flux_plane(raw, size, float(scale), "int16")
    assert decoded.shape == (size, size)
    assert decoded.dtype == np.float32
    assert decoded.flags.writeable
    max_abs = float(np.max(np.abs(plane)))
    max_err = float(np.max(np.abs(decoded.astype(np.float64) - plane)))
    assert max_err <= 0.5 * float(scale) + 1e-6 * max_abs

    decoded[0, 0] += np.float32(100.0)
    assert float(decode_flux_plane(raw, size, float(scale), "int16")[0, 0]) != float(decoded[0, 0])


def test_flux_codec_int16_zero_float32_lossless_and_edge_scales() -> None:
    """Verify zero plane, float32 round-down scale ceiling, subnormal floor, and lossless float32."""
    size = 7
    zeros = np.zeros((size, size), dtype=np.float64)
    raw_z, scale_z = encode_flux_plane(zeros, bg_variance=0.0, quantization_divisor=16.0)
    assert scale_z == np.float32(0.0)
    assert np.array_equal(decode_flux_plane(raw_z, size, float(scale_z), "int16"), np.zeros((size, size)))

    # Review Focus #4: max_abs / 32767.0 rounds down to 1.0 in float32.
    round_down_peak = 32767.0 * (1.0 + 3e-8)
    assert np.float32(round_down_peak / 32767.0) == np.float32(1.0)
    round_down = np.zeros((size, size), dtype=np.float64)
    round_down[3, 3] = round_down_peak
    round_down[3, 2] = -round_down_peak
    raw_rd, scale_rd = encode_flux_plane(round_down, bg_variance=0.0, quantization_divisor=16.0)
    assert scale_rd > np.float32(1.0)
    assert round_down_peak / float(scale_rd) <= 32767.0
    dec_rd = decode_flux_plane(raw_rd, size, float(scale_rd), "int16")
    assert float(np.max(np.abs(dec_rd.astype(np.float64) - round_down))) <= (
        0.5 * float(scale_rd) + 1e-6 * round_down_peak
    )

    # Review Focus #4: raw scale underflows float32 to 0.0 without nextafter floor.
    subnormal_peak = 1e-42
    assert np.float32(subnormal_peak / 32767.0) == np.float32(0.0)
    subnormal = np.zeros((size, size), dtype=np.float64)
    subnormal[1, 1] = subnormal_peak
    raw_sub, scale_sub = encode_flux_plane(subnormal, bg_variance=0.0, quantization_divisor=16.0)
    assert scale_sub > np.float32(0.0)
    dec_sub = decode_flux_plane(raw_sub, size, float(scale_sub), "int16")
    assert np.isfinite(dec_sub).all()
    assert float(np.max(np.abs(dec_sub.astype(np.float64) - subnormal))) <= (
        0.5 * float(scale_sub) + 1e-6 * subnormal_peak
    )

    # Lossless float32 path.
    plane = np.linspace(-1234.5, 9876.25, size * size, dtype=np.float64).reshape(size, size)
    raw_f32, scale_f32 = encode_flux_plane(plane, bg_variance=10.0, quantization_divisor=None)
    assert scale_f32 == np.float32(1.0)
    assert len(raw_f32) == size * size * 4
    dec_f32 = decode_flux_plane(raw_f32, size, float(scale_f32), "float32")
    assert dec_f32.dtype == np.float32
    assert dec_f32.flags.writeable
    assert np.array_equal(dec_f32, plane.astype(np.float32))
    dec_f32[0, 0] += np.float32(1.0)
    assert float(decode_flux_plane(raw_f32, size, float(scale_f32), "float32")[0, 0]) != float(dec_f32[0, 0])

    with pytest.raises(ValueError, match="flux_dtype"):
        decode_flux_plane(raw_f32, size, 1.0, "int8")


@pytest.mark.parametrize(
    ("bg_var", "spike_factor"),
    [
        (1e-4, 10.0),
        (1.0, 1e5),  # bright Poisson spike 1e5 * bg_var
        (1e4, 100.0),
        (1e8, 5.0),
    ],
)
def test_variance_codec_float16_bounds_regimes(bg_var: float, spike_factor: float) -> None:
    """Verify float16 variance codec relative accuracy < 0.2% across [1e-4, 1e8] and spikes."""
    size = 11
    var_plane = np.full((size, size), bg_var, dtype=np.float64)
    var_plane[0, 0] = 1.5 * bg_var
    var_plane[size // 2, size // 2] = spike_factor * bg_var

    raw, scale = encode_var_plane(var_plane, bg_variance=bg_var, compact_variance=True)
    assert isinstance(scale, np.float32)
    assert len(raw) == size * size * 2

    decoded = decode_var_plane(raw, size, float(scale), "float16")
    assert decoded.shape == (size, size)
    assert decoded.dtype == np.float32
    assert decoded.flags.writeable
    assert np.isfinite(decoded).all()
    rel_err = np.abs(decoded.astype(np.float64) - var_plane) / var_plane
    assert float(np.max(rel_err)) < 0.002

    decoded[0, 0] += np.float32(10.0)
    assert float(decode_var_plane(raw, size, float(scale), "float16")[0, 0]) != float(decoded[0, 0])


def test_variance_codec_zero_float32_and_edge_scales() -> None:
    """Verify zero variance, float32 round-down scale ceiling, subnormal floor, and float32 mode."""
    size = 7
    zeros = np.zeros((size, size), dtype=np.float64)
    raw_z, scale_z = encode_var_plane(zeros, bg_variance=0.0, compact_variance=True)
    assert scale_z == np.float32(0.0)
    assert np.array_equal(decode_var_plane(raw_z, size, float(scale_z), "float16"), np.zeros((size, size)))

    # Review Focus #4: max_var / 65000.0 rounds down to 1.0 in float32.
    round_down_var = 65000.0 * (1.0 + 3e-8)
    assert np.float32(round_down_var / 65000.0) == np.float32(1.0)
    rd_plane = np.full((size, size), 100.0, dtype=np.float64)
    rd_plane[2, 2] = round_down_var
    raw_rd, scale_rd = encode_var_plane(rd_plane, bg_variance=0.0, compact_variance=True)
    assert scale_rd > np.float32(1.0)
    assert round_down_var / float(scale_rd) <= 65000.0
    dec_rd = decode_var_plane(raw_rd, size, float(scale_rd), "float16")
    assert np.isfinite(dec_rd).all()
    assert float(np.max(np.abs(dec_rd.astype(np.float64) - rd_plane) / rd_plane)) < 0.002

    # Review Focus #4: raw variance scale underflows float32 to 0.0 without nextafter floor.
    subnormal_var = 1e-42
    assert np.float32(subnormal_var / 65000.0) == np.float32(0.0)
    sub_plane = np.full((size, size), subnormal_var, dtype=np.float64)
    raw_sub, scale_sub = encode_var_plane(sub_plane, bg_variance=0.0, compact_variance=True)
    assert scale_sub > np.float32(0.0)
    dec_sub = decode_var_plane(raw_sub, size, float(scale_sub), "float16")
    assert np.isfinite(dec_sub).all()
    assert float(np.max(np.abs(dec_sub.astype(np.float64) - sub_plane) / sub_plane)) < 0.002

    # Full float32 variance path.
    var_f32 = np.linspace(0.5, 500.25, size * size, dtype=np.float64).reshape(size, size)
    raw_f32, scale_f32 = encode_var_plane(var_f32, bg_variance=1.0, compact_variance=False)
    assert scale_f32 == np.float32(1.0)
    assert len(raw_f32) == size * size * 4
    dec_f32 = decode_var_plane(raw_f32, size, float(scale_f32), "float32")
    assert dec_f32.dtype == np.float32
    assert dec_f32.flags.writeable
    assert np.array_equal(dec_f32, var_f32.astype(np.float32))
    dec_f32[0, 0] += np.float32(1.0)
    assert float(decode_var_plane(raw_f32, size, float(scale_f32), "float32")[0, 0]) != float(dec_f32[0, 0])

    with pytest.raises(ValueError, match="var_dtype"):
        decode_var_plane(raw_f32, size, 1.0, "uint16")
