"""Tests for deterministic stamp_id hashing, codecs, and chunked Parquet storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import emulynx.images._stamp_format as stamp_format
from emulynx.images._stamp_format import (
    STAMPS_ROW_GROUP_SIZE,
    CompactStampPayload,
    DecodedStampRecord,
    compute_stamp_id,
    decode_flux_plane,
    decode_var_plane,
    encode_flux_plane,
    encode_var_plane,
    read_region_stamps,
    write_region_stamps_and_psfs,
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


def _make_sample_payload(
    idx: int,
    *,
    cutout_size: int,
    psf_a: np.ndarray,
    psf_b: np.ndarray,
) -> CompactStampPayload:
    """Build a deterministic CompactStampPayload with mixed sizes, modes, and 2 PSFs."""
    rng = np.random.default_rng(1417 + idx)
    sci = rng.normal(0.0, 10.0, size=(cutout_size, cutout_size))
    sci[cutout_size // 2, cutout_size // 2] = 500.0 + idx
    tmpl = sci * 0.4
    diff = sci - tmpl
    sci_var = np.full((cutout_size, cutout_size), 100.0 + idx, dtype=np.float64)
    tmpl_var = np.full((cutout_size, cutout_size), 25.0 + idx * 0.5, dtype=np.float64)
    diff_var = sci_var + tmpl_var

    sf, sfs = encode_flux_plane(sci, bg_variance=100.0, quantization_divisor=16.0)
    sv, svs = encode_var_plane(sci_var, bg_variance=100.0, compact_variance=True)
    tf, tfs = encode_flux_plane(tmpl, bg_variance=25.0, quantization_divisor=16.0)
    tv, tvs = encode_var_plane(tmpl_var, bg_variance=25.0, compact_variance=True)
    df, dfs = encode_flux_plane(diff, bg_variance=125.0, quantization_divisor=16.0)
    dv, dvs = encode_var_plane(diff_var, bg_variance=125.0, compact_variance=True)

    is_det = bool(idx % 2 == 0)
    obs_idx = 50 - (idx // 6)  # intentionally unsorted to verify writer sorting
    sci_psf, tmpl_psf = (psf_a, psf_b) if is_det else (psf_b, psf_a)
    sid = compute_stamp_id(
        is_detection=is_det,
        obs_idx=obs_idx,
        peak_px=(idx, idx + 1) if is_det else None,
        sky_deg=(12.3 + idx * 1e-3, -45.6) if not is_det else None,
    )
    return CompactStampPayload(
        stamp_id=sid,
        obs_idx=obs_idx,
        is_detection=is_det,
        cutout_size=cutout_size,
        science_flux=sf,
        science_flux_scale=sfs,
        science_var=sv,
        science_var_scale=svs,
        template_flux=tf,
        template_flux_scale=tfs,
        template_var=tv,
        template_var_scale=tvs,
        diff_flux=df,
        diff_flux_scale=dfs,
        diff_var=dv,
        diff_var_scale=dvs,
        science_psf_size=int(sci_psf.shape[0]),
        science_psf_bytes=np.ascontiguousarray(sci_psf, dtype="<f4").tobytes(),
        template_psf_size=int(tmpl_psf.shape[0]),
        template_psf_bytes=np.ascontiguousarray(tmpl_psf, dtype="<f4").tobytes(),
        ra=150.0 + idx * 1e-4,
        dec=-2.5 + idx * 1e-4,
        crpix_x=cutout_size / 2.0 + 0.5,
        crpix_y=cutout_size / 2.0 + 0.25,
        cd11=-5.5e-5,
        cd12=1.0e-6,
        cd21=1.2e-6,
        cd22=5.5e-5,
        rotpa=37.5 + idx * 0.1,
    )


def test_write_and_read_region_stamps_chunked_and_psf_dedup(tmp_path: Path) -> None:
    """Verify 256-row chunking, Zstd PSF dedup, sort order, subset decode, and read-only PSFs."""
    assert STAMPS_ROW_GROUP_SIZE == 256
    oid_a, oid_b, oid_c = (1 << 55) + 11, 42, (1 << 54) + 7
    oids = [oid_a, oid_b, oid_c]
    sizes = [30, 51, 102]
    psf_a = np.linspace(0.01, 0.25, 9, dtype=np.float32).reshape(3, 3)
    psf_b = np.linspace(0.02, 0.50, 25, dtype=np.float32).reshape(5, 5)

    records: list[tuple[int, CompactStampPayload]] = [
        (oids[i % 3], _make_sample_payload(i, cutout_size=sizes[i % 3], psf_a=psf_a, psf_b=psf_b))
        for i in range(300)
    ]

    # Empty write creates no files.
    empty_dir = tmp_path / "empty"
    write_region_stamps_and_psfs(
        [], stage_dir=empty_dir, region=(2, 7), flux_dtype="int16", var_dtype="float16"
    )
    assert not empty_dir.exists()

    write_region_stamps_and_psfs(
        records, stage_dir=tmp_path, region=(2, 7), flux_dtype="int16", var_dtype="float16"
    )

    psfs_path = tmp_path / "region_2_7_psfs.parquet"
    stamps_path = tmp_path / "region_2_7_stamps.parquet"
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == [
        "region_2_7_psfs.parquet",
        "region_2_7_stamps.parquet",
    ]
    assert not [p for p in tmp_path.iterdir() if p.is_dir() and p.name != "empty"]

    psfs_pf = pq.ParquetFile(psfs_path)
    assert psfs_pf.metadata.num_rows == 2
    assert psfs_pf.metadata.row_group(0).column(0).compression == "ZSTD"
    psfs_tbl = psfs_pf.read()
    assert psfs_tbl.schema.field("psf_data").type == pa.list_(pa.float32())
    assert psfs_tbl.column("psf_id").to_pylist() == [0, 1]

    stamps_pf = pq.ParquetFile(stamps_path)
    assert stamps_pf.metadata.num_row_groups == 2
    assert stamps_pf.metadata.row_group(0).num_rows == 256
    assert stamps_pf.metadata.row_group(1).num_rows == 44
    assert stamps_pf.metadata.row_group(0).column(0).compression == "ZSTD"

    meta = stamps_pf.schema_arrow.metadata
    assert meta[b"emulynx.flux_dtype"] == b"int16"
    assert meta[b"emulynx.var_dtype"] == b"float16"
    assert meta[b"emulynx.endianness"] == b"little"

    # Verify sort order (object_id, obs_idx, is_detection, stamp_id).
    stamps_tbl = stamps_pf.read(columns=["object_id", "obs_idx", "is_detection", "stamp_id"])
    actual_keys = list(
        zip(
            stamps_tbl.column("object_id").to_pylist(),
            stamps_tbl.column("obs_idx").to_pylist(),
            stamps_tbl.column("is_detection").to_pylist(),
            stamps_tbl.column("stamp_id").to_pylist(),
            strict=True,
        )
    )
    assert actual_keys == sorted(actual_keys)

    # Read a strict subset of oid_a's stamps so unmatched rows for oid_a are skipped.
    oid_a_records = [(oid, p) for oid, p in records if oid == oid_a]
    selected = oid_a_records[:4]
    requested_pairs = {(oid, p.stamp_id) for oid, p in selected}
    expected_by_key = {(oid, p.stamp_id): p for oid, p in selected}

    decoded = read_region_stamps(tmp_path, 2, 7, object_ids=[oid_a], requested_pairs=requested_pairs)
    assert set(decoded.keys()) == requested_pairs

    seen_psfs_by_bytes: dict[bytes, np.ndarray] = {}
    for key, rec in decoded.items():
        assert isinstance(rec, DecodedStampRecord)
        exp = expected_by_key[key]
        w = exp.cutout_size
        assert (rec.object_id, rec.stamp_id) == key
        assert rec.obs_idx == exp.obs_idx
        assert rec.is_detection is exp.is_detection
        assert rec.cutout_size == w
        assert np.array_equal(
            rec.science, decode_flux_plane(exp.science_flux, w, float(exp.science_flux_scale), "int16")
        )
        assert np.array_equal(
            rec.science_var, decode_var_plane(exp.science_var, w, float(exp.science_var_scale), "float16")
        )
        assert np.array_equal(
            rec.template, decode_flux_plane(exp.template_flux, w, float(exp.template_flux_scale), "int16")
        )
        assert np.array_equal(
            rec.template_var, decode_var_plane(exp.template_var, w, float(exp.template_var_scale), "float16")
        )
        assert np.array_equal(
            rec.difference, decode_flux_plane(exp.diff_flux, w, float(exp.diff_flux_scale), "int16")
        )
        assert np.array_equal(
            rec.difference_var, decode_var_plane(exp.diff_var, w, float(exp.diff_var_scale), "float16")
        )
        assert rec.ra == exp.ra and rec.dec == exp.dec
        assert rec.crpix_x == exp.crpix_x and rec.crpix_y == exp.crpix_y
        assert rec.rotpa == exp.rotpa
        assert rec.cd.dtype == np.float64 and not rec.cd.flags.writeable
        assert np.array_equal(rec.cd, np.array([[exp.cd11, exp.cd12], [exp.cd21, exp.cd22]]))
        assert rec.science_psf.dtype == np.float32 and not rec.science_psf.flags.writeable
        assert rec.template_psf.dtype == np.float32 and not rec.template_psf.flags.writeable
        exp_sci_psf = np.frombuffer(exp.science_psf_bytes, dtype="<f4").reshape(exp.science_psf_size, -1)
        exp_tmpl_psf = np.frombuffer(exp.template_psf_bytes, dtype="<f4").reshape(exp.template_psf_size, -1)
        assert np.array_equal(rec.science_psf, exp_sci_psf)
        assert np.array_equal(rec.template_psf, exp_tmpl_psf)
        for pbytes, parr in (
            (exp.science_psf_bytes, rec.science_psf),
            (exp.template_psf_bytes, rec.template_psf),
        ):
            prev = seen_psfs_by_bytes.setdefault(pbytes, parr)
            assert parr is prev

    assert read_region_stamps(tmp_path, 2, 7, object_ids=[oid_a], requested_pairs=set()) == {}
    assert read_region_stamps(tmp_path, 2, 7, object_ids=[oid_a], requested_pairs={(oid_a, 999_999)}) == {}


def test_write_region_stamps_cleans_up_psfs_on_stamps_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify psfs.parquet is unlinked and no temp files remain if stamps.parquet fails."""
    psf = np.ones((3, 3), dtype=np.float32)
    records = [(1, _make_sample_payload(0, cutout_size=30, psf_a=psf, psf_b=psf))]

    real_writer = stamp_format._write_parquet_batches_atomic
    call_count = 0

    def _fail_second(*args: Any, **kwargs: Any) -> int:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("stamps write failure")
        return real_writer(*args, **kwargs)

    monkeypatch.setattr(stamp_format, "_write_parquet_batches_atomic", _fail_second)

    with pytest.raises(RuntimeError, match="stamps write failure"):
        write_region_stamps_and_psfs(
            records, stage_dir=tmp_path, region=(2, 7), flux_dtype="int16", var_dtype="float16"
        )

    assert call_count == 2
    assert list(tmp_path.iterdir()) == []
