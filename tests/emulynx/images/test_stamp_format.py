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
    StampCutout,
    compute_stamp_id,
    decode_flux_plane,
    decode_var_plane,
    encode_flux_plane,
    encode_var_plane,
    read_region_stamps,
    write_region_stamps_and_psfs,
)


def test_compute_stamp_id_determinism_domain_separation_and_canonical_sky() -> None:
    """Verify 63-bit determinism, uniqueness, mode-tag isolation, signs, and canonical sky."""
    sids = [compute_stamp_id(is_detection=True, obs_idx=3, peak_px=(i, 2 * i)) for i in range(200)]
    assert all(isinstance(sid, int) and 0 <= sid <= (1 << 63) - 1 for sid in sids)
    assert len(set(sids)) == 200 and any(sid > (1 << 53) for sid in sids)

    # Identical (0, 0) coordinates across all three modes must yield distinct IDs.
    zero_ids = {
        compute_stamp_id(is_detection=True, obs_idx=7, peak_px=(0, 0)),
        compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(0.0, 0.0)),
        compute_stamp_id(is_detection=False, obs_idx=7, sky_deg=(0.0, 0.0)),
    }
    assert len(zero_ids) == 3

    det_peak = compute_stamp_id(is_detection=True, obs_idx=7, peak_px=(-3, -7))
    assert det_peak == compute_stamp_id(
        is_detection=True, obs_idx=7, peak_px=(-3, -7), global_xy=(-3.0, -7.0), sky_deg=(12.0, 34.0)
    )
    assert det_peak != compute_stamp_id(is_detection=True, obs_idx=8, peak_px=(-3, -7))

    # Negative global_xy and 1e-6 px rounding boundary.
    assert compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(-1.25, -4.5)) != compute_stamp_id(
        is_detection=True, obs_idx=7, global_xy=(1.25, 4.5)
    )
    base_xy = compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(1.0, 2.0))
    assert base_xy == compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(1.0 + 4e-7, 2.0 - 4e-7))
    assert base_xy != compute_stamp_id(is_detection=True, obs_idx=7, global_xy=(1.0 + 1e-6, 2.0))

    # Canonical sky equivalence: 360 == 0 == -0 and poles ignore RA.
    eq_ra0 = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(0.0, -0.0))
    assert eq_ra0 == compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(-0.0, 0.0))
    assert eq_ra0 == compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(360.0, 0.0))
    north_a = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(45.0, 90.0))
    south_a = compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(10.0, -90.0))
    assert north_a == compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(180.0, 90.0))
    assert south_a == compute_stamp_id(is_detection=False, obs_idx=5, sky_deg=(250.0, -90.0))
    assert north_a != south_a

    with pytest.raises(ValueError, match="peak_px or global_xy"):
        compute_stamp_id(is_detection=True, obs_idx=0)
    with pytest.raises(ValueError, match="sky_deg"):
        compute_stamp_id(is_detection=False, obs_idx=0)


@pytest.mark.parametrize(
    ("bg_var", "peak"),
    [(100.0, 20.0), (100.0, 1e7), (25.0, -5e5), (0.0, 1234.5)],
)
def test_flux_codec_int16_bounds_regimes(bg_var: float, peak: float) -> None:
    """Verify int16 flux codec error bound across sky, bright, negative, and zero-noise planes."""
    size = 15
    plane = np.random.default_rng(1416).normal(0.0, np.sqrt(bg_var) if bg_var > 0 else 1.0, (size, size))
    plane[size // 2, size // 2] = peak
    raw, scale = encode_flux_plane(plane, bg_variance=bg_var, quantization_divisor=16.0)
    assert isinstance(scale, np.float32) and len(raw) == size * size * 2
    decoded = decode_flux_plane(raw, size, float(scale), "int16")
    assert decoded.shape == (size, size) and decoded.dtype == np.float32 and decoded.flags.writeable
    max_abs = float(np.max(np.abs(plane)))
    assert float(np.max(np.abs(decoded.astype(np.float64) - plane))) <= 0.5 * float(scale) + 1e-6 * max_abs
    decoded[0, 0] += np.float32(100.0)


@pytest.mark.parametrize(
    ("bg_var", "spike_factor"),
    [(1e-4, 10.0), (1.0, 1e5), (1e4, 100.0), (1e8, 5.0)],
)
def test_variance_codec_float16_bounds_regimes(bg_var: float, spike_factor: float) -> None:
    """Verify float16 variance codec relative accuracy < 0.2% across [1e-4, 1e8] and spikes."""
    size = 11
    var_plane = np.full((size, size), bg_var, dtype=np.float64)
    var_plane[0, 0], var_plane[size // 2, size // 2] = 1.5 * bg_var, spike_factor * bg_var
    raw, scale = encode_var_plane(var_plane, bg_variance=bg_var, compact_variance=True)
    assert isinstance(scale, np.float32) and len(raw) == size * size * 2
    decoded = decode_var_plane(raw, size, float(scale), "float16")
    assert decoded.shape == (size, size) and decoded.dtype == np.float32 and decoded.flags.writeable
    assert np.isfinite(decoded).all()
    assert float(np.max(np.abs(decoded.astype(np.float64) - var_plane) / var_plane)) < 0.002
    decoded[0, 0] += np.float32(10.0)


def test_codecs_zero_lossless_and_edge_scales() -> None:
    """Verify zero planes, float32 round-down ceiling, subnormal floor, lossless mode, bad dtype."""
    size = 7
    zeros = np.zeros((size, size), dtype=np.float64)
    rz_f, sz_f = encode_flux_plane(zeros, bg_variance=0.0, quantization_divisor=16.0)
    rz_v, sz_v = encode_var_plane(zeros, bg_variance=0.0, compact_variance=True)
    assert sz_f == np.float32(0.0) and np.array_equal(decode_flux_plane(rz_f, size, 0.0, "int16"), zeros)
    assert sz_v == np.float32(0.0) and np.array_equal(decode_var_plane(rz_v, size, 0.0, "float16"), zeros)

    # Round-down ceiling in float32 (max_val / limit rounds down to 1.0).
    rd_flux = np.zeros((size, size), dtype=np.float64)
    rd_flux[3, 3], rd_flux[3, 2] = 32767.0 * (1.0 + 3e-8), -32767.0 * (1.0 + 3e-8)
    raw_rf, scale_rf = encode_flux_plane(rd_flux, bg_variance=0.0, quantization_divisor=16.0)
    assert scale_rf > np.float32(1.0) and float(rd_flux[3, 3]) / float(scale_rf) <= 32767.0
    dec_rf = decode_flux_plane(raw_rf, size, float(scale_rf), "int16")
    assert float(np.max(np.abs(dec_rf.astype(np.float64) - rd_flux))) <= (
        0.5 * float(scale_rf) + 1e-6 * float(rd_flux[3, 3])
    )
    rd_var = np.full((size, size), 100.0, dtype=np.float64)
    rd_var[2, 2] = 65000.0 * (1.0 + 3e-8)
    raw_rv, scale_rv = encode_var_plane(rd_var, bg_variance=0.0, compact_variance=True)
    assert scale_rv > np.float32(1.0) and float(rd_var[2, 2]) / float(scale_rv) <= 65000.0
    dec_rv = decode_var_plane(raw_rv, size, float(scale_rv), "float16")
    assert np.isfinite(dec_rv).all()
    assert float(np.max(np.abs(dec_rv.astype(np.float64) - rd_var) / rd_var)) < 0.002

    # Subnormal floor prevents underflow to 0.0 scale.
    sub_f = np.zeros((size, size), dtype=np.float64)
    sub_f[1, 1] = 1e-42
    rs_f, ss_f = encode_flux_plane(sub_f, bg_variance=0.0, quantization_divisor=16.0)
    assert ss_f > np.float32(0.0) and np.isfinite(decode_flux_plane(rs_f, size, float(ss_f), "int16")).all()
    sub_v = np.full((size, size), 1e-42, dtype=np.float64)
    rs_v, ss_v = encode_var_plane(sub_v, bg_variance=0.0, compact_variance=True)
    dec_sv = decode_var_plane(rs_v, size, float(ss_v), "float16")
    assert ss_v > np.float32(0.0) and np.isfinite(dec_sv).all()
    assert float(np.max(np.abs(dec_sv.astype(np.float64) - sub_v) / sub_v)) < 0.002

    # Lossless float32 paths and unknown dtype errors.
    plane = np.linspace(0.5, 500.25, size * size, dtype=np.float64).reshape(size, size)
    rf32, sf32 = encode_flux_plane(plane, bg_variance=10.0, quantization_divisor=None)
    rv32, sv32 = encode_var_plane(plane, bg_variance=1.0, compact_variance=False)
    df32 = decode_flux_plane(rf32, size, float(sf32), "float32")
    dv32 = decode_var_plane(rv32, size, float(sv32), "float32")
    assert sf32 == sv32 == np.float32(1.0) and len(rf32) == len(rv32) == size * size * 4
    assert df32.flags.writeable and dv32.flags.writeable
    assert np.array_equal(df32, plane.astype(np.float32)) and np.array_equal(dv32, plane.astype(np.float32))
    df32[0, 0] += np.float32(1.0)
    dv32[0, 0] += np.float32(1.0)
    with pytest.raises(ValueError, match="flux_dtype"):
        decode_flux_plane(rf32, size, 1.0, "int8")
    with pytest.raises(ValueError, match="var_dtype"):
        decode_var_plane(rv32, size, 1.0, "uint16")


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf, 1e308])
def test_codecs_reject_non_finite_and_float32_overflow(bad_val: float) -> None:
    """Verify quantized flux and compact variance reject NaN, +/-inf, and float32 scale overflow."""
    plane = np.full((3, 3), 2.5, dtype=np.float64)
    plane[1, 1] = bad_val
    with pytest.raises(ValueError, match="finite|overflows float32"):
        encode_flux_plane(plane, bg_variance=1.0, quantization_divisor=16.0)
    with pytest.raises(ValueError, match="finite|overflows float32"):
        encode_var_plane(plane, bg_variance=1.0, compact_variance=True)


def _make_sample_payload(
    idx: int,
    *,
    cutout_size: int,
    psf_a: np.ndarray,
    psf_b: np.ndarray,
    quantization_divisor: float | None = 16.0,
    compact_variance: bool = True,
) -> CompactStampPayload:
    """Build a deterministic CompactStampPayload with mixed sizes, modes, and 2 PSFs."""
    sci = np.random.default_rng(1417 + idx).normal(0.0, 10.0, (cutout_size, cutout_size))
    sci[cutout_size // 2, cutout_size // 2] = 500.0 + idx
    sci_var = np.full((cutout_size, cutout_size), 100.0 + idx, dtype=np.float64)
    tmpl_var = np.full((cutout_size, cutout_size), 25.0 + idx * 0.5, dtype=np.float64)
    enc_f = [
        encode_flux_plane(arr, bg_variance=bg, quantization_divisor=quantization_divisor)
        for arr, bg in ((sci, 100.0), (sci * 0.4, 25.0), (sci * 0.6, 125.0))
    ]
    enc_v = [
        encode_var_plane(arr, bg_variance=bg, compact_variance=compact_variance)
        for arr, bg in ((sci_var, 100.0), (tmpl_var, 25.0), (sci_var + tmpl_var, 125.0))
    ]
    is_det, obs_idx = bool(idx % 2 == 0), 50 - (idx // 6)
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
        science_flux=enc_f[0][0],
        science_flux_scale=enc_f[0][1],
        science_var=enc_v[0][0],
        science_var_scale=enc_v[0][1],
        template_flux=enc_f[1][0],
        template_flux_scale=enc_f[1][1],
        template_var=enc_v[1][0],
        template_var_scale=enc_v[1][1],
        diff_flux=enc_f[2][0],
        diff_flux_scale=enc_f[2][1],
        diff_var=enc_v[2][0],
        diff_var_scale=enc_v[2][1],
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


def test_write_and_read_region_stamps_chunked_and_psf_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 256-row chunking, Zstd PSF dedup, schema, sort order, subset/multi-object reads."""
    assert STAMPS_ROW_GROUP_SIZE == 256
    oid_a, oid_b, oid_c = (1 << 55) + 11, 42, (1 << 54) + 7
    oids, sizes = [oid_a, oid_b, oid_c], [30, 51, 102]
    psf_a = np.linspace(0.01, 0.25, 9, dtype=np.float32).reshape(3, 3)
    psf_b = np.linspace(0.02, 0.50, 25, dtype=np.float32).reshape(5, 5)
    records = [
        (oids[i % 3], _make_sample_payload(i, cutout_size=sizes[(i // 3) % 3], psf_a=psf_a, psf_b=psf_b))
        for i in range(300)
    ]

    empty_dir = tmp_path / "empty"
    write_region_stamps_and_psfs(
        [], stage_dir=empty_dir, region=(2, 7), flux_dtype="int16", var_dtype="float16"
    )
    assert not empty_dir.exists()
    write_region_stamps_and_psfs(
        records, stage_dir=tmp_path, region=(2, 7), flux_dtype="int16", var_dtype="float16"
    )
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == [
        "region_2_7_psfs.parquet",
        "region_2_7_stamps.parquet",
    ]
    assert not [p for p in tmp_path.iterdir() if p.is_dir()]

    psfs_pf = pq.ParquetFile(tmp_path / "region_2_7_psfs.parquet")
    assert psfs_pf.metadata.num_rows == 2 and psfs_pf.metadata.row_group(0).column(0).compression == "ZSTD"
    assert psfs_pf.read().column("psf_id").to_pylist() == [0, 1]
    assert psfs_pf.schema_arrow.field("psf_data").type == pa.list_(pa.float32())

    stamps_pf = pq.ParquetFile(tmp_path / "region_2_7_stamps.parquet")
    assert [stamps_pf.metadata.row_group(i).num_rows for i in range(stamps_pf.metadata.num_row_groups)] == [
        256,
        44,
    ]
    assert stamps_pf.metadata.row_group(0).column(0).compression == "ZSTD"
    assert [(f.name, f.type) for f in stamps_pf.schema_arrow] == [
        ("object_id", pa.int64()),
        ("stamp_id", pa.int64()),
        ("obs_idx", pa.int64()),
        ("is_detection", pa.bool_()),
        ("cutout_size", pa.int16()),
        ("science_flux", pa.binary()),
        ("science_flux_scale", pa.float32()),
        ("science_var", pa.binary()),
        ("science_var_scale", pa.float32()),
        ("template_flux", pa.binary()),
        ("template_flux_scale", pa.float32()),
        ("template_var", pa.binary()),
        ("template_var_scale", pa.float32()),
        ("diff_flux", pa.binary()),
        ("diff_flux_scale", pa.float32()),
        ("diff_var", pa.binary()),
        ("diff_var_scale", pa.float32()),
        ("science_psf_id", pa.int32()),
        ("template_psf_id", pa.int32()),
        ("ra", pa.float64()),
        ("dec", pa.float64()),
        ("crpix_x", pa.float64()),
        ("crpix_y", pa.float64()),
        ("cd1_1", pa.float64()),
        ("cd1_2", pa.float64()),
        ("cd2_1", pa.float64()),
        ("cd2_2", pa.float64()),
        ("rotpa", pa.float64()),
    ]
    meta = stamps_pf.schema_arrow.metadata
    assert meta[b"emulynx.flux_dtype"] == b"int16" and meta[b"emulynx.var_dtype"] == b"float16"
    assert meta[b"emulynx.endianness"] == b"little"

    stamps_tbl = stamps_pf.read(columns=["object_id", "obs_idx", "is_detection", "stamp_id"])
    keys = list(zip(*(stamps_tbl.column(c).to_pylist() for c in stamps_tbl.column_names), strict=True))
    assert keys == sorted(keys)

    oid_a_records = [(oid, p) for oid, p in records if oid == oid_a]
    oid_b_records = [(oid, p) for oid, p in records if oid == oid_b]
    selected = oid_a_records[:4]
    assert {p.cutout_size for _, p in selected} == {30, 51, 102}
    req = {(oid, p.stamp_id) for oid, p in selected}
    expected = {(oid, p.stamp_id): p for oid, p in selected}
    decoded = read_region_stamps(tmp_path, 2, 7, object_ids=[oid_a], requested_pairs=req)
    assert set(decoded.keys()) == req

    checks = (
        ("science", "science_flux", "science_flux_scale", decode_flux_plane, "int16"),
        ("science_var", "science_var", "science_var_scale", decode_var_plane, "float16"),
        ("template", "template_flux", "template_flux_scale", decode_flux_plane, "int16"),
        ("template_var", "template_var", "template_var_scale", decode_var_plane, "float16"),
        ("difference", "diff_flux", "diff_flux_scale", decode_flux_plane, "int16"),
        ("difference_var", "diff_var", "diff_var_scale", decode_var_plane, "float16"),
    )
    seen_psfs: dict[bytes, np.ndarray] = {}
    for key, rec in decoded.items():
        exp = expected[key]
        w = exp.cutout_size
        assert isinstance(rec, StampCutout) and (rec.object_id, rec.stamp_id) == key
        assert rec.obs_idx == exp.obs_idx and rec.is_detection is exp.is_detection and rec.cutout_size == w
        for ra, eb, es, fn, dt in checks:
            assert np.array_equal(getattr(rec, ra), fn(getattr(exp, eb), w, float(getattr(exp, es)), dt))
        assert (rec.ra, rec.dec, rec.crpix_x, rec.crpix_y, rec.rotpa) == (
            exp.ra,
            exp.dec,
            exp.crpix_x,
            exp.crpix_y,
            exp.rotpa,
        )
        assert rec.cd.dtype == np.float64 and not rec.cd.flags.writeable
        assert np.array_equal(rec.cd, np.array([[exp.cd11, exp.cd12], [exp.cd21, exp.cd22]]))
        for pb, ps, pa_arr in (
            (exp.science_psf_bytes, exp.science_psf_size, rec.science_psf),
            (exp.template_psf_bytes, exp.template_psf_size, rec.template_psf),
        ):
            assert pa_arr.dtype == np.float32 and not pa_arr.flags.writeable
            assert np.array_equal(pa_arr, np.frombuffer(pb, dtype="<f4").reshape(ps, -1))
            assert pa_arr is seen_psfs.setdefault(pb, pa_arr)

    multi_pairs = {(oid, p.stamp_id) for oid, p in selected + oid_b_records[:2]}
    multi_oids = np.array([oid_a, oid_b], dtype=np.int64)
    assert set(read_region_stamps(tmp_path, 2, 7, object_ids=multi_oids, requested_pairs=multi_pairs)) == (
        multi_pairs
    )
    empty_oids = np.array([], dtype=np.int64)
    assert read_region_stamps(tmp_path, 2, 7, object_ids=empty_oids, requested_pairs=multi_pairs) == {}
    assert read_region_stamps(tmp_path, 2, 7, object_ids=[oid_a], requested_pairs=set()) == {}
    assert read_region_stamps(tmp_path, 2, 7, object_ids=[oid_a], requested_pairs={(oid_a, 999_999)}) == {}
    cross = {(oid_b, selected[0][1].stamp_id)}
    monkeypatch.setattr(
        stamp_format,
        "_load_psf_map",
        lambda _p: pytest.fail("_load_psf_map must not run on zero exact pair matches"),
    )
    assert read_region_stamps(tmp_path, 2, 7, object_ids=multi_oids, requested_pairs=cross) == {}


def test_region_stamps_float32_metadata_roundtrip(tmp_path: Path) -> None:
    """Verify float32/float32 metadata and lossless plane round-trip through Parquet."""
    psf = np.ones((3, 3), dtype=np.float32)
    records = [
        (
            i + 1,
            _make_sample_payload(
                i, cutout_size=15, psf_a=psf, psf_b=psf, quantization_divisor=None, compact_variance=False
            ),
        )
        for i in range(2)
    ]
    write_region_stamps_and_psfs(
        records, stage_dir=tmp_path, region=(0, 1), flux_dtype="float32", var_dtype="float32"
    )
    meta = pq.ParquetFile(tmp_path / "region_0_1_stamps.parquet").schema_arrow.metadata
    assert meta[b"emulynx.flux_dtype"] == b"float32" and meta[b"emulynx.var_dtype"] == b"float32"
    pairs = {(oid, p.stamp_id) for oid, p in records}
    decoded = read_region_stamps(tmp_path, 0, 1, object_ids=[1, 2], requested_pairs=pairs)
    assert set(decoded.keys()) == pairs
    for oid, exp in records:
        rec = decoded[(oid, exp.stamp_id)]
        assert rec != StampCutout(**{f: getattr(rec, f) for f in rec.__slots__})
        assert np.array_equal(rec.science, np.frombuffer(exp.science_flux, dtype="<f4").reshape(15, 15))
        assert np.array_equal(rec.difference_var, np.frombuffer(exp.diff_var, dtype="<f4").reshape(15, 15))


def test_decode_matched_stamps_handles_over_2gib_chunked_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify chunk-preserving decoding succeeds on a >2 GiB logical chunked binary table."""
    size, chunk_rows, n_chunks = 256, 64, 130  # 2.03125 GiB logical using one 16 MiB buffer.
    raw_plane = np.ones((size, size), dtype="<f4").tobytes()
    bin_chunk = pa.array([raw_plane] * chunk_rows, type=pa.binary())
    defaults: dict[pa.DataType, Any] = {
        pa.int16(): size,
        pa.int32(): 0,
        pa.int64(): 0,
        pa.bool_(): True,
        pa.float32(): np.float32(0.0),
        pa.float64(): 0.0,
    }
    cols: dict[str, pa.ChunkedArray] = {}
    for field in stamp_format._STAMPS_FIELDS:
        if field.type == pa.binary():
            cols[field.name] = pa.chunked_array([bin_chunk] * n_chunks, type=pa.binary())
        elif field.name == "object_id":
            cols[field.name] = pa.chunked_array(
                [pa.array([c] * chunk_rows, pa.int64()) for c in range(n_chunks)], pa.int64()
            )
        elif field.name == "stamp_id":
            cols[field.name] = pa.chunked_array(
                [pa.array(range(c * chunk_rows, (c + 1) * chunk_rows), pa.int64()) for c in range(n_chunks)],
                pa.int64(),
            )
        else:
            arr = pa.array([defaults[field.type]] * chunk_rows, type=field.type)
            cols[field.name] = pa.chunked_array([arr] * n_chunks, type=field.type)
    assert n_chunks * chunk_rows * len(raw_plane) > (1 << 31)
    meta = {
        b"emulynx.flux_dtype": b"float32",
        b"emulynx.var_dtype": b"float32",
        b"emulynx.endianness": b"little",
    }
    tbl = pa.table(cols, schema=pa.schema(stamp_format._STAMPS_FIELDS, metadata=meta))
    monkeypatch.setattr(pq, "read_table", lambda *_a, **_kw: tbl)
    monkeypatch.setattr(stamp_format, "_load_psf_map", lambda _p: {0: np.ones((1, 1), dtype=np.float32)})
    requested = {(0, 0), (n_chunks - 1, n_chunks * chunk_rows - 1)}
    decoded = read_region_stamps(tmp_path, 0, 0, object_ids=[0, n_chunks - 1], requested_pairs=requested)
    assert set(decoded.keys()) == requested
    assert float(decoded[(0, 0)].science[0, 0]) == 1.0
    assert float(decoded[(n_chunks - 1, n_chunks * chunk_rows - 1)].difference_var[0, 0]) == 1.0


def test_write_region_stamps_byte_cap_splitting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify binary batch byte cap splits row groups cleanly."""
    psf = np.ones((3, 3), dtype=np.float32)
    records = [(i, _make_sample_payload(i, cutout_size=15, psf_a=psf, psf_b=psf)) for i in range(5)]
    plane_bytes = len(records[0][1].science_flux)
    monkeypatch.setattr(stamp_format, "_MAX_BINARY_BATCH_BYTES", plane_bytes * 2)
    write_region_stamps_and_psfs(
        records, stage_dir=tmp_path, region=(1, 2), flux_dtype="int16", var_dtype="float16"
    )
    pf = pq.ParquetFile(tmp_path / "region_1_2_stamps.parquet")
    assert [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)] == [2, 2, 1]


@pytest.mark.parametrize("stamps_preexisting", [False, True])
def test_write_region_stamps_psf_rollback_is_retry_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stamps_preexisting: bool
) -> None:
    """Verify psfs.parquet is unlinked on failure only when stamps.parquet does not yet exist."""
    psf = np.ones((3, 3), dtype=np.float32)
    records = [(1, _make_sample_payload(0, cutout_size=30, psf_a=psf, psf_b=psf))]
    if stamps_preexisting:
        write_region_stamps_and_psfs(
            records, stage_dir=tmp_path, region=(2, 7), flux_dtype="int16", var_dtype="float16"
        )
    real_writer, call_count = stamp_format._write_parquet_batches_atomic, 0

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
    assert call_count == 2 and (tmp_path / "region_2_7_psfs.parquet").exists() is stamps_preexisting
    if not stamps_preexisting:
        assert list(tmp_path.iterdir()) == []
