"""Tests for core-deps ``emulynx.images.load_stamps``, ``StampCutout``, and Arrow flattening."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from nested_pandas import NestedDtype, NestedFrame, NestedSeries

from emulynx.images import StampCCDData, StampCutout, load_stamps
from emulynx.images._stamp_format import (
    CompactStampPayload,
    decode_flux_plane,
    decode_var_plane,
    encode_flux_plane,
    encode_var_plane,
    write_region_stamps_and_psfs,
)
from emulynx.schema import encode_object_id

_IMAGES_EXTRA_PACKAGES = ("astrophot", "torch", "caustics", "caskade", "cloudpickle")


def _make_payload(
    *,
    stamp_id: int,
    obs_idx: int,
    is_detection: bool,
    cutout_size: int,
    psf_sci: np.ndarray,
    psf_tmpl: np.ndarray,
    seed: int,
) -> CompactStampPayload:
    """Build a deterministic encoded ``CompactStampPayload`` for stamp loader tests."""
    rng = np.random.default_rng(seed)
    sci = rng.normal(0.0, 8.0, (cutout_size, cutout_size))
    sci[cutout_size // 2, cutout_size // 2] = 400.0 + seed
    tmpl = sci * 0.35
    diff = sci - tmpl
    sci_var = np.full((cutout_size, cutout_size), 64.0 + seed, dtype=np.float64)
    tmpl_var = np.full((cutout_size, cutout_size), 16.0 + 0.25 * seed, dtype=np.float64)
    diff_var = sci_var + tmpl_var
    sf, sfs = encode_flux_plane(sci, bg_variance=64.0, quantization_divisor=16.0)
    sv, svs = encode_var_plane(sci_var, bg_variance=64.0, compact_variance=True)
    tf, tfs = encode_flux_plane(tmpl, bg_variance=16.0, quantization_divisor=16.0)
    tv, tvs = encode_var_plane(tmpl_var, bg_variance=16.0, compact_variance=True)
    df, dfs = encode_flux_plane(diff, bg_variance=80.0, quantization_divisor=16.0)
    dv, dvs = encode_var_plane(diff_var, bg_variance=80.0, compact_variance=True)
    return CompactStampPayload(
        stamp_id=stamp_id,
        obs_idx=obs_idx,
        is_detection=is_detection,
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
        science_psf_size=int(psf_sci.shape[0]),
        science_psf_bytes=np.ascontiguousarray(psf_sci, dtype="<f4").tobytes(),
        template_psf_size=int(psf_tmpl.shape[0]),
        template_psf_bytes=np.ascontiguousarray(psf_tmpl, dtype="<f4").tobytes(),
        ra=145.0 + seed * 1e-3,
        dec=-12.5 + seed * 1e-3,
        crpix_x=0.5 * cutout_size + 0.5,
        crpix_y=0.5 * cutout_size + 0.25,
        cd11=-5.55e-5,
        cd12=1.1e-6,
        cd21=1.2e-6,
        cd22=5.55e-5,
        rotpa=22.5 + seed,
    )


def _make_nested_catalog(
    object_ids: list[int],
    stamp_id_lists: list[list[int | float | None] | None],
    *,
    index: pd.Index | None = None,
    sid_type: pa.DataType | None = None,
    oid_dtype: Any = np.int64,
) -> NestedFrame:
    """Build a ``NestedFrame`` with Arrow-backed ``lightcurve.stamp_id`` and custom index."""
    resolved_sid_type = pa.int64() if sid_type is None else sid_type
    offsets: list[int] = [0]
    flat_sids: list[Any] = []
    flat_obs: list[int] = []
    flat_flux: list[float] = []
    flat_band: list[str] = []
    null_mask: list[bool] = []
    for row in stamp_id_lists:
        if row is None:
            null_mask.append(True)
            offsets.append(offsets[-1])
        else:
            null_mask.append(False)
            flat_sids.extend(row)
            flat_obs.extend(range(len(row)))
            flat_flux.extend(100.0 + float(i) for i in range(len(row)))
            flat_band.extend(["r"] * len(row))
            offsets.append(offsets[-1] + len(row))
    off_arr = np.asarray(offsets, dtype=np.int64)
    struct_arr = pa.StructArray.from_arrays(
        [
            pa.LargeListArray.from_arrays(off_arr, pa.array(flat_sids, type=resolved_sid_type)),
            pa.LargeListArray.from_arrays(off_arr, pa.array(flat_obs, type=pa.int64())),
            pa.LargeListArray.from_arrays(off_arr, pa.array(flat_flux, type=pa.float64())),
            pa.LargeListArray.from_arrays(off_arr, pa.array(flat_band, type=pa.string())),
        ],
        names=["stamp_id", "obs_idx", "flux", "filter"],
        mask=pa.array(null_mask, type=pa.bool_()) if any(null_mask) else None,
    )
    idx = pd.RangeIndex(len(object_ids)) if index is None else index
    lc = NestedSeries(struct_arr, dtype=NestedDtype(struct_arr.type), index=idx, name="lightcurve")
    oid_ser = pd.Series(object_ids, index=idx, dtype=oid_dtype)
    return NestedFrame({"object_id": oid_ser, "lightcurve": lc}, index=idx)


def test_load_stamps_numpy_order_filtering_and_readonly_views(tmp_path: Path) -> None:
    """Verify multi-region loading, catalog order preservation, views, dedup, and errors."""
    out_root = tmp_path / "run_out"
    aux_dir = out_root / "lsst_aux"
    aux_dir.mkdir(parents=True)

    oid_r1 = encode_object_id(2, 7, 3)
    oid_r2_a = encode_object_id(5, 1234, 1)
    oid_r2_b = encode_object_id(5, 1234, 2)
    psf_sci = np.linspace(0.01, 0.25, 9, dtype=np.float32).reshape(3, 3)
    psf_tmpl = np.linspace(0.02, 0.50, 25, dtype=np.float32).reshape(5, 5)

    p1 = _make_payload(
        stamp_id=3001,
        obs_idx=1,
        is_detection=True,
        cutout_size=30,
        psf_sci=psf_sci,
        psf_tmpl=psf_tmpl,
        seed=1,
    )
    p2 = _make_payload(
        stamp_id=1002,
        obs_idx=2,
        is_detection=False,
        cutout_size=51,
        psf_sci=psf_sci,
        psf_tmpl=psf_tmpl,
        seed=2,
    )
    p3 = _make_payload(
        stamp_id=2003,
        obs_idx=3,
        is_detection=True,
        cutout_size=36,
        psf_sci=psf_sci,
        psf_tmpl=psf_tmpl,
        seed=3,
    )
    write_region_stamps_and_psfs(
        [(oid_r1, p1)], stage_dir=aux_dir, region=(2, 7), flux_dtype="int16", var_dtype="float16"
    )
    write_region_stamps_and_psfs(
        [(oid_r2_a, p2), (oid_r2_b, p3)],
        stage_dir=aux_dir,
        region=(5, 1234),
        flux_dtype="int16",
        var_dtype="float16",
    )

    # Deliberately unsorted catalog order across both regions, with a duplicate identical pair.
    cat = _make_nested_catalog(
        [oid_r2_b, oid_r1, oid_r2_a, oid_r1],
        [[2003, None], [3001], [1002], [3001]],
    )
    by_aux = load_stamps(cat, aux_dir=aux_dir)
    by_out = load_stamps(cat, output_path=out_root, survey_name="lsst")
    assert list(by_aux.keys()) == [2003, 3001, 1002]
    assert list(by_out.keys()) == [2003, 3001, 1002]

    # Reversed stamp_ids filter must still return keys in input catalog non-null order.
    filtered = load_stamps(cat, aux_dir=aux_dir, stamp_ids=[1002, 2003, 1002])
    assert list(filtered.keys()) == [2003, 1002]

    expected_by_sid = {3001: (oid_r1, p1), 1002: (oid_r2_a, p2), 2003: (oid_r2_b, p3)}
    for sid, (exp_oid, exp_p) in expected_by_sid.items():
        cut = by_aux[sid]
        assert isinstance(cut, StampCutout)
        assert (cut.stamp_id, cut.object_id, cut.obs_idx, cut.is_detection, cut.cutout_size) == (
            sid,
            exp_oid,
            exp_p.obs_idx,
            exp_p.is_detection,
            exp_p.cutout_size,
        )
        w = exp_p.cutout_size
        assert np.array_equal(
            cut.science, decode_flux_plane(exp_p.science_flux, w, float(exp_p.science_flux_scale), "int16")
        )
        assert np.array_equal(
            cut.science_var, decode_var_plane(exp_p.science_var, w, float(exp_p.science_var_scale), "float16")
        )
        assert np.array_equal(
            cut.template, decode_flux_plane(exp_p.template_flux, w, float(exp_p.template_flux_scale), "int16")
        )
        assert np.array_equal(
            cut.template_var,
            decode_var_plane(exp_p.template_var, w, float(exp_p.template_var_scale), "float16"),
        )
        assert np.array_equal(
            cut.difference, decode_flux_plane(exp_p.diff_flux, w, float(exp_p.diff_flux_scale), "int16")
        )
        assert np.array_equal(
            cut.difference_var, decode_var_plane(exp_p.diff_var, w, float(exp_p.diff_var_scale), "float16")
        )
        assert (cut.ra, cut.dec, cut.crpix_x, cut.crpix_y, cut.rotpa) == (
            exp_p.ra,
            exp_p.dec,
            exp_p.crpix_x,
            exp_p.crpix_y,
            exp_p.rotpa,
        )
        assert cut.cd.shape == (2, 2) and cut.cd.dtype == np.float64
        assert np.array_equal(cut.cd, np.array([[exp_p.cd11, exp_p.cd12], [exp_p.cd21, exp_p.cd22]]))
        assert np.array_equal(cut.science_psf, psf_sci) and np.array_equal(cut.template_psf, psf_tmpl)
        assert cut != by_out[sid]  # eq=False avoids ndarray ambiguous truth ValueError

    # Read-only PSF and CD views reject mutation; owned flux planes allow mutation without aliasing.
    sample = by_aux[3001]
    with pytest.raises(ValueError, match="read-only"):
        sample.science_psf[0, 0] = np.float32(99.0)
    with pytest.raises(ValueError, match="read-only"):
        sample.template_psf[0, 0] = np.float32(99.0)
    with pytest.raises(ValueError, match="read-only"):
        sample.cd[0, 0] = 0.0
    with pytest.raises(AttributeError):
        sample.ra = 0.0  # type: ignore[misc]
    orig_val = float(by_out[3001].science[0, 0])
    sample.science[0, 0] += np.float32(50.0)
    assert float(by_out[3001].science[0, 0]) == orig_val

    # Unknown stamp_id in stamp_ids raises KeyError.
    with pytest.raises(KeyError, match="999999"):
        load_stamps(cat, aux_dir=aux_dir, stamp_ids=[3001, 999999])

    # Pair present in catalog but absent from Parquet (including cross-object mismatch) raises KeyError.
    absent_cat = pd.DataFrame({"object_id": [oid_r1], "stamp_id": pd.array([888888], dtype="Int64")})
    with pytest.raises(KeyError, match="888888"):
        load_stamps(absent_cat, aux_dir=aux_dir)
    cross_cat = pd.DataFrame({"object_id": [oid_r2_a], "stamp_id": pd.array([2003], dtype="Int64")})
    with pytest.raises(KeyError, match="2003"):
        load_stamps(cross_cat, aux_dir=aux_dir)

    # Distinct object_ids sharing a requested stamp_id raise ValueError; filtering it out succeeds.
    collide_cat = pd.DataFrame(
        {"object_id": [oid_r2_a, oid_r2_b, oid_r1], "stamp_id": pd.array([1002, 1002, 3001], dtype="Int64")}
    )
    with pytest.raises(ValueError, match="1002"):
        load_stamps(collide_cat, aux_dir=aux_dir)
    assert list(load_stamps(collide_cat, aux_dir=aux_dir, stamp_ids=[3001]).keys()) == [3001]


def test_load_stamps_arrow_nestedframe_high_int64_and_edge_shapes(tmp_path: Path) -> None:
    """Verify lossless >2**53 int64 NestedFrame/flat extraction, empty shapes, and float rejection."""
    oid_1 = encode_object_id(5, 1234, 1)
    oid_2 = encode_object_id(5, 1234, 2)
    oid_3 = encode_object_id(5, 1234, 3)
    sid_a = (1 << 60) + 17
    sid_b = (1 << 60) + 18  # Consecutive >2**53 ID: collides with sid_a under float64!
    assert oid_1 > (1 << 53) and float(sid_a) == float(sid_b)

    psf = np.ones((3, 3), dtype=np.float32) / 9.0
    pa_rec = _make_payload(
        stamp_id=sid_a, obs_idx=0, is_detection=True, cutout_size=15, psf_sci=psf, psf_tmpl=psf, seed=10
    )
    pb_rec = _make_payload(
        stamp_id=sid_b, obs_idx=1, is_detection=True, cutout_size=15, psf_sci=psf, psf_tmpl=psf, seed=11
    )
    write_region_stamps_and_psfs(
        [(oid_1, pa_rec), (oid_3, pb_rec)],
        stage_dir=tmp_path,
        region=(5, 1234),
        flux_dtype="int16",
        var_dtype="float16",
    )

    # Multi-column NestedFrame: >2**53 IDs, empty LC, pd.NA stamp_id, middle null LC row, dup index.
    nf = _make_nested_catalog(
        [oid_1, oid_2, oid_2, oid_3],
        [[sid_a, None], [], None, [sid_b]],
        index=pd.Index([0, 0, 1, 1]),
    )
    loaded = load_stamps(nf, aux_dir=tmp_path)
    assert list(loaded.keys()) == [sid_a, sid_b]
    assert loaded[sid_a].object_id == oid_1 and loaded[sid_b].object_id == oid_3

    # Multi-chunk NestedFrame via pd.concat deduplicates identical pairs without losing precision.
    loaded_concat = load_stamps(pd.concat([nf, nf]), aux_dir=tmp_path)
    assert list(loaded_concat.keys()) == [sid_a, sid_b]

    # Empty NestedFrame (0 rows), all-empty/all-null lightcurves, and pa.null()-typed stamp_id return {}.
    assert load_stamps(nf.iloc[:0], aux_dir=tmp_path) == {}
    assert load_stamps(nf.iloc[[1, 2]], aux_dir=tmp_path) == {}
    assert load_stamps(nf.iloc[[2]], aux_dir=tmp_path) == {}
    null_typed_nf = _make_nested_catalog([oid_1], [[]], sid_type=pa.null())
    assert load_stamps(null_typed_nf, aux_dir=tmp_path / "absent_aux") == {}
    null_typed_flat = pd.DataFrame(
        {
            "object_id": pd.Series([oid_1, oid_2], dtype=np.int64),
            "stamp_id": pd.Series(pa.array([None, None], type=pa.null()), dtype=pd.ArrowDtype(pa.null())),
        }
    )
    assert load_stamps(null_typed_flat, aux_dir=tmp_path / "absent_aux") == {}

    # Flat pd.DataFrame with nullable Int64 >2**53 IDs, pd.NA, and duplicate index works identically.
    flat = pd.DataFrame(
        {
            "object_id": pd.Series([oid_3, oid_2, oid_1], index=[0, 0, 1], dtype=np.int64),
            "stamp_id": pd.Series([sid_b, pd.NA, sid_a], index=[0, 0, 1], dtype=pd.Int64Dtype()),
        }
    )
    loaded_flat = load_stamps(flat, aux_dir=tmp_path)
    assert list(loaded_flat.keys()) == [sid_b, sid_a]
    assert loaded_flat[sid_b].object_id == oid_3 and loaded_flat[sid_a].object_id == oid_1
    assert load_stamps(flat.iloc[:0], aux_dir=tmp_path) == {}

    # Float-typed object_id or stamp_id (flat, Arrow, or nested) raises TypeError warning of >2**53 loss.
    bad_flat_oid = pd.DataFrame({"object_id": [float(oid_1)], "stamp_id": pd.array([sid_a], dtype="Int64")})
    bad_flat_sid = pd.DataFrame(
        {"object_id": [oid_1], "stamp_id": np.array([float(sid_a)], dtype=np.float64)}
    )
    bad_flat_pa_f = pd.DataFrame(
        {
            "object_id": [oid_1],
            "stamp_id": pd.Series(pa.array([1.0], type=pa.float32()), dtype=pd.ArrowDtype(pa.float32())),
        }
    )
    bad_flat_obj = pd.DataFrame(
        {"object_id": [oid_1, oid_2], "stamp_id": pd.Series([1.0, None], dtype=object)}
    )
    bad_nested_oid = _make_nested_catalog([oid_1], [[sid_a]], oid_dtype=np.float64)
    bad_nested_sid = _make_nested_catalog([oid_1], [[1.0]], sid_type=pa.float64())
    for bad_df in (bad_flat_oid, bad_flat_sid, bad_flat_pa_f, bad_flat_obj, bad_nested_oid, bad_nested_sid):
        with pytest.raises(TypeError, match=r"2\*\*53"):
            load_stamps(bad_df, aux_dir=tmp_path)

    # Boolean stamp_id columns (NumPy, nullable, Arrow, nested) are rejected with TypeError.
    for bool_dt in (np.bool_, pd.BooleanDtype(), pd.ArrowDtype(pa.bool_())):
        bad_bool = pd.DataFrame({"object_id": [oid_1], "stamp_id": pd.Series([True], dtype=bool_dt)})
        with pytest.raises(TypeError, match="integer"):
            load_stamps(bad_bool, aux_dir=tmp_path)
    bad_nested_bool = _make_nested_catalog([oid_1], [[True]], sid_type=pa.bool_())
    with pytest.raises(TypeError, match="integer"):
        load_stamps(bad_nested_bool, aux_dir=tmp_path)


def test_load_stamps_missing_aux_dir_and_argument_validation(tmp_path: Path) -> None:
    """Verify empty-catalog missing-aux_dir return, missing file errors, and argument validation."""
    oid = encode_object_id(2, 5, 0)
    missing_dir = tmp_path / "does_not_exist"

    # 0 non-null stamp_ids (nested empty, all-empty, all-NA, flat empty, or stamp_ids=[]) returns {}.
    empty_nf = _make_nested_catalog([], [])
    all_na_nf = _make_nested_catalog([oid], [[None]])
    nonempty_flat = pd.DataFrame({"object_id": [oid], "stamp_id": pd.array([12345], dtype="Int64")})
    assert load_stamps(empty_nf, aux_dir=missing_dir) == {}
    assert load_stamps(all_na_nf, aux_dir=missing_dir) == {}
    assert load_stamps(all_na_nf, output_path=missing_dir, survey_name="lsst") == {}
    assert load_stamps(nonempty_flat, aux_dir=missing_dir, stamp_ids=[]) == {}

    # Requesting an unknown ID from an empty catalog still raises KeyError.
    with pytest.raises(KeyError, match="99"):
        load_stamps(empty_nf, aux_dir=missing_dir, stamp_ids=[99])

    # Non-empty requested stamp_ids require existing aux_dir and region Parquet file.
    with pytest.raises(FileNotFoundError):
        load_stamps(nonempty_flat, aux_dir=missing_dir)
    existing_empty = tmp_path / "empty_aux"
    existing_empty.mkdir()
    with pytest.raises(FileNotFoundError):
        load_stamps(nonempty_flat, aux_dir=existing_empty)

    # Argument validation errors.
    with pytest.raises(ValueError, match="not both"):
        load_stamps(empty_nf, aux_dir=existing_empty, output_path=tmp_path, survey_name="lsst")
    with pytest.raises(ValueError, match="aux_dir"):
        load_stamps(empty_nf)
    with pytest.raises(ValueError, match="survey_name"):
        load_stamps(empty_nf, output_path=tmp_path)
    with pytest.raises(ValueError, match="survey_name"):
        load_stamps(empty_nf, aux_dir=existing_empty, survey_name="lsst")
    for bad_name in ("../x", "a/b", "a\\b", "", " lsst ", "..", "."):
        with pytest.raises(ValueError, match="survey_name"):
            load_stamps(empty_nf, output_path=tmp_path, survey_name=bad_name)
    with pytest.raises(ValueError, match="format"):
        load_stamps(empty_nf, aux_dir=existing_empty, format="fits")  # type: ignore[call-overload]
    with pytest.raises(NotImplementedError, match="ccddata"):
        load_stamps(empty_nf, aux_dir=existing_empty, format="ccddata")
    for bad_sids in (True, [True], np.array([True, False]), [1.5]):
        with pytest.raises(TypeError):
            load_stamps(nonempty_flat, aux_dir=existing_empty, stamp_ids=bad_sids)  # type: ignore[arg-type]
    for bad_shape in (123, [[123]]):
        with pytest.raises(ValueError):
            load_stamps(nonempty_flat, aux_dir=existing_empty, stamp_ids=bad_shape)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        load_stamps({"object_id": [oid], "stamp_id": [1]}, aux_dir=existing_empty)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="object_id"):
        load_stamps(pd.DataFrame({"stamp_id": [1]}), aux_dir=existing_empty)
    with pytest.raises(ValueError, match="stamp_id"):
        load_stamps(pd.DataFrame({"object_id": [oid]}), aux_dir=existing_empty)
    no_sid_struct = pa.StructArray.from_arrays(
        [pa.LargeListArray.from_arrays(np.array([0, 1], np.int64), pa.array([0], pa.int64()))],
        names=["obs_idx"],
    )
    no_sid_nf = NestedFrame(
        {
            "object_id": pd.Series([oid], dtype=np.int64),
            "lightcurve": NestedSeries(no_sid_struct, dtype=NestedDtype(no_sid_struct.type)),
        }
    )
    with pytest.raises(ValueError, match="stamp_id"):
        load_stamps(no_sid_nf, aux_dir=existing_empty)
    assert StampCCDData._fields == ("science", "template", "difference")


def test_load_stamps_zero_images_extra_subprocess(tmp_path: Path) -> None:
    """Verify load_stamps works in a fresh interpreter with all [images] packages blocked."""
    oid = encode_object_id(3, 42, 7)
    sid = (1 << 59) + 99
    psf = np.ones((3, 3), dtype=np.float32) / 9.0
    payload = _make_payload(
        stamp_id=sid, obs_idx=4, is_detection=True, cutout_size=30, psf_sci=psf, psf_tmpl=psf, seed=21
    )
    write_region_stamps_and_psfs(
        [(oid, payload)], stage_dir=tmp_path, region=(3, 42), flux_dtype="int16", var_dtype="float16"
    )
    code = (
        "import sys\n"
        f"_BLOCKED = set({_IMAGES_EXTRA_PACKAGES!r})\n"
        "class _BlockImagesExtra:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in _BLOCKED:\n"
        "            raise ModuleNotFoundError(f'Blocked: {fullname}', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockImagesExtra())\n"
        "for pkg in _BLOCKED:\n"
        "    try:\n"
        "        __import__(pkg)\n"
        "    except ModuleNotFoundError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError(f'Blocker did not block {pkg}')\n"
        "import pandas as pd\n"
        "from pathlib import Path\n"
        "from emulynx.images import StampCCDData, StampCutout, load_stamps\n"
        "assert 'astropy.nddata' not in sys.modules\n"
        f"df = pd.DataFrame({{'object_id': [{oid}], 'stamp_id': pd.array([{sid}], dtype='Int64')}})\n"
        f"stamps = load_stamps(df, aux_dir=Path({str(tmp_path)!r}))\n"
        f"assert list(stamps.keys()) == [{sid}]\n"
        f"cut = stamps[{sid}]\n"
        "assert isinstance(cut, StampCutout) and cut.cutout_size == 30 and cut.science.shape == (30, 30)\n"
        "try:\n"
        "    cut.science_psf[0, 0] = 0.0\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected read-only science_psf')\n"
        "assert StampCCDData._fields == ('science', 'template', 'difference')\n"
        "assert 'astropy.nddata' not in sys.modules\n"
        "assert not any(pkg in sys.modules for pkg in _BLOCKED)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
