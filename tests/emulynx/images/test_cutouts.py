"""Tests for ``emulynx.images.Cutouts`` configuration, helpers, runtime, and region flushing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.survey_info import SurveyInfo

import emulynx as em
import emulynx.images as images
import emulynx.images.cutouts as cutouts_mod
from emulynx.components import build_component_table
from emulynx.images import _stamp_format as sf
from emulynx.images.cutouts import Cutouts, _extract_compact_cutout, _resolve_cutout_size
from emulynx.sampler import tangent_to_sky
from emulynx.workspace import (
    ObjectRowRef,
    RowKind,
    _replace_frame_columns,
    empty_detections_frame,
    empty_forced_frame,
    empty_forced_targets_frame,
)

from .conftest import (
    EllipticalPSFModel,
    NoisyEstimatedPSFModel,
    SpyEstimatedPSFModel,
    make_gaussian_galaxy,
    make_noise_obstable,
    make_survey_from_obstable,
    read_product,
    register_spy_producer,
    set_visit,
    write_product,
)

_PSF1, _PSF3 = np.ones((1, 1), dtype="<f4").tobytes(), np.eye(3, dtype="<f4").tobytes()
_PLANE_NAMES = ("science_image", "warped_template", "difference_image")


def _make_plane(shape: tuple[int, int], **kw: Any) -> images.ImagePlane:
    """Build a synthetic ``ImagePlane`` with distinct coordinate-encoded pixel values."""
    jj, ii = np.meshgrid(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float), indexing="ij")
    data, var = kw.get("offset", 0.0) + 100.0 * jj + ii, np.full(shape, kw.get("var", 1.0), dtype=float)
    rot, oi, oj = kw.get("rot", 23.5), kw.get("oi", 12), kw.get("oj", -7)
    return images.ImagePlane(
        data, var, 180.0, -30.0, rot, 0.2, oi, oj, bg_variance=kw.get("bg", 1.0), valid_bounds=kw.get("vb")
    )


def _extract(
    sci: images.ImagePlane, tmpl: images.ImagePlane, diff: images.ImagePlane, **kw: Any
) -> sf.CompactStampPayload | None:
    """Invoke ``_extract_compact_cutout`` with compact test defaults."""
    psz, pb = kw.pop("psf_sz", 1), kw.pop("psf_b", _PSF1)
    d: dict[str, Any] = dict(x_c=50.0, y_c=50.0, cutout_size=30, stamp_id=1, obs_idx=0, is_detection=True)
    d.update(psfs=lambda: (psz, pb, psz, pb), quantization_divisor=16.0, compact_variance=True)
    d.update(kw)
    return _extract_compact_cutout((sci, tmpl, diff), **d)


def _write_all(work: em.Workspace, items: Sequence[tuple[str, Any]], start: int = 0) -> None:
    """Write sequential ``(product_name, value)`` pairs into ``work``."""
    for idx, (name, val) in enumerate(items, start=start):
        write_product(work, idx, name, val)


def _col_specs(*kinds: RowKind) -> tuple[em.ColumnSpec, ...]:
    """Return canonical ``(stamp_id, cutout_size)`` ``ColumnSpec``s for ``kinds``."""
    return tuple(
        em.ColumnSpec(name, k, dt)
        for k in kinds
        for name, dt in (("stamp_id", pd.Int64Dtype()), ("cutout_size", pd.Int16Dtype()))
    )


def test_cutouts_configuration_metadata_and_validation(make_survey_info: Any) -> None:
    """Verify Cutouts config properties, Stage metadata, and compatibility requirements."""
    fixed = Cutouts(min_cutout_size=51, max_cutout_size=51, size_col=None)
    assert fixed.requires_output_path is True and fixed.params == {}
    assert (fixed.min_cutout_size, fixed.max_cutout_size, fixed.size_col) == (51, 51, None)
    assert (fixed.include_forced, fixed.forced_cutout_size) == (False, 51)
    assert (fixed.quantization_divisor, fixed.compact_variance) == (16.0, True)
    assert fixed.required_image_cutout_size(stamp_size=51) == 51
    base_reads = ("detections", "psf", "template", "science_image", "warped_template", "difference_image")
    assert fixed.reads == base_reads and fixed.writes == ("detections",) and fixed.reads_columns == {}
    assert fixed.columns == _col_specs("detection")
    with pytest.raises(em.CompatibilityError, match="requires output_path"):
        fixed.check_compatibility(make_survey_info(), output_path=None)

    kw: dict[str, Any] = {"min_cutout_size": 30, "max_cutout_size": 102, "size_col": "bbox_size"}
    kw.update(include_forced=True, forced_cutout_size=51, quantization_divisor=None, compact_variance=False)
    var = Cutouts(**kw)
    assert (var.min_cutout_size, var.max_cutout_size, var.size_col) == (30, 102, "bbox_size")
    assert (var.include_forced, var.forced_cutout_size) == (True, 51)
    assert (var.quantization_divisor, var.compact_variance) == (None, False)
    assert var.required_image_cutout_size(stamp_size=51) == 102
    assert "forced" in var.reads and var.writes == ("detections", "forced")
    assert set(var.reads_columns["detections"]) == {"bbox_size", "local_object_id"}
    assert var.reads_columns["forced"] == ("local_object_id", "obj_ra", "obj_dec")
    assert var.columns == _col_specs("detection", "forced")
    bf: dict[str, Any] = {"min_cutout_size": 30, "max_cutout_size": 51, "size_col": "b"}
    c_f = Cutouts(**bf, forced_cutout_size=75, include_forced=True)
    assert c_f.required_image_cutout_size(stamp_size=51) == 75
    assert Cutouts(**bf, forced_cutout_size=75).required_image_cutout_size(stamp_size=51) == 51
    assert Cutouts(**bf).forced_cutout_size == 30


def test_cutouts_validation_rejects_invalid_args() -> None:
    """Reject invalid bounds, types, quantization divisors, and empty size_col values."""
    bad: tuple[tuple[type[Exception], dict[str, Any]], ...] = (
        (ValueError, {"min_cutout_size": 60, "max_cutout_size": 50, "size_col": "b"}),
        (ValueError, {"min_cutout_size": 0, "max_cutout_size": 50, "size_col": "b"}),
        (ValueError, {"max_cutout_size": 32768, "size_col": "b"}),
        (ValueError, {"max_cutout_size": 50, "size_col": None}),
        (ValueError, {"forced_cutout_size": 0}),
        (ValueError, {"forced_cutout_size": 32768}),
        (ValueError, {"quantization_divisor": 0.0}),
        (ValueError, {"quantization_divisor": -4.0}),
        (ValueError, {"size_col": ""}),
        (TypeError, {"include_forced": 1}),
        (TypeError, {"compact_variance": "yes"}),
    )
    for exc, ov in bad:
        with pytest.raises(exc):
            Cutouts(**{"min_cutout_size": 30, "max_cutout_size": 30, **ov})


def test_resolve_cutout_size_clamps_without_odd_parity_forcing() -> None:
    """Clamp finite cutout widths to [30, 102] without odd forcing and fallback on missing."""
    for raw, exp in zip(
        (18, 30, 44, 51, 150, 44.0, 44.5, 45.5, pd.NA, np.nan, np.inf, -np.inf, None),
        (30, 30, 44, 51, 102, 44, 44, 46, 30, 30, 30, 30, 30),
        strict=True,
    ):
        assert _resolve_cutout_size(raw, min_cutout_size=30, max_cutout_size=102) == exp


@pytest.mark.parametrize(("w", "expected_min", "expected_crpix"), [(30, 36, 15.0), (51, 25, 26.0)])
def test_extract_compact_cutout_centering_and_payload_roundtrip(
    w: int, expected_min: int, expected_crpix: float
) -> None:
    """Verify exact Box2I centering, 1-based CRPIX, local TAN CD, and float32/int16 roundtrips."""
    sci = _make_plane((100, 100), offset=10000.0, var=4.0, bg=4.0)
    tmpl = _make_plane((100, 100), offset=20000.0, var=0.0, bg=0.0)
    diff = _make_plane((100, 100), offset=-5000.0, var=9.0, bg=9.0)
    ex_kw = {"cutout_size": w, "stamp_id": 12345, "obs_idx": 7, "psf_sz": 3, "psf_b": _PSF3}
    p = _extract(sci, tmpl, diff, **ex_kw, quantization_divisor=None, compact_variance=False)
    assert isinstance(p, sf.CompactStampPayload)
    assert (p.stamp_id, p.obs_idx, p.is_detection, p.cutout_size) == (12345, 7, True, w)
    assert (p.crpix_x, p.crpix_y, p.rotpa) == (expected_crpix, expected_crpix, diff.rotation)
    ra_e, dec_e = diff.pixel_to_sky(50.0, 50.0)
    assert (p.ra, p.dec) == (float(ra_e), float(dec_e))
    cd = np.array([[p.cd11, p.cd12], [p.cd21, p.cd22]])
    np.testing.assert_array_equal(cd, diff.local_tan_cd(50.0, 50.0))
    assert (p.science_psf_size, p.science_psf_bytes) == (3, _PSF3)
    assert (p.template_psf_size, p.template_psf_bytes) == (3, _PSF3)

    sl = slice(expected_min, expected_min + w)
    for name, pl, vv in (("science", sci, 4.0), ("template", tmpl, 0.0), ("diff", diff, 9.0)):
        fr, fs = getattr(p, f"{name}_flux"), float(getattr(p, f"{name}_flux_scale"))
        vr, vs = getattr(p, f"{name}_var"), float(getattr(p, f"{name}_var_scale"))
        np.testing.assert_array_equal(
            sf.decode_flux_plane(fr, w, fs, "float32"), pl.data[sl, sl].astype("<f4")
        )
        np.testing.assert_array_equal(sf.decode_var_plane(vr, w, vs, "float32"), np.full((w, w), vv, "<f4"))

    c = _extract(sci, tmpl, diff, **ex_kw)
    assert c is not None and c.template_var_scale == np.float32(0.0)
    dec_d = sf.decode_flux_plane(c.diff_flux, w, float(c.diff_flux_scale), "int16")
    err = float(np.max(np.abs(dec_d - diff.data[sl, sl])))
    assert err <= 0.5 * float(c.diff_flux_scale) + 1e-6 * float(np.max(np.abs(diff.data[sl, sl])))
    assert np.all(sf.decode_var_plane(c.template_var, w, float(c.template_var_scale), "float16") == 0.0)


@pytest.mark.parametrize(("x_c", "y_c"), [(29.0, 50.0), (60.0, 50.0), (50.0, 29.0), (50.0, 60.0)])
def test_extract_compact_cutout_returns_none_outside_valid_slices(x_c: float, y_c: float) -> None:
    """Return None when any side of the cutout extends 1 px outside diff_plane.valid_slices."""
    p = _make_plane((100, 100), vb=(16, 75, 16, 75))
    assert _extract(p, p, p, x_c=x_c, y_c=y_c, is_detection=False, psfs=lambda: pytest.fail("psf")) is None


def test_extract_compact_cutout_accepts_exact_valid_boundary_and_rejects_missing_variance() -> None:
    """Succeed when box sits flush inside valid_slices; reject planes missing variance."""
    vb = (16, 76, 16, 76)
    p = _make_plane((100, 100), bg=None, vb=vb)
    assert _extract(p, p, p, x_c=60.0, y_c=60.0, stamp_id=2) is not None
    no_var = images.ImagePlane(np.zeros((100, 100)), None, 180.0, 0.0, 0.0, 0.2, 0, 0, valid_bounds=vb)
    with pytest.raises(ValueError, match="variance"):
        _extract(no_var, p, p, stamp_id=3)


def _make_template(obs: Any, *, is_isotropic: bool = True) -> images.Template:
    """Build a minimal north-up ``Template`` with configurable ``TemplatePSF`` isotropy."""
    k = images.render_native_psf_stamp(em.GaussianPSFModel(obs), 0, 0.2)
    z = np.zeros((16, 16))
    img = images.ImagePlane(z, z, 180.0, 0.0, 0.0, 0.2, -8, -8, bg_variance=0.0)
    return images.Template(
        img, images.TemplatePSF(k, 0.2, is_isotropic=is_isotropic), 0.0, (0.0, 0.0), (0,), (1.0,)
    )


def _make_det_row(ra: float, dec: float, *, obs_idx: int = 0, **extra: Any) -> pd.DataFrame:
    """Build a single-row canonical ``detections`` DataFrame with optional extra columns."""
    df = empty_detections_frame()
    base = {"scene_id": 0, "obs_idx": obs_idx, "ra": ra, "dec": dec, "snr": 10.0, "local_object_id": 0}
    out = pd.DataFrame({c: pd.Series([base.get(c, np.nan)], dtype=df[c].dtype) for c in df.columns})
    for col, val in extra.items():
        out[col] = val
    return out


def _make_forced_row(ra: float, dec: float, *, local_oid: int = 1) -> pd.DataFrame:
    """Build a single-row canonical ``forced`` DataFrame."""
    df = empty_forced_frame()
    v: dict[str, Any] = {"scene_id": 0, "obs_idx": 0, "local_object_id": local_oid}
    v.update(obj_ra=ra, obj_dec=dec, forced_flux=10.0, forced_fluxerr=1.0)
    return pd.DataFrame({c: pd.Series([v[c]], dtype=df[c].dtype) for c in df.columns})


def test_cutouts_empty_early_exit_and_none_planes_skip_on_demand(
    monkeypatch: Any, make_workspace: Any, run_stage_in_workspace: Any
) -> None:
    """Empty inputs, None planes, and out-of-interior rows emit <NA> without lazy reads or PSF renders."""
    obs = make_noise_obstable(n_visits=1)
    info = make_survey_from_obstable(obs)
    stage = Cutouts(min_cutout_size=30, max_cutout_size=30, include_forced=True)

    def _new_visit(calls: list[str], tmpl_val: Any = None) -> em.Workspace:
        w = make_workspace(survey_info=info)
        set_visit(w, 0)
        write_product(w, 0, "psf", SpyEstimatedPSFModel(obs, calls))
        register_spy_producer(w, "template", stage_index=1, calls=calls, value=tmpl_val)
        return w

    # 1. Empty detections and forced skip psf, template, and all image planes with exact RangeIndex(0).
    calls: list[str] = []
    w_e = _new_visit(calls)
    for i, name in enumerate(_PLANE_NAMES, 2):
        register_spy_producer(w_e, name, stage_index=i, calls=calls)
    det_in = empty_detections_frame()
    _write_all(w_e, [("detections", det_in), ("forced", empty_forced_frame())], 5)
    run_stage_in_workspace(w_e, stage, stage_idx=7)
    assert calls == []
    for prod in ("detections", "forced"):
        df = read_product(w_e, prod)
        pd.testing.assert_index_equal(df.index, pd.RangeIndex(0), exact=True)
        assert df["stamp_id"].dtype == pd.Int64Dtype() and df["cutout_size"].dtype == pd.Int16Dtype()
    d_set = frozenset({"detections"})
    with w_e._stage_scope(8, em.Stage(), reads=d_set, writes=d_set, nested_specs={}):
        w_e["detections"]["extra"] = 1.0
    assert "extra" in read_product(w_e, "detections").columns and "extra" not in det_in.columns
    write_product(w_e, 5, "detections", empty_detections_frame())
    run_stage_in_workspace(w_e, stage, stage_idx=7)
    df2 = read_product(w_e, "detections")
    assert "extra" not in df2.columns
    pd.testing.assert_index_equal(df2.index, pd.RangeIndex(0), exact=True)

    # 2. Any None image plane emits all-<NA> Int64/Int16, defers 0 payloads, and isolates masks under CoW.
    plane = _make_plane((80, 80), var=4.0, bg=4.0)
    det0, frc0 = _make_det_row(180.0, -30.0), _make_forced_row(180.0, -30.0, local_oid=2)
    for missing in _PLANE_NAMES:
        c_none: list[str] = []
        w = _new_visit(c_none)
        p_items: list[tuple[str, Any]] = [(p, None if p == missing else plane) for p in _PLANE_NAMES]
        _write_all(w, [*p_items, ("detections", det0), ("forced", frc0)], 2)
        run_stage_in_workspace(w, stage, stage_idx=7)
        assert c_none == [] and w._finalize_scene_payloads() == []
        for prod in ("detections", "forced"):
            out = read_product(w, prod)
            assert (out["stamp_id"].dtype, out["cutout_size"].dtype) == (pd.Int64Dtype(), pd.Int16Dtype())
            assert bool(out["stamp_id"].isna().all()) and bool(out["cutout_size"].isna().all())
            p_set = frozenset({prod})
            with w._stage_scope(8, em.Stage(), reads=p_set, writes=p_set, nested_specs={}):
                w[prod].loc[0, "stamp_id"] = 42
                assert pd.isna(w[prod].loc[0, "cutout_size"])
            mut = read_product(w, prod)
            assert mut.loc[0, "stamp_id"] == 42 and pd.isna(mut.loc[0, "cutout_size"])

    # 3. All rows out-of-interior / non-finite emit <NA> and NEVER render science_psf or template_psf.
    psf_calls: list[str] = []
    monkeypatch.setattr(cutouts_mod, "render_native_psf_stamp", lambda *_a, **_k: psf_calls.append("r"))
    monkeypatch.setattr(cutouts_mod, "rotate_psf_kernel", lambda *_a, **_k: psf_calls.append("k"))
    edge = _make_plane((80, 80), var=4.0, bg=4.0, vb=(20, 60, 20, 60))
    ra_e, dec_e = map(float, edge.pixel_to_sky(21.0, 40.0))
    w_out = _new_visit(psf_calls, tmpl_val=_make_template(obs, is_isotropic=False))
    det_e = pd.concat([_make_det_row(ra_e, dec_e), _make_det_row(np.nan, 0.0)], ignore_index=True)
    e_rows = [("detections", det_e), ("forced", _make_forced_row(np.nan, 0.0, local_oid=2))]
    _write_all(w_out, [*((p, edge) for p in _PLANE_NAMES), *e_rows], 2)
    run_stage_in_workspace(w_out, stage, stage_idx=7)
    assert psf_calls == [] and w_out._finalize_scene_payloads() == []
    assert all(bool(read_product(w_out, p)["stamp_id"].isna().all()) for p in ("detections", "forced"))

    # 4. finalize_region handles empty payloads with stage_dir=None and rejects non-empty without stage_dir.
    stage.finalize_region([], stage_dir=None, region=(0, 0))
    with pytest.raises(ValueError, match="stage_dir"):
        stage.finalize_region([em.ResolvedPayload("stamps", 1, 0, object())], stage_dir=None, region=(0, 0))


@pytest.mark.parametrize(("w", "expected_min", "expected_crpix"), [(30, 36, 15.0), (102, 0, 51.0)])
def test_cutouts_exact_integer_center_uses_centroid_g_without_jitter(
    make_workspace: Any, run_stage_in_workspace: Any, w: int, expected_min: int, expected_crpix: float
) -> None:
    """Use _centroid_*_g directly on rotated off-boresight planes to prevent 1-px sky round-trip jumps."""
    obs = make_noise_obstable(n_visits=1, rotation=37.0)
    oi, oj = 123, -87
    sci, tmpl, diff = (
        _make_plane((110, 110), offset=o, var=4.0, bg=4.0, rot=37.0, oi=oi, oj=oj) for o in (1e4, 2e4, -5e3)
    )

    ra_c, dec_c = diff.pixel_to_sky(50.0, 50.0)
    ra_m, dec_m = diff.pixel_to_sky(49.0, 49.0)
    dra, ddec = float(ra_m - ra_c), float(dec_m - dec_c)
    s = 1e-13 / float(np.hypot(dra, ddec))
    ra_j, dec_j = float(ra_c) + dra * s, float(dec_c) + ddec * s
    px_j, py_j = diff.sky_to_pixel(ra_j, dec_j)
    assert float(px_j) < 50.0 and float(py_j) < 50.0

    cg: dict[str, Any] = {"_centroid_x_g": [50.0 + oi], "_centroid_y_g": [50.0 + oj]}
    dets = _make_det_row(ra_j, dec_j, **cg, _peak_px_i=[50 + oi], _peak_px_j=[50 + oj])
    true_psf = em.GaussianPSFModel(obs)
    est_psf = EllipticalPSFModel(obs, sigma_x_arcsec=0.22, sigma_y_arcsec=0.48)
    stage = Cutouts(min_cutout_size=w, max_cutout_size=w, quantization_divisor=None, compact_variance=False)
    work = make_workspace(survey_info=make_survey_from_obstable(obs))
    set_visit(work, 0)
    prods = ("psf", "template", *_PLANE_NAMES, "detections")
    vals = (NoisyEstimatedPSFModel(true_psf, est_psf), _make_template(obs), sci, tmpl, diff, dets)
    _write_all(work, list(zip(prods, vals, strict=True)))
    run_stage_in_workspace(work, stage, stage_idx=6)
    out = read_product(work, "detections")
    exp_sid = sf.compute_stamp_id(is_detection=True, obs_idx=0, peak_px=(50 + oi, 50 + oj))
    assert int(out["stamp_id"].iloc[0]) == exp_sid and int(out["cutout_size"].iloc[0]) == w

    work._resolve_visit_detection_payloads(0, out, 0)
    payload = work._finalize_scene_payloads()[0].payload
    assert isinstance(payload, sf.CompactStampPayload)
    assert (payload.crpix_x, payload.crpix_y) == (expected_crpix, expected_crpix)
    sl = slice(expected_min, expected_min + w)
    dec_diff = sf.decode_flux_plane(payload.diff_flux, w, float(payload.diff_flux_scale), "float32")
    np.testing.assert_array_equal(dec_diff, diff.data[sl, sl].astype(np.float32))

    if w == 30:  # Verify rotated .estimated science PSF oracle and sky_to_pixel + global_xy fallback.
        psz = payload.science_psf_size
        got_sci = np.frombuffer(payload.science_psf_bytes, dtype="<f4").reshape(psz, psz)
        exp_sci = images.render_native_psf_stamp(est_psf, 0, 0.2, rotation=37.0).astype("<f4")
        true_sci = images.render_native_psf_stamp(true_psf, 0, 0.2, rotation=37.0).astype("<f4")
        unrot_sci = images.render_native_psf_stamp(est_psf, 0, 0.2, rotation=0.0).astype("<f4")
        np.testing.assert_array_equal(got_sci, exp_sci)
        assert not np.array_equal(got_sci, true_sci) and not np.array_equal(got_sci, unrot_sci)

        write_product(work, 5, "detections", _make_det_row(ra_j, dec_j))
        run_stage_in_workspace(work, stage, stage_idx=6)
        exp_fb = sf.compute_stamp_id(
            is_detection=True, obs_idx=0, global_xy=(float(px_j) + oi, float(py_j) + oj)
        )
        assert int(read_product(work, "detections")["stamp_id"].iloc[0]) == exp_fb


def test_cutouts_eagerly_shadows_detected_forced_rows(
    make_workspace: Any, run_stage_in_workspace: Any
) -> None:
    """Shadowed forced rows get <NA> with zero deferred payload; unshadowed emit ObjectRowRef."""
    obs = make_noise_obstable(n_visits=1)
    plane = _make_plane((80, 80), var=4.0, bg=4.0)
    ra_c, dec_c = map(float, plane.pixel_to_sky(40.0, 40.0))
    d_rows = [_make_det_row(ra_c, dec_c, local_object_id=pd.Series([v], dtype="Int64")) for v in (10, pd.NA)]
    dets = pd.concat(d_rows, ignore_index=True)
    forced = pd.concat([_make_forced_row(ra_c, dec_c, local_oid=o) for o in (10, 20)], ignore_index=True)
    work = make_workspace(survey_info=make_survey_from_obstable(obs))
    set_visit(work, 0)
    prods = ("template", *_PLANE_NAMES, "detections", "forced")
    _write_all(work, list(zip(prods, (_make_template(obs), plane, plane, plane, dets, forced), strict=True)))
    stage = Cutouts(min_cutout_size=30, max_cutout_size=30, include_forced=True)
    run_stage_in_workspace(work, stage, stage_idx=6)

    f_out = read_product(work, "forced")
    assert pd.isna(f_out["stamp_id"].iloc[0]) and pd.isna(f_out["cutout_size"].iloc[0])
    exp_sid = sf.compute_stamp_id(is_detection=False, obs_idx=0, sky_deg=(ra_c, dec_c))
    assert int(f_out["stamp_id"].iloc[1]) == exp_sid and int(f_out["cutout_size"].iloc[1]) == 30
    obj_refs = [p.row_ref for p in work._resolved_scene_payloads if isinstance(p.row_ref, ObjectRowRef)]
    assert obj_refs == [ObjectRowRef(20, obs_idx=0, skip_if_detected=True)]


def test_cutouts_cuts_unmatched_warped_template_not_matched_template(
    tmp_path: Path,
    make_workspace: Any,
    run_stage_in_workspace: Any,
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
) -> None:
    """Slice un-matched warped_template (not PSF-matched matched_template) when seeings differ."""
    obs = make_noise_obstable(n_visits=2, seeing=(0.7, 1.2), rotation=(0.0, 25.0))
    info = make_survey_from_obstable(obs)
    rows = [comp_row(0, 180.0, 0.0, lc=[obs_dict(0, 60000.0, 0.0, "r"), obs_dict(1, 60001.0, 5000.0, "r")])]
    comp = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    work = make_workspace(
        components=comp, survey_info=info, extra_lifetimes={"_science_diff_cache": "scene"}, seed=17
    )
    grid = images.build_scene_grid(comp, info, image_cutout_size=51)
    write_product(work, 0, "static_light", make_gaussian_galaxy(grid, sigma=0.35, peak=2e5))
    set_visit(work, 0)
    run_stage_in_workspace(work, images.PerfectTemplates(), stage_idx=1)
    tmpl_07 = read_product(work, "template")
    set_visit(work, 1)
    write_product(work, 1, "template", tmpl_07)
    run_stage_in_workspace(work, images.ScienceAndDifference(), stage_idx=2)
    warped, matched, diff = (
        read_product(work, n) for n in ("warped_template", "matched_template", "difference_image")
    )
    xc, yc = diff.sky_to_pixel(180.0, 0.0)
    i0, j0 = int(np.floor(float(xc) - 14.0)), int(np.floor(float(yc) - 14.0))
    j_sl, i_sl = slice(j0, j0 + 30), slice(i0, i0 + 30)
    assert float(np.max(np.abs(warped.data[j_sl, i_sl] - matched.data[j_sl, i_sl]))) > 500.0

    write_product(work, 3, "detections", _make_det_row(180.0, 0.0, obs_idx=1))
    stage = Cutouts(min_cutout_size=30, max_cutout_size=30, quantization_divisor=16.0, compact_variance=True)
    run_stage_in_workspace(work, stage, stage_idx=4)
    out = read_product(work, "detections")
    sid = int(out["stamp_id"].iloc[0])
    work._resolve_visit_detection_payloads(1, out, 0)
    payload = work._finalize_scene_payloads()[0].payload
    stage.finalize_region([em.ResolvedPayload("stamps", 101, 1, payload)], stage_dir=tmp_path, region=(0, 0))
    dec = sf.read_region_stamps(tmp_path, 0, 0, object_ids=[101], requested_pairs={(101, sid)})[(101, sid)]
    err_w = float(np.max(np.abs(dec.template - warped.data[j_sl, i_sl])))
    err_m = float(np.max(np.abs(dec.template - matched.data[j_sl, i_sl])))
    tol = 0.5 * float(payload.template_flux_scale) + 1e-5 * float(np.max(np.abs(warped.data[j_sl, i_sl])))
    assert err_w <= tol and err_m > 10.0 * max(err_w, 1.0) and err_m > 500.0


class _BBoxMeasure(em.MeasurementStage):
    """Test measurement stage attaching deterministic nullable ``bbox_size`` values."""

    columns = (em.ColumnSpec("bbox_size", "detection", pd.Int32Dtype()),)

    def run(self, work: em.Workspace) -> None:
        dets = work["detections"]
        sizes = pd.array([64 if i == 0 else 150 for i in range(len(dets))], dtype=pd.Int32Dtype())
        work["detections"] = _replace_frame_columns(dets, {"bbox_size": sizes})


class _AllForced(em.ForcedSelectionStage):
    """Test forced-selection stage targeting every existing object on every visit."""

    def __init__(self, seen: list[tuple[int, float, float]]) -> None:
        self._seen = seen

    def run(self, work: em.Workspace) -> None:
        objs, visit = work["objects"], work.visit
        assert visit is not None
        if objs is None or len(objs) == 0:
            work["forced_targets"] = empty_forced_targets_frame()
            return
        df = objs[["local_object_id", "ra", "dec"]].rename(columns={"ra": "obj_ra", "dec": "obj_dec"}).copy()
        pairs = zip(df["obj_ra"], df["obj_dec"], strict=True)
        self._seen += [(visit.obs_idx, float(r), float(d)) for r, d in pairs]
        df.insert(0, "obs_idx", np.full(len(df), visit.obs_idx, np.int64))
        df.insert(0, "scene_id", np.full(len(df), work.scene.scene_id, np.int64))
        work["forced_targets"] = df


class _AnisoTemplates(images.PerfectTemplates):
    """PerfectTemplates subclass marking ``TemplatePSF`` anisotropic with an elliptical kernel."""

    def __init__(self, kernel: np.ndarray) -> None:
        super().__init__()
        self._kernel = kernel

    def run(self, work: em.Workspace) -> None:
        super().run(work)
        t = work._get_internal("template")
        if t is not None:
            psf = images.TemplatePSF(self._kernel, pixel_scale=t.psf.pixel_scale, is_isotropic=False)
            args = (t.image, psf, t.mean_variance, t.err_tmpl, t.obs_indices, t.weights)
            work["template"] = images.Template(*args)


def test_cutouts_include_forced_non_duplication_and_psf_dedup(
    tmp_path: Path, monkeypatch: Any, make_nested_frame: Any, comp_row: Any, obs_dict: Any
) -> None:
    """Verify full PipelineEmulator compatibility, forced non-duplication, and PSF rotation/dedup."""
    obs = make_noise_obstable(n_visits=2, seeing=(0.8, 0.8), rotation=(30.0, 30.0), pixel_scale=0.2)
    info = SurveyInfo(
        obs, passbands=None, noise_model=ConstantFluxNoiseModel(10.0), survey_name="none", validate=False
    )
    ra2, dec2 = tangent_to_sky(8.0, 0.0, 180.0, 0.0)
    lc = [obs_dict(0, 60000.0, 2000.0, "r"), obs_dict(1, 60001.0, 0.0, "r")]
    nf = make_nested_frame([comp_row(0, 180.0, 0.0, lc=lc), comp_row(1, float(ra2), float(dec2), lc=lc)])

    seen_forced: list[tuple[int, float, float]] = []

    def _build_emu(radius: float, tmpl_stage: em.TemplatesStage) -> em.PipelineEmulator:
        stages: list[em.Stage] = [
            em.FriendsOfFriendsScenes(interaction_radius=radius),
            em.StaticLightStage(),
            em.GaussianCandidates(min_snr=2.0),
            tmpl_stage,
            images.ScienceAndDifference(do_decorrelation=False),
            em.GaussianDetection(threshold=5.0),
            _BBoxMeasure(),
            em.AssociationStage(),
            em.ObjectUpdateStage(),
            _AllForced(seen_forced),
            images.PixelForced(),
            Cutouts(
                min_cutout_size=30,
                max_cutout_size=102,
                size_col="bbox_size",
                include_forced=True,
                forced_cutout_size=40,
            ),
        ]
        return em.PipelineEmulator(stages, stamp_size=51)

    emu_ok = _build_emu(14.43, images.PerfectTemplates())
    assert emu_ok.image_cutout_size == 102
    with pytest.raises(em.CompatibilityError):
        _build_emu(14.42, images.PerfectTemplates()).check_compatibility(info, output_path=tmp_path)
    emu_ok.check_compatibility(info, output_path=tmp_path)
    with pytest.raises(em.CompatibilityError, match="output_path"):
        emu_ok.check_compatibility(info, output_path=None)

    rot_calls: list[float] = []
    real_rot = images.rotate_psf_kernel

    def _spy_rot(kernel: np.ndarray, rotation_deg: float) -> np.ndarray:
        rot_calls.append(rotation_deg)
        return real_rot(kernel, rotation_deg)

    monkeypatch.setattr(cutouts_mod, "rotate_psf_kernel", _spy_rot)
    run_kw: dict[str, Any] = {"rng": 11, "progress_bar": False}
    em.emulate_products({"sn": nf}, info, emulators={"none": emu_ok}, output_path=tmp_path / "iso", **run_kw)
    assert rot_calls == []

    iso_aux = tmp_path / "iso" / "none_aux"
    st_df = pq.read_table(next(iso_aux.glob("*_stamps.parquet"))).to_pandas()
    assert len(st_df) == 4 and pq.read_table(next(iso_aux.glob("*_psfs.parquet"))).num_rows == 1
    v0, v1 = st_df[st_df["obs_idx"] == 0], st_df[st_df["obs_idx"] == 1]
    assert len(v0) == 2 and bool(v0["is_detection"].all()) and set(v0["cutout_size"].tolist()) == {64, 102}
    assert len(v1) == 2 and not bool(v1["is_detection"].any()) and set(v1["cutout_size"].tolist()) == {40}
    v1_targets = [(ra, dec) for obs_i, ra, dec in seen_forced if obs_i == 1]
    assert len(v1_targets) == 2
    exp_v1_ids = {sf.compute_stamp_id(is_detection=False, obs_idx=1, sky_deg=sky) for sky in v1_targets}
    assert set(v1["stamp_id"].tolist()) == exp_v1_ids

    ellip = EllipticalPSFModel(obs, sigma_x_arcsec=0.22, sigma_y_arcsec=0.48)
    aniso_k = images.render_native_psf_stamp(ellip, 0, 0.2)
    emu_aniso = _build_emu(14.43, _AnisoTemplates(aniso_k))
    em.emulate_products(
        {"sn": nf}, info, emulators={"none": emu_aniso}, output_path=tmp_path / "aniso", **run_kw
    )
    assert rot_calls == [30.0, 30.0]
    aniso_aux = tmp_path / "aniso" / "none_aux"
    assert pq.read_table(next(aniso_aux.glob("*_psfs.parquet"))).num_rows == 2
    st_path = next(aniso_aux.glob("*_stamps.parquet"))
    st_tbl, (order, pixel) = pq.read_table(st_path), (int(p) for p in st_path.stem.split("_")[1:3])
    oid0, sid0 = int(st_tbl["object_id"][0].as_py()), int(st_tbl["stamp_id"][0].as_py())
    st_map = sf.read_region_stamps(aniso_aux, order, pixel, object_ids=[oid0], requested_pairs={(oid0, sid0)})
    np.testing.assert_array_equal(st_map[(oid0, sid0)].template_psf, real_rot(aniso_k, 30.0).astype("<f4"))
