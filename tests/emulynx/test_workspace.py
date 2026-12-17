"""Unit tests for emulynx.workspace specs, history, payload refs, PSF model, and Workspace."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx.sampler import FWHM_TO_SIGMA, compute_psf_sigma
from emulynx.workspace import (
    FORBIDDEN_STAGE_COLUMN_NAMES,
    FRAMEWORK_PROVIDED_PRODUCTS,
    FRAMEWORK_READONLY_PRODUCTS,
    STANDARD_CORE_COLUMNS,
    STANDARD_PRODUCTS,
    ColumnSpec,
    DetectionRowRef,
    GaussianPSFModel,
    ObjectRowRef,
    ProductSpec,
    PSFGridSpec,
    ResolvedPayload,
    SceneContext,
    SceneHistory,
    VisitContext,
    empty_candidates_frame,
    empty_detection_links_frame,
    empty_detections_frame,
    empty_forced_frame,
    empty_forced_targets_frame,
    empty_objects_frame,
    normalize_output_dtype,
)


def test_normalize_output_dtype() -> None:
    """Output dtype normalizer maps non-nullable integer/bool/string types to nullable equivalents."""
    assert normalize_output_dtype(int) == pd.Int64Dtype()
    assert normalize_output_dtype(np.int64) == pd.Int64Dtype()
    assert normalize_output_dtype("int32") == pd.Int32Dtype()
    assert normalize_output_dtype(np.uint8) == pd.UInt8Dtype()
    assert normalize_output_dtype(pd.Int64Dtype()) == pd.Int64Dtype()

    assert normalize_output_dtype(bool) == pd.BooleanDtype()
    assert normalize_output_dtype(np.bool_) == pd.BooleanDtype()
    assert normalize_output_dtype(pd.BooleanDtype()) == pd.BooleanDtype()

    assert normalize_output_dtype(str) == pd.StringDtype()
    assert normalize_output_dtype("string") == pd.StringDtype()
    assert normalize_output_dtype(pd.StringDtype()) == pd.StringDtype()

    assert normalize_output_dtype(float) == np.dtype(np.float64)
    assert normalize_output_dtype(np.float32) == np.dtype(np.float32)
    assert normalize_output_dtype(pd.Float64Dtype()) == pd.Float64Dtype()

    stamp_type = pa.list_(pa.float32(), 9)
    assert normalize_output_dtype(stamp_type) == pd.ArrowDtype(stamp_type)
    assert normalize_output_dtype(pd.ArrowDtype(stamp_type)) == pd.ArrowDtype(stamp_type)

    with pytest.raises(TypeError):
        normalize_output_dtype(None)
    with pytest.raises(TypeError, match="object"):
        normalize_output_dtype(object)
    with pytest.raises(TypeError, match="object"):
        normalize_output_dtype("object")


def test_product_spec_and_column_spec_validation_hash_and_pickle() -> None:
    """ProductSpec and ColumnSpec validate names/dtypes, hash cleanly, and round-trip via pickle."""
    ps = ProductSpec("custom_cache", "scene")
    assert hash(ps) == hash(ProductSpec("custom_cache", "scene"))
    assert pickle.loads(pickle.dumps(ps)) == ps

    with pytest.raises(ValueError):
        ProductSpec("", "visit")
    with pytest.raises(ValueError):
        ProductSpec("  ", "scene")
    with pytest.raises(ValueError):
        ProductSpec("custom", "survey")  # type: ignore[arg-type]

    det_col = ColumnSpec("score", "detection", np.float64)
    det_int = ColumnSpec("stamp_id", "detection", np.int64)
    det_arr = ColumnSpec("diff_stamp", "detection", pa.list_(pa.float32(), 9))
    nested = ColumnSpec(
        "band_updates",
        "nested",
        subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
    )

    assert det_int.dtype == pd.Int64Dtype()
    assert det_arr.dtype == pd.ArrowDtype(pa.list_(pa.float32(), 9))
    assert nested.dtype is None
    assert nested.subcolumns == (
        ("obs_idx", pd.Int64Dtype()),
        ("filter", pd.StringDtype()),
        ("flux_mean", np.dtype(np.float64)),
    )
    sub_dict = nested.subcolumns_dict()
    assert sub_dict == {
        "obs_idx": pd.Int64Dtype(),
        "filter": pd.StringDtype(),
        "flux_mean": np.dtype(np.float64),
    }
    sub_dict["mutated"] = np.float64
    assert "mutated" not in nested.subcolumns_dict()

    for spec in (det_col, det_int, det_arr, nested):
        assert isinstance(hash(spec), int)
        assert pickle.loads(pickle.dumps(spec)) == spec

    # Reject empty, underscore, forbidden blinding/internal names, and core-column collisions
    with pytest.raises(ValueError):
        ColumnSpec("", "detection", float)
    with pytest.raises(ValueError):
        ColumnSpec("_internal", "detection", float)
    for forbidden in sorted(FORBIDDEN_STAGE_COLUMN_NAMES):
        with pytest.raises(ValueError):
            ColumnSpec(forbidden, "object", float)
        with pytest.raises(ValueError):
            ColumnSpec(forbidden, "detection", float)
        with pytest.raises(ValueError):
            ColumnSpec("my_nested", "nested", subcolumns={forbidden: float})

    with pytest.raises(ValueError):
        ColumnSpec("ra", "object", float)
    with pytest.raises(ValueError):
        ColumnSpec("flux", "detection", float)
    with pytest.raises(ValueError):
        ColumnSpec("forced_flux", "forced", float)
    with pytest.raises(ValueError):
        ColumnSpec("ra", "nested", subcolumns={"x": float})
    with pytest.raises(ValueError):
        ColumnSpec("my_nested", "nested", dtype=float, subcolumns={"x": float})
    with pytest.raises(ValueError):
        ColumnSpec("my_nested", "nested", subcolumns={})
    with pytest.raises(ValueError):
        ColumnSpec("my_nested", "nested", subcolumns={"_hidden": float})
    with pytest.raises(ValueError):
        ColumnSpec("score", "detection", float, subcolumns={"x": float})
    with pytest.raises(TypeError):
        ColumnSpec("score", "detection", dtype=None)


def test_standard_registries_and_empty_frame_factories() -> None:
    """Standard product/column registries and empty frame builders match canonical schemas."""
    assert set(FRAMEWORK_PROVIDED_PRODUCTS) == {"components", "psf", "history"}
    assert set(FRAMEWORK_READONLY_PRODUCTS) == {"components", "history"}
    assert STANDARD_PRODUCTS["detection_links"] == ProductSpec("detection_links", "scene")
    assert STANDARD_PRODUCTS["detections"] == ProductSpec("detections", "visit")

    assert tuple(empty_candidates_frame().columns) == STANDARD_CORE_COLUMNS["candidates"]
    assert tuple(empty_detections_frame().columns) == STANDARD_CORE_COLUMNS["detections"]
    assert empty_detections_frame()["local_object_id"].dtype == pd.Int64Dtype()
    assert tuple(empty_objects_frame().columns) == STANDARD_CORE_COLUMNS["objects"]
    assert tuple(empty_detection_links_frame().columns) == STANDARD_CORE_COLUMNS["detection_links"]
    assert tuple(empty_forced_targets_frame().columns) == STANDARD_CORE_COLUMNS["forced_targets"]
    assert tuple(empty_forced_frame().columns) == STANDARD_CORE_COLUMNS["forced"]


def test_scene_history_non_contiguous_indices_snapshots_and_deep_immutability() -> None:
    """SceneHistory handles filtered indices, snapshots object coords, and blocks in-place mutation."""
    history = SceneHistory()
    assert len(history.detections) == 0
    assert len(history.forced) == 0
    assert {"mjd", "filter", "obj_ra", "obj_dec"}.issubset(history.detections.columns)
    assert {"mjd", "filter"}.issubset(history.forced.columns)

    visit = VisitContext(
        obs_idx=2,
        mjd=60002.0,
        filter="i",
        pixel_scale=0.2,
        rotation=15.0,
        psf_sigma=0.35,
        sigma_f=None,
    )
    # Filtered DataFrame with non-contiguous index [3, 7] (Review Focus #4)
    det_df = pd.DataFrame(
        {
            "scene_id": [5, 5],
            "obs_idx": [2, 2],
            "ra": [10.0, 10.1],
            "dec": [0.0, 0.1],
            "flux": [100.0, 200.0],
            "local_object_id": pd.array([10, pd.NA], dtype=pd.Int64Dtype()),
        },
        index=[3, 7],
    )
    objects_df = pd.DataFrame(
        {
            "scene_id": [5],
            "local_object_id": [10],
            "ra": [10.005],
            "dec": [0.002],
            "ra_err": [0.01],
            "dec_err": [0.01],
            "n_detections": [1],
            "first_mjd": [60002.0],
            "last_mjd": [60002.0],
        },
        index=[42],
    )
    forced_df = pd.DataFrame(
        {
            "scene_id": [5],
            "obs_idx": [2],
            "local_object_id": [10],
            "obj_ra": [10.005],
            "obj_dec": [0.002],
            "forced_flux": [99.0],
            "forced_fluxerr": [5.0],
        },
        index=[9],
    )

    start_idx, stop_idx = history._append_visit(visit, det_df, forced_df, objects_df, scene_id=5)
    assert (start_idx, stop_idx) == (0, 2)

    # Mutating original caller DataFrames after append must not corrupt archived history
    det_df.loc[3, "flux"] = -999.0
    forced_df.loc[9, "forced_flux"] = -888.0

    hist_det = history.detections
    assert list(hist_det.index) == [0, 1]
    assert list(hist_det["flux"]) == [100.0, 200.0]
    assert list(hist_det["mjd"]) == [60002.0, 60002.0]
    assert list(hist_det["filter"]) == ["i", "i"]
    assert hist_det.loc[0, "obj_ra"] == pytest.approx(10.005)
    assert hist_det.loc[0, "obj_dec"] == pytest.approx(0.002)
    assert pd.isna(hist_det.loc[1, "obj_ra"])

    # In-place mutation and column reassignment on returned history copy must not mutate cache
    hist_det.loc[0, "flux"] = -1234.0
    hist_det["injected"] = 1
    hist_det_again = history.detections
    assert hist_det_again.loc[0, "flux"] == pytest.approx(100.0)
    assert "injected" not in hist_det_again.columns

    hist_forced = history.forced
    assert list(hist_forced.index) == [0]
    assert hist_forced.loc[0, "forced_flux"] == pytest.approx(99.0)
    hist_forced.loc[0, "forced_flux"] = -777.0
    assert history.forced.loc[0, "forced_flux"] == pytest.approx(99.0)


def test_payload_refs_and_scene_context() -> None:
    """Payload reference dataclasses validate skip_if_detected precondition and preserve values."""
    sc = SceneContext(scene_id=3, region=(0, 0))
    assert sc.scene_id == 3 and sc.region == (0, 0)

    dref = DetectionRowRef(obs_idx=1, column="stamp_id", value=42)
    assert dref.value == 42

    oref = ObjectRowRef(local_object_id=0, obs_idx=1, skip_if_detected=True)
    assert oref.skip_if_detected is True

    with pytest.raises(ValueError, match="obs_idx"):
        ObjectRowRef(local_object_id=0, obs_idx=None, skip_if_detected=True)

    rp = ResolvedPayload(stage_key="stamps", object_id=10, obs_idx=1, payload={"k": 1})
    assert rp.object_id == 10


def test_gaussian_psf_model(simple_obstable: ObsTable, seeing_only_obstable: ObsTable) -> None:
    """GaussianPSFModel computes fwhm, moments, effective_area, and normalized PSF renders."""
    psf = GaussianPSFModel(simple_obstable)
    sigma0 = float(compute_psf_sigma(simple_obstable, np.array([0], dtype=np.int64))[0])
    assert psf.fwhm(0) == pytest.approx(sigma0 / FWHM_TO_SIGMA, rel=1e-12)
    assert psf.adaptive_moments(0) == pytest.approx((sigma0**2, sigma0**2, 0.0), rel=1e-12)
    expected_area = float(simple_obstable.get_value_per_row("psf_footprint", indices=np.array([0]))[0])
    assert psf.effective_area(0) == pytest.approx(expected_area, rel=1e-12)

    # Seeing-only ObsTable without pixel_scale: fwhm/moments work, effective_area raises clearly
    psf_no_pix = GaussianPSFModel(seeing_only_obstable)
    sig_only = 0.7 * FWHM_TO_SIGMA
    assert psf_no_pix.fwhm(0) == pytest.approx(0.7, rel=1e-12)
    assert psf_no_pix.adaptive_moments(0) == pytest.approx((sig_only**2, sig_only**2, 0.0), rel=1e-12)
    with pytest.raises(ValueError, match="pixel_scale"):
        psf_no_pix.effective_area(0)

    # Seeing + pixel_scale (no psf_footprint) falls back to 4 * pi * (sigma / pixel_scale)**2
    obs_seeing_pix = ObsTable(
        pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"], "seeing": [0.8]}),
        pixel_scale=0.2,
        survey_name="test_s",
    )
    psf_sp = GaussianPSFModel(obs_seeing_pix)
    sig_sp = 0.8 * FWHM_TO_SIGMA
    assert psf_sp.effective_area(0) == pytest.approx(4.0 * math.pi * (sig_sp / 0.2) ** 2, rel=1e-12)

    # Render tests: native, oversampled, pixel-convolved, and shifted center
    native_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=1, convolve_pixel=False)
    img_native = psf.render(0, native_spec)
    assert img_native.shape == (31, 31)
    assert img_native.dtype == np.float64
    assert float(img_native.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(img_native.min()) >= 0.0
    np.testing.assert_allclose(img_native, img_native[::-1, :], atol=1e-15)
    np.testing.assert_allclose(img_native, img_native[:, ::-1], atol=1e-15)

    # Pixel-convolved variance should exceed point-sampled variance by pixel_scale^2 / 12
    conv_spec = PSFGridSpec(shape=(31, 31), pixel_scale=0.2, oversampling=1, convolve_pixel=True)
    img_conv = psf.render(0, conv_spec)
    assert float(img_conv.sum()) == pytest.approx(1.0, abs=1e-12)
    coords = (np.arange(31) - 15.0) * 0.2
    x2 = coords[None, :] ** 2
    var_native = float(np.sum(img_native * x2))
    var_conv = float(np.sum(img_conv * x2))
    assert var_conv - var_native == pytest.approx(0.2**2 / 12.0, rel=5e-3)

    # Oversampled & shifted center moves centroid by center_offset
    over_spec = PSFGridSpec(
        shape=(61, 61),
        pixel_scale=0.2,
        oversampling=2,
        convolve_pixel=False,
        center_offset=(0.15, -0.10),
    )
    img_over = psf.render(0, over_spec)
    assert float(img_over.sum()) == pytest.approx(1.0, abs=1e-12)
    c_over = (np.arange(61) - 30.0) * 0.1
    cx = float(np.sum(img_over * c_over[None, :]))
    cy = float(np.sum(img_over * c_over[:, None]))
    assert cx == pytest.approx(0.15, abs=1e-4)
    assert cy == pytest.approx(-0.10, abs=1e-4)

    with pytest.raises(ValueError):
        PSFGridSpec(shape=(0, 11), pixel_scale=0.2)
    with pytest.raises(ValueError):
        PSFGridSpec(shape=(11, 11), pixel_scale=-0.2)
    with pytest.raises(ValueError):
        PSFGridSpec(shape=(11, 11), pixel_scale=0.2, oversampling=0)
