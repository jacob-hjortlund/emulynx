"""Tests for ``emulynx.images.Cutouts`` configuration, metadata, and box/codec helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import emulynx.images as images
from emulynx.exceptions import CompatibilityError
from emulynx.images import ImagePlane
from emulynx.images._stamp_format import (
    CompactStampPayload,
    decode_flux_plane,
    decode_var_plane,
)
from emulynx.images.cutouts import (
    Cutouts,
    _extract_compact_cutout,
    _resolve_cutout_size,
)
from emulynx.workspace import ColumnSpec


def _make_plane(
    shape: tuple[int, int],
    *,
    offset: float,
    var_value: float,
    bg_variance: float | None,
    valid_bounds: tuple[int, int, int, int] | None = None,
    rotation: float = 23.5,
    origin_i: int = 12,
    origin_j: int = -7,
) -> ImagePlane:
    """Build a synthetic ``ImagePlane`` with distinct coordinate-encoded pixel values."""
    ny, nx = shape
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    data = offset + 100.0 * jj + ii
    variance = np.full(shape, var_value, dtype=np.float64)
    return ImagePlane(
        data=data,
        variance=variance,
        ra0=180.0,
        dec0=-30.0,
        rotation=rotation,
        pixel_scale=0.2,
        origin_i=origin_i,
        origin_j=origin_j,
        bg_variance=bg_variance,
        valid_bounds=valid_bounds,
    )


def test_cutouts_configuration_metadata_and_validation(make_survey_info: Any) -> None:
    """Verify Cutouts config properties, Stage metadata, lazy export, and input validation."""
    assert "Cutouts" in images.__all__
    assert images.Cutouts is Cutouts

    fixed = Cutouts(min_cutout_size=51, max_cutout_size=51, size_col=None)
    assert fixed.requires_output_path is True
    assert fixed.params == {}
    assert fixed.min_cutout_size == 51
    assert fixed.max_cutout_size == 51
    assert fixed.size_col is None
    assert fixed.include_forced is False
    assert fixed.forced_cutout_size == 51
    assert fixed.quantization_divisor == 16.0
    assert fixed.compact_variance is True
    assert fixed.required_image_cutout_size(stamp_size=51) == 51
    assert fixed.reads == (
        "detections",
        "psf",
        "template",
        "science_image",
        "warped_template",
        "difference_image",
    )
    assert "forced" not in fixed.reads
    assert fixed.writes == ("detections",)
    assert fixed.reads_columns == {}
    assert fixed.columns == (
        ColumnSpec("stamp_id", "detection", pd.Int64Dtype()),
        ColumnSpec("cutout_size", "detection", pd.Int16Dtype()),
    )

    with pytest.raises(CompatibilityError, match="requires output_path"):
        fixed.check_compatibility(make_survey_info(), output_path=None)

    variable = Cutouts(
        min_cutout_size=30,
        max_cutout_size=102,
        size_col="bbox_size",
        include_forced=True,
        forced_cutout_size=51,
        quantization_divisor=None,
        compact_variance=False,
    )
    assert variable.min_cutout_size == 30
    assert variable.max_cutout_size == 102
    assert variable.size_col == "bbox_size"
    assert variable.include_forced is True
    assert variable.forced_cutout_size == 51
    assert variable.quantization_divisor is None
    assert variable.compact_variance is False
    assert variable.required_image_cutout_size(stamp_size=51) == 102
    assert "forced" in variable.reads
    assert variable.writes == ("detections", "forced")
    assert set(variable.reads_columns["detections"]) == {"bbox_size", "local_object_id"}
    assert variable.reads_columns["forced"] == ("local_object_id", "obj_ra", "obj_dec")
    assert variable.columns == (
        ColumnSpec("stamp_id", "detection", pd.Int64Dtype()),
        ColumnSpec("cutout_size", "detection", pd.Int16Dtype()),
        ColumnSpec("stamp_id", "forced", pd.Int64Dtype()),
        ColumnSpec("cutout_size", "forced", pd.Int16Dtype()),
    )

    # forced_cutout_size defaults to min_cutout_size; required_image_cutout_size respects it only if enabled.
    forced_larger = Cutouts(
        min_cutout_size=30,
        max_cutout_size=51,
        size_col="bbox_size",
        include_forced=True,
        forced_cutout_size=75,
    )
    assert forced_larger.required_image_cutout_size(stamp_size=51) == 75
    forced_off = Cutouts(
        min_cutout_size=30,
        max_cutout_size=51,
        size_col="bbox_size",
        include_forced=False,
        forced_cutout_size=75,
    )
    assert forced_off.required_image_cutout_size(stamp_size=51) == 51
    assert Cutouts(min_cutout_size=30, max_cutout_size=102, size_col="bbox_size").forced_cutout_size == 30


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"min_cutout_size": 60, "max_cutout_size": 50, "size_col": "bbox_size"}, ValueError),
        ({"min_cutout_size": 0, "max_cutout_size": 50, "size_col": "bbox_size"}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 32768, "size_col": "bbox_size"}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 50, "size_col": None}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "forced_cutout_size": 0}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "forced_cutout_size": 32768}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "quantization_divisor": 0.0}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "quantization_divisor": -4.0}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "quantization_divisor": float("nan")}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "quantization_divisor": float("inf")}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "quantization_divisor": True}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "include_forced": 1}, TypeError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "compact_variance": "yes"}, TypeError),
        ({"min_cutout_size": True, "max_cutout_size": 30}, TypeError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "size_col": ""}, ValueError),
        ({"min_cutout_size": 30, "max_cutout_size": 30, "size_col": "   "}, ValueError),
    ],
)
def test_cutouts_validation_rejects_invalid_args(kwargs: dict[str, Any], exc_type: type[Exception]) -> None:
    """Reject invalid bounds, types, quantization divisors, and empty size_col values."""
    with pytest.raises(exc_type):
        Cutouts(**kwargs)


@pytest.mark.parametrize(
    ("raw_size", "expected"),
    [
        (18, 30),
        (30, 30),
        (44, 44),
        (51, 51),
        (150, 102),
        (44.0, 44),
        (pd.NA, 30),
        (np.nan, 30),
        (float("inf"), 30),
        (None, 30),
    ],
)
def test_resolve_cutout_size_clamps_without_odd_parity_forcing(raw_size: Any, expected: int) -> None:
    """Clamp finite cutout widths to [30, 102] without forcing odd parity; fallback on missing."""
    assert _resolve_cutout_size(raw_size, min_cutout_size=30, max_cutout_size=102) == expected


def test_resolve_cutout_size_rejects_bool() -> None:
    """Reject boolean scalars in size_col."""
    with pytest.raises(TypeError, match="numeric"):
        _resolve_cutout_size(True, min_cutout_size=30, max_cutout_size=102)


@pytest.mark.parametrize(
    ("cutout_size", "expected_min", "expected_crpix"),
    [
        (30, 36, 15.0),
        (51, 25, 26.0),
    ],
)
def test_extract_compact_cutout_centering_and_payload_roundtrip(
    cutout_size: int, expected_min: int, expected_crpix: float
) -> None:
    """Verify exact Box2I centering, 1-based CRPIX, local TAN CD, and lossless float32 roundtrip."""
    shape = (100, 100)
    sci = _make_plane(shape, offset=10000.0, var_value=4.0, bg_variance=4.0)
    tmpl = _make_plane(shape, offset=20000.0, var_value=0.0, bg_variance=0.0)
    diff = _make_plane(shape, offset=-5000.0, var_value=9.0, bg_variance=9.0)
    psf_bytes = np.eye(3, dtype="<f4").tobytes()

    payload = _extract_compact_cutout(
        sci,
        tmpl,
        diff,
        x_c=50.0,
        y_c=50.0,
        cutout_size=cutout_size,
        stamp_id=12345,
        obs_idx=7,
        is_detection=True,
        science_psf_size=3,
        science_psf_bytes=psf_bytes,
        template_psf_size=3,
        template_psf_bytes=psf_bytes,
        quantization_divisor=None,
        compact_variance=False,
    )
    assert isinstance(payload, CompactStampPayload)
    assert payload.stamp_id == 12345
    assert payload.obs_idx == 7
    assert payload.is_detection is True
    assert payload.cutout_size == cutout_size
    assert payload.crpix_x == expected_crpix
    assert payload.crpix_y == expected_crpix

    ra_exp, dec_exp = diff.pixel_to_sky(50.0, 50.0)
    cd_exp = diff.local_tan_cd(50.0, 50.0)
    assert payload.ra == float(ra_exp)
    assert payload.dec == float(dec_exp)
    np.testing.assert_array_equal(
        np.array([[payload.cd11, payload.cd12], [payload.cd21, payload.cd22]]), cd_exp
    )
    assert payload.rotpa == diff.rotation
    assert payload.science_psf_size == 3 and payload.science_psf_bytes == psf_bytes
    assert payload.template_psf_size == 3 and payload.template_psf_bytes == psf_bytes

    sl = slice(expected_min, expected_min + cutout_size)
    np.testing.assert_array_equal(
        decode_flux_plane(payload.science_flux, cutout_size, float(payload.science_flux_scale), "float32"),
        sci.data[sl, sl].astype(np.float32),
    )
    np.testing.assert_array_equal(
        decode_flux_plane(payload.template_flux, cutout_size, float(payload.template_flux_scale), "float32"),
        tmpl.data[sl, sl].astype(np.float32),
    )
    np.testing.assert_array_equal(
        decode_flux_plane(payload.diff_flux, cutout_size, float(payload.diff_flux_scale), "float32"),
        diff.data[sl, sl].astype(np.float32),
    )
    np.testing.assert_array_equal(
        decode_var_plane(payload.science_var, cutout_size, float(payload.science_var_scale), "float32"),
        np.full((cutout_size, cutout_size), 4.0, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        decode_var_plane(payload.template_var, cutout_size, float(payload.template_var_scale), "float32"),
        np.zeros((cutout_size, cutout_size), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        decode_var_plane(payload.diff_var, cutout_size, float(payload.diff_var_scale), "float32"),
        np.full((cutout_size, cutout_size), 9.0, dtype=np.float32),
    )

    # Also verify compact int16/float16 encoding preserves zero-variance template and error bounds.
    compact = _extract_compact_cutout(
        sci,
        tmpl,
        diff,
        x_c=50.0,
        y_c=50.0,
        cutout_size=cutout_size,
        stamp_id=12345,
        obs_idx=7,
        is_detection=True,
        science_psf_size=3,
        science_psf_bytes=psf_bytes,
        template_psf_size=3,
        template_psf_bytes=psf_bytes,
        quantization_divisor=16.0,
        compact_variance=True,
    )
    assert compact is not None
    assert compact.template_var_scale == np.float32(0.0)
    dec_diff = decode_flux_plane(compact.diff_flux, cutout_size, float(compact.diff_flux_scale), "int16")
    max_err = float(np.max(np.abs(dec_diff - diff.data[sl, sl])))
    assert max_err <= 0.5 * float(compact.diff_flux_scale) + 1e-6 * float(np.max(np.abs(diff.data[sl, sl])))
    assert np.all(
        decode_var_plane(compact.template_var, cutout_size, float(compact.template_var_scale), "float16")
        == 0.0
    )


@pytest.mark.parametrize(
    ("x_c", "y_c"),
    [
        (29.0, 50.0),  # i_min = 15 < 16 (left edge 1 px out)
        (60.0, 50.0),  # i_max = 76 > 75 (right edge 1 px out)
        (50.0, 29.0),  # j_min = 15 < 16 (bottom edge 1 px out)
        (50.0, 60.0),  # j_max = 76 > 75 (top edge 1 px out)
    ],
)
def test_extract_compact_cutout_returns_none_outside_valid_slices(x_c: float, y_c: float) -> None:
    """Return None when any side of the cutout extends 1 px outside diff_plane.valid_slices."""
    vb = (16, 75, 16, 75)
    sci = _make_plane((100, 100), offset=0.0, var_value=1.0, bg_variance=1.0, valid_bounds=vb)
    tmpl = _make_plane((100, 100), offset=0.0, var_value=1.0, bg_variance=1.0, valid_bounds=vb)
    diff = _make_plane((100, 100), offset=0.0, var_value=1.0, bg_variance=1.0, valid_bounds=vb)
    psf_bytes = np.ones((1, 1), dtype="<f4").tobytes()

    assert (
        _extract_compact_cutout(
            sci,
            tmpl,
            diff,
            x_c=x_c,
            y_c=y_c,
            cutout_size=30,
            stamp_id=1,
            obs_idx=0,
            is_detection=False,
            science_psf_size=1,
            science_psf_bytes=psf_bytes,
            template_psf_size=1,
            template_psf_bytes=psf_bytes,
            quantization_divisor=16.0,
            compact_variance=True,
        )
        is None
    )


def test_extract_compact_cutout_accepts_exact_valid_boundary_and_rejects_missing_variance() -> None:
    """Succeed when box sits flush inside valid_slices; reject planes missing variance."""
    vb = (16, 76, 16, 76)
    sci = _make_plane((100, 100), offset=0.0, var_value=1.0, bg_variance=None, valid_bounds=vb)
    tmpl = _make_plane((100, 100), offset=0.0, var_value=1.0, bg_variance=None, valid_bounds=vb)
    diff = _make_plane((100, 100), offset=0.0, var_value=1.0, bg_variance=None, valid_bounds=vb)
    psf_bytes = np.ones((1, 1), dtype="<f4").tobytes()

    # For W=30 at x_c=30.0, y_c=30.0: i_min=16, i_max=46; at x_c=60.0, i_min=46, i_max=76.
    assert (
        _extract_compact_cutout(
            sci,
            tmpl,
            diff,
            x_c=60.0,
            y_c=60.0,
            cutout_size=30,
            stamp_id=2,
            obs_idx=0,
            is_detection=True,
            science_psf_size=1,
            science_psf_bytes=psf_bytes,
            template_psf_size=1,
            template_psf_bytes=psf_bytes,
            quantization_divisor=16.0,
            compact_variance=True,
        )
        is not None
    )

    no_var = ImagePlane(
        data=np.zeros((100, 100), dtype=np.float64),
        variance=None,
        ra0=180.0,
        dec0=0.0,
        rotation=0.0,
        pixel_scale=0.2,
        origin_i=0,
        origin_j=0,
        valid_bounds=vb,
    )
    with pytest.raises(ValueError, match="variance"):
        _extract_compact_cutout(
            no_var,
            tmpl,
            diff,
            x_c=50.0,
            y_c=50.0,
            cutout_size=30,
            stamp_id=3,
            obs_idx=0,
            is_detection=True,
            science_psf_size=1,
            science_psf_bytes=psf_bytes,
            template_psf_size=1,
            template_psf_bytes=psf_bytes,
            quantization_divisor=16.0,
            compact_variance=True,
        )
