"""Unit tests for emulynx.schema output assembly, truth map, blinding, and object_id."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.obstable.obs_table import ObsTable
from nested_pandas import NestedFrame

from emulynx.components import ComponentTable, build_component_table
from emulynx.exceptions import RegionBorderError
from emulynx.hats_io import objects_in_region_mask
from emulynx.pipeline_emulator import SceneExecutionResult
from emulynx.sampler import sky_to_tangent, tangent_to_sky
from emulynx.schema import (
    LIGHTCURVE_CORE_COLUMNS,
    OBJECT_CORE_COLUMNS,
    OBJECT_ID_MAX_ORDER,
    OBJECT_ID_ORDER_BITS,
    OBJECT_ID_PIXEL_BITS,
    OBJECT_ID_RANK_BITS,
    TRUTH_CORE_COLUMNS,
    assemble_region_output,
    decode_object_id,
    encode_object_id,
    in_rotated_stamp,
)
from emulynx.workspace import (
    ColumnSpec,
    DetectionRowRef,
    ObjectRowRef,
    SceneHistory,
    VisitContext,
    _PendingPayload,
)


def test_encode_decode_object_id_roundtrip_and_bounds() -> None:
    """encode_object_id / decode_object_id pack (order, pixel, rank) losslessly in signed int64."""
    assert OBJECT_ID_ORDER_BITS == 5
    assert OBJECT_ID_PIXEL_BITS == 34
    assert OBJECT_ID_RANK_BITS == 24
    assert OBJECT_ID_MAX_ORDER == 15

    cases = [
        (0, 0, 0),
        (0, 11, 12345),
        (10, 12 * (4**10) - 1, (1 << 24) - 1),
        (15, 12 * (4**15) - 1, (1 << 24) - 1),
    ]
    for order, pixel, rank in cases:
        oid = encode_object_id(order, pixel, rank)
        assert isinstance(oid, int)
        assert 0 <= oid < (1 << 63)
        assert decode_object_id(oid) == (order, pixel, rank)

    # Order / pixel / rank boundary rejections
    for args in [
        (-1, 0, 0),
        (16, 0, 0),
        (0, -1, 0),
        (0, 12, 0),
        (1, 48, 0),
        (0, 0, -1),
        (0, 0, 1 << 24),
        (True, 0, 0),
        (0, False, 0),
        (0, 0, True),
    ]:
        with pytest.raises((ValueError, TypeError)):
            encode_object_id(*args)  # type: ignore[arg-type]

    with pytest.raises((ValueError, TypeError)):
        decode_object_id(-1)
    with pytest.raises((ValueError, TypeError)):
        decode_object_id(True)  # type: ignore[arg-type]
    # Exceeds order 15 pixel count if manually crafted
    bad_oid = (16 << 58) | 0
    with pytest.raises(ValueError):
        decode_object_id(bad_oid)


def test_in_rotated_stamp_geometry_wraparound_and_pointing_tan() -> None:
    """in_rotated_stamp rotates offsets accurately at 0/45/90 deg, RA wraparound, and high Dec."""
    stamp_size = 50
    pixel_scale = 0.2  # half-width = 5.0 arcsec

    # Corner at (4.5, 4.5) arcsec: inside at 0 & 90 deg, outside at 45 deg (u = 4.5*sqrt(2) = 6.36 > 5)
    # Point at (0, 6.0) arcsec: outside at 0 deg (|v|=6 > 5), inside at 45 deg (|u|=|v|=4.24 <= 5)
    ra_pts, dec_pts = tangent_to_sky(
        np.array([4.5, 0.0, 0.0, 10.0]),
        np.array([4.5, 6.0, 0.0, 0.0]),
        180.0,
        0.0,
    )
    m0 = in_rotated_stamp(
        ra_pts, dec_pts, 180.0, 0.0, rotation_deg=0.0, stamp_size=stamp_size, pixel_scale=pixel_scale
    )
    m45 = in_rotated_stamp(
        ra_pts, dec_pts, 180.0, 0.0, rotation_deg=45.0, stamp_size=stamp_size, pixel_scale=pixel_scale
    )
    m90 = in_rotated_stamp(
        ra_pts, dec_pts, 180.0, 0.0, rotation_deg=90.0, stamp_size=stamp_size, pixel_scale=pixel_scale
    )
    np.testing.assert_array_equal(m0, np.array([True, False, True, False]))
    np.testing.assert_array_equal(m45, np.array([False, True, True, False]))
    np.testing.assert_array_equal(m90, np.array([True, False, True, False]))

    # RA=0/360 wraparound: 359.9995 and 0.0005 are 3.6 arcsec apart at dec=0 (< 5.0 arcsec half_w)
    m_wrap = in_rotated_stamp(
        np.array([359.9995, 0.003]),
        np.array([0.0, 0.0]),
        0.0005,
        0.0,
        rotation_deg=0.0,
        stamp_size=stamp_size,
        pixel_scale=pixel_scale,
    )
    np.testing.assert_array_equal(m_wrap, np.array([True, False]))

    # High-declination visit-pointing TAN frame (pointing_ra, pointing_dec) matches direct pointing projection
    pointing_ra, pointing_dec = 120.0, -85.0
    center_ra, center_dec = tangent_to_sky(
        3600.0, 1800.0, pointing_ra, pointing_dec
    )  # ~1.1 deg from pointing
    cx, cy = sky_to_tangent(float(center_ra), float(center_dec), pointing_ra, pointing_dec)
    rot_deg = 30.0
    theta = math.radians(rot_deg)
    # Place point at (u, v) = (4.8, 0.0) in visit-pointing rotated frame -> inside half_w = 5.0
    dx_in = 4.8 * math.cos(theta)
    dy_in = 4.8 * math.sin(theta)
    dx_out = 5.2 * math.cos(theta)
    dy_out = 5.2 * math.sin(theta)
    p_ra, p_dec = tangent_to_sky(
        np.array([float(cx) + dx_in, float(cx) + dx_out]),
        np.array([float(cy) + dy_in, float(cy) + dy_out]),
        pointing_ra,
        pointing_dec,
    )
    m_hi = in_rotated_stamp(
        p_ra,
        p_dec,
        float(center_ra),
        float(center_dec),
        rotation_deg=rot_deg,
        stamp_size=stamp_size,
        pixel_scale=pixel_scale,
        pointing_ra=pointing_ra,
        pointing_dec=pointing_dec,
    )
    np.testing.assert_array_equal(m_hi, np.array([True, False]))


def _local_obstable() -> ObsTable:
    """Return a 3-visit ObsTable centered near (180, 0) with non-zero field rotations."""
    seeing = np.array([0.7, 0.9, 0.8], dtype=np.float64)
    pixel_scale = 0.2
    psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2
    table = pd.DataFrame(
        {
            "ra": [180.0, 180.05, 179.95],
            "dec": [0.0, 0.05, -0.05],
            "time": [60000.0, 60001.0, 60002.0],
            "filter": ["r", "g", "i"],
            "seeing": seeing,
            "psf_footprint": psf_footprint,
            "rotation": [0.0, 45.0, 90.0],
        }
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="local_survey")


def test_canonical_schema_merge_precedence_nullable_arrow_and_empty_region(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Merge det+forced with detection precedence, nullable/Arrow list dtypes, and empty schema parity."""
    obstable = _local_obstable()
    # Two components in one scene: comp 0 at (180, 0) bright, comp 1 far away (180.02, 0) outside 51px stamp
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            },
            {
                "id": 1,
                "ra": 180.02,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 200.0, "survey_idx": 0, "obs_idx": 0},
                ],
            },
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    stamp_type = pa.list_(pa.float32(), 9)
    declared = (
        ColumnSpec("obj_tag", "object", str),
        ColumnSpec("score", "detection", np.float64),
        ColumnSpec("is_real", "detection", bool),
        ColumnSpec("stamp_id", "detection", np.int64),
        ColumnSpec("diff_stamp", "detection", stamp_type),
        ColumnSpec("stamp_id", "forced", pd.Int64Dtype()),
        ColumnSpec("diff_stamp", "forced", stamp_type),
        ColumnSpec(
            "band_updates",
            "nested",
            subcolumns={"obs_idx": np.int64, "filter": str, "flux_mean": np.float64},
        ),
    )

    history = SceneHistory()
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)
    objects_df = pd.DataFrame(
        {
            "scene_id": [0],
            "local_object_id": [0],
            "ra": [180.0],
            "dec": [0.0],
            "ra_err": [0.02],
            "dec_err": [0.02],
            "n_detections": [1],
            "first_mjd": [60000.0],
            "last_mjd": [60000.0],
            "obj_tag": ["bright"],
            "_secret_obj": [999],
            "undeclared_scratch": ["drop_me"],
        },
        index=[7],  # Non-contiguous index (Review Focus #4)
    )
    det_v0 = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [0],
            "ra": [180.0],
            "dec": [0.0],
            "flux": [105.0],
            "fluxerr": [10.0],
            "snr": [10.5],
            "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            "score": [0.95],
            "is_real": [True],
            "stamp_id": [1001],
            "diff_stamp": pd.Series(
                pa.array([[1.0] * 9], type=stamp_type),
                dtype=pd.ArrowDtype(stamp_type),
                index=[3],
            ),
            "_draw_cell_i": [12],
            "undeclared_det": [42],
        },
        index=[3],
    )
    forced_v0 = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [0],
            "local_object_id": [0],
            "obj_ra": [180.0001],
            "obj_dec": [0.0],
            "forced_flux": [98.0],
            "forced_fluxerr": [9.5],
            "stamp_id": [2001],  # Should lose to detection stamp_id 1001!
            "diff_stamp": pd.Series(
                pa.array([[2.0] * 9], type=stamp_type),
                dtype=pd.ArrowDtype(stamp_type),
                index=[11],
            ),
        },
        index=[11],
    )
    forced_v1 = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [1],
            "local_object_id": [0],
            "obj_ra": [180.0001],
            "obj_dec": [0.0],
            "forced_flux": [2.0],
            "forced_fluxerr": [9.5],
            "stamp_id": [2002],
            "diff_stamp": pd.Series(
                pa.array([[3.0] * 9], type=stamp_type),
                dtype=pd.ArrowDtype(stamp_type),
                index=[19],
            ),
        },
        index=[19],
    )
    history._append_visit(v0, det_v0, forced_v0, objects_df, scene_id=0)
    history._append_visit(v1, None, forced_v1, objects_df, scene_id=0)

    nested_chunk = pd.DataFrame(
        {
            "local_object_id": pd.array([0], dtype=np.int64),
            "obs_idx": pd.array([0], dtype=pd.Int64Dtype()),
            "filter": pd.array(["r"], dtype=pd.StringDtype()),
            "flux_mean": pd.array([105.0], dtype=np.float64),
        },
        index=[5],
    )
    payloads = [
        _PendingPayload(
            1, "det_stamps", DetectionRowRef(0, "stamp_id", 1001), "det_p0", 0, resolved_history_det_idx=0
        ),
        _PendingPayload(
            2, "forced_stamps", ObjectRowRef(0, obs_idx=0, skip_if_detected=True), "shadowed_p0", 1
        ),
        _PendingPayload(
            2, "forced_stamps", ObjectRowRef(0, obs_idx=1, skip_if_detected=True), "forced_p1", 2
        ),
    ]
    scene_res = SceneExecutionResult(
        scene_id=0,
        components=ct,
        objects=objects_df,
        detection_links=None,
        history=history,
        nested_rows={"band_updates": [nested_chunk]},
        deferred_payloads=payloads,
    )

    frame, stage_payloads = assemble_region_output(
        [scene_res],
        declared_columns=declared,
        obstable=obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=3,
    )

    assert isinstance(frame, NestedFrame)
    assert len(frame) == 1
    assert int(frame["object_id"].iloc[0]) == encode_object_id(0, 0, 0)

    # Canonical core columns present, internal _-columns and undeclared scratch columns stripped
    for col in OBJECT_CORE_COLUMNS:
        assert col in frame.columns
    assert "obj_tag" in frame.columns
    assert "_secret_obj" not in frame.columns
    assert "undeclared_scratch" not in frame.columns

    lc = frame["lightcurve"].iloc[0]
    for col in LIGHTCURVE_CORE_COLUMNS:
        assert col in lc.columns
    assert "_draw_cell_i" not in lc.columns
    assert "undeclared_det" not in lc.columns
    assert len(lc) == 2
    assert list(lc["obs_idx"]) == [0, 1]
    assert list(lc["detected"]) == [True, False]
    # Detection wins shared stage-added columns on merged visit 0!
    assert int(lc["stamp_id"].iloc[0]) == 1001
    assert int(lc["stamp_id"].iloc[1]) == 2002
    assert list(lc["diff_stamp"].iloc[0]) == [1.0] * 9
    assert list(lc["diff_stamp"].iloc[1]) == [3.0] * 9
    assert bool(lc["is_real"].iloc[0]) is True
    assert pd.isna(lc["is_real"].iloc[1])
    assert lc["forced_flux"].iloc[0] == pytest.approx(98.0)
    assert lc["flux"].iloc[0] == pytest.approx(105.0)
    assert pd.isna(lc["flux"].iloc[1])

    # Truth map includes ONLY component 0 (in-stamp & flux_perfect > 0); comp 1 is outside stamp!
    truth = frame["truth"].iloc[0]
    assert tuple(truth.columns) == TRUTH_CORE_COLUMNS
    assert list(truth["truth_id"]) == [0]

    # Stage-added nested column populated without local_object_id
    bu = frame["band_updates"].iloc[0]
    assert list(bu.columns) == ["obs_idx", "filter", "flux_mean"]
    assert len(bu) == 1 and int(bu["obs_idx"].iloc[0]) == 0

    # Deferred payloads: shadowed forced stamp at visit 0 dropped; det_p0 and forced_p1 survive!
    assert [p.payload for p in stage_payloads[1]] == ["det_p0"]
    assert [p.payload for p in stage_payloads[2]] == ["forced_p1"]
    assert stage_payloads[1][0].object_id == encode_object_id(0, 0, 0)

    # Blinding guarantee: dropping 'truth' removes all truth/internal fields everywhere
    blinded = frame.drop(columns=["truth"])
    forbidden = {"truth", "truth_id", "class_label", "group_id", "n_components", "component_count"}
    for col in blinded.columns:
        assert not col.startswith("_") and col not in forbidden
    for nested_name in ("lightcurve", "band_updates"):
        sub_cols = list(blinded[nested_name].nest.columns)
        for col in sub_cols:
            assert not col.startswith("_") and col not in forbidden

    # Empty region produces 0-row NestedFrame with identical schema across all nested tables!
    empty_frame, empty_payloads = assemble_region_output(
        [],
        declared_columns=declared,
        obstable=obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=3,
    )
    assert len(empty_frame) == 0
    assert list(empty_frame.columns) == list(frame.columns)
    for col_name in frame.columns:
        assert empty_frame[col_name].dtype == frame[col_name].dtype
    assert list(empty_frame["lightcurve"].nest.columns) == list(frame["lightcurve"].nest.columns)
    assert list(empty_frame["truth"].nest.columns) == list(frame["truth"].nest.columns)
    assert list(empty_frame["band_updates"].nest.columns) == list(frame["band_updates"].nest.columns)
    assert empty_payloads == [[], [], []]


def test_unassociated_promotion_detection_links_ranking_and_edge_cases(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Covers unassociated promotion, DRP detection_links, NaN det coords, duplicates, and zero-flux truth."""
    obstable = _local_obstable()
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 0.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)

    # (a) No AssociationStage -> each unassociated detection promoted to its own object;
    #     visit 0 has flux_perfect == 0.0 -> empty truth table (Review Focus #5)!
    hist_unassoc = SceneHistory()
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)
    hist_unassoc._append_visit(
        v0,
        pd.DataFrame({"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0], "snr": [6.0]}),
        None,
        None,
        scene_id=0,
    )
    hist_unassoc._append_visit(
        v1,
        pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0], "snr": [9.0]}),
        None,
        None,
        scene_id=0,
    )
    res_unassoc = SceneExecutionResult(
        scene_id=0,
        components=ct,
        objects=None,
        detection_links=None,
        history=hist_unassoc,
        nested_rows={},
        deferred_payloads=[
            _PendingPayload(1, "s", DetectionRowRef(1, "_k", 1), "p_promoted", 0, resolved_history_det_idx=1)
        ],
    )
    f_unassoc, p_unassoc = assemble_region_output(
        [res_unassoc],
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=(2, 5),
        n_stages=2,
    )
    assert len(f_unassoc) == 2
    assert list(f_unassoc["object_id"]) == [encode_object_id(2, 5, 0), encode_object_id(2, 5, 1)]
    assert len(f_unassoc["truth"].iloc[0]) == 0  # visit 0 had flux_perfect == 0.0
    assert list(f_unassoc["truth"].iloc[1]["truth_id"]) == [0]  # visit 1 had flux_perfect > 0.0
    assert p_unassoc[1][0].object_id == encode_object_id(2, 5, 1)

    # (b) Multi-block detection_links + NaN detection ra/dec fallback to (obj_ra, obj_dec) (Review Focus #2)
    hist_drp = SceneHistory()
    hist_drp._append_visit(
        v1,
        pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [np.nan], "dec": [np.nan], "snr": [10.0]}),
        None,
        None,
        scene_id=0,
    )
    drp_objects = pd.DataFrame(
        {
            "scene_id": [0],
            "local_object_id": [7],
            "ra": [180.0],
            "dec": [0.0],
            "ra_err": [0.01],
            "dec_err": [0.01],
            "n_detections": [1],
            "first_mjd": [60001.0],
            "last_mjd": [60001.0],
        }
    )
    drp_links = pd.DataFrame({"history_det_idx": [0], "local_object_id": [7]})
    res_drp = SceneExecutionResult(
        scene_id=0,
        components=ct,
        objects=drp_objects,
        detection_links=drp_links,
        history=hist_drp,
        nested_rows={},
        deferred_payloads=[
            _PendingPayload(1, "s", DetectionRowRef(1, "_k", 1), "p_drp", 0, resolved_history_det_idx=0)
        ],
    )
    f_drp, p_drp = assemble_region_output(
        [res_drp],
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=2,
    )
    assert len(f_drp) == 1
    assert list(f_drp["truth"].iloc[0]["truth_id"]) == [0]  # fallback to obj_ra/obj_dec succeeded
    assert p_drp[1][0].object_id == encode_object_id(0, 0, 0)
    assert "local_object_id" not in hist_drp.detections.columns  # cached history untouched
    # Also verify cached Int64 local_object_id column stays untouched when links populate it
    hist_drp_na = SceneHistory()
    hist_drp_na._append_visit(
        v1,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [1],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([pd.NA], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        None,
        scene_id=0,
    )
    assemble_region_output(
        [SceneExecutionResult(0, ct, drp_objects, drp_links, hist_drp_na, {}, [])],
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=2,
    )
    assert bool(hist_drp_na.detections["local_object_id"].isna().all())

    # Invalid detection_links rejected
    bad_links = pd.DataFrame({"history_det_idx": [0], "local_object_id": [999]})
    with pytest.raises(ValueError, match="local_object_id"):
        assemble_region_output(
            [
                SceneExecutionResult(
                    scene_id=0,
                    components=ct,
                    objects=drp_objects,
                    detection_links=bad_links,
                    history=hist_drp,
                    nested_rows={},
                    deferred_payloads=[],
                )
            ],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 0),
            n_stages=2,
        )

    # (c) Duplicate (local_object_id, obs_idx) within detections raises ValueError (Review Focus #2)
    hist_dup = SceneHistory()
    hist_dup._append_visit(
        v1,
        pd.DataFrame(
            {
                "scene_id": [0, 0],
                "obs_idx": [1, 1],
                "ra": [180.0, 180.0],
                "dec": [0.0, 0.0],
                "local_object_id": pd.array([7, 7], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        drp_objects,
        scene_id=0,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        assemble_region_output(
            [
                SceneExecutionResult(
                    scene_id=0,
                    components=ct,
                    objects=drp_objects,
                    detection_links=None,
                    history=hist_dup,
                    nested_rows={},
                    deferred_payloads=[],
                )
            ],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 0),
            n_stages=2,
        )

    # (d) Deterministic ranking independent of scene input order
    nf_a = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60005.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    nf_b = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 181.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    ct_a = build_component_table({"A": nf_a}, survey_idx=0)
    ct_b = build_component_table({"B": nf_b}, survey_idx=0)
    ha, hb = SceneHistory(), SceneHistory()
    ha._append_visit(
        VisitContext(0, 60005.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0]}),
        None,
        None,
        scene_id=0,
    )
    hb._append_visit(
        VisitContext(0, 60001.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame({"scene_id": [1], "obs_idx": [0], "ra": [181.0], "dec": [0.0]}),
        None,
        None,
        scene_id=1,
    )
    ra_scene = SceneExecutionResult(0, ct_a, None, None, ha, {}, [])
    rb_scene = SceneExecutionResult(1, ct_b, None, None, hb, {}, [])
    f1, _ = assemble_region_output(
        [ra_scene, rb_scene], declared_columns=(), obstable=obstable, stamp_size=51, region=(0, 0), n_stages=1
    )
    f2, _ = assemble_region_output(
        [rb_scene, ra_scene], declared_columns=(), obstable=obstable, stamp_size=51, region=(0, 0), n_stages=1
    )
    assert list(f1["first_mjd"]) == [60001.0, 60005.0]
    assert list(f2["first_mjd"]) == [60001.0, 60005.0]
    assert list(f1["ra"]) == list(f2["ra"]) == [181.0, 180.0]


def test_review_regressions_half_nan_forced_dups_strict_links_and_64bit_ints(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Cover atomic (ra, dec) fallback, forced duplicate rejection, strict link ints, and 64-bit ints."""
    obstable = _local_obstable()
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)
    objs = pd.DataFrame(
        {
            "scene_id": [3],
            "local_object_id": [7],
            "ra": [180.0],
            "dec": [0.0],
            "ra_err": [0.01],
            "dec_err": [0.01],
            "n_detections": [1],
            "first_mjd": [60000.0],
            "last_mjd": [60000.0],
        }
    )

    # 1. Half-NaN detection coordinates (180.1, NaN) and (NaN, 0.1) fall back atomically to (180.0, 0.0)
    for bad_ra, bad_dec in ((180.1, np.nan), (np.nan, 0.1)):
        hist_half = SceneHistory()
        hist_half._append_visit(
            v0,
            pd.DataFrame(
                {
                    "scene_id": [3],
                    "obs_idx": [0],
                    "ra": [bad_ra],
                    "dec": [bad_dec],
                    "local_object_id": pd.array([7], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs,
            scene_id=3,
        )
        f_half, _ = assemble_region_output(
            [SceneExecutionResult(3, ct, objs, None, hist_half, {}, [])],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 0),
            n_stages=1,
        )
        assert list(f_half["truth"].iloc[0]["truth_id"]) == [0]

    # 2. Duplicate (local_object_id, obs_idx) in forced rows names scene_id & local_object_id
    hist_fdup = SceneHistory()
    hist_fdup._append_visit(
        v0,
        None,
        pd.DataFrame(
            {
                "scene_id": [3, 3],
                "obs_idx": [0, 0],
                "local_object_id": [7, 7],
                "obj_ra": [180.0, 180.0],
                "obj_dec": [0.0, 0.0],
                "forced_flux": [10.0, 11.0],
                "forced_fluxerr": [2.0, 2.0],
            }
        ),
        objs,
        scene_id=3,
    )
    with pytest.raises(ValueError, match="scene_id=3.*local_object_id=7|local_object_id=7.*scene_id=3"):
        assemble_region_output(
            [SceneExecutionResult(3, ct, objs, None, hist_fdup, {}, [])],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 0),
            n_stages=1,
        )

    # 3. detection_links and detections.local_object_id reject non-int, bool, and overflowing UInt64
    hist_one = SceneHistory()
    hist_one._append_visit(
        v0,
        pd.DataFrame({"scene_id": [3], "obs_idx": [0], "ra": [180.0], "dec": [0.0]}),
        None,
        None,
        scene_id=3,
    )
    bad_links = pd.DataFrame({"history_det_idx": [-0.8], "local_object_id": [7.9]})
    with pytest.raises((ValueError, TypeError)):
        assemble_region_output(
            [SceneExecutionResult(3, ct, objs, bad_links, hist_one, {}, [])],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 0),
            n_stages=1,
        )
    for bad_oid_col in (
        pd.Series([True], dtype=bool),
        pd.array([(1 << 64) - 1], dtype=pd.UInt64Dtype()),
    ):
        hist_bad_oid = SceneHistory()
        hist_bad_oid._append_visit(
            v0,
            pd.DataFrame(
                {"scene_id": [3], "obs_idx": [0], "ra": [180.0], "dec": [0.0], "local_object_id": bad_oid_col}
            ),
            None,
            None,
            scene_id=3,
        )
        with pytest.raises(ValueError, match="local_object_id"):
            assemble_region_output(
                [SceneExecutionResult(3, ct, objs, None, hist_bad_oid, {}, [])],
                declared_columns=(),
                obstable=obstable,
                stamp_size=51,
                region=(0, 0),
                n_stages=1,
            )

    # in_rotated_stamp rejects boolean coordinates
    with pytest.raises(ValueError):
        in_rotated_stamp([True], [0.0], 1.0, 0.0, stamp_size=3, pixel_scale=0.2)
    with pytest.raises(ValueError):
        in_rotated_stamp([1.0], [0.0], True, 0.0, stamp_size=3, pixel_scale=0.2)  # type: ignore[arg-type]

    # 4. Lossless 64-bit signed & unsigned integer columns survive multi-visit history + schema assembly
    big_i64 = (1 << 60) + 1
    big_u64 = (1 << 63) + 1
    hist_big = SceneHistory()
    hist_big._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [3],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([7], dtype=pd.Int64Dtype()),
                "big_i": pd.Series([big_i64], dtype=np.int64),
                "big_u": pd.Series([big_u64], dtype=np.uint64),
            }
        ),
        None,
        objs,
        scene_id=3,
    )
    hist_big._append_visit(
        v1,
        pd.DataFrame(
            {
                "scene_id": [3],
                "obs_idx": [1],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([7], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        objs,
        scene_id=3,
    )
    f_big, _ = assemble_region_output(
        [SceneExecutionResult(3, ct, objs, None, hist_big, {}, [])],
        declared_columns=(
            ColumnSpec("big_i", "detection", np.int64),
            ColumnSpec("big_u", "detection", np.uint64),
        ),
        obstable=obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=1,
    )
    # Verify lossless Arrow int64/uint64 storage via .nest.to_flat() (nested-pandas iloc unboxes to float64)
    lc_flat = f_big["lightcurve"].nest.to_flat()
    assert int(lc_flat["big_i"].iloc[0]) == big_i64
    assert int(lc_flat["big_u"].iloc[0]) == big_u64
    assert pd.isna(lc_flat["big_i"].iloc[1])
    assert pd.isna(lc_flat["big_u"].iloc[1])


def test_assemble_region_output_border_filtering_and_payload_pruning(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Border filtering keeps only in-region objects, assigns contiguous ranks, and prunes payloads."""
    dec_edge = math.degrees(math.asin(2.0 / 3.0))
    ra_s0, dec_s0 = 0.0, dec_edge - 50.0 / 3600.0  # firmly inside (0, 4)
    ra_s1_comp, dec_s1_comp = 0.0, dec_edge - 2.0 / 3600.0  # inside (0, 4), 2" south of edge
    ra_s1_obj, dec_s1_obj = 0.0, dec_edge + 3.0 / 3600.0  # shifted 5" north into (0, 0)
    obstable = ObsTable(
        pd.DataFrame({"ra": [0.0], "dec": [dec_edge], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        survey_name="border_test",
    )

    nf0 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": ra_s0,
                "dec": dec_s0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0},
                ],
            }
        ]
    )
    nf1 = make_nested_frame(
        [
            {
                "id": 1,
                "ra": ra_s1_comp,
                "dec": dec_s1_comp,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 120.0, "survey_idx": 0, "obs_idx": 0},
                ],
            }
        ]
    )
    ct0 = build_component_table({"SNIa": nf0}, survey_idx=0)
    ct1 = build_component_table({"SNIa": nf1}, survey_idx=0)

    v0 = VisitContext(
        obs_idx=0, mjd=60000.0, filter="r", pixel_scale=0.2, rotation=0.0, psf_sigma=0.3, sigma_f=None
    )

    objs0 = pd.DataFrame(
        {
            "scene_id": [0],
            "local_object_id": [0],
            "ra": [ra_s0],
            "dec": [dec_s0],
            "ra_err": [0.02],
            "dec_err": [0.02],
            "n_detections": [1],
            "first_mjd": [60000.0],
            "last_mjd": [60000.0],
        }
    )
    hist0 = SceneHistory()
    hist0._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [ra_s0],
                "dec": [dec_s0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        objs0,
        scene_id=0,
    )
    payloads0 = [
        _PendingPayload(
            stage_index=1,
            stage_key="det",
            row_ref=DetectionRowRef(0, "obs_idx", 0),
            payload="s0_det",
            registration_seq=0,
            resolved_history_det_idx=0,
        ),
        _PendingPayload(
            stage_index=2,
            stage_key="obj",
            row_ref=ObjectRowRef(0, obs_idx=0),
            payload="s0_obj",
            registration_seq=1,
        ),
    ]

    objs1 = pd.DataFrame(
        {
            "scene_id": [1],
            "local_object_id": [0],
            "ra": [ra_s1_obj],
            "dec": [dec_s1_obj],
            "ra_err": [0.02],
            "dec_err": [0.02],
            "n_detections": [1],
            "first_mjd": [60000.0],
            "last_mjd": [60000.0],
        }
    )
    hist1 = SceneHistory()
    hist1._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [1],
                "obs_idx": [0],
                "ra": [ra_s1_obj],
                "dec": [dec_s1_obj],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        objs1,
        scene_id=1,
    )
    payloads1 = [
        _PendingPayload(
            stage_index=1,
            stage_key="det",
            row_ref=DetectionRowRef(0, "obs_idx", 0),
            payload="s1_det",
            registration_seq=0,
            resolved_history_det_idx=0,
        ),
        _PendingPayload(
            stage_index=2,
            stage_key="obj",
            row_ref=ObjectRowRef(0, obs_idx=0),
            payload="s1_obj",
            registration_seq=1,
        ),
    ]

    scene_results = [
        SceneExecutionResult(0, ct0, objs0, None, hist0, {}, payloads0),
        SceneExecutionResult(1, ct1, objs1, None, hist1, {}, payloads1),
    ]

    # Region (0, 4) keeps ONLY Scene 0 and its payloads; Scene 1 + payloads are pruned.
    f4, p4 = assemble_region_output(
        scene_results,
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=(0, 4),
        n_stages=3,
        margin=10.0,
    )
    assert len(f4) == 1
    assert int(f4["object_id"].iloc[0]) == encode_object_id(0, 4, 0)
    assert float(f4["dec"].iloc[0]) == pytest.approx(dec_s0)
    assert [rp.payload for rp in p4[1]] == ["s0_det"]
    assert [rp.payload for rp in p4[2]] == ["s0_obj"]

    # Region (0, 0) on the exact same scene_results keeps ONLY Scene 1 and its payloads.
    f0, p0 = assemble_region_output(
        scene_results,
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=(0, 0),
        n_stages=3,
        margin=10.0,
    )
    assert len(f0) == 1
    assert int(f0["object_id"].iloc[0]) == encode_object_id(0, 0, 0)
    assert float(f0["dec"].iloc[0]) == pytest.approx(dec_s1_obj)
    assert [rp.payload for rp in p0[1]] == ["s1_det"]
    assert [rp.payload for rp in p0[2]] == ["s1_obj"]


def test_assemble_region_output_border_errors_and_boundary_tolerance(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Out-of-margin, invalid-coord, and 0-component objects raise RegionBorderError; exact bounds pass."""
    obstable = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0, 45.5, 0.0, 14.35],
                "dec": [0.0, 0.0, 89.5, 27.0],
                "time": [60000.0, 60001.0, 60002.0, 60003.0],
                "filter": ["r", "r", "r", "r"],
            }
        ),
        pixel_scale=0.2,
        survey_name="border_err_test",
    )

    def _single_scene(
        comp_ra: float,
        comp_dec: float,
        obj_ra: float,
        obj_dec: float,
        *,
        obs_idx: int = 0,
        promoted: bool = False,
    ) -> SceneExecutionResult:
        mjd_val = 60000.0 + float(obs_idx)
        v_ctx = VisitContext(
            obs_idx=obs_idx,
            mjd=mjd_val,
            filter="r",
            pixel_scale=0.2,
            rotation=0.0,
            psf_sigma=0.3,
            sigma_f=None,
        )
        nf = make_nested_frame(
            [
                {
                    "id": 0,
                    "ra": comp_ra,
                    "dec": comp_dec,
                    "lightcurve": [
                        {
                            "mjd": mjd_val,
                            "filter": "r",
                            "flux_perfect": 100.0,
                            "survey_idx": 0,
                            "obs_idx": obs_idx,
                        },
                    ],
                }
            ]
        )
        ct = build_component_table({"SNIa": nf}, survey_idx=0)
        hist = SceneHistory()
        if promoted:
            hist._append_visit(
                v_ctx,
                pd.DataFrame({"scene_id": [0], "obs_idx": [obs_idx], "ra": [obj_ra], "dec": [obj_dec]}),
                None,
                None,
                scene_id=0,
            )
            return SceneExecutionResult(0, ct, None, None, hist, {}, [])
        objs = pd.DataFrame(
            {
                "scene_id": [0],
                "local_object_id": [0],
                "ra": [obj_ra],
                "dec": [obj_dec],
                "ra_err": [0.02],
                "dec_err": [0.02],
                "n_detections": [1],
                "first_mjd": [mjd_val],
                "last_mjd": [mjd_val],
            }
        )
        hist._append_visit(
            v_ctx,
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [obs_idx],
                    "ra": [obj_ra],
                    "dec": [obj_dec],
                    "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs,
            scene_id=0,
        )
        return SceneExecutionResult(0, ct, objs, None, hist, {}, [])

    # 1. Explicit object shifted 10.5" > margin=10.0" raises RegionBorderError (even if inside region).
    with pytest.raises(RegionBorderError, match="margin"):
        assemble_region_output(
            [_single_scene(180.0, 0.0, 180.0 + 10.5 / 3600.0, 0.0, obs_idx=0)],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 6),
            n_stages=1,
            margin=10.0,
        )

    # 2. Promoted unassociated detection shifted 10.5" > margin=10.0" raises RegionBorderError.
    with pytest.raises(RegionBorderError, match="margin"):
        assemble_region_output(
            [_single_scene(180.0, 0.0, 180.0 + 10.5 / 3600.0, 0.0, obs_idx=0, promoted=True)],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 6),
            n_stages=1,
            margin=10.0,
        )

    # 3. Non-finite coordinates and |dec| > 90 raise RegionBorderError.
    for bad_ra, bad_dec in ((float("nan"), 0.0), (0.0, float("inf")), (180.0, 90.5), (180.0, -90.5)):
        with pytest.raises(RegionBorderError):
            assemble_region_output(
                [_single_scene(180.0, 0.0, bad_ra, bad_dec, obs_idx=0)],
                declared_columns=(),
                obstable=obstable,
                stamp_size=51,
                region=(0, 6),
                n_stages=1,
                margin=10.0,
            )

    # 4. Object in a 0-component scene raises RegionBorderError.
    empty_ct = ComponentTable(
        survey_idx=0,
        components=build_component_table(
            {"SNIa": make_nested_frame([{"id": 0, "ra": 0.0, "dec": 0.0, "lightcurve": []}])}, survey_idx=0
        ).components,
        observations=build_component_table(
            {"SNIa": make_nested_frame([{"id": 0, "ra": 0.0, "dec": 0.0, "lightcurve": []}])}, survey_idx=0
        ).observations,
        params={},
    )
    sr_zero_comp = _single_scene(180.0, 0.0, 180.0, 0.0, obs_idx=0)
    sr_zero_comp = SceneExecutionResult(0, empty_ct, sr_zero_comp.objects, None, sr_zero_comp.history, {}, [])
    with pytest.raises(RegionBorderError):
        assemble_region_output(
            [sr_zero_comp],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 6),
            n_stages=1,
            margin=10.0,
        )

    # 5. Exact float-boundary displacement: (45, 0) -> (46, 0) passes at margin=3600.0".
    f_1deg, _ = assemble_region_output(
        [_single_scene(45.0, 0.0, 46.0, 0.0, obs_idx=1)],
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=(0, 5),
        n_stages=1,
        margin=3600.0,
    )
    assert len(f_1deg) == 1

    # 6. Review Focus #2: margin=0.0 passes exact pole equivalence (0, 90) -> (90, 90), rejects tiny shift.
    pole_reg = (0, 0)
    assert objects_in_region_mask(np.array([0.0]), np.array([90.0]), pole_reg).tolist() == [True]
    f_pole, _ = assemble_region_output(
        [_single_scene(0.0, 90.0, 90.0, 90.0, obs_idx=2)],
        declared_columns=(),
        obstable=obstable,
        stamp_size=51,
        region=pole_reg,
        n_stages=1,
        margin=0.0,
    )
    assert len(f_pole) == 1

    with pytest.raises(RegionBorderError):
        assemble_region_output(
            [_single_scene(180.0, 0.0, 180.0 + 1e-4 / 3600.0, 0.0, obs_idx=0)],
            declared_columns=(),
            obstable=obstable,
            stamp_size=51,
            region=(0, 6),
            n_stages=1,
            margin=0.0,
        )

    # 6b. Zero-margin 1-ULP HEALPix edge-straddling coordinates must raise RegionBorderError
    # (never silently drop via float64 unit-vector rounding to 0.0") for both associated and promoted objects.
    edge_ra = 14.358816976731843
    comp_edge_dec = 26.99697466930222
    obj_edge_dec = 26.996974669302222
    assert objects_in_region_mask(np.array([edge_ra]), np.array([comp_edge_dec]), (0, 4)).tolist() == [True]
    assert objects_in_region_mask(np.array([edge_ra]), np.array([obj_edge_dec]), (0, 0)).tolist() == [True]
    for promoted_flag in (False, True):
        with pytest.raises(RegionBorderError, match="margin=0.0"):
            assemble_region_output(
                [
                    _single_scene(
                        edge_ra, comp_edge_dec, edge_ra, obj_edge_dec, obs_idx=3, promoted=promoted_flag
                    )
                ],
                declared_columns=(),
                obstable=obstable,
                stamp_size=51,
                region=(0, 4),
                n_stages=1,
                margin=0.0,
            )

    # 7. Invalid margin argument raises ValueError.
    for bad_margin in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="margin"):
            assemble_region_output(
                [],
                declared_columns=(),
                obstable=obstable,
                stamp_size=51,
                region=(0, 0),
                n_stages=1,
                margin=bad_margin,  # type: ignore[arg-type]
            )
