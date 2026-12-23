"""Unit tests for emulynx.schema output assembly, truth map, blinding, and object_id."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

import emulynx.schema as schema_mod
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
    _to_pa_array,
    assemble_region_output,
    decode_object_id,
    encode_object_id,
    in_rotated_stamp,
)
from emulynx.workspace import (
    ColumnSpec,
    DetectionRowRef,
    ObjectRowRef,
    ResolvedPayload,
    SceneHistory,
    VisitContext,
    _PendingPayload,
    coerce_column_to_dtype,
)


def _assemble(
    scene_results: Sequence[SceneExecutionResult],
    obstable: ObsTable,
    *,
    declared_columns: Sequence[ColumnSpec] = (),
    stamp_size: int = 51,
    region: tuple[int, int] = (0, 0),
    n_stages: int = 1,
    margin: float | None = None,
) -> tuple[NestedFrame, list[list[ResolvedPayload]]]:
    """Invoke ``assemble_region_output`` with compact test defaults."""
    return assemble_region_output(
        scene_results,
        declared_columns=declared_columns,
        obstable=obstable,
        stamp_size=stamp_size,
        region=region,
        n_stages=n_stages,
        margin=margin,
    )


def _make_obj_df(
    *,
    scene_id: int = 0,
    local_object_id: int = 0,
    ra: float = 180.0,
    dec: float = 0.0,
    first_mjd: float = 60000.0,
    index: list[int] | None = None,
    **extra: Any,
) -> pd.DataFrame:
    """Build a single-row canonical ``objects`` DataFrame for schema tests."""
    data: dict[str, Any] = {
        "scene_id": [scene_id],
        "local_object_id": [local_object_id],
        "ra": [ra],
        "dec": [dec],
        "ra_err": [0.02],
        "dec_err": [0.02],
        "n_detections": [1],
        "first_mjd": [first_mjd],
        "last_mjd": [first_mjd],
        **extra,
    }
    return pd.DataFrame(data, index=index)


def test_encode_decode_object_id_roundtrip_and_bounds() -> None:
    """encode_object_id / decode_object_id pack (order, pixel, rank) losslessly in signed int64."""
    assert (OBJECT_ID_ORDER_BITS, OBJECT_ID_PIXEL_BITS, OBJECT_ID_RANK_BITS, OBJECT_ID_MAX_ORDER) == (
        5,
        34,
        24,
        15,
    )
    for order, pixel, rank in (
        (0, 0, 0),
        (0, 11, 12345),
        (10, 12 * (4**10) - 1, (1 << 24) - 1),
        (15, 12 * (4**15) - 1, (1 << 24) - 1),
    ):
        oid = encode_object_id(order, pixel, rank)
        assert isinstance(oid, int) and 0 <= oid < (1 << 63)
        assert decode_object_id(oid) == (order, pixel, rank)

    for args in (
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
    ):
        with pytest.raises((ValueError, TypeError)):
            encode_object_id(*args)  # type: ignore[arg-type]

    for bad_oid in (-1, True, 16 << 58):
        with pytest.raises((ValueError, TypeError)):
            decode_object_id(bad_oid)  # type: ignore[arg-type]


def test_in_rotated_stamp_geometry_wraparound_and_pointing_tan() -> None:
    """in_rotated_stamp rotates offsets accurately at 0/45/90 deg, RA wraparound, and high Dec."""
    stamp_size, pixel_scale = 50, 0.2  # half-width = 5.0 arcsec
    ra_pts, dec_pts = tangent_to_sky(
        np.array([4.5, 0.0, 0.0, 10.0]), np.array([4.5, 6.0, 0.0, 0.0]), 180.0, 0.0
    )
    np.testing.assert_array_equal(
        in_rotated_stamp(
            ra_pts, dec_pts, 180.0, 0.0, rotation_deg=0.0, stamp_size=stamp_size, pixel_scale=pixel_scale
        ),
        np.array([True, False, True, False]),
    )
    np.testing.assert_array_equal(
        in_rotated_stamp(
            ra_pts, dec_pts, 180.0, 0.0, rotation_deg=45.0, stamp_size=stamp_size, pixel_scale=pixel_scale
        ),
        np.array([False, True, True, False]),
    )
    np.testing.assert_array_equal(
        in_rotated_stamp(
            ra_pts, dec_pts, 180.0, 0.0, rotation_deg=90.0, stamp_size=stamp_size, pixel_scale=pixel_scale
        ),
        np.array([True, False, True, False]),
    )

    # RA=0/360 wraparound
    np.testing.assert_array_equal(
        in_rotated_stamp(
            np.array([359.9995, 0.003]),
            np.array([0.0, 0.0]),
            0.0005,
            0.0,
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
        ),
        np.array([True, False]),
    )

    # Asymmetric 30 deg / 60 deg / -30 deg East-of-North containment oracle:
    # (x_f = x_E cos(theta) - y_N sin(theta), y_f = x_E sin(theta) + y_N cos(theta))
    asym_ra, asym_dec = tangent_to_sky(
        np.array([5.2, 5.2, 2.0, 2.0]), np.array([2.0, -2.0, 5.2, -5.2]), 180.0, 0.0
    )
    for rot_asym, expected_mask in (
        (0.0, [False, False, False, False]),
        (30.0, [True, False, False, True]),
        (60.0, [False, True, True, False]),
        (-30.0, [False, True, True, False]),
    ):
        np.testing.assert_array_equal(
            in_rotated_stamp(
                asym_ra,
                asym_dec,
                180.0,
                0.0,
                rotation_deg=rot_asym,
                stamp_size=stamp_size,
                pixel_scale=pixel_scale,
            ),
            np.array(expected_mask),
        )

    # High-declination visit-pointing TAN frame (+u axis points along (cos(theta), -sin(theta)))
    pointing_ra, pointing_dec, rot_deg = 120.0, -85.0, 30.0
    center_ra, center_dec = tangent_to_sky(3600.0, 1800.0, pointing_ra, pointing_dec)
    cx, cy = sky_to_tangent(float(center_ra), float(center_dec), pointing_ra, pointing_dec)
    theta = math.radians(rot_deg)
    p_ra, p_dec = tangent_to_sky(
        np.array([float(cx) + 4.8 * math.cos(theta), float(cx) + 5.2 * math.cos(theta)]),
        np.array([float(cy) - 4.8 * math.sin(theta), float(cy) - 5.2 * math.sin(theta)]),
        pointing_ra,
        pointing_dec,
    )
    np.testing.assert_array_equal(
        in_rotated_stamp(
            p_ra,
            p_dec,
            float(center_ra),
            float(center_dec),
            rotation_deg=rot_deg,
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
            pointing_ra=pointing_ra,
            pointing_dec=pointing_dec,
        ),
        np.array([True, False]),
    )

    with pytest.raises(ValueError):
        in_rotated_stamp([True], [0.0], 1.0, 0.0, stamp_size=3, pixel_scale=0.2)
    with pytest.raises(ValueError):
        in_rotated_stamp([1.0], [0.0], True, 0.0, stamp_size=3, pixel_scale=0.2)  # type: ignore[arg-type]


def test_canonical_schema_merge_precedence_nullable_arrow_64bit_and_empty_region(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """Merge det+forced with precedence, nullable/Arrow/64-bit dtypes, blinding, and empty parity."""
    obstable = make_survey_info(
        "local_survey", n_visits=3, filters=("r", "g", "i"), rotation=(0.0, 45.0, 90.0)
    ).obstable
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
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 200.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    stamp_type = pa.list_(pa.float32(), 9)
    big_i64, big_u64 = (1 << 60) + 1, (1 << 63) + 1
    declared = (
        ColumnSpec("obj_tag", "object", str),
        ColumnSpec("score", "detection", np.float64),
        ColumnSpec("is_real", "detection", bool),
        ColumnSpec("big_i", "detection", np.int64),
        ColumnSpec("big_u", "detection", np.uint64),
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
    objects_df = _make_obj_df(
        index=[7], obj_tag=["bright"], _secret_obj=[999], undeclared_scratch=["drop_me"]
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
            "big_i": pd.Series([big_i64], dtype=np.int64, index=[3]),
            "big_u": pd.Series([big_u64], dtype=np.uint64, index=[3]),
            "stamp_id": [1001],
            "diff_stamp": pd.Series(
                pa.array([[1.0] * 9], type=stamp_type), dtype=pd.ArrowDtype(stamp_type), index=[3]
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
            "stamp_id": [2001],
            "diff_stamp": pd.Series(
                pa.array([[2.0] * 9], type=stamp_type), dtype=pd.ArrowDtype(stamp_type), index=[11]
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
                pa.array([[3.0] * 9], type=stamp_type), dtype=pd.ArrowDtype(stamp_type), index=[19]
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
        0, ct, objects_df, None, history, {"band_updates": [nested_chunk]}, payloads
    )
    frame, stage_payloads = _assemble([scene_res], obstable, declared_columns=declared, n_stages=3)

    assert isinstance(frame, NestedFrame) and len(frame) == 1
    assert int(frame["object_id"].iloc[0]) == encode_object_id(0, 0, 0)
    assert set(OBJECT_CORE_COLUMNS).issubset(frame.columns) and "obj_tag" in frame.columns
    assert "_secret_obj" not in frame.columns and "undeclared_scratch" not in frame.columns

    lc = frame["lightcurve"].iloc[0]
    assert set(LIGHTCURVE_CORE_COLUMNS).issubset(lc.columns)
    assert "_draw_cell_i" not in lc.columns and "undeclared_det" not in lc.columns
    assert list(lc["obs_idx"]) == [0, 1] and list(lc["detected"]) == [True, False]
    assert int(lc["stamp_id"].iloc[0]) == 1001 and int(lc["stamp_id"].iloc[1]) == 2002
    assert list(lc["diff_stamp"].iloc[0]) == [1.0] * 9 and list(lc["diff_stamp"].iloc[1]) == [3.0] * 9
    assert bool(lc["is_real"].iloc[0]) is True and pd.isna(lc["is_real"].iloc[1])
    assert lc["forced_flux"].iloc[0] == pytest.approx(98.0) and lc["flux"].iloc[0] == pytest.approx(105.0)
    assert pd.isna(lc["flux"].iloc[1])

    # Lossless 64-bit signed & unsigned int preservation via Arrow flat storage
    lc_flat = frame["lightcurve"].nest.to_flat()
    assert int(lc_flat["big_i"].iloc[0]) == big_i64 and pd.isna(lc_flat["big_i"].iloc[1])
    assert int(lc_flat["big_u"].iloc[0]) == big_u64 and pd.isna(lc_flat["big_u"].iloc[1])

    truth = frame["truth"].iloc[0]
    assert tuple(truth.columns) == TRUTH_CORE_COLUMNS and list(truth["truth_id"]) == [0]

    bu = frame["band_updates"].iloc[0]
    assert list(bu.columns) == ["obs_idx", "filter", "flux_mean"] and int(bu["obs_idx"].iloc[0]) == 0

    assert [p.payload for p in stage_payloads[1]] == ["det_p0"]
    assert [p.payload for p in stage_payloads[2]] == ["forced_p1"]
    assert stage_payloads[1][0].object_id == encode_object_id(0, 0, 0)

    # Blinding guarantee & empty-region schema parity across all nested tables
    assert_catalog_blinded(frame)
    empty_frame, empty_payloads = _assemble([], obstable, declared_columns=declared, n_stages=3)
    assert len(empty_frame) == 0 and list(empty_frame.columns) == list(frame.columns)
    for col_name in frame.columns:
        assert empty_frame[col_name].dtype == frame[col_name].dtype
    for nname in ("lightcurve", "truth", "band_updates"):
        assert list(empty_frame[nname].nest.columns) == list(frame[nname].nest.columns)
    assert empty_payloads == [[], [], []]

    # Shared det/forced col: missing on detection MUST stay NA (never fall back to forced value)
    h_prec = SceneHistory()
    h_prec._append_visit(
        v0,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "big_i": pd.Series([big_i64], dtype=np.int64),
                "big_u": pd.Series([big_u64], dtype=np.uint64),
            }
        ),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "local_object_id": [0],
                "obj_ra": [180.0],
                "obj_dec": [0.0],
                "forced_flux": [10.0],
                "forced_fluxerr": [1.0],
                "stamp_id": [42],
            }
        ),
        objects_df,
        scene_id=0,
    )
    # Second detection visit omits big_i/big_u -> 64-bit ints remain lossless on visit 0 and NA on visit 1
    h_prec._append_visit(
        v1,
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [1],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        objects_df,
        scene_id=0,
    )
    objs_two = pd.concat(
        [
            _make_obj_df(scene_id=0, local_object_id=0, first_mjd=60000.0),
            _make_obj_df(scene_id=0, local_object_id=1, ra=180.01, first_mjd=60005.0),
        ],
        ignore_index=True,
    )
    vec_type = pa.list_(pa.float32(), 2)
    nested_multi = pd.DataFrame(
        {
            "local_object_id": np.array([0, 0], dtype=np.int64),
            "obs_idx": pd.array([0, 1], dtype=pd.Int64Dtype()),
            "vec": pd.Series(
                pa.array([[1.0, 2.0], [3.0, 4.0]], type=vec_type), dtype=pd.ArrowDtype(vec_type)
            ),
        }
    )
    f_prec, _ = _assemble(
        [SceneExecutionResult(0, ct, objs_two, None, h_prec, {"extra_tbl": [nested_multi]}, [])],
        obstable,
        declared_columns=(
            ColumnSpec("stamp_id", "detection", np.int64),
            ColumnSpec("stamp_id", "forced", pd.Int64Dtype()),
            ColumnSpec("big_i", "detection", np.int64),
            ColumnSpec("big_u", "detection", np.uint64),
            ColumnSpec("extra_tbl", "nested", subcolumns={"obs_idx": np.int64, "vec": vec_type}),
        ),
    )
    lc_prec_flat = f_prec["lightcurve"].nest.to_flat()
    assert pd.isna(lc_prec_flat["stamp_id"].iloc[0])
    assert int(lc_prec_flat["big_i"].iloc[0]) == big_i64 and pd.isna(lc_prec_flat["big_i"].iloc[1])
    assert int(lc_prec_flat["big_u"].iloc[0]) == big_u64 and pd.isna(lc_prec_flat["big_u"].iloc[1])
    # Multi-object nested_rows: object 0 has 2 rows with fixed-size Arrow list; object 1 has 0-row table
    tbl_obj0, tbl_obj1 = f_prec["extra_tbl"].iloc[0], f_prec["extra_tbl"].iloc[1]
    assert len(tbl_obj0) == 2 and list(tbl_obj0["vec"].iloc[1]) == [3.0, 4.0]
    assert len(tbl_obj1) == 0 and list(tbl_obj1.columns) == ["obs_idx", "vec"]


def test_unassociated_promotion_detection_links_ranking_and_edge_cases(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Covers unassociated promotion, DRP detection_links, atomic NaN fallback, duplicates, and ranking."""
    obstable = make_survey_info(
        "local_survey", n_visits=3, filters=("r", "g", "i"), rotation=(0.0, 45.0, 90.0)
    ).obstable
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
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.4, None)

    # (a) Promoted unassociated detections & zero-flux empty truth table
    hist_u = SceneHistory()
    hist_u._append_visit(
        v0,
        pd.DataFrame({"scene_id": [0], "obs_idx": [0], "ra": [180.0], "dec": [0.0]}),
        None,
        None,
        scene_id=0,
    )
    hist_u._append_visit(
        v1,
        pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0]}),
        None,
        None,
        scene_id=0,
    )
    f_u, p_u = _assemble(
        [
            SceneExecutionResult(
                0,
                ct,
                None,
                None,
                hist_u,
                {},
                [
                    _PendingPayload(
                        1, "s", DetectionRowRef(1, "_k", 1), "p_promoted", 0, resolved_history_det_idx=1
                    )
                ],
            )
        ],
        obstable,
        region=(2, 5),
        n_stages=2,
    )
    assert list(f_u["object_id"]) == [encode_object_id(2, 5, 0), encode_object_id(2, 5, 1)]
    assert len(f_u["truth"].iloc[0]) == 0 and list(f_u["truth"].iloc[1]["truth_id"]) == [0]
    assert p_u[1][0].object_id == encode_object_id(2, 5, 1)

    # (b) Multi-block detection_links + full/half-NaN atomic coordinate fallback & immutability
    drp_objects = _make_obj_df(scene_id=0, local_object_id=7, first_mjd=60001.0)
    drp_links = pd.DataFrame({"history_det_idx": [0], "local_object_id": [7]})
    for bad_ra, bad_dec in ((np.nan, np.nan), (180.1, np.nan), (np.nan, 0.1)):
        hist_drp = SceneHistory()
        hist_drp._append_visit(
            v1,
            pd.DataFrame({"scene_id": [0], "obs_idx": [1], "ra": [bad_ra], "dec": [bad_dec]}),
            None,
            None,
            scene_id=0,
        )
        f_drp, p_drp = _assemble(
            [
                SceneExecutionResult(
                    0,
                    ct,
                    drp_objects,
                    drp_links,
                    hist_drp,
                    {},
                    [
                        _PendingPayload(
                            1, "s", DetectionRowRef(1, "_k", 1), "p_drp", 0, resolved_history_det_idx=0
                        )
                    ],
                )
            ],
            obstable,
            n_stages=2,
        )
        assert list(f_drp["truth"].iloc[0]["truth_id"]) == [0]
        assert p_drp[1][0].object_id == encode_object_id(0, 0, 0)
        assert "local_object_id" not in hist_drp.detections.columns

    # Cached Int64 local_object_id column stays untouched when links populate it
    hist_na = SceneHistory()
    hist_na._append_visit(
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
    _assemble([SceneExecutionResult(0, ct, drp_objects, drp_links, hist_na, {}, [])], obstable, n_stages=2)
    assert bool(hist_na.detections["local_object_id"].isna().all())

    # (c) Invalid detection_links, bool/overflowing UInt64 local_object_id, and duplicate (oid, obs_idx)
    for bad_links in (
        pd.DataFrame({"history_det_idx": [0], "local_object_id": [999]}),
        pd.DataFrame({"history_det_idx": [-0.8], "local_object_id": [7.9]}),
    ):
        with pytest.raises((ValueError, TypeError)):
            _assemble([SceneExecutionResult(0, ct, drp_objects, bad_links, hist_na, {}, [])], obstable)

    for bad_oid_col in (pd.Series([True], dtype=bool), pd.array([(1 << 64) - 1], dtype=pd.UInt64Dtype())):
        h_bad = SceneHistory()
        h_bad._append_visit(
            v1,
            pd.DataFrame(
                {"scene_id": [0], "obs_idx": [1], "ra": [180.0], "dec": [0.0], "local_object_id": bad_oid_col}
            ),
            None,
            None,
            scene_id=0,
        )
        with pytest.raises(ValueError, match="local_object_id"):
            _assemble([SceneExecutionResult(0, ct, drp_objects, None, h_bad, {}, [])], obstable)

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
        _assemble([SceneExecutionResult(0, ct, drp_objects, None, hist_dup, {}, [])], obstable)

    objs3 = _make_obj_df(scene_id=3, local_object_id=7, first_mjd=60000.0)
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
        objs3,
        scene_id=3,
    )
    with pytest.raises(ValueError, match="scene_id=3.*local_object_id=7|local_object_id=7.*scene_id=3"):
        _assemble([SceneExecutionResult(3, ct, objs3, None, hist_fdup, {}, [])], obstable)

    # (d) Deterministic ranking independent of scene input order
    ct_a = build_component_table(
        {
            "A": make_nested_frame(
                [
                    {
                        "id": 0,
                        "ra": 180.0,
                        "dec": 0.0,
                        "lightcurve": [
                            {
                                "mjd": 60005.0,
                                "filter": "r",
                                "flux_perfect": 100.0,
                                "survey_idx": 0,
                                "obs_idx": 0,
                            }
                        ],
                    }
                ]
            )
        },
        survey_idx=0,
    )
    ct_b = build_component_table(
        {
            "B": make_nested_frame(
                [
                    {
                        "id": 0,
                        "ra": 181.0,
                        "dec": 0.0,
                        "lightcurve": [
                            {
                                "mjd": 60001.0,
                                "filter": "r",
                                "flux_perfect": 100.0,
                                "survey_idx": 0,
                                "obs_idx": 0,
                            }
                        ],
                    }
                ]
            )
        },
        survey_idx=0,
    )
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
    ra_s, rb_s = (
        SceneExecutionResult(0, ct_a, None, None, ha, {}, []),
        SceneExecutionResult(1, ct_b, None, None, hb, {}, []),
    )
    f1, _ = _assemble([ra_s, rb_s], obstable)
    f2, _ = _assemble([rb_s, ra_s], obstable)
    assert list(f1["first_mjd"]) == list(f2["first_mjd"]) == [60001.0, 60005.0]
    assert list(f1["ra"]) == list(f2["ra"]) == [181.0, 180.0]


def test_truth_slice_early_exit_late_match_absent_tid_and_direct_validation(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Truth matching short-circuits once all reachable components match while validating geometry."""
    obstable = make_survey_info("local_survey", n_visits=3, filters=("r", "g", "i")).obstable
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 180.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0 + i, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": i}
                    for i in range(3)
                ],
            }
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    objs = _make_obj_df(scene_id=0, local_object_id=0, ra=180.0, dec=0.0, first_mjd=60000.0)

    # 1. Early-exit: visit 0 matches sole component -> visits 1 and 2 are skipped
    hist_early = SceneHistory()
    for i in range(3):
        hist_early._append_visit(
            VisitContext(i, 60000.0 + i, "r", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [i],
                    "ra": [180.0],
                    "dec": [0.0],
                    "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs,
            scene_id=0,
        )
    calls = 0
    orig_in_stamp = schema_mod._in_rotated_stamp_validated

    def _counting_in_stamp(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_in_stamp(*args, **kwargs)

    monkeypatch.setattr(schema_mod, "_in_rotated_stamp_validated", _counting_in_stamp)
    f_early, _ = _assemble([SceneExecutionResult(0, ct, objs, None, hist_early, {}, [])], obstable)
    assert list(f_early["truth"].iloc[0]["truth_id"]) == [0]
    assert calls == 1

    # 2. Late-visit-only match: visits 0 & 1 miss, visit 2 matches
    calls = 0
    hist_late = SceneHistory()
    for i, det_ra in enumerate((180.5, 180.5, 180.0)):
        hist_late._append_visit(
            VisitContext(i, 60000.0 + i, "r", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [i],
                    "ra": [det_ra],
                    "dec": [0.0],
                    "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs,
            scene_id=0,
        )
    f_late, _ = _assemble([SceneExecutionResult(0, ct, objs, None, hist_late, {}, [])], obstable)
    assert list(f_late["truth"].iloc[0]["truth_id"]) == [0]
    assert calls == 3

    # 3. Invalid late dec (>90) AFTER early match on visit 0 still raises ValueError
    hist_bad_late = SceneHistory()
    for i, det_dec in enumerate((0.0, 95.0)):
        hist_bad_late._append_visit(
            VisitContext(i, 60000.0 + i, "r", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [i],
                    "ra": [180.0],
                    "dec": [det_dec],
                    "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs,
            scene_id=0,
        )
    with pytest.raises(ValueError, match="dec"):
        _assemble([SceneExecutionResult(0, ct, objs, None, hist_bad_late, {}, [])], obstable)

    # 4. Absent truth_id in obs_df is ignored cleanly; all-absent skips obstable lookup
    extra_obs = pd.concat(
        [
            ct.observations,
            pd.DataFrame(
                {
                    "truth_id": np.array([999], dtype=np.int64),
                    "class_label": pd.array(["SNIa"], dtype=pd.StringDtype()),
                    "group_id": pd.array(["g"], dtype=pd.StringDtype()),
                    "ra": np.array([180.0], dtype=np.float64),
                    "dec": np.array([0.0], dtype=np.float64),
                    "obs_idx": np.array([0], dtype=np.int64),
                    "mjd": np.array([60000.0], dtype=np.float64),
                    "filter": pd.array(["r"], dtype=pd.StringDtype()),
                    "flux_perfect": np.array([50.0], dtype=np.float64),
                }
            ),
        ],
        ignore_index=True,
    )
    ct_extra = ComponentTable(survey_idx=0, components=ct.components, observations=extra_obs, params={})
    f_extra, _ = _assemble([SceneExecutionResult(0, ct_extra, objs, None, hist_early, {}, [])], obstable)
    assert list(f_extra["truth"].iloc[0]["truth_id"]) == [0]

    ct_absent_only = ComponentTable(
        survey_idx=0,
        components=ct.components,
        observations=extra_obs.iloc[[-1]].reset_index(drop=True),
        params={},
    )
    bad_ps_obs = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0, 180.0, 180.0],
                "dec": [0.0, 0.0, 0.0],
                "time": [60000.0, 60001.0, 60002.0],
                "filter": ["r", "g", "i"],
                "pixel_scale": [0.2, -0.2, 0.2],
            }
        ),
        survey_name="bad",
    )
    f_abs, _ = _assemble(
        [SceneExecutionResult(0, ct_absent_only, objs, None, hist_early, {}, [])], bad_ps_obs
    )
    assert len(f_abs["truth"].iloc[0]) == 0

    # 5. Direct assemble_region_output rejects invalid stamp_size, pixel_scale, and rotation
    for bad_stamp in (0, -5, True):
        with pytest.raises((ValueError, TypeError)):
            _assemble([], obstable, stamp_size=bad_stamp)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pixel_scale"):
        _assemble([SceneExecutionResult(0, ct, objs, None, hist_early, {}, [])], bad_ps_obs)
    bad_rot_obs = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0, 180.0, 180.0],
                "dec": [0.0, 0.0, 0.0],
                "time": [60000.0, 60001.0, 60002.0],
                "filter": ["r", "g", "i"],
                "rotation": [0.0, float("nan"), 0.0],
            }
        ),
        pixel_scale=0.2,
        survey_name="bad_rot",
    )
    with pytest.raises(ValueError, match="rotation"):
        _assemble([SceneExecutionResult(0, ct, objs, None, hist_early, {}, [])], bad_rot_obs)


def test_vectorized_lightcurve_sentinel_safety_precedence_and_arrow_equals_parity(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Vectorized LC assembly prevents -1 leaks, enforces det-wins/forced-only, and keeps pa.Array.equals."""
    obstable = make_survey_info("local_survey", n_visits=3, filters=("r", "g", "i")).obstable
    ct = build_component_table(
        {
            "SNIa": make_nested_frame(
                [
                    {
                        "id": 0,
                        "ra": 180.0,
                        "dec": 0.0,
                        "lightcurve": [
                            {
                                "mjd": 60000.0 + i,
                                "filter": "r",
                                "flux_perfect": 100.0,
                                "survey_idx": 0,
                                "obs_idx": i,
                            }
                            for i in range(3)
                        ],
                    }
                ]
            )
        },
        survey_idx=0,
    )
    big_i = (1 << 60) + 1
    fsl_type = pa.list_(pa.float32(), 2)
    declared = (
        ColumnSpec("arr_f64", "detection", pa.float64()),
        ColumnSpec("big_i", "detection", np.int64),
        ColumnSpec("flag_b", "detection", bool),
        ColumnSpec("label_s", "detection", str),
        ColumnSpec("vec_fsl", "detection", fsl_type),
        ColumnSpec("det_absent_wins", "detection", np.int64),
        ColumnSpec("det_absent_wins", "forced", pd.Int64Dtype()),
        ColumnSpec("forced_only_col", "forced", np.float64),
        ColumnSpec("never_written", "detection", np.int64),
        ColumnSpec("hetero_i", "detection", np.int64),
    )

    # Object 0 has v0 (det-only), v1 (coincident det+forced), v2 (forced-only);
    # Object 1 has distinctive sentinel-canary last rows in det (idx=2) and forced (idx=2);
    # Object 2 has 0 lightcurve rows.
    objs_s0 = pd.concat(
        [
            _make_obj_df(scene_id=0, local_object_id=0, ra=180.0, first_mjd=60000.0),
            _make_obj_df(scene_id=0, local_object_id=1, ra=180.01, first_mjd=60002.0),
            _make_obj_df(scene_id=0, local_object_id=2, ra=180.02, first_mjd=60005.0),
        ],
        ignore_index=True,
    )
    h0 = SceneHistory()
    # v0: obj 0 det-only (arrow valid NaN at row 0!)
    h0._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "flux": [10.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "arr_f64": pd.Series(
                    pa.array([float("nan")], type=pa.float64(), from_pandas=False),
                    dtype=pd.ArrowDtype(pa.float64()),
                ),
                "big_i": pd.array([big_i], dtype=pd.Int64Dtype()),
                "flag_b": pd.array([True], dtype=pd.BooleanDtype()),
                "label_s": pd.array(["a"], dtype=pd.StringDtype()),
                "vec_fsl": pd.Series(pa.array([[1.0, 2.0]], type=fsl_type), dtype=pd.ArrowDtype(fsl_type)),
                "hetero_i": np.array([10], dtype=np.int64),
            }
        ),
        None,
        objs_s0,
        scene_id=0,
    )
    # v1: obj 0 coincident det+forced (det omits det_absent_wins; forced provides both stage cols)
    h0._append_visit(
        VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [1],
                "ra": [180.0],
                "dec": [0.0],
                "flux": [20.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "arr_f64": pd.Series(
                    pa.array([1.5], type=pa.float64(), from_pandas=False),
                    dtype=pd.ArrowDtype(pa.float64()),
                ),
                "big_i": pd.array([pd.NA], dtype=pd.Int64Dtype()),
                "flag_b": pd.array([False], dtype=pd.BooleanDtype()),
                "label_s": pd.array([pd.NA], dtype=pd.StringDtype()),
                "vec_fsl": pd.Series(pa.array([None], type=fsl_type), dtype=pd.ArrowDtype(fsl_type)),
                "hetero_i": np.array([20], dtype=np.int64),
            }
        ),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [1],
                "local_object_id": [0],
                "obj_ra": [180.0],
                "obj_dec": [0.0],
                "forced_flux": [25.0],
                "forced_fluxerr": [2.0],
                "det_absent_wins": pd.array([777], dtype=pd.Int64Dtype()),
                "forced_only_col": np.array([3.25], dtype=np.float64),
            }
        ),
        objs_s0,
        scene_id=0,
    )
    # v2: obj 0 forced-only; obj 1 det + forced canary last rows (9999.0 / -8888.0)
    h0._append_visit(
        VisitContext(2, 60002.0, "i", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [2],
                "ra": [180.01],
                "dec": [0.0],
                "flux": [9999.0],
                "local_object_id": pd.array([1], dtype=pd.Int64Dtype()),
                "arr_f64": pd.Series(
                    pa.array([None], type=pa.float64(), from_pandas=False),
                    dtype=pd.ArrowDtype(pa.float64()),
                ),
                "big_i": pd.array([9999], dtype=pd.Int64Dtype()),
                "flag_b": pd.array([True], dtype=pd.BooleanDtype()),
                "label_s": pd.array(["canary_det"], dtype=pd.StringDtype()),
                "vec_fsl": pd.Series(pa.array([[9.0, 9.0]], type=fsl_type), dtype=pd.ArrowDtype(fsl_type)),
                "hetero_i": np.array([9999], dtype=np.int64),
            }
        ),
        pd.DataFrame(
            {
                "scene_id": [0, 0],
                "obs_idx": [2, 2],
                "local_object_id": [0, 1],
                "obj_ra": [180.0, 180.01],
                "obj_dec": [0.0, 0.0],
                "forced_flux": [30.0, -8888.0],
                "forced_fluxerr": [3.0, 4.0],
                "det_absent_wins": pd.array([42, -8888], dtype=pd.Int64Dtype()),
                "forced_only_col": np.array([4.5, -8888.0], dtype=np.float64),
            }
        ),
        objs_s0,
        scene_id=0,
    )

    # Scene 1 introduces heterogeneous dtype (Int32Dtype) for hetero_i -> exercises scalar fallback
    objs_s1 = _make_obj_df(scene_id=1, local_object_id=0, ra=180.03, first_mjd=60003.0)
    h1 = SceneHistory()
    h1._append_visit(
        VisitContext(2, 60003.0, "i", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [1],
                "obs_idx": [2],
                "ra": [180.03],
                "dec": [0.0],
                "flux": [55.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "hetero_i": pd.array([30], dtype=pd.Int32Dtype()),
            }
        ),
        None,
        objs_s1,
        scene_id=1,
    )

    frame, _ = _assemble(
        [
            SceneExecutionResult(0, ct, objs_s0, None, h0, {}, []),
            SceneExecutionResult(1, ct, objs_s1, None, h1, {}, []),
        ],
        obstable,
        declared_columns=declared,
    )
    assert len(frame) == 4 and len(frame["lightcurve"].iloc[3]) == 0

    # Check -1-sentinel safety (no 9999 / -8888 leaks onto obj 0) & det-wins / forced-only precedence
    lc0 = frame["lightcurve"].iloc[0]
    assert list(lc0["detected"]) == [True, True, False]
    assert pd.isna(lc0["forced_flux"].iloc[0]) and lc0["forced_flux"].iloc[1] == pytest.approx(25.0)
    assert lc0["forced_flux"].iloc[2] == pytest.approx(30.0)
    assert lc0["flux"].iloc[0] == pytest.approx(10.0) and pd.isna(lc0["flux"].iloc[2])
    assert pd.isna(lc0["det_absent_wins"].iloc[0]) and pd.isna(lc0["det_absent_wins"].iloc[1])
    assert int(lc0["det_absent_wins"].iloc[2]) == 42
    assert pd.isna(lc0["forced_only_col"].iloc[0]) and lc0["forced_only_col"].iloc[1] == pytest.approx(3.25)
    assert lc0["forced_only_col"].iloc[2] == pytest.approx(4.5)

    # Exact pa.Array.equals parity (including Arrow float NaN -> null bitmap!) across flat Arrow storage
    lc_struct = pa.array(frame["lightcurve"].array).values
    expected_flat: dict[str, tuple[list[Any], Any]] = {
        "arr_f64": ([float("nan"), 1.5, None, None, None], pd.ArrowDtype(pa.float64())),
        "big_i": ([big_i, None, None, 9999, None], pd.Int64Dtype()),
        "flag_b": ([True, False, None, True, None], pd.BooleanDtype()),
        "label_s": (["a", None, None, "canary_det", None], pd.StringDtype()),
        "vec_fsl": ([[1.0, 2.0], None, None, [9.0, 9.0], None], pd.ArrowDtype(fsl_type)),
        "det_absent_wins": ([None, None, 42, None, None], pd.Int64Dtype()),
        "forced_only_col": ([None, 3.25, 4.5, -8888.0, None], np.dtype(np.float64)),
        "never_written": ([None, None, None, None, None], pd.Int64Dtype()),
        "hetero_i": ([10, 20, None, 9999, 30], pd.Int64Dtype()),
    }
    for col_name, (seq_vals, col_dt) in expected_flat.items():
        actual_arr = lc_struct.field(col_name)
        ref_arr = _to_pa_array(coerce_column_to_dtype(seq_vals, col_dt))
        assert actual_arr.equals(ref_arr), f"Arrow parity mismatch for {col_name}: {actual_arr} vs {ref_arr}"
    assert lc_struct.field("arr_f64").null_count == 4

    # Non-empty objects with total_lc == 0 (guards total_lc == 0 separately from n_obj == 0)
    f_zero_lc, _ = _assemble(
        [
            SceneExecutionResult(
                0, ct, _make_obj_df(scene_id=0, local_object_id=0), None, SceneHistory(), {}, []
            )
        ],
        obstable,
        declared_columns=declared,
    )
    assert len(f_zero_lc) == 1 and len(f_zero_lc["lightcurve"].iloc[0]) == 0


def test_schema_review_regressions_nullable_nan_object_na_bool_coords_and_arrow_assert(
    make_nested_frame: Callable[..., NestedFrame],
    make_survey_info: Callable[..., SurveyInfo],
    assert_emulated_catalogs_equal: Callable[..., None],
) -> None:
    """Pin Float64 NaN->null parity, object pd.NA/bool coords, Cat/>i8 fallback, bool ps, and Arrow assert."""
    obstable = make_survey_info("local_survey", n_visits=2, filters=("r", "g")).obstable
    ct_pos0_zero1 = build_component_table(
        {
            "SNIa": make_nested_frame(
                [
                    {
                        "id": 0,
                        "ra": 180.0,
                        "dec": 0.0,
                        "lightcurve": [
                            {
                                "mjd": 60000.0,
                                "filter": "r",
                                "flux_perfect": 100.0,
                                "survey_idx": 0,
                                "obs_idx": 0,
                            },
                            {
                                "mjd": 60001.0,
                                "filter": "g",
                                "flux_perfect": 0.0,
                                "survey_idx": 0,
                                "obs_idx": 1,
                            },
                        ],
                    }
                ]
            )
        },
        survey_idx=0,
    )
    objs_base = _make_obj_df(scene_id=0, local_object_id=0, ra=180.0, dec=0.0, first_mjd=60000.0)

    # 1. Negative tests on assert_emulated_catalogs_equal: catches 2**60+1 vs 2**60+2 and NaN vs null
    from nested_pandas import NestedDtype, NestedSeries

    offsets = np.array([0, 2], dtype=np.int64)

    def _mk_nf(int_vals: list[int], flt_arr: pa.Array) -> NestedFrame:
        struct = pa.StructArray.from_arrays(
            [
                pa.LargeListArray.from_arrays(offsets, pa.array(int_vals, type=pa.int64())),
                pa.LargeListArray.from_arrays(offsets, flt_arr),
            ],
            names=["big_id", "val"],
        )
        return NestedFrame(
            {
                "object_id": pd.Series([0], dtype=np.int64),
                "ra": pd.Series([180.0], dtype=np.float64),
                "dec": pd.Series([0.0], dtype=np.float64),
                "n_detections": pd.Series([2], dtype=np.int64),
                "first_mjd": pd.Series([60000.0], dtype=np.float64),
                "last_mjd": pd.Series([60001.0], dtype=np.float64),
                "lightcurve": NestedSeries(struct, dtype=NestedDtype(struct.type), name="lightcurve"),
            }
        )

    nf_ref = _mk_nf([(1 << 60) + 1, 0], pa.array([1.0, None], type=pa.float64()))
    nf_diff_i64 = _mk_nf([(1 << 60) + 2, 0], pa.array([1.0, None], type=pa.float64()))
    nf_valid_nan = _mk_nf(
        [(1 << 60) + 1, 0], pa.array([1.0, float("nan")], type=pa.float64(), from_pandas=False)
    )
    assert_emulated_catalogs_equal(nf_ref, nf_ref.copy(deep=True))
    with pytest.raises(AssertionError):
        assert_emulated_catalogs_equal(nf_ref, nf_diff_i64)
    with pytest.raises(AssertionError):
        assert_emulated_catalogs_equal(nf_ref, nf_valid_nan)

    # 2. Nullable pandas Float64 0.0/0.0 NaN -> Arrow null parity across homogeneous & mixed scenes,
    #    plus Categorical and big-endian >i8 stage-column fallback
    declared = (
        ColumnSpec("nf64", "detection", pd.Float64Dtype()),
        ColumnSpec("cat_s", "detection", str),
        ColumnSpec("be_i8", "detection", np.int64),
    )
    nan_f64 = pd.Series([0.0], dtype=pd.Float64Dtype()) / 0.0
    h_hom = SceneHistory()
    h_hom._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "nf64": nan_f64,
                "cat_s": pd.Categorical(["a"]),
                "be_i8": np.array([123], dtype=">i8"),
            }
        ),
        None,
        objs_base,
        scene_id=0,
    )
    f_hom, _ = _assemble(
        [SceneExecutionResult(0, ct_pos0_zero1, objs_base, None, h_hom, {}, [])],
        obstable,
        declared_columns=declared,
    )
    lc_hom = pa.array(f_hom["lightcurve"].array).values
    assert lc_hom.field("nf64").equals(pa.array([None], type=pa.float64()))
    assert lc_hom.field("nf64").null_count == 1
    assert lc_hom.field("cat_s").equals(pa.array(["a"], type=pa.string()))
    assert lc_hom.field("be_i8").equals(pa.array([123], type=pa.int64()))

    # Mixed scenes (Float64 0.0/0.0 + Float32 1.5 -> scalar fallback) also normalize NaN to Arrow null
    objs_s1 = _make_obj_df(scene_id=1, local_object_id=0, ra=180.01, dec=0.0, first_mjd=60001.0)
    h_mix = SceneHistory()
    h_mix._append_visit(
        VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [1],
                "obs_idx": [1],
                "ra": [180.01],
                "dec": [0.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                "nf64": pd.array([1.5], dtype=pd.Float32Dtype()),
                "cat_s": pd.Categorical(["b"]),
                "be_i8": np.array([456], dtype=">i8"),
            }
        ),
        None,
        objs_s1,
        scene_id=1,
    )
    f_mix, _ = _assemble(
        [
            SceneExecutionResult(0, ct_pos0_zero1, objs_base, None, h_hom, {}, []),
            SceneExecutionResult(1, ct_pos0_zero1, objs_s1, None, h_mix, {}, []),
        ],
        obstable,
        declared_columns=declared,
    )
    lc_mix = pa.array(f_mix["lightcurve"].array).values
    assert lc_mix.field("nf64").equals(pa.array([None, 1.5], type=pa.float64()))
    assert lc_mix.field("cat_s").equals(pa.array(["a", "b"], type=pa.string()))
    assert lc_mix.field("be_i8").equals(pa.array([123, 456], type=pa.int64()))

    # 3. Object-dtype pd.NA in detection flux/ra_err & object first_mjd works; bool coords raise ValueError
    objs_na = pd.DataFrame(
        {
            "scene_id": [0],
            "local_object_id": [0],
            "ra": [180.0],
            "dec": [0.0],
            "ra_err": [0.01],
            "dec_err": [0.01],
            "n_detections": [1],
            "first_mjd": pd.Series([pd.NA], dtype=object),
            "last_mjd": pd.Series([pd.NA], dtype=object),
        }
    )
    h_obj_na = SceneHistory()
    h_obj_na._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "flux": pd.Series([pd.NA], dtype=object),
                "ra_err": pd.Series([pd.NA], dtype=object),
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        objs_na,
        scene_id=0,
    )
    f_na, _ = _assemble([SceneExecutionResult(0, ct_pos0_zero1, objs_na, None, h_obj_na, {}, [])], obstable)
    assert f_na["first_mjd"].iloc[0] == pytest.approx(60000.0)
    assert pd.isna(f_na["lightcurve"].iloc[0]["flux"].iloc[0])

    objs_bool = objs_base.assign(ra=[True])
    with pytest.raises(ValueError, match="numeric|bool"):
        _assemble([SceneExecutionResult(0, ct_pos0_zero1, objs_bool, None, h_obj_na, {}, [])], obstable)
    h_bool_det = SceneHistory()
    h_bool_det._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None),
        pd.DataFrame(
            {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [True],
                "dec": [0.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
        ),
        None,
        objs_base,
        scene_id=0,
    )
    with pytest.raises(ValueError, match="numeric|bool"):
        _assemble([SceneExecutionResult(0, ct_pos0_zero1, objs_base, None, h_bool_det, {}, [])], obstable)

    # 4. Direct assemble_region_output rejects pixel_scale={'r': True} and late dec=95 on zero-flux visit
    bool_ps_obs = ObsTable(
        pd.DataFrame(
            {"ra": [180.0, 180.0], "dec": [0.0, 0.0], "time": [60000.0, 60001.0], "filter": ["r", "g"]}
        ),
        pixel_scale={"r": True, "g": 0.2},
        survey_name="bool_ps",
    )
    with pytest.raises(ValueError, match="pixel_scale|float|bool"):
        _assemble([SceneExecutionResult(0, ct_pos0_zero1, objs_base, None, h_obj_na, {}, [])], bool_ps_obs)

    h_zero_late_dec = SceneHistory()
    for oidx, det_dec in ((0, 0.0), (1, 95.0)):
        h_zero_late_dec._append_visit(
            VisitContext(oidx, 60000.0 + oidx, "r" if oidx == 0 else "g", 0.2, 0.0, 0.3, None),
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [oidx],
                    "ra": [180.0],
                    "dec": [det_dec],
                    "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs_base,
            scene_id=0,
        )
    with pytest.raises(ValueError, match="dec"):
        _assemble(
            [SceneExecutionResult(0, ct_pos0_zero1, objs_base, None, h_zero_late_dec, {}, [])], obstable
        )


def test_assemble_region_output_border_filtering_and_payload_pruning(
    make_nested_frame: Callable[..., NestedFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Border filtering keeps only in-region objects, skips dropped truth geometry, and prunes payloads."""
    dec_edge = math.degrees(math.asin(2.0 / 3.0))
    ra_s0, dec_s0 = 0.0, dec_edge - 50.0 / 3600.0  # firmly inside (0, 4)
    ra_s1_comp, dec_s1_comp = 0.0, dec_edge - 2.0 / 3600.0  # inside (0, 4), 2" south of edge
    ra_s1_obj, dec_s1_obj = 0.0, dec_edge + 3.0 / 3600.0  # shifted 5" north into (0, 0)
    obstable = ObsTable(
        pd.DataFrame({"ra": [0.0], "dec": [dec_edge], "time": [60000.0], "filter": ["r"]}),
        pixel_scale=0.2,
        survey_name="border_test",
    )
    v0 = VisitContext(
        obs_idx=0, mjd=60000.0, filter="r", pixel_scale=0.2, rotation=0.0, psf_sigma=0.3, sigma_f=None
    )

    def _make_border_scene(
        scene_id: int,
        comp_ra: float,
        comp_dec: float,
        obj_ra: float,
        obj_dec: float,
        flux: float,
        tag: str,
    ) -> SceneExecutionResult:
        nf = make_nested_frame(
            [
                {
                    "id": scene_id,
                    "ra": comp_ra,
                    "dec": comp_dec,
                    "lightcurve": [
                        {"mjd": 60000.0, "filter": "r", "flux_perfect": flux, "survey_idx": 0, "obs_idx": 0}
                    ],
                }
            ]
        )
        ct = build_component_table({"SNIa": nf}, survey_idx=0)
        objs = _make_obj_df(scene_id=scene_id, local_object_id=0, ra=obj_ra, dec=obj_dec, first_mjd=60000.0)
        hist = SceneHistory()
        hist._append_visit(
            v0,
            pd.DataFrame(
                {
                    "scene_id": [scene_id],
                    "obs_idx": [0],
                    "ra": [obj_ra],
                    "dec": [obj_dec],
                    "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                }
            ),
            None,
            objs,
            scene_id=scene_id,
        )
        payloads = [
            _PendingPayload(
                stage_index=1,
                stage_key="det",
                row_ref=DetectionRowRef(0, "obs_idx", 0),
                payload=f"{tag}_det",
                registration_seq=0,
                resolved_history_det_idx=0,
            ),
            _PendingPayload(
                stage_index=2,
                stage_key="obj",
                row_ref=ObjectRowRef(0, obs_idx=0),
                payload=f"{tag}_obj",
                registration_seq=1,
            ),
        ]
        return SceneExecutionResult(scene_id, ct, objs, None, hist, {}, payloads)

    scene_results = [
        _make_border_scene(0, ra_s0, dec_s0, ra_s0, dec_s0, 100.0, "s0"),
        _make_border_scene(1, ra_s1_comp, dec_s1_comp, ra_s1_obj, dec_s1_obj, 120.0, "s1"),
    ]

    truth_build_calls = 0
    orig_build = schema_mod._build_scene_obs_by_visit

    def _counting_build(*args: Any, **kwargs: Any) -> Any:
        nonlocal truth_build_calls
        truth_build_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(schema_mod, "_build_scene_obs_by_visit", _counting_build)

    # Region (0, 4) keeps ONLY Scene 0 and its payloads; Scene 1 + payloads are pruned before truth build.
    f4, p4 = _assemble(scene_results, obstable, region=(0, 4), n_stages=3, margin=10.0)
    assert len(f4) == 1
    assert truth_build_calls == 1
    assert int(f4["object_id"].iloc[0]) == encode_object_id(0, 4, 0)
    assert float(f4["dec"].iloc[0]) == pytest.approx(dec_s0)
    assert [rp.payload for rp in p4[1]] == ["s0_det"]
    assert [rp.payload for rp in p4[2]] == ["s0_obj"]

    # Region (0, 0) on the exact same scene_results keeps ONLY Scene 1 and its payloads.
    truth_build_calls = 0
    f0, p0 = _assemble(scene_results, obstable, region=(0, 0), n_stages=3, margin=10.0)
    assert len(f0) == 1
    assert truth_build_calls == 1
    assert int(f0["object_id"].iloc[0]) == encode_object_id(0, 0, 0)
    assert float(f0["dec"].iloc[0]) == pytest.approx(dec_s1_obj)
    assert [rp.payload for rp in p0[1]] == ["s1_det"]
    assert [rp.payload for rp in p0[2]] == ["s1_obj"]

    # Disjoint region (0, 3) prunes all scenes before truth geometry build and preserves schema parity.
    truth_build_calls = 0
    f3, p3 = _assemble(scene_results, obstable, region=(0, 3), n_stages=3, margin=10.0)
    assert len(f3) == 0
    assert truth_build_calls == 0
    assert p3 == [[], [], []]
    assert list(f3.columns) == list(f4.columns)
    for col_name in f4.columns:
        assert f3[col_name].dtype == f4[col_name].dtype
    for nname in ("lightcurve", "truth"):
        assert list(f3[nname].nest.columns) == list(f4[nname].nest.columns)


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
                        }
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
        objs = _make_obj_df(scene_id=0, local_object_id=0, ra=obj_ra, dec=obj_dec, first_mjd=mjd_val)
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
        _assemble(
            [_single_scene(180.0, 0.0, 180.0 + 10.5 / 3600.0, 0.0, obs_idx=0)],
            obstable,
            region=(0, 6),
            margin=10.0,
        )

    # 2. Promoted unassociated detection shifted 10.5" > margin=10.0" raises RegionBorderError.
    with pytest.raises(RegionBorderError, match="margin"):
        _assemble(
            [_single_scene(180.0, 0.0, 180.0 + 10.5 / 3600.0, 0.0, obs_idx=0, promoted=True)],
            obstable,
            region=(0, 6),
            margin=10.0,
        )

    # 3. Non-finite coordinates and |dec| > 90 raise RegionBorderError.
    for bad_ra, bad_dec in ((float("nan"), 0.0), (0.0, float("inf")), (180.0, 90.5), (180.0, -90.5)):
        with pytest.raises(RegionBorderError):
            _assemble(
                [_single_scene(180.0, 0.0, bad_ra, bad_dec, obs_idx=0)],
                obstable,
                region=(0, 6),
                margin=10.0,
            )

    # 4. Object in a 0-component scene raises RegionBorderError.
    empty_nf = make_nested_frame([{"id": 0, "ra": 0.0, "dec": 0.0, "lightcurve": []}])
    empty_base = build_component_table({"SNIa": empty_nf}, survey_idx=0)
    empty_ct = ComponentTable(
        survey_idx=0, components=empty_base.components, observations=empty_base.observations, params={}
    )
    sr_zero_comp = _single_scene(180.0, 0.0, 180.0, 0.0, obs_idx=0)
    sr_zero_comp = SceneExecutionResult(0, empty_ct, sr_zero_comp.objects, None, sr_zero_comp.history, {}, [])
    with pytest.raises(RegionBorderError):
        _assemble([sr_zero_comp], obstable, region=(0, 6), margin=10.0)

    # 5. Exact float-boundary displacement: (45, 0) -> (46, 0) passes at margin=3600.0".
    f_1deg, _ = _assemble(
        [_single_scene(45.0, 0.0, 46.0, 0.0, obs_idx=1)], obstable, region=(0, 5), margin=3600.0
    )
    assert len(f_1deg) == 1

    # 6. Review Focus #2: margin=0.0 passes exact pole equivalence (0, 90) -> (90, 90), rejects tiny shift.
    pole_reg = (0, 0)
    assert objects_in_region_mask(np.array([0.0]), np.array([90.0]), pole_reg).tolist() == [True]
    f_pole, _ = _assemble(
        [_single_scene(0.0, 90.0, 90.0, 90.0, obs_idx=2)], obstable, region=pole_reg, margin=0.0
    )
    assert len(f_pole) == 1

    with pytest.raises(RegionBorderError):
        _assemble(
            [_single_scene(180.0, 0.0, 180.0 + 1e-4 / 3600.0, 0.0, obs_idx=0)],
            obstable,
            region=(0, 6),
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
            _assemble(
                [
                    _single_scene(
                        edge_ra, comp_edge_dec, edge_ra, obj_edge_dec, obs_idx=3, promoted=promoted_flag
                    )
                ],
                obstable,
                region=(0, 4),
                margin=0.0,
            )

    # 7. Invalid margin argument raises ValueError.
    for bad_margin in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="margin"):
            _assemble([], obstable, region=(0, 0), margin=bad_margin)  # type: ignore[arg-type]


def test_truth_map_expands_for_per_row_cutout_size(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Truth containment expands per row to max(stamp_size, cutout_size) matching _lc_col_sources."""
    # Component A at (180.0, 0.0); B at 36 px East (7.2", outside 51 px, inside 102 px);
    # C at 20 px East (4.0", inside 51 px, outside 30 px).
    ra_b, dec_b = tangent_to_sky(7.2, 0.0, 180.0, 0.0)
    ra_c, dec_c = tangent_to_sky(4.0, 0.0, 180.0, 0.0)
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    objs = _make_obj_df(scene_id=0, local_object_id=0, ra=180.0, dec=0.0, first_mjd=60000.0)
    declared_cs = (
        ColumnSpec("cutout_size", "detection", pd.Int16Dtype()),
        ColumnSpec("cutout_size", "forced", pd.Int16Dtype()),
    )

    def _run_case(
        neighbor_ra: float,
        neighbor_dec: float,
        *,
        det_cs: int | Any = ...,
        forced_cs: int | Any = ...,
        include_det: bool = True,
        declared: Sequence[ColumnSpec] = declared_cs,
    ) -> NestedFrame:
        nf = make_nested_frame(
            [
                comp_row(0, 180.0, 0.0, [obs_dict(obs_idx=0, mjd=60000.0, flux=100.0)]),
                comp_row(
                    1, float(neighbor_ra), float(neighbor_dec), [obs_dict(obs_idx=0, mjd=60000.0, flux=50.0)]
                ),
            ]
        )
        ct = build_component_table({"SNIa": nf}, survey_idx=0)
        det_df: pd.DataFrame | None = None
        if include_det:
            det_data: dict[str, Any] = {
                "scene_id": [0],
                "obs_idx": [0],
                "ra": [180.0],
                "dec": [0.0],
                "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            }
            if det_cs is not ...:
                det_data["cutout_size"] = pd.array([det_cs], dtype=pd.Int16Dtype())
            det_df = pd.DataFrame(det_data)
        forced_df: pd.DataFrame | None = None
        if forced_cs is not ...:
            forced_df = pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [0],
                    "local_object_id": [0],
                    "obj_ra": [180.0],
                    "obj_dec": [0.0],
                    "forced_flux": [10.0],
                    "forced_fluxerr": [2.0],
                    "cutout_size": pd.array([forced_cs], dtype=pd.Int16Dtype()),
                }
            )
        hist = SceneHistory()
        hist._append_visit(v0, det_df, forced_df, objs, scene_id=0)
        frame, _ = _assemble(
            [SceneExecutionResult(0, ct, objs, None, hist, {}, [])],
            simple_obstable,
            declared_columns=declared,
            stamp_size=51,
        )
        return frame

    # Case 1: cutout_size absent -> only {A}.
    f1 = _run_case(float(ra_b), float(dec_b), declared=())
    assert list(f1["truth"].iloc[0]["truth_id"]) == [0]

    # Case 2: detection cutout_size=102 (Int16) -> {A, B}.
    f2 = _run_case(float(ra_b), float(dec_b), det_cs=102)
    assert list(f2["truth"].iloc[0]["truth_id"]) == [0, 1]

    # Case 3: detection cutout_size=30 < stamp_size=51 -> max(51, 30) == 51 includes neighbor at 20 px.
    f3 = _run_case(float(ra_c), float(dec_c), det_cs=30)
    assert list(f3["truth"].iloc[0]["truth_id"]) == [0, 1]

    # Case 4: dual det+forced row with det=30, forced=102 -> det wins (W=51) -> {A}.
    f4 = _run_case(float(ra_b), float(dec_b), det_cs=30, forced_cs=102)
    assert list(f4["truth"].iloc[0]["truth_id"]) == [0]
    assert int(f4["lightcurve"].iloc[0]["cutout_size"].iloc[0]) == 30

    # Case 5: dual det+forced row with det=pd.NA, forced=102 -> det wins (<NA> -> W=51) -> {A}.
    f5 = _run_case(float(ra_b), float(dec_b), det_cs=pd.NA, forced_cs=102)
    assert list(f5["truth"].iloc[0]["truth_id"]) == [0]
    assert pd.isna(f5["lightcurve"].iloc[0]["cutout_size"].iloc[0])

    # Case 6: dual row where det omits cutout_size column while declared on det+forced -> det wins (W=51).
    f6 = _run_case(float(ra_b), float(dec_b), forced_cs=102)
    assert list(f6["truth"].iloc[0]["truth_id"]) == [0]
    assert pd.isna(f6["lightcurve"].iloc[0]["cutout_size"].iloc[0])

    # Case 7: forced-only visit with forced=102 -> {A, B}.
    f7 = _run_case(float(ra_b), float(dec_b), forced_cs=102, include_det=False)
    assert list(f7["truth"].iloc[0]["truth_id"]) == [0, 1]
    assert int(f7["lightcurve"].iloc[0]["cutout_size"].iloc[0]) == 102

    # Case 8: forced-only declaration on a dual row -> forced supplies width (W=102) -> {A, B}.
    f8 = _run_case(
        float(ra_b),
        float(dec_b),
        forced_cs=102,
        include_det=True,
        declared=(ColumnSpec("cutout_size", "forced", pd.Int16Dtype()),),
    )
    assert list(f8["truth"].iloc[0]["truth_id"]) == [0, 1]
    assert int(f8["lightcurve"].iloc[0]["cutout_size"].iloc[0]) == 102


@pytest.mark.parametrize("source", ("detection", "forced"))
@pytest.mark.parametrize("widths, expected_tids", [((102, 30), [0, 1]), ((30, 102), [0, 2])])
def test_truth_map_per_row_cutout_size_multivisit_lexsort(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    source: Literal["detection", "forced"],
    widths: tuple[int, int],
    expected_tids: list[int],
) -> None:
    """Multi-visit out-of-order rows use per-row lexsorted width, never a per-object max."""
    obstable = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0, 180.0],
                "dec": [0.0, 0.0],
                "time": [60000.0, 60001.0],
                "filter": ["r", "g"],
            }
        ),
        pixel_scale=0.2,
        survey_name="multivisit_cs",
    )
    ra_b1, dec_b1 = tangent_to_sky(7.2, 0.0, 180.0, 0.0)
    ra_b2, dec_b2 = tangent_to_sky(-7.2, 0.0, 180.0, 0.0)
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [obs_dict(obs_idx=0, mjd=60000.0, flux=100.0), obs_dict(obs_idx=1, mjd=60001.0, flux=100.0)],
            ),
            comp_row(1, float(ra_b1), float(dec_b1), [obs_dict(obs_idx=0, mjd=60000.0, flux=50.0)]),
            comp_row(2, float(ra_b2), float(dec_b2), [obs_dict(obs_idx=1, mjd=60001.0, flux=50.0)]),
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    objs = _make_obj_df(scene_id=0, local_object_id=0, ra=180.0, dec=0.0, first_mjd=60000.0)

    def _visit_frames(obs_idx: int, width: int) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        if source == "detection":
            return (
                pd.DataFrame(
                    {
                        "scene_id": [0],
                        "obs_idx": [obs_idx],
                        "ra": [180.0],
                        "dec": [0.0],
                        "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
                        "cutout_size": pd.array([width], dtype=pd.Int16Dtype()),
                    }
                ),
                None,
            )
        return (
            None,
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [obs_idx],
                    "local_object_id": [0],
                    "obj_ra": [180.0],
                    "obj_dec": [0.0],
                    "forced_flux": [10.0],
                    "forced_fluxerr": [2.0],
                    "cutout_size": pd.array([width], dtype=pd.Int16Dtype()),
                }
            ),
        )

    # Append visit 1 before visit 0 so lexsort reorders row indices to [1, 0].
    v0 = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.3, None)
    v1 = VisitContext(1, 60001.0, "g", 0.2, 0.0, 0.3, None)
    hist = SceneHistory()
    hist._append_visit(v1, *_visit_frames(1, widths[1]), objs, scene_id=0)
    hist._append_visit(v0, *_visit_frames(0, widths[0]), objs, scene_id=0)
    frame, _ = _assemble(
        [SceneExecutionResult(0, ct, objs, None, hist, {}, [])],
        obstable,
        declared_columns=(ColumnSpec("cutout_size", source, pd.Int16Dtype()),),
        stamp_size=51,
    )
    lc = frame["lightcurve"].iloc[0]
    assert list(lc["obs_idx"]) == [0, 1]
    assert list(lc["cutout_size"]) == list(widths)
    assert list(frame["truth"].iloc[0]["truth_id"]) == expected_tids


@pytest.mark.parametrize("rotation_deg, expected_tids", [(0.0, [0]), (35.0, [0, 1])])
def test_truth_map_cutout_size_rotation_sensitivity(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    rotation_deg: float,
    expected_tids: list[int],
) -> None:
    """Neighbor at 56 px East lies outside 102 px stamp at 0 deg and inside at 35 deg."""
    obstable = simple_obstable.copy()
    obstable.add_column("rotation", np.full(len(obstable), rotation_deg))
    # 56 px * 0.2 arcsec/px = 11.2" East; half-width of 102 px is 51 px.
    # At 0 deg: |u| = 56 > 51 (excluded); at 35 deg: |56 cos 35| = 45.87, |56 sin 35| = 32.12 <= 51.
    ra_b, dec_b = tangent_to_sky(11.2, 0.0, 180.0, 0.0)
    nf = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(obs_idx=0, mjd=60000.0, flux=100.0)]),
            comp_row(1, float(ra_b), float(dec_b), [obs_dict(obs_idx=0, mjd=60000.0, flux=50.0)]),
        ]
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    objs = _make_obj_df(scene_id=0, local_object_id=0, ra=180.0, dec=0.0, first_mjd=60000.0)
    det_df = pd.DataFrame(
        {
            "scene_id": [0],
            "obs_idx": [0],
            "ra": [180.0],
            "dec": [0.0],
            "local_object_id": pd.array([0], dtype=pd.Int64Dtype()),
            "cutout_size": pd.array([102], dtype=pd.Int16Dtype()),
        }
    )
    hist = SceneHistory()
    hist._append_visit(
        VisitContext(0, 60000.0, "r", 0.2, rotation_deg, 0.3, None), det_df, None, objs, scene_id=0
    )
    frame, _ = _assemble(
        [SceneExecutionResult(0, ct, objs, None, hist, {}, [])],
        obstable,
        declared_columns=(ColumnSpec("cutout_size", "detection", pd.Int16Dtype()),),
        stamp_size=51,
    )
    assert list(frame["truth"].iloc[0]["truth_id"]) == expected_tids
