"""Unit and lightcurvelynx integration tests for emulynx.components."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils.post_process_results import concat_results
from nested_pandas import NestedFrame

from emulynx.components import (
    DEFAULT_CLASS_LABEL,
    ClassRound,
    ComponentTable,
    SimulationRounds,
    build_component_table,
    extract_params_columns,
    format_grouped_id,
    format_singleton_group_id,
    resolve_param_patterns,
    simulation_rounds_to_class_rounds,
    validate_group_invariant_params,
)

_COMP_DTYPES: dict[str, Any] = {
    "truth_id": np.int64,
    "class_label": pd.StringDtype(),
    "part": np.int64,
    "row": np.int64,
    "group_id": pd.StringDtype(),
    "ra": np.float64,
    "dec": np.float64,
}
_OBS_DTYPES: dict[str, Any] = {
    "truth_id": np.int64,
    "class_label": pd.StringDtype(),
    "group_id": pd.StringDtype(),
    "ra": np.float64,
    "dec": np.float64,
    "obs_idx": np.int64,
    "mjd": np.float64,
    "filter": pd.StringDtype(),
    "flux_perfect": np.float64,
}


def test_group_id_formatting_escaping_and_validation() -> None:
    """group_id formatters escape delimiters cleanly and reject invalid types/values."""
    assert format_grouped_id("glSNIa", 0, 42) == "glSNIa:r0:42"
    assert format_grouped_id("glSNIa", 1, "sys_a") == "glSNIa:r1:sys_a"
    assert format_grouped_id("glSNIa", 0, np.int64(7)) == "glSNIa:r0:7"
    assert format_singleton_group_id("SNIa", 0, 7) == "SNIa:s0:7"

    assert format_grouped_id("A:r0", 0, "1") != format_grouped_id("A", 0, "r0:1")
    assert format_grouped_id("A\\B", 0, "1") != format_grouped_id("AB", 0, "1")
    assert format_grouped_id("SNIa", 0, 0) != format_singleton_group_id("SNIa", 0, 0)

    for bad_val in (None, pd.NA, True, False, np.bool_(True), 1.5, float("nan"), "", [1, 2], np.array([1])):
        with pytest.raises(ValueError):
            format_grouped_id("gl", 0, bad_val)

    for fn, args in (
        (format_grouped_id, ("", 0, 1)),
        (format_grouped_id, ("gl", -1, 1)),
        (format_singleton_group_id, ("sn", -1, 0)),
        (format_singleton_group_id, ("sn", 0, -1)),
        (format_singleton_group_id, ("", 0, 0)),
    ):
        with pytest.raises(ValueError):
            fn(*args)


def test_resolve_param_patterns() -> None:
    """resolve_param_patterns handles exact and node.* wildcards and rejects invalid patterns."""
    available = ["host.bulge_flux_r", "host.disc_flux_r", "lens.system_id", "sn.ra", "other.x"]
    resolved = resolve_param_patterns(
        available, ["lens.system_id", "host.*", "host.bulge_flux_r"], class_label="glSNIa"
    )
    assert resolved == ("host.bulge_flux_r", "host.disc_flux_r", "lens.system_id")
    assert resolve_param_patterns(available, (), class_label="glSNIa") == ()

    for bad_pat in (
        "host.missing",
        "unlinked.*",
        "",
        "*",
        "*.ra",
        "host.flux_*",
        "host.",
        ".ra",
        "a.b.*",
        "no_dot",
    ):
        with pytest.raises(ValueError, match="glSNIa"):
            resolve_param_patterns(available, [bad_pat], class_label="glSNIa")


def test_per_survey_filtering_truth_id_and_monotonic_part(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Zero-visit rows are excluded before truth_id assignment; part advances monotonically."""
    p0 = make_nested_frame(
        [
            comp_row(
                5,
                10.0,
                -5.0,
                [
                    obs_dict(2, 60002.0, 100.0, "r", 0),
                    obs_dict(0, 60000.0, 50.0, "g", 0),
                    obs_dict(1, 60001.0, 80.0, "r", 1),
                ],
            ),
            comp_row(2, 11.0, -4.0, []),
            comp_row(1, 12.0, -3.0, [obs_dict(1, 60001.0, 80.0, "r", 1)]),
        ]
    )
    p1 = make_nested_frame([comp_row(ra=15.0, lc=[obs_dict(3, 60003.0, 20.0, "i", 1)])])
    p2 = make_nested_frame(
        [
            comp_row(9, 20.0, 1.0, [obs_dict(5, 60005.0, 30.0, "r", 0)]),
            comp_row(3, 21.0, 2.0, [obs_dict(4, 60004.0, 40.0, "g", 0)]),
        ]
    )
    other = make_nested_frame([comp_row(ra=30.0, dec=3.0, lc=[obs_dict(0, 60000.0, 10.0, "r", 0)])])

    ct1 = build_component_table({"SNIa": [ClassRound((p0, p1, p2))], "AGN": other}, survey_idx=0)
    ct2 = build_component_table({"AGN": other, "SNIa": [ClassRound((p0, p1, p2))]}, survey_idx=0)
    pd.testing.assert_frame_equal(ct1.components, ct2.components)
    pd.testing.assert_frame_equal(ct1.observations, ct2.observations)

    assert len(ct1) == 4
    assert ct1.components["truth_id"].tolist() == [0, 1, 2, 3]
    assert ct1.components["class_label"].tolist() == ["AGN", "SNIa", "SNIa", "SNIa"]
    assert ct1.components["part"].tolist() == [0, 0, 2, 2]
    assert ct1.components["row"].tolist() == [0, 5, 3, 9]

    obs1 = ct1.observations[ct1.observations["truth_id"] == 1]
    assert obs1["obs_idx"].tolist() == [0, 2]
    assert obs1["mjd"].tolist() == [60000.0, 60002.0]

    empty_ct = build_component_table({"SNIa": [ClassRound((p0, p1, p2))]}, survey_idx=99)
    assert len(empty_ct) == 0 and empty_ct.params == {}
    assert empty_ct.components.columns.tolist() == list(_COMP_DTYPES)
    assert empty_ct.observations.columns.tolist() == list(_OBS_DTYPES)
    assert empty_ct.components.dtypes.to_dict() == _COMP_DTYPES
    assert empty_ct.observations.dtypes.to_dict() == _OBS_DTYPES


def test_grouped_multi_round_and_cross_storage_singleton_parity(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Grouped multi-part/multi-round namespacing and storage-independent singleton group_id parity."""
    lc_a = [obs_dict(0, 60000.0, 10.0)]
    lc_b = [obs_dict(1, 60001.0, 20.0)]

    r0_p0 = make_nested_frame([comp_row(ra=1.0, dec=1.0, lc=lc_a)], params={"lens.system_id": [0]})
    r0_p1 = make_nested_frame([comp_row(ra=1.0002, dec=1.0, lc=lc_b)], params={"lens.system_id": [0]})
    r1_p0 = make_nested_frame([comp_row(ra=2.0, dec=2.0, lc=lc_a)], params={"lens.system_id": [0]})

    ct = build_component_table(
        {"gl": [ClassRound((r0_p0, r0_p1)), ClassRound((r1_p0,))]},
        survey_idx=0,
        group_cols={"gl": "lens.system_id"},
    )
    assert ct.components["part"].tolist() == [0, 1, 2]
    assert ct.components["group_id"].tolist() == ["gl:r0:0", "gl:r0:0", "gl:r1:0"]

    u0 = make_nested_frame([comp_row(0, 5.0, 5.0, lc_a), comp_row(1, 5.5, 5.5, [])])
    u1 = make_nested_frame([comp_row(ra=6.0, dec=6.0, lc=lc_b)])
    ct_parts = build_component_table({"SNIa": [ClassRound((u0, u1))]}, survey_idx=0)
    ct_concat = build_component_table({"SNIa": concat_results([u0, u1])}, survey_idx=0)

    assert ct_parts.components["truth_id"].tolist() == ct_concat.components["truth_id"].tolist()
    assert ct_parts.components["group_id"].tolist() == ["SNIa:s0:0", "SNIa:s0:1"]
    assert ct_concat.components["group_id"].tolist() == ["SNIa:s0:0", "SNIa:s0:1"]
    assert ct_parts.components["part"].tolist() == [0, 1]
    assert ct_concat.components["part"].tolist() == [0, 0]

    p_int = make_nested_frame([comp_row(ra=1.0, dec=1.0, lc=lc_a)], params={"lens.system_id": [42]})
    p_str = make_nested_frame([comp_row(ra=1.1, dec=1.0, lc=lc_a)], params={"lens.system_id": ["42"]})
    with pytest.raises(ValueError, match="mixes"):
        build_component_table(
            {"gl": [ClassRound((p_int, p_str))]}, survey_idx=0, group_cols={"gl": "lens.system_id"}
        )
    with pytest.raises(TypeError, match="ClassRound"):
        build_component_table({"SNIa": [u0, u1]}, survey_idx=0)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="glSN1a"):
        build_component_table({"SNIa": u0}, survey_idx=0, group_cols={"glSN1a": "lens.system_id"})

    # Arrow dictionary<string> group_col is supported via fallback; invalid group_col values fail cleanly.
    p_dict_str = make_nested_frame(
        [comp_row(ra=1.0, dec=1.0, lc=lc_a)],
        params={"lens.system_id": ["sys_a"]},
        params_arrow_types={"lens.system_id": pa.dictionary(pa.int32(), pa.string())},
    )
    ct_dict_str = build_component_table({"gl": p_dict_str}, survey_idx=0, group_cols={"gl": "lens.system_id"})
    assert ct_dict_str.components["group_id"].tolist() == ["gl:r0:sys_a"]

    for bad_gval in (None, "", True, 1.5):
        p_bad_g = make_nested_frame(
            [comp_row(ra=1.0, dec=1.0, lc=lc_a)], params={"lens.system_id": [bad_gval]}
        )
        with pytest.raises(ValueError, match="group_col"):
            build_component_table({"gl": p_bad_g}, survey_idx=0, group_cols={"gl": "lens.system_id"})

    # Bare str/bytes rejected upfront for supplied classes (including "" and 0-active), ignored for absent.
    empty_s0 = make_nested_frame([comp_row(lc=[obs_dict(0, survey_idx=1)])], params={"sn.z": [0.2]})
    for kwargs in (
        {"group_invariant_params": {"SNIa": ""}},
        {"params": {"EmptyClass": "sn.z"}},
        {"group_invariant_params": {"EmptyClass": b"sn.z"}},
    ):
        with pytest.raises(ValueError, match="str/bytes"):
            build_component_table({"SNIa": u0, "EmptyClass": empty_s0}, survey_idx=0, **kwargs)  # type: ignore[arg-type]
    ct_abs = build_component_table(
        {"SNIa": u0},
        survey_idx=0,
        params={"Absent": "sn.z"},
        group_invariant_params={"Absent": "sn.z"},  # type: ignore[dict-item]
    )
    assert len(ct_abs) == 1
    validate_group_invariant_params(ct_abs.components, ct_abs.params, {"Absent": "sn.z"})  # type: ignore[dict-item]


def test_flux_clamping_ignored_columns_and_zero_row_plain_df(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Negative/-0.0 fluxes clamp to +0.0, ignored cols may be absent, 0-row plain DF skips cleanly."""
    nf = make_nested_frame(
        [comp_row(ra=10.0, dec=-20.0, lc=[obs_dict(0, 60000.0, -5.0, "r"), obs_dict(1, 60001.0, -0.0, "g")])],
        include_ignored_cols=False,
        categorical_filter=True,
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0)
    assert len(ct) == 1
    flux = ct.observations["flux_perfect"].to_numpy()
    np.testing.assert_array_equal(flux, np.array([0.0, 0.0], dtype=np.float64))
    assert not np.any(np.signbit(flux))
    assert ct.observations["filter"].dtype == pd.StringDtype()
    assert ct.observations["filter"].tolist() == ["r", "g"]

    empty_plain = pd.DataFrame(columns=["id", "ra", "dec", "lightcurve"])
    assert len(build_component_table({"SNIa": empty_plain}, survey_idx=0)) == 0
    ct_after = build_component_table(
        {"SNIa": [ClassRound((empty_plain, make_nested_frame([comp_row()])))]}, survey_idx=0
    )
    assert ct_after.components["part"].tolist() == [1]
    with pytest.raises(ValueError, match="missing required columns"):
        build_component_table({"SNIa": pd.DataFrame(columns=["id", "ra", "dec"])}, survey_idx=0)


@pytest.mark.parametrize(
    ("make_rows", "match"),
    [
        (lambda cr, od: [cr(row_id=pd.NA)], "id"),
        (lambda cr, od: [cr(lc=[od(obs_idx=pd.NA)])], "obs_idx"),
        (lambda cr, od: [cr(lc=[od(survey_idx=pd.NA)])], "survey_idx"),
        (
            lambda cr, od: [cr(lc=[od(0, survey_idx=0), od(pd.NA, 60001.0, 6.0, "g", survey_idx=1)])],
            "obs_idx",
        ),
        (lambda cr, od: [cr(lc=[od(flux=float("nan"))])], "flux_perfect"),
        (lambda cr, od: [cr(dec=95.0)], "dec"),
        (lambda cr, od: [cr(ra=float("nan"))], "ra/dec"),
        (lambda cr, od: [cr(lc=[od(mjd=float("inf"))])], "mjd"),
        (lambda cr, od: [cr(3, 1.0, 1.0), cr(3, 2.0, 2.0)], "Duplicate"),
        (lambda cr, od: [cr(lc=[od(7, 60000.0, 1.0), od(7, 60001.0, 2.0)])], "Duplicate"),
    ],
)
def test_invalid_inputs_rejected(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_rows: Callable[..., list[dict[str, Any]]],
    match: str,
) -> None:
    """Missing IDs, non-finite coordinates/flux/MJD, bad dec, and duplicates raise ValueError."""
    with pytest.raises(ValueError, match=match):
        build_component_table({"SNIa": make_nested_frame(make_rows(comp_row, obs_dict))}, survey_idx=0)


def test_params_projection_arrow_multichunk_list_normalization_and_dict(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Params projection handles non-RangeIndex, multi-chunk Arrow, List/FixedSizeList, and dicts."""
    lc0 = [obs_dict(0, 60000.0, 10.0)]
    lc1 = [obs_dict(1, 60001.0, 20.0)]
    lc_other = [obs_dict(1, 60001.0, 20.0, survey_idx=1)]

    nf_sliced = make_nested_frame(
        [comp_row(20, 1.0, 1.0, lc0), comp_row(5, 2.0, 2.0, []), comp_row(10, 3.0, 3.0, lc1)],
        params={"host.flux_r": [100.0, 200.0, 300.0], "host.n": [1.0, 4.0, 2.5], "unused.x": [9.0, 8.0, 7.0]},
        index=[10, 4, 7],
    )
    ct_sliced = build_component_table(
        {"SNIa": nf_sliced, "EmptyInS0": make_nested_frame([comp_row(lc=lc_other)])},
        survey_idx=0,
        params={"SNIa": ("host.*",), "AbsentClass": ("foo.*",), "EmptyInS0": ("never_checked.*",)},
        group_invariant_params={"AbsentClass": ("bar.*",), "EmptyInS0": ("never_checked.*",)},
    )
    assert list(ct_sliced.params.keys()) == ["SNIa"]
    assert ct_sliced.params["SNIa"].columns.tolist() == ["host.flux_r", "host.n"]
    assert ct_sliced.params["SNIa"].index.tolist() == [0, 1]
    assert ct_sliced.params["SNIa"]["host.flux_r"].to_list() == [300.0, 100.0]

    part_multi = make_nested_frame(
        [comp_row(0, 1.0, 1.0, lc0), comp_row(1, 1.1, 1.0, lc1)],
        params={"host.vec": [[1.0, 2.0], [3.0, 4.0]], "host.val": [10.0, 20.0]},
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2)},
    )
    part_single = make_nested_frame(
        [comp_row(ra=2.0, dec=2.0, lc=lc0)],
        params={"host.vec": [[5.0, 6.0]], "host.val": [30.0]},
        params_arrow_types={"host.vec": pa.list_(pa.float64())},
    )
    multi_chunk = concat_results([part_multi, part_multi])
    assert extract_params_columns(multi_chunk, ["host.val"], row_indices=np.array([0, 3]))[
        "host.val"
    ].to_list() == [10.0, 20.0]

    ct_vec = build_component_table(
        {"SNIa": [ClassRound((part_multi, part_single))]}, survey_idx=0, params={"SNIa": ("host.*",)}
    )
    vec_series = ct_vec.params["SNIa"]["host.vec"]
    assert isinstance(vec_series.dtype, pd.ArrowDtype)
    assert vec_series.dtype.pyarrow_dtype == pa.list_(pa.float64())
    assert vec_series.to_list() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    nf_dict = make_nested_frame(
        [comp_row(2, 1.0, 1.0, lc0), comp_row(1, 2.0, 2.0, lc1)],
        params={"host.flux_r": [50.0, 60.0]},
        params_as_dict=True,
        index=[8, 3],
    )
    ct_dict = build_component_table({"SNIa": nf_dict}, survey_idx=0, params={"SNIa": ("host.flux_r",)})
    assert ct_dict.params["SNIa"]["host.flux_r"].to_list() == [60.0, 50.0]

    for bad_frame in (part_multi, nf_dict):
        with pytest.raises(ValueError, match="missing"):
            extract_params_columns(bad_frame, ["host.missing"])

    null_struct = pa.array([{"host.val": 1.0}, None], type=pa.struct([("host.val", pa.float64())]))
    df_null = pd.DataFrame({"params": pd.Series(null_struct, dtype=pd.ArrowDtype(null_struct.type))})
    with pytest.raises(ValueError, match="Null"):
        extract_params_columns(df_null, ["host.val"])

    part_str = make_nested_frame(
        [comp_row(ra=3.0, dec=3.0, lc=lc0)], params={"host.vec": [[5.0, 6.0]], "host.val": ["thirty"]}
    )
    part_dict = make_nested_frame(
        [comp_row(ra=3.0, dec=3.0, lc=lc0)],
        params={"host.vec": [[5.0, 6.0]], "host.val": [30.0]},
        params_as_dict=True,
    )
    for bad_part, pat in ((part_str, "host.val"), (part_dict, "Arrow|dict")):
        with pytest.raises(ValueError, match=pat):
            build_component_table(
                {"SNIa": [ClassRound((part_multi, bad_part))]}, survey_idx=0, params={"SNIa": ("host.*",)}
            )


def test_group_invariant_params_validation(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """group_invariant_params validates scalars, NaN==NaN, and mixed Arrow list types across parts."""
    p0 = make_nested_frame(
        [comp_row(0, 1.0, 1.0), comp_row(1, 1.001, 1.0)],
        params={
            "lens.system_id": [0, 0],
            "host.flux_r": [100.0, 100.0],
            "host.opt": [float("nan"), float("nan")],
            "host.vec": [[1.0, float("nan")], [1.0, float("nan")]],
        },
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2)},
    )
    p1 = make_nested_frame(
        [comp_row(ra=1.002, dec=1.0)],
        params={
            "lens.system_id": [0],
            "host.flux_r": [100.0],
            "host.opt": [float("nan")],
            "host.vec": [[1.0, float("nan")]],
        },
        params_arrow_types={"host.vec": pa.list_(pa.float64())},
    )
    ct = build_component_table(
        {"glSNIa": [ClassRound((p0, p1))]},
        survey_idx=0,
        group_cols={"glSNIa": "lens.system_id"},
        params={"glSNIa": ("host.flux_r",)},
        group_invariant_params={"glSNIa": ("host.*",)},
    )
    assert ct.params["glSNIa"].columns.tolist() == ["host.flux_r"]

    # Cross-part mismatch names node, field, class_label, and group_id
    p1_bad = make_nested_frame(
        [comp_row(ra=1.002, dec=1.0)],
        params={
            "lens.system_id": [0],
            "host.flux_r": [999.0],
            "host.opt": [float("nan")],
            "host.vec": [[1.0, float("nan")]],
        },
        params_arrow_types={"host.vec": pa.list_(pa.float64())},
    )
    with pytest.raises(ValueError) as exc_info:
        build_component_table(
            {"glSNIa": [ClassRound((p0, p1_bad))]},
            survey_idx=0,
            group_cols={"glSNIa": "lens.system_id"},
            group_invariant_params={"glSNIa": ("host.*",)},
        )
    msg = str(exc_info.value)
    assert "host" in msg and "host.flux_r" in msg and "glSNIa" in msg and "glSNIa:r0:0" in msg

    # Within-part scalar and vector mismatches
    for field, vals in (("host.z", [0.4, 0.5]), ("host.sed", [[1.0, 2.0], [1.0, 3.0]])):
        nf_bad = make_nested_frame(
            [comp_row(0, 10.0), comp_row(1, 10.1)], params={"lens.system_id": [0, 0], field: vals}
        )
        with pytest.raises(ValueError, match=field):
            build_component_table(
                {"glSNIa": nf_bad},
                survey_idx=0,
                group_cols={"glSNIa": "lens.system_id"},
                group_invariant_params={"glSNIa": (field,)},
            )

    validate_group_invariant_params(ct.components, ct.params, {"Absent": ("host.*",)})


def test_component_table_select(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """ComponentTable.select slices components, observations, and params in canonical truth_id order."""
    nf_sn = make_nested_frame(
        [
            comp_row(0, 1.0, 1.0, [obs_dict(0, 60000.0, 10.0), obs_dict(2, 60002.0, 12.0)]),
            comp_row(1, 2.0, 2.0, [obs_dict(1, 60001.0, 20.0, "g")]),
            comp_row(2, 3.0, 3.0, [obs_dict(0, 60000.0, 30.0)]),
        ],
        params={"sn.z": [0.1, 0.2, 0.3]},
    )
    nf_agn = make_nested_frame([comp_row(ra=4.0, dec=4.0)], params={"agn.z": [1.5]})
    ct = build_component_table(
        {"AGN": nf_agn, "SNIa": nf_sn},
        survey_idx=0,
        params={"AGN": ("agn.z",), "SNIa": ("sn.z",)},
    )

    # Non-contiguous multi-class selection with duplicates
    sub = ct.select([3, 0, 1, 3])
    assert isinstance(sub, ComponentTable) and len(sub) == 3
    assert sub.components["truth_id"].tolist() == [0, 1, 3]
    assert sub.observations["truth_id"].tolist() == [0, 1, 1, 3]
    assert sub.params["AGN"].index.tolist() == [0]
    assert sub.params["SNIa"].index.tolist() == [1, 3]
    assert sub.params["SNIa"]["sn.z"].to_list() == [0.1, 0.3]

    # Contiguous slice fast path
    sub_contig = ct.select([1, 2])
    assert sub_contig.observations["truth_id"].tolist() == [1, 1, 2]
    assert list(sub_contig.params.keys()) == ["SNIa"]

    empty_sub = ct.select([])
    assert len(empty_sub) == 0 and empty_sub.params == {}

    # Mutating returned empty frames must not corrupt cached empty-frame templates.
    empty_built = build_component_table({})
    for empty_tbl in (empty_sub, empty_built):
        empty_tbl.components["extra"] = pd.Series([], dtype=np.int64)
        empty_tbl.components.loc[0, "truth_id"] = 999
        empty_tbl.observations["extra_obs"] = pd.Series([], dtype=np.float64)
        empty_tbl.observations.loc[0, "obs_idx"] = 777
    for fresh_empty in (ct.select([]), build_component_table({})):
        assert len(fresh_empty.components) == 0 and len(fresh_empty.observations) == 0
        assert fresh_empty.components.dtypes.to_dict() == _COMP_DTYPES
        assert fresh_empty.observations.dtypes.to_dict() == _OBS_DTYPES

    with pytest.raises(KeyError):
        ct.select([0, 99])
    for empty_tbl in (build_component_table({}), ct.select([])):
        with pytest.raises(KeyError, match="empty ComponentTable"):
            empty_tbl.select([0])


def test_component_table_uint64_overflow_rejected(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Out-of-range uint64 >= 2**63 raises OverflowError/ValueError across entry points."""
    nf = make_nested_frame([comp_row()], params={"sn.z": [0.2]})
    ct = build_component_table({"SNIa": nf}, survey_idx=0, params={"SNIa": ("sn.z",)})

    bad_ids = np.array([1 << 63], dtype=np.uint64)
    with pytest.raises(OverflowError):
        ct.select(bad_ids)
    with pytest.raises(OverflowError):
        extract_params_columns(nf, ["sn.z"], row_indices=bad_ids)  # type: ignore[arg-type]

    bad_id_frame = nf.copy()
    bad_id_frame["id"] = pd.Series(bad_ids)
    with pytest.raises(ValueError, match="int64"):
        build_component_table({"SNIa": bad_id_frame}, survey_idx=0)

    bad_ra_frame = nf.copy()
    bad_ra_frame["ra"] = pd.Series([True], dtype=object)
    with pytest.raises(ValueError, match="ra"):
        build_component_table({"SNIa": bad_ra_frame}, survey_idx=0)
    with pytest.raises(ValueError, match="str/bytes"):
        build_component_table({"SNIa": nf}, survey_idx=0, params={"SNIa": "sn.z"})  # type: ignore[dict-item]


def test_dict_params_lossless_int64_and_cross_part_compatibility(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Dict params preserve exact >2**53 ints with None/pd.NA and reject incompatible types."""
    nf_big_int = make_nested_frame(
        [comp_row(i, 10.0 + 0.1 * i, 0.0, [obs_dict(0, 60000.0, 5.0 + i)]) for i in range(3)],
        params={"lens.system_id": [1, 1, 2], "lens.big_key": [1 << 53, (1 << 53) + 1, None]},
        params_as_dict=True,
    )
    with pytest.raises(ValueError, match="lens.big_key"):
        build_component_table(
            {"glSNIa": nf_big_int},
            survey_idx=0,
            group_cols={"glSNIa": "lens.system_id"},
            group_invariant_params={"glSNIa": ("lens.big_key",)},
        )

    nf_p0 = make_nested_frame(
        [comp_row(ra=10.0, lc=[obs_dict(0, 60000.0, 5.0)])],
        params={"sn.big": [(1 << 53) + 1], "sn.val": [1.5]},
        params_as_dict=True,
    )
    nf_p1 = make_nested_frame(
        [comp_row(ra=11.0, lc=[obs_dict(1, 60001.0, 5.0)])],
        params={"sn.big": [None], "sn.val": [pd.NA]},
        params_as_dict=True,
    )
    ct_null = build_component_table(
        {"SNIa": [ClassRound((nf_p0, nf_p1))]}, survey_idx=0, params={"SNIa": ("sn.big", "sn.val")}
    )
    assert ct_null.params["SNIa"]["sn.big"].iloc[0] == (1 << 53) + 1
    assert pd.isna(ct_null.params["SNIa"]["sn.big"].iloc[1])
    assert ct_null.params["SNIa"]["sn.val"].iloc[0] == 1.5
    assert pd.isna(ct_null.params["SNIa"]["sn.val"].iloc[1])

    # Mixed int (>2**53) and float dict params remain lossless (within-part and cross-part).
    nf_mixed_big = make_nested_frame(
        [comp_row(i, 10.0 + 0.1 * i, 0.0, [obs_dict(0, 60000.0, 5.0 + i)]) for i in range(3)],
        params={"lens.system_id": [1, 1, 2], "lens.mixed_key": [1 << 53, (1 << 53) + 1, 0.0]},
        params_as_dict=True,
    )
    with pytest.raises(ValueError, match="lens.mixed_key"):
        build_component_table(
            {"glSNIa": nf_mixed_big},
            survey_idx=0,
            group_cols={"glSNIa": "lens.system_id"},
            group_invariant_params={"glSNIa": ("lens.mixed_key",)},
        )
    p_big_int = make_nested_frame([comp_row()], params={"sn.mixed": [(1 << 53) + 1]}, params_as_dict=True)
    p_flt = make_nested_frame([comp_row(ra=11.0)], params={"sn.mixed": [0.0]}, params_as_dict=True)
    ct_xpart_mixed = build_component_table(
        {"SNIa": [ClassRound((p_big_int, p_flt))]}, survey_idx=0, params={"SNIa": ("sn.mixed",)}
    )
    assert ct_xpart_mixed.params["SNIa"]["sn.mixed"].iloc[0] == (1 << 53) + 1
    assert ct_xpart_mixed.params["SNIa"]["sn.mixed"].iloc[1] == 0.0

    nf_vec = make_nested_frame([comp_row()], params={"host.vec": [[1.0, 2.0]]}, params_as_dict=True)
    for bad_val in ("not_a_vector", 3.5):
        bad_other = make_nested_frame(
            [comp_row(ra=11.0)], params={"host.vec": [bad_val]}, params_as_dict=True
        )
        with pytest.raises(ValueError, match="Incompatible"):
            build_component_table(
                {"SNIa": [ClassRound((nf_vec, bad_other))]}, survey_idx=0, params={"SNIa": ("host.vec",)}
            )


def test_row_shuffle_determinism_and_non_range_obs_alignment(
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Row shuffling yields identical tables, non-RangeIndex aligns obs, and output dtypes match."""
    rows = [
        comp_row(10, 10.0, -1.0, [obs_dict(1, 60001.0, 11.0, "r")]),
        comp_row(2, 20.0, 2.0, [obs_dict(2, 60002.0, 22.0, "g")]),
        comp_row(7, 30.0, 3.0, [obs_dict(3, 60003.0, 33.0, "i")]),
    ]
    nf = make_nested_frame(rows, params={"sn.z": [0.1, 0.2, 0.3]}, index=[10, 4, 7])
    ct_a = build_component_table({"SNIa": nf}, survey_idx=0, params={"SNIa": ("sn.z",)})
    ct_b = build_component_table({"SNIa": nf.iloc[[2, 0, 1]]}, survey_idx=0, params={"SNIa": ("sn.z",)})

    pd.testing.assert_frame_equal(ct_a.components, ct_b.components)
    pd.testing.assert_frame_equal(ct_a.observations, ct_b.observations)
    pd.testing.assert_frame_equal(ct_a.params["SNIa"], ct_b.params["SNIa"])

    assert ct_a.components["row"].tolist() == [2, 7, 10]
    assert ct_a.observations["mjd"].tolist() == [60002.0, 60003.0, 60001.0]
    assert ct_a.observations["flux_perfect"].tolist() == [22.0, 33.0, 11.0]
    assert ct_a.params["SNIa"]["sn.z"].to_list() == [0.2, 0.3, 0.1]
    assert ct_a.components.dtypes.to_dict() == _COMP_DTYPES
    assert ct_a.observations.dtypes.to_dict() == _OBS_DTYPES


def test_lightcurvelynx_simulate_lightcurves_integration() -> None:
    """Real lightcurvelynx simulate_lightcurves (multi-batch + ResolvedStrongLensModel) ingests cleanly."""
    obstable = ObsTable(
        pd.DataFrame(
            {
                "ra": [180.0, 180.0],
                "dec": [0.0, 0.0],
                "time": [60000.0, 60005.0],
                "filter": ["r", "r"],
                "seeing": [0.7, 0.8],
            }
        ),
        radius=1.75,
        pixel_scale=0.2,
        survey_name="none",
    )
    pb = Passband(np.array([[5000.0, 1.0], [7000.0, 1.0]]), survey="none", filter_name="r")
    survey_info = SurveyInfo(
        obstable, passbands=PassbandGroup([pb]), noise_model=None, survey_name="none", validate=False
    )

    base_sn = ConstantSEDModel(brightness=100.0, ra=180.0, dec=0.0, redshift=0.2, t0=60000.0, node_label="sn")
    res_sn = simulate_lightcurves(
        base_sn,
        num_samples=5,
        survey_info=survey_info,
        batch_size=2,
        apply_saturation=False,
        progress_bar=False,
        rng=np.random.default_rng(123),
    )

    lensed_src = ConstantSEDModel(
        brightness=200.0, ra=180.0, dec=0.0, redshift=0.5, t0=60000.0, node_label="src"
    )
    lensed_model = ResolvedStrongLensModel(
        lensed_src,
        source_x=0.1,
        source_y=-0.05,
        image_x=np.array([0.5, -0.5]),
        image_y=np.array([0.2, -0.2]),
        macro_magnifications=np.array([3.0, 2.0]),
        time_delays=np.array([0.0, 2.0]),
        node_label="lens",
    )
    res_lensed = simulate_lightcurves(
        lensed_model,
        num_samples=3,
        survey_info=survey_info,
        batch_size=2,
        apply_saturation=False,
        progress_bar=False,
        rng=np.random.default_rng(456),
    )

    ct = build_component_table(
        {"SNIa": res_sn, "glSNIa": res_lensed},
        survey_idx=0,
        group_cols={"glSNIa": "lens.system_id"},
        params={"SNIa": ("sn.redshift",), "glSNIa": ("src.*", "lens.system_id")},
        group_invariant_params={"glSNIa": ("src.redshift", "src.brightness")},
    )

    assert len(ct) == 5 + 6
    gl_comps = ct.components[ct.components["class_label"] == "glSNIa"]
    assert gl_comps["group_id"].nunique() == 3
    assert set(gl_comps["group_id"]) == {"glSNIa:r0:0", "glSNIa:r0:1", "glSNIa:r0:2"}
    assert len(ct.observations) == (5 + 6) * 2
    assert float(ct.observations["flux_perfect"].min()) >= 0.0
    assert "src.redshift" in ct.params["glSNIa"].columns
    assert "lens.system_id" in ct.params["glSNIa"].columns
    assert "sn.redshift" in ct.params["SNIa"].columns


def test_validate_group_invariant_params_vectorized_scale_and_edge_cases() -> None:
    """Vectorized scalar group-invariant check handles 100k systems in <1s and all scalar dtypes."""
    comps = pd.DataFrame(
        {
            "truth_id": np.array([10, 20, 30, 40, 50], dtype=np.int64),
            "class_label": pd.Series("glSNIa", index=range(5), dtype=pd.StringDtype()),
            "group_id": pd.Series(["g0", "g0", "g0", "g1", "g1"], dtype=pd.StringDtype()),
        }
    )
    rev_idx = pd.Index([50, 40, 30, 20, 10], name="truth_id")
    params_df = pd.DataFrame(
        {
            "src.arrow_flt": pd.Series(
                pa.array([1.5, 1.5, float("nan"), None, float("nan")], type=pa.float64()),
                dtype=pd.ArrowDtype(pa.float64()),
                index=rev_idx,
            ),
            "src.arrow_int": pd.Series(
                pa.array([(1 << 53) + 1, (1 << 53) + 1, None, None, None], type=pa.int64()),
                dtype=pd.ArrowDtype(pa.int64()),
                index=rev_idx,
            ),
            "src.arrow_null": pd.Series(
                pa.array([None] * 5, type=pa.null()), dtype=pd.ArrowDtype(pa.null()), index=rev_idx
            ),
            "src.pd_int": pd.Series(
                [(1 << 53) + 2, (1 << 53) + 2, pd.NA, pd.NA, pd.NA], dtype=pd.Int64Dtype(), index=rev_idx
            ),
            "src.np_flt": pd.Series([3.0, 3.0, np.nan, np.nan, np.nan], dtype=np.float64, index=rev_idx),
        },
        index=rev_idx,
    )
    validate_group_invariant_params(comps, {"glSNIa": params_df}, {"glSNIa": ("src.*",)})

    with pd.option_context("mode.copy_on_write", True):
        validate_group_invariant_params(comps, {"glSNIa": params_df}, {"glSNIa": ("src.*",)})
    dup_params = pd.DataFrame(
        {"src.np_flt": [3.0, 3.0, 4.0, 3.0, 3.0]}, index=pd.Index([10, 10, 20, 30, 40], name="truth_id")
    )
    with pytest.raises(ValueError, match="unique truth_id"):
        validate_group_invariant_params(comps, {"glSNIa": dup_params}, {"glSNIa": ("src.np_flt",)})

    # Null group_id raises ValueError instead of negative-indexing factorize codes.
    null_gid_comps = comps.copy()
    null_gid_comps.loc[0, "group_id"] = pd.NA
    const_params = pd.DataFrame({"src.const": [1.0] * 5}, index=rev_idx)
    with pytest.raises(ValueError, match="cannot contain null"):
        validate_group_invariant_params(null_gid_comps, {"glSNIa": const_params}, {"glSNIa": ("src.const",)})

    bad_nan = params_df.copy()
    bad_nan["src.arrow_flt"] = pd.Series(
        pa.array([1.5, 1.5, 0.0, None, float("nan")], type=pa.float64()),
        dtype=pd.ArrowDtype(pa.float64()),
        index=rev_idx,
    )
    with pytest.raises(ValueError, match="src.arrow_flt.*glSNIa.*g0"):
        validate_group_invariant_params(comps, {"glSNIa": bad_nan}, {"glSNIa": ("src.arrow_flt",)})

    bad_int = params_df.copy()
    bad_int["src.arrow_int"] = pd.Series(
        pa.array([(1 << 53) + 1, 1 << 53, None, None, None], type=pa.int64()),
        dtype=pd.ArrowDtype(pa.int64()),
        index=rev_idx,
    )
    with pytest.raises(ValueError, match="src.arrow_int.*glSNIa.*g1"):
        validate_group_invariant_params(comps, {"glSNIa": bad_int}, {"glSNIa": ("src.arrow_int",)})

    # Scale test: 100,000 lensed systems (200,000 components) validated in < 1.0 s
    n_systems = 100_000
    n_rows = 2 * n_systems
    truth_ids = np.arange(n_rows, dtype=np.int64)
    group_ids = np.repeat(np.array([f"glSNIa:r0:{k}" for k in range(n_systems)], dtype=object), 2)
    large_comps = pd.DataFrame(
        {
            "truth_id": truth_ids,
            "class_label": pd.Series("glSNIa", index=range(n_rows), dtype=pd.StringDtype()),
            "group_id": pd.Series(group_ids, dtype=pd.StringDtype()),
        }
    )
    z_vals = np.repeat(np.linspace(0.1, 1.5, n_systems, dtype=np.float64), 2)
    z_vals[0:2] = np.nan
    big_int = np.repeat(np.arange(n_systems, dtype=np.int64) + (1 << 53), 2)
    large_params = pd.DataFrame(
        {
            "src.z": pd.Series(pa.array(z_vals), dtype=pd.ArrowDtype(pa.float64()), index=truth_ids),
            "src.key": pd.Series(pa.array(big_int), dtype=pd.ArrowDtype(pa.int64()), index=truth_ids),
            "lens.theta_e": pd.Series(z_vals + 0.5, dtype=np.float64, index=truth_ids),
        },
        index=pd.Index(truth_ids, name="truth_id"),
    )

    t0 = time.perf_counter()
    validate_group_invariant_params(
        large_comps, {"glSNIa": large_params}, {"glSNIa": ("src.*", "lens.theta_e")}
    )
    assert time.perf_counter() - t0 < 1.0

    bad_z = z_vals.copy()
    bad_z[-1] += 1e-6
    large_params_bad = large_params.copy()
    large_params_bad["src.z"] = pd.Series(
        pa.array(bad_z), dtype=pd.ArrowDtype(pa.float64()), index=large_params.index
    )
    t1 = time.perf_counter()
    with pytest.raises(ValueError, match="src.z.*glSNIa.*glSNIa:r0:99999"):
        validate_group_invariant_params(large_comps, {"glSNIa": large_params_bad}, {"glSNIa": ("src.z",)})
    assert time.perf_counter() - t1 < 1.0


def test_default_class_label_and_simulation_rounds(make_nested_frame: Callable[..., NestedFrame]) -> None:
    """DEFAULT_CLASS_LABEL and SimulationRounds normalize multi-round inputs and reject bad types."""
    assert DEFAULT_CLASS_LABEL == "default"

    r0 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ],
        params={"lens.system_id": [0]},
    )
    r1_p0 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 20.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 80.0, "survey_idx": 0, "obs_idx": 1}
                ],
            }
        ],
        params={"lens.system_id": [0]},
    )
    r1_p1 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 20.0002,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 60.0, "survey_idx": 0, "obs_idx": 1}
                ],
            }
        ],
        params={"lens.system_id": [0]},
    )

    sim_rounds = SimulationRounds([r0, ClassRound((r1_p0, r1_p1))])
    assert isinstance(sim_rounds.rounds, tuple)
    assert len(sim_rounds.rounds) == 2

    class_rounds = simulation_rounds_to_class_rounds(sim_rounds)
    assert len(class_rounds) == 2
    assert all(isinstance(cr, ClassRound) for cr in class_rounds)
    assert len(class_rounds[0].parts) == 1
    assert len(class_rounds[1].parts) == 2

    ct = build_component_table(
        {"glSNIa": class_rounds}, survey_idx=0, group_cols={"glSNIa": "lens.system_id"}
    )
    assert list(ct.components["group_id"]) == ["glSNIa:r0:0", "glSNIa:r1:0", "glSNIa:r1:0"]
    assert list(ct.components["part"]) == [0, 1, 2]

    with pytest.raises(ValueError, match="non-empty"):
        SimulationRounds([])

    for bad in (r0, ClassRound((r0,)), "round0.parquet", b"bytes", 123, [[r0, r1_p0]], [123]):
        with pytest.raises(TypeError):
            SimulationRounds(bad)  # type: ignore[arg-type]


def test_simulation_rounds_file_based_and_mixed_rejection(
    tmp_path: Path, make_nested_frame: Callable[..., NestedFrame], comp_row: Callable[..., dict[str, Any]]
) -> None:
    """File-backed SimulationRounds normalizes path rounds and rejects empty/mixed inputs."""
    from emulynx.components import simulation_rounds_to_file_rounds

    p0 = tmp_path / "r0.parquet"
    p1 = tmp_path / "r1_p0.parquet"
    p2 = tmp_path / "r1_p1.parquet"
    df = make_nested_frame([comp_row()])

    sr_files = SimulationRounds([p0, [str(p1), p2], str(p0)])
    assert sr_files.is_file_based is True
    assert sr_files.rounds == (p0, (p1, p2), p0)
    assert simulation_rounds_to_file_rounds(sr_files) == ((p0,), (p1, p2), (p0,))
    with pytest.raises(TypeError, match="file-backed|in-memory"):
        simulation_rounds_to_class_rounds(sr_files)

    sr_mem = SimulationRounds([df, ClassRound((df,))])
    assert sr_mem.is_file_based is False
    with pytest.raises(TypeError, match="file-backed|in-memory"):
        simulation_rounds_to_file_rounds(sr_mem)

    bad_empty_cases: tuple[Any, ...] = ([], [[]], [""], ["   "])
    for bad_empty in bad_empty_cases:
        with pytest.raises(ValueError):
            SimulationRounds(bad_empty)

    bad_mixed_cases: tuple[Any, ...] = ([df, p0], [ClassRound((df,)), [p0, p1]], [[df, df]], [[p0, df]])
    for bad_mixed in bad_mixed_cases:
        with pytest.raises(TypeError):
            SimulationRounds(bad_mixed)


def test_resolve_arrow_concat_type_and_dictionary_unification() -> None:
    """_resolve_arrow_concat_type unifies list/dict variants and widens narrow int8 dictionaries."""
    from emulynx.components import _concat_param_series, _resolve_arrow_concat_type

    assert (
        _resolve_arrow_concat_type([pa.float64(), pa.float64()], class_label="SNIa", field_name="sn.z")
        == pa.float64()
    )
    assert _resolve_arrow_concat_type(
        [pa.list_(pa.float64(), 2), pa.list_(pa.float64())], class_label="SNIa", field_name="host.vec"
    ) == pa.list_(pa.float64())
    assert _resolve_arrow_concat_type(
        [pa.list_(pa.float64()), pa.large_list(pa.float64())], class_label="SNIa", field_name="host.vec"
    ) == pa.large_list(pa.float64())
    with pytest.raises(ValueError, match="Incompatible cross-part Arrow dtypes"):
        _resolve_arrow_concat_type([pa.int64(), pa.float64()], class_label="SNIa", field_name="sn.x")

    # Narrow dictionary<int8, string> parts whose union exceeds 127 values widen to int32 without overflow.
    int8_dict = pa.dictionary(pa.int8(), pa.string())
    c0_100 = pa.array([f"a_{i}" for i in range(100)]).dictionary_encode().cast(int8_dict)
    c1_100 = pa.array([f"b_{i}" for i in range(100)]).dictionary_encode().cast(int8_dict)
    expected_200 = [f"a_{i}" for i in range(100)] + [f"b_{i}" for i in range(100)]
    s_i8_0 = pd.Series(c0_100, dtype=pd.ArrowDtype(int8_dict))
    s_i8_1 = pd.Series(c1_100, dtype=pd.ArrowDtype(int8_dict))
    out_i8 = _concat_param_series(
        [s_i8_0, s_i8_1],
        truth_ids=np.arange(200, dtype=np.int64),
        class_label="SNIa",
        field_name="host.cat",
    )
    assert out_i8.tolist() == expected_200
    assert out_i8.dtype == pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))

    # Multi-chunk dictionary<int8, string> Series (>127 keys across chunks) works for 1-part & multi-part.
    s_i8_2chunk = pd.Series(pa.chunked_array([c0_100, c1_100]), dtype=pd.ArrowDtype(int8_dict))
    out_i8_1part = _concat_param_series(
        [s_i8_2chunk],
        truth_ids=np.arange(200, dtype=np.int64),
        class_label="SNIa",
        field_name="host.cat",
    )
    assert out_i8_1part.tolist() == expected_200
    assert out_i8_1part.dtype == pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))

    s_i8_extra = pd.Series(
        pa.array(["c_0", "a_0"]).dictionary_encode().cast(int8_dict),
        dtype=pd.ArrowDtype(int8_dict),
    )
    out_i8_multi = _concat_param_series(
        [s_i8_2chunk, s_i8_extra],
        truth_ids=np.arange(202, dtype=np.int64),
        class_label="SNIa",
        field_name="host.cat",
    )
    assert out_i8_multi.tolist() == [*expected_200, "c_0", "a_0"]
    assert out_i8_multi.dtype == pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))

    # extract_params_columns on a multi-chunk Arrow struct with a 2-chunk 100+100-key int8 dict field.
    struct_c0 = pa.StructArray.from_arrays([c0_100], names=["host.cat"])
    struct_c1 = pa.StructArray.from_arrays([c1_100], names=["host.cat"])
    df_2chunk_struct = pd.DataFrame(
        {"params": pd.Series(pa.chunked_array([struct_c0, struct_c1]), dtype=pd.ArrowDtype(struct_c0.type))}
    )
    ext_all = extract_params_columns(df_2chunk_struct, ["host.cat"])["host.cat"]
    assert ext_all.tolist() == expected_200
    assert ext_all.dtype == pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))
    assert ext_all.iloc[[150, 0, 1]].tolist() == ["b_50", "a_0", "a_1"]
    ext_sub = extract_params_columns(
        df_2chunk_struct, ["host.cat"], row_indices=np.array([150, 0, 1], dtype=np.int64)
    )["host.cat"]
    assert ext_sub.tolist() == ["b_50", "a_0", "a_1"]
    assert ext_sub.dtype == pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))

    dict_type = pa.dictionary(pa.int32(), pa.string())
    s0 = pd.Series(pa.array(["alpha", "beta"], type=dict_type), dtype=pd.ArrowDtype(dict_type))
    s1 = pd.Series(pa.array(["gamma", "alpha"], type=dict_type), dtype=pd.ArrowDtype(dict_type))
    # Also test a multi-chunk Series whose chunks carry distinct dictionaries.
    s_multi = pd.Series(
        pa.chunked_array(
            [pa.array(["delta"], type=dict_type), pa.array(["epsilon", "alpha"], type=dict_type)]
        ),
        dtype=pd.ArrowDtype(dict_type),
    )
    out = _concat_param_series(
        [s0, s1, s_multi],
        truth_ids=np.arange(7, dtype=np.int64),
        class_label="SNIa",
        field_name="host.tag",
    )
    assert out.tolist() == ["alpha", "beta", "gamma", "alpha", "delta", "epsilon", "alpha"]
    assert isinstance(out.dtype, pd.ArrowDtype) and pa.types.is_dictionary(out.dtype.pyarrow_dtype)


def test_canonical_param_digest_matches_param_values_equal() -> None:
    """Canonical SHA-256 parameter digest matches _param_values_equal across all value types."""
    from emulynx.components import _canonical_param_digest, _param_values_equal

    assert len(_canonical_param_digest(None)) == 32
    assert _canonical_param_digest(None) == _canonical_param_digest(pd.NA)
    assert _canonical_param_digest(None) == _canonical_param_digest(float("nan"))
    assert _canonical_param_digest(0) == _canonical_param_digest(0.0)
    assert _canonical_param_digest(0.0) == _canonical_param_digest(-0.0)
    assert _canonical_param_digest(1) == _canonical_param_digest(1.0)
    assert _canonical_param_digest((1 << 53) + 1) != _canonical_param_digest(float(1 << 53))
    assert _canonical_param_digest(float("inf")) != _canonical_param_digest(float("-inf"))
    assert _canonical_param_digest([1, float("nan")]) == _canonical_param_digest(np.array([1.0, np.nan]))
    assert _canonical_param_digest(np.array(3.5)) == _canonical_param_digest(3.5)
    assert _param_values_equal(np.array(3.5), 3.5) and _param_values_equal(np.array(3.5), np.array(3.5))
    assert _canonical_param_digest([[1, 2], [3]]) == _canonical_param_digest(((1.0, 2.0), (3.0,)))

    assert _canonical_param_digest(True) != _canonical_param_digest(1)
    assert _canonical_param_digest(False) != _canonical_param_digest(0)
    assert _canonical_param_digest("1") != _canonical_param_digest(1)
    assert _canonical_param_digest(b"1") != _canonical_param_digest("1")
    assert _canonical_param_digest([1, 2]) != _canonical_param_digest([2, 1])

    with pytest.raises(TypeError):
        _canonical_param_digest(object())
