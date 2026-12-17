"""Unit and lightcurvelynx integration tests for emulynx.components."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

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


def test_group_id_formatting_escaping_and_validation() -> None:
    """group_id formatters escape delimiters cleanly and reject invalid types/values."""
    assert format_grouped_id("glSNIa", 0, 42) == "glSNIa:r0:42"
    assert format_grouped_id("glSNIa", 1, "sys_a") == "glSNIa:r1:sys_a"
    assert format_grouped_id("glSNIa", 0, np.int64(7)) == "glSNIa:r0:7"
    assert format_singleton_group_id("SNIa", 0, 7) == "SNIa:s0:7"

    # Escaping prevents cross-class delimiter collisions and grouped vs singleton collisions
    g1 = format_grouped_id("A:r0", 0, "1")
    g2 = format_grouped_id("A", 0, "r0:1")
    assert g1 != g2
    assert format_grouped_id("A\\B", 0, "1") != format_grouped_id("AB", 0, "1")
    assert format_grouped_id("SNIa", 0, 0) != format_singleton_group_id("SNIa", 0, 0)

    # Invalid raw_group_val values
    for bad_val in (None, pd.NA, True, False, np.bool_(True), 1.5, float("nan"), "", [1, 2], np.array([1])):
        with pytest.raises(ValueError):
            format_grouped_id("gl", 0, bad_val)

    # Invalid class_label / round_idx / ordinal
    with pytest.raises(ValueError):
        format_grouped_id("", 0, 1)
    with pytest.raises(ValueError):
        format_grouped_id("gl", -1, 1)
    with pytest.raises(ValueError):
        format_singleton_group_id("sn", -1, 0)
    with pytest.raises(ValueError):
        format_singleton_group_id("sn", 0, -1)
    with pytest.raises(ValueError):
        format_singleton_group_id("", 0, 0)


def test_resolve_param_patterns() -> None:
    """resolve_param_patterns handles exact and node.* wildcards and rejects invalid patterns."""
    available = ["host.bulge_flux_r", "host.disc_flux_r", "lens.system_id", "sn.ra", "other.x"]

    resolved = resolve_param_patterns(
        available,
        ["lens.system_id", "host.*", "host.bulge_flux_r"],
        class_label="glSNIa",
    )
    assert resolved == ("host.bulge_flux_r", "host.disc_flux_r", "lens.system_id")
    assert resolve_param_patterns(available, (), class_label="glSNIa") == ()

    with pytest.raises(ValueError, match="glSNIa"):
        resolve_param_patterns(available, ["host.missing"], class_label="glSNIa")
    with pytest.raises(ValueError, match="glSNIa"):
        resolve_param_patterns(available, ["unlinked.*"], class_label="glSNIa")

    for bad_pat in ("", "*", "*.ra", "host.flux_*", "host.", ".ra", "a.b.*", "no_dot"):
        with pytest.raises(ValueError, match="glSNIa"):
            resolve_param_patterns(available, [bad_pat], class_label="glSNIa")


def test_per_survey_filtering_truth_id_and_monotonic_part(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Zero-visit rows are excluded before truth_id assignment; part advances monotonically."""
    # Part 0: row 0 active in survey 0, row 1 empty lightcurve, row 2 only in survey 1
    p0 = make_nested_frame(
        [
            {
                "id": 5,
                "ra": 10.0,
                "dec": -5.0,
                "lightcurve": [
                    {"mjd": 60002.0, "filter": "r", "flux_perfect": 100.0, "survey_idx": 0, "obs_idx": 2},
                    {"mjd": 60000.0, "filter": "g", "flux_perfect": 50.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 80.0, "survey_idx": 1, "obs_idx": 1},
                ],
            },
            {"id": 2, "ra": 11.0, "dec": -4.0, "lightcurve": []},
            {
                "id": 1,
                "ra": 12.0,
                "dec": -3.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 80.0, "survey_idx": 1, "obs_idx": 1},
                ],
            },
        ]
    )
    # Part 1: zero active rows in survey 0 (all in survey 1)
    p1 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 15.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60003.0, "filter": "i", "flux_perfect": 20.0, "survey_idx": 1, "obs_idx": 3},
                ],
            }
        ]
    )
    # Part 2: two active rows in unsorted id order (id=9 then id=3)
    p2 = make_nested_frame(
        [
            {
                "id": 9,
                "ra": 20.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60005.0, "filter": "r", "flux_perfect": 30.0, "survey_idx": 0, "obs_idx": 5},
                ],
            },
            {
                "id": 3,
                "ra": 21.0,
                "dec": 2.0,
                "lightcurve": [
                    {"mjd": 60004.0, "filter": "g", "flux_perfect": 40.0, "survey_idx": 0, "obs_idx": 4},
                ],
            },
        ]
    )
    other_class = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 30.0,
                "dec": 3.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 10.0, "survey_idx": 0, "obs_idx": 0},
                ],
            }
        ]
    )

    ct1 = build_component_table(
        {"SNIa": [ClassRound((p0, p1, p2))], "AGN": other_class},
        survey_idx=0,
    )
    # Different dict insertion order must yield identical ComponentTable
    ct2 = build_component_table(
        {"AGN": other_class, "SNIa": [ClassRound((p0, p1, p2))]},
        survey_idx=0,
    )
    pd.testing.assert_frame_equal(ct1.components, ct2.components)
    pd.testing.assert_frame_equal(ct1.observations, ct2.observations)

    assert len(ct1) == 4
    # Sorted by (class_label, part, row): AGN(0,0), SNIa(0,5), SNIa(2,3), SNIa(2,9)
    assert ct1.components["truth_id"].tolist() == [0, 1, 2, 3]
    assert ct1.components["class_label"].tolist() == ["AGN", "SNIa", "SNIa", "SNIa"]
    assert ct1.components["part"].tolist() == [0, 0, 2, 2]
    assert ct1.components["row"].tolist() == [0, 5, 3, 9]

    # Observations for truth_id=1 sorted by (mjd, obs_idx) and survey_idx=1 excluded
    obs1 = ct1.observations[ct1.observations["truth_id"] == 1]
    assert obs1["obs_idx"].tolist() == [0, 2]
    assert obs1["mjd"].tolist() == [60000.0, 60002.0]

    # Empty target survey returns valid empty ComponentTable with exact schema and dtypes
    empty_ct = build_component_table({"SNIa": [ClassRound((p0, p1, p2))]}, survey_idx=99)
    assert len(empty_ct) == 0
    assert empty_ct.components.columns.tolist() == [
        "truth_id",
        "class_label",
        "part",
        "row",
        "group_id",
        "ra",
        "dec",
    ]
    assert empty_ct.observations.columns.tolist() == [
        "truth_id",
        "class_label",
        "group_id",
        "ra",
        "dec",
        "obs_idx",
        "mjd",
        "filter",
        "flux_perfect",
    ]
    assert empty_ct.components["truth_id"].dtype == np.int64
    assert empty_ct.components["ra"].dtype == np.float64
    assert empty_ct.components["class_label"].dtype == pd.StringDtype()
    assert empty_ct.observations["flux_perfect"].dtype == np.float64
    assert empty_ct.observations["filter"].dtype == pd.StringDtype()
    assert empty_ct.params == {}


def test_grouped_multi_round_and_cross_storage_singleton_parity(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Grouped multi-part/multi-round namespacing and storage-independent singleton group_id parity."""
    lc_a = [{"mjd": 60000.0, "filter": "r", "flux_perfect": 10.0, "survey_idx": 0, "obs_idx": 0}]
    lc_b = [{"mjd": 60001.0, "filter": "r", "flux_perfect": 20.0, "survey_idx": 0, "obs_idx": 1}]

    # Round 0 split across two parts sharing system_id=0 (cross-part graph_state replay)
    r0_p0 = make_nested_frame(
        [{"id": 0, "ra": 1.0, "dec": 1.0, "lightcurve": lc_a}],
        params={"lens.system_id": [0]},
    )
    r0_p1 = make_nested_frame(
        [{"id": 0, "ra": 1.0002, "dec": 1.0, "lightcurve": lc_b}],
        params={"lens.system_id": [0]},
    )
    # Round 1 restarts system_id=0
    r1_p0 = make_nested_frame(
        [{"id": 0, "ra": 2.0, "dec": 2.0, "lightcurve": lc_a}],
        params={"lens.system_id": [0]},
    )

    ct = build_component_table(
        {"gl": [ClassRound((r0_p0, r0_p1)), ClassRound((r1_p0,))]},
        survey_idx=0,
        group_cols={"gl": "lens.system_id"},
    )
    assert ct.components["part"].tolist() == [0, 1, 2]
    assert ct.components["group_id"].tolist() == ["gl:r0:0", "gl:r0:0", "gl:r1:0"]

    # Cross-storage singleton parity: multi-part ClassRound((p0, p1)) vs concat_results([p0, p1])
    u0 = make_nested_frame(
        [
            {"id": 0, "ra": 5.0, "dec": 5.0, "lightcurve": lc_a},
            {"id": 1, "ra": 5.5, "dec": 5.5, "lightcurve": []},
        ]
    )
    u1 = make_nested_frame([{"id": 0, "ra": 6.0, "dec": 6.0, "lightcurve": lc_b}])
    ct_parts = build_component_table({"SNIa": [ClassRound((u0, u1))]}, survey_idx=0)
    ct_concat = build_component_table({"SNIa": concat_results([u0, u1])}, survey_idx=0)

    assert ct_parts.components["truth_id"].tolist() == ct_concat.components["truth_id"].tolist()
    assert ct_parts.components["group_id"].tolist() == ct_concat.components["group_id"].tolist()
    assert ct_parts.components["group_id"].tolist() == ["SNIa:s0:0", "SNIa:s0:1"]
    assert ct_parts.components["part"].tolist() == [0, 1]
    assert ct_concat.components["part"].tolist() == [0, 0]

    # Mixed int vs str group_col across parts raises ValueError
    p_int = make_nested_frame(
        [{"id": 0, "ra": 1.0, "dec": 1.0, "lightcurve": lc_a}],
        params={"lens.system_id": [42]},
    )
    p_str = make_nested_frame(
        [{"id": 0, "ra": 1.1, "dec": 1.0, "lightcurve": lc_a}],
        params={"lens.system_id": ["42"]},
    )
    with pytest.raises(ValueError, match="mixes"):
        build_component_table(
            {"gl": [ClassRound((p_int, p_str))]},
            survey_idx=0,
            group_cols={"gl": "lens.system_id"},
        )

    # Bare flat list[NestedFrame] raises TypeError
    with pytest.raises(TypeError, match="ClassRound"):
        build_component_table({"SNIa": [u0, u1]}, survey_idx=0)  # type: ignore[dict-item]

    # Unknown group_cols key raises ValueError
    with pytest.raises(ValueError, match="glSN1a"):
        build_component_table({"SNIa": u0}, survey_idx=0, group_cols={"glSN1a": "lens.system_id"})


def test_flux_clamping_validation_and_ignored_columns(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Negative/-0.0 fluxes clamp to +0.0, ignored cols may be absent, bad data raises."""
    # Review Focus #5: all-non-positive flux_perfect visits stay active, categorical filter normalizes
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": -20.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": -5.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": -0.0, "survey_idx": 0, "obs_idx": 1},
                ],
            }
        ],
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

    # Review Focus #4: pd.NA in id, survey_idx, or obs_idx raises ValueError
    nf_na_id = make_nested_frame(
        [
            {
                "id": pd.NA,
                "ra": 1.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 1.0, "survey_idx": 0, "obs_idx": 0},
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="id"):
        build_component_table({"SNIa": nf_na_id}, survey_idx=0)

    nf_na_obs = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 1.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 1.0, "survey_idx": 0, "obs_idx": pd.NA},
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="obs_idx"):
        build_component_table({"SNIa": nf_na_obs}, survey_idx=0)

    nf_na_survey = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 1.0,
                "dec": 1.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 1.0, "survey_idx": pd.NA, "obs_idx": 0},
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="survey_idx"):
        build_component_table({"SNIa": nf_na_survey}, survey_idx=0)

    # Non-finite flux_perfect, out-of-range dec, duplicate id, duplicate (component, obs_idx)
    lc_ok = [{"mjd": 60000.0, "filter": "r", "flux_perfect": 1.0, "survey_idx": 0, "obs_idx": 0}]
    with pytest.raises(ValueError, match="flux_perfect"):
        build_component_table(
            {
                "SNIa": make_nested_frame(
                    [
                        {
                            "id": 0,
                            "ra": 1.0,
                            "dec": 1.0,
                            "lightcurve": [
                                {
                                    "mjd": 60000.0,
                                    "filter": "r",
                                    "flux_perfect": float("nan"),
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
    with pytest.raises(ValueError, match="dec"):
        build_component_table(
            {"SNIa": make_nested_frame([{"id": 0, "ra": 1.0, "dec": 95.0, "lightcurve": lc_ok}])},
            survey_idx=0,
        )
    with pytest.raises(ValueError, match="Duplicate"):
        build_component_table(
            {
                "SNIa": make_nested_frame(
                    [
                        {"id": 3, "ra": 1.0, "dec": 1.0, "lightcurve": lc_ok},
                        {"id": 3, "ra": 2.0, "dec": 2.0, "lightcurve": lc_ok},
                    ]
                )
            },
            survey_idx=0,
        )
    with pytest.raises(ValueError, match="Duplicate"):
        build_component_table(
            {
                "SNIa": make_nested_frame(
                    [
                        {
                            "id": 0,
                            "ra": 1.0,
                            "dec": 1.0,
                            "lightcurve": [
                                {
                                    "mjd": 60000.0,
                                    "filter": "r",
                                    "flux_perfect": 1.0,
                                    "survey_idx": 0,
                                    "obs_idx": 7,
                                },
                                {
                                    "mjd": 60001.0,
                                    "filter": "r",
                                    "flux_perfect": 2.0,
                                    "survey_idx": 0,
                                    "obs_idx": 7,
                                },
                            ],
                        }
                    ]
                )
            },
            survey_idx=0,
        )


def test_params_projection_arrow_multichunk_list_normalization_and_dict(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Params projection handles non-RangeIndex, multi-chunk Arrow, List/FixedSizeList, and dicts."""
    lc0 = [{"mjd": 60000.0, "filter": "r", "flux_perfect": 10.0, "survey_idx": 0, "obs_idx": 0}]
    lc1 = [{"mjd": 60001.0, "filter": "r", "flux_perfect": 20.0, "survey_idx": 0, "obs_idx": 1}]
    lc_other = [{"mjd": 60001.0, "filter": "r", "flux_perfect": 20.0, "survey_idx": 1, "obs_idx": 1}]

    # Review Focus #1: non-RangeIndex sliced frame (index=[10, 4, 7])
    nf_sliced = make_nested_frame(
        [
            {"id": 20, "ra": 1.0, "dec": 1.0, "lightcurve": lc0},
            {"id": 5, "ra": 2.0, "dec": 2.0, "lightcurve": []},
            {"id": 10, "ra": 3.0, "dec": 3.0, "lightcurve": lc1},
        ],
        params={
            "host.flux_r": [100.0, 200.0, 300.0],
            "host.n": [1.0, 4.0, 2.5],
            "unused.x": [9.0, 8.0, 7.0],
        },
        index=[10, 4, 7],
    )
    ct_sliced = build_component_table(
        {
            "SNIa": nf_sliced,
            "EmptyInS0": make_nested_frame([{"id": 0, "ra": 0.0, "dec": 0.0, "lightcurve": lc_other}]),
        },
        survey_idx=0,
        params={"SNIa": ("host.*",), "AbsentClass": ("foo.*",), "EmptyInS0": ("never_checked.*",)},
        group_invariant_params={"AbsentClass": ("bar.*",), "EmptyInS0": ("never_checked.*",)},
    )
    assert list(ct_sliced.params.keys()) == ["SNIa"]
    assert ct_sliced.params["SNIa"].columns.tolist() == ["host.flux_r", "host.n"]
    # Sorted by row id: row=10 (truth_id=0 -> 300.0) then row=20 (truth_id=1 -> 100.0)
    assert ct_sliced.params["SNIa"].index.tolist() == [0, 1]
    assert ct_sliced.params["SNIa"]["host.flux_r"].to_list() == [300.0, 100.0]

    # Multi-chunk Arrow StructArray (via pd.concat) + cross-part FixedSizeListArray & 1-row ListArray
    part_multi = make_nested_frame(
        [
            {"id": 0, "ra": 1.0, "dec": 1.0, "lightcurve": lc0},
            {"id": 1, "ra": 1.1, "dec": 1.0, "lightcurve": lc1},
        ],
        params={"host.vec": [[1.0, 2.0], [3.0, 4.0]], "host.val": [10.0, 20.0]},
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2)},
    )
    part_single = make_nested_frame(
        [{"id": 0, "ra": 2.0, "dec": 2.0, "lightcurve": lc0}],
        params={"host.vec": [[5.0, 6.0]], "host.val": [30.0]},
        params_arrow_types={"host.vec": pa.list_(pa.float64())},
    )
    # Multi-chunk single frame
    multi_chunk_frame = concat_results([part_multi, part_multi])
    extracted = extract_params_columns(multi_chunk_frame, ["host.val"], row_indices=np.array([0, 3]))
    assert extracted["host.val"].to_list() == [10.0, 20.0]

    # Cross-part FixedSizeListArray + ListArray normalizes to pd.ArrowDtype(pa.list_(pa.float64()))
    ct_vec = build_component_table(
        {"SNIa": [ClassRound((part_multi, part_single))]},
        survey_idx=0,
        params={"SNIa": ("host.*",)},
    )
    vec_series = ct_vec.params["SNIa"]["host.vec"]
    assert isinstance(vec_series.dtype, pd.ArrowDtype)
    assert vec_series.dtype.pyarrow_dtype == pa.list_(pa.float64())
    assert vec_series.to_list() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    # Dict-Series fallback path (including non-RangeIndex)
    nf_dict = make_nested_frame(
        [
            {"id": 2, "ra": 1.0, "dec": 1.0, "lightcurve": lc0},
            {"id": 1, "ra": 2.0, "dec": 2.0, "lightcurve": lc1},
        ],
        params={"host.flux_r": [50.0, 60.0]},
        params_as_dict=True,
        index=[8, 3],
    )
    ct_dict = build_component_table({"SNIa": nf_dict}, survey_idx=0, params={"SNIa": ("host.flux_r",)})
    assert ct_dict.params["SNIa"]["host.flux_r"].to_list() == [60.0, 50.0]

    # Missing field raises ValueError consistently on both Arrow and dict paths
    with pytest.raises(ValueError, match="missing"):
        extract_params_columns(part_multi, ["host.missing"])
    with pytest.raises(ValueError, match="missing"):
        extract_params_columns(nf_dict, ["host.missing"])

    # Null top-level params struct row raises ValueError
    null_struct = pa.array([{"host.val": 1.0}, None], type=pa.struct([("host.val", pa.float64())]))
    df_null_struct = pd.DataFrame({"params": pd.Series(null_struct, dtype=pd.ArrowDtype(null_struct.type))})
    with pytest.raises(ValueError, match="Null"):
        extract_params_columns(df_null_struct, ["host.val"])

    # Incompatible cross-part dtypes (numeric vs string, or Arrow vs dict) raise ValueError
    part_str = make_nested_frame(
        [{"id": 0, "ra": 3.0, "dec": 3.0, "lightcurve": lc0}],
        params={"host.vec": [[5.0, 6.0]], "host.val": ["thirty"]},
    )
    with pytest.raises(ValueError, match="host.val"):
        build_component_table(
            {"SNIa": [ClassRound((part_multi, part_str))]},
            survey_idx=0,
            params={"SNIa": ("host.*",)},
        )
    part_dict = make_nested_frame(
        [{"id": 0, "ra": 3.0, "dec": 3.0, "lightcurve": lc0}],
        params={"host.vec": [[5.0, 6.0]], "host.val": [30.0]},
        params_as_dict=True,
    )
    with pytest.raises(ValueError, match="Arrow|dict"):
        build_component_table(
            {"SNIa": [ClassRound((part_multi, part_dict))]},
            survey_idx=0,
            params={"SNIa": ("host.*",)},
        )


def test_group_invariant_params_validation(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """group_invariant_params validates scalars, NaN==NaN, and mixed Arrow list types across parts."""
    lc = [{"mjd": 60000.0, "filter": "r", "flux_perfect": 10.0, "survey_idx": 0, "obs_idx": 0}]

    # Consistent across parts (including NaN==NaN and FixedSizeList vs 1-row List)
    p0 = make_nested_frame(
        [
            {"id": 0, "ra": 1.0, "dec": 1.0, "lightcurve": lc},
            {"id": 1, "ra": 1.001, "dec": 1.0, "lightcurve": lc},
        ],
        params={
            "lens.system_id": [0, 0],
            "host.flux_r": [100.0, 100.0],
            "host.opt": [float("nan"), float("nan")],
            "host.vec": [[1.0, float("nan")], [1.0, float("nan")]],
        },
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2)},
    )
    p1 = make_nested_frame(
        [{"id": 0, "ra": 1.002, "dec": 1.0, "lightcurve": lc}],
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
    # Only params-requested column is kept on ComponentTable.params even though all host.* were checked
    assert ct.params["glSNIa"].columns.tolist() == ["host.flux_r"]

    # Mismatch across parts raises ValueError naming node, field, class_label, and group_id
    p1_bad = make_nested_frame(
        [{"id": 0, "ra": 1.002, "dec": 1.0, "lightcurve": lc}],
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

    # Direct standalone call to validate_group_invariant_params ignores absent classes
    validate_group_invariant_params(ct.components, ct.params, {"Absent": ("host.*",)})


def test_component_table_select(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """ComponentTable.select slices components, observations, and params in canonical truth_id order."""
    lc0 = [{"mjd": 60000.0, "filter": "r", "flux_perfect": 10.0, "survey_idx": 0, "obs_idx": 0}]
    lc1 = [{"mjd": 60001.0, "filter": "g", "flux_perfect": 20.0, "survey_idx": 0, "obs_idx": 1}]
    nf = make_nested_frame(
        [
            {"id": 0, "ra": 1.0, "dec": 1.0, "lightcurve": lc0},
            {"id": 1, "ra": 2.0, "dec": 2.0, "lightcurve": lc1},
            {"id": 2, "ra": 3.0, "dec": 3.0, "lightcurve": lc0},
        ],
        params={"sn.z": [0.1, 0.2, 0.3]},
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0, params={"SNIa": ("sn.z",)})

    sub = ct.select([2, 0, 2])
    assert isinstance(sub, ComponentTable)
    assert len(sub) == 2
    assert sub.components["truth_id"].tolist() == [0, 2]
    assert sub.observations["truth_id"].tolist() == [0, 2]
    assert sub.params["SNIa"].index.tolist() == [0, 2]
    assert sub.params["SNIa"]["sn.z"].to_list() == [0.1, 0.3]

    empty_sub = ct.select([])
    assert len(empty_sub) == 0
    assert empty_sub.params == {}

    with pytest.raises(KeyError):
        ct.select([0, 99])

    # Empty ComponentTable.select(non_empty) must raise KeyError naming empty table, never IndexError
    with pytest.raises(KeyError, match="empty ComponentTable"):
        build_component_table({}).select([0])
    with pytest.raises(KeyError, match="empty ComponentTable"):
        empty_sub.select([0])


def test_component_table_uint64_overflow_rejected(make_nested_frame: Callable[..., NestedFrame]) -> None:
    """Out-of-range uint64 (native and non-native endian) raises OverflowError/ValueError."""
    nf = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ],
        params={"sn.z": [0.2]},
    )
    ct = build_component_table({"SNIa": nf}, survey_idx=0, params={"SNIa": ("sn.z",)})

    for dtype_str in ("<u8", ">u8"):
        bad_ids = np.array([1 << 63], dtype=dtype_str)
        with pytest.raises(OverflowError):
            ct.select(bad_ids)
        with pytest.raises(OverflowError):
            extract_params_columns(nf, ["sn.z"], row_indices=bad_ids)

    bad_id_frame = nf.copy()
    bad_id_frame["id"] = pd.Series(np.array([1 << 63], dtype=">u8"))
    with pytest.raises(ValueError, match="int64"):
        build_component_table({"SNIa": bad_id_frame}, survey_idx=0)


def test_dict_params_lossless_int64_cross_part_compatibility_and_mutation_isolation(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Dict params preserve exact >2**53 ints with None, check logical kinds, and isolate mutations."""
    # Exact >2**53 integers alongside None must NOT coerce to float64 and collapse in invariant check
    nf_big_int = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
            {
                "id": 1,
                "ra": 10.1,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 6.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
            {
                "id": 2,
                "ra": 10.2,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 7.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
        ],
        params={
            "lens.system_id": [1, 1, 2],
            "lens.big_key": [1 << 53, (1 << 53) + 1, None],
        },
        params_as_dict=True,
    )
    with pytest.raises(ValueError, match="lens.big_key"):
        build_component_table(
            {"glSNIa": nf_big_int},
            survey_idx=0,
            group_cols={"glSNIa": "lens.system_id"},
            group_invariant_params={"glSNIa": ("lens.big_key",)},
        )

    # Matching >2**53 integers + None across parts preserve exact Int64Dtype values
    nf_int_p0 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ],
        params={"sn.big": [(1 << 53) + 1], "sn.val": [1.5]},
        params_as_dict=True,
    )
    nf_int_p1 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 11.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 6.0, "survey_idx": 0, "obs_idx": 1}
                ],
            }
        ],
        params={"sn.big": [None], "sn.val": [None]},
        params_as_dict=True,
    )
    ct_null = build_component_table(
        {"SNIa": [ClassRound((nf_int_p0, nf_int_p1))]},
        survey_idx=0,
        params={"SNIa": ("sn.big", "sn.val")},
    )
    assert ct_null.params["SNIa"]["sn.big"].iloc[0] == (1 << 53) + 1
    assert pd.isna(ct_null.params["SNIa"]["sn.big"].iloc[1])
    assert ct_null.params["SNIa"]["sn.val"].iloc[0] == 1.5
    assert pd.isna(ct_null.params["SNIa"]["sn.val"].iloc[1])

    # Numeric part + pd.NA-only part succeeds cleanly
    nf_na_p1 = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 11.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 6.0, "survey_idx": 0, "obs_idx": 1}
                ],
            }
        ],
        params={"sn.val": [pd.NA]},
        params_as_dict=True,
    )
    ct_na = build_component_table(
        {"SNIa": [ClassRound((nf_int_p0, nf_na_p1))]},
        survey_idx=0,
        params={"SNIa": ("sn.val",)},
    )
    assert ct_na.params["SNIa"]["sn.val"].iloc[0] == 1.5
    assert pd.isna(ct_na.params["SNIa"]["sn.val"].iloc[1])

    # Cross-part vector vs string and vector vs float mismatches must raise ValueError
    nf_vec = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ],
        params={"host.vec": [[1.0, 2.0]]},
        params_as_dict=True,
    )
    nf_str = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 11.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60001.0, "filter": "r", "flux_perfect": 6.0, "survey_idx": 0, "obs_idx": 1}
                ],
            }
        ],
        params={"host.vec": ["not_a_vector"]},
        params_as_dict=True,
    )
    nf_flt = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 12.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60002.0, "filter": "r", "flux_perfect": 7.0, "survey_idx": 0, "obs_idx": 2}
                ],
            }
        ],
        params={"host.vec": [3.5]},
        params_as_dict=True,
    )
    with pytest.raises(ValueError, match="Incompatible"):
        build_component_table(
            {"SNIa": [ClassRound((nf_vec, nf_str))]},
            survey_idx=0,
            params={"SNIa": ("host.vec",)},
        )
    with pytest.raises(ValueError, match="Incompatible"):
        build_component_table(
            {"SNIa": [ClassRound((nf_vec, nf_flt))]},
            survey_idx=0,
            params={"SNIa": ("host.vec",)},
        )

    # Mutation isolation: mutating select() or original input list must not mutate parent ComponentTable
    orig_list = [10.0, 20.0]
    nf_mut = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ],
        params=[{"host.vec": orig_list}],
        params_as_dict=True,
    )
    ct_mut = build_component_table({"SNIa": nf_mut}, survey_idx=0, params={"SNIa": ("host.vec",)})
    orig_list[0] = -999.0
    assert ct_mut.params["SNIa"]["host.vec"].iloc[0] == [10.0, 20.0]

    sub_mut = ct_mut.select([0])
    sub_mut.params["SNIa"]["host.vec"].iloc[0][0] = 777.0
    assert ct_mut.params["SNIa"]["host.vec"].iloc[0] == [10.0, 20.0]


def test_other_survey_obs_idx_na_and_zero_row_plain_dataframe(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """pd.NA in another survey's obs_idx raises ValueError; 0-row plain DataFrames skip cleanly."""
    nf_other_na = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0},
                    {"mjd": 60001.0, "filter": "g", "flux_perfect": 6.0, "survey_idx": 1, "obs_idx": pd.NA},
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="obs_idx"):
        build_component_table({"SNIa": nf_other_na}, survey_idx=0)

    # Plain 0-row DataFrame with required outer columns skips cleanly and increments part index
    empty_plain = pd.DataFrame(columns=["id", "ra", "dec", "lightcurve"])
    ct_empty = build_component_table({"SNIa": empty_plain}, survey_idx=0)
    assert len(ct_empty) == 0

    nf_nonempty = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    ct_after_empty = build_component_table(
        {"SNIa": [ClassRound((empty_plain, nf_nonempty))]},
        survey_idx=0,
    )
    assert ct_after_empty.components["part"].tolist() == [1]

    # Plain 0-row DataFrame missing a required outer column still raises ValueError
    with pytest.raises(ValueError, match="missing required columns"):
        build_component_table({"SNIa": pd.DataFrame(columns=["id", "ra", "dec"])}, survey_idx=0)


def test_row_shuffle_determinism_non_range_obs_alignment_and_invariance_edges(
    make_nested_frame: Callable[..., NestedFrame],
) -> None:
    """Row shuffling yields identical tables, non-RangeIndex aligns obs, and edge validations hold."""
    rows = [
        {
            "id": 10,
            "ra": 10.0,
            "dec": -1.0,
            "lightcurve": [
                {"mjd": 60001.0, "filter": "r", "flux_perfect": 11.0, "survey_idx": 0, "obs_idx": 1}
            ],
        },
        {
            "id": 2,
            "ra": 20.0,
            "dec": 2.0,
            "lightcurve": [
                {"mjd": 60002.0, "filter": "g", "flux_perfect": 22.0, "survey_idx": 0, "obs_idx": 2}
            ],
        },
        {
            "id": 7,
            "ra": 30.0,
            "dec": 3.0,
            "lightcurve": [
                {"mjd": 60003.0, "filter": "i", "flux_perfect": 33.0, "survey_idx": 0, "obs_idx": 3}
            ],
        },
    ]
    nf = make_nested_frame(rows, params={"sn.z": [0.1, 0.2, 0.3]}, index=[10, 4, 7])
    nf_shuf = nf.iloc[[2, 0, 1]]

    ct_a = build_component_table({"SNIa": nf}, survey_idx=0, params={"SNIa": ("sn.z",)})
    ct_b = build_component_table({"SNIa": nf_shuf}, survey_idx=0, params={"SNIa": ("sn.z",)})

    pd.testing.assert_frame_equal(ct_a.components, ct_b.components)
    pd.testing.assert_frame_equal(ct_a.observations, ct_b.observations)
    pd.testing.assert_frame_equal(ct_a.params["SNIa"], ct_b.params["SNIa"])

    # Verify non-RangeIndex exact observation alignment by sorted row id [2, 7, 10] -> truth_id [0, 1, 2]
    assert ct_a.components["row"].tolist() == [2, 7, 10]
    assert ct_a.observations["mjd"].tolist() == [60002.0, 60003.0, 60001.0]
    assert ct_a.observations["flux_perfect"].tolist() == [22.0, 33.0, 11.0]
    assert ct_a.params["SNIa"]["sn.z"].to_list() == [0.2, 0.3, 0.1]

    # Non-empty output dtypes contract
    assert ct_a.components["truth_id"].dtype == np.int64
    assert ct_a.components["part"].dtype == np.int64
    assert ct_a.components["row"].dtype == np.int64
    assert ct_a.components["class_label"].dtype == pd.StringDtype()
    assert ct_a.components["group_id"].dtype == pd.StringDtype()
    assert ct_a.components["ra"].dtype == np.float64
    assert ct_a.components["dec"].dtype == np.float64
    assert ct_a.observations["obs_idx"].dtype == np.int64
    assert ct_a.observations["mjd"].dtype == np.float64
    assert ct_a.observations["filter"].dtype == pd.StringDtype()
    assert ct_a.observations["flux_perfect"].dtype == np.float64

    # Within-part scalar mismatch and vector mismatch in group_invariant_params
    nf_within_scalar = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
            {
                "id": 1,
                "ra": 10.1,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 6.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
        ],
        params={"lens.system_id": [0, 0], "host.z": [0.4, 0.5]},
    )
    with pytest.raises(ValueError, match="host.z"):
        build_component_table(
            {"glSNIa": nf_within_scalar},
            survey_idx=0,
            group_cols={"glSNIa": "lens.system_id"},
            group_invariant_params={"glSNIa": ("host.z",)},
        )

    nf_vec_mismatch = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
            {
                "id": 1,
                "ra": 10.1,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 6.0, "survey_idx": 0, "obs_idx": 0}
                ],
            },
        ],
        params={"lens.system_id": [0, 0], "host.sed": [[1.0, 2.0], [1.0, 3.0]]},
    )
    with pytest.raises(ValueError, match="host.sed"):
        build_component_table(
            {"glSNIa": nf_vec_mismatch},
            survey_idx=0,
            group_cols={"glSNIa": "lens.system_id"},
            group_invariant_params={"glSNIa": ("host.sed",)},
        )

    # Non-finite ra and non-finite mjd raise ValueError
    nf_nan_ra = make_nested_frame(
        [
            {
                "id": 0,
                "ra": float("nan"),
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": 60000.0, "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="ra/dec"):
        build_component_table({"SNIa": nf_nan_ra}, survey_idx=0)

    nf_inf_mjd = make_nested_frame(
        [
            {
                "id": 0,
                "ra": 10.0,
                "dec": 0.0,
                "lightcurve": [
                    {"mjd": float("inf"), "filter": "r", "flux_perfect": 5.0, "survey_idx": 0, "obs_idx": 0}
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="mjd"):
        build_component_table({"SNIa": nf_inf_mjd}, survey_idx=0)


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
    pbg = PassbandGroup([pb])
    survey_info = SurveyInfo(obstable, passbands=pbg, noise_model=None, survey_name="none", validate=False)

    # (a) Multi-batch with 5 samples and batch_size=2 -> chunks of 2, 2, and 1-row remainder batch
    base_sn = ConstantSEDModel(
        brightness=100.0,
        ra=180.0,
        dec=0.0,
        redshift=0.2,
        t0=60000.0,
        node_label="sn",
    )
    res_sn = simulate_lightcurves(
        base_sn,
        num_samples=5,
        survey_info=survey_info,
        batch_size=2,
        apply_saturation=False,
        progress_bar=False,
        rng=np.random.default_rng(123),
    )

    # (b) ResolvedStrongLensModel with 2 images per system (num_samples=3 -> 6 image rows)
    lensed_src = ConstantSEDModel(
        brightness=200.0,
        ra=180.0,
        dec=0.0,
        redshift=0.5,
        t0=60000.0,
        node_label="src",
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
    assert "sn.redshift" in ct.params["SNIa"].columns


def test_validate_group_invariant_params_vectorized_scale_and_edge_cases() -> None:
    """Vectorized scalar group-invariant check handles 100k systems in <1s and all scalar dtypes."""
    # Edge cases across Arrow, nullable pandas, and NumPy scalar dtypes (plus reordered params index)
    comps = pd.DataFrame(
        {
            "truth_id": np.array([10, 20, 30, 40, 50], dtype=np.int64),
            "class_label": pd.Series(["glSNIa"] * 5, dtype=pd.StringDtype()),
            "group_id": pd.Series(["g0", "g0", "g0", "g1", "g1"], dtype=pd.StringDtype()),
        }
    )
    # Intentionally reverse params index order to verify alignment by truth_id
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
            "src.arrow_str": pd.Series(
                pa.array(["galA", "galA", None, None, None], type=pa.string()),
                dtype=pd.ArrowDtype(pa.string()),
                index=rev_idx,
            ),
            "src.arrow_bool": pd.Series(
                pa.array([True, True, False, False, False], type=pa.bool_()),
                dtype=pd.ArrowDtype(pa.bool_()),
                index=rev_idx,
            ),
            "src.arrow_null": pd.Series(
                pa.array([None, None, None, None, None], type=pa.null()),
                dtype=pd.ArrowDtype(pa.null()),
                index=rev_idx,
            ),
            "src.pd_int": pd.Series(
                [(1 << 53) + 2, (1 << 53) + 2, pd.NA, pd.NA, pd.NA],
                dtype=pd.Int64Dtype(),
                index=rev_idx,
            ),
            "src.pd_flt": pd.Series(
                [2.5, 2.5, np.nan, pd.NA, np.nan],
                dtype=pd.Float64Dtype(),
                index=rev_idx,
            ),
            "src.pd_bool": pd.Series(
                [False, False, pd.NA, pd.NA, pd.NA],
                dtype=pd.BooleanDtype(),
                index=rev_idx,
            ),
            "src.pd_str": pd.Series(
                ["s1", "s1", pd.NA, pd.NA, pd.NA],
                dtype=pd.StringDtype(),
                index=rev_idx,
            ),
            "src.np_flt": pd.Series([3.0, 3.0, np.nan, np.nan, np.nan], dtype=np.float64, index=rev_idx),
            "src.np_int": pd.Series([7, 7, 9, 9, 9], dtype=np.int64, index=rev_idx),
            "src.np_bool": pd.Series([True, True, False, False, False], dtype=np.bool_, index=rev_idx),
        },
        index=rev_idx,
    )
    validate_group_invariant_params(comps, {"glSNIa": params_df}, {"glSNIa": ("src.*",)})

    # Detect NaN vs finite mismatch on Arrow float64
    bad_nan = params_df.copy()
    bad_nan["src.arrow_flt"] = pd.Series(
        pa.array([1.5, 1.5, 0.0, None, float("nan")], type=pa.float64()),
        dtype=pd.ArrowDtype(pa.float64()),
        index=rev_idx,
    )
    with pytest.raises(ValueError, match="src.arrow_flt.*glSNIa.*g0"):
        validate_group_invariant_params(comps, {"glSNIa": bad_nan}, {"glSNIa": ("src.arrow_flt",)})

    # Detect >2**53 adjacent int mismatch on Arrow int64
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
    sys_ids = np.repeat(np.arange(n_systems, dtype=np.int64), 2)
    gids = pd.Series([f"glSNIa:r0:{k}" for k in sys_ids], dtype=pd.StringDtype())
    large_comps = pd.DataFrame(
        {
            "truth_id": truth_ids,
            "class_label": pd.Series(["glSNIa"] * n_rows, dtype=pd.StringDtype()),
            "group_id": gids,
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
        large_comps,
        {"glSNIa": large_params},
        {"glSNIa": ("src.*", "lens.theta_e")},
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"100k-system group-invariant validation took {elapsed:.2f}s (expected < 1.0s)"

    # Single mismatch in system #99,999 must be caught quickly and name the exact group_id
    bad_z = z_vals.copy()
    bad_z[-1] += 1e-6
    large_params_bad = large_params.copy()
    large_params_bad["src.z"] = pd.Series(
        pa.array(bad_z), dtype=pd.ArrowDtype(pa.float64()), index=large_params.index
    )
    t1 = time.perf_counter()
    with pytest.raises(ValueError, match="src.z.*glSNIa.*glSNIa:r0:99999"):
        validate_group_invariant_params(
            large_comps,
            {"glSNIa": large_params_bad},
            {"glSNIa": ("src.z",)},
        )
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

    for bad in (
        r0,
        ClassRound((r0,)),
        "round0.parquet",
        b"bytes",
        bytearray(b"bytes"),
        123,
        [[r0, r1_p0]],
        [123],
    ):
        with pytest.raises(TypeError):
            SimulationRounds(bad)  # type: ignore[arg-type]

    class _CustomPath:
        def __fspath__(self) -> str:
            return "custom.parquet"

    for path_input in (
        [Path("part0.parquet")],
        [_CustomPath()],
        ["part0.parquet"],
        [[Path("part0.parquet")]],
    ):
        with pytest.raises(NotImplementedError, match="Parquet"):
            SimulationRounds(path_input)  # type: ignore[arg-type]
