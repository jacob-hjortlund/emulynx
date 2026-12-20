"""Unit and oracle tests for the 3-pass Parquet re-sort engine in emulynx._parquet_resort."""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from nested_pandas import NestedFrame

import emulynx._parquet_resort as _parquet_resort_mod
from emulynx._parquet_resort import (
    _build_pass2_tasks,
    _build_region_sources,
    _canonical_param_digest,
    _FilePartSpec,
    _load_region_component_table,
    _Pass1Task,
    _prepare_pass1_plan,
    _run_pass1_task,
    _run_pass2_task,
    _survey_work_dir,
    _verify_cross_part_digests,
)
from emulynx.components import ClassRound, ComponentTable, build_component_table
from emulynx.hats_io import partition_sky


def _corrupt_parquet_columns(src: Path, dst: Path, leaf_prefixes: tuple[str, ...]) -> None:
    """Copy ``src`` to ``dst`` and XOR-corrupt all page bytes of matching Parquet leaf columns."""
    pf = pq.ParquetFile(src)
    meta = pf.metadata
    data = bytearray(src.read_bytes())
    matched: set[str] = set()
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        for col_idx in range(rg.num_columns):
            col = rg.column(col_idx)
            col_path = col.path_in_schema
            if any(col_path == pref or col_path.startswith(f"{pref}.") for pref in leaf_prefixes):
                matched.add(col_path)
                offsets = [o for o in (col.dictionary_page_offset, col.data_page_offset) if o is not None]
                start = min(offsets)
                end = start + col.total_compressed_size
                for pos in range(start, end):
                    data[pos] ^= 0xFF
    assert len(matched) >= len(leaf_prefixes), (
        f"Expected to match {leaf_prefixes}, only matched {sorted(matched)}."
    )
    dst.write_bytes(bytes(data))


def test_parquet_resort_strict_acyclic_imports() -> None:
    """_parquet_resort imports internally only from _validation, components, and hats_io (never emulate)."""
    spec = importlib.util.find_spec("emulynx._parquet_resort")
    assert spec is not None and spec.origin is not None
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    allowed = {"_validation", "components", "hats_io"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("emulynx.emulate")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                assert mod in allowed, f"Forbidden relative import in _parquet_resort.py: .{mod}"
            elif mod.startswith("emulynx"):
                sub = mod.removeprefix("emulynx.")
                assert sub in allowed, f"Forbidden internal import in _parquet_resort.py: {mod}"


def test_physical_leaf_projection_corrupted_unused_columns(
    tmp_path: Path,
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Pass 1 and Pass 2 physically skip unused Parquet columns (verified by page-byte corruption)."""
    nf = make_nested_frame(
        [
            comp_row(
                0,
                180.0,
                0.0,
                [obs_dict(0, 60000.0, 100.0, "r", 0), obs_dict(1, 60001.0, 120.0, "g", 0)],
            ),
            comp_row(1, 180.1, 0.1, [obs_dict(0, 60000.0, 80.0, "r", 0)]),
        ],
        params={
            "lens.system_id": [42, 42],
            "host.r_eff": [1.5, 1.5],
            "huge.unused": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        },
        include_ignored_cols=True,
    )
    nf["spectra"] = pd.Series(
        pa.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], type=pa.list_(pa.float64())),
        dtype=pd.ArrowDtype(pa.list_(pa.float64())),
    )
    base_pq = tmp_path / "base.parquet"
    # Use row_group_size=1 so multi-RG projection (_read_parquet_columns) is exercised under corruption.
    nf.to_parquet(base_pq, row_group_size=1)

    # Pass 1 skips flux/fluxerr/is_saturated/mjd/filter/flux_perfect, spectra, and unused params.
    p1_corrupt = tmp_path / "p1_unused_corrupt.parquet"
    _corrupt_parquet_columns(
        base_pq,
        p1_corrupt,
        (
            "lightcurve.flux",
            "lightcurve.fluxerr",
            "lightcurve.is_saturated",
            "lightcurve.mjd",
            "lightcurve.filter",
            "lightcurve.flux_perfect",
            "spectra",
            "params.huge.unused",
        ),
    )
    spec_p1 = _FilePartSpec(
        class_label="glSNIa",
        round_idx=0,
        part_idx=0,
        part_seq=0,
        path=p1_corrupt,
        group_col="lens.system_id",
    )
    p1_res = _run_pass1_task(_Pass1Task(part_spec=spec_p1, survey_idx=0))
    assert p1_res.sorted_pos.tolist() == [0, 1]
    assert p1_res.raw_group_series is not None and p1_res.raw_group_series.tolist() == [42, 42]

    # Pass 1 fails when a required leaf (lightcurve.survey_idx or params.lens.system_id) is corrupt.
    for req_col in ("lightcurve.survey_idx", "params.lens.system_id"):
        bad_pq = tmp_path / f"bad_p1_{req_col.replace('.', '_')}.parquet"
        _corrupt_parquet_columns(base_pq, bad_pq, (req_col,))
        bad_spec = _FilePartSpec("glSNIa", 0, 0, 0, bad_pq, "lens.system_id")
        with pytest.raises((OSError, pa.ArrowInvalid)):
            _run_pass1_task(_Pass1Task(part_spec=bad_spec, survey_idx=0))

    # Pass 2 skips flux/fluxerr/is_saturated, spectra, unused params, and reused group_col.
    p2_corrupt = tmp_path / "p2_unused_corrupt.parquet"
    _corrupt_parquet_columns(
        base_pq,
        p2_corrupt,
        (
            "lightcurve.flux",
            "lightcurve.fluxerr",
            "lightcurve.is_saturated",
            "spectra",
            "params.huge.unused",
            "params.lens.system_id",
        ),
    )
    spec_p2 = _FilePartSpec("glSNIa", 0, 0, 0, p2_corrupt, "lens.system_id")
    p1_repointed = replace(p1_res, part_spec=spec_p2)
    plan = _prepare_pass1_plan(
        [p1_repointed],
        params_map={"glSNIa": ("lens.system_id", "host.r_eff")},
        inv_map={"glSNIa": ("host.r_eff",)},
    )
    assert plan is not None
    scene_ids = np.array([0, 1], dtype=np.int64)
    part = partition_sky(plan.all_ra, plan.all_dec, scene_ids, max_rows_per_region=10, margin=0.0)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    p2_tasks = _build_pass2_tasks(
        plan,
        component_scene_ids=scene_ids,
        partition=part,
        survey_idx=0,
        run_work_dir=work_dir,
    )
    p2_res = _run_pass2_task(p2_tasks[0])
    assert p2_res.tmp_path.is_file()

    # Pass 2 MUST fail when a requested params leaf (params.host.r_eff) is corrupt.
    bad_p2 = tmp_path / "bad_p2_host_reff.parquet"
    _corrupt_parquet_columns(base_pq, bad_p2, ("params.host.r_eff",))
    bad_task = replace(p2_tasks[0], part_spec=_FilePartSpec("glSNIa", 0, 0, 0, bad_p2, "lens.system_id"))
    with pytest.raises((OSError, pa.ArrowInvalid)):
        _run_pass2_task(bad_task)


def test_pass1_null_lightcurve_empty_file_and_outer_params_null(
    tmp_path: Path,
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Pass 1 handles 0-row files, inactive parts, null lightcurve rows, bad ids, and null params structs."""
    # 1. 0-row Parquet file with valid schema.
    nf_empty = make_nested_frame([], params={"sn.z": []}, params_arrow_types={"sn.z": pa.float64()})
    empty_pq = tmp_path / "empty.parquet"
    nf_empty.to_parquet(empty_pq)
    r_empty = _run_pass1_task(_Pass1Task(_FilePartSpec("SNIa", 0, 0, 0, empty_pq, None), survey_idx=0))
    assert r_empty.sorted_pos.size == 0

    # 2. All-inactive part (observations belong to survey_idx=1 only).
    nf_inact = make_nested_frame([comp_row(0, 10.0, 0.0, [obs_dict(0, 60000.0, 50.0, "r", survey_idx=1)])])
    inact_pq = tmp_path / "inact.parquet"
    nf_inact.to_parquet(inact_pq)
    r_inact = _run_pass1_task(_Pass1Task(_FilePartSpec("SNIa", 0, 1, 1, inact_pq, None), survey_idx=0))
    assert r_inact.sorted_pos.size == 0

    # 3. Null lightcurve struct row (0 obs) alongside active row; null params on inactive row is ignored.
    lc_type = pa.struct(
        [
            ("mjd", pa.list_(pa.float64())),
            ("filter", pa.list_(pa.string())),
            ("flux_perfect", pa.list_(pa.float64())),
            ("survey_idx", pa.list_(pa.int64())),
            ("obs_idx", pa.list_(pa.int64())),
        ]
    )
    p_type = pa.struct([("lens.system_id", pa.int64())])
    tbl_null_lc = pa.table(
        {
            "id": pa.array([5, 2], type=pa.int64()),
            "ra": pa.array([10.0, 20.0], type=pa.float64()),
            "dec": pa.array([0.0, 1.0], type=pa.float64()),
            "lightcurve": pa.array(
                [
                    None,
                    {
                        "mjd": [60000.0],
                        "filter": ["r"],
                        "flux_perfect": [10.0],
                        "survey_idx": [0],
                        "obs_idx": [0],
                    },
                ],
                type=lc_type,
            ),
            "params": pa.array([None, {"lens.system_id": 9}], type=p_type),
        }
    )
    null_lc_pq = tmp_path / "null_lc.parquet"
    pq.write_table(tbl_null_lc, null_lc_pq)
    r_nlc = _run_pass1_task(
        _Pass1Task(_FilePartSpec("glSNIa", 0, 0, 0, null_lc_pq, "lens.system_id"), survey_idx=0)
    )
    assert r_nlc.sorted_pos.tolist() == [1]
    assert r_nlc.sorted_row_ids.tolist() == [2]
    assert r_nlc.raw_group_series is not None and r_nlc.raw_group_series.tolist() == [9]

    # 4. Negative or duplicate id is rejected even when lightcurve has 0 observations.
    for bad_ids, pat in (([-1, 2], "negative"), ([3, 3], "Duplicate")):
        tbl_bad_id = tbl_null_lc.set_column(0, "id", pa.array(bad_ids, type=pa.int64())).set_column(
            3, "lightcurve", pa.array([None, None], type=lc_type)
        )
        bad_id_pq = tmp_path / f"bad_id_{pat}.parquet"
        pq.write_table(tbl_bad_id, bad_id_pq)
        with pytest.raises(ValueError, match=pat):
            _run_pass1_task(_Pass1Task(_FilePartSpec("SNIa", 0, 0, 0, bad_id_pq, None), survey_idx=0))

    # 5. Null outer params struct on an active row raises exact ValueError.
    tbl_null_active_p = tbl_null_lc.set_column(
        4, "params", pa.array([{"lens.system_id": 1}, None], type=p_type)
    )
    null_ap_pq = tmp_path / "null_active_params.parquet"
    pq.write_table(tbl_null_active_p, null_ap_pq)
    with pytest.raises(ValueError, match="Null entry in 'params' column."):
        _run_pass1_task(
            _Pass1Task(_FilePartSpec("glSNIa", 0, 0, 0, null_ap_pq, "lens.system_id"), survey_idx=0)
        )

    # 6. Non-struct params passes when unused and fails when requested.
    non_struct_pq = tmp_path / "non_struct_params.parquet"
    pq.write_table(
        tbl_null_lc.slice(1, 1).set_column(4, "params", pa.array(["raw"], type=pa.string())), non_struct_pq
    )
    r_ns = _run_pass1_task(_Pass1Task(_FilePartSpec("SNIa", 0, 0, 0, non_struct_pq, None), survey_idx=0))
    assert r_ns.params_field_types is None and _prepare_pass1_plan([r_ns], params_map={}, inv_map={})
    with pytest.raises(ValueError, match="params"):
        _prepare_pass1_plan([r_ns], params_map={"SNIa": ("sn.z",)}, inv_map={})
    with pytest.raises(ValueError, match="params"):
        _run_pass1_task(_Pass1Task(_FilePartSpec("SNIa", 0, 0, 0, non_struct_pq, "lens.system_id"), 0))

    # 7. Ungrouped classes validate cross-part Arrow dtypes on invariant-only fields before pruning.
    def _ungrouped_part(name: str, part_idx: int, code_val: Any, code_t: pa.DataType) -> Any:
        path = tmp_path / f"{name}.parquet"
        make_nested_frame(
            [comp_row(0, 10.0, 0.0)],
            params={"sn.z": [0.2], "host.code": [code_val]},
            params_arrow_types={"sn.z": pa.float64(), "host.code": code_t},
        ).to_parquet(path)
        return _run_pass1_task(_Pass1Task(_FilePartSpec("SNIa", 0, part_idx, part_idx, path, None), 0))

    ru0, ru_bad, ru_ok = (
        _ungrouped_part("u0", 0, 1, pa.int64()),
        _ungrouped_part("u1_bad", 1, 1.5, pa.float64()),
        _ungrouped_part("u1_ok", 1, 2, pa.int64()),
    )
    with pytest.raises(ValueError, match="Incompatible cross-part Arrow dtypes"):
        _prepare_pass1_plan([ru0, ru_bad], params_map={"SNIa": ("sn.z",)}, inv_map={"SNIa": ("host.code",)})
    plan_u = _prepare_pass1_plan(
        [ru0, ru_ok], params_map={"SNIa": ("sn.z",)}, inv_map={"SNIa": ("host.code",)}
    )
    assert plan_u is not None and plan_u.final_inv_fields_by_class["SNIa"] == ()
    assert list(plan_u.param_target_types_by_class["SNIa"]) == ["sn.z"]


def test_pass2_pass3_csr_replication_row_group_splitting_and_list_unification(
    tmp_path: Path,
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class-wide list/dict unification, dict compaction, empty RG, RG splitting, and Pass 3 isolation."""
    int8_dict = pa.dictionary(pa.int8(), pa.string())
    # Part 0 spans BOTH sky patches (4 rows in patch A + 1 row in patch B) with sorted ids (identity fast
    # path across multiple row groups!) and an initial empty row group.
    p0_df = make_nested_frame(
        [
            comp_row(0, 10.0, 0.0, [obs_dict(2, 60002.0, 30.0, "r"), obs_dict(0, 60000.0, -5.0, "g")]),
            comp_row(1, 10.1, 0.0, [obs_dict(0, 60000.0, 15.0, "r")]),
            comp_row(2, 10.2, 0.0, [obs_dict(1, 60001.0, 25.0, "i")]),
            comp_row(3, 10.3, 0.0, [obs_dict(0, 60000.0, 45.0, "r")]),
            comp_row(4, 200.1, -30.0, [obs_dict(0, 60003.0, 55.0, "r")]),
        ],
        params={
            "host.vec": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [11.0, 12.0]],
            "host.tag": ["alpha", "beta", "gamma", "delta", "patch_b_only"],
        },
        params_arrow_types={"host.vec": pa.list_(pa.float64(), 2), "host.tag": int8_dict},
        categorical_filter=True,
    )
    # Part 1 (disjoint sky patch B, 1 active + 1 inactive row): variable list<float64> + distinct int8 dict.
    p1_df = make_nested_frame(
        [
            comp_row(0, 200.0, -30.0, [obs_dict(0, 60005.0, 50.0, "r")]),
            comp_row(1, 200.2, -30.0, [obs_dict(0, 60005.0, 50.0, "r", survey_idx=1)]),
        ],
        params={"host.vec": [[9.0, 10.0], [0.0, 0.0]], "host.tag": ["omega", "inactive_unused"]},
        params_arrow_types={"host.vec": pa.list_(pa.float64()), "host.tag": int8_dict},
    )
    # Unparameterized second class to test empty-column params[cls] DataFrame reconstruction.
    agn_df = make_nested_frame([comp_row(0, 10.05, 0.0, [obs_dict(0, 60000.0, 99.0, "r")])])

    p0_pq, p1_pq, agn_pq = tmp_path / "sn_p0.parquet", tmp_path / "sn_p1.parquet", tmp_path / "agn.parquet"
    # Write p0 with an empty leading row group + 2 populated row groups (exercises empty-chunk & multi-RG).
    p0_tmp = tmp_path / "sn_p0_tmp.parquet"
    p0_df.to_parquet(p0_tmp)
    p0_tbl = pq.read_table(p0_tmp)
    with pq.ParquetWriter(p0_pq, p0_tbl.schema) as writer:
        writer.write_table(p0_tbl.slice(0, 0))
        writer.write_table(p0_tbl.slice(0, 3))
        writer.write_table(p0_tbl.slice(3, 2))
    p1_df.to_parquet(p1_pq)
    agn_df.to_parquet(agn_pq)

    specs = [
        _FilePartSpec("AGN", 0, 0, 0, agn_pq, None),
        _FilePartSpec("SNIa", 0, 0, 1, p0_pq, None),
        _FilePartSpec("SNIa", 0, 1, 2, p1_pq, None),
    ]
    p1_results = [_run_pass1_task(_Pass1Task(s, survey_idx=0)) for s in specs]
    plan = _prepare_pass1_plan(p1_results, params_map={"SNIa": ("host.*",)}, inv_map={})
    assert plan is not None
    assert plan.param_target_types_by_class["SNIa"]["host.vec"] == pa.list_(pa.float64())
    assert plan.param_target_types_by_class["SNIa"]["host.tag"] == pa.dictionary(pa.int32(), pa.string())

    # Every component in its own scene; max_rows_per_region=5 splits patch A (5 comps) vs patch B (2 comps).
    scene_ids = np.arange(plan.all_ra.size, dtype=np.int64)
    part = partition_sky(plan.all_ra, plan.all_dec, scene_ids, max_rows_per_region=5, margin=0.0, max_order=2)
    assert len(part.regions) == 2

    monkeypatch.setattr(_parquet_resort_mod, "_PASS2_MAX_COMPONENTS_PER_RG", 2)
    with _survey_work_dir(tmp_path / "work", output_path=None, survey_name="lsst") as run_dir:
        p2_tasks = _build_pass2_tasks(
            plan,
            component_scene_ids=scene_ids,
            partition=part,
            survey_idx=0,
            run_work_dir=run_dir,
        )
        assert isinstance(p2_tasks[0].truth_id_start, int)
        assert p2_tasks[0].comp_reg_offsets.size == p2_tasks[0].sorted_pos.size + 1
        p2_results = [_run_pass2_task(t) for t in p2_tasks]
        sn_p0_res = next(r for r in p2_results if r.part_seq == 1)
        sn_p1_res = next(r for r in p2_results if r.part_seq == 2)
        # Single Pass 2 temp file spans BOTH regions: 2 row groups for patch A, 1 row group for patch B.
        assert len(sn_p0_res.region_to_rgs) == 2
        assert sorted(len(rgs) for rgs in sn_p0_res.region_to_rgs.values()) == [1, 2]

        # Dictionary compaction: patch B and p1's identity-slice RG keep only active entries.
        patch_b_rg = next(rgs[0] for rgs in sn_p0_res.region_to_rgs.values() if len(rgs) == 1)
        patch_b_tbl = pq.ParquetFile(sn_p0_res.tmp_path).read_row_group(patch_b_rg)
        tag_col = patch_b_tbl["param_0"].combine_chunks()
        assert len(tag_col.dictionary) == 1 and tag_col.to_pylist() == ["patch_b_only"]
        p1_tag = pq.ParquetFile(sn_p1_res.tmp_path).read_row_group(0)["param_0"].combine_chunks()
        assert len(p1_tag.dictionary) == 1 and p1_tag.to_pylist() == ["omega"]

        sources = _build_region_sources(p2_results, n_regions=len(part.regions), survey_idx=0)
        assert (
            _build_region_sources(list(reversed(p2_results)), n_regions=len(part.regions), survey_idx=0)
            == sources
        )

        # Spy on pq.ParquetFile.read_row_groups to prove strict region isolation (no foreign RGs read).
        read_calls: list[list[int]] = []
        orig_read_rgs = pq.ParquetFile.read_row_groups

        def _spy_read_rgs(self: pq.ParquetFile, row_groups: Any, *args: Any, **kwargs: Any) -> pa.Table:
            read_calls.append(list(row_groups))
            return orig_read_rgs(self, row_groups, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "read_row_groups", _spy_read_rgs)

        ref_ct = build_component_table(
            {"AGN": agn_df, "SNIa": [ClassRound((p0_df, p1_df))]},
            survey_idx=0,
            params={"SNIa": ("host.*",)},
        )

        total_sn_p0_rgs = sum(len(rgs) for rgs in sn_p0_res.region_to_rgs.values())
        assert total_sn_p0_rgs == 3
        for reg_idx, (reg, src) in enumerate(zip(part.regions, sources, strict=True)):
            read_calls.clear()
            reg_ct, reg_scenes = _load_region_component_table(src)
            assert isinstance(reg_ct, ComponentTable)
            assert len(read_calls) == len(src.chunks)
            for (_, tmp_p, _, expected_rgs), actual_rgs in zip(src.chunks, read_calls, strict=True):
                assert actual_rgs == list(expected_rgs)
                if tmp_p == sn_p0_res.tmp_path:
                    assert actual_rgs == list(sn_p0_res.region_to_rgs[reg_idx])
                    assert len(actual_rgs) < total_sn_p0_rgs

            expected_sids = part.region_scene_ids[reg]
            assert tuple(sid for sid, _ in reg_scenes) == expected_sids
            expected_tids = [sid for sid in expected_sids]
            ref_sub = ref_ct.select(expected_tids)
            pd.testing.assert_frame_equal(reg_ct.components, ref_sub.components)
            pd.testing.assert_frame_equal(reg_ct.observations, ref_sub.observations)
            assert set(reg_ct.params) == set(ref_sub.params)
            for cls_name in ref_sub.params:
                pd.testing.assert_frame_equal(reg_ct.params[cls_name], ref_sub.params[cls_name])
            # Both disjoint regions carry unified list<float64> for SNIa host.vec (Review Focus #4).
            assert reg_ct.params["SNIa"]["host.vec"].dtype == pd.ArrowDtype(pa.list_(pa.float64()))
            if "AGN" in reg_ct.params:
                assert list(reg_ct.params["AGN"].columns) == []


def test_cross_part_group_invariant_digests_and_mismatch(
    tmp_path: Path,
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
) -> None:
    """Within-part (later part/class with truth_id > 0) and cross-part invariant checks catch mismatches."""
    p0_df = make_nested_frame(
        [comp_row(0, 10.0, 0.0), comp_row(1, 10.01, 0.0)],
        params={
            "lens.system_id": [7, 7],
            "lens.z_lens": [0.5, 0.5],
            "lens.opt": [float("nan"), float("nan")],
            "lens.zero": [-0.0, 0.0],
            "lens.vec": [[1.0, float("nan")], [1.0, float("nan")]],
        },
        params_arrow_types={"lens.vec": pa.list_(pa.float64(), 2)},
    )
    # Later part (truth_ids=[2, 3, 4]) has TWO rows in a new repeated group 8 to test within-part alignment!
    p1_ok = make_nested_frame(
        [comp_row(0, 200.0, 0.0), comp_row(1, 200.01, 0.0), comp_row(2, 200.02, 0.0)],
        params={
            "lens.system_id": [7, 8, 8],
            "lens.z_lens": [0.5, 0.6, 0.6],
            "lens.opt": [None, None, None],
            "lens.zero": [0.0, 0.0, -0.0],
            "lens.vec": [[1.0, float("nan")], [2.0, 3.0], [2.0, 3.0]],
        },
        params_arrow_types={"lens.opt": pa.float64(), "lens.vec": pa.list_(pa.float64())},
    )
    # Cross-part mismatch on group 7.
    p1_bad_cross = make_nested_frame(
        [comp_row(0, 200.0, 0.0)],
        params={
            "lens.system_id": [7],
            "lens.z_lens": [0.9],
            "lens.opt": [None],
            "lens.zero": [0.0],
            "lens.vec": [[1.0, float("nan")]],
        },
        params_arrow_types={"lens.opt": pa.float64(), "lens.vec": pa.list_(pa.float64())},
    )
    # Within-part mismatch in later part (truth_ids=[2, 3] for group 8 -> previously silently missed!).
    p1_bad_within = make_nested_frame(
        [comp_row(0, 200.0, 0.0), comp_row(1, 200.01, 0.0)],
        params={
            "lens.system_id": [8, 8],
            "lens.z_lens": [0.4, 0.8],
            "lens.opt": [None, None],
            "lens.zero": [0.0, 0.0],
            "lens.vec": [[1.0, 2.0], [1.0, 2.0]],
        },
        params_arrow_types={"lens.opt": pa.float64(), "lens.vec": pa.list_(pa.float64())},
    )
    # Earlier class shifting truth_ids of glSNIa (testing later-class truth_id offset [1, 2] matching!).
    prefix_cls = make_nested_frame([comp_row(0, 50.0, 0.0)])

    p0_pq = tmp_path / "p0.parquet"
    p1_ok_pq = tmp_path / "p1_ok.parquet"
    p1_bad_cross_pq = tmp_path / "p1_bad_cross.parquet"
    p1_bad_within_pq = tmp_path / "p1_bad_within.parquet"
    prefix_pq = tmp_path / "prefix.parquet"
    p0_df.to_parquet(p0_pq)
    p1_ok.to_parquet(p1_ok_pq)
    p1_bad_cross.to_parquet(p1_bad_cross_pq)
    p1_bad_within.to_parquet(p1_bad_within_pq)
    prefix_cls.to_parquet(prefix_pq)

    def _run_parts(specs: list[_FilePartSpec]) -> None:
        p1_res = [_run_pass1_task(_Pass1Task(s, survey_idx=0)) for s in specs]
        plan = _prepare_pass1_plan(p1_res, params_map={}, inv_map={"glSNIa": ("lens.*",)})
        assert plan is not None
        sids = np.arange(plan.all_ra.size, dtype=np.int64)
        part = partition_sky(plan.all_ra, plan.all_dec, sids, max_rows_per_region=3, margin=0.0)
        with _survey_work_dir(tmp_path / "work", output_path=None, survey_name="lsst") as run_dir:
            p2_tasks = _build_pass2_tasks(
                plan, component_scene_ids=sids, partition=part, survey_idx=0, run_work_dir=run_dir
            )
            p2_res = [_run_pass2_task(t) for t in p2_tasks]
            _verify_cross_part_digests(p2_res)

    # Matching later-class (truth_ids shifted by 1) AND matching later-part repeated group pass cleanly.
    _run_parts(
        [
            _FilePartSpec("AGN", 0, 0, 0, prefix_pq, None),
            _FilePartSpec("glSNIa", 0, 0, 1, p0_pq, "lens.system_id"),
            _FilePartSpec("glSNIa", 0, 1, 2, p1_ok_pq, "lens.system_id"),
        ]
    )

    # Cross-part mismatch raises naming node, field, class, and group_id.
    with pytest.raises(ValueError) as exc_info:
        _run_parts(
            [
                _FilePartSpec("glSNIa", 0, 0, 0, p0_pq, "lens.system_id"),
                _FilePartSpec("glSNIa", 0, 1, 1, p1_bad_cross_pq, "lens.system_id"),
            ]
        )
    msg = str(exc_info.value)
    assert "lens" in msg and "lens.z_lens" in msg and "glSNIa" in msg and "glSNIa:r0:7" in msg

    # Within-part mismatch in later part (truth_ids=[2, 3]) MUST be caught by Pass 2!
    with pytest.raises(ValueError) as exc_within:
        _run_parts(
            [
                _FilePartSpec("glSNIa", 0, 0, 0, p0_pq, "lens.system_id"),
                _FilePartSpec("glSNIa", 0, 1, 1, p1_bad_within_pq, "lens.system_id"),
            ]
        )
    msg_w = str(exc_within.value)
    assert "lens" in msg_w and "lens.z_lens" in msg_w and "glSNIa" in msg_w and "glSNIa:r0:8" in msg_w


def test_survey_work_dir_placement_and_cleanup(tmp_path: Path) -> None:
    """_survey_work_dir places run subdirs correctly and cleans up without masking exceptions."""
    # 1. Explicit work_dir: parent preserved, run subdir removed on normal exit and on exception.
    explicit = tmp_path / "my_work"
    with _survey_work_dir(explicit, output_path=tmp_path / "out", survey_name="lsst") as run_dir:
        assert run_dir.is_dir() and run_dir.parent == explicit.absolute()
        (run_dir / "part_000000.parquet").write_bytes(b"abc")
    assert explicit.is_dir() and not run_dir.exists()

    with pytest.raises(RuntimeError, match="original boom"):
        with _survey_work_dir(explicit, output_path=None, survey_name="lsst") as run_dir_err:
            assert run_dir_err.is_dir()
            raise RuntimeError("original boom")
    assert explicit.is_dir() and not run_dir_err.exists()

    # 2. work_dir=None with output_path: sibling of output_path.
    out_root = tmp_path / "catalog_out"
    with _survey_work_dir(None, output_path=out_root, survey_name="lsst") as sib_dir:
        assert sib_dir.is_dir() and sib_dir.parent == out_root.absolute().parent
        assert sib_dir.name.startswith(".emulynx_work_")
    assert not sib_dir.exists()

    # 3. Both None: system temp directory.
    with _survey_work_dir(None, output_path=None, survey_name="lsst") as sys_dir:
        assert sys_dir.is_dir() and sys_dir.name.startswith("emulynx_work_")
    assert not sys_dir.exists()


def test_canonical_param_digest_parquet_arrow_types() -> None:
    """_canonical_param_digest normalizes NaN/-0.0 and separates types and exact large integers."""
    d = _canonical_param_digest
    assert len(d(None)) == 32
    assert d(None) == d(float("nan"))
    assert d(0.0) == d(-0.0)
    assert d(float("inf")) != d(float("-inf"))
    assert d((1 << 60) + 1) != d(1 << 60)
    assert d(True) != d(1) and d(False) != d(0)
    assert d("abc") != d(b"abc")
    assert d([1.0, None, [float("nan")]]) == d([1.0, float("nan"), [None]])
    assert d([1, 2]) != d([2, 1])
    map_val = pa.scalar([("a", 1.0), ("b", float("nan"))], type=pa.map_(pa.string(), pa.float64())).as_py()
    assert d(map_val) == d([("a", 1.0), ("b", None)])
    assert d(map_val) != d([("a", 2.0), ("b", None)])
    with pytest.raises(TypeError, match="Unsupported non-canonical parameter value"):
        d(object())
