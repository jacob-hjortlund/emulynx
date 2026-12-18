"""Shared pytest fixtures for the emulynx test suite."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from nested_pandas import NestedFrame


def _build_nested_frame(
    rows: Sequence[Mapping[str, Any]],
    *,
    params: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]] | None = None,
    params_arrow_types: Mapping[str, pa.DataType] | None = None,
    params_as_dict: bool = False,
    include_ignored_cols: bool = True,
    categorical_filter: bool = False,
    index: Sequence[int] | None = None,
) -> NestedFrame:
    """Build a synthetic ``lightcurvelynx``-shaped ``NestedFrame`` for tests."""
    n_rows = len(rows)
    frame_index = list(range(n_rows)) if index is None else list(index)
    if len(frame_index) != n_rows:
        raise ValueError("Length of index must match number of rows.")

    outer_data: dict[str, pd.Series] = {
        "id": pd.Series([r["id"] for r in rows], dtype=pd.Int64Dtype(), index=frame_index),
        "ra": pd.Series([r["ra"] for r in rows], dtype=np.float64, index=frame_index),
        "dec": pd.Series([r["dec"] for r in rows], dtype=np.float64, index=frame_index),
    }
    nf = NestedFrame(outer_data, index=frame_index)

    lc_index: list[int] = []
    lc_cols: dict[str, list[Any]] = {
        "mjd": [],
        "filter": [],
        "flux_perfect": [],
        "survey_idx": [],
        "obs_idx": [],
    }
    if include_ignored_cols:
        lc_cols["flux"] = []
        lc_cols["fluxerr"] = []
        lc_cols["is_saturated"] = []

    for row_label, row in zip(frame_index, rows, strict=True):
        obs_list = row.get("lightcurve") or []
        for obs in obs_list:
            lc_index.append(row_label)
            lc_cols["mjd"].append(obs["mjd"])
            lc_cols["filter"].append(obs["filter"])
            lc_cols["flux_perfect"].append(obs["flux_perfect"])
            lc_cols["survey_idx"].append(obs["survey_idx"])
            lc_cols["obs_idx"].append(obs["obs_idx"])
            if include_ignored_cols:
                lc_cols["flux"].append(obs.get("flux", obs["flux_perfect"]))
                lc_cols["fluxerr"].append(obs.get("fluxerr", 1.0))
                lc_cols["is_saturated"].append(obs.get("is_saturated", False))

    filter_dtype: Any = pd.CategoricalDtype() if categorical_filter else pd.StringDtype()
    lc_typed: dict[str, pd.Series] = {
        "mjd": pd.Series(lc_cols["mjd"], dtype=np.float64, index=lc_index),
        "filter": pd.Series(lc_cols["filter"], dtype=filter_dtype, index=lc_index),
        "flux_perfect": pd.Series(lc_cols["flux_perfect"], dtype=np.float64, index=lc_index),
        "survey_idx": pd.Series(lc_cols["survey_idx"], dtype=pd.Int64Dtype(), index=lc_index),
        "obs_idx": pd.Series(lc_cols["obs_idx"], dtype=pd.Int64Dtype(), index=lc_index),
    }
    if include_ignored_cols:
        lc_typed["flux"] = pd.Series(lc_cols["flux"], dtype=np.float64, index=lc_index)
        lc_typed["fluxerr"] = pd.Series(lc_cols["fluxerr"], dtype=np.float64, index=lc_index)
        lc_typed["is_saturated"] = pd.Series(lc_cols["is_saturated"], dtype=pd.BooleanDtype(), index=lc_index)

    lc_df = pd.DataFrame(lc_typed)
    nf = nf.join_nested(lc_df, "lightcurve")

    if params is not None:
        if params_as_dict:
            if isinstance(params, Mapping):
                row_dicts = [{k: v[i] for k, v in params.items()} for i in range(n_rows)]
            else:
                row_dicts = [dict(d) if isinstance(d, Mapping) else d for d in params]
            nf["params"] = pd.Series(row_dicts, dtype=object, index=frame_index)
        else:
            if not isinstance(params, Mapping):
                raise ValueError("Arrow params require a column mapping {field_name: values}.")
            names = list(params.keys())
            arrow_types = params_arrow_types or {}
            arrays = [
                pa.array(params[name], type=arrow_types[name])
                if name in arrow_types
                else pa.array(params[name])
                for name in names
            ]
            struct_arr = pa.StructArray.from_arrays(arrays, names=names)
            nf["params"] = pd.Series(struct_arr, dtype=pd.ArrowDtype(struct_arr.type), index=frame_index)

    return nf


def _obs_dict(
    obs_idx: Any = 0,
    mjd: float = 60000.0,
    flux: float = 10.0,
    band: str = "r",
    survey_idx: Any = 0,
    **extra: Any,
) -> dict[str, Any]:
    """Build one synthetic lightcurve observation dict."""
    return {
        "mjd": mjd,
        "filter": band,
        "flux_perfect": flux,
        "survey_idx": survey_idx,
        "obs_idx": obs_idx,
        **extra,
    }


def _comp_row(
    row_id: Any = 0,
    ra: float = 10.0,
    dec: float = 0.0,
    lc: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one synthetic outer NestedFrame component row dict."""
    return {"id": row_id, "ra": ra, "dec": dec, "lightcurve": [_obs_dict()] if lc is None else list(lc)}


@pytest.fixture
def obs_dict() -> Callable[..., dict[str, Any]]:
    """Return a factory constructing one synthetic lightcurve observation dict."""
    return _obs_dict


@pytest.fixture
def comp_row() -> Callable[..., dict[str, Any]]:
    """Return a factory constructing one synthetic outer NestedFrame component row dict."""
    return _comp_row


@pytest.fixture
def make_nested_frame() -> Callable[..., NestedFrame]:
    """Return a factory function constructing ``lightcurvelynx``-shaped ``NestedFrame``s."""
    return _build_nested_frame
