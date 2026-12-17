"""Shared pytest fixtures for the emulynx test suite."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.astro_utils.spectrograph import Spectrograph
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame


@pytest.fixture
def simple_obstable() -> ObsTable:
    """Return a 5-visit ObsTable spanning mid-latitudes, RA wraparound, and high Dec."""
    seeing = np.array([0.7, 0.9, 0.6, 1.1, 0.8], dtype=np.float64)
    pixel_scale = 0.2
    psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing / pixel_scale) ** 2
    table = pd.DataFrame(
        {
            "ra": [180.0, 359.95, 0.05, 120.0, 240.0],
            "dec": [0.0, -25.0, 15.0, 89.0, -89.0],
            "time": [60000.0, 60001.0, 60002.0, 60003.0, 60004.0],
            "filter": ["r", "g", "i", "r", "z"],
            "seeing": seeing,
            "psf_footprint": psf_footprint,
        }
    )
    return ObsTable(table, pixel_scale=pixel_scale, survey_name="test_survey")


@pytest.fixture
def seeing_only_obstable() -> ObsTable:
    """Return a 3-visit ObsTable with seeing (arcsec) only and no psf_footprint."""
    table = pd.DataFrame(
        {
            "ra": [10.0, 20.0, 30.0],
            "dec": [-10.0, 0.0, 10.0],
            "time": [60010.0, 60011.0, 60012.0],
            "filter": ["g", "r", "i"],
            "seeing": [0.7, 0.9, 1.2],
        }
    )
    return ObsTable(table, survey_name="seeing_only")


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
    """Build a synthetic ``lightcurvelynx``-shaped ``NestedFrame`` for tests.

    Parameters
    ----------
    rows : sequence of mapping
        Per-object records containing ``id``, ``ra``, ``dec``, and ``lightcurve``
        (a sequence of observation dicts or ``None``/empty for zero observations).
    params : mapping or sequence of mapping, optional
        Parameter values either as ``{field_name: values}`` column mapping or as a
        per-row sequence of dicts.
    params_arrow_types : mapping of str to pyarrow.DataType, optional
        Explicit Arrow types per parameter column when building a PyArrow StructArray.
    params_as_dict : bool, default False
        If True, store ``params`` as an object-dtype Series of Python dicts instead of
        a PyArrow StructArray.
    include_ignored_cols : bool, default True
        Whether to include ``flux``, ``fluxerr``, and ``is_saturated`` in ``lightcurve``.
    categorical_filter : bool, default False
        Whether to store ``lightcurve.filter`` with pandas categorical dtype.
    index : sequence of int, optional
        Optional explicit index for the outer ``NestedFrame`` (e.g. non-RangeIndex).

    Returns
    -------
    NestedFrame
        NestedFrame matching ``lightcurvelynx.simulate_lightcurves`` schema.
    """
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


@pytest.fixture
def make_nested_frame() -> Callable[..., NestedFrame]:
    """Return a factory function constructing ``lightcurvelynx``-shaped ``NestedFrame``s."""
    return _build_nested_frame


def _make_test_passbands(filters: Sequence[str] = ("g", "r", "i", "z")) -> PassbandGroup:
    """Build lightweight top-hat passbands for unit-test ``SurveyInfo`` fixtures."""
    pbs = [
        Passband(
            np.array([[4000.0 + i * 1000.0, 1.0], [5000.0 + i * 1000.0, 1.0]]), survey="test", filter_name=f
        )
        for i, f in enumerate(filters)
    ]
    return PassbandGroup(pbs)


@pytest.fixture
def simple_survey_info(simple_obstable: ObsTable) -> SurveyInfo:
    """Return a 5-visit ``SurveyInfo`` with deterministic ``ConstantFluxNoiseModel(10.0)``."""
    return SurveyInfo(
        simple_obstable,
        passbands=_make_test_passbands(("g", "r", "i", "z")),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="test_survey",
        validate=True,
    )


@pytest.fixture
def no_noise_survey_info(simple_obstable: ObsTable) -> SurveyInfo:
    """Return a ``SurveyInfo`` with ``noise_model=None`` (for pure-image / stub tests)."""
    info = SurveyInfo(
        simple_obstable,
        passbands=_make_test_passbands(("g", "r", "i", "z")),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="no_noise",
        validate=False,
    )
    info.noise_model = None
    return info


@pytest.fixture
def spectrograph_survey_info(simple_obstable: ObsTable) -> SurveyInfo:
    """Return a spectroscopic ``SurveyInfo`` whose ``passbands`` is a ``Spectrograph``."""
    spec = Spectrograph(waves_min=np.array([4000.0, 5000.0]), waves_max=np.array([5000.0, 6000.0]))
    info = SurveyInfo(
        simple_obstable,
        passbands=spec,
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="spec_survey",
        validate=False,
    )
    info.noise_model = None
    return info
