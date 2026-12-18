"""Shared pytest fixtures for the emulynx test suite."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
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

from emulynx.components import ComponentTable, build_component_table
from emulynx.sampler import KeyedSampler
from emulynx.stages import Stage
from emulynx.workspace import STANDARD_PRODUCTS, SceneContext, VisitContext, Workspace

_DEFAULT_OBSTABLE: Any = object()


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


class _SpawnPoolManager:
    """Lazy session-scoped ``spawn`` ``ProcessPoolExecutor`` with automatic crash recovery."""

    def __init__(self, max_workers: int = 2) -> None:
        self._max_workers = max_workers
        self._pool: ProcessPoolExecutor | None = None

    def _is_healthy(self, *, probe: bool) -> bool:
        """Return True if the live pool is neither broken nor shut down."""
        if self._pool is None:
            return False
        if getattr(self._pool, "_broken", False) or getattr(self._pool, "_shutdown_thread", False):
            return False
        if not probe:
            return True
        try:
            return self._pool.submit(int, 0).result(timeout=60) == 0
        except (BrokenProcessPool, RuntimeError, TimeoutError):
            return False

    def get(self) -> ProcessPoolExecutor:
        """Return a live ``spawn`` pool, creating or recreating it on demand."""
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self._max_workers, mp_context=multiprocessing.get_context("spawn")
            )
            return self._pool
        if not self._is_healthy(probe=True):
            self.close(wait=False)
            self._pool = ProcessPoolExecutor(
                max_workers=self._max_workers, mp_context=multiprocessing.get_context("spawn")
            )
        assert self._pool is not None
        return self._pool

    def close(self, *, wait: bool = True) -> None:
        """Shut down and discard the current pool if present."""
        if self._pool is not None:
            try:
                self._pool.shutdown(wait=wait, cancel_futures=True)
            finally:
                self._pool = None


@pytest.fixture(scope="session")
def _spawn_pool_manager() -> Iterator[_SpawnPoolManager]:
    """Provide one lazy session-wide manager for the shared ``spawn`` process pool."""
    manager = _SpawnPoolManager(max_workers=2)
    try:
        yield manager
    finally:
        manager.close()


@pytest.fixture
def spawn_pool(_spawn_pool_manager: _SpawnPoolManager) -> Iterator[ProcessPoolExecutor]:
    """Yield a live shared ``spawn`` ``ProcessPoolExecutor`` (pass directly, never ``with``)."""
    yield _spawn_pool_manager.get()
    if not _spawn_pool_manager._is_healthy(probe=False):
        _spawn_pool_manager.close()


@pytest.fixture
def make_nested_frame() -> Callable[..., NestedFrame]:
    """Return a factory function constructing ``lightcurvelynx``-shaped ``NestedFrame``s."""
    return _build_nested_frame


@pytest.fixture
def make_workspace(
    simple_obstable: ObsTable,
    make_nested_frame: Callable[..., NestedFrame],
) -> Callable[..., Workspace]:
    """Return a factory building a minimal valid ``Workspace``."""

    def _factory(
        *,
        survey_info: SurveyInfo | None = None,
        components: ComponentTable | None = None,
        visit: VisitContext | None = None,
        obstable: ObsTable | None = _DEFAULT_OBSTABLE,
        extra_lifetimes: dict[str, Any] | None = None,
        stage_dir: Path | None = None,
        seed: int = 7,
    ) -> Workspace:
        if components is None:
            nf = make_nested_frame(
                [
                    _comp_row(
                        row_id=0,
                        ra=180.0,
                        dec=0.0,
                        lc=[
                            _obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r"),
                            _obs_dict(obs_idx=1, mjd=60001.0, flux=120.0, band="g"),
                        ],
                    )
                ]
            )
            ct = build_component_table({"SNIa": nf}, survey_idx=0)
        else:
            ct = components
        info = (
            survey_info
            if survey_info is not None
            else SurveyInfo(
                simple_obstable, passbands=None, noise_model=None, survey_name="none", validate=False
            )
        )
        sampler_obstable = info.obstable if obstable is _DEFAULT_OBSTABLE else obstable
        sampler = KeyedSampler(seed=seed, survey_name=info.survey_name, obstable=sampler_obstable)
        lifetimes = {k: v.lifetime for k, v in STANDARD_PRODUCTS.items()}
        if extra_lifetimes:
            lifetimes.update(extra_lifetimes)
        work = Workspace(
            components=ct,
            survey_info=info,
            sampler=sampler,
            stamp_size=51,
            scene=SceneContext(scene_id=0, region=(0, 0)),
            product_lifetimes=lifetimes,
            stage_dir=stage_dir,
        )
        if visit is not None:
            work._set_visit(visit)
        return work

    return _factory


def _run_stage_in_workspace(work: Workspace, stage: Stage, stage_idx: int = 1) -> None:
    """Execute ``stage.run(work)`` inside its declared Workspace permission frame."""
    writes = frozenset(w if isinstance(w, str) else w.name for w in stage.writes)
    reads = frozenset(stage.reads)
    nested = {c.name: c for c in stage.resolve_columns(stamp_size=work.stamp_size) if c.row_kind == "nested"}
    with work._stage_scope(stage_idx, stage, reads=reads, writes=writes, nested_specs=nested):
        stage.run(work)


@pytest.fixture
def run_stage_in_workspace() -> Callable[..., None]:
    """Return a helper executing ``stage.run(work)`` inside its declared Workspace scope."""
    return _run_stage_in_workspace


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
