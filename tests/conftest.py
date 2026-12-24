"""Shared pytest fixtures for the emulynx test suite."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.astro_utils.spectrograph import Spectrograph
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedDtype, NestedFrame

from emulynx.batch import BatchWorkspace
from emulynx.components import ComponentTable, build_component_table
from emulynx.pipeline_emulator import PipelineEmulator, SceneExecutionResult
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


@pytest.fixture(scope="session")
def obs_dict() -> Callable[..., dict[str, Any]]:
    """Return a factory constructing one synthetic lightcurve observation dict."""
    return _obs_dict


@pytest.fixture(scope="session")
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


@pytest.fixture(scope="session")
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
        stamp_size: int = 51,
        image_cutout_size: int | None = None,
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
            stamp_size=stamp_size,
            image_cutout_size=image_cutout_size,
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


@pytest.fixture
def make_template_runner(
    make_workspace: Callable[..., Workspace], run_stage_in_workspace: Callable[..., None]
) -> Callable[..., tuple[Workspace, Callable[..., Any]]]:
    """Return a factory building a template-stage ``Workspace`` and ``run_visit`` helper."""

    def _build(
        survey_info: SurveyInfo,
        *,
        components: ComponentTable | None = None,
        profile: Any = None,
        static_light: Any = None,
        stamp_size: int = 51,
        seed: int = 7,
    ) -> tuple[Workspace, Callable[..., Any]]:
        from emulynx.images import Gaussian, UsePSF
        from emulynx.images.templates import _COADD_CACHE_PRODUCT
        from emulynx.stages import StaticLightStage

        work = make_workspace(
            components=components,
            survey_info=survey_info,
            extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
            stamp_size=stamp_size,
            seed=seed,
        )
        run_stage_in_workspace(work, UsePSF(Gaussian() if profile is None else profile), stage_idx=0)
        if static_light is None:
            run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
        else:
            with work._stage_scope(
                1, Stage(), reads=frozenset(), writes=frozenset({"static_light"}), nested_specs={}
            ):
                work["static_light"] = static_light
        obs = survey_info.obstable

        def _run_visit(stage: Stage, obs_idx: int, *, mjd: float | None = None) -> Any:
            t = float(obs["time"].iloc[obs_idx]) if mjd is None else mjd
            flt, raw_ps = obs["filter"], obs["pixel_scale"]
            band = flt if isinstance(flt, str) else str(flt.iloc[obs_idx])
            ps = (
                float(raw_ps)
                if isinstance(raw_ps, int | float | np.floating)
                else float(raw_ps.iloc[obs_idx])
            )
            vc = VisitContext(
                obs_idx=obs_idx,
                mjd=t,
                filter=band,
                pixel_scale=ps,
                rotation=0.0,
                psf_sigma=None,
                sigma_f=None,
            )
            work._set_visit(vc)
            run_stage_in_workspace(work, stage, stage_idx=2)
            with work._stage_scope(
                3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}
            ):
                return work["template"]

        return work, _run_visit

    return _build


def _seed_batch_workspace(batch: BatchWorkspace, products: Mapping[str, Any]) -> None:
    """Seed ``products`` onto ``batch`` via a temporary stage write scope."""
    writes = frozenset(products.keys())
    with batch._stage_scope(0, Stage(), reads=frozenset(), writes=writes):
        for name, value in products.items():
            batch[name] = value


@pytest.fixture
def seed_batch_workspace() -> Callable[[BatchWorkspace, Mapping[str, Any]], None]:
    """Return a helper seeding products onto a ``BatchWorkspace`` via a temporary write scope."""
    return _seed_batch_workspace


def _make_counting_stage(
    base_cls: type[Stage], counter: dict[str, int], key: str, *args: Any, **kwargs: Any
) -> Stage:
    """Instantiate a dynamic subclass of ``base_cls`` counting ``run_batch`` and ``run`` calls."""

    class _CountingStage(base_cls):  # type: ignore[valid-type, misc]
        def run_batch(self, batch: BatchWorkspace) -> None:
            counter[f"{key}_batch"] = counter.get(f"{key}_batch", 0) + 1
            super().run_batch(batch)

        def run(self, work: Workspace) -> None:
            counter[f"{key}_run"] = counter.get(f"{key}_run", 0) + 1
            super().run(work)

    _CountingStage.__name__ = f"_Counting{base_cls.__name__}"
    return _CountingStage(*args, **kwargs)


@pytest.fixture
def make_counting_stage() -> Callable[..., Stage]:
    """Return a factory wrapping a ``Stage`` subclass to count ``run_batch`` and ``run`` calls."""
    return _make_counting_stage


def _spy_stage_counts(
    monkeypatch: pytest.MonkeyPatch, emu: PipelineEmulator
) -> tuple[dict[str, int], dict[str, int]]:
    """Wrap eager stages on ``emu`` to record ``run_batch`` and ``run`` call counts by class name."""
    batch_calls: dict[str, int] = {}
    loop_calls: dict[str, int] = {}
    for st in emu.stages[1:]:
        if st.on_demand:
            continue
        name = st.__class__.__name__
        orig_r, orig_b = st.run, st.run_batch

        def _wr(work: Workspace, _fn: Callable[[Workspace], None] = orig_r, _n: str = name) -> None:
            loop_calls[_n] = loop_calls.get(_n, 0) + 1
            _fn(work)

        def _wb(
            batch: BatchWorkspace, _fn: Callable[[BatchWorkspace], None] = orig_b, _n: str = name
        ) -> None:
            batch_calls[_n] = batch_calls.get(_n, 0) + 1
            _fn(batch)

        monkeypatch.setattr(st, "run", _wr)
        monkeypatch.setattr(st, "run_batch", _wb)
    return batch_calls, loop_calls


@pytest.fixture
def spy_stage_counts() -> Callable[
    [pytest.MonkeyPatch, PipelineEmulator], tuple[dict[str, int], dict[str, int]]
]:
    """Return a helper wrapping eager stages on an emulator to record batch and loop call counts."""
    return _spy_stage_counts


def _make_test_passbands(
    filters: Sequence[str] = ("g", "r", "i", "z"), *, survey: str = "test"
) -> PassbandGroup:
    """Build lightweight top-hat passbands for unit-test ``SurveyInfo`` fixtures."""
    pbs = [
        Passband(
            np.array([[4000.0 + i * 1000.0, 1.0], [5000.0 + i * 1000.0, 1.0]]), survey=survey, filter_name=f
        )
        for i, f in enumerate(filters)
    ]
    return PassbandGroup(pbs)


@pytest.fixture(scope="session")
def make_passbands() -> Callable[..., PassbandGroup]:
    """Return a factory building lightweight top-hat passband groups."""
    return _make_test_passbands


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
def make_survey_info() -> Callable[..., SurveyInfo]:
    """Return a parameterized factory constructing synthetic photometric ``SurveyInfo``s."""

    def _factory(
        name: str = "lsst",
        *,
        n_visits: int | None = None,
        pixel_scale: float = 0.2,
        ra_center: float = 180.0,
        dec_center: float = 0.0,
        rotation: Sequence[float] | None = None,
        filters: Sequence[str] | None = None,
        seeing: float | Sequence[float] = 0.8,
        noise_err: float | None = 10.0,
        times: Sequence[float] | None = None,
    ) -> SurveyInfo:
        if n_visits is None:
            resolved_n = len(times) if times is not None else 2
        else:
            resolved_n = n_visits
            if times is not None and len(times) != resolved_n:
                raise ValueError(f"len(times)={len(times)} must match n_visits={resolved_n}.")

        if resolved_n == 0:
            table = pd.DataFrame(
                {
                    "ra": pd.Series([], dtype=np.float64),
                    "dec": pd.Series([], dtype=np.float64),
                    "time": pd.Series([], dtype=np.float64),
                    "filter": pd.Series([], dtype=object),
                    "seeing": pd.Series([], dtype=np.float64),
                    "psf_footprint": pd.Series([], dtype=np.float64),
                }
            )
            band_names: tuple[str, ...] = ("r", "g") if filters is None else tuple(dict.fromkeys(filters))
        else:
            seeing_arr = (
                np.full(resolved_n, float(seeing), dtype=np.float64)
                if isinstance(seeing, int | float)
                else np.asarray(seeing, dtype=np.float64)
            )
            psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / pixel_scale) ** 2
            flt_list = (
                ["r" if i % 2 == 0 else "g" for i in range(resolved_n)] if filters is None else list(filters)
            )
            rot_list = [0.0] * resolved_n if rotation is None else list(rotation)
            time_list = (
                [60000.0 + float(i) for i in range(resolved_n)]
                if times is None
                else [float(t) for t in times]
            )
            table = pd.DataFrame(
                {
                    "ra": [ra_center + 0.01 * i for i in range(resolved_n)],
                    "dec": [dec_center for _ in range(resolved_n)],
                    "time": time_list,
                    "filter": flt_list,
                    "seeing": seeing_arr,
                    "psf_footprint": psf_footprint,
                    "rotation": rot_list,
                }
            )
            band_names = tuple(dict.fromkeys(flt_list))
        obstable = ObsTable(table, pixel_scale=pixel_scale, survey_name=name)
        info = SurveyInfo(
            obstable=obstable,
            passbands=_make_test_passbands(band_names),
            noise_model=ConstantFluxNoiseModel(10.0 if noise_err is None else noise_err),
            validate=noise_err is not None,
        )
        if noise_err is None:
            info.noise_model = None
        return info

    return _factory


def _to_combined_pa_array(series: pd.Series) -> pa.Array:
    """Convert a pandas/Arrow-backed Series into a single contiguous Arrow array."""
    arr = pa.array(series.array)
    return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr


def _assert_expand_object_state_equal(actual: NestedFrame, expected: NestedFrame) -> None:
    """Assert ``expand_object_state`` yields identical dtype and Arrow values for two frames."""
    from emulynx.surveys.lsst import expand_object_state

    exp_actual = expand_object_state(actual)["object_state"]
    exp_expected = expand_object_state(expected)["object_state"]
    assert exp_actual.dtype == exp_expected.dtype
    assert _to_combined_pa_array(exp_actual).equals(_to_combined_pa_array(exp_expected))


def _assert_emulated_catalogs_equal(
    left: NestedFrame,
    right: NestedFrame,
    *,
    ignore_object_id_and_order: bool = False,
    ignore_truth_ids: bool = False,
) -> None:
    """Assert exact column-by-column equality of two emulated ``NestedFrame`` catalogs."""
    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    nested_cols = [c for c in left.columns if isinstance(left[c].dtype, NestedDtype)]
    assert nested_cols == [c for c in right.columns if isinstance(right[c].dtype, NestedDtype)]

    if ignore_object_id_and_order:
        sort_cols = ["first_mjd", "last_mjd", "ra", "dec", "n_detections"]
        l_ord = left.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        r_ord = right.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        l_ord = left.reset_index(drop=True)
        r_ord = right.reset_index(drop=True)

    drop_outer = [*nested_cols, *(["object_id"] if (ignore_object_id_and_order or ignore_truth_ids) else [])]
    pd.testing.assert_frame_equal(
        l_ord.drop(columns=drop_outer),
        r_ord.drop(columns=drop_outer),
        check_exact=True,
        check_dtype=True,
    )
    for ncol in nested_cols:
        assert l_ord[ncol].dtype == r_ord[ncol].dtype
        arr_l = _to_combined_pa_array(l_ord[ncol])
        arr_r = _to_combined_pa_array(r_ord[ncol])
        if ncol == "truth" and ignore_truth_ids:
            assert arr_l.type == arr_r.type and len(arr_l) == len(arr_r)
            for i in range(len(l_ord)):
                sub_l = l_ord[ncol].iloc[i]
                sub_r = r_ord[ncol].iloc[i]
                assert list(sub_l.columns) == list(sub_r.columns) and len(sub_l) == len(sub_r)
                assert sorted(sub_l["class_label"].tolist()) == sorted(sub_r["class_label"].tolist())
        else:
            assert arr_l.equals(arr_r), f"Nested column {ncol!r} Arrow mismatch:\n{arr_l}\nvs\n{arr_r}"


def _assert_catalog_blinded(frame: NestedFrame) -> None:
    """Assert dropping ``truth`` removes all truth/internal columns across top and nested tables."""
    assert "truth" in frame.columns
    blinded = frame.drop(columns=["truth"])
    forbidden = {
        "truth",
        "truth_id",
        "class_label",
        "part",
        "row",
        "group_id",
        "n_components",
        "component_count",
    }
    for col in blinded.columns:
        assert not col.startswith("_") and col not in forbidden
    for ncol in blinded.columns:
        if isinstance(blinded[ncol].dtype, NestedDtype):
            for sub in blinded[ncol].nest.columns:
                assert not sub.startswith("_") and sub not in forbidden


def _assert_frames_equal(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    exact: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    check_column_order: bool = True,
) -> None:
    """Assert two DataFrames match exactly or within tight float tolerances preserving discrete/null cols."""
    assert len(actual.columns) == len(expected.columns) and set(actual.columns) == set(expected.columns)
    actual_aligned = (
        actual[expected.columns]
        if (not check_column_order or not exact) and list(actual.columns) != list(expected.columns)
        else actual
    )
    if exact:
        pd.testing.assert_frame_equal(actual_aligned, expected, check_exact=True, check_dtype=True)
        pd.testing.assert_index_equal(actual_aligned.index, expected.index, exact=True)
        return
    assert len(actual_aligned) == len(expected)
    pd.testing.assert_index_equal(actual_aligned.index, expected.index, exact=True)
    for col in expected.columns:
        s_a, s_e = actual_aligned[col], expected[col]
        assert s_a.dtype == s_e.dtype, f"dtype mismatch on {col!r}: {s_a.dtype} vs {s_e.dtype}"
        if pd.api.types.is_float_dtype(s_e.dtype):
            arr_a = s_a.to_numpy(dtype=np.float64, na_value=np.nan)
            arr_e = s_e.to_numpy(dtype=np.float64, na_value=np.nan)
            np.testing.assert_array_equal(np.isnan(arr_a), np.isnan(arr_e), err_msg=f"NaN mask {col!r}")
            ok = ~np.isnan(arr_e)
            if bool(np.any(ok)):
                np.testing.assert_allclose(
                    arr_a[ok], arr_e[ok], rtol=rtol, atol=atol, err_msg=f"Float mismatch on {col!r}"
                )
        else:
            pd.testing.assert_series_equal(s_a, s_e, check_exact=True, check_dtype=True)


def _assert_optional_frame_equal(
    actual: pd.DataFrame | None,
    expected: pd.DataFrame | None,
    *,
    exact: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    check_column_order: bool = True,
) -> None:
    """Assert two optional DataFrames are both ``None`` or match under ``_assert_frames_equal``."""
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        _assert_frames_equal(
            actual, expected, exact=exact, rtol=rtol, atol=atol, check_column_order=check_column_order
        )


def _assert_scene_results_equal(
    actual: Sequence[SceneExecutionResult],
    expected: Sequence[SceneExecutionResult],
    *,
    exact: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    check_column_order: bool = True,
) -> None:
    """Assert two ``SceneExecutionResult`` sequences match across components, objects, history, and rows."""
    assert len(actual) == len(expected)
    for res_a, res_e in zip(actual, expected, strict=True):
        assert res_a.scene_id == res_e.scene_id
        _assert_frames_equal(res_a.components.components, res_e.components.components, exact=True)
        _assert_frames_equal(res_a.components.observations, res_e.components.observations, exact=True)
        assert set(res_a.components.params.keys()) == set(res_e.components.params.keys())
        for cls_k, exp_p in res_e.components.params.items():
            _assert_frames_equal(res_a.components.params[cls_k], exp_p, exact=True)
        _assert_optional_frame_equal(
            res_a.objects,
            res_e.objects,
            exact=exact,
            rtol=rtol,
            atol=atol,
            check_column_order=check_column_order,
        )
        _assert_optional_frame_equal(
            res_a.detection_links,
            res_e.detection_links,
            exact=exact,
            rtol=rtol,
            atol=atol,
            check_column_order=check_column_order,
        )
        assert res_a.history.n_detections == res_e.history.n_detections
        _assert_frames_equal(
            res_a.history.detections,
            res_e.history.detections,
            exact=exact,
            rtol=rtol,
            atol=atol,
            check_column_order=check_column_order,
        )
        _assert_frames_equal(
            res_a.history.forced,
            res_e.history.forced,
            exact=exact,
            rtol=rtol,
            atol=atol,
            check_column_order=check_column_order,
        )
        assert set(res_a.nested_rows.keys()) == set(res_e.nested_rows.keys())
        for tname, exp_list in res_e.nested_rows.items():
            act_list = res_a.nested_rows[tname]
            assert len(act_list) == len(exp_list)
            for df_a, df_e in zip(act_list, exp_list, strict=True):
                _assert_frames_equal(
                    df_a, df_e, exact=exact, rtol=rtol, atol=atol, check_column_order=check_column_order
                )
        assert res_a.deferred_payloads == res_e.deferred_payloads


@pytest.fixture
def assert_scene_results_equal() -> Callable[..., None]:
    """Return a helper asserting parity between two sequences of ``SceneExecutionResult``."""
    return _assert_scene_results_equal


@pytest.fixture
def assert_emulated_catalogs_equal() -> Callable[..., None]:
    """Return a helper asserting exact bit-identity between two emulated ``NestedFrame``s."""
    return _assert_emulated_catalogs_equal


def _assert_parquet_matches_frame(
    parquet_paths: Sequence[Path],
    mem_frame: NestedFrame,
    *,
    is_hats: bool = False,
) -> None:
    """Assert Parquet file(s) match ``mem_frame`` in Arrow schema, values, NestedDtypes, and LSST state."""
    from emulynx.hats_io import HATS_SPATIAL_INDEX_COLUMN, _nested_frame_to_arrow_table

    mem_table, _ = _nested_frame_to_arrow_table(mem_frame, add_healpix_29=is_hats)
    paths_list = list(parquet_paths)
    tables = [pq.ParquetFile(p).read() for p in paths_list]
    for tbl in tables[1:]:
        assert tables[0].schema.equals(tbl.schema), (
            f"Cross-file Arrow schema mismatch:\n{tables[0].schema}\nvs\n{tbl.schema}"
        )

    disk_table = pa.concat_tables(tables)
    assert disk_table.schema.equals(mem_table.schema), (
        f"Disk vs memory Arrow schema mismatch:\n{disk_table.schema}\nvs\n{mem_table.schema}"
    )
    assert disk_table.equals(mem_table), "Disk vs memory Arrow table values/nulls mismatch."

    disk_nf = (
        npd.read_parquet(paths_list[0])
        if len(paths_list) == 1
        else pd.concat([npd.read_parquet(p) for p in paths_list], ignore_index=True)
    )
    disk_check = disk_nf.drop(columns=[HATS_SPATIAL_INDEX_COLUMN]) if is_hats else disk_nf
    assert list(disk_check.columns) == list(mem_frame.columns)
    assert len(disk_check) == len(mem_frame)
    for key_col in ("object_id", "ra", "dec"):
        if key_col in mem_frame.columns:
            assert np.array_equal(disk_check[key_col].to_numpy(), mem_frame[key_col].to_numpy())

    mem_nested = [c for c in mem_frame.columns if isinstance(mem_frame[c].dtype, NestedDtype)]
    disk_nested = [c for c in disk_check.columns if isinstance(disk_check[c].dtype, NestedDtype)]
    assert disk_nested == mem_nested
    for ncol in mem_nested:
        assert disk_check[ncol].dtype == mem_frame[ncol].dtype

    if "truth" in mem_frame.columns:
        _assert_catalog_blinded(disk_check)

    if (
        "band_updates" in mem_frame.columns
        and "lightcurve" in mem_frame.columns
        and {"obj_ra", "obj_dec", "obj_n_detections", "band_flux_mean"}.issubset(
            mem_frame["lightcurve"].nest.columns
        )
    ):
        _assert_expand_object_state_equal(disk_check, mem_frame)


@pytest.fixture
def assert_expand_object_state_equal() -> Callable[[NestedFrame, NestedFrame], None]:
    """Return a helper asserting ``expand_object_state`` matches exactly between two frames."""
    return _assert_expand_object_state_equal


@pytest.fixture
def assert_catalog_blinded() -> Callable[[NestedFrame], None]:
    """Return a helper asserting ``frame.drop(columns=['truth'])`` contains zero truth/internal cols."""
    return _assert_catalog_blinded


def _hats_partition_paths(cat_dir: Path, hcat: Any | None = None) -> list[Path]:
    """Return HATS partition Parquet paths sorted by ascending ``(order, pixel)``."""
    if hcat is None:
        import hats

        hcat = hats.read_hats(cat_dir)
    return [
        cat_dir
        / "dataset"
        / f"Norder={pix.order}"
        / f"Dir={pix.pixel // 10000 * 10000}"
        / f"Npix={pix.pixel}.parquet"
        for pix in sorted(hcat.get_healpix_pixels(), key=lambda p: (p.order, p.pixel))
    ]


@pytest.fixture
def hats_partition_paths() -> Callable[..., list[Path]]:
    """Return a helper listing HATS partition Parquet paths sorted by ``(order, pixel)``."""
    return _hats_partition_paths


@pytest.fixture
def assert_parquet_matches_frame() -> Callable[..., None]:
    """Return a helper asserting Parquet output file(s) match an in-memory ``NestedFrame``."""
    return _assert_parquet_matches_frame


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
