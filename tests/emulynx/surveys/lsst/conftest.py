"""Shared pytest fixtures for LSST survey stage tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.surveys.lsst import BipartiteAssociation, NearestNeighbourAssociation, ObjectUpdate
from emulynx.workspace import VisitContext, Workspace, _safe_concat_frames


def _make_lsst_visit(
    obs_idx: int = 0,
    mjd: float = 60000.0,
    band: str = "r",
    pixel_scale: float = 0.2,
    rotation: float = 0.0,
    psf_sigma: float = 0.3,
    noise_model: Any = None,
) -> VisitContext:
    """Build a standard LSST ``VisitContext`` for stage unit tests."""
    return VisitContext(obs_idx, mjd, band, pixel_scale, rotation, psf_sigma, noise_model)


def _as_float_col(val: Any) -> Any:
    """Pass through pandas Series/ExtensionArray/ndarray or coerce sequence to float64."""
    if isinstance(val, pd.Series | pd.api.extensions.ExtensionArray | np.ndarray):
        return val
    return np.asarray(val, dtype=np.float64)


def _make_lsst_objects(
    oids: list[int],
    ra: list[float],
    dec: list[float],
    *,
    ra_err: Any = None,
    dec_err: Any = None,
    default_err: float | None = None,
    n_det: list[int] | None = None,
    mjd: float = 60000.0,
    first_mjd: list[float] | None = None,
    last_mjd: list[float] | None = None,
    extra: dict[str, Any] | None = None,
    index: list[int] | None = None,
) -> pd.DataFrame:
    """Build a canonical-schema ``objects`` DataFrame for LSST stage tests."""
    n = len(oids)
    idx = pd.RangeIndex(n) if index is None else pd.Index(index)
    data: dict[str, Any] = {
        "scene_id": np.zeros(n, dtype=np.int64),
        "local_object_id": np.asarray(oids, dtype=np.int64),
        "ra": np.asarray(ra, dtype=np.float64),
        "dec": np.asarray(dec, dtype=np.float64),
        "n_detections": np.ones(n, dtype=np.int64) if n_det is None else np.asarray(n_det, dtype=np.int64),
        "first_mjd": (
            np.full(n, mjd, dtype=np.float64)
            if first_mjd is None
            else np.asarray(first_mjd, dtype=np.float64)
        ),
        "last_mjd": (
            np.full(n, mjd, dtype=np.float64) if last_mjd is None else np.asarray(last_mjd, dtype=np.float64)
        ),
    }
    if ra_err is not None:
        data["ra_err"] = _as_float_col(ra_err)
    elif default_err is not None:
        data["ra_err"] = np.full(n, default_err, dtype=np.float64)
    if dec_err is not None:
        data["dec_err"] = _as_float_col(dec_err)
    elif default_err is not None:
        data["dec_err"] = np.full(n, default_err, dtype=np.float64)
    if extra:
        data.update(extra)
    return pd.DataFrame(data, index=idx)


def _make_lsst_detections(
    ra: list[float] | None = None,
    dec: list[float] | None = None,
    *,
    oids: list[Any] | None = None,
    oid_dtype: Any = None,
    obs_idx: int = 0,
    ra_err: Any = None,
    dec_err: Any = None,
    flux: Any = None,
    fluxerr: Any = None,
    snr: list[float] | None = None,
    score: Any = None,
    mjd: list[float] | None = None,
    extra: dict[str, Any] | None = None,
    index: list[int] | None = None,
) -> pd.DataFrame:
    """Build a synthetic visit ``detections`` DataFrame for LSST stage tests."""
    if ra is None:
        if oids is None:
            raise ValueError("Provide either (ra, dec) or oids.")
        n = len(oids)
        ra_arr = np.full(n, 10.0, dtype=np.float64)
        dec_arr = np.zeros(n, dtype=np.float64)
    else:
        n = len(ra)
        ra_arr = np.asarray(ra, dtype=np.float64)
        dec_arr = np.zeros(n, dtype=np.float64) if dec is None else np.asarray(dec, dtype=np.float64)
    idx = pd.RangeIndex(n) if index is None else pd.Index(index)
    data: dict[str, Any] = {
        "scene_id": np.zeros(n, dtype=np.int64),
        "obs_idx": np.full(n, obs_idx, dtype=np.int64),
        "ra": ra_arr,
        "dec": dec_arr,
    }
    if oids is not None:
        data["local_object_id"] = (
            pd.array(oids, dtype=pd.Int64Dtype())
            if oid_dtype is None
            else pd.Series(oids, dtype=oid_dtype, index=idx)
        )
    if ra_err is not None:
        data["ra_err"] = _as_float_col(ra_err)
    if dec_err is not None:
        data["dec_err"] = _as_float_col(dec_err)
    if flux is not None:
        data["flux"] = _as_float_col(flux)
    if fluxerr is not None:
        data["fluxerr"] = _as_float_col(fluxerr)
    if snr is not None:
        data["snr"] = np.asarray(snr, dtype=np.float64)
    if score is not None:
        data["score"] = _as_float_col(score)
    if mjd is not None:
        data["mjd"] = np.asarray(mjd, dtype=np.float64)
    if extra:
        data.update(extra)
    return pd.DataFrame(data, index=idx)


@pytest.fixture
def make_lsst_visit() -> Callable[..., VisitContext]:
    """Return a factory constructing standard LSST ``VisitContext`` instances."""
    return _make_lsst_visit


@pytest.fixture
def make_lsst_objects() -> Callable[..., pd.DataFrame]:
    """Return a factory constructing canonical-schema LSST ``objects`` DataFrames."""
    return _make_lsst_objects


@pytest.fixture
def make_lsst_detections() -> Callable[..., pd.DataFrame]:
    """Return a factory constructing synthetic LSST ``detections`` DataFrames."""
    return _make_lsst_detections


@pytest.fixture
def run_assoc(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    simple_survey_info: SurveyInfo,
) -> Callable[..., tuple[pd.DataFrame | None, pd.DataFrame]]:
    """Return a helper running an LSST association stage in a clean Workspace."""

    def _run(
        stage: NearestNeighbourAssociation | BipartiteAssociation,
        detections: pd.DataFrame | None,
        objects: pd.DataFrame | None,
        *,
        mjd: float = 60001.0,
        obs_idx: int = 1,
    ) -> tuple[pd.DataFrame | None, pd.DataFrame]:
        work = make_workspace(
            survey_info=simple_survey_info, visit=_make_lsst_visit(obs_idx=obs_idx, mjd=mjd), seed=19
        )
        work._products["detections"] = detections
        if objects is not None:
            work._products["objects"] = objects
        run_stage_in_workspace(work, stage, 1)
        return work._get_internal("detections"), work._get_internal("objects")

    return _run


@pytest.fixture
def run_update_sequence(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    simple_survey_info: SurveyInfo,
) -> Callable[..., tuple[pd.DataFrame, Workspace]]:
    """Return a helper archiving ``visit_dets[:-1]`` into SceneHistory and running ``ObjectUpdate``."""

    def _run(
        stage: ObjectUpdate,
        visit_dets: list[tuple[int, float, pd.DataFrame]],
        objects: pd.DataFrame,
    ) -> tuple[pd.DataFrame, Workspace]:
        work = make_workspace(survey_info=simple_survey_info, seed=23)
        history = work._get_internal("history")
        for obs_idx, mjd, df in visit_dets[:-1]:
            history._append_visit(_make_lsst_visit(obs_idx=obs_idx, mjd=mjd), df, None, objects, scene_id=0)
        last_obs, last_mjd, last_df = visit_dets[-1]
        work._set_visit(_make_lsst_visit(obs_idx=last_obs, mjd=last_mjd))
        work._products["objects"] = objects
        work._products["detections"] = last_df
        run_stage_in_workspace(work, stage, 1)
        return work._get_internal("objects"), work

    return _run


@pytest.fixture
def run_update_visits(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    simple_survey_info: SurveyInfo,
) -> Callable[..., tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]]:
    """Run ``ObjectUpdate`` on every visit in sequence, archiving history and capturing snapshots."""

    def _run(
        stage: ObjectUpdate,
        visits: list[tuple[int, float, str, pd.DataFrame | None]],
        initial_objects: pd.DataFrame | None = None,
        *,
        spawn_by_obs: Mapping[int, pd.DataFrame] | None = None,
        assoc: NearestNeighbourAssociation | BipartiteAssociation | None = None,
    ) -> tuple[pd.DataFrame | None, Workspace, list[pd.DataFrame | None]]:
        work = make_workspace(survey_info=simple_survey_info, seed=29)
        history = work._get_internal("history")
        if initial_objects is not None:
            work._products["objects"] = initial_objects.copy(deep=True)
        snapshots: list[pd.DataFrame | None] = []
        for obs_idx, mjd, band, det_df in visits:
            visit = _make_lsst_visit(obs_idx=obs_idx, mjd=mjd, band=band)
            work._clear_visit_products()
            work._set_visit(visit)
            if spawn_by_obs is not None and obs_idx in spawn_by_obs:
                spawned = spawn_by_obs[obs_idx].copy(deep=True)
                cur_objs = work._get_internal("objects")
                work._products["objects"] = (
                    spawned if cur_objs is None else _safe_concat_frames([cur_objs, spawned])
                )
            work._products["detections"] = None if det_df is None else det_df.copy(deep=True)
            if assoc is not None:
                run_stage_in_workspace(work, assoc, 1)
            run_stage_in_workspace(work, stage, 2)
            cur_out = work._get_internal("objects")
            snapshots.append(None if cur_out is None else cur_out.copy(deep=True))
            history._append_visit(visit, work._get_internal("detections"), None, cur_out, scene_id=0)
        return work._get_internal("objects"), work, snapshots

    return _run
