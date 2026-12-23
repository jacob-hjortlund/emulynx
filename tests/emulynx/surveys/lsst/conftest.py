"""Shared pytest fixtures for LSST survey stage tests."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _image_fixtures import make_test_plane
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import ArrayLike, NDArray

from emulynx.hats_io import _canonicalize_validated_arrays, _sky_to_unit_vectors_canon
from emulynx.images.grid import ImagePlane
from emulynx.sampler import _sky_to_tangent_validated, _tangent_to_sky_validated
from emulynx.surveys.lsst import BipartiteAssociation, NearestNeighbourAssociation, ObjectUpdate
from emulynx.surveys.lsst.summaries import BAND_FLUX_METRICS, LSST_BANDS
from emulynx.workspace import VisitContext, Workspace, _safe_concat_frames

LSST_DIA_OBJECT_COLS: tuple[str, ...] = (
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "n_detections",
    "first_mjd",
    "last_mjd",
    *(f"{b}_{m}" for b in LSST_BANDS for m in BAND_FLUX_METRICS),
)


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


def _make_lsst_candidates(
    ra: ArrayLike,
    dec: ArrayLike,
    *,
    obs_idx: int = 0,
    snr_perfect: float = 10.0,
) -> pd.DataFrame:
    """Build a canonical ``candidates`` DataFrame anchoring footprints on ``(ra, dec)``."""
    ra_arr = np.asarray(ra, dtype=np.float64)
    dec_arr = np.asarray(dec, dtype=np.float64)
    n = len(ra_arr)
    z = np.zeros(n, dtype=np.int64)
    return pd.DataFrame(
        {
            "scene_id": z,
            "obs_idx": np.full(n, obs_idx, dtype=np.int64),
            "ra": ra_arr,
            "dec": dec_arr,
            "snr_perfect": np.full(n, snr_perfect, dtype=np.float64),
            "_draw_cell_i": z,
            "_draw_cell_j": z,
            "_draw_slot": np.arange(n, dtype=np.int64),
        }
    )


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


def _make_gaussian_kernel(half_width: int, sigma_px: float) -> NDArray[np.float64]:
    """Return a unit-sum odd circular Gaussian kernel of size ``(2 * half_width + 1)``."""
    u = np.arange(-half_width, half_width + 1, dtype=np.float64)
    g = np.exp(-0.5 * (u / sigma_px) ** 2)
    kernel = np.outer(g, g)
    kernel /= float(np.sum(kernel))
    return np.asarray(kernel, dtype=np.float64)


@pytest.fixture
def make_gaussian_kernel() -> Callable[[int, float], NDArray[np.float64]]:
    """Return a factory constructing odd unit-sum circular Gaussian kernels."""
    return _make_gaussian_kernel


@pytest.fixture
def make_lsst_plane() -> Callable[..., ImagePlane]:
    """Return a factory constructing lightweight ``ImagePlane`` instances for LSST tests."""
    return make_test_plane


@pytest.fixture
def make_lsst_visit() -> Callable[..., VisitContext]:
    """Return a factory constructing standard LSST ``VisitContext`` instances."""
    return _make_lsst_visit


@pytest.fixture
def make_lsst_objects() -> Callable[..., pd.DataFrame]:
    """Return a factory constructing canonical-schema LSST ``objects`` DataFrames."""
    return _make_lsst_objects


@pytest.fixture
def make_lsst_candidates() -> Callable[..., pd.DataFrame]:
    """Return a factory constructing canonical LSST ``candidates`` DataFrames."""
    return _make_lsst_candidates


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


def _oracle_mean_position(
    ra: list[float],
    dec: list[float],
    ra_err: list[float] | None,
    dec_err: list[float] | None,
) -> tuple[float, float, float, float]:
    """Independent reference implementation of LSST MeanDiaPosition for test oracles."""
    ra_c, dec_c = _canonicalize_validated_arrays(
        np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    )
    use_unweighted = ra_err is None or dec_err is None
    if not use_unweighted:
        assert ra_err is not None and dec_err is not None
        rev, dev = np.asarray(ra_err, dtype=np.float64), np.asarray(dec_err, dtype=np.float64)
        good = np.isfinite(rev) & (rev > 0.0) & np.isfinite(dev) & (dev > 0.0)
        n_good = int(np.count_nonzero(good))
        if n_good == 1:
            idx = int(np.flatnonzero(good)[0])
            return float(ra_c[idx]), float(dec_c[idx]), float(rev[idx]), float(dev[idx])
        use_unweighted = n_good == 0
    if use_unweighted:
        s = _sky_to_unit_vectors_canon(ra_c, dec_c).sum(axis=0)
        r0a, d0a = _canonicalize_validated_arrays(
            np.array([math.degrees(math.atan2(s[1], s[0]))]),
            np.array([math.degrees(math.atan2(s[2], math.hypot(s[0], s[1])))]),
        )
        ra0, dec0 = float(r0a[0]), float(d0a[0])
        dx, dy = _sky_to_tangent_validated(ra_c, dec_c, np.full(len(ra_c), ra0), np.full(len(ra_c), dec0))
        return (
            ra0,
            dec0,
            float(np.std(dx, ddof=1)) / math.sqrt(len(ra_c)),
            float(np.std(dy, ddof=1)) / math.sqrt(len(ra_c)),
        )
    ra_v, dec_v, rev_v, dev_v = ra_c[good], dec_c[good], rev[good], dev[good]
    s = _sky_to_unit_vectors_canon(ra_v, dec_v).sum(axis=0)
    r0a, d0a = _canonicalize_validated_arrays(
        np.array([math.degrees(math.atan2(s[1], s[0]))]),
        np.array([math.degrees(math.atan2(s[2], math.hypot(s[0], s[1])))]),
    )
    ra0, dec0 = float(r0a[0]), float(d0a[0])
    dx, dy = _sky_to_tangent_validated(ra_v, dec_v, np.full(n_good, ra0), np.full(n_good, dec0))
    w_ra, w_dec = 1.0 / (rev_v**2), 1.0 / (dev_v**2)
    mu_x = float(np.sum(w_ra * dx) / np.sum(w_ra))
    mu_y = float(np.sum(w_dec * dy) / np.sum(w_dec))
    ro, do = _canonicalize_validated_arrays(
        *_tangent_to_sky_validated(np.array([mu_x]), np.array([mu_y]), np.array([ra0]), np.array([dec0]))
    )
    chi2 = float(np.sum(((dx - mu_x) / rev_v) ** 2 + ((dy - mu_y) / dev_v) ** 2))
    scale = math.sqrt(max(1.0, chi2 / (2 * (n_good - 1))))
    return (
        float(ro[0]),
        float(do[0]),
        scale / math.sqrt(float(np.sum(w_ra))),
        scale / math.sqrt(float(np.sum(w_dec))),
    )


def _assert_final_object_state_matches(
    expanded: NestedFrame,
    top_frame: NestedFrame,
    *,
    cols: tuple[str, ...] = LSST_DIA_OBJECT_COLS,
) -> None:
    """Assert each object's final ``object_state`` row matches top-level ``DIAObject`` columns exactly."""
    assert len(expanded) == len(top_frame)
    for i in range(len(expanded)):
        last_row = expanded["object_state"].iloc[i].iloc[-1]
        for col in cols:
            got, exp = last_row[col], top_frame[col].iloc[i]
            if pd.isna(exp):
                assert pd.isna(got), f"Row {i} col {col!r}: expected NA, got {got!r}"
            else:
                assert not pd.isna(got), f"Row {i} col {col!r}: expected {exp!r}, got NA"
                assert got == exp


@pytest.fixture
def oracle_mean_position() -> Callable[..., tuple[float, float, float, float]]:
    """Return the independent reference MeanDiaPosition oracle for LSST tests."""
    return _oracle_mean_position


@pytest.fixture
def assert_final_object_state_matches() -> Callable[..., None]:
    """Return a helper verifying final ``object_state`` snapshots match top-level ``DIAObject`` columns."""
    return _assert_final_object_state_matches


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
            run_stage_in_workspace(work, stage, 1)
            cur_out = work._get_internal("objects")
            snapshots.append(None if cur_out is None else cur_out.copy(deep=True))
            history._append_visit(visit, work._get_internal("detections"), None, cur_out, scene_id=0)
        return work._get_internal("objects"), work, snapshots

    return _run


@pytest.fixture
def make_lsst_survey(make_passbands: Any) -> Callable[..., SurveyInfo]:
    """Return a builder for lightweight ``SurveyInfo`` instances with pixel-variance metadata."""

    def _build(
        *,
        filters: Sequence[str] = ("r", "r"),
        times: Sequence[float] | None = None,
        seeing: ArrayLike | None = None,
        psf_footprint: ArrayLike | None = None,
        airmass: ArrayLike | None = None,
        ext_coeff: Any = None,
        eff_time_zp_scale: ArrayLike | None = None,
        pixel_scale: float = 0.2,
        survey_values: Mapping[str, Any] | None = None,
        extra_cols: Mapping[str, ArrayLike] | None = None,
    ) -> SurveyInfo:
        n = len(filters)
        data: dict[str, Any] = {
            "ra": np.full(n, 180.0, dtype=np.float64),
            "dec": np.full(n, 0.0, dtype=np.float64),
            "time": np.arange(n, dtype=np.float64) + 60000.0 if times is None else np.asarray(times, float),
            "filter": list(filters),
            "rotation": np.zeros(n, dtype=np.float64),
        }
        opt = {"seeing": seeing, "psf_footprint": psf_footprint, "airmass": airmass, "ext_coeff": ext_coeff}
        opt["effTimeZeroPointScale"] = eff_time_zp_scale
        data |= {k: np.asarray(v, dtype=np.float64) for k, v in opt.items() if v is not None}
        if extra_cols is not None:
            data |= {k: np.asarray(v, dtype=np.float64) for k, v in extra_cols.items()}
        sv: dict[str, Any] = {"pixel_scale": pixel_scale, "zp": 1.0, "sky_bg_e": 100.0}
        sv |= {"read_noise": 5.0, "dark_current": 0.0, "exptime": 30.0, "nexposure": 2}
        if survey_values is not None:
            sv.update(survey_values)
        obs = ObsTable(pd.DataFrame(data), radius=1.75, survey_name="lsst", **sv)
        bands = tuple(dict.fromkeys(filters)) or ("r",)
        pb = make_passbands(bands, survey="lsst")
        return SurveyInfo(obs, passbands=pb, noise_model=None, survey_name="lsst", validate=False)

    return _build
