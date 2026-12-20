"""Unit, statistical oracle, and end-to-end integration tests for tabular.GaussianForced."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel, FluxNoiseModel
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray

from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler, compute_psf_sigma
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import ForcedSelectionStage, SceneStage, Stage
from emulynx.surveys.lsst import BipartiteAssociation, ForcedSelection, ObjectUpdate
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianForced, GaussianMeasurement
from emulynx.workspace import (
    STANDARD_CORE_COLUMNS,
    VisitContext,
    Workspace,
    empty_forced_targets_frame,
)

_EXPECTED_FORCED_COLS = list(STANDARD_CORE_COLUMNS["forced"])


class _FluxDependentNoiseModel(FluxNoiseModel):
    """Deterministic monotonic toy noise model ``sigma_F(F) = sqrt(bg_var + max(F, 0))``."""

    def __init__(self, bg_var: float = 100.0) -> None:
        self._bg_var = bg_var

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return ``sqrt(bg_var + max(F, 0))``."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.asarray(np.sqrt(self._bg_var + np.maximum(0.0, arr)), dtype=np.float64)


class _NonDeterministicNoiseModel(FluxNoiseModel):
    """Non-deterministic noise model rejected by tabular ``check_compatibility``."""

    def __init__(self) -> None:
        self._calls = 0

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return a different positive value on every invocation."""
        _ = kwargs
        self._calls += 1
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.full(arr.shape, float(self._calls), dtype=np.float64)


class _StaticTargetsStage(ForcedSelectionStage):
    """Test helper emitting a fixed ``forced_targets`` table for the active visit."""

    reads: tuple[str, ...] = ()

    def __init__(
        self,
        oids: NDArray[np.int64],
        ra: NDArray[np.float64],
        dec: NDArray[np.float64],
    ) -> None:
        self._oids = oids
        self._ra = ra
        self._dec = dec

    def run(self, work: Workspace) -> None:
        """Write fixed targets for the active visit."""
        assert work.visit is not None
        n = self._oids.size
        work["forced_targets"] = pd.DataFrame(
            {
                "scene_id": np.full(n, work.scene.scene_id, dtype=np.int64),
                "obs_idx": np.full(n, work.visit.obs_idx, dtype=np.int64),
                "local_object_id": self._oids.copy(),
                "obj_ra": self._ra.copy(),
                "obj_dec": self._dec.copy(),
            }
        )


def _assert_forced_schema(df: pd.DataFrame) -> None:
    """Assert canonical forced column names, order, dtypes, and RangeIndex."""
    assert list(df.columns) == _EXPECTED_FORCED_COLS
    assert df["scene_id"].dtype == np.dtype(np.int64)
    assert df["obs_idx"].dtype == np.dtype(np.int64)
    assert df["local_object_id"].dtype == np.dtype(np.int64)
    assert df["obj_ra"].dtype == np.dtype(np.float64)
    assert df["obj_dec"].dtype == np.dtype(np.float64)
    assert df["forced_flux"].dtype == np.dtype(np.float64)
    assert df["forced_fluxerr"].dtype == np.dtype(np.float64)
    assert isinstance(df.index, pd.RangeIndex)
    assert df.index.start == 0 and df.index.step == 1


def test_gaussian_forced_compatibility_and_empty_targets(
    simple_survey_info: SurveyInfo,
    no_noise_survey_info: SurveyInfo,
    make_tabular_survey: Callable[..., SurveyInfo],
    make_tabular_components: Callable[..., Any],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """GaussianForced enforces tabular compatibility, handles empty/invalid targets, and pickles."""
    stage = GaussianForced()
    assert stage.reads == ("components", "forced_targets")
    assert stage.writes == ("forced",)
    assert stage.reads_columns == {"forced_targets": ("local_object_id", "obj_ra", "obj_dec")}
    assert isinstance(pickle.loads(pickle.dumps(stage)), GaussianForced)

    stage.check_compatibility(simple_survey_info)
    with pytest.raises(CompatibilityError, match="noise_model"):
        stage.check_compatibility(no_noise_survey_info)

    nondet_info = make_tabular_survey(noise_model=_NonDeterministicNoiseModel())
    with pytest.raises(CompatibilityError, match="deterministic"):
        stage.check_compatibility(nondet_info)

    # Missing visit raises CompatibilityError.
    work_no_visit = make_workspace(survey_info=simple_survey_info, visit=None)
    work_no_visit._products["forced_targets"] = empty_forced_targets_frame()
    with pytest.raises(CompatibilityError, match="visit"):
        run_stage_in_workspace(work_no_visit, stage, 1)

    sigma_f = lambda flux: np.full(np.asarray(flux).shape, 10.0, dtype=np.float64)  # noqa: E731
    visit = VisitContext(0, 60000.0, "r", 0.2, 0.0, 0.34, sigma_f)

    # Empty or None forced_targets returns canonical empty_forced_frame().
    for empty_ft in (None, empty_forced_targets_frame()):
        w = make_workspace(survey_info=simple_survey_info, visit=visit)
        w._products["forced_targets"] = empty_ft
        run_stage_in_workspace(w, stage, 1)
        forced_df = w._get_internal("forced")
        assert len(forced_df) == 0
        _assert_forced_schema(forced_df)

    # Non-DataFrame forced_targets raises TypeError.
    w_bad_type = make_workspace(survey_info=simple_survey_info, visit=visit)
    w_bad_type._products["forced_targets"] = []
    with pytest.raises(TypeError, match="DataFrame"):
        run_stage_in_workspace(w_bad_type, stage, 1)

    # Missing required column raises ValueError.
    w_missing = make_workspace(survey_info=simple_survey_info, visit=visit)
    w_missing._products["forced_targets"] = pd.DataFrame({"local_object_id": [0], "obj_ra": [180.0]})
    with pytest.raises(ValueError, match="obj_dec"):
        run_stage_in_workspace(w_missing, stage, 1)

    # Null/boolean IDs and invalid coordinates raise ValueError.
    w_bad_oid = make_workspace(survey_info=simple_survey_info, visit=visit)
    w_bad_oid._products["forced_targets"] = pd.DataFrame(
        {"local_object_id": pd.array([pd.NA], dtype=pd.Int64Dtype()), "obj_ra": [180.0], "obj_dec": [0.0]}
    )
    with pytest.raises(ValueError, match="local_object_id"):
        run_stage_in_workspace(w_bad_oid, stage, 1)

    w_bad_coord = make_workspace(survey_info=simple_survey_info, visit=visit)
    w_bad_coord._products["forced_targets"] = pd.DataFrame(
        {"local_object_id": [0], "obj_ra": [180.0], "obj_dec": [95.0]}
    )
    with pytest.raises(ValueError, match="dec"):
        run_stage_in_workspace(w_bad_coord, stage, 1)

    # Coordinates are canonicalized and output uses 0-based RangeIndex even with custom target index.
    info_zero = make_tabular_survey(ra_pointing=0.0, dec_pointing=0.0, noise_level=10.0)
    w_canon = make_workspace(
        survey_info=info_zero,
        components=make_tabular_components(info_zero, [(0.0, 0.0, 100.0)]),
        visit=visit,
    )
    w_canon._products["forced_targets"] = pd.DataFrame(
        {
            "scene_id": np.array([0], dtype=np.int64),
            "obs_idx": np.array([0], dtype=np.int64),
            "local_object_id": np.array([7], dtype=np.int64),
            "obj_ra": np.array([360.0], dtype=np.float64),
            "obj_dec": np.array([-0.0], dtype=np.float64),
        },
        index=[42],
    )
    run_stage_in_workspace(w_canon, stage, 1)
    f_canon = w_canon._get_internal("forced")
    _assert_forced_schema(f_canon)
    assert f_canon["local_object_id"].tolist() == [7]
    assert f_canon["obj_ra"].tolist() == [0.0]
    assert f_canon["obj_dec"].tolist() == [0.0]
    assert math.copysign(1.0, float(f_canon["obj_dec"].iloc[0])) > 0
    # Mutating forced output must not mutate input forced_targets (CoW=0 and CoW=1 safe).
    f_canon.loc[0, "local_object_id"] = 999
    assert int(w_canon._get_internal("forced_targets")["local_object_id"].iloc[0]) == 7


def test_gaussian_forced_unit_variance_and_spatial_correlation_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
    make_isolated_tangent_grid: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Batched 900-trial scene satisfies unit-variance pulls and exp(-d^2 / 4*sigma^2) correlation."""
    n_trials = 900
    seeing = 0.8
    flux_true = 250.0
    bg_var = 100.0

    info = make_tabular_survey(
        seeing=seeing,
        pixel_scale=0.2,
        noise_model=_FluxDependentNoiseModel(bg_var=bg_var),
    )
    sigma = float(compute_psf_sigma(info.obstable, np.array([0], dtype=np.int64))[0])
    sampler = KeyedSampler(seed=202607, survey_name=info.survey_name, obstable=info.obstable)

    # Space trials by 20*sigma so cells have zero cross-talk (exp(-100) ~ 0) and disjoint 5*sigma tapers.
    xs, ys = make_isolated_tangent_grid(n_trials, 20.0 * sigma, n_side=30)
    comp_ra, comp_dec = sampler.tangent_to_sky(xs, ys, 0)
    comp_specs = [(float(comp_ra[i]), float(comp_dec[i]), flux_true) for i in range(n_trials)]

    offsets_nsigma = (0.0, 0.5, 1.0, 2.0)
    all_x = np.concatenate([xs + d_ns * sigma for d_ns in offsets_nsigma])
    all_y = np.tile(ys, len(offsets_nsigma))
    all_ra, all_dec = sampler.tangent_to_sky(all_x, all_y, 0)
    all_oids = np.arange(all_x.size, dtype=np.int64)

    forced_df = run_tabular_stages(
        info,
        comp_specs,
        [_StaticTargetsStage(all_oids, all_ra, all_dec), GaussianForced()],
        capture_product="forced",
        seed=202607,
    )
    _assert_forced_schema(forced_df)
    assert len(forced_df) == len(offsets_nsigma) * n_trials

    flux_vals = forced_df["forced_flux"].to_numpy(dtype=np.float64).reshape(len(offsets_nsigma), n_trials)
    err_vals = forced_df["forced_fluxerr"].to_numpy(dtype=np.float64).reshape(len(offsets_nsigma), n_trials)

    comp_tx, comp_ty = sampler.sky_to_tangent(comp_ra, comp_dec, 0)
    tgt_tx, tgt_ty = sampler.sky_to_tangent(all_ra, all_dec, 0)
    z_rows: list[NDArray[np.float64]] = []
    for k, d_ns in enumerate(offsets_nsigma):
        expected_f0 = flux_true * math.exp(-0.25 * d_ns * d_ns)
        expected_err = math.sqrt(bg_var + expected_f0)
        # Analytic formula matches within float64 sky-degree quantization (~1e-10 arcsec at RA=180).
        assert np.allclose(err_vals[k], expected_err, rtol=1e-8, atol=1e-8)
        sl = slice(k * n_trials, (k + 1) * n_trials)
        d2_rt = (tgt_tx[sl] - comp_tx) ** 2 + (tgt_ty[sl] - comp_ty) ** 2
        f0_rt = flux_true * np.exp(-d2_rt / (4.0 * sigma * sigma))
        assert np.allclose(err_vals[k], np.sqrt(bg_var + f0_rt), rtol=1e-13, atol=1e-13)
        z = (flux_vals[k] - expected_f0) / err_vals[k]
        assert abs(float(np.mean(z))) < 0.12
        assert 0.88 <= float(np.var(z, ddof=1)) <= 1.12
        z_rows.append(z)

    # Spatial correlation between offset 0 and d in {0.5*sigma, 1.0*sigma, 2.0*sigma}.
    z0 = z_rows[0]
    for k, d_ns in enumerate(offsets_nsigma[1:], start=1):
        expected_corr = math.exp(-0.25 * d_ns * d_ns)
        emp_corr = float(np.corrcoef(z0, z_rows[k])[0, 1])
        assert abs(emp_corr - expected_corr) < 0.06, (
            f"d={d_ns}*sigma: empirical corr={emp_corr:.4f}, expected {expected_corr:.4f}"
        )


def test_gaussian_forced_shared_noise_with_measurement_and_blending(
    make_tabular_survey: Callable[..., SurveyInfo],
    make_tabular_components: Callable[..., Any],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """GaussianForced shares exact noise field with GaussianMeasurement and blends before adding noise."""
    seeing = 0.8
    bg_var = 100.0
    info = make_tabular_survey(
        seeing=seeing,
        pixel_scale=0.2,
        noise_model=_FluxDependentNoiseModel(bg_var=bg_var),
    )
    sigma = float(compute_psf_sigma(info.obstable, np.array([0], dtype=np.int64))[0])
    sampler = KeyedSampler(seed=303, survey_name=info.survey_name, obstable=info.obstable)

    # (a) Exact shared noise realization with GaussianMeasurement at identical sky coordinates (+ kappa_b).
    ra_s, dec_s = sampler.tangent_to_sky(np.array([-5.0, 5.0]), np.array([0.0, 2.0]), 0)
    specs = [(float(ra_s[0]), float(dec_s[0]), 400.0), (float(ra_s[1]), float(dec_s[1]), 600.0)]
    captured: dict[str, pd.DataFrame] = {}

    class _CopyDetToTargets(ForcedSelectionStage):
        reads: tuple[str, ...] = ("detections",)

        def run(self, work: Workspace) -> None:
            det = work["detections"]
            assert work.visit is not None
            n = len(det)
            work["forced_targets"] = pd.DataFrame(
                {
                    "scene_id": np.full(n, work.scene.scene_id, dtype=np.int64),
                    "obs_idx": np.full(n, work.visit.obs_idx, dtype=np.int64),
                    "local_object_id": np.arange(n, dtype=np.int64),
                    "obj_ra": det["ra"].to_numpy(dtype=np.float64),
                    "obj_dec": det["dec"].to_numpy(dtype=np.float64),
                }
            )

    class _CaptureBoth(Stage):
        scope = "visit"
        reads = ("detections", "forced")
        writes = ()

        def run(self, work: Workspace) -> None:
            captured["detections"] = work["detections"]
            captured["forced"] = work["forced"]

    kappa_b = 1.4
    emu = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(deblend=True),
            GaussianMeasurement(),
            _CopyDetToTargets(),
            GaussianForced(),
            _CaptureBoth(),
        ],
        stamp_size=51,
        diff_noise_factor={"r": kappa_b},
    )
    emu.check_compatibility(info)
    ct = make_tabular_components(info, specs)
    emu.run_scene(ct, scene_id=0, region=(0, 0), survey_info=info, sampler=sampler)

    det = captured["detections"]
    frc = captured["forced"]
    assert len(det) == 2 and len(frc) == 2
    assert np.allclose(frc["forced_fluxerr"].to_numpy(), det["fluxerr"].to_numpy(), rtol=1e-12, atol=1e-12)
    assert np.allclose(frc["forced_flux"].to_numpy(), det["flux"].to_numpy(), rtol=1e-12, atol=1e-12)

    # Check normalized residual (F - F_0) / fluxerr agrees within atol=1e-12.
    cx, cy = sampler.sky_to_tangent(det["ra"].to_numpy(), det["dec"].to_numpy(), 0)
    n_expected = sampler.noise_field_tangent(cx, cy, 0)
    comp_x, comp_y = sampler.sky_to_tangent(ra_s, dec_s, 0)
    comp_f = np.array([400.0, 600.0], dtype=np.float64)
    f0_expected = np.array(
        [
            float(
                np.sum(comp_f * np.exp(-((cx[i] - comp_x) ** 2 + (cy[i] - comp_y) ** 2) / (4.0 * sigma**2)))
            )
            for i in range(2)
        ],
        dtype=np.float64,
    )
    res_det = (det["flux"].to_numpy() - f0_expected) / det["fluxerr"].to_numpy()
    res_frc = (frc["forced_flux"].to_numpy() - f0_expected) / frc["forced_fluxerr"].to_numpy()
    assert np.allclose(res_det, n_expected, rtol=0.0, atol=1e-12)
    assert np.allclose(res_frc, res_det, rtol=0.0, atol=1e-12)

    # (b) Blended multi-component flux sum F_0 = sum_k F_k exp(-d_k^2 / 4*sigma^2) before sigma_F and noise.
    u_x = np.array([-0.4 * sigma, 0.8 * sigma], dtype=np.float64)
    u_y = np.array([0.0, 0.0], dtype=np.float64)
    u_f = np.array([300.0, 500.0], dtype=np.float64)
    ra_b, dec_b = sampler.tangent_to_sky(u_x, u_y, 0)
    p_ra, p_dec = sampler.tangent_to_sky(np.array([0.0]), np.array([0.0]), 0)

    blend_specs_ab = [
        (float(ra_b[0]), float(dec_b[0]), float(u_f[0])),
        (float(ra_b[1]), float(dec_b[1]), float(u_f[1])),
    ]
    blend_specs_ba = [blend_specs_ab[1], blend_specs_ab[0]]
    target_stage = _StaticTargetsStage(np.array([0], dtype=np.int64), p_ra, p_dec)

    f_ab = run_tabular_stages(
        info, blend_specs_ab, [target_stage, GaussianForced()], capture_product="forced", seed=303
    )
    f_ba = run_tabular_stages(
        info, blend_specs_ba, [target_stage, GaussianForced()], capture_product="forced", seed=303
    )
    # Row-order permutation invariance (exact bit-identity).
    pd.testing.assert_frame_equal(f_ab, f_ba, check_exact=True)

    f0_analytic = float(u_f[0] * math.exp(-(0.4**2) / 4.0) + u_f[1] * math.exp(-(0.8**2) / 4.0))
    err_analytic = math.sqrt(bg_var + f0_analytic)
    assert math.isclose(float(f_ab["forced_fluxerr"].iloc[0]), err_analytic, rel_tol=1e-8, abs_tol=1e-8)

    bx_rt, by_rt = sampler.sky_to_tangent(ra_b, dec_b, 0)
    px0, py0 = sampler.sky_to_tangent(p_ra, p_dec, 0)
    f0_blend = float(
        np.sum(u_f * np.exp(-((px0[0] - bx_rt) ** 2 + (py0[0] - by_rt) ** 2) / (4.0 * sigma**2)))
    )
    err_blend = math.sqrt(bg_var + f0_blend)
    n0 = float(sampler.noise_field_tangent(px0, py0, 0)[0])
    assert math.isclose(float(f_ab["forced_fluxerr"].iloc[0]), err_blend, rel_tol=1e-13, abs_tol=1e-13)
    assert math.isclose(
        float(f_ab["forced_flux"].iloc[0]), f0_blend + err_blend * n0, rel_tol=1e-13, abs_tol=1e-13
    )


def test_gaussian_forced_zero_flux_visit_sky_noise_and_schema_merge(
    make_tabular_survey: Callable[..., SurveyInfo],
    make_tabular_components: Callable[..., Any],
    make_survey_info: Callable[..., SurveyInfo],
    make_isolated_tangent_grid: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    assert_catalog_blinded: Callable[[NestedFrame], None],
) -> None:
    """Zero-flux visits yield pure sky-noise forced photometry and visit-2 merges onto one lightcurve row."""
    seeing = 0.8
    sigma_0 = 12.5

    # (a) Zero-flux visit (flux_perfect == 0.0): 0 candidates/detections, exact sky-background forced noise.
    info_zero = make_tabular_survey(
        seeing=seeing,
        pixel_scale=0.2,
        noise_model=ConstantFluxNoiseModel(sigma_0),
    )
    sigma = float(compute_psf_sigma(info_zero.obstable, np.array([0], dtype=np.int64))[0])
    sampler_z = KeyedSampler(seed=404, survey_name=info_zero.survey_name, obstable=info_zero.obstable)
    n_pts = 400
    xs, ys = make_isolated_tangent_grid(n_pts, 20.0 * sigma, n_side=20)
    ra_z, dec_z = sampler_z.tangent_to_sky(xs, ys, 0)
    zero_specs = [(float(ra_z[0]), float(dec_z[0]), 0.0)]

    captured_z: dict[str, pd.DataFrame] = {}

    class _CaptureZero(Stage):
        scope = "visit"
        reads = ("candidates", "detections", "forced")
        writes = ()

        def run(self, work: Workspace) -> None:
            captured_z["candidates"] = work["candidates"]
            captured_z["detections"] = work["detections"]
            captured_z["forced"] = work["forced"]

    ct_z = make_tabular_components(info_zero, zero_specs)
    emu_z = PipelineEmulator(
        [
            SceneStage(),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            _StaticTargetsStage(np.arange(n_pts, dtype=np.int64), ra_z, dec_z),
            GaussianForced(),
            _CaptureZero(),
        ],
        stamp_size=51,
    )
    emu_z.check_compatibility(info_zero)
    emu_z.run_scene(ct_z, scene_id=0, region=(0, 0), survey_info=info_zero, sampler=sampler_z)

    assert len(captured_z["candidates"]) == 0
    assert len(captured_z["detections"]) == 0
    fz = captured_z["forced"]
    _assert_forced_schema(fz)
    assert len(fz) == n_pts
    assert np.allclose(fz["forced_fluxerr"].to_numpy(), sigma_0, rtol=1e-14, atol=1e-14)
    z_sky = fz["forced_flux"].to_numpy() / fz["forced_fluxerr"].to_numpy()
    assert abs(float(np.mean(z_sky))) < 0.15
    assert 0.85 <= float(np.var(z_sky, ddof=1)) <= 1.15
    px_z, py_z = sampler_z.sky_to_tangent(ra_z, dec_z, 0)
    assert np.allclose(z_sky, sampler_z.noise_field_tangent(px_z, py_z, 0), rtol=0.0, atol=1e-12)

    # (b) End-to-end emulate_products with ForcedSelection + GaussianForced across 4 visits:
    # Visit 0 (MJD 60000, bright): detected=True, forced=NaN
    # Visit 1 (MJD 60010, bright): detected=True AND forced finite on ONE merged lightcurve row
    # Visit 2 (MJD 60020, flux=0): detected=False, forced finite with sky sigma_0
    # Visit 3 (MJD 60370, flux=0, >360d past visit 0): neither detected nor forced (no row)
    mjds = [60000.0, 60010.0, 60020.0, 60370.0]
    info_4 = make_survey_info(
        "tab_test",
        times=mjds,
        pixel_scale=0.2,
        filters=["r"] * 4,
        seeing=seeing,
        noise_err=sigma_0,
    )

    nf_4 = make_nested_frame(
        [
            comp_row(
                row_id=0,
                ra=180.0,
                dec=0.0,
                lc=[
                    obs_dict(obs_idx=0, mjd=mjds[0], flux=500.0, band="r"),
                    obs_dict(obs_idx=1, mjd=mjds[1], flux=450.0, band="r"),
                    obs_dict(obs_idx=2, mjd=mjds[2], flux=0.0, band="r"),
                    obs_dict(obs_idx=3, mjd=mjds[3], flux=0.0, band="r"),
                ],
            )
        ]
    )
    emu_e2e = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            BipartiteAssociation(),
            ObjectUpdate(history_window=360.0),
            ForcedSelection(history_threshold=2, min_score=0.5, history_window=360.0),
            GaussianForced(),
        ],
        stamp_size=51,
    )
    out_map = emulate_products({"SN": nf_4}, [info_4], emulators={"tab_test": emu_e2e}, rng=99)
    out = out_map["tab_test"]
    assert_catalog_blinded(out)
    assert len(out) == 1
    assert int(out["n_detections"].iloc[0]) == 2

    lc = out["lightcurve"].iloc[0]
    assert lc["obs_idx"].tolist() == [0, 1, 2]
    assert lc["detected"].tolist() == [True, True, False]

    # Visit 0: detection only (no forced photometry).
    assert np.isfinite(float(lc["flux"].iloc[0]))
    assert pd.isna(lc["forced_flux"].iloc[0])
    assert pd.isna(lc["forced_fluxerr"].iloc[0])

    # Visit 1: simultaneous detection + forced photometry merged onto one row.
    assert np.isfinite(float(lc["flux"].iloc[1]))
    assert np.isfinite(float(lc["forced_flux"].iloc[1]))
    assert math.isclose(float(lc["forced_fluxerr"].iloc[1]), sigma_0, rel_tol=1e-12)

    # Visit 2: zero-flux forced-only row.
    assert pd.isna(lc["flux"].iloc[2])
    assert np.isfinite(float(lc["forced_flux"].iloc[2]))
    assert math.isclose(float(lc["forced_fluxerr"].iloc[2]), sigma_0, rel_tol=1e-12)
