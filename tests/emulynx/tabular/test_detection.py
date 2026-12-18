"""Unit and oracle tests for GaussianDetection, Newton peak climb, and footprint merging."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike, NDArray

from emulynx.exceptions import CompatibilityError
from emulynx.sampler import FWHM_TO_SIGMA, KeyedSampler, compute_psf_sigma
from emulynx.stages import CandidatesStage
from emulynx.tabular import GaussianCandidates, GaussianDetection, merge_gaussian_footprints
from emulynx.tabular import detection as det_mod
from emulynx.tabular.detection import (
    _climb_noisy_peak,
    _cluster_boxes_fixed_point,
    _merge_converged_peaks,
    _merge_gaussian_footprints_impl,
    _sweep_overlap_clusters,
)
from emulynx.workspace import Workspace


def _const_sigma_f(val: float) -> Callable[[ArrayLike], NDArray[np.float64]]:
    """Build a constant 1D-array sigma_f callable for helper tests."""

    def _fn(flux: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(flux, dtype=np.float64)
        return np.full(arr.shape, val, dtype=np.float64)

    return _fn


def test_detection_constructor_and_compatibility(
    simple_survey_info: SurveyInfo,
    no_noise_survey_info: SurveyInfo,
) -> None:
    """GaussianDetection validates constructor parameters, compatibility, and stdlib pickling."""
    det = GaussianDetection(threshold=5.5, footprint_grow_nsigma=0.0, max_centroid_shift=0.0, deblend=True)
    restored = pickle.loads(pickle.dumps(det))
    assert restored.threshold == 5.5
    assert restored.footprint_grow_nsigma == 0.0
    assert restored.max_centroid_shift == 0.0
    assert restored.deblend is True

    det.check_compatibility(simple_survey_info)
    with pytest.raises(CompatibilityError, match="noise_model"):
        det.check_compatibility(no_noise_survey_info)

    for bad_t in (True, 0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="threshold"):
            GaussianDetection(threshold=bad_t)  # type: ignore[arg-type]
    for bad_g in (True, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="footprint_grow_nsigma"):
            GaussianDetection(footprint_grow_nsigma=bad_g)  # type: ignore[arg-type]
    for bad_s in (True, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_centroid_shift"):
            GaussianDetection(max_centroid_shift=bad_s)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="deblend"):
        GaussianDetection(deblend=1)  # type: ignore[arg-type]


def test_detection_zero_flux_coincident_and_separated(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Zero-flux visits yield empty tabular frames; coincident pairs sum; separated pairs split."""
    info = make_tabular_survey(seeing=0.8, noise_level=10.0)
    sampler = KeyedSampler(seed=11, survey_name=info.survey_name, obstable=info.obstable)
    default_stages = [GaussianCandidates(), GaussianDetection()]

    # Zero-flux visit -> 0 detections with canonical tabular draw-key columns present.
    det_zero = run_tabular_stages(info, [(180.0, 0.0, 0.0)], default_stages)
    assert len(det_zero) == 0
    for col in ("_draw_cell_i", "_draw_cell_j", "_draw_slot"):
        assert col in det_zero.columns
        assert det_zero[col].dtype == np.dtype(np.int64)

    # Two coincident components (flux 60 + 60 = 120, sigma_F = 10 -> S/N ~ 12) yield 1 detection.
    det_coinc = run_tabular_stages(info, [(180.0, 0.0, 60.0), (180.0, 0.0, 60.0)], default_stages, seed=11)
    det_single = run_tabular_stages(info, [(180.0, 0.0, 120.0)], default_stages, seed=11)
    assert len(det_coinc) == 1
    assert np.array_equal(det_coinc["ra"].to_numpy(), det_single["ra"].to_numpy())
    assert np.array_equal(det_coinc["dec"].to_numpy(), det_single["dec"].to_numpy())
    assert np.array_equal(det_coinc["snr"].to_numpy(), det_single["snr"].to_numpy())

    # Two well-separated components (8 arcsec apart >> footprint) yield 2 independent detections.
    ra_pair, dec_pair = sampler.tangent_to_sky(np.array([-4.0, 4.0]), np.array([0.0, 0.0]), 0)
    det_sep = run_tabular_stages(
        info,
        [(float(ra_pair[0]), float(dec_pair[0]), 200.0), (float(ra_pair[1]), float(dec_pair[1]), 200.0)],
        default_stages,
        seed=11,
    )
    assert len(det_sep) == 2

    # Non-contiguous index on custom candidates DataFrame works cleanly.
    class _OffsetIndexCandidates(CandidatesStage):
        def run(self, work: Workspace) -> None:
            work["candidates"] = pd.DataFrame(
                {
                    "scene_id": np.array([0, 0], dtype=np.int64),
                    "obs_idx": np.array([0, 0], dtype=np.int64),
                    "ra": np.array([float(ra_pair[0]), float(ra_pair[1])], dtype=np.float64),
                    "dec": np.array([float(dec_pair[0]), float(dec_pair[1])], dtype=np.float64),
                    "snr_perfect": np.array([20.0, 20.0], dtype=np.float64),
                    "_draw_cell_i": np.array([-10, 10], dtype=np.int64),
                    "_draw_cell_j": np.array([0, 0], dtype=np.int64),
                    "_draw_slot": np.array([0, 0], dtype=np.int64),
                },
                index=[5, 12],
            )

    det_idx = run_tabular_stages(
        info,
        [(float(ra_pair[0]), float(dec_pair[0]), 200.0), (float(ra_pair[1]), float(dec_pair[1]), 200.0)],
        [_OffsetIndexCandidates(), GaussianDetection()],
        seed=11,
    )
    assert len(det_idx) == 2
    assert list(det_idx.index) == [0, 1]


def test_detection_threshold_efficiency_58_percent_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
) -> None:
    """Isolated component at true S/N = threshold = 5.0 is detected ~58% of the time."""
    n_trials = 2000
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_level=10.0)
    sampler = KeyedSampler(seed=202604, survey_name=info.survey_name, obstable=info.obstable)

    # Space realizations by 20*sigma on the tangent plane so noise realizations are independent.
    step = 20.0 * sigma
    n_side = 45
    gx = (np.arange(n_side, dtype=np.float64) - 22.0) * step
    gy = (np.arange(n_side, dtype=np.float64) - 22.0) * step
    xx, yy = np.meshgrid(gx, gy)
    xs = xx.ravel()[:n_trials]
    ys = yy.ravel()[:n_trials]

    flux_true = 50.0  # true S/N = 50 / 10 = 5.0 == threshold
    sigma_hat = 10.0
    detected = 0
    for i in range(n_trials):
        x0 = float(xs[i])
        y0 = float(ys[i])
        cx, cy, _ = _climb_noisy_peak(
            x0,
            y0,
            f0_start=flux_true,
            sigma_hat=sigma_hat,
            comp_x=np.array([x0], dtype=np.float64),
            comp_y=np.array([y0], dtype=np.float64),
            comp_flux=np.array([flux_true], dtype=np.float64),
            sigma=sigma,
            pixel_scale=0.2,
            max_centroid_shift=5.0,
            sampler=sampler,
            obs_idx=0,
        )
        r2 = (cx - x0) ** 2 + (cy - y0) ** 2
        f0_c = flux_true * math.exp(-r2 / (4.0 * sigma * sigma))
        n_c = float(sampler.noise_field_tangent(cx, cy, 0))
        if f0_c / sigma_hat + n_c >= 5.0:
            detected += 1

    eff = detected / n_trials
    assert 0.54 <= eff <= 0.62, f"Expected ~58% detection efficiency at S/N=5, got {eff:.4f}"


def test_detection_cramer_rao_position_scatter_oracle(
    make_tabular_survey: Callable[..., SurveyInfo],
) -> None:
    """High-S/N isolated component scatters by sqrt(2)*sigma/snr per axis and is flux-scale invariant."""
    n_trials = 3000
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_level=10.0)
    sampler = KeyedSampler(seed=202605, survey_name=info.survey_name, obstable=info.obstable)

    step = 20.0 * sigma
    n_side = 55
    gx = (np.arange(n_side, dtype=np.float64) - 27.0) * step
    gy = (np.arange(n_side, dtype=np.float64) - 27.0) * step
    xx, yy = np.meshgrid(gx, gy)
    xs = xx.ravel()[:n_trials]
    ys = yy.ravel()[:n_trials]

    snr_true = 20.0
    sigma_hat = 10.0
    flux_true = snr_true * sigma_hat
    dx_vals = np.empty(n_trials, dtype=np.float64)
    dy_vals = np.empty(n_trials, dtype=np.float64)
    for i in range(n_trials):
        x0 = float(xs[i])
        y0 = float(ys[i])
        cx, cy, conv = _climb_noisy_peak(
            x0,
            y0,
            f0_start=flux_true,
            sigma_hat=sigma_hat,
            comp_x=np.array([x0], dtype=np.float64),
            comp_y=np.array([y0], dtype=np.float64),
            comp_flux=np.array([flux_true], dtype=np.float64),
            sigma=sigma,
            pixel_scale=0.2,
            max_centroid_shift=5.0,
            sampler=sampler,
            obs_idx=0,
        )
        assert conv
        dx_vals[i] = cx - x0
        dy_vals[i] = cy - y0

    expected_std = math.sqrt(2.0) * sigma / snr_true
    assert abs(float(np.std(dx_vals, ddof=1)) / expected_std - 1.0) < 0.05
    assert abs(float(np.std(dy_vals, ddof=1)) / expected_std - 1.0) < 0.05

    # Simultaneous 1e6x flux and noise scaling yields identical climbed position.
    cx_s, cy_s, conv_s = _climb_noisy_peak(
        float(xs[0]),
        float(ys[0]),
        f0_start=1e6 * flux_true,
        sigma_hat=1e6 * sigma_hat,
        comp_x=np.array([float(xs[0])], dtype=np.float64),
        comp_y=np.array([float(ys[0])], dtype=np.float64),
        comp_flux=np.array([1e6 * flux_true], dtype=np.float64),
        sigma=sigma,
        pixel_scale=0.2,
        max_centroid_shift=5.0,
        sampler=sampler,
        obs_idx=0,
    )
    assert conv_s
    assert math.isclose(cx_s - float(xs[0]), float(dx_vals[0]), abs_tol=1e-12)
    assert math.isclose(cy_s - float(ys[0]), float(dy_vals[0]), abs_tol=1e-12)


def test_detection_climb_safeguards_convergence_flag_and_tie_breaking(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Fallbacks never merge in Step 7; converged climbs merge canonically with permutation-invariant ties."""
    info = make_tabular_survey(seeing=0.8, pixel_scale=0.2, noise_level=10.0)
    sigma = float(compute_psf_sigma(info.obstable, np.array([0]))[0])
    sampler = KeyedSampler(seed=99, survey_name=info.survey_name, obstable=info.obstable)

    # 1. max_centroid_shift=0 keeps exact candidate positions and does NOT merge close fallbacks.
    ra_two, dec_two = sampler.tangent_to_sky(np.array([0.0, 5e-4 * sigma]), np.array([0.0, 0.0]), 0)

    class _TwoCloseCandidates(CandidatesStage):
        def __init__(self, reverse: bool = False) -> None:
            self.reverse = reverse

        def run(self, work: Workspace) -> None:
            order = [1, 0] if self.reverse else [0, 1]
            work["candidates"] = pd.DataFrame(
                {
                    "scene_id": np.array([0, 0], dtype=np.int64),
                    "obs_idx": np.array([0, 0], dtype=np.int64),
                    "ra": np.array([float(ra_two[i]) for i in order], dtype=np.float64),
                    "dec": np.array([float(dec_two[i]) for i in order], dtype=np.float64),
                    "snr_perfect": np.array([30.0, 30.0], dtype=np.float64),
                    "_draw_cell_i": np.array([0, 0], dtype=np.int64),
                    "_draw_cell_j": np.array([0, 0], dtype=np.int64),
                    "_draw_slot": np.array([order[0], order[1]], dtype=np.int64),
                }
            )

    det_noshift = run_tabular_stages(
        info,
        [(180.0, 0.0, 300.0)],
        [_TwoCloseCandidates(), GaussianDetection(max_centroid_shift=0.0, deblend=True)],
        seed=99,
    )
    assert len(det_noshift) == 2

    # 2. When climbs converge to the same peak, equal-snr_perfect tie-breaking picks smallest (x0, y0)
    # identically regardless of input candidate row order.
    det_fwd = run_tabular_stages(
        info,
        [(180.0, 0.0, 300.0)],
        [_TwoCloseCandidates(reverse=False), GaussianDetection(max_centroid_shift=5.0, deblend=True)],
        seed=99,
    )
    det_rev = run_tabular_stages(
        info,
        [(180.0, 0.0, 300.0)],
        [_TwoCloseCandidates(reverse=True), GaussianDetection(max_centroid_shift=5.0, deblend=True)],
        seed=99,
    )
    assert len(det_fwd) == 1 and len(det_rev) == 1
    assert int(det_fwd["_draw_slot"].iloc[0]) == 0
    assert int(det_rev["_draw_slot"].iloc[0]) == 0
    assert float(det_fwd["ra"].iloc[0]) == float(det_rev["ra"].iloc[0])

    # 3. Unequal-snr_perfect converged climbs merge and inherit the higher-snr_perfect candidate's draw key.
    class _UnequalSnrCandidates(CandidatesStage):
        def run(self, work: Workspace) -> None:
            work["candidates"] = pd.DataFrame(
                {
                    "scene_id": np.array([0, 0], dtype=np.int64),
                    "obs_idx": np.array([0, 0], dtype=np.int64),
                    "ra": np.array([float(ra_two[0]), float(ra_two[1])], dtype=np.float64),
                    "dec": np.array([float(dec_two[0]), float(dec_two[1])], dtype=np.float64),
                    "snr_perfect": np.array([25.0, 35.0], dtype=np.float64),
                    "_draw_cell_i": np.array([3, 7], dtype=np.int64),
                    "_draw_cell_j": np.array([-2, 9], dtype=np.int64),
                    "_draw_slot": np.array([0, 2], dtype=np.int64),
                }
            )

    det_unequal = run_tabular_stages(
        info,
        [(180.0, 0.0, 300.0)],
        [_UnequalSnrCandidates(), GaussianDetection(max_centroid_shift=5.0, deblend=True)],
        seed=99,
    )
    assert len(det_unequal) == 1
    assert int(det_unequal["_draw_cell_i"].iloc[0]) == 7
    assert int(det_unequal["_draw_cell_j"].iloc[0]) == 9
    assert int(det_unequal["_draw_slot"].iloc[0]) == 2

    # 4. Mixed converged + fallback pair within 1e-3*sigma does NOT merge in Step 7,
    #    while two converged climbs within 1e-3*sigma merge and inherit the higher-snr_perfect key.
    cx_a, cy_a, conv_a = _climb_noisy_peak(
        0.0,
        0.0,
        f0_start=300.0,
        sigma_hat=10.0,
        comp_x=np.array([0.0], dtype=np.float64),
        comp_y=np.array([0.0], dtype=np.float64),
        comp_flux=np.array([300.0], dtype=np.float64),
        sigma=sigma,
        pixel_scale=0.2,
        max_centroid_shift=5.0,
        sampler=sampler,
        obs_idx=0,
    )
    assert conv_a
    # Candidate C placed 0.5*sigma away exceeds 0.3*sigma cap and falls back exactly to start.
    cx_c, cy_c, conv_c = _climb_noisy_peak(
        0.5 * sigma,
        0.0,
        f0_start=300.0 * math.exp(-0.25 / 4.0),
        sigma_hat=10.0,
        comp_x=np.array([0.0], dtype=np.float64),
        comp_y=np.array([0.0], dtype=np.float64),
        comp_flux=np.array([300.0], dtype=np.float64),
        sigma=sigma,
        pixel_scale=0.2,
        max_centroid_shift=0.3 * sigma / 0.2,
        sampler=sampler,
        obs_idx=0,
    )
    assert not conv_c
    assert cx_c == 0.5 * sigma and cy_c == 0.0

    # Verify Step 7 merge helper directly on a mixed (converged=True, converged=False) pair 1e-4*sigma apart.
    win_mixed = _merge_converged_peaks(
        cx=np.array([cx_a, cx_a + 1e-4 * sigma], dtype=np.float64),
        cy=np.array([cy_a, cy_a], dtype=np.float64),
        converged=np.array([True, False], dtype=np.bool_),
        x0=np.array([0.0, cx_a + 1e-4 * sigma], dtype=np.float64),
        y0=np.array([0.0, cy_a], dtype=np.float64),
        snr_perf=np.array([30.0, 20.0], dtype=np.float64),
        cell_i=np.array([0, 1], dtype=np.int64),
        cell_j=np.array([0, 0], dtype=np.int64),
        slot=np.array([0, 0], dtype=np.int64),
        merge_tol=1e-3 * sigma,
    )
    assert sorted(win_mixed.tolist()) == [0, 1]

    ra_sym, dec_sym = sampler.tangent_to_sky(np.array([-0.6 * sigma, 0.6 * sigma]), np.array([0.0, 0.0]), 0)

    class _TwoFootprintCandidates(CandidatesStage):
        def __init__(self, reverse: bool = False) -> None:
            self.reverse = reverse

        def run(self, work: Workspace) -> None:
            order = [1, 0] if self.reverse else [0, 1]
            work["candidates"] = pd.DataFrame(
                {
                    "scene_id": np.array([0, 0], dtype=np.int64),
                    "obs_idx": np.array([0, 0], dtype=np.int64),
                    "ra": np.array([float(ra_sym[i]) for i in order], dtype=np.float64),
                    "dec": np.array([float(dec_sym[i]) for i in order], dtype=np.float64),
                    "snr_perfect": np.array([25.0, 25.0], dtype=np.float64),
                    "_draw_cell_i": np.array([-1 + 2 * order[0], -1 + 2 * order[1]], dtype=np.int64),
                    "_draw_cell_j": np.array([0, 0], dtype=np.int64),
                    "_draw_slot": np.array([0, 0], dtype=np.int64),
                }
            )

    # 5. With max_centroid_shift=0 and deblend=False, both candidates fall back to symmetric positions and
    # merge in Step 9 (footprint merging) with deterministic order-independent winner.
    sym_specs = [(float(ra_sym[0]), float(dec_sym[0]), 250.0), (float(ra_sym[1]), float(dec_sym[1]), 250.0)]
    det_fp_fwd = run_tabular_stages(
        info,
        sym_specs,
        [_TwoFootprintCandidates(reverse=False), GaussianDetection(max_centroid_shift=0.0, deblend=False)],
        seed=99,
    )
    det_fp_rev = run_tabular_stages(
        info,
        sym_specs,
        [_TwoFootprintCandidates(reverse=True), GaussianDetection(max_centroid_shift=0.0, deblend=False)],
        seed=99,
    )
    assert len(det_fp_fwd) == 1 and len(det_fp_rev) == 1
    assert float(det_fp_fwd["ra"].iloc[0]) == float(det_fp_rev["ra"].iloc[0])
    assert int(det_fp_fwd["_draw_cell_i"].iloc[0]) == int(det_fp_rev["_draw_cell_i"].iloc[0])

    # 6. Invalid candidate draw-key dtypes (bool / float / null) raise ValueError in GaussianDetection.run.
    for bad_col in (
        pd.Series([True], dtype=np.bool_),
        pd.Series([1.5], dtype=np.float64),
        pd.Series([pd.NA], dtype=pd.Int64Dtype()),
    ):

        class _BadKeyCandidates(CandidatesStage):
            def run(self, work: Workspace, _col: pd.Series = bad_col) -> None:
                work["candidates"] = pd.DataFrame(
                    {
                        "scene_id": np.array([0], dtype=np.int64),
                        "obs_idx": np.array([0], dtype=np.int64),
                        "ra": np.array([180.0], dtype=np.float64),
                        "dec": np.array([0.0], dtype=np.float64),
                        "snr_perfect": np.array([25.0], dtype=np.float64),
                        "_draw_cell_i": _col,
                        "_draw_cell_j": np.array([0], dtype=np.int64),
                        "_draw_slot": np.array([0], dtype=np.int64),
                    }
                )

        with pytest.raises(ValueError, match="_draw_cell_i"):
            run_tabular_stages(
                info,
                [(180.0, 0.0, 250.0)],
                [_BadKeyCandidates(), GaussianDetection()],
            )

    # 7. Boolean ra/snr_perfect, NaN snr_perfect (both orders), negative slot, and duplicate draw keys raise.
    bad_cand_frames: list[tuple[pd.DataFrame, str]] = [
        (
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [0],
                    "ra": pd.Series([True], dtype=np.bool_),
                    "dec": [0.0],
                    "snr_perfect": [25.0],
                    "_draw_cell_i": [0],
                    "_draw_cell_j": [0],
                    "_draw_slot": [0],
                }
            ),
            "ra",
        ),
        (
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [0],
                    "ra": [180.0],
                    "dec": [0.0],
                    "snr_perfect": pd.Series([True], dtype=np.bool_),
                    "_draw_cell_i": [0],
                    "_draw_cell_j": [0],
                    "_draw_slot": [0],
                }
            ),
            "snr_perfect",
        ),
        (
            pd.DataFrame(
                {
                    "scene_id": [0, 0],
                    "obs_idx": [0, 0],
                    "ra": [float(ra_two[0]), float(ra_two[1])],
                    "dec": [float(dec_two[0]), float(dec_two[1])],
                    "snr_perfect": [float("nan"), 20.0],
                    "_draw_cell_i": [0, 0],
                    "_draw_cell_j": [0, 0],
                    "_draw_slot": [0, 1],
                }
            ),
            "snr_perfect",
        ),
        (
            pd.DataFrame(
                {
                    "scene_id": [0, 0],
                    "obs_idx": [0, 0],
                    "ra": [float(ra_two[1]), float(ra_two[0])],
                    "dec": [float(dec_two[1]), float(dec_two[0])],
                    "snr_perfect": [20.0, float("nan")],
                    "_draw_cell_i": [0, 0],
                    "_draw_cell_j": [0, 0],
                    "_draw_slot": [1, 0],
                }
            ),
            "snr_perfect",
        ),
        (
            pd.DataFrame(
                {
                    "scene_id": [0],
                    "obs_idx": [0],
                    "ra": [180.0],
                    "dec": [0.0],
                    "snr_perfect": [25.0],
                    "_draw_cell_i": [0],
                    "_draw_cell_j": [0],
                    "_draw_slot": [-1],
                }
            ),
            "_draw_slot",
        ),
        (
            pd.DataFrame(
                {
                    "scene_id": [0, 0],
                    "obs_idx": [0, 0],
                    "ra": [float(ra_two[0]), float(ra_two[1])],
                    "dec": [float(dec_two[0]), float(dec_two[1])],
                    "snr_perfect": [25.0, 20.0],
                    "_draw_cell_i": [0, 0],
                    "_draw_cell_j": [0, 0],
                    "_draw_slot": [0, 0],
                }
            ),
            "duplicate",
        ),
    ]
    for bad_cand_df, msg in bad_cand_frames:

        class _BadCandidates(CandidatesStage):
            def run(self, work: Workspace, _df: pd.DataFrame = bad_cand_df) -> None:
                work["candidates"] = _df.copy(deep=True)

        with pytest.raises(ValueError, match=msg):
            run_tabular_stages(info, [(180.0, 0.0, 250.0)], [_BadCandidates(), GaussianDetection()])


def test_footprint_merging_deblend_and_subpixel_preservation(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Footprint merging splits properly under deblend, reconciles sub-threshold clusters, and keeps peaks."""
    seeing = 0.8
    sigma = seeing * FWHM_TO_SIGMA
    info = make_tabular_survey(seeing=seeing, pixel_scale=0.2, noise_level=10.0)
    sampler = KeyedSampler(seed=77, survey_name=info.survey_name, obstable=info.obstable)

    # Equal-flux pair above ~1.2 FWHM: high-S/N toy limit at 1.3 FWHM and S/N=20 at 1.8 FWHM
    # both split under deblend=True and merge into 1 grown footprint under deblend=False.
    for sep_fwhm, flux_val in ((1.3, 50_000.0), (1.8, 200.0)):
        sep_close = sep_fwhm * seeing
        ra_c, dec_c = sampler.tangent_to_sky(np.array([-0.5 * sep_close, 0.5 * sep_close]), np.zeros(2), 0)
        specs_close = [
            (float(ra_c[0]), float(dec_c[0]), flux_val),
            (float(ra_c[1]), float(dec_c[1]), flux_val),
        ]
        det_deblend = run_tabular_stages(
            info, specs_close, [GaussianCandidates(), GaussianDetection(deblend=True)], seed=77
        )
        det_merged = run_tabular_stages(
            info, specs_close, [GaussianCandidates(), GaussianDetection(deblend=False)], seed=77
        )
        assert len(det_deblend) == 2
        assert len(det_merged) == 1

    # Widely separated equal pair (12*sigma >> grown footprint) splits even with deblend=False.
    sep_wide = 12.0 * sigma
    ra_w, dec_w = sampler.tangent_to_sky(np.array([-0.5 * sep_wide, 0.5 * sep_wide]), np.zeros(2), 0)
    det_wide = run_tabular_stages(
        info,
        [(float(ra_w[0]), float(dec_w[0]), 200.0), (float(ra_w[1]), float(dec_w[1]), 200.0)],
        [GaussianCandidates(), GaussianDetection(deblend=False)],
        seed=77,
    )
    assert len(det_wide) == 2

    # Component-free multi-peak cluster runs cleanly without math.log(0) error.
    fp_empty = merge_gaussian_footprints(
        peak_x=[0.0, 0.3],
        peak_y=[0.0, 0.0],
        comp_x=[],
        comp_y=[],
        comp_flux=[],
        sigma=sigma,
        pixel_scale=0.2,
        threshold=5.0,
        footprint_grow_nsigma=2.4,
        sigma_f=_const_sigma_f(10.0),
    )
    assert fp_empty.tolist() == [0, 1]

    # Fixed-point reconciliation test that genuinely triggers a 2nd-sweep cluster merge:
    # Each sub-threshold component (f=12 < threshold*sigma_0 = 50) starts with r_core=0 -> pad=base_pad=1.42".
    # Group A sits at u in [-3.1, -1.6] and Group B sits at u in [+1.6, +3.1] (gap = 3.2" > 2*1.42" = 2.84",
    # so single-pass overlap yields 2 separate clusters). Each group has 15 components summing to f_sum=180
    # -> expanded r_pad_C = 2*0.34*sqrt(ln(3.6)) + 1.42 = 2.19" (2*r_pad_C = 4.38" > 3.2") -> merges sweep 2!
    grp_a = np.linspace(-3.1, -1.6, 15, dtype=np.float64)
    grp_b = np.linspace(1.6, 3.1, 15, dtype=np.float64)
    fp_comp_u = np.concatenate([grp_a, grp_b])
    fp_comp_v = np.zeros_like(fp_comp_u)
    fp_comp_f = np.full(fp_comp_u.size, 12.0, dtype=np.float64)
    fp_peak_u = np.array([-2.3, 2.3], dtype=np.float64)
    fp_peak_v = np.zeros(2, dtype=np.float64)
    base_pad_test = 0.0 + 3.0 * sigma + 2.0 * 0.2
    all_u_fp = np.concatenate([fp_peak_u, fp_comp_u])
    all_v_fp = np.concatenate([fp_peak_v, fp_comp_v])
    single_pass = _sweep_overlap_clusters(all_u_fp, all_v_fp, np.full(all_u_fp.size, base_pad_test))
    assert len(single_pass) == 2
    reconciled = _cluster_boxes_fixed_point(
        fp_peak_u,
        fp_peak_v,
        fp_comp_u,
        fp_comp_v,
        fp_comp_f,
        ux=fp_comp_u,
        uy=fp_comp_v,
        sigma=sigma,
        pixel_scale=0.2,
        threshold=5.0,
        r_grow=0.0,
        sigma_f=_const_sigma_f(10.0),
        sigma_0=10.0,
    )
    assert len(reconciled) == 1

    # Non-finite noise_field_fn output raises ValueError.
    with pytest.raises(ValueError, match="finite"):
        merge_gaussian_footprints(
            peak_x=[0.0, 0.5],
            peak_y=[0.0, 0.0],
            comp_x=[0.0, 0.5],
            comp_y=[0.0, 0.0],
            comp_flux=[100.0, 100.0],
            sigma=sigma,
            pixel_scale=0.2,
            threshold=5.0,
            footprint_grow_nsigma=0.0,
            sigma_f=_const_sigma_f(10.0),
            noise_field_fn=lambda gx, gy: np.full_like(gx, np.nan),
        )

    # Sub-pixel peak with S = 5.01 halfway between pixels (0.1, 0.1) where all pixel centers have S < 5.0
    # forms its own singleton footprint and is never dropped.
    fp_subpix = merge_gaussian_footprints(
        peak_x=[0.1, 5.1],
        peak_y=[0.1, 0.1],
        comp_x=[0.1, 5.1],
        comp_y=[0.1, 0.1],
        comp_flux=[50.1, 50.1],
        sigma=0.2,
        pixel_scale=0.2,
        threshold=5.0,
        footprint_grow_nsigma=0.0,
        sigma_f=_const_sigma_f(10.0),
    )
    assert fp_subpix.tolist() == [0, 1]


def test_footprint_rotated_negative_quadrants_and_tiled_parity(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiled footprints match direct mode identically, verify rotation sign, and bound memory."""
    sigma = 0.34
    pixel_scale = 0.2
    sigma_f = _const_sigma_f(10.0)

    # Independent hand-computed rotation-sign oracle matching schema.in_rotated_stamp:
    # Peak 0 at (0, 0) and Peak 1 at (1.3*cos(30 deg), 1.3*sin(30 deg)) with pixel_scale=1.0, sigma=0.40,
    # flux=65.0, sigma_f=10.0, threshold=5.0, grow=0:
    # - At +30 deg: Peak 1 lands at (u, v) = (1.3, 0) -> pixel (1, 0), 4-connected to (0, 0) -> merged [0, 0].
    # - At -30 deg: Peak 1 lands at (u, v) = (0.65, 1.1258) -> pixel (1, 1) while (1, 0) & (0, 1) stay < 5.0
    #   -> disconnected under 4-connectivity -> split [0, 1].
    p1x = 1.3 * math.cos(math.radians(30.0))
    p1y = 1.3 * math.sin(math.radians(30.0))
    fp_rot_pos = merge_gaussian_footprints(
        [0.0, p1x],
        [0.0, p1y],
        [0.0, p1x],
        [0.0, p1y],
        [65.0, 65.0],
        sigma=0.40,
        pixel_scale=1.0,
        threshold=5.0,
        footprint_grow_nsigma=0.0,
        sigma_f=_const_sigma_f(10.0),
        rotation_deg=30.0,
    )
    fp_rot_neg = merge_gaussian_footprints(
        [0.0, p1x],
        [0.0, p1y],
        [0.0, p1x],
        [0.0, p1y],
        [65.0, 65.0],
        sigma=0.40,
        pixel_scale=1.0,
        threshold=5.0,
        footprint_grow_nsigma=0.0,
        sigma_f=_const_sigma_f(10.0),
        rotation_deg=-30.0,
    )
    assert fp_rot_pos.tolist() == [0, 0]
    assert fp_rot_neg.tolist() == [0, 1]

    # Stage-level GaussianDetection run verifying visit.rotation is passed to footprint merging:
    # Scale flux/threshold 100x so O(1) visit noise cannot perturb the +30 deg vs -30 deg decision.
    seeing_rot = 0.40 / FWHM_TO_SIGMA
    info_pos = make_tabular_survey(seeing=seeing_rot, pixel_scale=1.0, noise_level=10.0, rotation=30.0)
    info_neg = make_tabular_survey(seeing=seeing_rot, pixel_scale=1.0, noise_level=10.0, rotation=-30.0)
    samp_rot = KeyedSampler(seed=31, survey_name=info_pos.survey_name, obstable=info_pos.obstable)
    ra_rot, dec_rot = samp_rot.tangent_to_sky(np.array([0.0, p1x]), np.array([0.0, p1y]), 0)
    rot_specs = [(float(ra_rot[0]), float(dec_rot[0]), 6500.0), (float(ra_rot[1]), float(dec_rot[1]), 6500.0)]
    rot_det = GaussianDetection(
        threshold=500.0, footprint_grow_nsigma=0.0, max_centroid_shift=0.0, deblend=False
    )
    det_pos = run_tabular_stages(info_pos, rot_specs, [GaussianCandidates(), rot_det], seed=31)
    det_neg = run_tabular_stages(info_neg, rot_specs, [GaussianCandidates(), rot_det], seed=31)
    assert len(det_pos) == 1
    assert len(det_neg) == 2

    # Multi-peak scene in negative (u, v) quadrant across all-quadrant visit rotations.
    comp_x = np.array([-6.0, -5.2, -2.0, -1.3, 4.0], dtype=np.float64)
    comp_y = np.array([-4.0, -3.7, -4.5, -4.2, -1.0], dtype=np.float64)
    comp_flux = np.array([250.0, 220.0, 180.0, 190.0, 300.0], dtype=np.float64)
    peak_x = comp_x.copy()
    peak_y = comp_y.copy()

    def _det_noise(gx: NDArray[np.float64], gy: NDArray[np.float64]) -> NDArray[np.float64]:
        return 0.5 * np.sin(gx * 2.0) * np.cos(gy * 2.0)

    for rot in (-45.0, 0.0, 45.0, 90.0, 137.0):
        fp_direct = _merge_gaussian_footprints_impl(
            peak_x,
            peak_y,
            comp_x,
            comp_y,
            comp_flux,
            sigma=sigma,
            pixel_scale=pixel_scale,
            threshold=5.0,
            footprint_grow_nsigma=2.4,
            sigma_f=sigma_f,
            noise_field_fn=_det_noise,
            rotation_deg=rot,
            direct_max_pixels=1_000_000,
            tile_size=16,
        )
        fp_tiled = _merge_gaussian_footprints_impl(
            peak_x,
            peak_y,
            comp_x,
            comp_y,
            comp_flux,
            sigma=sigma,
            pixel_scale=pixel_scale,
            threshold=5.0,
            footprint_grow_nsigma=2.4,
            sigma_f=sigma_f,
            noise_field_fn=_det_noise,
            rotation_deg=rot,
            direct_max_pixels=1,
            tile_size=16,
        )
        assert np.array_equal(fp_direct, fp_tiled), f"Tiled vs direct mismatch at rotation={rot}"

    # Direct vs tiled exact domain parity under L-shaped off-diagonal noise bridge (Codex #3 regression).
    diag_c = np.arange(10.0, 600.0, 10.0, dtype=np.float64)
    diag_f = np.full(diag_c.size, 0.01, dtype=np.float64)

    def _l_bridge_noise(gx: NDArray[np.float64], gy: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where((gx == 0.0) | (gy == 600.0), 1.1, 0.0)

    fp_diag_direct = _merge_gaussian_footprints_impl(
        [0.0, 600.0],
        [0.0, 600.0],
        diag_c,
        diag_c,
        diag_f,
        sigma=1.0,
        pixel_scale=1.0,
        threshold=1.0,
        footprint_grow_nsigma=0.0,
        sigma_f=np.ones_like,
        noise_field_fn=_l_bridge_noise,
        direct_max_pixels=1_000_000,
        tile_size=64,
    )
    fp_diag_tiled = _merge_gaussian_footprints_impl(
        [0.0, 600.0],
        [0.0, 600.0],
        diag_c,
        diag_c,
        diag_f,
        sigma=1.0,
        pixel_scale=1.0,
        threshold=1.0,
        footprint_grow_nsigma=0.0,
        sigma_f=np.ones_like,
        noise_field_fn=_l_bridge_noise,
        direct_max_pixels=1,
        tile_size=64,
    )
    assert np.array_equal(fp_diag_direct, fp_diag_tiled)
    assert fp_diag_direct.tolist() == [0, 1]

    # Exact 1-ULP threshold-boundary parity between direct and tiled component subsets (Codex #4 regression).
    ulp_comp_x = np.array([-100.0, -2.0, 0.0, 2.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float64)
    ulp_comp_y = np.zeros(8, dtype=np.float64)
    ulp_comp_f = np.array([1.0, 2.0, 0.4, 2.2, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    fp_ulp_direct = _merge_gaussian_footprints_impl(
        [-2.0, 2.0],
        [0.0, 0.0],
        ulp_comp_x,
        ulp_comp_y,
        ulp_comp_f,
        sigma=1.0,
        pixel_scale=1.0,
        threshold=1.945093652920058,
        footprint_grow_nsigma=0.0,
        sigma_f=np.ones_like,
        direct_max_pixels=1_000_000,
        tile_size=8,
    )
    fp_ulp_tiled = _merge_gaussian_footprints_impl(
        [-2.0, 2.0],
        [0.0, 0.0],
        ulp_comp_x,
        ulp_comp_y,
        ulp_comp_f,
        sigma=1.0,
        pixel_scale=1.0,
        threshold=1.945093652920058,
        footprint_grow_nsigma=0.0,
        sigma_f=np.ones_like,
        direct_max_pixels=1,
        tile_size=8,
    )
    assert np.array_equal(fp_ulp_direct, fp_ulp_tiled)

    # Fragmented checkerboard noise field across many tiles genuinely exercises DSU compaction
    # and verifies bit-identical parity with direct mode.
    def _checker_noise(gx: NDArray[np.float64], gy: NDArray[np.float64]) -> NDArray[np.float64]:
        ix = np.rint(gx / pixel_scale).astype(np.int64)
        iy = np.rint(gy / pixel_scale).astype(np.int64)
        return np.where(((ix % 2) == 0) & ((iy % 2) == 0), 6.0, 0.0)

    fp_frag_direct = _merge_gaussian_footprints_impl(
        [-1.5, 1.5],
        [-1.5, 1.5],
        [-1.5, 1.5],
        [-1.5, 1.5],
        [100.0, 100.0],
        sigma=sigma,
        pixel_scale=pixel_scale,
        threshold=5.0,
        footprint_grow_nsigma=0.0,
        sigma_f=sigma_f,
        noise_field_fn=_checker_noise,
        direct_max_pixels=1_000_000,
        tile_size=8,
    )
    compactions = 0
    orig_compact = det_mod._compact_tiled_dsu

    def _counting_compact(*args: Any, **kwargs: Any) -> Any:
        nonlocal compactions
        compactions += 1
        return orig_compact(*args, **kwargs)

    monkeypatch.setattr(det_mod, "_FOOTPRINT_COMPACT_THRESHOLD", 32)
    monkeypatch.setattr(det_mod, "_compact_tiled_dsu", _counting_compact)
    fp_frag_tiled = _merge_gaussian_footprints_impl(
        [-1.5, 1.5],
        [-1.5, 1.5],
        [-1.5, 1.5],
        [-1.5, 1.5],
        [100.0, 100.0],
        sigma=sigma,
        pixel_scale=pixel_scale,
        threshold=5.0,
        footprint_grow_nsigma=0.0,
        sigma_f=sigma_f,
        noise_field_fn=_checker_noise,
        direct_max_pixels=1,
        tile_size=8,
    )
    assert compactions >= 1
    assert np.array_equal(fp_frag_direct, fp_frag_tiled)
    monkeypatch.undo()

    # Bounded-memory 1,000-source overlapping diagonal chain spaced 3" in both axes (~225M px bbox).
    # Separation = 3*sqrt(2) = 4.24" >> 2*(r_core + r_grow) (~2.8") -> 1,000 disjoint footprints,
    # while padded boxes (r_pad ~ 2.9" -> 2*r_pad = 5.8" > 3.0") overlap transitively into 1 cluster.
    n_chain = 1000
    coords = np.arange(n_chain, dtype=np.float64) * 3.0
    flux_chain = np.full(n_chain, 100.0, dtype=np.float64)
    fp_chain = merge_gaussian_footprints(
        coords,
        coords,
        coords,
        coords,
        flux_chain,
        sigma=sigma,
        pixel_scale=pixel_scale,
        threshold=5.0,
        footprint_grow_nsigma=2.4,
        sigma_f=sigma_f,
    )
    assert fp_chain.shape == (n_chain,)
    assert int(np.unique(fp_chain).size) == n_chain
