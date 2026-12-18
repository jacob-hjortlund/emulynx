"""Unit and oracle tests for shared tabular compatibility and GaussianCandidates."""

from __future__ import annotations

import itertools
import math
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.noise_models.base_noise_models import (
    ConstantFluxNoiseModel,
    FiveSigmaDepthNoiseModel,
    FluxNoiseModel,
    PoissonFluxNoiseModel,
)
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray

from emulynx.exceptions import CompatibilityError
from emulynx.sampler import LATTICE_SPACING_SIGMA, KeyedSampler, compute_psf_sigma
from emulynx.tabular import GaussianCandidates, find_gaussian_candidates


class _StochasticNoiseModel(FluxNoiseModel):
    """Stochastic noise model mimicking PZFlowNoiseModel non-determinism."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(12345)

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return stochastic positive flux errors."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.asarray(10.0 + self._rng.uniform(0.1, 2.0, size=arr.shape), dtype=np.float64)


class _BatchDependentNoiseModel(FluxNoiseModel):
    """Deterministic but batch-composition-dependent noise model."""

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return flux error depending on batch mean."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.full_like(arr, 10.0 + 0.01 * float(np.mean(arr)), dtype=np.float64)


class _NonMonotonicSnrNoiseModel(FluxNoiseModel):
    """Deterministic noise model where F / sigma_F(F) decreases at high flux."""

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return super-linear error 1 + F^2."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.asarray(1.0 + arr * arr, dtype=np.float64)


class _DecreasingErrorNoiseModel(FluxNoiseModel):
    """Deterministic noise model whose error decreases with flux."""

    def compute_flux_error(self, bandflux: Any, **kwargs: Any) -> NDArray[np.float64]:
        """Return error decreasing with flux."""
        _ = kwargs
        arr = np.asarray(bandflux, dtype=np.float64)
        return np.asarray(10.0 / (1.0 + 0.001 * arr), dtype=np.float64)


class _SingleBadVisitNoiseModel(FluxNoiseModel):
    """Deterministic noise model returning 0.0 on one interior visit."""

    def __init__(self, bad_idx: int, bad_val: float = 0.0) -> None:
        self.bad_idx = bad_idx
        self.bad_val = bad_val

    def compute_flux_error(
        self, bandflux: Any, *, obs_table: Any = None, indices: Any = None, **kwargs: Any
    ) -> NDArray[np.float64]:
        """Return 10.0 except bad_val at bad_idx."""
        _ = (obs_table, kwargs)
        idx = np.asarray(indices, dtype=np.int64)
        out = np.full(len(idx), 10.0, dtype=np.float64)
        out[idx == self.bad_idx] = self.bad_val
        return out


def test_candidates_constructor_validation() -> None:
    """GaussianCandidates validates min_snr cleanly and supports stdlib pickle."""
    assert GaussianCandidates().min_snr is None
    assert GaussianCandidates(min_snr=0.0).min_snr == 0.0
    assert GaussianCandidates(min_snr=2.5).min_snr == 2.5

    restored = pickle.loads(pickle.dumps(GaussianCandidates(min_snr=2.0)))
    assert restored.min_snr == 2.0

    for bad in (True, False, -0.1, float("nan"), float("inf"), float("-inf"), "2.0"):
        with pytest.raises(ValueError, match="min_snr"):
            GaussianCandidates(min_snr=bad)  # type: ignore[arg-type]


def test_compatibility_checks(
    simple_survey_info: SurveyInfo,
    no_noise_survey_info: SurveyInfo,
    simple_obstable: ObsTable,
    make_passbands: Callable[..., Any],
    make_tabular_survey: Callable[..., SurveyInfo],
) -> None:
    """Tabular compatibility checks enforce noise model, determinism, monotonicity, and PSF metadata."""
    stage = GaussianCandidates()

    # Valid deterministic noise models: Constant, Poisson, FiveSigmaDepth.
    stage.check_compatibility(simple_survey_info)
    poisson_info = make_tabular_survey(
        seeing=[0.7, 0.85, 0.9, 0.75],
        filters=("g", "r", "i", "z"),
        noise_model=PoissonFluxNoiseModel(),
        include_poisson_cols=True,
        survey_name="poisson_test",
    )
    stage.check_compatibility(poisson_info)
    depth_info = SurveyInfo(
        obstable=poisson_info.obstable,
        passbands=make_passbands(),
        noise_model=FiveSigmaDepthNoiseModel(),
        survey_name="depth_test",
    )
    stage.check_compatibility(depth_info)

    # Missing noise_model.
    with pytest.raises(CompatibilityError, match="noise_model"):
        stage.check_compatibility(no_noise_survey_info)

    # Stochastic, batch-dependent, non-monotonic, decreasing, and zero noise models rejected upfront.
    for bad_nm, msg in (
        (_StochasticNoiseModel(), "deterministic"),
        (_BatchDependentNoiseModel(), "elementwise"),
        (_NonMonotonicSnrNoiseModel(), "strictly increasing"),
        (_DecreasingErrorNoiseModel(), "non-decreasing"),
        (ConstantFluxNoiseModel(0.0), "positive"),
    ):
        bad_info = SurveyInfo(
            obstable=simple_obstable,
            passbands=make_passbands(),
            noise_model=bad_nm,
            survey_name="bad_nm",
        )
        with pytest.raises(CompatibilityError, match=msg):
            stage.check_compatibility(bad_info)

    # Single bad interior visit (not in first/middle/last sample_obs) is caught upfront.
    for bad_val in (0.0, float("nan")):
        bad_visit_info = SurveyInfo(
            obstable=simple_obstable,
            passbands=make_passbands(),
            noise_model=_SingleBadVisitNoiseModel(bad_idx=1, bad_val=bad_val),
            survey_name="bad_visit",
        )
        with pytest.raises(CompatibilityError, match="zero-flux"):
            stage.check_compatibility(bad_visit_info)

    # Missing both psf_footprint and seeing.
    no_psf_df = pd.DataFrame({"ra": [10.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]})
    no_psf_info = SurveyInfo(
        obstable=ObsTable(no_psf_df, pixel_scale=0.2, survey_name="no_psf"),
        passbands=make_passbands(("r",)),
        noise_model=ConstantFluxNoiseModel(10.0),
        survey_name="no_psf",
    )
    with pytest.raises(CompatibilityError, match="PSF"):
        stage.check_compatibility(no_psf_info)


def test_find_candidates_isolated_zero_and_coincident() -> None:
    """find_gaussian_candidates handles K=1, zero-flux, coincident collapse, and permutation parity."""
    # Empty and all-zero inputs.
    cx, cy, cf = find_gaussian_candidates([], [], [], sigma=0.35)
    assert cx.size == 0 and cy.size == 0 and cf.size == 0

    cx, cy, cf = find_gaussian_candidates([0.0, 1.0], [0.0, -1.0], [0.0, 0.0], sigma=0.35)
    assert cx.size == 0 and cy.size == 0 and cf.size == 0

    # Negative flux rejected.
    with pytest.raises(ValueError, match="non-negative"):
        find_gaussian_candidates([0.0], [0.0], [-1.0], sigma=0.35)

    # K = 1 exact limit.
    cx, cy, cf = find_gaussian_candidates([1.25], [-0.75], [500.0], sigma=0.4)
    assert cx.shape == (1,)
    assert cx[0] == 1.25 and cy[0] == -0.75 and cf[0] == 500.0

    # 3 coincident components: exact math.fsum collapse invariant across all 6 permutations.
    fluxes = [1e16, 1.0, 0.1]
    expected_sum = math.fsum(fluxes)
    ref_x, ref_y, ref_f = find_gaussian_candidates([0.3, 0.3, 0.3], [-0.2, -0.2, -0.2], fluxes, sigma=0.3)
    assert ref_x.shape == (1,)
    assert ref_f[0] == expected_sum
    for perm in itertools.permutations(range(3)):
        px, py, pf = find_gaussian_candidates(
            [0.3, 0.3, 0.3],
            [-0.2, -0.2, -0.2],
            [fluxes[i] for i in perm],
            sigma=0.3,
        )
        assert np.array_equal(px, ref_x)
        assert np.array_equal(py, ref_y)
        assert np.array_equal(pf, ref_f)


def test_find_candidates_bifurcation_and_degenerate_points() -> None:
    """Exact quartic bifurcation, asymmetric saddle-node inflection, and monkey saddle work cleanly."""
    sigma = 1.0

    # Equal-flux pair sweep across bifurcation d = 2*sqrt(2)*sigma.
    for sep, expected_n in ((2.0, 1), (2.82, 1), (2.0 * math.sqrt(2.0), 1), (2.84, 2)):
        cx, cy, cf = find_gaussian_candidates(
            [-0.5 * sep, 0.5 * sep], [0.0, 0.0], [100.0, 100.0], sigma=sigma
        )
        assert len(cx) == expected_n, f"sep={sep}: got {len(cx)} modes at {cx}"
        if expected_n == 1:
            assert abs(cx[0]) < 1e-4
            assert abs(cy[0]) < 1e-10
        else:
            assert abs(abs(cx[0] - cx[1]) - 0.44) < 0.05

    # Codex asymmetric saddle-node inflection counterexample: (-1, 2), fluxes (2*exp(0.25), exp(1)).
    # x = 0 has F' = 0, F'' = 0, F''' != 0 (inflection, NOT a local maximum); only peak is ~1.43275.
    cx, cy, cf = find_gaussian_candidates(
        [-1.0, 2.0],
        [0.0, 0.0],
        [2.0 * math.exp(0.25), math.exp(1.0)],
        sigma=sigma,
    )
    assert len(cx) == 1
    assert abs(cx[0] - 1.43275) < 1e-3

    # Asymmetric near-bifurcation two-emitter regressions (both sides of the fold):
    # At [0, 5] with f = [1.0, 0.06010258], a genuine second max exists at ~4.56200 (saddle at ~4.56111).
    cx, cy, _ = find_gaussian_candidates([0.0, 5.0], [0.0, 0.0], [1.0, 0.06010258], sigma=sigma)
    assert len(cx) == 2
    assert any(abs(float(x) - 4.561999) < 1e-4 for x in cx)
    # Just below the bifurcation (f2 = 0.06010), only the bright peak survives.
    cx_below, _, _ = find_gaussian_candidates([0.0, 5.0], [0.0, 0.0], [1.0, 0.06010], sigma=sigma)
    assert len(cx_below) == 1
    assert abs(float(cx_below[0])) < 1e-2
    # Same near-bifurcation pair plus a distant third emitter exercises the general 2D polisher.
    cx_3, _, _ = find_gaussian_candidates(
        [0.0, 5.0, 20.0], [0.0, 0.0, 0.0], [1.0, 0.06010258, 1.0], sigma=sigma
    )
    assert len(cx_3) == 3
    assert any(abs(float(x) - 4.561999) < 1e-4 for x in cx_3)

    # Near-bifurcation exact 2-emitter pair just above d = 2*sqrt(2)*sigma keeps both roots
    # (must not be collapsed by heuristic valley deduplication).
    d_near = 2.0 * math.sqrt(2.0) * sigma + 1e-6
    cx_2n, cy_2n, _ = find_gaussian_candidates([-0.5 * d_near, 0.5 * d_near], [0.0, 0.0], [1.0, 1.0], sigma)
    assert len(cx_2n) == 2
    assert abs(float(cx_2n[0]) + float(cx_2n[1])) < 1e-9
    assert abs(float(cx_2n[0])) > 1e-3

    # Extreme 2-emitter separation (d/sigma > 1e8) and subnormal flux ratio stay finite without crash.
    cx_far, _, _ = find_gaussian_candidates([0.0, 1e9], [0.0, 0.0], [1.0, 1.0], sigma=sigma)
    assert len(cx_far) == 2
    cx_sub, _, _ = find_gaussian_candidates([0.0, 80.0], [0.0, 0.0], [1.0, 1e-320], sigma=sigma)
    assert len(cx_sub) == 2

    # Curved-ridge degenerate saddle at (0, 0): d4 < 0 on y=0, but d4_eff = d4 - 3*D122^2/lam1 > 0
    # along y = x^2/2, so only the 2 outer maxima are valid (Codex curved-saddle regression).
    cx_cs, cy_cs, _ = find_gaussian_candidates(
        [-2.0, 0.0, 2.0], [1.0, -1.0, 1.0], [0.5 * math.e, 1.0, 0.5 * math.e], sigma=sigma
    )
    assert len(cx_cs) == 2
    assert np.all(np.hypot(cx_cs, cy_cs) > 1.0)

    # 3-fold monkey saddle: equilateral triangle at critical side d = 2*sqrt(3)*sigma (R = 2*sigma)
    # across rotations emits only the 3 outer modes and rejects the degenerate center.
    radius = 2.0 * sigma
    for rot_deg in (0.0, 17.0, 30.0):
        rot = math.radians(rot_deg)
        angles = [rot + k * 2.0 * math.pi / 3.0 for k in range(3)]
        tx = [radius * math.cos(a) for a in angles]
        ty = [radius * math.sin(a) for a in angles]
        cx, cy, cf = find_gaussian_candidates(tx, ty, [100.0, 100.0, 100.0], sigma=sigma)
        assert len(cx) == 3, f"monkey saddle rot={rot_deg}: got {len(cx)}"
        assert np.all(np.hypot(cx, cy) > 1.0)


def test_find_candidates_multi_mode_geometries_and_counterexample() -> None:
    """Equilateral triangle, 4-image cross, and asymmetric 3-component central mode match exact counts."""
    sigma = 1.0

    # Equilateral triangle sweep toward 2*sqrt(3)*sigma (~3.4641*sigma) across rotations:
    # d = 3.0*sigma -> 1 mode; d = 3.40, 3.45, 3.46*sigma -> 4 modes (center + 3 outer).
    for side, expected_n in ((3.0, 1), (3.40, 4), (3.45, 4), (3.46, 4)):
        radius = side / math.sqrt(3.0)
        for rot_deg in (0.0, 15.0, 30.0):
            rot = math.radians(rot_deg)
            angles = [rot + k * 2.0 * math.pi / 3.0 for k in range(3)]
            tx = [radius * math.cos(a) for a in angles]
            ty = [radius * math.sin(a) for a in angles]
            cx, cy, _ = find_gaussian_candidates(tx, ty, [100.0, 100.0, 100.0], sigma=sigma)
            assert len(cx) == expected_n, f"triangle side={side}, rot={rot_deg}: got {len(cx)} modes"
            if expected_n == 4:
                assert np.any(np.hypot(cx, cy) < 1e-6)

    # 4-emitter near-critical triangle + 4th emitter at (7.5, 0) in same cluster -> 5 modes (triple seeds!).
    for side in (3.45, 3.46):
        radius = side / math.sqrt(3.0)
        angles = [k * 2.0 * math.pi / 3.0 for k in range(3)]
        tx4 = [radius * math.cos(a) for a in angles] + [7.5]
        ty4 = [radius * math.sin(a) for a in angles] + [0.0]
        cx4, cy4, _ = find_gaussian_candidates(tx4, ty4, [100.0] * 4, sigma=sigma)
        assert len(cx4) == 5, f"4-emitter triangle side={side}: got {len(cx4)} modes"
        assert np.any(np.hypot(cx4, cy4) < 1e-2)

    # Symmetric 4-component cross: R = 1.75*sigma -> 1 mode; R = 2.30*sigma -> 4 outer modes.
    for radius, expected_n in ((1.75, 1), (2.30, 4)):
        qx = [radius, -radius, 0.0, 0.0]
        qy = [0.0, 0.0, radius, -radius]
        cx, cy, _ = find_gaussian_candidates(qx, qy, [100.0] * 4, sigma=sigma)
        assert len(cx) == expected_n, f"cross R={radius}: got {len(cx)} modes"

    # Codex asymmetric 3-component counterexample: strict local maximum at (0, 0) plus 3 outer modes.
    base_x = np.array([2.4, -0.8, -0.8], dtype=np.float64)
    base_y = np.array([0.0, 1.6, -1.6], dtype=np.float64)
    base_f = np.array([0.25 * math.exp(1.44), 0.375 * math.exp(0.8), 0.375 * math.exp(0.8)], dtype=np.float64)
    for deg in (0.0, 27.0, 63.0):
        th = math.radians(deg)
        rx = base_x * math.cos(th) - base_y * math.sin(th)
        ry = base_x * math.sin(th) + base_y * math.cos(th)
        cx, cy, cf = find_gaussian_candidates(rx, ry, base_f, sigma=sigma)
        assert len(cx) == 4, f"angle={deg}: got {len(cx)} modes"
        assert np.any(np.hypot(cx, cy) < 1e-4)

    # Codex asymmetric 3-component acute-triangle 4-mode blend (narrow central basin caught via orthocenter).
    ortho_x = np.array([-0.95, -0.95, 2.1], dtype=np.float64)
    ortho_y = np.array([-1.7, 1.7, 0.0], dtype=np.float64)
    ortho_f = np.array([0.5, 0.5, 0.95 / 2.1], dtype=np.float64) * np.exp((ortho_x**2 + ortho_y**2) / 4.0)
    for deg in (0.0, 37.0):
        th = math.radians(deg)
        rx = ortho_x * math.cos(th) - ortho_y * math.sin(th)
        ry = ortho_x * math.sin(th) + ortho_y * math.cos(th)
        cx_o, cy_o, _ = find_gaussian_candidates(rx, ry, ortho_f, sigma=sigma)
        assert len(cx_o) == 4, f"orthocenter blend angle={deg}: got {len(cx_o)} modes"
        assert np.any(np.hypot(cx_o, cy_o) < 1e-4)

    # Locality check (Anti-Goal 1): adding 15 distant emitters 10*sigma away preserves the 4 modes.
    dist_x = np.concatenate([base_x, 12.0 + np.arange(15, dtype=np.float64) * 5.0])
    dist_y = np.concatenate([base_y, np.zeros(15, dtype=np.float64)])
    dist_f = np.concatenate([base_f, np.full(15, 10.0, dtype=np.float64)])
    cx_d, cy_d, _ = find_gaussian_candidates(dist_x, dist_y, dist_f, sigma=sigma)
    local_mask = cx_d < 5.0
    assert int(np.sum(local_mask)) == 4
    assert np.any(np.hypot(cx_d[local_mask], cy_d[local_mask]) < 1e-4)


def test_find_candidates_dense_grid_randomized_completeness() -> None:
    """Randomized K=2..6 blends match Newton-refined 0.05*sigma grid maxima in both recall and precision."""
    rng = np.random.default_rng(20261218)
    sigma = 1.0
    for trial in range(30):
        k = int(rng.integers(2, 7))
        comp_x = rng.uniform(-2.2, 2.2, size=k)
        comp_y = rng.uniform(-2.2, 2.2, size=k)
        comp_f = 10.0 ** rng.uniform(0.0, 1.5, size=k)

        cand_x, cand_y, _ = find_gaussian_candidates(comp_x, comp_y, comp_f, sigma=sigma)

        # Independent dense 0.05*sigma grid scan over emitter bounding box.
        gx = np.arange(float(np.min(comp_x)) - 0.15, float(np.max(comp_x)) + 0.16, 0.05)
        gy = np.arange(float(np.min(comp_y)) - 0.15, float(np.max(comp_y)) + 0.16, 0.05)
        xx, yy = np.meshgrid(gx, gy, indexing="ij")
        dx = xx[..., None] - comp_x[None, None, :]
        dy = yy[..., None] - comp_y[None, None, :]
        f_grid = np.sum(comp_f[None, None, :] * np.exp(-(dx * dx + dy * dy) / 4.0), axis=-1)

        # Find strict interior 8-neighbor discrete maxima on the dense grid and independently refine via
        # pure mean-shift fixed-point iteration, then deduplicate within 1e-3*sigma.
        center = f_grid[1:-1, 1:-1]
        is_max = np.ones_like(center, dtype=bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                sl_x = slice(1 + di, f_grid.shape[0] - 1 + di)
                sl_y = slice(1 + dj, f_grid.shape[1] - 1 + dj)
                is_max &= center > f_grid[sl_x, sl_y]
        pi, pj = np.nonzero(is_max)
        ref_pts: list[tuple[float, float]] = []
        for ii, jj in zip(pi.tolist(), pj.tolist(), strict=True):
            rx = float(gx[ii + 1])
            ry = float(gy[jj + 1])
            for _ in range(150):
                w = comp_f * np.exp(-((rx - comp_x) ** 2 + (ry - comp_y) ** 2) / 4.0)
                ws = float(np.sum(w))
                nx = float(np.sum(w * comp_x)) / ws
                ny = float(np.sum(w * comp_y)) / ws
                if math.hypot(nx - rx, ny - ry) < 1e-12:
                    rx, ry = nx, ny
                    break
                rx, ry = nx, ny
            if not any(math.hypot(rx - ux, ry - uy) < 1e-3 for ux, uy in ref_pts):
                ref_pts.append((rx, ry))

        # Check both exact count (precision + recall) and 1-to-1 bijection within 1e-4*sigma.
        assert len(cand_x) == len(ref_pts), (
            f"trial={trial}, k={k}: count mismatch cand={len(cand_x)} vs ref={len(ref_pts)}"
        )
        matched: set[int] = set()
        for rx, ry in ref_pts:
            dists = np.hypot(cand_x - rx, cand_y - ry)
            best_idx = int(np.argmin(dists))
            assert float(dists[best_idx]) < 1e-4, f"trial={trial}, k={k}: ref ({rx:.4f}, {ry:.4f}) missed"
            assert best_idx not in matched
            matched.add(best_idx)


def test_find_candidates_flux_scaling_and_dynamic_range(
    make_tabular_survey: Callable[..., SurveyInfo],
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Candidate positions and draw keys are invariant to 1e6x flux scaling and 1e8:10 dynamic range."""
    cx1, cy1, cf1 = find_gaussian_candidates(
        [-1.5, 1.5, 0.0], [0.0, 0.0, 1.8], [100.0, 150.0, 80.0], sigma=0.4
    )
    cx2, cy2, cf2 = find_gaussian_candidates([-1.5, 1.5, 0.0], [0.0, 0.0, 1.8], [1e8, 1.5e8, 8e7], sigma=0.4)
    assert np.array_equal(cx1, cx2)
    assert np.array_equal(cy1, cy2)
    assert np.allclose(cf2, 1e6 * cf1, rtol=1e-12)

    # Exact cell-boundary rescaling regression: equal emitters at [-0.25, 1.75] have midpoint 0.75.
    cx_a, cy_a, _ = find_gaussian_candidates([-0.25, 1.75], [0.0, 0.0], [1.0, 1.0], sigma=1.0)
    cx_b, cy_b, _ = find_gaussian_candidates([-0.25, 1.75], [0.0, 0.0], [1e6, 1e6], sigma=1.0)
    assert np.array_equal(cx_a, cx_b)
    assert np.array_equal(cy_a, cy_b)
    assert float(cx_a[0]) == 0.75

    # Full-stage sky-projection rescaling check (100 vs 1e8) keeps identical discrete draw keys.
    info = make_tabular_survey(survey_name="scale_test")
    c_lo = run_tabular_stages(
        info,
        [(179.99999, -0.00001, 100.0), (180.00001, 0.00001, 100.0)],
        [GaussianCandidates()],
        capture_product="candidates",
    )
    c_hi = run_tabular_stages(
        info,
        [(179.99999, -0.00001, 1e8), (180.00001, 0.00001, 1e8)],
        [GaussianCandidates()],
        capture_product="candidates",
    )
    assert np.array_equal(c_lo["_draw_cell_i"].to_numpy(), c_hi["_draw_cell_i"].to_numpy())
    assert np.array_equal(c_lo["_draw_cell_j"].to_numpy(), c_hi["_draw_cell_j"].to_numpy())
    assert np.array_equal(c_lo["_draw_slot"].to_numpy(), c_hi["_draw_slot"].to_numpy())

    # Extreme brightness ratio 1e8 vs 10 at 3.5*sigma: faint wing is swallowed -> 1 peak at origin.
    cx, cy, cf = find_gaussian_candidates([0.0, 3.5], [0.0, 0.0], [1e8, 10.0], sigma=1.0)
    assert len(cx) == 1
    assert abs(cx[0]) < 1e-6 and abs(cy[0]) < 1e-12


def test_gaussian_candidates_stage_pointing_cell_and_min_snr_slot_invariance(
    simple_survey_info: SurveyInfo,
    run_tabular_stages: Callable[..., pd.DataFrame],
) -> None:
    """Stage computes exact pointing cells, skips zero-flux visits, and preserves slots across min_snr."""
    obs_idx = 0
    idx0 = np.array([obs_idx], dtype=np.int64)
    ra0 = float(simple_survey_info.obstable.get_value_per_row("ra", indices=idx0)[0])
    dec0 = float(simple_survey_info.obstable.get_value_per_row("dec", indices=idx0)[0])
    sigma = float(compute_psf_sigma(simple_survey_info.obstable, idx0)[0])
    sampler = KeyedSampler(seed=7, survey_name="test_survey", obstable=simple_survey_info.obstable)

    # Exact pointing: cell must be (0, 0), matching KeyedSampler.sky_to_cell bit-for-bit.
    cands_pt = run_tabular_stages(
        simple_survey_info, [(ra0, dec0, 100.0)], [GaussianCandidates()], capture_product="candidates"
    )
    assert len(cands_pt) == 1
    ci_ref, cj_ref = sampler.sky_to_cell(ra0, dec0, obs_idx)
    assert int(cands_pt["_draw_cell_i"].iloc[0]) == int(ci_ref) == 0
    assert int(cands_pt["_draw_cell_j"].iloc[0]) == int(cj_ref) == 0
    assert int(cands_pt["_draw_slot"].iloc[0]) == 0
    assert math.isclose(float(cands_pt["snr_perfect"].iloc[0]), 10.0, rel_tol=1e-12)

    # Zero-flux visit produces 0 candidates.
    cands_zero = run_tabular_stages(
        simple_survey_info, [(ra0, dec0, 0.0)], [GaussianCandidates()], capture_product="candidates"
    )
    assert len(cands_zero) == 0

    # Slightly unequal near-bifurcation pair translated inside cell (0, 0):
    # cell width = 0.75 * sigma; center at (0.375*sigma, 0.375*sigma), sep = 2.85*sigma.
    center_x = 0.5 * LATTICE_SPACING_SIGMA * sigma
    center_y = 0.5 * LATTICE_SPACING_SIGMA * sigma
    sep = 2.85 * sigma
    # Put brighter component at larger x so brighter peak gets slot 1 while fainter gets slot 0.
    x_pts = np.array([center_x - 0.5 * sep, center_x + 0.5 * sep], dtype=np.float64)
    y_pts = np.array([center_y, center_y], dtype=np.float64)
    ra_pts, dec_pts = sampler.tangent_to_sky(x_pts, y_pts, obs_idx)

    specs = [(float(ra_pts[0]), float(dec_pts[0]), 40.0), (float(ra_pts[1]), float(dec_pts[1]), 40.1)]
    cands_all = run_tabular_stages(
        simple_survey_info, specs, [GaussianCandidates(min_snr=None)], capture_product="candidates"
    )
    assert len(cands_all) == 2
    assert cands_all["_draw_cell_i"].nunique() == 1
    assert cands_all["_draw_cell_j"].nunique() == 1
    # Row 0 is sorted by highest snr_perfect (brighter right peak -> slot 1).
    bright_snr = float(cands_all["snr_perfect"].iloc[0])
    faint_snr = float(cands_all["snr_perfect"].iloc[1])
    assert bright_snr > faint_snr
    assert int(cands_all["_draw_slot"].iloc[0]) == 1
    assert int(cands_all["_draw_slot"].iloc[1]) == 0

    # Filtering with min_snr between faint_snr and bright_snr keeps the brighter peak with slot == 1.
    cutoff = 0.5 * (bright_snr + faint_snr)
    cands_cut = run_tabular_stages(
        simple_survey_info, specs, [GaussianCandidates(min_snr=cutoff)], capture_product="candidates"
    )
    assert len(cands_cut) == 1
    assert int(cands_cut["_draw_cell_i"].iloc[0]) == int(cands_all["_draw_cell_i"].iloc[0])
    assert int(cands_cut["_draw_cell_j"].iloc[0]) == int(cands_all["_draw_cell_j"].iloc[0])
    assert int(cands_cut["_draw_slot"].iloc[0]) == 1

    # Wraparound (obs_idx=1) and both near-pole visits (obs_idx=3: +89 deg, obs_idx=4: -89 deg) match tangent.
    for oidx in (1, 3, 4):
        sig_v = float(compute_psf_sigma(simple_survey_info.obstable, np.array([oidx]))[0])
        r_v, d_v = sampler.tangent_to_sky(np.array([-1.5 * sig_v, 1.5 * sig_v]), np.array([0.0, 0.0]), oidx)
        cands_sky = run_tabular_stages(
            simple_survey_info,
            [(float(r_v[0]), float(d_v[0]), 100.0), (float(r_v[1]), float(d_v[1]), 100.0)],
            [GaussianCandidates()],
            capture_product="candidates",
            obs_idx=oidx,
        )
        assert len(cands_sky) == 2
        assert np.allclose(cands_sky["snr_perfect"].to_numpy(), cands_sky["snr_perfect"].iloc[0], rtol=1e-10)
