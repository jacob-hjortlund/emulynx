"""Unit, analytical oracle, Gaussian blending, and Rule-6 tests for LSST Extendedness."""

from __future__ import annotations

import math
import pickle
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame

from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError, PipelineOrderError
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import MeasurementStage
from emulynx.surveys.lsst import Extendedness
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianMeasurement
from emulynx.workspace import ColumnSpec, VisitContext, Workspace


def _analytic_extendedness(
    ixx: float,
    iyy: float,
    ixx_psf: float,
    iyy_psf: float,
    *,
    pixel_scale: float,
    exponent: float = 0.5,
) -> float:
    """Compute scalar LSST size-based extendedness in ``pixel^2`` for test oracles."""
    inv_ps2 = 1.0 / (pixel_scale * pixel_scale)
    t_obj = (ixx + iyy) * inv_ps2
    t_psf = (ixx_psf + iyy_psf) * inv_ps2
    chi = (t_obj - t_psf) / (t_psf**exponent)
    return -math.expm1(-0.5 * chi * chi)


def test_extendedness_init_validation_and_pickle() -> None:
    """Extendedness validates exponent, exposes declarations/read-only property, and pickles cleanly."""
    stage = Extendedness()
    assert isinstance(stage, MeasurementStage)
    assert stage.exponent == 0.5
    assert stage.reads == ("detections",)
    assert stage.writes == ("detections",)
    assert stage.provides_columns == {}
    assert stage.reads_columns == {"detections": ("ixx", "iyy", "ixx_psf", "iyy_psf")}
    assert stage.columns == (ColumnSpec("extendedness", "detection", np.float64),)

    with pytest.raises(AttributeError):
        stage.exponent = 1.0  # type: ignore[misc]

    for valid_exp in (1.0, -0.5, 0.0, 2, np.float64(0.75)):
        custom = Extendedness(exponent=valid_exp)
        assert custom.exponent == float(valid_exp)
        rt = pickle.loads(pickle.dumps(custom))
        assert isinstance(rt, Extendedness)
        assert rt.exponent == custom.exponent

    for bad_exp in (True, False, np.bool_(True), float("nan"), math.inf, -math.inf, "0.5", None):
        with pytest.raises(ValueError, match="exponent"):
            Extendedness(exponent=bad_exp)  # type: ignore[arg-type]


def test_extendedness_scale_symmetry_and_nonfinite_quiet(
    simple_survey_info: SurveyInfo,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_lsst_visit: Callable[..., VisitContext],
    make_lsst_detections: Callable[..., pd.DataFrame],
) -> None:
    """Extendedness obeys pixel^2 scaling, symmetry around T_psf, quiet NaN rules, and CoW isolation."""
    # (a) Analytical oracle across pixel_scale=0.2 vs 0.4: non-invariant for exponent=0.5, invariant for 1.0.
    ixx_vals = [0.16, 0.20, 0.30, 0.12]
    iyy_vals = [0.16, 0.24, 0.22, 0.12]
    ixx_psf = [0.16, 0.16, 0.16, 0.16]
    iyy_psf = [0.16, 0.16, 0.16, 0.16]
    # Row 0: T == T_psf (0.32 vs 0.32 -> exact 0.0).
    # Row 1: T = 0.44 (+0.12 above T_psf); Row 3: T = 0.24 (-0.08 below T_psf).
    # Add mirrored row 4 at T = 0.32 + 0.08 = 0.40 to test exact symmetry with row 3.
    ixx_vals.append(0.20)
    iyy_vals.append(0.20)
    ixx_psf.append(0.16)
    iyy_psf.append(0.16)

    base_det = make_lsst_detections(
        [10.0] * 5,
        [0.0] * 5,
        extra={
            "ixx": ixx_vals,
            "iyy": iyy_vals,
            "ixx_psf": ixx_psf,
            "iyy_psf": iyy_psf,
        },
        index=[11, 27, 42, 55, 68],
    )

    def _run_ext(
        stage: Extendedness, det: pd.DataFrame | None, *, pixel_scale: float = 0.2
    ) -> pd.DataFrame | None:
        work = make_workspace(
            survey_info=simple_survey_info,
            visit=make_lsst_visit(obs_idx=0, mjd=60000.0, pixel_scale=pixel_scale),
            seed=31,
        )
        work._products["detections"] = det
        run_stage_in_workspace(work, stage, 1)
        return work._get_internal("detections")

    out_02_half = _run_ext(Extendedness(exponent=0.5), base_det, pixel_scale=0.2)
    out_04_half = _run_ext(Extendedness(exponent=0.5), base_det, pixel_scale=0.4)
    out_02_one = _run_ext(Extendedness(exponent=1.0), base_det, pixel_scale=0.2)
    out_04_one = _run_ext(Extendedness(exponent=1.0), base_det, pixel_scale=0.4)
    assert out_02_half is not None and out_04_half is not None
    assert out_02_one is not None and out_04_one is not None

    assert list(out_02_half.index) == [11, 27, 42, 55, 68]
    assert out_02_half["extendedness"].dtype == np.float64

    for row_i in range(5):
        exp_02 = _analytic_extendedness(
            ixx_vals[row_i], iyy_vals[row_i], ixx_psf[row_i], iyy_psf[row_i], pixel_scale=0.2, exponent=0.5
        )
        exp_04 = _analytic_extendedness(
            ixx_vals[row_i], iyy_vals[row_i], ixx_psf[row_i], iyy_psf[row_i], pixel_scale=0.4, exponent=0.5
        )
        exp_one = _analytic_extendedness(
            ixx_vals[row_i], iyy_vals[row_i], ixx_psf[row_i], iyy_psf[row_i], pixel_scale=0.2, exponent=1.0
        )
        assert float(out_02_half["extendedness"].iloc[row_i]) == pytest.approx(exp_02, rel=1e-12, abs=1e-12)
        assert float(out_04_half["extendedness"].iloc[row_i]) == pytest.approx(exp_04, rel=1e-12, abs=1e-12)
        assert float(out_02_one["extendedness"].iloc[row_i]) == pytest.approx(exp_one, rel=1e-12, abs=1e-12)
        assert float(out_04_one["extendedness"].iloc[row_i]) == pytest.approx(exp_one, rel=1e-12, abs=1e-12)

    assert float(out_02_half["extendedness"].iloc[0]) == 0.0
    # Non-invariance for exponent=0.5 (finer pixels -> larger T_psf in px^2 -> larger chi^2 -> higher ext).
    assert float(out_02_half["extendedness"].iloc[1]) > float(out_04_half["extendedness"].iloc[1])
    # Exact scale invariance for exponent=1.0.
    np.testing.assert_allclose(
        out_02_one["extendedness"].to_numpy(),
        out_04_one["extendedness"].to_numpy(),
        rtol=1e-14,
        atol=1e-14,
    )
    # Symmetry around T = T_psf: T < T_psf (row 3) is strictly positive and equals mirrored T > T_psf (row 4).
    assert float(out_02_half["extendedness"].iloc[3]) > 0.0
    assert float(out_02_half["extendedness"].iloc[3]) == pytest.approx(
        float(out_02_half["extendedness"].iloc[4]), rel=1e-14, abs=1e-14
    )

    # (b) Quiet non-finite, opposite-sign infinity, nullable pd.NA, and T_psf <= 0 handling.
    bad_det = make_lsst_detections(
        [10.0] * 10,
        [0.0] * 10,
        extra={
            "ixx": pd.array(
                [0.24, math.nan, 0.24, math.inf, -math.inf, math.inf, 0.24, 0.24, 0.24, pd.NA],
                dtype=pd.Float64Dtype(),
            ),
            "iyy": pd.array(
                [0.24, 0.24, math.nan, 0.24, 0.24, -math.inf, 0.24, 0.24, 0.24, 0.24],
                dtype=pd.Float64Dtype(),
            ),
            "ixx_psf": pd.array(
                [0.16, 0.16, 0.16, 0.16, 0.16, 0.16, math.inf, 0.0, -0.1, 0.16],
                dtype=pd.Float64Dtype(),
            ),
            "iyy_psf": pd.array(
                [0.16, 0.16, 0.16, 0.16, 0.16, 0.16, -math.inf, 0.0, -0.2, 0.16],
                dtype=pd.Float64Dtype(),
            ),
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_bad = _run_ext(Extendedness(), bad_det, pixel_scale=0.2)
    assert caught == [], f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert out_bad is not None
    assert float(out_bad["extendedness"].iloc[0]) == pytest.approx(
        _analytic_extendedness(0.24, 0.24, 0.16, 0.16, pixel_scale=0.2), rel=1e-12
    )
    assert bool(np.all(np.isnan(out_bad["extendedness"].iloc[1:].to_numpy(dtype=np.float64))))
    for single_bad in (bad_det.iloc[[1]], bad_det.iloc[[7]]):
        out_single = _run_ext(Extendedness(), single_bad, pixel_scale=0.2)
        assert out_single is not None and math.isnan(float(out_single["extendedness"].iloc[0]))

    # (c) Empty detections, None detections, missing visit, and invalid detections type.
    empty_det = base_det.iloc[:0].copy()
    out_empty = _run_ext(Extendedness(), empty_det, pixel_scale=0.2)
    assert out_empty is not None and len(out_empty) == 0
    assert "extendedness" in out_empty.columns and out_empty["extendedness"].dtype == np.float64

    assert _run_ext(Extendedness(), None, pixel_scale=0.2) is None

    work_no_visit = make_workspace(survey_info=simple_survey_info, visit=None)
    work_no_visit._products["detections"] = base_det
    with pytest.raises(CompatibilityError, match="visit"):
        run_stage_in_workspace(work_no_visit, Extendedness(), 1)

    work_bad_det = make_workspace(survey_info=simple_survey_info, visit=make_lsst_visit())
    work_bad_det._products["detections"] = []
    with pytest.raises(TypeError, match="DataFrame"):
        run_stage_in_workspace(work_bad_det, Extendedness(), 1)

    # (d) Buffer isolation under both CoW=0 and CoW=1 via actual bidirectional mutation.
    det_in = base_det.copy(deep=True)
    det_in_snap = det_in.copy(deep=True)
    det_out = _run_ext(Extendedness(), det_in, pixel_scale=0.2)
    assert det_out is not None
    det_out_snap = det_out.copy(deep=True)

    det_out.loc[11, "ixx"] = -999.0
    pd.testing.assert_frame_equal(det_in, det_in_snap, check_exact=True)

    det_in.loc[27, "ixx"] = 777.0
    assert float(det_out.loc[27, "ixx"]) == float(det_out_snap.loc[27, "ixx"])


@pytest.mark.parametrize(
    ("sep_fwhm", "expected", "abs_tol"),
    [
        (0.0, 0.0, 1e-12),
        (0.6, 0.349, 0.01),
        (0.8, 0.815, 0.01),
        (1.0, 0.993, 0.01),
    ],
)
def test_extendedness_gaussian_blending_toy_oracles(
    sep_fwhm: float,
    expected: float,
    abs_tol: float,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., NestedFrame],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Noise-free 1\" seeing (0.2\"/px) equal-flux pairs match Gaussian blending extendedness oracles."""
    # Effectively noise-free flux/noise ratio (SNR ~ 1e13) isolates pure adaptive-moment blending.
    survey = make_survey_info(
        "lsst_ext_toy",
        times=(60000.0,),
        filters=("r",),
        seeing=1.0,
        pixel_scale=0.2,
        noise_err=1e-3,
    )
    if sep_fwhm == 0.0:
        rows = [comp_row(0, 180.0, 0.0, [obs_dict(0, 60000.0, 1e10, "r")])]
    else:
        half_deg = (0.5 * sep_fwhm) / 3600.0
        rows = [
            comp_row(0, 180.0 - half_deg, 0.0, [obs_dict(0, 60000.0, 1e10, "r")]),
            comp_row(1, 180.0 + half_deg, 0.0, [obs_dict(0, 60000.0, 1e10, "r")]),
        ]
    nf = make_nested_frame(rows)
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(10.0),
            GaussianCandidates(),
            GaussianDetection(deblend=False),
            GaussianMeasurement(),
            Extendedness(),
        ],
        stamp_size=51,
    )
    out = emulate_products({"SNIa": nf}, survey, emulators={"lsst_ext_toy": emu}, rng=7, progress_bar=False)[
        "lsst_ext_toy"
    ]
    assert len(out) == 1
    lc = out["lightcurve"].iloc[0]
    assert len(lc) == 1
    assert float(lc["extendedness"].iloc[0]) == pytest.approx(expected, abs=abs_tol)


def test_extendedness_rule6_pipeline_ordering() -> None:
    """PipelineEmulator accepts Extendedness after GaussianMeasurement and rejects it before measurement."""
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(10.0),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
            Extendedness(),
        ],
        stamp_size=51,
    )
    assert ColumnSpec("extendedness", "detection", np.float64) in emu.declared_columns

    with pytest.raises(PipelineOrderError, match=r"Extendedness.*ixx"):
        PipelineEmulator(
            [
                FriendsOfFriendsScenes(10.0),
                GaussianCandidates(),
                GaussianDetection(),
                Extendedness(),
                GaussianMeasurement(),
            ],
            stamp_size=51,
        )
