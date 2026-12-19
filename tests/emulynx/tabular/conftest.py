"""Shared pytest fixtures for tabular stage unit and oracle tests."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel, FluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from nested_pandas import NestedFrame
from numpy.typing import NDArray

from emulynx.components import ComponentTable, build_component_table
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler
from emulynx.stages import DetectionStage, SceneStage, Stage
from emulynx.workspace import Workspace


def _build_passbands(filters: Sequence[str] = ("g", "r", "i", "z"), *, survey: str = "test") -> PassbandGroup:
    """Create lightweight top-hat passbands for tabular stage tests."""
    return PassbandGroup(
        [
            Passband(
                np.array([[4000.0 + i * 1000.0, 1.0], [5000.0 + i * 1000.0, 1.0]]),
                survey=survey,
                filter_name=f,
            )
            for i, f in enumerate(filters)
        ]
    )


@pytest.fixture
def make_passbands() -> Callable[..., PassbandGroup]:
    """Return a factory creating lightweight top-hat ``PassbandGroup`` objects."""
    return _build_passbands


@pytest.fixture
def make_tabular_survey() -> Callable[..., SurveyInfo]:
    """Return a factory building synthetic photometric ``SurveyInfo`` objects for tabular tests."""

    def _factory(
        *,
        seeing: float | Sequence[float] = 0.8,
        pixel_scale: float = 0.2,
        noise_model: FluxNoiseModel | None = None,
        noise_level: float = 10.0,
        filters: Sequence[str] = ("r",),
        n_visits: int = 1,
        rotation: float = 0.0,
        ra_pointing: float = 180.0,
        dec_pointing: float = 0.0,
        survey_name: str = "tab_test",
        include_poisson_cols: bool = False,
    ) -> SurveyInfo:
        seeing_arr = (
            np.full(n_visits, float(seeing), dtype=np.float64)
            if isinstance(seeing, int | float)
            else np.asarray(seeing, dtype=np.float64)
        )
        n_v = seeing_arr.size
        psf_footprint = GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / pixel_scale) ** 2
        filt_list = [filters[i % len(filters)] for i in range(n_v)]
        data: dict[str, Any] = {
            "ra": np.full(n_v, ra_pointing, dtype=np.float64),
            "dec": np.full(n_v, dec_pointing, dtype=np.float64),
            "time": 60000.0 + np.arange(n_v, dtype=np.float64),
            "filter": filt_list,
            "seeing": seeing_arr,
            "psf_footprint": psf_footprint,
            "rotation": np.full(n_v, rotation, dtype=np.float64),
        }
        if include_poisson_cols:
            data.update(
                {
                    "exptime": np.full(n_v, 30.0, dtype=np.float64),
                    "sky_bg_e": np.full(n_v, 500.0, dtype=np.float64),
                    "zp": np.full(n_v, 0.1, dtype=np.float64),
                    "read_noise": np.full(n_v, 5.0, dtype=np.float64),
                    "dark_current": np.full(n_v, 0.01, dtype=np.float64),
                    "five_sigma_depth": np.full(n_v, 24.5, dtype=np.float64),
                }
            )
        obstable = ObsTable(pd.DataFrame(data), pixel_scale=pixel_scale, survey_name=survey_name)
        nm = ConstantFluxNoiseModel(noise_level) if noise_model is None else noise_model
        return SurveyInfo(
            obstable=obstable,
            passbands=_build_passbands(tuple(dict.fromkeys(filters)), survey=survey_name),
            noise_model=nm,
            survey_name=survey_name,
        )

    return _factory


def _make_isolated_tangent_grid(
    n: int, step_arcsec: float, *, n_side: int | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build ``n`` tangent-plane coordinates on a centered square grid spaced by ``step_arcsec``."""
    side = math.ceil(math.sqrt(n)) if n_side is None else n_side
    axis = (np.arange(side, dtype=np.float64) - float(side // 2)) * step_arcsec
    xx, yy = np.meshgrid(axis, axis)
    return xx.ravel()[:n], yy.ravel()[:n]


@pytest.fixture
def make_isolated_tangent_grid() -> Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Return a helper building ``n`` isolated tangent-plane coordinates on a square grid."""
    return _make_isolated_tangent_grid


def _build_single_visit_component_table(
    survey_info: SurveyInfo,
    comp_specs: Sequence[tuple[float, float, float]],
    *,
    obs_idx: int = 0,
) -> ComponentTable:
    """Build a single-visit ``ComponentTable`` via vectorized ``NestedFrame`` construction."""
    idx_arr = np.array([obs_idx], dtype=np.int64)
    mjd = float(survey_info.obstable.get_value_per_row("time", indices=idx_arr)[0])
    band = str(survey_info.obstable.get_value_per_row("filter", indices=idx_arr)[0])
    n_comp = len(comp_specs)
    frame_index = pd.RangeIndex(n_comp)
    if n_comp > 0:
        spec_arr = np.asarray(comp_specs, dtype=np.float64)
        ra_arr = spec_arr[:, 0]
        dec_arr = spec_arr[:, 1]
        flux_arr = spec_arr[:, 2]
    else:
        ra_arr = np.empty(0, dtype=np.float64)
        dec_arr = np.empty(0, dtype=np.float64)
        flux_arr = np.empty(0, dtype=np.float64)
    nf = NestedFrame(
        {
            "id": pd.Series(np.arange(n_comp, dtype=np.int64), dtype=pd.Int64Dtype(), index=frame_index),
            "ra": pd.Series(ra_arr, dtype=np.float64, index=frame_index),
            "dec": pd.Series(dec_arr, dtype=np.float64, index=frame_index),
        },
        index=frame_index,
    )
    lc_df = pd.DataFrame(
        {
            "mjd": pd.Series(np.full(n_comp, mjd, dtype=np.float64), index=frame_index),
            "filter": pd.Series([band] * n_comp, dtype=pd.StringDtype(), index=frame_index),
            "flux_perfect": pd.Series(flux_arr, dtype=np.float64, index=frame_index),
            "survey_idx": pd.Series(
                np.zeros(n_comp, dtype=np.int64), dtype=pd.Int64Dtype(), index=frame_index
            ),
            "obs_idx": pd.Series(
                np.full(n_comp, obs_idx, dtype=np.int64), dtype=pd.Int64Dtype(), index=frame_index
            ),
        },
        index=frame_index,
    )
    nf = nf.join_nested(lc_df, "lightcurve")
    return build_component_table({"SN": nf}, survey_idx=0)


@pytest.fixture
def make_tabular_components() -> Callable[..., ComponentTable]:
    """Return a helper building a single-visit ``ComponentTable`` via ``build_component_table``."""
    return _build_single_visit_component_table


@pytest.fixture
def run_tabular_stages() -> Callable[..., pd.DataFrame]:
    """Return a helper running tabular stages on one synthetic visit and capturing a product."""

    def _runner(
        survey_info: SurveyInfo,
        comp_specs: Sequence[tuple[float, float, float]],
        stages: Sequence[Stage],
        *,
        capture_product: str = "detections",
        diff_noise_factor: float | Mapping[str, float] = 1.0,
        obs_idx: int = 0,
        seed: int = 42,
    ) -> pd.DataFrame:
        comp_table = _build_single_visit_component_table(survey_info, comp_specs, obs_idx=obs_idx)
        captured: list[pd.DataFrame] = []

        class _CaptureProduct(Stage):
            scope = "visit"
            reads = (capture_product,)
            writes = ()

            def run(self, work: Workspace) -> None:
                captured.append(work[capture_product].copy(deep=True))

        emu = PipelineEmulator(
            [SceneStage(), *stages, _CaptureProduct()],
            stamp_size=51,
            diff_noise_factor=diff_noise_factor,
        )
        emu.check_compatibility(survey_info)
        sampler = KeyedSampler(seed=seed, survey_name=survey_info.survey_name, obstable=survey_info.obstable)
        emu.run_scene(comp_table, scene_id=0, region=(0, 0), survey_info=survey_info, sampler=sampler)
        assert len(captured) == 1
        return captured[0]

    return _runner


@pytest.fixture
def make_fixed_detections() -> Callable[..., DetectionStage]:
    """Return a factory creating a keyless fixed-position ``DetectionStage`` for measurement oracles."""

    def _factory(
        ra_arr: NDArray[np.float64],
        dec_arr: NDArray[np.float64],
        *,
        snr: float = 25.0,
    ) -> DetectionStage:
        class _FixedDetections(DetectionStage):
            def run(self, work: Workspace) -> None:
                n = ra_arr.size
                work["detections"] = pd.DataFrame(
                    {
                        "scene_id": np.zeros(n, dtype=np.int64),
                        "obs_idx": np.zeros(n, dtype=np.int64),
                        "ra": ra_arr.copy(),
                        "dec": dec_arr.copy(),
                        "snr": np.full(n, snr, dtype=np.float64),
                    }
                )

        return _FixedDetections()

    return _factory
