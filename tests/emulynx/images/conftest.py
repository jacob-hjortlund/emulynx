"""Shared pytest fixtures for image-domain unit and oracle tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _image_fixtures import (
    FakeStaticLightPlane as FakeStaticLightPlane,
)
from _image_fixtures import (
    make_gaussian_galaxy as make_gaussian_galaxy,
)
from _image_fixtures import (
    pa_diff_deg as pa_diff_deg,
)
from _image_fixtures import (
    read_product as read_product,
)
from _image_fixtures import (
    write_product as write_product,
)
from _image_fixtures import (
    zero_science_noise as zero_science_noise,
)
from _psf_fixtures import (
    DipolePSFModel as DipolePSFModel,
)
from _psf_fixtures import (
    EllipticalPSFModel as EllipticalPSFModel,
)
from _psf_fixtures import (
    NoisyEstimatedPSFModel as NoisyEstimatedPSFModel,
)
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx import GaussianPSFModel, VisitContext
from emulynx.images import SceneGrid
from emulynx.images.psf import render_native_psf_stamp
from emulynx.stages import Stage
from emulynx.workspace import Workspace


class SpyEstimatedPSFModel(GaussianPSFModel):
    """Gaussian PSF wrapper recording accesses to ``.estimated``."""

    def __init__(self, obs: Any, calls: list[str]) -> None:
        super().__init__(obs)
        self._calls = calls

    @property
    def estimated(self) -> GaussianPSFModel:
        """Record ``'psf.estimated'`` access before returning ``self``."""
        self._calls.append("psf.estimated")
        return self


def set_visit(work: Workspace, obs_idx: int) -> None:
    """Activate ``VisitContext`` for ``obs_idx`` on ``work``."""
    obs = work.survey_info.obstable
    raw_ps = obs["pixel_scale"]
    ps = float(raw_ps) if isinstance(raw_ps, int | float | np.floating) else float(raw_ps.iloc[obs_idx])
    rot = float(obs["rotation"].iloc[obs_idx]) if "rotation" in obs else 0.0
    mjd, flt = float(obs["time"].iloc[obs_idx]), str(obs["filter"].iloc[obs_idx])
    work._set_visit(VisitContext(obs_idx, mjd, flt, ps, rot, None, None))


def register_spy_producer(
    work: Workspace, name: str, *, stage_index: int, calls: list[str], value: Any = None
) -> None:
    """Register a visit-scoped ``on_demand`` spy producer recording reads of ``name``."""

    class _SpyStage(Stage):
        scope, on_demand, writes = "visit", True, (name,)

        def run(self, w: Workspace) -> None:
            calls.append(name)
            w[name] = value

    w_set = frozenset({name})
    work._register_on_demand(
        name,
        stage_index=stage_index,
        stage=_SpyStage(),
        reads=frozenset(),
        writes=w_set,
        nested_specs={},
        scope="visit",
    )


def make_visit_context(obs_idx: int, mjd: float, band: str, *, pixel_scale: float = 0.2) -> VisitContext:
    """Build a minimal north-up ``VisitContext`` for template tests."""
    return VisitContext(
        obs_idx=obs_idx,
        mjd=mjd,
        filter=band,
        pixel_scale=pixel_scale,
        rotation=0.0,
        psf_sigma=None,
        sigma_f=None,
    )


def make_survey_from_obstable(obstable: ObsTable, *, survey_name: str = "none") -> SurveyInfo:
    """Build a lightweight unvalidated ``SurveyInfo`` wrapping ``obstable``."""
    return SurveyInfo(obstable, passbands=None, noise_model=None, survey_name=survey_name, validate=False)


def make_diagnostic_objects_frame(
    scene_id: int,
    ra: float,
    dec: float,
    **extra: Any,
) -> pd.DataFrame:
    """Build a single-row diagnostic ``objects`` DataFrame with standard typed core columns."""
    cols: dict[str, Any] = {
        "scene_id": np.array([scene_id], dtype=np.int64),
        "local_object_id": np.array([0], dtype=np.int64),
        "ra": np.array([ra], dtype=np.float64),
        "dec": np.array([dec], dtype=np.float64),
        "ra_err": np.array([0.0], dtype=np.float64),
        "dec_err": np.array([0.0], dtype=np.float64),
        "n_detections": np.array([0], dtype=np.int64),
        "first_mjd": np.array([60000.0], dtype=np.float64),
        "last_mjd": np.array([60000.0], dtype=np.float64),
    }
    for name, val in extra.items():
        if isinstance(val, str):
            cols[name] = pd.Series([val], dtype=pd.StringDtype())
        elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            cols[name] = np.array([val], dtype=np.int64)
        elif isinstance(val, (float, np.floating)):
            cols[name] = np.array([val], dtype=np.float64)
        else:
            cols[name] = val
    return pd.DataFrame(cols)


def eval_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless unit-variance Gaussian radial profile ``exp(-0.5 * u^2)``."""
    return np.asarray(np.exp(-0.5 * u * u), dtype=np.float64)


def _make_seeing_obstable(
    seeing: float = 0.8, *, pixel_scale: float = 0.2, rotation_deg: float = 0.0
) -> ObsTable:
    """Build a single-visit ObsTable with seeing, pixel scale, and optional rotation."""
    cols: dict[str, list[Any]] = {
        "ra": [180.0],
        "dec": [0.0],
        "time": [60000.0],
        "filter": ["r"],
        "seeing": [seeing],
    }
    if rotation_deg != 0.0:
        cols["rotation"] = [rotation_deg]
    return ObsTable(pd.DataFrame(cols), pixel_scale=pixel_scale, survey_name="psf_test_survey")


def make_noise_obstable(
    n_visits: int | None = None,
    *,
    ra: float | Sequence[float] = 180.0,
    dec: float | Sequence[float] = 0.0,
    seeing: float | Sequence[float] = 0.8,
    times: float | Sequence[float] | None = None,
    rotation: float | Sequence[float] | None = None,
    pixel_scale: float | Sequence[float] = 0.2,
    zp: float = 2.0,
    sky_bg_e: float = 100.0,
    read_noise: float = 5.0,
    dark_current: float = 0.05,
    survey_name: str = "img_test",
) -> ObsTable:
    """Build an ``ObsTable`` with pixel-variance and PSF metadata for image tests."""
    n = n_visits or max(
        (len(v) for v in (ra, dec, seeing, times, rotation, pixel_scale) if isinstance(v, Sequence)),
        default=1,
    )

    def _col(val: float | Sequence[float]) -> np.ndarray:
        return (
            np.asarray(val, dtype=np.float64)
            if isinstance(val, Sequence)
            else np.full(n, val, dtype=np.float64)
        )

    seeing_arr = _col(seeing)
    data: dict[str, Any] = {
        "ra": _col(ra),
        "dec": _col(dec),
        "time": 60000.0 + np.arange(n, dtype=np.float64) if times is None else _col(times),
        "filter": ["r"] * n,
        "seeing": seeing_arr,
    }
    if rotation is not None:
        data["rotation"] = _col(rotation)
    scale_val: float | np.ndarray = _col(pixel_scale) if isinstance(pixel_scale, Sequence) else pixel_scale
    data["psf_footprint"] = GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / scale_val) ** 2
    if isinstance(pixel_scale, Sequence):
        data["pixel_scale"] = scale_val
    return ObsTable(
        pd.DataFrame(data),
        **({} if isinstance(pixel_scale, Sequence) else {"pixel_scale": pixel_scale}),
        zp=zp,
        sky_bg_e=sky_bg_e,
        read_noise=read_noise,
        dark_current=dark_current,
        exptime=30.0,
        nexposure=1,
        zp_err_mag=0.0,
        survey_name=survey_name,
        radius=1.75,
    )


def _render_gaussian_psf(seeing_arcsec: float, *, pixel_scale: float = 0.2) -> np.ndarray:
    """Render a native pixel-convolved circular Gaussian PSF stamp for ``seeing_arcsec``."""
    return render_native_psf_stamp(
        GaussianPSFModel(_make_seeing_obstable(seeing_arcsec, pixel_scale=pixel_scale)),
        0,
        pixel_scale,
    )


def _make_scene_grid(
    ny: int, nx: int, *, oversampling: int = 2, native_pixel_scale: float = 0.2
) -> SceneGrid:
    """Build a centered even-sized SceneGrid for FFT PSF tests."""
    return SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_pixel_scale,
        oversampling=oversampling,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=0,
    )


def _assert_zero_shift_fft(
    psf_fft: np.ndarray,
    grid: SceneGrid,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """Assert read-only complex128 unit-DC zero-shift FFT across impulse positions."""
    assert psf_fft.dtype == np.complex128
    assert psf_fft.shape == (grid.ny, grid.nx // 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert float(np.max(np.abs(psf_fft.imag))) < 1e-12
    for j0, i0 in impulses:
        delta = np.zeros(grid.shape, dtype=np.float64)
        delta[j0, i0] = 1.0
        conv = np.fft.irfft2(np.fft.rfft2(delta) * psf_fft, s=grid.shape)
        assert np.unravel_index(int(np.argmax(conv)), conv.shape) == (j0, i0)
        assert float(conv.sum()) == pytest.approx(1.0, abs=1e-12)
        dj = (np.arange(grid.ny, dtype=np.float64) - j0 + grid.ny // 2) % grid.ny - grid.ny // 2
        di = (np.arange(grid.nx, dtype=np.float64) - i0 + grid.nx // 2) % grid.nx - grid.nx // 2
        assert abs(float(np.sum(conv * dj[:, None]))) < 1e-12
        assert abs(float(np.sum(conv * di[None, :]))) < 1e-12


@pytest.fixture
def make_seeing_obstable() -> Callable[..., ObsTable]:
    """Return a helper building a single-visit seeing-backed ``ObsTable``."""
    return _make_seeing_obstable


@pytest.fixture
def make_scene_grid() -> Callable[..., SceneGrid]:
    """Return a helper building a centered even-sized ``SceneGrid`` for FFT PSF tests."""
    return _make_scene_grid


@pytest.fixture
def assert_zero_shift_fft() -> Callable[..., None]:
    """Return an assertion helper checking unit-DC zero-shift FFT behavior."""
    return _assert_zero_shift_fft
