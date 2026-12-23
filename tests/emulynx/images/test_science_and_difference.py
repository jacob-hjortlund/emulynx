"""Unit tests for the survey-neutral ``emulynx.images.ScienceAndDifference`` stage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from scipy.signal import fftconvolve

import emulynx.images._science as _science_mod
import emulynx.images.science_and_difference as _sci_stage_mod
from emulynx import GaussianPSFModel
from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError
from emulynx.images import (
    CoaddTemplates,
    Gaussian,
    ImagePlane,
    PerfectTemplates,
    SceneGrid,
    ScienceAndDifference,
    Template,
    TemplatePSF,
    UsePSF,
)
from emulynx.images.astrometry import draw_astrometric_error, draw_flux_scale_error
from emulynx.images.grid import DECORR_BORDER_PX, build_scene_grid
from emulynx.images.psf import render_native_psf_stamp, rotate_psf_kernel
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler, sky_to_tangent, tangent_to_sky
from emulynx.stages import PSFStage, SceneStage, Stage, StaticLightStage
from emulynx.workspace import ProductSpec, VisitContext, Workspace

from .conftest import (
    DipolePSFModel,
    EllipticalPSFModel,
    FakeStaticLightPlane,
    NoisyEstimatedPSFModel,
    _render_gaussian_psf,
    make_noise_obstable,
    make_survey_from_obstable,
)


def _galaxy(
    grid: SceneGrid, *, sigma: float = 1.0, peak: float = 1e5, center: tuple[float, float] = (0.0, 0.0)
) -> FakeStaticLightPlane:
    """Build a smooth 2D Gaussian ``FakeStaticLightPlane`` in oversampled units."""
    xx, yy = np.meshgrid(
        (grid.origin_i + np.arange(grid.nx, dtype=np.float64)) * grid.pixel_scale - center[0],
        (grid.origin_j + np.arange(grid.ny, dtype=np.float64)) * grid.pixel_scale - center[1],
        indexing="xy",
    )
    amp = peak / float(grid.oversampling * grid.oversampling)
    return FakeStaticLightPlane(grid, {"r": amp * np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))})


def _zero_noise(mp: pytest.MonkeyPatch) -> None:
    """Zero only the ``Normal(0, 1)`` draw in ``_science`` while preserving variance metadata."""
    mp.setattr(
        _science_mod,
        "_draw_visit_unit_noise_grid",
        lambda *a, **kw: np.zeros(kw["rel_i_2d"].shape, dtype=np.float64),
    )


def _spy_fit(mp: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Spy ``fit_alard_lupton_kernel`` recording ``(tmpl_psf, sci_psf, kernel)`` tuples."""
    log: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    real_fit = _sci_stage_mod.fit_alard_lupton_kernel

    def _wrap(t: np.ndarray, s: np.ndarray, **kw: Any) -> np.ndarray:
        k = real_fit(t, s, **kw)
        log.append((t.copy(), s.copy(), k))
        return k

    mp.setattr(_sci_stage_mod, "fit_alard_lupton_kernel", _wrap)
    return log


def _write_product(work: Workspace, stage_idx: int, name: str, value: Any) -> None:
    """Write a single workspace product inside a minimal write-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset(), writes=frozenset({name}), nested_specs={}):
        work[name] = value


def _read_product(work: Workspace, name: str) -> Any:
    """Read a single workspace product inside a minimal read-only stage scope."""
    with work._stage_scope(5, Stage(), reads=frozenset({name}), writes=frozenset(), nested_specs={}):
        return work[name]


@dataclass(frozen=True)
class _Env:
    """Local pytest fixture bundle encapsulating workspace, component, and stage helpers."""

    make_ws: Callable[..., Workspace]
    run_stage: Callable[..., None]
    make_nf: Callable[..., Any]
    comp_row: Callable[..., dict[str, Any]]
    obs_dict: Callable[..., dict[str, Any]]

    def comps(
        self,
        *,
        ra: float = 180.0,
        dec: float = 0.0,
        lc: list[dict[str, Any]] | None = None,
        rows: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Build a ``ComponentTable`` from a single component or explicit row dicts."""
        if rows is None:
            obs_lc = [self.obs_dict(obs_idx=0, mjd=60000.0, flux=500.0, band="r")] if lc is None else lc
            rows = [self.comp_row(row_id=0, ra=ra, dec=dec, lc=obs_lc)]
        return build_component_table({"SNIa": self.make_nf(rows)}, survey_idx=0)

    def seed(
        self, info: SurveyInfo, comp: Any, *, psf: Any = None, sl: Any = None, seed: int = 11
    ) -> Workspace:
        """Create a scene workspace seeded with PSF, static light, and cache lifetimes."""
        lifetimes = {_sci_stage_mod._SCIENCE_DIFF_CACHE_PRODUCT: "scene", "_coadd_template_cache": "scene"}
        work = self.make_ws(
            components=comp, survey_info=info, extra_lifetimes=lifetimes, stamp_size=51, seed=seed
        )
        if psf is None:
            self.run_stage(work, UsePSF(Gaussian()), stage_idx=0)
        else:
            _write_product(work, 0, "psf", psf)
        if sl is None:
            self.run_stage(work, StaticLightStage(), stage_idx=1)
        else:
            _write_product(work, 1, "static_light", sl)
        return work

    def galaxy_scene(
        self,
        *,
        seeing: tuple[float, ...] = (0.8, 1.0),
        rot: tuple[float, ...] = (0.0, 0.0),
        ra: tuple[float, ...] | None = None,
        dec: tuple[float, ...] | None = None,
        sigma: float = 1.0,
        peak: float = 1e5,
        psf_fn: Callable[[ObsTable], Any] | None = None,
        comp: Any = None,
        center: tuple[float, float] = (0.0, 0.0),
        seed: int = 11,
    ) -> tuple[SceneGrid, Workspace, Any]:
        """Build a multi-visit galaxy workspace with unit-gain sky-dominated noise."""
        obs = make_noise_obstable(
            ra=ra if ra is not None else 180.0,
            dec=dec if dec is not None else 0.0,
            seeing=seeing,
            rotation=rot,
            zp=1.0,
            read_noise=0.0,
            dark_current=0.0,
        )
        info = make_survey_from_obstable(obs)
        if comp is None:
            comp = self.comps(lc=[self.obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")])
        psf = None if psf_fn is None else psf_fn(obs)
        pad = 0 if psf is None else (psf.max_native_support_half_width() or 0)
        grid = build_scene_grid(comp, info, image_cutout_size=51, extra_psf_support_px=pad)
        sl = _galaxy(grid, sigma=sigma, peak=peak, center=center)
        return grid, self.seed(info, comp, psf=psf, sl=sl, seed=seed), psf

    def set_visit(self, work: Workspace, obs_idx: int) -> None:
        """Activate ``VisitContext`` for ``obs_idx`` using obs metadata and rotation."""
        obs = work.survey_info.obstable
        raw_ps = obs["pixel_scale"]
        ps = float(raw_ps) if isinstance(raw_ps, int | float | np.floating) else float(raw_ps.iloc[obs_idx])
        r = float(obs["rotation"].iloc[obs_idx]) if "rotation" in obs else 0.0
        vc = VisitContext(
            obs_idx, float(obs["time"].iloc[obs_idx]), str(obs["filter"].iloc[obs_idx]), ps, r, None, None
        )
        work._set_visit(vc)

    def tmpl(self, work: Workspace) -> Template:
        """Build a north-up ``PerfectTemplates`` product for visit 0."""
        self.set_visit(work, 0)
        self.run_stage(work, PerfectTemplates(), stage_idx=2)
        t = _read_product(work, "template")
        assert isinstance(t, Template)
        return t

    def run(
        self,
        work: Workspace,
        stage: ScienceAndDifference,
        obs_idx: int,
        *,
        tstage: Stage | None = None,
        tmpl: Any = ...,
    ) -> tuple[ImagePlane | None, ImagePlane | None, ImagePlane | None, ImagePlane | None]:
        """Run optional template stage/override and ``ScienceAndDifference`` for one visit."""
        self.set_visit(work, obs_idx)
        if tmpl is not ...:
            _write_product(work, 2, "template", tmpl)
        elif tstage is not None:
            self.run_stage(work, tstage, stage_idx=2)
        self.run_stage(work, stage, stage_idx=3)
        reads = frozenset({"science_image", "warped_template", "matched_template", "difference_image"})
        with work._stage_scope(4, Stage(), reads=reads, writes=frozenset(), nested_specs={}):
            return (
                work["science_image"],
                work["warped_template"],
                work["matched_template"],
                work["difference_image"],
            )


@pytest.fixture
def env(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> _Env:
    """Return local test environment fixture bundling shared workspace helpers."""
    return _Env(make_workspace, run_stage_in_workspace, make_nested_frame, comp_row, obs_dict)


def _assert_aligned(
    sci: ImagePlane | None,
    wtmpl: ImagePlane | None,
    matched: ImagePlane | None,
    diff: ImagePlane | None,
    border: int,
) -> tuple[ImagePlane, ImagePlane, ImagePlane, ImagePlane]:
    """Assert aligned WCS, valid bounds, and finite non-negative read-only variances."""
    assert sci is not None and wtmpl is not None and matched is not None and diff is not None
    ny, nx = sci.shape
    vb = (border, ny - border, border, nx - border)
    for p in (sci, wtmpl, matched, diff):
        assert p.shape == (ny, nx)
        assert (p.ra0, p.dec0, p.rotation, p.pixel_scale) == (
            sci.ra0,
            sci.dec0,
            sci.rotation,
            sci.pixel_scale,
        )
        assert (p.origin_i, p.origin_j, p.valid_bounds) == (sci.origin_i, sci.origin_j, vb)
        assert p.bg_variance is not None and np.isfinite(p.bg_variance) and p.bg_variance >= 0.0
        assert not p.data.flags.writeable and np.all(np.isfinite(p.data))
        assert p.variance is not None and not p.variance.flags.writeable
        assert np.all(np.isfinite(p.variance)) and np.all(p.variance >= 0.0)
    return sci, wtmpl, matched, diff


def test_default_neutral_configuration_and_readonly_properties() -> None:
    """Default constructor is survey-neutral, accepts NumPy arrays, and exposes read-only properties."""
    s = ScienceAndDifference()
    assert (s.astrometric_error, s.flux_scale_error) == (0.0, 0.0)
    assert (s.do_decorrelation, s.match_estimated_psf) == (False, False)
    assert (s.alard_deg_gauss, s.alard_sig_gauss, s.alard_gauss_beta) == ((4, 2, 2), (0.7, 1.5, 3.0), 2.0)
    assert (s.alard_min_sig, s.alard_min_sig_deconv, s.kernel_size_fwhm_scaling) == (0.7, 0.4, 6.0)
    assert (s.kernel_size_min, s.kernel_size_max, s.cell_size_px, s.params) == (21, 35, 4000, {})
    assert s.writes == (
        "science_image",
        "warped_template",
        "matched_template",
        "difference_image",
        ProductSpec(_sci_stage_mod._SCIENCE_DIFF_CACHE_PRODUCT, "scene"),
    )

    arr = ScienceAndDifference(
        alard_deg_gauss=np.array([2]), alard_sig_gauss=np.array([1.0]), alard_gauss_beta=1.0
    )
    assert (arr.alard_deg_gauss, arr.alard_sig_gauss, arr.alard_gauss_beta) == ((2,), (1.0,), 1.0)
    assert ScienceAndDifference(alard_sig_gauss=np.array([0.7, 1.5, 3.0])).alard_sig_gauss == (0.7, 1.5, 3.0)
    for raw_flag, expected in ((np.bool_(True), True), (np.bool_(False), False)):
        np_stage = ScienceAndDifference(
            do_decorrelation=raw_flag,  # type: ignore[arg-type]
            match_estimated_psf=raw_flag,  # type: ignore[arg-type]
        )
        assert type(np_stage.do_decorrelation) is bool and np_stage.do_decorrelation is expected
        assert type(np_stage.match_estimated_psf) is bool and np_stage.match_estimated_psf is expected
    with pytest.raises(AttributeError):
        s.do_decorrelation = True  # type: ignore[misc]
    with pytest.raises(ValueError, match="kernel_size_min"):
        ScienceAndDifference(kernel_size_min=37)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"alard_deg_gauss": ()}, ValueError),
        ({"alard_deg_gauss": "422"}, ValueError),
        ({"alard_deg_gauss": {"a": 1}}, TypeError),
        ({"alard_deg_gauss": (-1, 2, 2)}, ValueError),
        ({"alard_deg_gauss": (True, 2, 2)}, TypeError),
        ({"alard_sig_gauss": (0.7, 1.5)}, ValueError),
        ({"alard_sig_gauss": (0.7, 1.5, 1.5)}, ValueError),
        ({"alard_sig_gauss": (0.0, 1.5, 3.0)}, ValueError),
        ({"alard_sig_gauss": (0.7, np.inf, 3.0)}, ValueError),
        ({"alard_sig_gauss": (True, 1.5, 3.0)}, ValueError),
        ({"alard_gauss_beta": 1.0}, ValueError),
        ({"alard_deg_gauss": (2,), "alard_sig_gauss": (1.0,), "alard_gauss_beta": 0.0}, ValueError),
        ({"alard_min_sig": 0.0}, ValueError),
        ({"alard_min_sig_deconv": 0.0}, ValueError),
        ({"kernel_size_fwhm_scaling": 0.0}, ValueError),
        ({"kernel_size_fwhm_scaling": np.nan}, ValueError),
        ({"kernel_size_min": 20}, ValueError),
        ({"kernel_size_min": 1}, ValueError),
        ({"kernel_size_min": True}, TypeError),
        ({"kernel_size_max": 37}, ValueError),
        ({"kernel_size_max": 19}, ValueError),
        ({"astrometric_error": -0.001}, ValueError),
        ({"flux_scale_error": -0.01}, ValueError),
        ({"flux_scale_error": 0.11}, ValueError),
        ({"cell_size_px": 0}, ValueError),
        ({"do_decorrelation": 1}, TypeError),
        ({"do_decorrelation": 0}, TypeError),
        ({"do_decorrelation": "true"}, TypeError),
        ({"do_decorrelation": None}, TypeError),
        ({"match_estimated_psf": 1}, TypeError),
        ({"match_estimated_psf": 0}, TypeError),
        ({"match_estimated_psf": "true"}, TypeError),
        ({"match_estimated_psf": None}, TypeError),
    ],
)
def test_parameter_validation_rejects_invalid_inputs(
    kwargs: dict[str, Any], exc_type: type[Exception]
) -> None:
    """Constructor rejects invalid Alard-Lupton, error, cell-size, and boolean options."""
    with pytest.raises(exc_type):
        ScienceAndDifference(**kwargs)


def test_check_compatibility_validates_grid_psf_and_pixel_variance() -> None:
    """``check_compatibility`` enforces uniform pixel scale, PSF metadata, and pixel variance."""
    stage = ScienceAndDifference()
    stage.check_compatibility(make_survey_from_obstable(make_noise_obstable()))
    stage.check_compatibility(make_survey_from_obstable(make_noise_obstable(rotation=25.0)))
    with pytest.raises(CompatibilityError, match="uniform"):
        stage.check_compatibility(
            make_survey_from_obstable(make_noise_obstable(ra=[180.0, 180.0], pixel_scale=[0.2, 0.25]))
        )
    no_psf = make_noise_obstable()
    no_psf._table = no_psf._table.drop(columns=["seeing", "psf_footprint"])
    with pytest.raises(CompatibilityError, match="PSF metadata"):
        stage.check_compatibility(make_survey_from_obstable(no_psf))
    df = pd.DataFrame({"ra": [180.0], "dec": [0.0], "seeing": [0.8], "filter": ["r"], "time": [60000.0]})
    with pytest.raises(CompatibilityError, match="pixel variance"):
        stage.check_compatibility(make_survey_from_obstable(ObsTable(df, pixel_scale=0.2)))
    with pytest.raises(CompatibilityError, match="non-positive"):
        stage.check_compatibility(
            make_survey_from_obstable(make_noise_obstable(sky_bg_e=0.0, read_noise=0.0, dark_current=0.0))
        )


def test_template_none_writes_none(env: _Env) -> None:
    """``template is None`` short-circuits all four output products to ``None``."""
    work = env.seed(make_survey_from_obstable(make_noise_obstable()), env.comps())
    assert env.run(work, ScienceAndDifference(), 0, tmpl=None) == (None, None, None, None)


def test_output_planes_aligned_constant_bounds_and_stateless_caching(
    monkeypatch: pytest.MonkeyPatch, env: _Env
) -> None:
    """Constant ``valid_bounds`` holds across seeing/kernel_size_max/PSF modes, with verified caching."""
    _zero_noise(monkeypatch)
    index_calls = 0
    real_idx = _sci_stage_mod.index_scene_point_sources
    fit_log = _spy_fit(monkeypatch)

    def _spy_idx(*a: Any, **kw: Any) -> Any:
        nonlocal index_calls
        index_calls += 1
        return real_idx(*a, **kw)

    monkeypatch.setattr(_sci_stage_mod, "index_scene_point_sources", _spy_idx)

    obs = make_noise_obstable(seeing=[0.6, 0.7, 1.8])
    comp1 = env.comps(lc=[env.obs_dict(obs_idx=i, mjd=60000.0 + i, flux=100.0, band="r") for i in range(3)])
    work1 = env.seed(make_survey_from_obstable(obs), comp1, psf=GaussianPSFModel(obs))
    s_nodec, s_est = ScienceAndDifference(), ScienceAndDifference(match_estimated_psf=True)
    s_k25 = ScienceAndDifference(kernel_size_max=25, do_decorrelation=True)
    coadd = CoaddTemplates(min_visits=1)

    sci1, _, _, _ = _assert_aligned(*env.run(work1, s_nodec, 1, tstage=coadd), 17)
    cache1 = _read_product(work1, _sci_stage_mod._SCIENCE_DIFF_CACHE_PRODUCT)
    assert cache1 is not None and index_calls == 1
    sci2, _, _, _ = _assert_aligned(*env.run(work1, s_est, 2, tstage=coadd), 17)
    assert sci2.valid_bounds == sci1.valid_bounds and len(fit_log) == 2
    assert fit_log[0][2].shape != fit_log[1][2].shape and fit_log[1][2].shape[0] > 25
    _assert_aligned(*env.run(work1, s_est, 1, tstage=coadd), 17)
    assert _read_product(work1, _sci_stage_mod._SCIENCE_DIFF_CACHE_PRODUCT) is cache1 and index_calls == 1
    _assert_aligned(*env.run(work1, s_k25, 2, tstage=coadd), 12 + DECORR_BORDER_PX)
    assert fit_log[-1][2].shape == (25, 25)

    # Reuse the same stage instance on a second point-source-only scene (static_light=None).
    info2 = make_survey_from_obstable(make_noise_obstable(ra=120.0, dec=-20.0, seeing=0.9))
    work2 = env.seed(info2, env.comps(ra=120.0, dec=-20.0), seed=29)
    sci_s2, _, _, _ = _assert_aligned(*env.run(work2, s_nodec, 0, tstage=PerfectTemplates()), 17)
    cache2 = _read_product(work2, _sci_stage_mod._SCIENCE_DIFF_CACHE_PRODUCT)
    assert cache2 is not None and cache2 is not cache1 and index_calls == 2
    sl_j, sl_i = sci_s2.valid_slices
    assert float(np.sum(sci_s2.data[sl_j, sl_i])) == pytest.approx(500.0, rel=1e-2)
    pj, pi = np.unravel_index(int(np.argmax(sci_s2.data)), sci_s2.shape)
    ra_p, dec_p = sci_s2.pixel_to_sky(pi, pj)
    assert (float(ra_p), float(dec_p)) == pytest.approx((120.0, -20.0), abs=0.15 / 3600.0)


def test_offset_template_frame_and_err_tmpl(env: _Env) -> None:
    """Non-matching template tangent point honors rotation and forward ``+err_tmpl``."""
    _, work, _ = env.galaxy_scene(seeing=(0.8,), rot=(35.0,))
    tpsf = TemplatePSF(kernel=_render_gaussian_psf(0.8, pixel_scale=0.2), pixel_scale=0.2, is_isotropic=True)
    data = np.zeros((101, 101), dtype=np.float64)
    data[50, 50] = 100.0
    plane = ImagePlane(data, np.full_like(data, 4.0), 180.0 + 1.0 / 3600.0, 0.0, 0.0, 0.2, -50, -50)
    tmpl = Template(plane, tpsf, 4.0, err_tmpl=(0.2, 0.0), obs_indices=(0,), weights=(1.0,))
    _, wt_o, _, _ = _assert_aligned(*env.run(work, ScienceAndDifference(), 0, tmpl=tmpl), 17)
    assert wt_o.rotation == pytest.approx(35.0)
    pj, pi = np.unravel_index(int(np.argmax(wt_o.data)), wt_o.shape)
    jj, ii = np.mgrid[
        max(0, pj - 2) : min(wt_o.shape[0], pj + 3), max(0, pi - 2) : min(wt_o.shape[1], pi + 3)
    ]
    patch = wt_o.data[jj, ii]
    ra_p, dec_p = wt_o.pixel_to_sky(
        float(np.sum(patch * ii)) / float(np.sum(patch)), float(np.sum(patch * jj)) / float(np.sum(patch))
    )
    assert (float(ra_p), float(dec_p)) == pytest.approx((180.0 + 1.2 / 3600.0, 0.0), abs=0.05 / 3600.0)


def test_pipeline_emulator_wires_private_scene_cache_and_on_demand_outputs(env: _Env) -> None:
    """``PipelineEmulator`` accepts ``ScienceAndDifference`` and registers its private scene cache."""
    obs = make_noise_obstable(seeing=[0.8, 0.9])
    info = make_survey_from_obstable(obs)
    comp = env.comps(
        lc=[env.obs_dict(obs_idx=i, mjd=60000.0 + i, flux=100.0 * (i + 1), band="r") for i in range(2)]
    )
    out: list[tuple[ImagePlane | None, ImagePlane | None, ImagePlane | None, ImagePlane | None]] = []

    class _Consumer(Stage):
        scope = "visit"
        reads = ("science_image", "warped_template", "matched_template", "difference_image")

        def run(self, work: Workspace) -> None:
            out.append(
                (
                    work["science_image"],
                    work["warped_template"],
                    work["matched_template"],
                    work["difference_image"],
                )
            )

    stages = [
        SceneStage(),
        PSFStage(),
        StaticLightStage(),
        CoaddTemplates(min_visits=1),
        ScienceAndDifference(do_decorrelation=True),
        _Consumer(),
    ]
    emu = PipelineEmulator(stages=stages, stamp_size=51)
    emu.check_compatibility(info)
    sampler = KeyedSampler(seed=5, survey_name=info.survey_name, obstable=obs)
    emu.run_scenes(comp, [(0, [0])], region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert len(out) == 2 and out[0] == (None, None, None, None)
    _assert_aligned(*out[1], 17 + DECORR_BORDER_PX)


@pytest.mark.parametrize(("rot_deg", "max_tol"), [(0.0, 1e-3), (35.0, 5e-3)])
def test_static_galaxy_noise_free_subtraction_aligned_and_rotated(
    monkeypatch: pytest.MonkeyPatch, env: _Env, rot_deg: float, max_tol: float
) -> None:
    """Noise-free static galaxy subtracts cleanly and isotropic Gaussian skips ``rotate_psf_kernel``."""
    _zero_noise(monkeypatch)
    if rot_deg != 0.0:

        def _forbid(*a: Any, **kw: Any) -> Any:
            raise AssertionError("rotate_psf_kernel must not be invoked for isotropic GaussianPSFModel")

        monkeypatch.setattr(_sci_stage_mod, "rotate_psf_kernel", _forbid)
    _, work, _ = env.galaxy_scene(seeing=(0.8, 1.1), rot=(0.0, rot_deg), psf_fn=GaussianPSFModel)
    sci, _, _, diff = _assert_aligned(*env.run(work, ScienceAndDifference(), 1, tmpl=env.tmpl(work)), 17)
    assert sci.variance is not None and sci.bg_variance == pytest.approx(100.0)
    assert float(np.max(sci.variance)) > 1e4
    sl_j, sl_i = diff.valid_slices
    assert float(np.max(np.abs(diff.data[sl_j, sl_i]))) / float(np.max(sci.data[sl_j, sl_i])) < max_tol


def test_warped_template_variance_and_decorrelation_parseval(
    monkeypatch: pytest.MonkeyPatch, env: _Env
) -> None:
    """Decorrelated coadd matches Parseval bg variance with ``flux_scale != 1``; perfect gives zero."""
    fit_log = _spy_fit(monkeypatch)
    grid, work, _ = env.galaxy_scene(seeing=(0.8, 0.9), rot=(0.0, 35.0), sigma=0.25, peak=1e6, seed=7)
    s_dec = ScienceAndDifference(do_decorrelation=True, flux_scale_error=0.05)
    s_raw = ScienceAndDifference(do_decorrelation=False, flux_scale_error=0.05)
    sci, wt, matched, diff = _assert_aligned(
        *env.run(work, s_dec, 1, tstage=CoaddTemplates(min_visits=1)), 17 + DECORR_BORDER_PX
    )
    coadd_tmpl = _read_product(work, "template")
    assert isinstance(coadd_tmpl, Template) and coadd_tmpl.mean_variance > 0.0
    sci_raw, _, matched_raw, diff_raw = _assert_aligned(*env.run(work, s_raw, 1, tmpl=coadd_tmpl), 17)
    assert wt.variance is not None and matched.variance is not None and diff.variance is not None
    assert sci.bg_variance is not None and diff.bg_variance is not None
    assert wt.bg_variance == pytest.approx(coadd_tmpl.mean_variance, rel=1e-12)
    assert float(np.max(wt.variance)) > 10.0 * coadd_tmpl.mean_variance
    fs = float(
        draw_flux_scale_error(work.sampler, 1, grid.ra0, grid.dec0, pixel_scale=0.2, flux_scale_error=0.05)
    )
    assert abs(fs - 1.0) > 0.01
    kappa_eff = fs * fit_log[0][2]
    k_eff = float(np.sum(kappa_eff))
    np.testing.assert_allclose(
        matched.data, fftconvolve(wt.data, kappa_eff, mode="same"), rtol=1e-12, atol=1e-9
    )
    np.testing.assert_allclose(
        matched.variance,
        np.maximum(0.0, fftconvolve(wt.variance, kappa_eff * kappa_eff, mode="same")),
        rtol=1e-12,
    )
    assert matched.bg_variance == pytest.approx(
        coadd_tmpl.mean_variance * float(np.sum(kappa_eff * kappa_eff)), rel=1e-12
    )
    np.testing.assert_allclose(diff_raw.data, sci_raw.data - matched_raw.data, rtol=0.0, atol=1e-12)
    assert diff.bg_variance == pytest.approx(
        sci.bg_variance + coadd_tmpl.mean_variance * k_eff * k_eff, rel=1e-12
    )
    yy, xx = np.indices(wt.shape)
    xe, yn = sky_to_tangent(*wt.pixel_to_sky(xx, yy), grid.ra0, grid.dec0)
    bg = np.hypot(xe, yn) > 4.0
    assert int(np.sum(bg)) > 100
    np.testing.assert_allclose(wt.variance[bg], coadd_tmpl.mean_variance, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(diff.variance[bg], diff.bg_variance, rtol=1e-12, atol=0.0)
    sl_j, sl_i = diff.valid_slices
    raw_j, raw_i = diff_raw.valid_slices
    np.testing.assert_array_equal(sci.data[sl_j, sl_i], sci_raw.data[raw_j, raw_i])
    assert not np.allclose(diff.data[sl_j, sl_i], diff_raw.data[raw_j, raw_i])

    _, work_p, _ = env.galaxy_scene(seeing=(0.8, 0.9), rot=(0.0, 35.0), sigma=0.25, peak=1e6)
    sci_p, wt_p, matched_p, diff_p = _assert_aligned(
        *env.run(work_p, s_dec, 1, tstage=PerfectTemplates()), 17 + DECORR_BORDER_PX
    )
    assert wt_p.variance is not None and matched_p.variance is not None
    assert diff_p.variance is not None and sci_p.variance is not None
    np.testing.assert_array_equal(wt_p.variance, 0.0)
    np.testing.assert_array_equal(matched_p.variance, 0.0)
    np.testing.assert_array_equal(diff_p.variance, sci_p.variance)
    assert wt_p.bg_variance == 0.0 and matched_p.bg_variance == 0.0
    assert diff_p.bg_variance == sci_p.bg_variance


def test_astrometric_and_flux_scale_error_signs(monkeypatch: pytest.MonkeyPatch, env: _Env) -> None:
    """Off-boresight rotated visits shift transient by ``+err_sci``, dipole by ``err_sci - err_tmpl``."""
    _zero_noise(monkeypatch)
    gal_ra, gal_dec = tangent_to_sky(-2.5, 2.0, 180.0, 0.0)
    tr_ra, tr_dec = tangent_to_sky(2.5, -2.0, 180.0, 0.0)
    g_row = env.comp_row(0, float(gal_ra), float(gal_dec), lc=[env.obs_dict(0, 60000.0, 0.0, "r")])
    t_row = env.comp_row(1, float(tr_ra), float(tr_dec), lc=[env.obs_dict(1, 60001.0, 5e4, "r")])
    comp = env.comps(rows=[g_row, t_row])
    gal_e, gal_n = sky_to_tangent(float(gal_ra), float(gal_dec), 180.0, 0.0)
    tr_e, tr_n = sky_to_tangent(float(tr_ra), float(tr_dec), 180.0, 0.0)
    pt: dict[str, Any] = dict(ra=(180.0, 180.2), dec=(0.0, 0.15), rot=(0.0, 25.0), psf_fn=GaussianPSFModel)
    grid, work, _ = env.galaxy_scene(sigma=0.5, comp=comp, center=(float(gal_e), float(gal_n)), seed=0, **pt)
    base = env.tmpl(work)
    err_tmpl = (-0.25, 0.20)
    shifted = Template(
        base.image, base.psf, 0.0, err_tmpl=err_tmpl, obs_indices=base.obs_indices, weights=base.weights
    )
    sci_a, _, _, diff_a = _assert_aligned(
        *env.run(work, ScienceAndDifference(astrometric_error=0.15), 1, tmpl=shifted), 17
    )
    raw_e = draw_astrometric_error(
        work.sampler, 1, grid.ra0, grid.dec0, pixel_scale=0.2, astrometric_error=0.15
    )
    err_sci = (float(raw_e[0]), float(raw_e[1]))
    assert abs(err_sci[0]) > 0.05 and abs(err_sci[1]) > 0.05
    yy, xx = np.indices(diff_a.shape)
    xe, yn = sky_to_tangent(*diff_a.pixel_to_sky(xx, yy), grid.ra0, grid.dec0)
    tr_m = np.hypot(xe - float(tr_e), yn - float(tr_n)) < 1.5
    tf = float(np.sum(diff_a.data[tr_m]))
    tr_cen = (
        float(np.sum(diff_a.data[tr_m] * xe[tr_m])) / tf,
        float(np.sum(diff_a.data[tr_m] * yn[tr_m])) / tf,
    )
    assert tr_cen == pytest.approx((float(tr_e) + err_sci[0], float(tr_n) + err_sci[1]), abs=0.01)
    dxg, dyg = xe - float(gal_e), yn - float(gal_n)
    gm = np.hypot(dxg, dyg) < 3.0
    gs = float(np.sum(sci_a.data[gm]))
    dip = (float(np.sum(diff_a.data[gm] * dxg[gm])) / gs, float(np.sum(diff_a.data[gm] * dyg[gm])) / gs)
    assert dip == pytest.approx((err_sci[0] - err_tmpl[0], err_sci[1] - err_tmpl[1]), abs=0.01)

    grid_f, work_f, _ = env.galaxy_scene(seed=0, **pt)
    sci_f, _, _, diff_f = _assert_aligned(
        *env.run(work_f, ScienceAndDifference(flux_scale_error=0.05), 1, tmpl=env.tmpl(work_f)), 17
    )
    fs = float(
        draw_flux_scale_error(
            work_f.sampler, 1, grid_f.ra0, grid_f.dec0, pixel_scale=0.2, flux_scale_error=0.05
        )
    )
    assert abs(fs - 1.0) > 0.02
    sl_j, sl_i = diff_f.valid_slices
    np.testing.assert_allclose(
        diff_f.data[sl_j, sl_i],
        (1.0 - fs) * sci_f.data[sl_j, sl_i],
        rtol=1e-2,
        atol=1e-3 * float(np.max(sci_f.data[sl_j, sl_i])),
    )


@pytest.mark.parametrize(("rot_deg", "max_tol"), [(30.0, 5e-3), (90.0, 1e-3)])
def test_dipole_psf_rotation_subtraction(
    monkeypatch: pytest.MonkeyPatch, env: _Env, rot_deg: float, max_tol: float
) -> None:
    """Dipole PSFs rotate cleanly while preserving signed negative wings."""
    _zero_noise(monkeypatch)
    _, work, _ = env.galaxy_scene(
        seeing=(0.8, 0.8),
        rot=(0.0, rot_deg),
        psf_fn=lambda o: DipolePSFModel(o, sigma_arcsec=0.35, lobe_offset_arcsec=0.45, lobe_amp=0.25),
    )
    tmpl = env.tmpl(work)
    assert float(np.min(tmpl.psf.kernel)) < 0.0
    sci, _, _, diff = _assert_aligned(*env.run(work, ScienceAndDifference(), 1, tmpl=tmpl), 17)
    sl_j, sl_i = diff.valid_slices
    assert float(np.max(np.abs(diff.data[sl_j, sl_i]))) / float(np.max(sci.data[sl_j, sl_i])) < max_tol


def test_dual_psf_pair_selection_spy_and_residuals(monkeypatch: pytest.MonkeyPatch, env: _Env) -> None:
    """Spy verifies exact true vs estimated PSF pairs passed to AL fitter with identical data planes."""
    _zero_noise(monkeypatch)
    seen = _spy_fit(monkeypatch)
    _, work, dual = env.galaxy_scene(
        seeing=(0.8, 0.8),
        rot=(0.0, 30.0),
        psf_fn=lambda o: NoisyEstimatedPSFModel(
            DipolePSFModel(o, sigma_arcsec=0.30, lobe_offset_arcsec=0.45, lobe_amp=0.30, neg_ring_amp=0.05),
            EllipticalPSFModel(o, sigma_x_arcsec=0.22, sigma_y_arcsec=0.55, fixed_half_width=12),
        ),
    )
    tmpl = env.tmpl(work)
    assert tmpl.true_psf is not None and dual.max_native_support_half_width() == 12
    sci_t, wt_t, _, diff_t = _assert_aligned(
        *env.run(work, ScienceAndDifference(match_estimated_psf=False), 1, tmpl=tmpl), 17
    )
    sci_e, wt_e, _, diff_e = _assert_aligned(
        *env.run(work, ScienceAndDifference(match_estimated_psf=True), 1, tmpl=tmpl), 17
    )
    np.testing.assert_array_equal(sci_t.data, sci_e.data)
    np.testing.assert_array_equal(wt_t.data, wt_e.data)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0][0], rotate_psf_kernel(tmpl.true_psf.kernel, 30.0))
    np.testing.assert_array_equal(seen[0][1], render_native_psf_stamp(dual, 1, 0.2, rotation=30.0))
    np.testing.assert_array_equal(seen[1][0], rotate_psf_kernel(tmpl.psf.kernel, 30.0))
    np.testing.assert_array_equal(seen[1][1], render_native_psf_stamp(dual.estimated, 1, 0.2, rotation=30.0))
    assert not np.array_equal(seen[0][0], seen[1][0]) and not np.array_equal(seen[0][1], seen[1][1])
    sl_j, sl_i = diff_t.valid_slices
    res_t = float(np.max(np.abs(diff_t.data[sl_j, sl_i]))) / float(np.max(sci_t.data[sl_j, sl_i]))
    res_e = float(np.max(np.abs(diff_e.data[sl_j, sl_i]))) / float(np.max(sci_e.data[sl_j, sl_i]))
    assert res_t < 5e-3 and res_e > 10.0 * res_t
