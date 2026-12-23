"""Unit tests for the survey-neutral ``emulynx.images.ScienceAndDifference`` stage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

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
from emulynx.images.science_and_difference import _SCIENCE_DIFF_CACHE_PRODUCT
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import KeyedSampler, sky_to_tangent, tangent_to_sky
from emulynx.stages import PSFStage, SceneStage, Stage, StaticLightStage
from emulynx.workspace import VisitContext, Workspace

from .conftest import (
    DipolePSFModel,
    EllipticalPSFModel,
    FakeStaticLightPlane,
    NoisyEstimatedPSFModel,
    _render_gaussian_psf,
    make_survey_from_obstable,
)


def _make_pixel_obstable(
    *,
    ra: float | list[float] = 180.0,
    dec: float | list[float] = 0.0,
    seeing: float | list[float] = 0.8,
    filters: str | list[str] = "r",
    times: float | list[float] = 60000.0,
    rotation: float | list[float] | None = None,
    pixel_scale: float | list[float] = 0.2,
    zp: float = 2.0,
    sky_bg_e: float = 100.0,
    read_noise: float = 5.0,
    dark_current: float = 0.0,
    exptime: float = 30.0,
    radius: float = 1.75,
    extra_cols: dict[str, Any] | None = None,
) -> ObsTable:
    """Build an ``ObsTable`` with valid pixel-variance metadata for stage tests."""
    n = 1
    for val in (ra, dec, seeing, filters, times, rotation):
        if isinstance(val, list):
            n = len(val)
            break

    def _expand(v: Any) -> list[Any]:
        return v if isinstance(v, list) else [v] * n

    data: dict[str, Any] = {
        "ra": _expand(ra),
        "dec": _expand(dec),
        "seeing": _expand(seeing),
        "filter": _expand(filters),
        "time": _expand(times),
        "zp": [zp] * n,
        "sky_bg_e": [sky_bg_e] * n,
        "read_noise": [read_noise] * n,
        "dark_current": [dark_current] * n,
        "exptime": [exptime] * n,
    }
    if rotation is not None:
        data["rotation"] = _expand(rotation)
    if isinstance(pixel_scale, list):
        data["pixel_scale"] = pixel_scale
        obs_kwargs: dict[str, Any] = {}
    else:
        obs_kwargs = {"pixel_scale": pixel_scale}
    if extra_cols:
        data.update(extra_cols)
    return ObsTable(pd.DataFrame(data), survey_name="img_test", radius=radius, **obs_kwargs)


def _make_scene_components(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    *,
    ra: float = 180.0,
    dec: float = 0.0,
    obs_list: list[dict[str, Any]] | None = None,
) -> Any:
    """Build a single-component ``ComponentTable`` for stage unit tests."""
    lc = [obs_dict(obs_idx=0, mjd=60000.0, flux=500.0, band="r")] if obs_list is None else obs_list
    nf = make_nested_frame([comp_row(row_id=0, ra=ra, dec=dec, lc=lc)])
    return build_component_table({"SNIa": nf}, survey_idx=0)


def _run_visit_pipeline(
    work: Workspace,
    run_stage_in_workspace: Callable[..., None],
    stage: ScienceAndDifference,
    obs_idx: int,
    *,
    template_stage: Stage | None = None,
    template_override: Any = ...,
    rotation: float | None = None,
) -> tuple[ImagePlane | None, ImagePlane | None, ImagePlane | None]:
    """Run template (or override) and ``ScienceAndDifference`` for one visit and return outputs."""
    obs = work.survey_info.obstable
    t = float(obs["time"].iloc[obs_idx])
    band = str(obs["filter"].iloc[obs_idx])
    raw_ps = obs["pixel_scale"]
    ps = float(raw_ps) if isinstance(raw_ps, int | float | np.floating) else float(raw_ps.iloc[obs_idx])
    if rotation is None:
        rot = float(obs["rotation"].iloc[obs_idx]) if "rotation" in obs else 0.0
    else:
        rot = rotation
    vc = VisitContext(
        obs_idx=obs_idx,
        mjd=t,
        filter=band,
        pixel_scale=ps,
        rotation=rot,
        psf_sigma=None,
        sigma_f=None,
    )
    work._set_visit(vc)
    if template_override is not ...:
        with work._stage_scope(
            2, Stage(), reads=frozenset(), writes=frozenset({"template"}), nested_specs={}
        ):
            work["template"] = template_override
    elif template_stage is not None:
        run_stage_in_workspace(work, template_stage, stage_idx=2)
    run_stage_in_workspace(work, stage, stage_idx=3)
    with work._stage_scope(
        4,
        Stage(),
        reads=frozenset({"science_image", "warped_template", "difference_image"}),
        writes=frozenset(),
        nested_specs={},
    ):
        return work["science_image"], work["warped_template"], work["difference_image"]


def _seed_scene(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    survey_info: SurveyInfo,
    components: Any,
    *,
    psf_model: Any = None,
    static_light: Any = None,
    stamp_size: int = 51,
    seed: int = 11,
) -> Workspace:
    """Create a scene workspace seeded with PSF, static light, and private cache lifetimes."""
    work = make_workspace(
        components=components,
        survey_info=survey_info,
        extra_lifetimes={_SCIENCE_DIFF_CACHE_PRODUCT: "scene", "_coadd_template_cache": "scene"},
        stamp_size=stamp_size,
        seed=seed,
    )
    if psf_model is None:
        run_stage_in_workspace(work, UsePSF(Gaussian()), stage_idx=0)
    else:
        with work._stage_scope(0, Stage(), reads=frozenset(), writes=frozenset({"psf"}), nested_specs={}):
            work["psf"] = psf_model
    if static_light is None:
        run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)
    else:
        with work._stage_scope(
            1, Stage(), reads=frozenset(), writes=frozenset({"static_light"}), nested_specs={}
        ):
            work["static_light"] = static_light
    return work


def _assert_planes_aligned(
    sci: ImagePlane | None,
    wtmpl: ImagePlane | None,
    diff: ImagePlane | None,
    *,
    expected_border_px: int,
) -> None:
    """Assert all three planes share WCS, valid bounds, and finite non-negative read-only variances."""
    assert sci is not None and wtmpl is not None and diff is not None
    ny, nx = sci.shape
    expected_vb = (expected_border_px, ny - expected_border_px, expected_border_px, nx - expected_border_px)
    for plane in (sci, wtmpl, diff):
        assert plane.shape == (ny, nx)
        assert plane.ra0 == sci.ra0
        assert plane.dec0 == sci.dec0
        assert plane.rotation == sci.rotation
        assert plane.pixel_scale == sci.pixel_scale
        assert plane.origin_i == sci.origin_i
        assert plane.origin_j == sci.origin_j
        assert plane.valid_bounds == expected_vb
        assert plane.bg_variance is not None and np.isfinite(plane.bg_variance) and plane.bg_variance >= 0.0
        assert not plane.data.flags.writeable
        assert np.all(np.isfinite(plane.data))
        assert plane.variance is not None
        assert not plane.variance.flags.writeable
        assert np.all(np.isfinite(plane.variance))
        assert np.all(plane.variance >= 0.0)


def test_default_neutral_configuration_and_readonly_properties() -> None:
    """Default constructor is survey-neutral with empty ``params`` and read-only properties."""
    stage = ScienceAndDifference()
    assert stage.astrometric_error == 0.0
    assert stage.flux_scale_error == 0.0
    assert stage.do_decorrelation is False
    assert stage.match_estimated_psf is False
    assert stage.alard_deg_gauss == (4, 2, 2)
    assert stage.alard_sig_gauss == (0.7, 1.5, 3.0)
    assert stage.alard_gauss_beta == 2.0
    assert stage.alard_min_sig == 0.7
    assert stage.alard_min_sig_deconv == 0.4
    assert stage.kernel_size_fwhm_scaling == 6.0
    assert stage.kernel_size_min == 21
    assert stage.kernel_size_max == 35
    assert stage.cell_size_px == 4000
    assert stage.params == {}

    single = ScienceAndDifference(alard_deg_gauss=(2,), alard_sig_gauss=(1.0,), alard_gauss_beta=1.0)
    assert single.alard_gauss_beta == 1.0

    with pytest.raises(AttributeError):
        stage.do_decorrelation = True  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"alard_deg_gauss": ()}, ValueError),
        ({"alard_deg_gauss": "422"}, ValueError),
        ({"alard_deg_gauss": (-1, 2, 2)}, ValueError),
        ({"alard_deg_gauss": (True, 2, 2)}, TypeError),
        ({"alard_sig_gauss": (0.7, 1.5)}, ValueError),
        ({"alard_sig_gauss": (0.7, 1.5, 1.5)}, ValueError),
        ({"alard_sig_gauss": (1.5, 0.7, 3.0)}, ValueError),
        ({"alard_sig_gauss": (0.0, 1.5, 3.0)}, ValueError),
        ({"alard_sig_gauss": (0.7, np.inf, 3.0)}, ValueError),
        ({"alard_sig_gauss": (True, 1.5, 3.0)}, ValueError),
        ({"alard_gauss_beta": 1.0}, ValueError),
        ({"alard_gauss_beta": 0.5}, ValueError),
        ({"alard_deg_gauss": (2,), "alard_sig_gauss": (1.0,), "alard_gauss_beta": 0.0}, ValueError),
        ({"alard_min_sig": 0.0}, ValueError),
        ({"alard_min_sig": -0.1}, ValueError),
        ({"alard_min_sig_deconv": 0.0}, ValueError),
        ({"kernel_size_fwhm_scaling": 0.0}, ValueError),
        ({"kernel_size_fwhm_scaling": np.nan}, ValueError),
        ({"kernel_size_min": 20}, ValueError),
        ({"kernel_size_min": 1}, ValueError),
        ({"kernel_size_min": True}, TypeError),
        ({"kernel_size_max": 37}, ValueError),
        ({"kernel_size_max": 19}, ValueError),
        ({"kernel_size_max": 34}, ValueError),
        ({"kernel_size_max": False}, TypeError),
        ({"astrometric_error": -0.001}, ValueError),
        ({"astrometric_error": np.inf}, ValueError),
        ({"flux_scale_error": -0.01}, ValueError),
        ({"flux_scale_error": 0.11}, ValueError),
        ({"flux_scale_error": True}, ValueError),
        ({"cell_size_px": 0}, ValueError),
        ({"cell_size_px": True}, TypeError),
        ({"do_decorrelation": 1}, TypeError),
        ({"do_decorrelation": np.bool_(True)}, TypeError),
        ({"match_estimated_psf": 0}, TypeError),
        ({"match_estimated_psf": "false"}, TypeError),
    ],
)
def test_parameter_validation_rejects_invalid_inputs(
    kwargs: dict[str, Any], exc_type: type[Exception]
) -> None:
    """Constructor rejects invalid Alard-Lupton, error, cell-size, and boolean options."""
    with pytest.raises(exc_type):
        ScienceAndDifference(**kwargs)


def test_check_compatibility_validates_grid_pointing_rotation_and_pixel_variance() -> None:
    """``check_compatibility`` enforces uniform pixel scale, ra/dec, optional rotation, and noise metadata."""
    stage = ScienceAndDifference()
    stage.check_compatibility(make_survey_from_obstable(_make_pixel_obstable()))
    stage.check_compatibility(make_survey_from_obstable(_make_pixel_obstable(rotation=25.0)))

    with pytest.raises(CompatibilityError, match="uniform"):
        stage.check_compatibility(
            make_survey_from_obstable(_make_pixel_obstable(ra=[180.0, 180.0], pixel_scale=[0.2, 0.25]))
        )

    no_ra = _make_pixel_obstable()
    no_ra._table = no_ra._table.drop(columns=["ra"])
    with pytest.raises(CompatibilityError, match="ra"):
        stage.check_compatibility(make_survey_from_obstable(no_ra))

    bad_ra = _make_pixel_obstable()
    bad_ra._table["ra"] = float("inf")
    with pytest.raises(CompatibilityError, match="ra"):
        stage.check_compatibility(make_survey_from_obstable(bad_ra))

    bad_dec = _make_pixel_obstable()
    bad_dec._table["dec"] = 95.0
    with pytest.raises(CompatibilityError, match="dec"):
        stage.check_compatibility(make_survey_from_obstable(bad_dec))

    with pytest.raises(CompatibilityError, match="rotation"):
        stage.check_compatibility(make_survey_from_obstable(_make_pixel_obstable(rotation=float("nan"))))

    no_noise_meta = pd.DataFrame(
        {"ra": [180.0], "dec": [0.0], "seeing": [0.8], "filter": ["r"], "time": [60000.0]}
    )
    with pytest.raises(CompatibilityError, match="pixel variance"):
        stage.check_compatibility(make_survey_from_obstable(ObsTable(no_noise_meta, pixel_scale=0.2)))

    with pytest.raises(CompatibilityError, match="non-positive"):
        stage.check_compatibility(
            make_survey_from_obstable(_make_pixel_obstable(sky_bg_e=0.0, read_noise=0.0, dark_current=0.0))
        )


def test_template_none_writes_none_and_missing_visit_raises(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """``template is None`` short-circuits all outputs to ``None``; ``work.visit is None`` fails loudly."""
    info = make_survey_from_obstable(_make_pixel_obstable())
    comp = _make_scene_components(make_nested_frame, comp_row, obs_dict)
    work = _seed_scene(make_workspace, run_stage_in_workspace, info, comp)
    stage = ScienceAndDifference()

    with pytest.raises(CompatibilityError, match="active visit"):
        run_stage_in_workspace(work, stage, stage_idx=3)

    sci, wtmpl, diff = _run_visit_pipeline(work, run_stage_in_workspace, stage, 0, template_override=None)
    assert sci is None and wtmpl is None and diff is None


def test_output_planes_aligned_constant_bounds_and_stateless_caching(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Planes share WCS and constant ``valid_bounds`` across seeing/PSF modes and scenes via cache."""
    obs = _make_pixel_obstable(
        ra=[180.0, 180.0, 180.0],
        dec=[0.0, 0.0, 0.0],
        seeing=[0.7, 0.9, 1.4],
        times=[60000.0, 60001.0, 60002.0],
    )
    info = make_survey_from_obstable(obs)
    comp1 = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[obs_dict(obs_idx=i, mjd=60000.0 + i, flux=100.0, band="r") for i in range(3)],
    )
    true_psf = EllipticalPSFModel(obs, sigma_x_arcsec=0.25, sigma_y_arcsec=0.45, fixed_half_width=10)
    est_psf = EllipticalPSFModel(obs, sigma_x_arcsec=0.30, sigma_y_arcsec=0.38, fixed_half_width=10)
    dual_psf = NoisyEstimatedPSFModel(true_psf, est_psf)

    stage_nodec = ScienceAndDifference(do_decorrelation=False, match_estimated_psf=False)
    stage_est = ScienceAndDifference(do_decorrelation=False, match_estimated_psf=True)
    stage_dec = ScienceAndDifference(do_decorrelation=True, match_estimated_psf=False)

    work1 = _seed_scene(make_workspace, run_stage_in_workspace, info, comp1, psf_model=dual_psf)
    sci_v1, wt_v1, diff_v1 = _run_visit_pipeline(
        work1, run_stage_in_workspace, stage_nodec, 1, template_stage=CoaddTemplates(min_visits=1)
    )
    _assert_planes_aligned(sci_v1, wt_v1, diff_v1, expected_border_px=stage_nodec.kernel_size_max // 2)
    with work1._stage_scope(
        5, Stage(), reads=frozenset({_SCIENCE_DIFF_CACHE_PRODUCT}), writes=frozenset(), nested_specs={}
    ):
        cache_v1 = work1[_SCIENCE_DIFF_CACHE_PRODUCT]

    sci_v2, wt_v2, diff_v2 = _run_visit_pipeline(
        work1, run_stage_in_workspace, stage_est, 2, template_stage=CoaddTemplates(min_visits=1)
    )
    _assert_planes_aligned(sci_v2, wt_v2, diff_v2, expected_border_px=stage_est.kernel_size_max // 2)
    assert sci_v1 is not None and sci_v2 is not None
    assert sci_v2.valid_bounds == sci_v1.valid_bounds
    with work1._stage_scope(
        5, Stage(), reads=frozenset({_SCIENCE_DIFF_CACHE_PRODUCT}), writes=frozenset(), nested_specs={}
    ):
        cache_v2 = work1[_SCIENCE_DIFF_CACHE_PRODUCT]
    assert cache_v2 is cache_v1

    sci_dec, wt_dec, diff_dec = _run_visit_pipeline(
        work1, run_stage_in_workspace, stage_dec, 1, template_stage=CoaddTemplates(min_visits=1)
    )
    _assert_planes_aligned(
        sci_dec, wt_dec, diff_dec, expected_border_px=stage_dec.kernel_size_max // 2 + DECORR_BORDER_PX
    )

    # Reuse the exact same stage instance on a second distinct scene (point-source-only, static_light=None).
    obs2 = _make_pixel_obstable(ra=120.0, dec=-20.0, seeing=0.9)
    info2 = make_survey_from_obstable(obs2)
    comp2 = _make_scene_components(make_nested_frame, comp_row, obs_dict, ra=120.0, dec=-20.0)
    work2 = _seed_scene(make_workspace, run_stage_in_workspace, info2, comp2, seed=29)
    sci_s2, wt_s2, diff_s2 = _run_visit_pipeline(
        work2, run_stage_in_workspace, stage_nodec, 0, template_stage=PerfectTemplates()
    )
    _assert_planes_aligned(sci_s2, wt_s2, diff_s2, expected_border_px=stage_nodec.kernel_size_max // 2)
    assert wt_s2 is not None and wt_s2.variance is not None and diff_s2 is not None and sci_s2 is not None
    np.testing.assert_array_equal(wt_s2.variance, 0.0)
    np.testing.assert_array_equal(diff_s2.variance, sci_s2.variance)
    assert sci_s2.ra0 == pytest.approx(120.0) and sci_s2.dec0 == pytest.approx(-20.0)


def test_match_estimated_psf_and_rotated_dipole_preserve_wings_and_offset_template(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Rotated anisotropic/dipole PSFs, ``match_estimated_psf``, and offset template frames work cleanly."""
    obs = _make_pixel_obstable(ra=180.0, dec=0.0, seeing=0.8, rotation=35.0)
    info = make_survey_from_obstable(obs)
    comp = _make_scene_components(make_nested_frame, comp_row, obs_dict)
    grid = build_scene_grid(comp, info, image_cutout_size=51, extra_psf_support_px=12)
    static_arr = np.zeros(grid.shape, dtype=np.float64)
    static_arr[grid.ny // 2, grid.nx // 2] = 5000.0
    fake_sl = FakeStaticLightPlane(grid, {"r": static_arr})

    true_dipole = DipolePSFModel(obs, sigma_arcsec=0.30, lobe_offset_arcsec=0.40, fixed_half_width=12)
    est_ellip = EllipticalPSFModel(obs, sigma_x_arcsec=0.25, sigma_y_arcsec=0.45, fixed_half_width=12)
    dual_psf = NoisyEstimatedPSFModel(true_dipole, est_ellip)

    work = _seed_scene(
        make_workspace, run_stage_in_workspace, info, comp, psf_model=dual_psf, static_light=fake_sl
    )
    sci_t, wt_t, diff_t = _run_visit_pipeline(
        work,
        run_stage_in_workspace,
        ScienceAndDifference(match_estimated_psf=False),
        0,
        template_stage=PerfectTemplates(),
    )
    sci_e, wt_e, diff_e = _run_visit_pipeline(
        work,
        run_stage_in_workspace,
        ScienceAndDifference(match_estimated_psf=True),
        0,
        template_stage=PerfectTemplates(),
    )
    _assert_planes_aligned(sci_t, wt_t, diff_t, expected_border_px=17)
    _assert_planes_aligned(sci_e, wt_e, diff_e, expected_border_px=17)
    assert diff_t is not None and diff_e is not None and sci_t is not None and sci_e is not None
    assert diff_t.valid_bounds == diff_e.valid_bounds
    assert sci_t.rotation == pytest.approx(35.0)
    assert not np.allclose(diff_t.data, diff_e.data)

    # Exercise non-fast template tangent-point path when (tmpl.ra0, tmpl.dec0) != scene_grid ref.
    kernel = _render_gaussian_psf(0.8, pixel_scale=0.2)
    tpsf = TemplatePSF(kernel=kernel, pixel_scale=0.2, is_isotropic=True)
    tmpl_data = np.zeros((101, 101), dtype=np.float64)
    tmpl_data[50, 50] = 100.0
    tmpl_plane = ImagePlane(
        data=tmpl_data,
        variance=np.full_like(tmpl_data, 4.0),
        ra0=180.0 + 1.0 / 3600.0,
        dec0=0.0,
        rotation=0.0,
        pixel_scale=0.2,
        origin_i=-50,
        origin_j=-50,
    )
    offset_tmpl = Template(
        image=tmpl_plane,
        psf=tpsf,
        mean_variance=4.0,
        err_tmpl=(0.2, 0.0),
        obs_indices=(0,),
        weights=(1.0,),
    )
    sci_o, wt_o, diff_o = _run_visit_pipeline(
        work, run_stage_in_workspace, ScienceAndDifference(), 0, template_override=offset_tmpl
    )
    _assert_planes_aligned(sci_o, wt_o, diff_o, expected_border_px=17)
    assert wt_o is not None
    # Source at tmpl ra0 = 180 + 1"/3600 shifted forward by +err_tmpl=(+0.2", 0") -> +1.2" East of 180 deg.
    pj, pi = np.unravel_index(int(np.argmax(wt_o.data)), wt_o.shape)
    jj, ii = np.mgrid[
        max(0, pj - 2) : min(wt_o.shape[0], pj + 3),
        max(0, pi - 2) : min(wt_o.shape[1], pi + 3),
    ]
    patch = wt_o.data[jj, ii]
    w_sum = float(np.sum(patch))
    ic = float(np.sum(patch * ii)) / w_sum
    jc = float(np.sum(patch * jj)) / w_sum
    ra_p, dec_p = wt_o.pixel_to_sky(ic, jc)
    assert float(ra_p) == pytest.approx(180.0 + 1.2 / 3600.0, abs=0.05 / 3600.0)
    assert float(dec_p) == pytest.approx(0.0, abs=0.05 / 3600.0)


def test_pipeline_emulator_wires_private_scene_cache_and_on_demand_outputs(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """``PipelineEmulator`` accepts ``ScienceAndDifference`` and registers its private scene cache."""
    obs = _make_pixel_obstable(ra=[180.0, 180.0], dec=[0.0, 0.0], seeing=[0.8, 0.9], times=[60000.0, 60001.0])
    info = make_survey_from_obstable(obs)
    comp = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[
            obs_dict(obs_idx=0, mjd=60000.0, flux=100.0, band="r"),
            obs_dict(obs_idx=1, mjd=60001.0, flux=200.0, band="r"),
        ],
    )
    captured: list[tuple[ImagePlane | None, ImagePlane | None, ImagePlane | None]] = []

    class _Consumer(Stage):
        scope = "visit"
        reads = ("science_image", "warped_template", "difference_image")

        def run(self, work: Workspace) -> None:
            captured.append((work["science_image"], work["warped_template"], work["difference_image"]))

    emu = PipelineEmulator(
        stages=[
            SceneStage(),
            PSFStage(),
            StaticLightStage(),
            CoaddTemplates(min_visits=1),
            ScienceAndDifference(do_decorrelation=True),
            _Consumer(),
        ],
        stamp_size=51,
    )
    emu.check_compatibility(info)
    sampler = KeyedSampler(seed=5, survey_name=info.survey_name, obstable=obs)
    emu.run_scenes(comp, [(0, [0])], region=(0, 0), survey_info=info, sampler=sampler, batched=False)
    assert len(captured) == 2
    assert captured[0] == (None, None, None)
    _assert_planes_aligned(*captured[1], expected_border_px=17 + DECORR_BORDER_PX)


def _make_gaussian_galaxy_light(
    grid: SceneGrid,
    *,
    sigma_arcsec: float,
    peak_njy: float,
    center_arcsec: tuple[float, float] = (0.0, 0.0),
    band: str = "r",
) -> FakeStaticLightPlane:
    """Build a smooth 2D Gaussian ``FakeStaticLightPlane`` in oversampled units."""
    x_ov = (grid.origin_i + np.arange(grid.nx, dtype=np.float64)) * grid.pixel_scale - center_arcsec[0]
    y_ov = (grid.origin_j + np.arange(grid.ny, dtype=np.float64)) * grid.pixel_scale - center_arcsec[1]
    xx, yy = np.meshgrid(x_ov, y_ov, indexing="xy")
    amp_ov = peak_njy / float(grid.oversampling * grid.oversampling)
    gal = amp_ov * np.exp(-0.5 * (xx * xx + yy * yy) / (sigma_arcsec * sigma_arcsec))
    return FakeStaticLightPlane(grid, {band: gal})


def _zero_science_unit_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero only the ``Normal(0, 1)`` draw in ``_science`` while preserving variance metadata."""
    monkeypatch.setattr(
        _science_mod,
        "_draw_visit_unit_noise_grid",
        lambda *args, **kwargs: np.zeros(kwargs["rel_i_2d"].shape, dtype=np.float64),
    )


def _make_perfect_template_for_visit(
    work: Workspace,
    run_stage_in_workspace: Callable[..., None],
    obs_idx: int,
) -> Template:
    """Build a north-up ``PerfectTemplates`` product for ``obs_idx``."""
    obs = work.survey_info.obstable
    raw_ps = obs["pixel_scale"]
    ps = float(raw_ps) if isinstance(raw_ps, int | float | np.floating) else float(raw_ps.iloc[obs_idx])
    vc = VisitContext(
        obs_idx=obs_idx,
        mjd=float(obs["time"].iloc[obs_idx]),
        filter=str(obs["filter"].iloc[obs_idx]),
        pixel_scale=ps,
        rotation=0.0,
        psf_sigma=None,
        sigma_f=None,
    )
    work._set_visit(vc)
    run_stage_in_workspace(work, PerfectTemplates(), stage_idx=2)
    with work._stage_scope(4, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}):
        tmpl = work["template"]
    assert isinstance(tmpl, Template)
    return tmpl


@pytest.mark.parametrize(("rotation_deg", "max_rel_tol"), [(0.0, 1e-3), (35.0, 5e-3)])
def test_static_galaxy_noise_free_subtraction_aligned_and_rotated(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    rotation_deg: float,
    max_rel_tol: float,
) -> None:
    """Noise-free static galaxy subtracts to ``< 0.1%`` aligned and ``< 0.5%`` at ``35 deg``."""
    _zero_science_unit_noise(monkeypatch)
    obs = _make_pixel_obstable(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        seeing=[0.8, 1.1],
        times=[60000.0, 60001.0],
        rotation=[0.0, rotation_deg],
        zp=1.0,
        sky_bg_e=100.0,
        read_noise=0.0,
        dark_current=0.0,
    )
    info = make_survey_from_obstable(obs)
    comp = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
    )
    grid = build_scene_grid(comp, info, image_cutout_size=51)
    galaxy = _make_gaussian_galaxy_light(grid, sigma_arcsec=1.0, peak_njy=1e5)
    psf_model = GaussianPSFModel(obs)
    work = _seed_scene(
        make_workspace, run_stage_in_workspace, info, comp, psf_model=psf_model, static_light=galaxy
    )
    tmpl = _make_perfect_template_for_visit(work, run_stage_in_workspace, obs_idx=0)
    sci, wtmpl, diff = _run_visit_pipeline(
        work,
        run_stage_in_workspace,
        ScienceAndDifference(astrometric_error=0.0, flux_scale_error=0.0, do_decorrelation=False),
        1,
        template_override=tmpl,
        rotation=rotation_deg,
    )
    _assert_planes_aligned(sci, wtmpl, diff, expected_border_px=17)
    assert sci is not None and wtmpl is not None and diff is not None
    assert sci.variance is not None and sci.bg_variance == pytest.approx(100.0)
    assert float(np.max(sci.variance)) > 1e4
    sl_j, sl_i = diff.valid_slices
    peak_sci = float(np.max(sci.data[sl_j, sl_i]))
    max_abs_diff = float(np.max(np.abs(diff.data[sl_j, sl_i])))
    assert max_abs_diff / peak_sci < max_rel_tol


def test_warped_template_variance_bright_core_non_negative_and_perfect_zero(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Bright-core rotated coadd variance stays ``>= 0`` with exact bg; ``PerfectTemplates`` gives zero."""
    obs = _make_pixel_obstable(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        seeing=[0.8, 0.9],
        times=[60000.0, 60001.0],
        rotation=[0.0, 35.0],
        zp=1.0,
        sky_bg_e=100.0,
        read_noise=0.0,
        dark_current=0.0,
    )
    info = make_survey_from_obstable(obs)
    comp = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
    )
    grid = build_scene_grid(comp, info, image_cutout_size=51)
    bright_core = _make_gaussian_galaxy_light(grid, sigma_arcsec=0.25, peak_njy=1e6)
    stage = ScienceAndDifference(do_decorrelation=True)

    work_coadd = _seed_scene(make_workspace, run_stage_in_workspace, info, comp, static_light=bright_core)
    sci, wtmpl, diff = _run_visit_pipeline(
        work_coadd,
        run_stage_in_workspace,
        stage,
        1,
        template_stage=CoaddTemplates(min_visits=1),
        rotation=35.0,
    )
    _assert_planes_aligned(sci, wtmpl, diff, expected_border_px=17 + DECORR_BORDER_PX)
    with work_coadd._stage_scope(
        4, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}
    ):
        coadd_tmpl = work_coadd["template"]
    assert isinstance(coadd_tmpl, Template) and coadd_tmpl.mean_variance > 0.0
    assert wtmpl is not None and wtmpl.variance is not None
    assert wtmpl.bg_variance == pytest.approx(coadd_tmpl.mean_variance, rel=1e-12)
    assert float(np.max(wtmpl.variance)) > 10.0 * coadd_tmpl.mean_variance
    yy, xx = np.indices(wtmpl.shape)
    ra_px, dec_px = wtmpl.pixel_to_sky(xx, yy)
    xe, yn = sky_to_tangent(ra_px, dec_px, grid.ra0, grid.dec0)
    bg_mask = np.hypot(xe, yn) > 4.0
    assert int(np.sum(bg_mask)) > 100
    np.testing.assert_allclose(wtmpl.variance[bg_mask], coadd_tmpl.mean_variance, rtol=1e-12, atol=0.0)

    work_perf = _seed_scene(make_workspace, run_stage_in_workspace, info, comp, static_light=bright_core)
    sci_p, wtmpl_p, diff_p = _run_visit_pipeline(
        work_perf,
        run_stage_in_workspace,
        stage,
        1,
        template_stage=PerfectTemplates(),
        rotation=35.0,
    )
    _assert_planes_aligned(sci_p, wtmpl_p, diff_p, expected_border_px=17 + DECORR_BORDER_PX)
    assert sci_p is not None and wtmpl_p is not None and diff_p is not None
    assert sci_p.variance is not None and wtmpl_p.variance is not None and diff_p.variance is not None
    np.testing.assert_array_equal(wtmpl_p.variance, 0.0)
    np.testing.assert_array_equal(diff_p.variance, sci_p.variance)
    assert wtmpl_p.bg_variance == 0.0
    assert diff_p.bg_variance == sci_p.bg_variance


def test_astrometric_and_flux_scale_error_signs(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Astrometric offsets shift transient by ``+err_sci`` and galaxy dipole by ``err_sci - err_tmpl``."""
    _zero_science_unit_noise(monkeypatch)
    obs = _make_pixel_obstable(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        seeing=[0.8, 1.0],
        times=[60000.0, 60001.0],
        rotation=[0.0, 0.0],
        zp=1.0,
        sky_bg_e=100.0,
        read_noise=0.0,
        dark_current=0.0,
    )
    info = make_survey_from_obstable(obs)
    gal_e, gal_n = -2.5, 2.0
    tr_e, tr_n = 2.5, -2.0
    gal_ra, gal_dec = tangent_to_sky(gal_e, gal_n, 180.0, 0.0)
    tr_ra, tr_dec = tangent_to_sky(tr_e, tr_n, 180.0, 0.0)
    nf = make_nested_frame(
        [
            comp_row(
                row_id=0,
                ra=float(gal_ra),
                dec=float(gal_dec),
                lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
            ),
            comp_row(
                row_id=1,
                ra=float(tr_ra),
                dec=float(tr_dec),
                lc=[obs_dict(obs_idx=1, mjd=60001.0, flux=5e4, band="r")],
            ),
        ]
    )
    comp = build_component_table({"SNIa": nf}, survey_idx=0)
    grid = build_scene_grid(comp, info, image_cutout_size=51)
    gal_off_e, gal_off_n = sky_to_tangent(float(gal_ra), float(gal_dec), grid.ra0, grid.dec0)
    tr_off_e, tr_off_n = sky_to_tangent(float(tr_ra), float(tr_dec), grid.ra0, grid.dec0)
    galaxy = _make_gaussian_galaxy_light(
        grid,
        sigma_arcsec=0.5,
        peak_njy=1e5,
        center_arcsec=(float(gal_off_e), float(gal_off_n)),
    )
    work = _seed_scene(
        make_workspace,
        run_stage_in_workspace,
        info,
        comp,
        psf_model=GaussianPSFModel(obs),
        static_light=galaxy,
        seed=7,
    )
    base_tmpl = _make_perfect_template_for_visit(work, run_stage_in_workspace, obs_idx=0)
    err_tmpl = (-0.25, 0.20)
    shifted_tmpl = Template(
        image=base_tmpl.image,
        psf=base_tmpl.psf,
        mean_variance=0.0,
        err_tmpl=err_tmpl,
        obs_indices=base_tmpl.obs_indices,
        weights=base_tmpl.weights,
    )
    sci_a, wt_a, diff_a = _run_visit_pipeline(
        work,
        run_stage_in_workspace,
        ScienceAndDifference(astrometric_error=0.15, flux_scale_error=0.0),
        1,
        template_override=shifted_tmpl,
    )
    _assert_planes_aligned(sci_a, wt_a, diff_a, expected_border_px=17)
    assert sci_a is not None and diff_a is not None
    raw_err_sci = draw_astrometric_error(
        work.sampler, 1, grid.ra0, grid.dec0, pixel_scale=0.2, astrometric_error=0.15
    )
    err_sci = (float(raw_err_sci[0]), float(raw_err_sci[1]))
    assert abs(err_sci[0]) > 0.05 and abs(err_sci[1]) > 0.05

    yy, xx = np.indices(diff_a.shape)
    ra_px, dec_px = diff_a.pixel_to_sky(xx, yy)
    xe, yn = sky_to_tangent(ra_px, dec_px, grid.ra0, grid.dec0)

    tr_mask = np.hypot(xe - float(tr_off_e), yn - float(tr_off_n)) < 1.5
    tr_flux = float(np.sum(diff_a.data[tr_mask]))
    tr_ce = float(np.sum(diff_a.data[tr_mask] * xe[tr_mask])) / tr_flux
    tr_cn = float(np.sum(diff_a.data[tr_mask] * yn[tr_mask])) / tr_flux
    assert tr_ce == pytest.approx(float(tr_off_e) + err_sci[0], abs=0.01)
    assert tr_cn == pytest.approx(float(tr_off_n) + err_sci[1], abs=0.01)

    dx_g = xe - float(gal_off_e)
    dy_g = yn - float(gal_off_n)
    gal_mask = np.hypot(dx_g, dy_g) < 3.0
    gal_sum = float(np.sum(sci_a.data[gal_mask]))
    dipole_e = float(np.sum(diff_a.data[gal_mask] * dx_g[gal_mask])) / gal_sum
    dipole_n = float(np.sum(diff_a.data[gal_mask] * dy_g[gal_mask])) / gal_sum
    assert dipole_e == pytest.approx(err_sci[0] - err_tmpl[0], abs=0.01)
    assert dipole_n == pytest.approx(err_sci[1] - err_tmpl[1], abs=0.01)

    # Flux-scale error multiplies the subtracted template by the keyed draw.
    comp_gal = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
    )
    grid_g = build_scene_grid(comp_gal, info, image_cutout_size=51)
    work_f = _seed_scene(
        make_workspace,
        run_stage_in_workspace,
        info,
        comp_gal,
        psf_model=GaussianPSFModel(obs),
        static_light=_make_gaussian_galaxy_light(grid_g, sigma_arcsec=1.0, peak_njy=1e5),
        seed=7,
    )
    tmpl_f = _make_perfect_template_for_visit(work_f, run_stage_in_workspace, obs_idx=0)
    sci_f, wt_f, diff_f = _run_visit_pipeline(
        work_f,
        run_stage_in_workspace,
        ScienceAndDifference(astrometric_error=0.0, flux_scale_error=0.05),
        1,
        template_override=tmpl_f,
    )
    _assert_planes_aligned(sci_f, wt_f, diff_f, expected_border_px=17)
    assert sci_f is not None and diff_f is not None
    expected_scale = float(
        draw_flux_scale_error(
            work_f.sampler, 1, grid_g.ra0, grid_g.dec0, pixel_scale=0.2, flux_scale_error=0.05
        )
    )
    assert abs(expected_scale - 1.0) > 0.02
    sl_j, sl_i = diff_f.valid_slices
    peak_sci_f = float(np.max(sci_f.data[sl_j, sl_i]))
    np.testing.assert_allclose(
        diff_f.data[sl_j, sl_i],
        (1.0 - expected_scale) * sci_f.data[sl_j, sl_i],
        rtol=1e-2,
        atol=1e-3 * peak_sci_f,
    )


def test_anisotropic_and_match_estimated_psf_consistency(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Dipole PSFs rotate cleanly, ``match_estimated_psf`` picks the right pair, Gaussians skip rotation."""
    _zero_science_unit_noise(monkeypatch)
    for rot_deg, max_tol in ((30.0, 5e-3), (90.0, 1e-3)):
        obs = _make_pixel_obstable(
            ra=[180.0, 180.0],
            dec=[0.0, 0.0],
            seeing=[0.8, 0.8],
            times=[60000.0, 60001.0],
            rotation=[0.0, rot_deg],
            zp=1.0,
            sky_bg_e=100.0,
            read_noise=0.0,
            dark_current=0.0,
        )
        info = make_survey_from_obstable(obs)
        comp = _make_scene_components(
            make_nested_frame,
            comp_row,
            obs_dict,
            obs_list=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
        )
        dipole = DipolePSFModel(
            obs,
            sigma_arcsec=0.35,
            lobe_offset_arcsec=0.45,
            lobe_amp=0.25,
            neg_ring_amp=0.04,
            fixed_half_width=12,
        )
        grid = build_scene_grid(
            comp, info, image_cutout_size=51, extra_psf_support_px=dipole.max_native_support_half_width() or 0
        )
        galaxy = _make_gaussian_galaxy_light(grid, sigma_arcsec=1.0, peak_njy=1e5)
        work = _seed_scene(
            make_workspace, run_stage_in_workspace, info, comp, psf_model=dipole, static_light=galaxy
        )
        tmpl = _make_perfect_template_for_visit(work, run_stage_in_workspace, obs_idx=0)
        assert float(np.min(tmpl.psf.kernel)) < 0.0
        sci, wtmpl, diff = _run_visit_pipeline(
            work, run_stage_in_workspace, ScienceAndDifference(), 1, template_override=tmpl, rotation=rot_deg
        )
        _assert_planes_aligned(sci, wtmpl, diff, expected_border_px=17)
        assert sci is not None and diff is not None
        sl_j, sl_i = diff.valid_slices
        assert float(np.max(np.abs(diff.data[sl_j, sl_i]))) / float(np.max(sci.data[sl_j, sl_i])) < max_tol

    obs_dual = _make_pixel_obstable(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        seeing=[0.8, 0.8],
        times=[60000.0, 60001.0],
        rotation=[0.0, 30.0],
        zp=1.0,
        sky_bg_e=100.0,
        read_noise=0.0,
        dark_current=0.0,
    )
    info_dual = make_survey_from_obstable(obs_dual)
    comp_dual = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
    )
    true_psf = DipolePSFModel(
        obs_dual,
        sigma_arcsec=0.30,
        lobe_offset_arcsec=0.45,
        lobe_amp=0.30,
        neg_ring_amp=0.05,
        fixed_half_width=12,
    )
    est_psf = EllipticalPSFModel(obs_dual, sigma_x_arcsec=0.22, sigma_y_arcsec=0.55, fixed_half_width=12)
    dual_psf = NoisyEstimatedPSFModel(true_psf, est_psf)
    assert dual_psf.max_native_support_half_width() == 12
    grid_dual = build_scene_grid(
        comp_dual,
        info_dual,
        image_cutout_size=51,
        extra_psf_support_px=dual_psf.max_native_support_half_width() or 0,
    )
    work_dual = _seed_scene(
        make_workspace,
        run_stage_in_workspace,
        info_dual,
        comp_dual,
        psf_model=dual_psf,
        static_light=_make_gaussian_galaxy_light(grid_dual, sigma_arcsec=1.0, peak_njy=1e5),
    )
    tmpl_dual = _make_perfect_template_for_visit(work_dual, run_stage_in_workspace, obs_idx=0)
    assert tmpl_dual.true_psf is not None
    sci_true, wt_true, diff_true = _run_visit_pipeline(
        work_dual,
        run_stage_in_workspace,
        ScienceAndDifference(match_estimated_psf=False),
        1,
        template_override=tmpl_dual,
        rotation=30.0,
    )
    sci_est, wt_est, diff_est = _run_visit_pipeline(
        work_dual,
        run_stage_in_workspace,
        ScienceAndDifference(match_estimated_psf=True),
        1,
        template_override=tmpl_dual,
        rotation=30.0,
    )
    _assert_planes_aligned(sci_true, wt_true, diff_true, expected_border_px=17)
    _assert_planes_aligned(sci_est, wt_est, diff_est, expected_border_px=17)
    assert sci_true is not None and diff_true is not None and sci_est is not None and diff_est is not None
    sl_j, sl_i = diff_true.valid_slices
    res_true = float(np.max(np.abs(diff_true.data[sl_j, sl_i]))) / float(np.max(sci_true.data[sl_j, sl_i]))
    res_est = float(np.max(np.abs(diff_est.data[sl_j, sl_i]))) / float(np.max(sci_est.data[sl_j, sl_i]))
    assert res_true < 5e-3
    assert res_est > 10.0 * res_true

    def _forbid_rotate(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("rotate_psf_kernel must not be invoked for isotropic GaussianPSFModel")

    monkeypatch.setattr(_sci_stage_mod, "rotate_psf_kernel", _forbid_rotate)
    obs_iso = _make_pixel_obstable(
        ra=[180.0, 180.0],
        dec=[0.0, 0.0],
        seeing=[0.8, 1.1],
        times=[60000.0, 60001.0],
        rotation=[0.0, 37.0],
    )
    info_iso = make_survey_from_obstable(obs_iso)
    comp_iso = _make_scene_components(
        make_nested_frame,
        comp_row,
        obs_dict,
        obs_list=[obs_dict(obs_idx=0, mjd=60000.0, flux=0.0, band="r")],
    )
    grid_iso = build_scene_grid(comp_iso, info_iso, image_cutout_size=51)
    work_iso = _seed_scene(
        make_workspace,
        run_stage_in_workspace,
        info_iso,
        comp_iso,
        psf_model=GaussianPSFModel(obs_iso),
        static_light=_make_gaussian_galaxy_light(grid_iso, sigma_arcsec=1.0, peak_njy=1e5),
    )
    tmpl_iso = _make_perfect_template_for_visit(work_iso, run_stage_in_workspace, obs_idx=0)
    sci_iso, wt_iso, diff_iso = _run_visit_pipeline(
        work_iso, run_stage_in_workspace, ScienceAndDifference(), 1, template_override=tmpl_iso, rotation=37.0
    )
    _assert_planes_aligned(sci_iso, wt_iso, diff_iso, expected_border_px=17)
