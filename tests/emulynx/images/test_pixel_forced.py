"""Unit tests for the survey-neutral ``emulynx.images.PixelForced`` stage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import emulynx.images._science as _science_mod
from emulynx import GaussianPSFModel
from emulynx.components import build_component_table
from emulynx.images import (
    ImagePlane,
    PerfectTemplates,
    PixelForced,
    SceneGrid,
    ScienceAndDifference,
)
from emulynx.images._photometry import evaluate_psf_photometry, prepare_psf_stamp
from emulynx.images.grid import build_scene_grid
from emulynx.images.psf import psf_native_half_width, render_native_psf_stamp
from emulynx.sampler import tangent_to_sky
from emulynx.stages import Stage, StaticLightStage
from emulynx.workspace import ColumnSpec, VisitContext, Workspace, empty_forced_targets_frame

from .conftest import (
    EllipticalPSFModel,
    FakeStaticLightPlane,
    NoisyEstimatedPSFModel,
    make_noise_obstable,
    make_survey_from_obstable,
)

_CORE_FORCED_COLS = (
    "scene_id",
    "obs_idx",
    "local_object_id",
    "obj_ra",
    "obj_dec",
    "forced_flux",
    "forced_fluxerr",
)
_SCI_FORCED_COLS = ("forced_science_flux", "forced_science_fluxerr")


def _write_product(work: Workspace, stage_idx: int, name: str, value: Any) -> None:
    """Write a single product into ``work`` inside a minimal write-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset(), writes=frozenset({name}), nested_specs={}):
        work[name] = value


def _read_product(work: Workspace, stage_idx: int, name: str) -> Any:
    """Read a single product from ``work`` inside a minimal read-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset({name}), writes=frozenset(), nested_specs={}):
        return work[name]


def _set_visit(work: Workspace, obs_idx: int) -> None:
    """Activate ``VisitContext`` for ``obs_idx`` on ``work``."""
    obs = work.survey_info.obstable
    raw_ps = obs["pixel_scale"]
    ps = float(raw_ps) if isinstance(raw_ps, int | float | np.floating) else float(raw_ps.iloc[obs_idx])
    rot = float(obs["rotation"].iloc[obs_idx]) if "rotation" in obs else 0.0
    vc = VisitContext(
        obs_idx=obs_idx,
        mjd=float(obs["time"].iloc[obs_idx]),
        filter=str(obs["filter"].iloc[obs_idx]),
        pixel_scale=ps,
        rotation=rot,
        psf_sigma=None,
        sigma_f=None,
    )
    work._set_visit(vc)


def _make_targets(
    scene_ids: list[int],
    obs_idxs: list[int],
    local_oids: list[int],
    ra: list[float],
    dec: list[float],
) -> pd.DataFrame:
    """Build a canonical ``forced_targets`` DataFrame for tests."""
    return pd.DataFrame(
        {
            "scene_id": np.asarray(scene_ids, dtype=np.int64),
            "obs_idx": np.asarray(obs_idxs, dtype=np.int64),
            "local_object_id": np.asarray(local_oids, dtype=np.int64),
            "obj_ra": np.asarray(ra, dtype=np.float64),
            "obj_dec": np.asarray(dec, dtype=np.float64),
        }
    )


def _gaussian_galaxy(grid: SceneGrid, *, sigma: float = 0.8, peak: float = 5e4) -> FakeStaticLightPlane:
    """Build a smooth 2D Gaussian ``FakeStaticLightPlane`` in oversampled units."""
    xx, yy = np.meshgrid(
        (grid.origin_i + np.arange(grid.nx, dtype=np.float64)) * grid.pixel_scale,
        (grid.origin_j + np.arange(grid.ny, dtype=np.float64)) * grid.pixel_scale,
        indexing="xy",
    )
    amp = peak / float(grid.oversampling * grid.oversampling)
    return FakeStaticLightPlane(grid, {"r": amp * np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))})


def _register_spy_producer(
    work: Workspace, product_name: str, *, stage_index: int, calls: list[str], value: Any = None
) -> None:
    """Register a visit-scoped ``on_demand`` spy producer recording reads of ``product_name``."""

    class _SpyStage(Stage):
        scope = "visit"
        on_demand = True
        writes = (product_name,)

        def run(self, w: Workspace) -> None:
            calls.append(product_name)
            w[product_name] = value

    work._register_on_demand(
        product_name,
        stage_index=stage_index,
        stage=_SpyStage(),
        reads=frozenset(),
        writes=frozenset({product_name}),
        nested_specs={},
        scope="visit",
    )


def _assert_canonical_empty_forced(df: pd.DataFrame, *, include_science_flux: bool) -> None:
    """Assert canonical columns, dtypes, and exact empty ``RangeIndex(0)`` on ``forced``."""
    expected_cols = _CORE_FORCED_COLS + (_SCI_FORCED_COLS if include_science_flux else ())
    assert tuple(df.columns) == expected_cols
    assert len(df) == 0
    pd.testing.assert_index_equal(df.index, pd.RangeIndex(0), exact=True)
    for col in ("scene_id", "obs_idx", "local_object_id"):
        assert df[col].dtype == np.dtype(np.int64)
    for col in expected_cols[3:]:
        assert df[col].dtype == np.dtype(np.float64)


def test_pixel_forced_configuration_and_validation() -> None:
    """Verify default/opt-out declarations, read-only property, and bool validation."""
    default = PixelForced()
    assert default.include_science_flux is True
    assert default.scope == "visit"
    assert default.on_demand is False
    assert default.params == {}
    assert default.writes == ("forced",)
    assert default.reads == ("forced_targets", "psf", "difference_image", "science_image")
    assert default.columns == (
        ColumnSpec("forced_science_flux", "forced", np.float64),
        ColumnSpec("forced_science_fluxerr", "forced", np.float64),
    )
    with pytest.raises(AttributeError):
        default.include_science_flux = False  # type: ignore[misc]

    no_sci = PixelForced(include_science_flux=False)
    assert no_sci.include_science_flux is False
    assert no_sci.params == {}
    assert no_sci.reads == ("forced_targets", "psf", "difference_image")
    assert no_sci.columns == ()

    for bad in (1, 0, "true", None):
        with pytest.raises(TypeError, match="include_science_flux"):
            PixelForced(include_science_flux=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("include_science_flux", [True, False])
def test_pixel_forced_empty_targets_and_none_diff_short_circuit_on_demand(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    include_science_flux: bool,
) -> None:
    """Empty targets and None difference_image emit isolated empty frames without lazy reads."""
    obs = make_noise_obstable(n_visits=1)
    info = make_survey_from_obstable(obs)
    stage = PixelForced(include_science_flux=include_science_flux)

    # Case 1: empty forced_targets never invokes psf, difference_image, or science_image.
    work_empty = make_workspace(survey_info=info, stamp_size=51)
    _set_visit(work_empty, 0)
    calls_empty: list[str] = []
    _register_spy_producer(work_empty, "psf", stage_index=0, calls=calls_empty)
    _register_spy_producer(work_empty, "difference_image", stage_index=1, calls=calls_empty)
    _register_spy_producer(work_empty, "science_image", stage_index=2, calls=calls_empty)
    _write_product(work_empty, 3, "forced_targets", empty_forced_targets_frame())

    run_stage_in_workspace(work_empty, stage, stage_idx=4)
    out_empty = _read_product(work_empty, 5, "forced")
    assert calls_empty == []
    _assert_canonical_empty_forced(out_empty, include_science_flux=include_science_flux)

    # Mutating returned empty DataFrame must not poison cached module empty template.
    out_empty.loc[0, "scene_id"] = 999
    out_empty["extra_col"] = 1.0
    run_stage_in_workspace(work_empty, stage, stage_idx=4)
    out_fresh = _read_product(work_empty, 5, "forced")
    _assert_canonical_empty_forced(out_fresh, include_science_flux=include_science_flux)

    # Case 2: non-empty forced_targets with difference_image=None never reads psf or science_image.
    work_none = make_workspace(survey_info=info, stamp_size=51)
    _set_visit(work_none, 0)
    calls_none: list[str] = []
    _register_spy_producer(work_none, "psf", stage_index=0, calls=calls_none)
    _register_spy_producer(work_none, "difference_image", stage_index=1, calls=calls_none, value=None)
    _register_spy_producer(work_none, "science_image", stage_index=2, calls=calls_none)
    targets = _make_targets([0], [0], [7], [180.0], [0.0])
    _write_product(work_none, 3, "forced_targets", targets)

    run_stage_in_workspace(work_none, stage, stage_idx=4)
    out_none = _read_product(work_none, 5, "forced")
    assert calls_none == ["difference_image"]
    _assert_canonical_empty_forced(out_none, include_science_flux=include_science_flux)


@pytest.mark.parametrize("noisy", [False, True])
def test_pixel_forced_zero_template_identity_and_include_science_opt_out(
    monkeypatch: pytest.MonkeyPatch,
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    noisy: bool,
) -> None:
    """Zero template yields diff==science forced photometry; galaxy subtraction separates them."""
    if not noisy:
        monkeypatch.setattr(
            _science_mod,
            "_draw_visit_unit_noise_grid",
            lambda *a, **kw: np.zeros(kw["rel_i_2d"].shape, dtype=np.float64),
        )
    obs = make_noise_obstable(n_visits=2, seeing=(0.8, 0.8), zp=1.0, read_noise=0.0, dark_current=0.0)
    info = make_survey_from_obstable(obs)
    ra_t1, dec_t1 = tangent_to_sky(0.3, -0.2, 180.0, 0.0)
    ra_t2, dec_t2 = tangent_to_sky(-1.0, 0.8, 180.0, 0.0)
    rows = [
        comp_row(0, 180.0, 0.0, lc=[obs_dict(0, 60000.0, 0.0, "r"), obs_dict(1, 60001.0, 0.0, "r")]),
        comp_row(
            1,
            float(ra_t1),
            float(dec_t1),
            lc=[obs_dict(1, 60001.0, 2000.0, "r")],
        ),
    ]
    comp = build_component_table({"SNIa": make_nested_frame(rows)}, survey_idx=0)
    targets = _make_targets(
        [0, 0], [1, 1], [0, 1], [float(ra_t1), float(ra_t2)], [float(dec_t1), float(dec_t2)]
    )

    # Zero-template identity (static_light=None).
    work = make_workspace(
        components=comp,
        survey_info=info,
        extra_lifetimes={"_science_diff_cache": "scene"},
        stamp_size=51,
        seed=13,
    )
    run_stage_in_workspace(work, StaticLightStage(), stage_idx=0)
    _set_visit(work, 1)
    run_stage_in_workspace(work, PerfectTemplates(), stage_idx=1)
    run_stage_in_workspace(work, ScienceAndDifference(), stage_idx=2)
    _write_product(work, 3, "forced_targets", targets)

    run_stage_in_workspace(work, PixelForced(include_science_flux=True), stage_idx=4)
    res_with = _read_product(work, 5, "forced")
    assert tuple(res_with.columns) == _CORE_FORCED_COLS + _SCI_FORCED_COLS
    np.testing.assert_allclose(res_with["forced_flux"], res_with["forced_science_flux"], rtol=1e-12)
    np.testing.assert_allclose(res_with["forced_fluxerr"], res_with["forced_science_fluxerr"], rtol=1e-12)

    run_stage_in_workspace(work, PixelForced(include_science_flux=False), stage_idx=4)
    res_without = _read_product(work, 5, "forced")
    assert tuple(res_without.columns) == _CORE_FORCED_COLS
    np.testing.assert_array_equal(res_without["forced_flux"], res_with["forced_flux"])
    np.testing.assert_array_equal(res_without["forced_fluxerr"], res_with["forced_fluxerr"])

    # Static galaxy present in both template and science -> science flux exceeds difference flux.
    if not noisy:
        grid = build_scene_grid(comp, info, image_cutout_size=51)
        work_gal = make_workspace(
            components=comp,
            survey_info=info,
            extra_lifetimes={"_science_diff_cache": "scene"},
            stamp_size=51,
            seed=13,
        )
        _write_product(work_gal, 0, "static_light", _gaussian_galaxy(grid))
        _set_visit(work_gal, 1)
        run_stage_in_workspace(work_gal, PerfectTemplates(), stage_idx=1)
        run_stage_in_workspace(work_gal, ScienceAndDifference(), stage_idx=2)
        gal_targets = _make_targets([0], [1], [0], [180.0], [0.0])
        _write_product(work_gal, 3, "forced_targets", gal_targets)
        run_stage_in_workspace(work_gal, PixelForced(include_science_flux=True), stage_idx=4)
        res_gal = _read_product(work_gal, 5, "forced")
        assert float(res_gal["forced_science_flux"].iloc[0]) > float(res_gal["forced_flux"].iloc[0]) + 100.0


def test_pixel_forced_uses_estimated_psf_and_handles_off_plane_or_nan_targets(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Evaluate psf.estimated on rotated planes and preserve off-plane/non-finite rows as NaN."""
    rotation = 35.0
    pixel_scale = 0.2
    obs = make_noise_obstable(n_visits=1, seeing=0.8, rotation=rotation, pixel_scale=pixel_scale)
    info = make_survey_from_obstable(obs)
    true_psf = GaussianPSFModel(obs)
    est_psf = EllipticalPSFModel(obs, sigma_x_arcsec=0.22, sigma_y_arcsec=0.52)
    dual_psf = NoisyEstimatedPSFModel(true_psf, est_psf)

    ny, nx = 55, 55
    valid_bounds = (5, 50, 5, 50)
    x_c, y_c = 27.3, 26.8
    h_est = psf_native_half_width(est_psf, 0, rotation=rotation)
    ix, iy = int(np.floor(x_c + 0.5)), int(np.floor(y_c + 0.5))
    offset = ((x_c - ix) * pixel_scale, (y_c - iy) * pixel_scale)
    src_stamp = render_native_psf_stamp(
        est_psf, 0, pixel_scale, half_width=h_est, rotation=rotation, center_offset=offset
    )

    diff_data = np.zeros((ny, nx), dtype=np.float64)
    diff_data[iy - h_est : iy + h_est + 1, ix - h_est : ix + h_est + 1] = 1500.0 * src_stamp
    sci_data = diff_data + 20.0
    diff_var = np.full((ny, nx), 9.0, dtype=np.float64)
    sci_var = np.full((ny, nx), 4.0, dtype=np.float64)
    diff_plane = ImagePlane(
        diff_data, diff_var, 180.0, 0.0, rotation, pixel_scale, -27, -27, valid_bounds=valid_bounds
    )
    sci_plane = ImagePlane(
        sci_data, sci_var, 180.0, 0.0, rotation, pixel_scale, -27, -27, valid_bounds=valid_bounds
    )

    ra_in, dec_in = diff_plane.pixel_to_sky(x_c, y_c)
    ra_off, dec_off = diff_plane.pixel_to_sky(200.0, 200.0)
    targets = _make_targets(
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [10, 11, 12, 13, 14],
        [float(ra_in), float(ra_off), np.nan, 180.0, 180.0],
        [float(dec_in), float(dec_off), 0.0, np.nan, 95.0],
    )

    work = make_workspace(survey_info=info, stamp_size=51)
    _write_product(work, 0, "psf", dual_psf)
    _set_visit(work, 0)
    _write_product(work, 1, "difference_image", diff_plane)
    _write_product(work, 2, "science_image", sci_plane)
    _write_product(work, 3, "forced_targets", targets)

    run_stage_in_workspace(work, PixelForced(include_science_flux=True), stage_idx=4)
    out = _read_product(work, 5, "forced")
    assert tuple(out.columns) == _CORE_FORCED_COLS + _SCI_FORCED_COLS
    pd.testing.assert_frame_equal(
        out[["scene_id", "obs_idx", "local_object_id", "obj_ra", "obj_dec"]],
        targets,
        check_exact=True,
        check_dtype=True,
    )

    est_place = prepare_psf_stamp(est_psf, 0, diff_plane, x_c, y_c, half_width=h_est)
    exp_df, exp_dfe, _ = evaluate_psf_photometry(diff_plane, est_place)
    exp_sf, exp_sfe, _ = evaluate_psf_photometry(sci_plane, est_place)
    true_place = prepare_psf_stamp(true_psf, 0, diff_plane, x_c, y_c)
    true_df, _, _ = evaluate_psf_photometry(diff_plane, true_place)

    assert float(out["forced_flux"].iloc[0]) == pytest.approx(exp_df, rel=1e-12)
    assert float(out["forced_fluxerr"].iloc[0]) == pytest.approx(exp_dfe, rel=1e-12)
    assert float(out["forced_science_flux"].iloc[0]) == pytest.approx(exp_sf, rel=1e-12)
    assert float(out["forced_science_fluxerr"].iloc[0]) == pytest.approx(exp_sfe, rel=1e-12)
    assert abs(float(out["forced_flux"].iloc[0]) - true_df) > 50.0

    for col in ("forced_flux", "forced_fluxerr", "forced_science_flux", "forced_science_fluxerr"):
        assert np.all(np.isnan(out[col].to_numpy(dtype=np.float64)[1:]))
