"""Unit and end-to-end tests for the StaticLight stage and survey-filter caching."""

from __future__ import annotations

import gc
import importlib.util
import math
import pickle
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.math_nodes.given_sampler import GivenValueList
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.components import ClassRound, ComponentTable, build_component_table
from emulynx.emulate import emulate_products
from emulynx.exceptions import CompatibilityError
from emulynx.images import GalaxyLight, StaticLight
from emulynx.images.static_light import _SURVEY_FILTER_CACHE, _survey_filter_names
from emulynx.pipeline_emulator import PipelineEmulator
from emulynx.sampler import sky_to_tangent
from emulynx.scenes import FriendsOfFriendsScenes
from emulynx.stages import Stage
from emulynx.tabular import GaussianCandidates, GaussianDetection, GaussianMeasurement
from emulynx.workspace import STANDARD_CORE_COLUMNS, ColumnSpec, Workspace


def _make_survey_from_obstable(obstable: ObsTable, *, name: str = "none") -> SurveyInfo:
    """Wrap an ObsTable in a minimal SurveyInfo for compatibility checks."""
    return SurveyInfo(obstable, passbands=None, noise_model=None, survey_name=name, validate=False)


def test_static_light_params_and_group_invariant_params_separation() -> None:
    """StaticLight declares scene/on_demand contract and separate exact invariant patterns."""
    stage = StaticLight(
        {"sn": {"host": "sky"}, "lensed_sn": {"lens_gal": "lens"}},
        lens_wrappers={"lensed_sn": "lens_wrap"},
    )
    assert stage.scope == "scene"
    assert stage.on_demand is True
    assert stage.reads == ("components",)
    assert stage.writes == ("static_light",)
    assert stage.params["sn"] == ("host.*",)
    assert stage.group_invariant_params["sn"] == ("host.*",)
    expected_lensed = ("lens_gal.*", "lens_wrap.lens_dec", "lens_wrap.lens_ra")
    assert stage.params["lensed_sn"] == expected_lensed
    assert stage.group_invariant_params["lensed_sn"] == expected_lensed
    assert "lens_wrap.*" not in stage.params["lensed_sn"]
    assert "lens_wrap.*" not in stage.group_invariant_params["lensed_sn"]
    assert stage.params is not stage.group_invariant_params

    restored = pickle.loads(pickle.dumps(stage))
    assert restored.params == stage.params
    assert restored.group_invariant_params == stage.group_invariant_params


@pytest.mark.parametrize("light", [{}, {"sn": {}}])
def test_static_light_empty_light_is_valid(light: dict[str, dict[str, str]]) -> None:
    """Empty light or class role mappings construct cleanly with empty parameter dicts."""
    stage = StaticLight(light)
    assert stage.params == {}
    assert stage.group_invariant_params == {}


@pytest.mark.parametrize(
    ("light", "lens_wrappers", "exc_type", "match"),
    [
        ({"sn": {"host": "unknown"}}, None, ValueError, "role"),
        ({"sn": {"host": "sky"}}, {"other": "lens_wrap"}, ValueError, "other"),
        ({"sn": {"host": "sky"}}, {"sn": "lens_wrap"}, ValueError, "sn"),
        ({"lensed_sn": {"lens_gal": "lens"}}, None, ValueError, "lensed_sn"),
        ({"lensed_sn": {"lens_gal": "lens"}}, {"lensed_sn": "lens_gal"}, ValueError, "match"),
        ({"sn": {"bad.node": "sky"}}, None, ValueError, r"\."),
        ({"lensed_sn": {"lens_gal": "lens"}}, {"lensed_sn": "bad.wrap"}, ValueError, r"\."),
        ({"": {"host": "sky"}}, None, ValueError, "non-empty"),
        ([("sn", {"host": "sky"})], None, TypeError, "Mapping"),
        ({"sn": ["host"]}, None, TypeError, "Mapping"),
        ({"lensed_sn": {"lens_gal": "lens"}}, ["lens_wrap"], TypeError, "Mapping"),
    ],
)
def test_static_light_init_validation(
    light: Any,
    lens_wrappers: Any,
    exc_type: type[Exception],
    match: str,
) -> None:
    """StaticLight rejects invalid roles, wrapper mappings, and malformed identifiers."""
    with pytest.raises(exc_type, match=match):
        StaticLight(light, lens_wrappers=lens_wrappers)


def test_static_light_check_compatibility_roles_and_survey(
    make_survey_info: Callable[..., SurveyInfo],
    seeing_only_obstable: ObsTable,
    make_seeing_obstable: Callable[..., ObsTable],
) -> None:
    """check_compatibility enforces uniform pixel_scale, PSF metadata, and active lens group_cols."""
    stage = StaticLight(
        {"sn": {"host": "sky"}, "lensed_sn": {"lens_gal": "lens"}},
        lens_wrappers={"lensed_sn": "lens_wrap"},
    )
    survey_ok = make_survey_info(name="none", pixel_scale=0.2, seeing=0.8)

    stage.check_compatibility(survey_ok, group_cols={"lensed_sn": "group_id"})
    stage.check_compatibility(survey_ok, group_cols=None, class_labels=("sn",))
    stage.check_compatibility(
        _make_survey_from_obstable(make_seeing_obstable(0.8, pixel_scale=0.2)),
        group_cols={"lensed_sn": "group_id"},
    )

    for bad_group_cols in (None, {"sn": "group_id"}, {"lensed_sn": ""}):
        with pytest.raises(CompatibilityError, match="lensed_sn"):
            stage.check_compatibility(
                survey_ok,
                group_cols=bad_group_cols,
                class_labels=("sn", "lensed_sn"),
            )

    with pytest.raises(CompatibilityError, match="pixel_scale"):
        stage.check_compatibility(
            _make_survey_from_obstable(seeing_only_obstable),
            group_cols={"lensed_sn": "group_id"},
        )

    base_df = pd.DataFrame(
        {
            "ra": [180.0, 180.01],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "filter": ["r", "g"],
            "seeing": [0.8, 0.9],
            "pixel_scale": [0.2, 0.25],
        }
    )
    with pytest.raises(CompatibilityError, match="uniform 'pixel_scale'"):
        stage.check_compatibility(
            _make_survey_from_obstable(ObsTable(base_df, survey_name="none")),
            group_cols={"lensed_sn": "group_id"},
        )

    no_psf_df = pd.DataFrame(
        {
            "ra": [180.0],
            "dec": [0.0],
            "time": [60000.0],
            "filter": ["r"],
        }
    )
    with pytest.raises(CompatibilityError, match="PSF"):
        stage.check_compatibility(
            _make_survey_from_obstable(ObsTable(no_psf_df, pixel_scale=0.2, survey_name="none")),
            group_cols={"lensed_sn": "group_id"},
        )


def _gal_cols(
    node: str,
    *,
    flux_r: Sequence[float],
    n: Sequence[float],
    r_eff: Sequence[float],
    q: Sequence[float],
    pa: Sequence[float],
    ra_gal: Sequence[float],
    dec_gal: Sequence[float],
) -> dict[str, list[float]]:
    """Build Arrow-ready single-component r-band galaxy parameter columns."""
    return {
        f"{node}.disk_flux_r": [float(v) for v in flux_r],
        f"{node}.disk_n": [float(v) for v in n],
        f"{node}.disk_r_eff": [float(v) for v in r_eff],
        f"{node}.disk_q": [float(v) for v in q],
        f"{node}.disk_pa": [float(v) for v in pa],
        f"{node}.ra_gal": [float(v) for v in ra_gal],
        f"{node}.dec_gal": [float(v) for v in dec_gal],
    }


def _pa_diff_deg(a_deg: float, b_deg: float) -> float:
    """Return shortest unsigned angular difference modulo 180 degrees."""
    return abs(((a_deg - b_deg + 90.0) % 180.0) - 90.0)


def _make_lensed_pair_frame(
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    *,
    row_ids: Sequence[int],
    system_id: int = 0,
    lens_ra: float = 180.0,
    lens_dec: float = 0.0,
    flux_r: Sequence[float] = (120.0, 120.0),
    image_x: Sequence[float] = (0.6, -0.6),
    ra_list: Sequence[float] = (180.0 + 0.6 / 3600.0, 180.0 - 0.6 / 3600.0),
) -> Any:
    """Build a synthetic 2-image grouped lensed frame with NaN centre=None lens coords."""
    rows = [
        comp_row(row_id=rid, ra=ra, dec=lens_dec, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=50.0, band="r")])
        for rid, ra in zip(row_ids, ra_list, strict=True)
    ]
    n_rows = len(rows)
    params = {
        **_gal_cols(
            "lens_gal",
            flux_r=flux_r,
            n=[2.0] * n_rows,
            r_eff=[0.4] * n_rows,
            q=[0.8] * n_rows,
            pa=[20.0] * n_rows,
            ra_gal=[math.nan] * n_rows,
            dec_gal=[math.nan] * n_rows,
        ),
        "lens_wrap.system_id": [system_id] * n_rows,
        "lens_wrap.lens_ra": [lens_ra] * n_rows,
        "lens_wrap.lens_dec": [lens_dec] * n_rows,
        "lens_wrap.image_x": list(image_x),
    }
    return make_nested_frame(rows, params=params)


class _StaticLightMeasureStage(Stage):
    """Test consumer stage recording rendered flux, PA, and positional offsets into objects."""

    scope = "scene"
    reads = ("components", "static_light")
    writes = ("objects",)
    provides_columns = {"objects": STANDARD_CORE_COLUMNS["objects"]}
    columns = (
        ColumnSpec("cls_tag", "object", str),
        ColumnSpec("total_flux", "object", float),
        ColumnSpec("measured_pa_deg", "object", float),
        ColumnSpec("peak_di", "object", float),
        ColumnSpec("peak_dj", "object", float),
        ColumnSpec("offset_px", "object", float),
        ColumnSpec("n_jobs", "object", int),
    )

    def __init__(self, *, measure_pixels: bool = True) -> None:
        self._measure_pixels = measure_pixels

    def run(self, work: Workspace) -> None:
        comps = work["components"]
        plane = work["static_light"]
        assert plane is not None
        grid = plane.grid
        cls_tag = "sn" if "sn" in comps.params else "lensed_sn"
        total_flux = measured_pa = peak_di = peak_dj = offset_px = math.nan
        if self._measure_pixels:
            data = plane.image("r").data
            total_flux = float(data.sum())
            if cls_tag == "sn":
                ii, jj = np.meshgrid(
                    np.arange(grid.nx, dtype=np.float64), np.arange(grid.ny, dtype=np.float64)
                )
                xx, yy = grid.pixel_to_plane(ii, jj)
                w = np.maximum(data, 0.0)
                wsum = float(w.sum())
                mx, my = float(np.sum(w * xx) / wsum), float(np.sum(w * yy) / wsum)
                mxx = float(np.sum(w * (xx - mx) ** 2) / wsum)
                myy = float(np.sum(w * (yy - my) ** 2) / wsum)
                mxy = float(np.sum(w * (xx - mx) * (yy - my)) / wsum)
                measured_pa = math.degrees(0.5 * math.atan2(2.0 * mxy, myy - mxx)) % 180.0
                host_ra = float(comps.params["sn"]["host.ra_gal"].iloc[0])
                host_dec = float(comps.params["sn"]["host.dec_gal"].iloc[0])
                exp_x, exp_y = sky_to_tangent(host_ra, host_dec, grid.ra0, grid.dec0)
                peak_di = (mx - float(exp_x)) / grid.pixel_scale
                peak_dj = (my - float(exp_y)) / grid.pixel_scale
                offset_px = math.hypot(float(exp_x), float(exp_y)) / grid.pixel_scale
            elif "lens_wrap.lens_ra" in comps.params["lensed_sn"].columns:
                lens_ra = float(comps.params["lensed_sn"]["lens_wrap.lens_ra"].iloc[0])
                lens_dec = float(comps.params["lensed_sn"]["lens_wrap.lens_dec"].iloc[0])
                exp_x, exp_y = sky_to_tangent(lens_ra, lens_dec, grid.ra0, grid.dec0)
                exp_i, exp_j = grid.plane_to_pixel(exp_x, exp_y)
                peak_j, peak_i = np.unravel_index(int(np.argmax(data)), data.shape)
                peak_di = float(peak_i) - float(exp_i)
                peak_dj = float(peak_j) - float(exp_j)
                offset_px = math.hypot(float(exp_x), float(exp_y)) / grid.pixel_scale
        work["objects"] = pd.DataFrame(
            {
                "scene_id": np.array([work.scene.scene_id], dtype=np.int64),
                "local_object_id": np.array([0], dtype=np.int64),
                "ra": np.array([grid.ra0], dtype=np.float64),
                "dec": np.array([grid.dec0], dtype=np.float64),
                "ra_err": np.array([0.0], dtype=np.float64),
                "dec_err": np.array([0.0], dtype=np.float64),
                "n_detections": np.array([0], dtype=np.int64),
                "first_mjd": np.array([60000.0], dtype=np.float64),
                "last_mjd": np.array([60000.0], dtype=np.float64),
                "cls_tag": pd.Series([cls_tag], dtype=pd.StringDtype()),
                "total_flux": np.array([total_flux], dtype=np.float64),
                "measured_pa_deg": np.array([measured_pa], dtype=np.float64),
                "peak_di": np.array([peak_di], dtype=np.float64),
                "peak_dj": np.array([peak_dj], dtype=np.float64),
                "offset_px": np.array([offset_px], dtype=np.float64),
                "n_jobs": np.array([len(plane._jobs)], dtype=np.int64),
            }
        )


def test_static_light_on_demand_not_executed_when_unread(
    monkeypatch: pytest.MonkeyPatch,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """StaticLight.run is never invoked when downstream stages never read work['static_light']."""
    calls = 0
    orig_run = StaticLight.run

    def _spy_run(self: StaticLight, work: Workspace) -> None:
        nonlocal calls
        calls += 1
        orig_run(self, work)

    monkeypatch.setattr(StaticLight, "run", _spy_run)
    si = make_survey_info(name="none", n_visits=1, filters=["r"], pixel_scale=0.2, seeing=0.8)
    nf = make_nested_frame(
        [comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=500.0, band="r")])],
        params=_gal_cols(
            "host",
            flux_r=[100.0],
            n=[1.0],
            r_eff=[0.4],
            q=[0.7],
            pa=[15.0],
            ra_gal=[180.0],
            dec_gal=[0.0],
        ),
    )
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            StaticLight({"sn": {"host": "sky"}}),
            GaussianCandidates(),
            GaussianDetection(),
            GaussianMeasurement(),
        ],
        stamp_size=51,
    )
    out = emulate_products({"sn": nf}, si, emulators={"none": emu}, rng=3, progress_bar=False)
    assert "none" in out
    assert calls == 0

    emu_read = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            StaticLight({"sn": {"host": "sky"}}),
            _StaticLightMeasureStage(measure_pixels=False),
        ],
        stamp_size=51,
    )
    out_read = emulate_products({"sn": nf}, si, emulators={"none": emu_read}, rng=3, progress_bar=False)
    assert len(out_read["none"]) == 1
    assert calls == 1


def test_static_light_filter_cache_empty_and_missing_params(
    monkeypatch: pytest.MonkeyPatch,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Filter cache hits O(1), invalidates on same-length overwrite, frees via weakref, and fails loudly."""
    obs = ObsTable(
        {
            "ra": [180.0, 180.01],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "filter": ["g", "g"],
            "seeing": [0.8, 0.8],
        },
        pixel_scale=0.2,
        survey_name="none",
    )
    si = _make_survey_from_obstable(obs)
    nf = make_nested_frame(
        [comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=10.0, band="r")])],
        params=_gal_cols(
            "host",
            flux_r=[25.0],
            n=[1.0],
            r_eff=[0.4],
            q=[0.8],
            pa=[0.0],
            ra_gal=[180.0],
            dec_gal=[0.0],
        ),
    )
    ct = build_component_table({"sn": nf}, survey_idx=0, params={"sn": ("host.*",)})
    stage = StaticLight({"sn": {"host": "sky"}})

    unique_calls = 0
    orig_unique = pd.unique

    def _spy_unique(values: Any) -> Any:
        nonlocal unique_calls
        unique_calls += 1
        return orig_unique(values)

    monkeypatch.setattr(pd, "unique", _spy_unique)
    assert _survey_filter_names(obs) == ("g",)
    assert _survey_filter_names(obs) == ("g",)
    w1 = make_workspace(survey_info=si, components=ct)
    run_stage_in_workspace(w1, stage)
    assert unique_calls == 1
    p1 = w1._get_internal("static_light")
    assert p1 is not None and p1._survey_bands == ("g",)

    obs.add_column("filter", ["r", "i"], overwrite=True)
    w2 = make_workspace(survey_info=si, components=ct)
    run_stage_in_workspace(w2, stage)
    assert _survey_filter_names(obs) == ("i", "r")
    assert unique_calls == 2
    p2 = w2._get_internal("static_light")
    assert p2 is not None and p2._survey_bands == ("i", "r")

    cache_size_before = len(_SURVEY_FILTER_CACHE)
    wr = weakref.ref(obs)
    del obs, si, w1, w2, p1, p2
    gc.collect()
    assert wr() is None
    assert len(_SURVEY_FILTER_CACHE) < cache_size_before

    # Scalar filter kwarg and empty light={} zero Fourier plane work without [images].
    scalar_obs = ObsTable(
        {"ra": [180.0], "dec": [0.0], "time": [60000.0], "seeing": [0.8]},
        pixel_scale=0.2,
        filter="r",
        survey_name="none",
    )
    empty_work = make_workspace(survey_info=_make_survey_from_obstable(scalar_obs), components=ct)
    run_stage_in_workspace(empty_work, StaticLight({}))
    empty_plane = empty_work._get_internal("static_light")
    assert empty_plane is not None
    assert empty_plane._survey_bands == ("r",)
    assert np.all(empty_plane.fourier("r") == 0.0)
    assert np.all(empty_plane.image("r").data == 0.0)

    # Empty class role map skips cleanly; active class missing from components.params raises KeyError.
    si_r = make_survey_info(name="none", n_visits=1, filters=["r"], pixel_scale=0.2, seeing=0.8)
    ct_no_params = ComponentTable(ct.survey_idx, ct.components, ct.observations, {})
    skip_work = make_workspace(survey_info=si_r, components=ct_no_params)
    run_stage_in_workspace(skip_work, StaticLight({"sn": {}}))
    skip_plane = skip_work._get_internal("static_light")
    assert skip_plane is not None and skip_plane._jobs == ()

    with pytest.raises(KeyError, match="sn"):
        run_stage_in_workspace(make_workspace(survey_info=si_r, components=ct_no_params), stage)


def test_static_light_group_id_deduplication_and_additive_systems(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """Two same-class lens groups each render once and sum additively with unrelated sky systems."""
    pytest.importorskip("astrophot")
    pytest.importorskip("torch")

    f0, f1, f_sky = 120.0, 200.0, 80.0
    si = make_survey_info(name="none", n_visits=1, filters=["r"], pixel_scale=0.2, seeing=0.8)
    g0_nf = _make_lensed_pair_frame(
        make_nested_frame, comp_row, obs_dict, row_ids=[0, 1], system_id=0, flux_r=[f0, f0]
    )
    g1_nf = _make_lensed_pair_frame(
        make_nested_frame,
        comp_row,
        obs_dict,
        row_ids=[2, 3],
        system_id=1,
        lens_ra=180.002,
        flux_r=[f1, f1],
        ra_list=[180.002 + 0.6 / 3600.0, 180.002 - 0.6 / 3600.0],
    )
    sky_nf = make_nested_frame(
        [comp_row(row_id=0, ra=180.001, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=40.0, band="r")])],
        params=_gal_cols(
            "host",
            flux_r=[f_sky],
            n=[1.0],
            r_eff=[0.4],
            q=[0.8],
            pa=[30.0],
            ra_gal=[180.001],
            dec_gal=[0.0],
        ),
    )
    stage = StaticLight(
        {"lensed_sn": {"lens_gal": "lens"}, "sn": {"host": "sky"}},
        lens_wrappers={"lensed_sn": "lens_wrap"},
    )
    ct = build_component_table(
        {"lensed_sn": (ClassRound((g0_nf, g1_nf)),), "sn": sky_nf},
        survey_idx=0,
        group_cols={"lensed_sn": "lens_wrap.system_id"},
        params=stage.params,
        group_invariant_params=stage.group_invariant_params,
    )
    work = make_workspace(survey_info=si, components=ct)
    run_stage_in_workspace(work, stage)
    plane = work._get_internal("static_light")
    assert plane is not None
    assert len(plane._jobs) == 3
    assert float(plane.image("r").data.sum()) == pytest.approx(f0 + f1 + f_sky, rel=1e-2)


def test_static_light_group_invariant_mismatch_in_memory_and_parquet(
    tmp_path: Path,
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
) -> None:
    """Group-invariant validation accepts NaN lens coords and rejects perturbed galaxy params."""
    has_images = (
        importlib.util.find_spec("astrophot") is not None and importlib.util.find_spec("torch") is not None
    )
    si = make_survey_info(name="none", n_visits=1, filters=["r"], pixel_scale=0.2, seeing=0.8)
    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            StaticLight({"lensed_sn": {"lens_gal": "lens"}}, lens_wrappers={"lensed_sn": "lens_wrap"}),
            _StaticLightMeasureStage(measure_pixels=has_images),
        ],
        stamp_size=51,
    )

    def _one_row(rid: int, flux: float, ix: float) -> Any:
        return _make_lensed_pair_frame(
            make_nested_frame,
            comp_row,
            obs_dict,
            row_ids=[rid],
            flux_r=[flux],
            image_x=[ix],
            ra_list=[180.0 + ix / 3600.0],
        )

    good_p0, good_p1, bad_p1 = _one_row(0, 120.0, 0.6), _one_row(1, 120.0, -0.6), _one_row(1, 125.0, -0.6)
    good_paths = [tmp_path / "good_p0.parquet", tmp_path / "good_p1.parquet"]
    bad_paths = [good_paths[0], tmp_path / "bad_p1.parquet"]
    good_p0.to_parquet(good_paths[0])
    good_p1.to_parquet(good_paths[1])
    bad_p1.to_parquet(bad_paths[1])

    em_kwargs: dict[str, Any] = {
        "emulators": {"none": emu},
        "group_cols": {"lensed_sn": "lens_wrap.system_id"},
        "rng": 5,
        "progress_bar": False,
    }
    mem_cat = emulate_products({"lensed_sn": ClassRound((good_p0, good_p1))}, si, **em_kwargs)["none"]
    pq_cat = emulate_products({"lensed_sn": good_paths}, si, **em_kwargs)["none"]
    assert int(mem_cat["n_jobs"].iloc[0]) == 1
    assert int(pq_cat["n_jobs"].iloc[0]) == 1
    if has_images:
        assert float(pq_cat["total_flux"].iloc[0]) == pytest.approx(120.0, rel=1e-2)

    with pytest.raises(ValueError, match="lens_gal"):
        emulate_products({"lensed_sn": ClassRound((good_p0, bad_p1))}, si, **em_kwargs)
    with pytest.raises(ValueError, match="lens_gal"):
        emulate_products({"lensed_sn": bad_paths}, si, **em_kwargs)


def test_static_light_sky_pa_and_resolved_strong_lens_e2e(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """Real lightcurvelynx + GalaxyLight E2E checks sky PA (< 0.5 deg) and lens peak (< 0.5 px)."""
    pytest.importorskip("astrophot")
    pytest.importorskip("torch")

    si = make_survey_info(name="none", n_visits=1, filters=["r"], pixel_scale=0.2, seeing=0.7, noise_err=None)
    si.obstable.radius = 1.75
    sim_kw = dict(survey_info=si, apply_saturation=False, progress_bar=False)

    target_pa = 37.0
    sn = ConstantSEDModel(brightness=100.0, ra=180.0, dec=0.0, redshift=0.2, t0=60000.0, node_label="sn")
    host = GalaxyLight(
        {"disk": {"flux": {"r": 90.0}, "n": 1.0, "r_eff": 0.6, "q": 0.4, "pa": target_pa}},
        ra=sn.ra,
        dec=sn.dec,
        offset=(1.2, -0.7),
        node_label="host",
    )
    sn.add_parameter("host", host.ra_gal)
    sn_res = simulate_lightcurves(sn, num_samples=1, rng=np.random.default_rng(1), **sim_kw)

    f_lens = 140.0
    src = ConstantSEDModel(brightness=200.0, ra=181.0, dec=0.0, redshift=0.5, t0=60000.0, node_label="src")
    lens_gal = GalaxyLight(
        {"disk": {"flux": {"r": f_lens}, "n": 2.0, "r_eff": 0.4, "q": 0.8, "pa": 20.0}},
        centre=None,
        offset=None,
        node_label="lens_gal",
    )
    src.add_parameter("lens_gal", lens_gal.ra_gal)
    gv = lambda vals: GivenValueList(np.array(vals), stateful=False)  # noqa: E731
    lens_model = ResolvedStrongLensModel(
        src,
        source_x=0.1,
        source_y=-0.05,
        image_x=gv([[1.2, -0.3]]),
        image_y=gv([[0.5, -0.1]]),
        macro_magnifications=gv([[2.5, 1.5]]),
        time_delays=gv([[0.0, 3.0]]),
        num_images=gv([2]),
        node_label="lens_wrap",
    )
    lensed_res = simulate_lightcurves(
        lens_model, num_samples=1, batch_size=1, rng=np.random.default_rng(2), **sim_kw
    )

    emu = PipelineEmulator(
        [
            FriendsOfFriendsScenes(interaction_radius=10.0),
            StaticLight(
                {"sn": {"host": "sky"}, "lensed_sn": {"lens_gal": "lens"}},
                lens_wrappers={"lensed_sn": "lens_wrap"},
            ),
            _StaticLightMeasureStage(),
        ],
        stamp_size=51,
    )
    catalog = emulate_products(
        {"sn": sn_res, "lensed_sn": lensed_res},
        si,
        emulators={"none": emu},
        group_cols={"lensed_sn": "lens_wrap.system_id"},
        rng=7,
        progress_bar=False,
    )["none"]

    assert len(catalog) == 2
    by_cls = {str(r["cls_tag"]): r for _, r in catalog.iterrows()}
    assert _pa_diff_deg(float(by_cls["sn"]["measured_pa_deg"]), target_pa) < 0.5
    assert float(by_cls["sn"]["offset_px"]) > 2.0
    assert abs(float(by_cls["sn"]["peak_di"])) < 0.5
    assert abs(float(by_cls["sn"]["peak_dj"])) < 0.5
    assert float(by_cls["sn"]["total_flux"]) == pytest.approx(90.0, rel=1e-2)
    assert float(by_cls["lensed_sn"]["total_flux"]) == pytest.approx(f_lens, rel=1e-2)
    assert float(by_cls["lensed_sn"]["offset_px"]) > 2.0
    assert abs(float(by_cls["lensed_sn"]["peak_di"])) < 0.5
    assert abs(float(by_cls["lensed_sn"]["peak_dj"])) < 0.5


def test_static_light_run_band_varying_and_invalid_center(
    make_survey_info: Callable[..., SurveyInfo],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
) -> None:
    """StaticLight.run extracts band-varying morphology and rejects NaN sky centers."""
    si = make_survey_info(name="none", n_visits=2, filters=["g", "r"], pixel_scale=0.2, seeing=0.8)
    params = {
        "host.disk_flux_g": [50.0],
        "host.disk_flux_r": [70.0],
        "host.disk_n": [1.0],
        "host.disk_r_eff_g": [0.3],
        "host.disk_r_eff_r": [0.6],
        "host.disk_q": [0.8],
        "host.disk_pa": [10.0],
        "host.ra_gal": [180.0],
        "host.dec_gal": [0.0],
    }
    nf = make_nested_frame(
        [comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=10.0, band="r")])],
        params=params,
    )
    stage = StaticLight({"sn": {"host": "sky"}})
    ct = build_component_table({"sn": nf}, survey_idx=0, params=stage.params)
    work = make_workspace(survey_info=si, components=ct)
    run_stage_in_workspace(work, stage)
    plane = work._get_internal("static_light")
    assert plane is not None
    comp_job = plane._jobs[0].components[0]
    assert isinstance(comp_job.morph, dict)
    assert comp_job.morph["g"].r_eff == 0.3
    assert comp_job.morph["r"].r_eff == 0.6

    bad_nf = make_nested_frame(
        [comp_row(row_id=0, ra=180.0, dec=0.0, lc=[obs_dict(obs_idx=0, mjd=60000.0, flux=10.0, band="r")])],
        params={**params, "host.ra_gal": [math.nan]},
    )
    bad_ct = build_component_table({"sn": bad_nf}, survey_idx=0, params=stage.params)
    with pytest.raises(ValueError, match="host"):
        run_stage_in_workspace(make_workspace(survey_info=si, components=bad_ct), stage)
