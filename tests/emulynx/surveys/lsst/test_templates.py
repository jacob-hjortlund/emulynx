"""Unit tests for ``emulynx.surveys.lsst.templates.Templates``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import ArrayLike

import emulynx as elx
from emulynx import Stage, StaticLightStage, VisitContext, Workspace
from emulynx import images as img
from emulynx.components import build_component_table
from emulynx.exceptions import CompatibilityError
from emulynx.images import Gaussian, Template, UsePSF
from emulynx.images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from emulynx.images.templates import _COADD_CACHE_PRODUCT, _SceneTemplateCache
from emulynx.surveys.lsst.templates import LSST_DEFAULT_EXT_COEFF, Templates
from emulynx.workspace import STANDARD_CORE_COLUMNS


@pytest.fixture
def make_lsst_survey(make_passbands: Any) -> Callable[..., SurveyInfo]:
    """Return a builder for lightweight ``SurveyInfo`` instances with pixel-variance metadata."""

    def _build(
        *,
        filters: Sequence[str] = ("r", "r"),
        times: Sequence[float] | None = None,
        seeing: ArrayLike | None = None,
        psf_footprint: ArrayLike | None = None,
        airmass: ArrayLike | None = None,
        ext_coeff: Any = None,
        eff_time_zp_scale: ArrayLike | None = None,
        pixel_scale: float = 0.2,
        survey_values: Mapping[str, Any] | None = None,
        extra_cols: Mapping[str, ArrayLike] | None = None,
    ) -> SurveyInfo:
        n = len(filters)
        data: dict[str, Any] = {
            "ra": np.full(n, 180.0, dtype=np.float64),
            "dec": np.full(n, 0.0, dtype=np.float64),
            "time": np.arange(n, dtype=np.float64) + 60000.0 if times is None else np.asarray(times, float),
            "filter": list(filters),
            "rotation": np.zeros(n, dtype=np.float64),
        }
        opt = {"seeing": seeing, "psf_footprint": psf_footprint, "airmass": airmass, "ext_coeff": ext_coeff}
        opt["effTimeZeroPointScale"] = eff_time_zp_scale
        data |= {k: np.asarray(v, dtype=np.float64) for k, v in opt.items() if v is not None}
        if extra_cols is not None:
            data |= {k: np.asarray(v, dtype=np.float64) for k, v in extra_cols.items()}
        sv: dict[str, Any] = {"pixel_scale": pixel_scale, "zp": 1.0, "sky_bg_e": 100.0}
        sv |= {"read_noise": 5.0, "dark_current": 0.0, "exptime": 30.0, "nexposure": 2}
        if survey_values is not None:
            sv.update(survey_values)
        obs = ObsTable(pd.DataFrame(data), radius=1.75, survey_name="lsst", **sv)
        bands = tuple(dict.fromkeys(filters)) or ("r",)
        pb = make_passbands(bands, survey="lsst")
        return SurveyInfo(obs, passbands=pb, noise_model=None, survey_name="lsst", validate=False)

    return _build


def _filter_kept(
    stage: Templates, info: SurveyInfo, band: str = "r", obs_idx: Sequence[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``_filter_quality_and_seeing`` on all or selected rows of ``info.obstable``."""
    n = len(info.obstable)
    idx = np.arange(n, dtype=np.int64) if obs_idx is None else np.asarray(obs_idx, dtype=np.int64)
    return stage._filter_quality_and_seeing(info.obstable, idx, band)


def test_lsst_templates_constructor_defaults_and_validation() -> None:
    """Verify default parameter values, ``ext_coeff`` normalization, and argument validation."""
    assert LSST_DEFAULT_EXT_COEFF == {"u": 0.458, "g": 0.208, "r": 0.122, "i": 0.074, "z": 0.057, "y": 0.095}

    stage = Templates()
    assert (stage.min_visits, stage.max_seeing, stage.min_eff_time_zp_scale) == (1, 1.4, 0.75)
    assert (stage.release_interval, stage.release_lag, stage.survey_start) == (365.25, 365.25, None)
    assert (stage.quantile_max, stage.n_visits_min, stage.pre_release_max_visits) == (0.33, 12, 12)
    assert stage.ext_coeff is None
    assert stage.astrometric_error == DEFAULT_ASTROMETRIC_ERROR_ARCSEC == 0.010
    assert stage.cell_size_px == DEFAULT_DETECTOR_CELL_PX == 4000

    scalar_stage = Templates(ext_coeff=-0.122, survey_start=60000.0)
    assert scalar_stage.ext_coeff == pytest.approx(0.122) and scalar_stage.survey_start == 60000.0

    src_map = {"r": -0.122, "g": 0.208}
    map_stage = Templates(ext_coeff=MappingProxyType(src_map))
    assert type(map_stage.ext_coeff) is dict and map_stage.ext_coeff == {"r": 0.122, "g": 0.208}
    src_map["r"] = 9.9
    assert map_stage.ext_coeff["r"] == 0.122


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"max_seeing": 0.0}, ValueError),
        ({"max_seeing": True}, ValueError),
        ({"min_eff_time_zp_scale": -0.1}, ValueError),
        ({"release_interval": 0.0}, ValueError),
        ({"release_lag": -1.0}, ValueError),
        ({"survey_start": float("nan")}, ValueError),
        ({"quantile_max": 0.0}, ValueError),
        ({"quantile_max": 1.01}, ValueError),
        ({"n_visits_min": 0}, ValueError),
        ({"n_visits_min": True}, TypeError),
        ({"pre_release_max_visits": 0}, ValueError),
        ({"ext_coeff": float("inf")}, ValueError),
        ({"ext_coeff": {"": 0.1}}, ValueError),
        ({"ext_coeff": {1: 0.1}}, ValueError),
        ({"ext_coeff": {"r": float("nan")}}, ValueError),
    ],
)
def test_lsst_templates_constructor_rejects_invalid_args(
    kwargs: dict[str, Any], exc_type: type[Exception]
) -> None:
    """Reject booleans, non-finite floats, invalid keys, and out-of-range constructor args."""
    with pytest.raises(exc_type):
        Templates(**kwargs)


def test_lsst_templates_seeing_cut_exact_boundary(make_lsst_survey: Callable[..., SurveyInfo]) -> None:
    """Verify exact seeing boundary on seeing-only tables and ``psf_footprint`` conversion precedence."""
    stage = Templates()
    info_seeing = make_lsst_survey(filters=("r",) * 3, seeing=(1.4, 1.401, 0.8), airmass=(1.0,) * 3)
    stage.check_compatibility(info_seeing)
    kept_idx, kept_seeing = _filter_kept(stage, info_seeing)
    np.testing.assert_array_equal(kept_idx, np.array([0, 2], dtype=np.int64))
    assert (kept_seeing[0], kept_seeing[1]) == (1.4, 0.8)

    pixel_scale, raw_fp = 0.2, np.array([15.0, 20.0, 120.0], dtype=np.float64)
    expected_fwhm = pixel_scale * np.sqrt(raw_fp * (2.0 * math.log(2.0) / math.pi))
    assert expected_fwhm[0] < 1.4 < expected_fwhm[2]
    info_fp = make_lsst_survey(
        filters=("r",) * 3,
        psf_footprint=raw_fp,
        seeing=(9.9, 9.9, 0.1),  # Must be ignored when psf_footprint is present.
        airmass=(1.0,) * 3,
        pixel_scale=pixel_scale,
    )
    stage.check_compatibility(info_fp)
    fp_idx, fp_seeing = _filter_kept(stage, info_fp)
    np.testing.assert_array_equal(fp_idx, np.array([0, 1], dtype=np.int64))
    np.testing.assert_array_equal(fp_seeing, expected_fwhm[:2])


def test_lsst_templates_transparency_and_four_tier_precedence(
    make_lsst_survey: Callable[..., SurveyInfo], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact ZP cutoff, strict 4-tier ``ext_coeff`` precedence, and zero ``filter`` scans."""
    # Exact clear-sky boundary: d = |k| * (airmass - 1) = 0.156 passes, 0.157 fails.
    exact_stage = Templates(ext_coeff=1.0)
    info_exact = make_lsst_survey(filters=("r",) * 3, seeing=(0.8,) * 3, airmass=(1.0, 1.156, 1.157))
    exact_stage.check_compatibility(info_exact)
    np.testing.assert_array_equal(_filter_kept(exact_stage, info_exact)[0], [0, 1])

    # Tier 0: direct effTimeZeroPointScale succeeds without airmass/ext_coeff even for unknown bands.
    default_stage = Templates()
    info_t0 = make_lsst_survey(filters=("J",) * 3, seeing=(0.8,) * 3, eff_time_zp_scale=(0.75, 0.749, 1.0))
    assert "airmass" not in info_t0.obstable and "ext_coeff" not in info_t0.obstable
    default_stage.check_compatibility(info_t0)
    np.testing.assert_array_equal(_filter_kept(default_stage, info_t0, "J")[0], [0, 2])

    # Tier 1: explicit scalar/mapping overrides ObsTable ext_coeff (abs(k) applied).
    info_t1 = make_lsst_survey(seeing=(0.8, 0.8), airmass=(1.1, 1.4), ext_coeff=(-10.0, -10.0))
    for explicit in (0.5, -0.5, {"r": 0.5}, {"r": -0.5}):
        t1_stage = Templates(ext_coeff=explicit)
        t1_stage.check_compatibility(info_t1)
        np.testing.assert_array_equal(_filter_kept(t1_stage, info_t1)[0], [0])

    # Tier 2: ObsTable ext_coeff (scalar, mapping, mixed-sign per-row Series) overrides defaults.
    info_t2_s = make_lsst_survey(seeing=(0.8, 0.8), airmass=(1.1, 1.2), survey_values={"ext_coeff": -1.0})
    info_t2_m = make_lsst_survey(
        filters=("r", "r", "g"),
        seeing=(0.8,) * 3,
        airmass=(1.1, 1.2, 1.2),
        survey_values={"ext_coeff": {"r": -1.0, "g": -0.2}},
    )
    info_t2_c = make_lsst_survey(
        filters=("r",) * 4, seeing=(0.8,) * 4, airmass=(1.2,) * 4, ext_coeff=(-1.0, -0.1, 1.0, 0.1)
    )
    for info, idx, exp in ((info_t2_s, None, [0]), (info_t2_m, [0, 1], [0]), (info_t2_c, None, [1, 3])):
        default_stage.check_compatibility(info)
        np.testing.assert_array_equal(_filter_kept(default_stage, info, obs_idx=idx)[0], exp)

    # Tier 3: LSST_DEFAULT_EXT_COEFF fallback (u: 0.458*0.4 fails; z: 0.057*0.4 passes).
    info_t3 = make_lsst_survey(filters=("u", "z"), seeing=(0.8, 0.8), airmass=(1.4, 1.4))
    default_stage.check_compatibility(info_t3)
    assert _filter_kept(default_stage, info_t3, "u", [0])[0].size == 0
    np.testing.assert_array_equal(_filter_kept(default_stage, info_t3, "z", [1])[0], [1])

    # Scalar, mapping, and default ext_coeff paths never scan obstable["filter"].
    orig_getitem, filter_reads = ObsTable.__getitem__, []

    def _spy_getitem(self: ObsTable, key: Any) -> Any:
        if key == "filter":
            filter_reads.append(key)
        return orig_getitem(self, key)

    monkeypatch.setattr(ObsTable, "__getitem__", _spy_getitem)
    for stage, info, band, idx in (
        (Templates(ext_coeff=0.5), info_t1, "r", None),
        (Templates(ext_coeff={"r": 0.5}), info_t1, "r", None),
        (default_stage, info_t2_s, "r", None),
        (default_stage, info_t2_m, "r", [0, 1]),
        (default_stage, info_t3, "u", [0]),
    ):
        _filter_kept(stage, info, band, idx)
    assert filter_reads == []


@pytest.mark.parametrize(
    ("stage_kw", "survey_kw", "match"),
    [
        ({}, {"seeing": (float("nan"), 0.8), "airmass": (1.0, 1.0)}, None),
        ({}, {"seeing": (0.0, 0.8), "airmass": (1.0, 1.0)}, None),
        ({}, {"seeing": (-0.5, 0.8), "airmass": (1.0, 1.0)}, None),
        ({}, {"psf_footprint": (float("nan"), 10.0), "airmass": (1.0, 1.0)}, None),
        ({}, {"psf_footprint": (0.0, 10.0), "airmass": (1.0, 1.0)}, None),
        ({}, {"seeing": (0.8, 0.8), "eff_time_zp_scale": (-0.01, 1.0)}, None),
        ({}, {"seeing": (0.8, 0.8), "eff_time_zp_scale": (float("nan"), 1.0)}, None),
        ({}, {"seeing": (0.8, 0.8), "eff_time_zp_scale": (float("inf"), 1.0)}, None),
        ({}, {"seeing": (0.8, 0.8)}, "airmass"),
        ({}, {"seeing": (0.8, 0.8), "airmass": (0.99, 1.0)}, "airmass"),
        ({}, {"seeing": (0.8, 0.8), "airmass": (float("nan"), 1.0)}, "airmass"),
        ({}, {"seeing": (0.8, 0.8), "airmass": (float("inf"), 1.0)}, "airmass"),
        (
            {"ext_coeff": {"r": 0.122}},
            {"filters": ("r", "g"), "seeing": (0.8, 0.8), "airmass": (1.1, 1.1), "ext_coeff": (-0.1, -0.2)},
            "g",
        ),
        ({}, {"filters": ("J", "r"), "seeing": (0.8, 0.8), "airmass": (1.0, 1.0)}, "J"),
    ],
)
def test_lsst_templates_check_compatibility_rejects_invalid_tables(
    stage_kw: dict[str, Any],
    survey_kw: dict[str, Any],
    match: str | None,
    make_lsst_survey: Callable[..., SurveyInfo],
) -> None:
    """Reject invalid seeing, footprint, ZP scale, airmass, incomplete mapping, or unknown filters."""
    with pytest.raises(CompatibilityError, match=match):
        Templates(**stage_kw).check_compatibility(make_lsst_survey(**survey_kw))


@pytest.fixture
def lsst_template_runner(
    make_workspace: Callable[..., Workspace],
    run_stage_in_workspace: Callable[..., None],
    make_nested_frame: Callable[..., Any],
    comp_row: Callable[..., dict[str, Any]],
    obs_dict: Callable[..., dict[str, Any]],
    make_lsst_survey: Callable[..., SurveyInfo],
) -> Callable[..., tuple[Workspace, Callable[..., Template | None]]]:
    """Build a workspace and ``run_visit(stage, obs_idx)`` helper for ``lsst.Templates``."""

    def _build(
        times: Sequence[float],
        seeing: ArrayLike | None = None,
        *,
        filters: Sequence[str] | None = None,
        airmass: ArrayLike | None = None,
        psf: Any = None,
        stamp_size: int | None = None,
        extra_cols: Mapping[str, ArrayLike] | None = None,
    ) -> tuple[Workspace, Callable[..., Template | None]]:
        n = len(times)
        bands = ("r",) * n if filters is None else tuple(filters)
        info = make_lsst_survey(
            filters=bands,
            times=times,
            seeing=np.full(n, 0.8) if seeing is None else seeing,
            airmass=np.ones(n) if airmass is None else airmass,
            extra_cols=extra_cols,
        )
        obs = info.obstable
        row0 = comp_row(0, 180.0, 0.0, [obs_dict(0, float(times[0]), 0.0, bands[0])])
        comp = build_component_table({"SNIa": make_nested_frame([row0])}, survey_idx=0)
        if stamp_size is None:
            work = make_workspace(
                components=comp, survey_info=info, extra_lifetimes={_COADD_CACHE_PRODUCT: "scene"}
            )
        else:
            sampler = elx.sampler.KeyedSampler(seed=7, survey_name="lsst", obstable=obs)
            scene = elx.SceneContext(0, (0, 0))
            work = Workspace(
                comp,
                info,
                sampler,
                stamp_size=stamp_size,
                scene=scene,
                product_lifetimes={_COADD_CACHE_PRODUCT: "scene"},
            )
        run_stage_in_workspace(work, UsePSF(Gaussian() if psf is None else psf), stage_idx=0)
        run_stage_in_workspace(work, StaticLightStage(), stage_idx=1)

        def _run_visit(stage: Templates, obs_idx: int, *, mjd: float | None = None) -> Template | None:
            t = float(obs["time"].iloc[obs_idx]) if mjd is None else mjd
            work._set_visit(VisitContext(obs_idx, t, str(obs["filter"].iloc[obs_idx]), 0.2, 0.0, None, None))
            run_stage_in_workspace(work, stage, stage_idx=2)
            with work._stage_scope(
                3, Stage(), reads=frozenset({"template"}), writes=frozenset(), nested_specs={}
            ):
                return work["template"]  # type: ignore[no-any-return]

        return work, _run_visit

    return _build


def test_lsst_templates_release_boundaries_exact_nextafter_and_non_dyadic(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
) -> None:
    """Pin exact, ``nextafter``, negative-elapsed, non-dyadic, and ``survey_start`` boundaries."""
    t0, na = 60000.0, np.nextafter
    default_stage, nd_stage = Templates(), Templates(release_interval=365.1, release_lag=0.0)
    assert default_stage._release_number(t0 - 100.0, t0) == 0
    assert default_stage._release_number(t0, t0) < 1 and (60365.1 - t0) / 365.1 < 1.0
    for stage, interval, lag in ((default_stage, 365.25, 365.25), (nd_stage, 365.1, 0.0)):
        for n in (1, 2, 3):
            b = t0 + n * interval + lag
            assert stage._release_number(na(b, -np.inf), t0) == n - 1
            assert stage._release_number(b, t0) == n and stage._release_number(na(b, np.inf), t0) == n

    b1, b2 = t0 + 365.25 + 365.25, t0 + 2.0 * 365.25 + 365.25
    b_times = [t0, t0 + 500.0, na(b1, -np.inf), b1, na(b1, np.inf), na(b2, -np.inf), b2]
    _, run_visit = lsst_template_runner(b_times)
    for obs_idx, expected_obs in ((2, (0, 1)), (3, (0,)), (4, (0,)), (5, (0,)), (6, (0, 1, 2))):
        tmpl = run_visit(default_stage, obs_idx)
        assert tmpl is not None and tmpl.obs_indices == expected_obs
    drifted = run_visit(default_stage, 3, mjd=float(na(b1, -np.inf)))
    assert drifted is not None and drifted.obs_indices == (0,)

    # Non-dyadic release_interval=365.1, release_lag=0.0: active visit never enters its own template.
    b1_nd = t0 + 365.1
    _, run_nd = lsst_template_runner([t0, t0 + 200.0, na(b1_nd, -np.inf), b1_nd, na(b1_nd, np.inf)])
    for obs_idx, expected_obs in ((2, (0, 1)), (3, (0, 1, 2)), (4, (0, 1, 2))):
        tmpl = run_nd(nd_stage, obs_idx)
        assert tmpl is not None and tmpl.obs_indices == expected_obs

    # survey_start override prevents calendar shift on a trimmed ObsTable starting at t0 + 200.
    _, run_trimmed = lsst_template_runner([t0 + 200.0, t0 + 500.0, b1])
    shifted, anchored = run_trimmed(Templates(), 2), run_trimmed(Templates(survey_start=t0), 2)
    assert shifted is not None and shifted.obs_indices == (0, 1)
    assert anchored is not None and anchored.obs_indices == (0,)


def test_lsst_templates_pre_release_and_active_release_quantile_selection(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
) -> None:
    """Verify pre-release max=12 tie-breaking (shuffled times), quantile counts, and None fallbacks."""
    t0 = 60000.0
    # Reversed times across tied-seeing visits so seeing-only stable sort cannot pass accidentally.
    pre_seeing = [1.45, 0.70, 0.90, 0.60, 0.90, 0.80, 0.90, 0.95, 0.85]
    pre_seeing += [0.75, 0.65, 0.90, 0.90, 0.90, 0.55, 0.88, 0.80]
    pre_times = [t0 + 10.0 * (15 - i) for i in range(16)] + [t0 + 600.0]
    pre_airmass = [1.0, 2.5, *([1.0] * 15)]  # idx 0 fails seeing (>1.4), idx 1 fails transparency.
    _, run_pre = lsst_template_runner(pre_times, pre_seeing, airmass=pre_airmass)
    tmpl_pre = run_pre(Templates(), 16)
    picked_pre = sorted(range(2, 16), key=lambda i: (pre_seeing[i], i))[:12]
    expected_pre = tuple(sorted(picked_pre, key=lambda i: (pre_times[i], i)))
    assert 12 in picked_pre and 13 not in picked_pre
    assert tmpl_pre is not None and len(tmpl_pre.obs_indices) == 12 and tmpl_pre.obs_indices == expected_pre

    # Active release quantile counts across N = 5, 12, 36, 37, 38 -> 5, 12, 12, 12, 13.
    stage = Templates()
    for n_y1, expected_k in ((5, 5), (12, 12), (36, 12), (37, 12), (38, 13)):
        y1_seeing = [0.60 + 0.02 * (i // 2) for i in range(n_y1)][::-1]
        times = [*(t0 + 5.0 * (n_y1 - 1 - i) for i in range(n_y1)), t0 + 365.25, t0 + 500.0, t0 + 750.0]
        _, run_q = lsst_template_runner(times, [*y1_seeing, 0.50, 0.50, 0.80])
        tmpl_q = run_q(stage, len(times) - 1)
        picked_q = sorted(range(n_y1), key=lambda i: (y1_seeing[i], i))[:expected_k]
        expected_q = tuple(sorted(picked_q, key=lambda i: (times[i], i)))
        assert (
            tmpl_q is not None and len(tmpl_q.obs_indices) == expected_k and tmpl_q.obs_indices == expected_q
        )

    # Empty active release (Y1 fail, Y2 pass) -> None (no pre-release fallback); < min_visits -> None.
    _, run_empty = lsst_template_runner(
        [t0, t0 + 50.0, t0 + 400.0, t0 + 450.0, t0 + 750.0], (1.60, 1.50, 0.70, 0.75, 0.80)
    )
    assert run_empty(stage, 4) is None
    _, run_few = lsst_template_runner([t0, t0 + 10.0, t0 + 750.0], (0.80, 0.85, 0.80))
    assert run_few(Templates(min_visits=3), 2) is None


def test_lsst_templates_active_release_o1_selection_cache(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-band O(1) active-release hits, cross-band isolation, drifted-MJD, and None caching."""
    t0, y1_n, n_dr1 = 60000.0, 40, 50
    filters = ["g", "r"] * (y1_n // 2) + ["r"] * 3 + ["g", "r"] * ((n_dr1 + 4) // 2)
    times = [t0 + 2.0 * i for i in range(y1_n)] + [t0 + 400.0, t0 + 401.0, t0 + 402.0]
    times += [t0 + 740.0 + float(j) for j in range(n_dr1 + 4)]
    seeing = [0.60 + 0.02 * (i // 2) for i in range(y1_n)] + [0.85] * (n_dr1 + 7)
    work, run_visit = lsst_template_runner(times, seeing, filters=filters)

    counts = {"filter": 0, "time_bounds": 0, "candidate_visits": 0, "select_visits": 0}

    def _spy(cls: Any, attr: str, key: str) -> None:
        orig = getattr(cls, attr)

        def _inner(*args: Any, **kwargs: Any) -> Any:
            counts[key] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(cls, attr, _inner)

    _spy(Templates, "_filter_quality_and_seeing", "filter")
    _spy(ObsTable, "time_bounds", "time_bounds")
    _spy(_SceneTemplateCache, "candidate_visits", "candidate_visits")
    _spy(Templates, "_select_visits", "select_visits")

    def _detect(oid: int, mjd: float, band: str = "r") -> None:
        vc = VisitContext(oid, mjd, band, 0.2, 0.0, None, None)
        work._history._append_visit(vc, pd.DataFrame({"flux": [100.0]}), None, None, scene_id=0)

    stage, dr1_start = Templates(), y1_n + 3
    exp_g, exp_r = tuple(range(0, 24, 2)), tuple(range(1, 25, 2))
    for j in range(n_dr1):
        obs_idx = dr1_start + j
        tmpl = run_visit(stage, obs_idx)
        assert tmpl is not None and tmpl.obs_indices == (exp_g if j % 2 == 0 else exp_r)
        if j % 10 == 0:
            _detect(obs_idx, times[obs_idx], filters[obs_idx])
    assert counts == {"filter": 2, "time_bounds": 1, "candidate_visits": 4, "select_visits": 2}

    # Pre-cutoff detection in 'g' + non-covering detection leave 'r' cached while invalidating 'g'.
    _detect(0, times[0], "g")
    _detect(9999, t0, "r")
    assert (tmpl_r := run_visit(stage, dr1_start + n_dr1 + 1)) is not None and tmpl_r.obs_indices == exp_r
    assert counts == {"filter": 2, "time_bounds": 1, "candidate_visits": 4, "select_visits": 2}
    tmpl_g1, tmpl_g2 = run_visit(stage, dr1_start + n_dr1), run_visit(stage, dr1_start + n_dr1 + 2)
    assert tmpl_g1 is not None and tmpl_g2 is not None
    assert tmpl_g1.obs_indices == tmpl_g2.obs_indices == tuple(range(2, 26, 2))
    assert counts == {"filter": 3, "time_bounds": 1, "candidate_visits": 6, "select_visits": 3}

    # Drifted-MJD 'r' detection (lag=0): ObsTable time < eff_cutoff invalidates despite mjd >= cutoff.
    lag0 = Templates(release_lag=0.0)
    assert (hit_lag0 := run_visit(lag0, y1_n)) is not None and hit_lag0.obs_indices == exp_r
    assert counts["candidate_visits"] == 6
    _detect(1, t0 + 500.0, "r")
    inv_r, cached_r = run_visit(lag0, y1_n + 1), run_visit(lag0, y1_n + 2)
    assert inv_r is not None and cached_r is not None
    assert inv_r.obs_indices == cached_r.obs_indices == tuple(range(3, 27, 2))
    assert counts == {"filter": 4, "time_bounds": 1, "candidate_visits": 8, "select_visits": 4}

    # None template (< min_visits) caches in O(1) and tmpl_key change recomputes without re-filtering.
    high_min = Templates(min_visits=99, release_lag=0.0)
    assert run_visit(high_min, y1_n + 1) is None and run_visit(high_min, y1_n + 2) is None
    assert counts == {"filter": 4, "time_bounds": 1, "candidate_visits": 9, "select_visits": 5}
    assert (restored := run_visit(lag0, y1_n + 2)) is not None and restored.obs_indices == inv_r.obs_indices
    assert counts == {"filter": 4, "time_bounds": 1, "candidate_visits": 10, "select_visits": 6}
    assert "mjd" not in work._history._col_buffers


def test_lsst_templates_direct_select_visits_uses_authoritative_pool(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
) -> None:
    """Direct ``_select_visits`` with a subset uses the authoritative release pool without cache poisoning."""
    t0 = 60000.0
    times = [t0, t0 + 10.0, t0 + 750.0]
    work, run_visit = lsst_template_runner(times, (0.80, 0.85, 0.80))
    stage = Templates()
    assert run_visit(stage, 1) is not None  # Seed scene cache via pre-release visit (no DR1 entry).
    work._set_visit(VisitContext(2, times[2], "r", 0.2, 0.0, None, None))
    with work._stage_scope(2, stage, reads=frozenset(stage.reads), writes=frozenset(), nested_specs={}):
        selected = stage._select_visits(np.array([0], dtype=np.int64), work)
    np.testing.assert_array_equal(selected, np.array([0, 1], dtype=np.int64))
    tmpl = run_visit(stage, 2)
    assert tmpl is not None and tmpl.obs_indices == (0, 1)


_TMPL_COLS = ("tmpl_n_obs", "tmpl_flux_sum", "tmpl_mean_var", "tmpl_center_var", "tmpl_err_e", "tmpl_err_n")


class _TemplateSummaryConsumer(Stage):
    """Picklable consumer recording ``Template`` summaries into alerts and objects."""

    scope, writes = "visit", ("detections", "objects")
    provides_columns = {p: STANDARD_CORE_COLUMNS[p] for p in ("detections", "objects")}
    columns = tuple(
        elx.ColumnSpec(c, "detection", int if i == 0 else float) for i, c in enumerate(_TMPL_COLS)
    )

    def __init__(self, *, read_template: bool = True, alert_after_mjd: float = 60700.0) -> None:
        self.read_template, self.alert_after_mjd = read_template, alert_after_mjd
        self.reads = ("components", "history", "template") if read_template else ("components", "history")

    def run(self, work: Workspace) -> None:
        assert work.visit is not None
        mjd = float(work.visit.mjd)
        if mjd < self.alert_after_mjd:
            return
        tmpl = work["template"] if self.read_template else None
        c0 = work["components"].components.iloc[0]
        sid, ra, dec = work.scene.scene_id, float(c0["ra"]), float(c0["dec"])
        vals: tuple[Any, ...] = (0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if tmpl is not None:
            assert tmpl.image.variance is not None
            cv = float(tmpl.image.variance[-tmpl.image.origin_j, -tmpl.image.origin_i])
            vals = (
                len(tmpl.obs_indices),
                float(tmpl.image.data.sum()),
                float(tmpl.mean_variance),
                cv,
                *map(float, tmpl.err_tmpl),
            )
        det: dict[str, Any] = {c: [0.0] for c in STANDARD_CORE_COLUMNS["detections"][2:-1]}
        det |= {"scene_id": [sid], "obs_idx": [work.visit.obs_idx], "ra": [ra], "dec": [dec]}
        det |= {"flux": [vals[1]], "local_object_id": pd.Series([0], dtype="Int64")}
        work["detections"] = pd.DataFrame(det | {k: [v] for k, v in zip(_TMPL_COLS, vals, strict=True)})
        obj_v = (sid, 0, ra, dec, 0.0, 0.0, work["history"].n_detections + 1, mjd, mjd)
        obj_cols = STANDARD_CORE_COLUMNS["objects"]
        work["objects"] = pd.DataFrame({k: [v] for k, v in zip(obj_cols, obj_v, strict=True)})


def test_lsst_templates_dr1_to_dr2_shared_noise_and_covariance(
    lsst_template_runner: Callable[..., tuple[Workspace, Callable[..., Template | None]]],
) -> None:
    """DR1 subset of DR2 shares bit-identical visit noise and matches analytical cross-covariance."""
    t0, y1, y2 = 60000.0, np.arange(10.0), np.arange(30.0)
    times = np.r_[t0 + 10.0 * y1, t0 + 370.0 + 10.0 * y2, t0 + 740.0, t0 + 1100.0]
    seeing = np.r_[0.60 + 0.01 * y1, 0.90 + 0.01 * y2, 0.80, 0.80]
    extra = {
        "sky_bg_e": np.r_[300.0 + 25.0 * y1, 400.0 + 15.0 * y2, 500.0, 500.0],
        "zp": np.r_[1.0 + 0.03 * y1, 0.9 + 0.02 * y2, 1.0, 1.0],
    }
    work, run_visit = lsst_template_runner(
        times, seeing, psf=img.Moffat(beta=2.5), stamp_size=127, extra_cols=extra
    )
    obs, sampler, stage = work.survey_info.obstable, work.sampler, Templates()
    dr1 = run_visit(stage, 40)
    assert isinstance(dr1, Template)
    snap1, dr2 = dr1.image.data.copy(), run_visit(stage, 41)
    assert isinstance(dr2, Template)
    np.testing.assert_array_equal(dr1.image.data, snap1)
    assert dr1.obs_indices == tuple(range(10)) and dr2.obs_indices == (*range(10), 10, 11, 12)
    bg_v = np.array([float(img.visit_background_variance(obs, v)) for v in dr2.obs_indices])
    w = 1.0 / bg_v
    w1_sum, w2_sum = float(w[:10].sum()), float(w.sum())
    extra_n = sum(
        w[k]
        * math.sqrt(bg_v[k])
        * img.draw_visit_pixel_noise(sampler, v, dr2.image, stream=img.TEMPLATE_NOISE_STREAM)
        for k, v in enumerate(dr2.obs_indices)
        if v not in dr1.obs_indices
    )
    assert float(np.max(np.abs(w1_sum * dr1.image.data - w2_sum * dr2.image.data + extra_n))) < 1e-11
    cov = np.cov(dr1.image.data.ravel(), dr2.image.data.ravel(), ddof=1)
    exp_cov = float(np.sum((w[:10] / w1_sum) * (w[:10] / w2_sum) * bg_v[:10]))
    pairs = (
        (float(cov[0, 1]), exp_cov),
        (float(cov[0, 0]), dr1.mean_variance),
        (float(cov[1, 1]), dr2.mean_variance),
    )
    assert all(abs(g - e) / e <= 0.05 for g, e in pairs)


def test_lsst_templates_pipeline_emulator_e2e_lazy_and_spawn_pool_invariance(
    make_nested_frame: Any,
    comp_row: Any,
    obs_dict: Any,
    make_lsst_survey: Callable[..., SurveyInfo],
    spawn_pool: Any,
    assert_emulated_catalogs_equal: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E PipelineEmulator checks per-visit on_demand deferral and bit-exact serial/spawn_pool parity."""
    times = [60000.0, 60010.0, 60020.0, 60740.0] * 2
    coords = {"ra": [180.0] * 4 + [190.0] * 4, "dec": [0.0] * 4 + [5.0] * 4}
    info = make_lsst_survey(
        filters=("r",) * 8, times=times, seeing=np.full(8, 0.8), airmass=np.ones(8), extra_cols=coords
    )
    nf = make_nested_frame(
        [
            comp_row(0, 180.0, 0.0, [obs_dict(i, times[i], 0.0, "r") for i in range(4)]),
            comp_row(1, 190.0, 5.0, [obs_dict(i, times[i], 0.0, "r") for i in range(4, 8)]),
        ]
    )
    calls: list[int] = []
    orig_run = Templates.run

    def _spy_run(self: Templates, work: Workspace) -> None:
        assert work.visit is not None
        calls.append(work.visit.obs_idx)
        orig_run(self, work)

    monkeypatch.setattr(Templates, "run", _spy_run)
    prefix = [elx.SceneStage(), UsePSF(img.Moffat(beta=2.5)), StaticLightStage(), Templates()]
    em_kw: dict[str, Any] = {"rng": 11, "progress_bar": False}
    emu_lazy = elx.PipelineEmulator([*prefix, _TemplateSummaryConsumer(read_template=False)], stamp_size=31)
    cat_lazy = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu_lazy}, **em_kw)["lsst"]
    assert calls == [] and int(cat_lazy["lightcurve"].iloc[0]["tmpl_n_obs"].max()) == 0
    emu = elx.PipelineEmulator([*prefix, _TemplateSummaryConsumer(read_template=True)], stamp_size=31)
    cat_ser = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert len(calls) == 2 and set(calls) == {3, 7}
    assert all(
        int(cat_ser["lightcurve"].iloc[k]["tmpl_n_obs"].iloc[0]) == 3
        and float(cat_ser["lightcurve"].iloc[k]["tmpl_err_e"].iloc[0]) != 0.0
        for k in (0, 1)
    )
    monkeypatch.undo()
    cat_par = elx.emulate_products({"SNIa": nf}, info, emulators={"lsst": emu}, executor=spawn_pool, **em_kw)[
        "lsst"
    ]
    assert_emulated_catalogs_equal(cat_par, cat_ser)
    nf_rev = nf.iloc[::-1].reset_index(drop=True)
    cat_rev = elx.emulate_products({"SNIa": nf_rev}, info, emulators={"lsst": emu}, **em_kw)["lsst"]
    assert_emulated_catalogs_equal(cat_rev, cat_ser, ignore_object_id_and_order=True)


def test_lsst_templates_pipeline_emulator_with_astrophot_static_light(
    make_nested_frame: Any, comp_row: Any, obs_dict: Any, make_lsst_survey: Callable[..., SurveyInfo]
) -> None:
    """E2E with astrophot StaticLight verifies host flux, mean_variance, and core Poisson variance."""
    pytest.importorskip("astrophot")
    pytest.importorskip("torch")
    times = [60000.0, 60010.0, 60020.0, 60740.0]
    sv = {"zp": 0.25, "sky_bg_e": 10.0, "read_noise": 1.0}
    info = make_lsst_survey(
        filters=("r",) * 4, times=times, seeing=(0.75, 0.85, 0.95, 0.80), airmass=np.ones(4), survey_values=sv
    )
    keys = ("disk_flux_r", "disk_n", "disk_r_eff", "disk_q", "disk_pa", "ra_gal", "dec_gal")
    params = {f"host.{k}": [v] for k, v in zip(keys, (5000.0, 1.0, 0.4, 0.8, 25.0, 180.0, 0.0), strict=True)}
    nf = make_nested_frame(
        [comp_row(0, 180.0, 0.0, [obs_dict(i, times[i], 0.0, "r") for i in range(4)])], params=params
    )
    stages = [
        elx.SceneStage(),
        UsePSF(img.Moffat()),
        img.StaticLight({"sn": {"host": "sky"}}),
        Templates(),
        _TemplateSummaryConsumer(),
    ]
    emu = elx.PipelineEmulator(stages, stamp_size=31)
    cat = elx.emulate_products({"sn": nf}, info, emulators={"lsst": emu}, rng=3, progress_bar=False)["lsst"]
    row = cat["lightcurve"].iloc[0].iloc[0]
    exp_mv = 1.0 / sum(1.0 / float(img.visit_background_variance(info.obstable, v)) for v in (0, 1, 2))
    assert int(row["tmpl_n_obs"]) == 3 and float(row["tmpl_flux_sum"]) == pytest.approx(5000.0, rel=0.10)
    assert float(row["tmpl_mean_var"]) == pytest.approx(exp_mv, rel=1e-12)
    assert float(row["tmpl_center_var"]) > float(row["tmpl_mean_var"])
