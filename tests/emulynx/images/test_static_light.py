"""Unit tests for StaticLight stage metadata, validation, and compatibility checks."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError
from emulynx.images import StaticLight


def _make_survey_from_obstable(obstable: ObsTable, *, name: str = "none") -> SurveyInfo:
    """Wrap an ObsTable in a minimal SurveyInfo for compatibility checks."""
    return SurveyInfo(obstable, passbands=None, noise_model=None, survey_name=name, validate=False)


def test_static_light_params_and_group_invariant_params_separation(
    make_workspace: Callable[..., Any],
) -> None:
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

    with pytest.raises(NotImplementedError):
        stage.run(make_workspace())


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
        ({"sn": {"host": "lensed"}}, None, ValueError, "role"),
        ({"sn": {"host": None}}, None, ValueError, "role"),
        ({"sn": {"host": "sky"}}, {"other": "lens_wrap"}, ValueError, "other"),
        ({"sn": {"host": "sky"}}, {"sn": "lens_wrap"}, ValueError, "sn"),
        ({"lensed_sn": {"lens_gal": "lens"}}, None, ValueError, "lensed_sn"),
        ({"lensed_sn": {"lens_gal": "lens"}}, {}, ValueError, "lensed_sn"),
        ({"sn": {"": "sky"}}, None, ValueError, "non-empty"),
        ({"sn": {"   ": "sky"}}, None, ValueError, "non-empty"),
        ({"sn": {"bad.node": "sky"}}, None, ValueError, r"\."),
        ({"sn": {"bad node": "sky"}}, None, ValueError, "whitespace"),
        ({"lensed_sn": {"lens_gal": "lens"}}, {"lensed_sn": ""}, ValueError, "non-empty"),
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
