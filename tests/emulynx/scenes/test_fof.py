"""Unit tests for emulynx.scenes.FriendsOfFriendsScenes."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError
from emulynx.scenes import FriendsOfFriendsScenes


def _make_survey_info(
    table: pd.DataFrame,
    *,
    pixel_scale: Any = None,
    survey_name: str = "test_fof",
) -> SurveyInfo:
    """Build a minimal SurveyInfo for FriendsOfFriendsScenes.check_compatibility tests."""
    kwargs: dict[str, Any] = {"survey_name": survey_name}
    if pixel_scale is not None:
        kwargs["pixel_scale"] = pixel_scale
    obstable = ObsTable(table, **kwargs)
    passbands = PassbandGroup(
        [
            Passband(np.array([[4000.0, 1.0], [5500.0, 1.0]]), survey=survey_name, filter_name="g"),
            Passband(np.array([[5500.0, 1.0], [7000.0, 1.0]]), survey=survey_name, filter_name="r"),
        ]
    )
    return SurveyInfo(
        obstable=obstable,
        passbands=passbands,
        noise_model=ConstantFluxNoiseModel(10.0),
        validate=False,
    )


def test_fof_init_defaults_validation_and_pickle() -> None:
    """FriendsOfFriendsScenes defaults, validation, margin override, and stdlib picklability."""
    fof = FriendsOfFriendsScenes()
    assert fof.interaction_radius == 10.0
    assert fof.margin == 10.0
    assert fof.max_rows_per_region == 100_000
    assert fof.max_order == 10
    assert fof.scope == "survey"

    custom = FriendsOfFriendsScenes(12.5, max_rows_per_region=500, margin=3.0, max_order=6)
    assert custom.interaction_radius == 12.5
    assert custom.margin == 3.0
    assert custom.max_rows_per_region == 500
    assert custom.max_order == 6

    restored = pickle.loads(pickle.dumps(custom))
    assert restored.interaction_radius == 12.5
    assert restored.margin == 3.0
    assert restored.max_rows_per_region == 500
    assert restored.max_order == 6
    ra = np.array([10.0, 10.001, 20.0])
    dec = np.array([0.0, 0.0, 0.0])
    np.testing.assert_array_equal(custom.group(ra, dec), restored.group(ra, dec))

    for bad_r in (0.0, -5.0, float("nan"), float("inf"), True, "10"):
        with pytest.raises(ValueError):
            FriendsOfFriendsScenes(interaction_radius=bad_r)  # type: ignore[arg-type]
    for bad_m in (-0.1, float("nan"), True):
        with pytest.raises(ValueError):
            FriendsOfFriendsScenes(10.0, margin=bad_m)  # type: ignore[arg-type]
    for bad_o in (-1, 11, True):
        with pytest.raises(ValueError):
            FriendsOfFriendsScenes(10.0, max_order=bad_o)  # type: ignore[arg-type]


def test_fof_group_boundaries_wraparound_poles_and_chains() -> None:
    """FoF grouping enforces strict <, antipodes, transitive chains, RA wrap, and poles."""
    fof = FriendsOfFriendsScenes(interaction_radius=10.0)

    empty = fof.group(np.array([], dtype=np.float64), np.array([], dtype=np.float64))
    assert empty.shape == (0,) and empty.dtype == np.int64

    single = fof.group(np.array([42.0]), np.array([-15.0]))
    np.testing.assert_array_equal(single, np.array([0], dtype=np.int64))

    # Strict < boundary: 9.999" links, exact 10.0" and 10.001" do NOT link.
    lbl_below = fof.group(np.array([0.0, 9.999 / 3600.0]), np.array([0.0, 0.0]))
    assert lbl_below[0] == lbl_below[1]
    lbl_exact = fof.group(np.array([0.0, 10.0 / 3600.0]), np.array([0.0, 0.0]))
    assert lbl_exact[0] != lbl_exact[1]
    lbl_above = fof.group(np.array([0.0, 10.001 / 3600.0]), np.array([0.0, 0.0]))
    assert lbl_above[0] != lbl_above[1]

    # Exact antipodes at 180 deg do NOT link across orientations; >180 deg DO link.
    fof_180 = FriendsOfFriendsScenes(interaction_radius=180.0 * 3600.0)
    for (r1, d1), (r2, d2) in (
        ((10.0, 0.0), (190.0, 0.0)),
        ((60.0, 0.0), (240.0, 0.0)),
        ((10.0, 30.0), (190.0, -30.0)),
        ((0.0, 90.0), (0.0, -90.0)),
    ):
        lbl_anti = fof_180.group(np.array([r1, r2]), np.array([d1, d2]))
        assert lbl_anti[0] != lbl_anti[1], (
            f"Exact antipode ({r1},{d1})-({r2},{d2}) should not link at 180 deg"
        )
    fof_over = FriendsOfFriendsScenes(interaction_radius=180.1 * 3600.0)
    lbl_over = fof_over.group(np.array([60.0, 240.0]), np.array([0.0, 0.0]))
    assert lbl_over[0] == lbl_over[1]

    # Rotated exact 1 deg (3600") and 90 deg (324000") strict < boundary invariance.
    fof_1deg = FriendsOfFriendsScenes(interaction_radius=3600.0)
    for (r1, d1), (r2, d2) in (
        ((3.0, 0.0), (4.0, 0.0)),
        ((120.0, 0.0), (121.0, 0.0)),
        ((359.5, 0.0), (0.5, 0.0)),
        ((10.0, 20.0), (10.0, 21.0)),
    ):
        lbl_1deg = fof_1deg.group(np.array([r1, r2]), np.array([d1, d2]))
        assert lbl_1deg[0] != lbl_1deg[1], f'Exact 1 deg pair ({r1},{d1})-({r2},{d2}) must not link at 3600"'
    fof_90deg = FriendsOfFriendsScenes(interaction_radius=324000.0)
    lbl_90 = fof_90deg.group(np.array([37.0, 127.0]), np.array([45.0, 0.0]))
    assert lbl_90[0] != lbl_90[1]

    # Duplicate invariance near interaction_radius boundary (dense-cell KD-tree query_ub slack).
    ra_pair = np.array([0.18, 0.18277777777777776])
    dec_pair = np.array([0.0, 0.0])
    np.testing.assert_array_equal(fof.group(ra_pair, dec_pair), np.array([0, 0], dtype=np.int64))
    ra_dup = np.array([0.18, 0.18277777777777776, 0.18277777777777776])
    dec_dup = np.array([0.0, 0.0, 0.0])
    np.testing.assert_array_equal(fof.group(ra_dup, dec_dup), np.array([0, 0, 0], dtype=np.int64))

    # Transitive chain (8" + 8" = 16" total), RA 0/360 wrap (7.2"), poles (7.2" and exact 0"), isolated.
    ra = np.array(
        [
            100.0,
            100.0 + 8.0 / 3600.0,
            100.0 + 16.0 / 3600.0,
            359.999,
            0.001,
            0.0,
            180.0,
            0.0,
            90.0,
            250.0,
        ]
    )
    dec = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            89.999,
            89.999,
            -90.0,
            -90.0,
            -30.0,
        ]
    )
    labels = fof.group(ra, dec)
    assert labels.dtype == np.int64
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[5] == labels[6]
    assert labels[7] == labels[8]
    assert len(set(labels.tolist())) == 5

    # Invalid inputs raise ValueError.
    with pytest.raises(ValueError):
        fof.group(np.array([[0.0]]), np.array([[0.0]]))
    with pytest.raises(ValueError):
        fof.group(np.array([0.0, 1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        fof.group(np.array([float("nan")]), np.array([0.0]))
    with pytest.raises(ValueError):
        fof.group(np.array([0.0]), np.array([91.0]))


def test_fof_group_hyper_dense_coincident_cluster() -> None:
    """Bounded-degree cell-collapsed union-find handles dense clusters without O(K^2) blowup (Focus #3)."""
    rng = np.random.default_rng(77)
    # 5,000 exact coincident + 1,000 scattered within 2" + 50 isolated components.
    n_coinc = 5_000
    n_tight = 1_000
    n_iso = 50
    ra = np.concatenate(
        [
            np.full(n_coinc, 180.0),
            180.0 + rng.uniform(-1.0, 1.0, size=n_tight) / 3600.0,
            np.linspace(10.0, 100.0, n_iso),
        ]
    )
    dec = np.concatenate(
        [
            np.full(n_coinc, 0.0),
            rng.uniform(-1.0, 1.0, size=n_tight) / 3600.0,
            np.zeros(n_iso),
        ]
    )
    fof = FriendsOfFriendsScenes(interaction_radius=10.0)
    labels = fof.group(ra, dec)
    assert len(set(labels[: n_coinc + n_tight].tolist())) == 1
    assert len(set(labels.tolist())) == 1 + n_iso

    # Cross-cell boundary test: two dense 20-point clusters with nearest cross-cell pair <10" vs >=10".
    c1_ra = np.full(20, 45.0) + np.linspace(0.0, 1.0, 20) / 3600.0
    # Closest pair: (45 + 1"/3600) to (45 + 10.5"/3600) -> 9.5" (< 10")
    c2_link_ra = np.full(20, 45.0) + np.linspace(10.5, 11.5, 20) / 3600.0
    lbl_link = fof.group(np.concatenate([c1_ra, c2_link_ra]), np.zeros(40))
    assert len(set(lbl_link.tolist())) == 1

    # Closest pair: (45 + 1"/3600) to (45 + 11.1"/3600) -> 10.1" (>= 10")
    c2_sep_ra = np.full(20, 45.0) + np.linspace(11.1, 12.1, 20) / 3600.0
    lbl_sep = fof.group(np.concatenate([c1_ra, c2_sep_ra]), np.zeros(40))
    assert len(set(lbl_sep[:20].tolist())) == 1
    assert len(set(lbl_sep[20:].tolist())) == 1
    assert lbl_sep[0] != lbl_sep[20]


def test_fof_check_compatibility_stamp_geometry_and_zero_visit_obstable() -> None:
    """check_compatibility enforces rotated half-diagonal and handles 0-visit ObsTable safely (Focus #4)."""
    df_std = pd.DataFrame(
        {
            "ra": [180.0, 180.1],
            "dec": [0.0, 0.0],
            "time": [60000.0, 60001.0],
            "filter": ["r", "g"],
        }
    )
    info_std = _make_survey_info(df_std, pixel_scale=0.2)

    # stamp_size=51, pixel_scale=0.2 -> r_min = sqrt(2)/2 * 51 * 0.2 = 7.212489"
    FriendsOfFriendsScenes(10.0).check_compatibility(info_std, stamp_size=51)
    FriendsOfFriendsScenes(7.2125).check_compatibility(info_std, stamp_size=51)
    with pytest.raises(CompatibilityError, match="FriendsOfFriendsScenes"):
        FriendsOfFriendsScenes(7.2).check_compatibility(info_std, stamp_size=51)

    # stamp_size=None skips cleanly; invalid stamp_size raises CompatibilityError.
    FriendsOfFriendsScenes(1.0).check_compatibility(info_std, stamp_size=None)
    for bad_stamp in (0, -5, True, 10.5):
        with pytest.raises(CompatibilityError):
            FriendsOfFriendsScenes(10.0).check_compatibility(info_std, stamp_size=bad_stamp)  # type: ignore[arg-type]

    # Varying per-visit pixel_scale uses max(pixel_scale) = 0.35 -> r_min = 12.6219"
    df_var = df_std.copy()
    df_var["pixel_scale"] = [0.2, 0.35]
    info_var = _make_survey_info(df_var)
    with pytest.raises(CompatibilityError, match="FriendsOfFriendsScenes"):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_var, stamp_size=51)
    FriendsOfFriendsScenes(13.0).check_compatibility(info_var, stamp_size=51)

    # Review Focus #4: 0-visit ObsTable with column-only pixel_scale (survey_values["pixel_scale"] is None).
    empty_col_df = pd.DataFrame(
        {
            "ra": pd.Series([], dtype=np.float64),
            "dec": pd.Series([], dtype=np.float64),
            "time": pd.Series([], dtype=np.float64),
            "filter": pd.Series([], dtype=object),
            "pixel_scale": pd.Series([], dtype=np.float64),
        }
    )
    info_empty_col = _make_survey_info(empty_col_df)
    assert info_empty_col.obstable.survey_values["pixel_scale"] is None
    FriendsOfFriendsScenes(1.0).check_compatibility(info_empty_col, stamp_size=51)

    # 0-visit ObsTable with scalar pixel_scale default.
    empty_df = empty_col_df.drop(columns=["pixel_scale"])
    info_empty_scalar = _make_survey_info(empty_df, pixel_scale=0.2)
    FriendsOfFriendsScenes(10.0).check_compatibility(info_empty_scalar, stamp_size=51)
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(7.0).check_compatibility(info_empty_scalar, stamp_size=51)

    # 0-visit ObsTable with per-band dict pixel_scale default -> checks max(dict.values()).
    info_empty_dict = _make_survey_info(empty_df, pixel_scale={"r": 0.2, "g": 0.4})
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_empty_dict, stamp_size=51)
    FriendsOfFriendsScenes(15.0).check_compatibility(info_empty_dict, stamp_size=51)

    # 0-visit ObsTable with empty dict {} passes cleanly.
    info_empty_edict = _make_survey_info(empty_df, pixel_scale={})
    FriendsOfFriendsScenes(1.0).check_compatibility(info_empty_edict, stamp_size=51)

    # Missing, boolean, non-numeric, or non-positive pixel_scale always raises CompatibilityError.
    info_missing = _make_survey_info(df_std)
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_missing, stamp_size=51)

    for bad_ps in (True, "bad", -0.2, 0.0, float("nan"), {"r": "bad"}, {"r": True}, {"r": -0.1}):
        info_bad_empty = _make_survey_info(empty_df, pixel_scale=bad_ps)
        with pytest.raises(CompatibilityError):
            FriendsOfFriendsScenes(10.0).check_compatibility(info_bad_empty, stamp_size=51)

    df_bad_col = df_std.copy()
    df_bad_col["pixel_scale"] = ["bad", "0.2"]
    info_bad_col = _make_survey_info(df_bad_col)
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_bad_col, stamp_size=51)

    df_bool_col = df_std.copy()
    df_bool_col["pixel_scale"] = [True, True]
    info_bool_col = _make_survey_info(df_bool_col)
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_bool_col, stamp_size=51)

    # Populated ObsTable with invalid survey_values pixel_scale (scalars, booleans, per-band dicts,
    # missing band, missing filter column) must raise CompatibilityError (never raw TypeError/ValueError
    # and never silently coerce dict booleans to float 1.0).
    for bad_ps_pop in (
        True,
        "bad",
        -0.2,
        0.0,
        float("nan"),
        {"r": True, "g": True},
        {"r": 0.2, "g": True},
        {"r": 0.2, "g": "bad"},
        {"r": 0.2},  # missing 'g'
    ):
        info_bad_pop = _make_survey_info(df_std, pixel_scale=bad_ps_pop)
        with pytest.raises(CompatibilityError):
            FriendsOfFriendsScenes(10.0).check_compatibility(info_bad_pop, stamp_size=51)

    df_no_filter = df_std.drop(columns=["filter"])
    info_no_filter = _make_survey_info(df_no_filter, pixel_scale={"r": 0.2, "g": 0.2})
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_no_filter, stamp_size=51)

    # Column precedence: a valid pixel_scale column overrides malformed survey_values["pixel_scale"].
    df_override = df_std.copy()
    df_override["pixel_scale"] = [0.2, 0.2]
    info_override = _make_survey_info(df_override, pixel_scale={"r": True, "g": True})
    FriendsOfFriendsScenes(10.0).check_compatibility(info_override, stamp_size=51)


def test_fof_ultra_small_radius_dense_distinct_clusters() -> None:
    """Dense distinct clusters at ultra-small linking radii stay O(N) without quadratic blowup."""
    rng = np.random.default_rng(77)

    # 5,000 distinct points spanning 1e-8" at interaction_radius=1e-7" (below old 1e-12 cell_width cutoff).
    ra_small = 10.0 + rng.uniform(0.0, 1e-8 / 3600.0, size=5000)
    dec_small = rng.uniform(0.0, 1e-8 / 3600.0, size=5000)
    lbl_small = FriendsOfFriendsScenes(interaction_radius=1e-7).group(ra_small, dec_small)
    assert np.all(lbl_small == 0)

    # 1,000 distinct points spanning 1e-12" at interaction_radius=1e-11" (exercises bounded greedy cover).
    ra_tiny = rng.uniform(0.0, 1e-12 / 3600.0, size=1000)
    dec_tiny = rng.uniform(0.0, 1e-12 / 3600.0, size=1000)
    # Add one separate point 1e-10" away to verify separation still works in the tiny-radius branch.
    ra_tiny = np.append(ra_tiny, 1e-10 / 3600.0)
    dec_tiny = np.append(dec_tiny, 0.0)
    lbl_tiny = FriendsOfFriendsScenes(interaction_radius=1e-11).group(ra_tiny, dec_tiny)
    assert np.all(lbl_tiny[:-1] == 0)
    assert lbl_tiny[-1] == 1
