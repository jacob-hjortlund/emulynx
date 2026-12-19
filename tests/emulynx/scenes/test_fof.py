"""Unit tests for emulynx.scenes.FriendsOfFriendsScenes."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx.exceptions import CompatibilityError
from emulynx.hats_io import angular_separation_arcsec
from emulynx.scenes import FriendsOfFriendsScenes


def _wrap_obstable(obstable: ObsTable, base: SurveyInfo) -> SurveyInfo:
    """Wrap a custom ``ObsTable`` in a ``SurveyInfo`` reusing ``base`` passbands and noise."""
    return SurveyInfo(
        obstable=obstable,
        passbands=base.passbands,
        noise_model=base.noise_model,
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

    # Duplicate & permutation invariance near interaction_radius boundary (equatorial + oblique).
    ra_pair = np.array([0.18, 0.18277777777777776])
    dec_pair = np.array([0.0, 0.0])
    np.testing.assert_array_equal(fof.group(ra_pair, dec_pair), np.array([0, 0], dtype=np.int64))
    ra_dup = np.array([0.18, 0.18277777777777776, 0.18277777777777776])
    dec_dup = np.array([0.0, 0.0, 0.0])
    np.testing.assert_array_equal(fof.group(ra_dup, dec_dup), np.array([0, 0, 0], dtype=np.int64))

    ra_a, dec_a = 0.0, 10.0
    ra_b, dec_b = 0.0014103251805848047, 10.00240562315311
    lbl_ab = fof.group(np.array([ra_a, ra_b]), np.array([dec_a, dec_b]))
    lbl_ba = fof.group(np.array([ra_b, ra_a]), np.array([dec_b, dec_a]))
    lbl_aba = fof.group(np.array([ra_a, ra_b, ra_a]), np.array([dec_a, dec_b, dec_a]))
    linked_ab = bool(lbl_ab[0] == lbl_ab[1])
    assert bool(lbl_ba[0] == lbl_ba[1]) == linked_ab
    assert bool(lbl_aba[0] == lbl_aba[1]) == linked_ab and lbl_aba[0] == lbl_aba[2]

    # Near-boundary 1-ULP chord-vs-atan2 triple: chord(A, C) < chord(A, B) while sep(A, B) < sep(A, C).
    # Straddling radius exercises ambig_tol query_ball_point so [A, B, C] and [A, B, C, A] link identically.
    tri_ra = [45.0, 45.0, 45.00039454690779]
    tri_dec = [45.0, 45.00277777777778, 45.00276373289338]
    sep_ab = float(angular_separation_arcsec(tri_ra[0], tri_dec[0], tri_ra[1], tri_dec[1]))
    sep_ac = float(angular_separation_arcsec(tri_ra[0], tri_dec[0], tri_ra[2], tri_dec[2]))
    r_mid = 0.5 * (sep_ab + sep_ac)
    assert sep_ab < r_mid < sep_ac
    fof_mid = FriendsOfFriendsScenes(interaction_radius=r_mid)
    lbl_abc = fof_mid.group(np.array(tri_ra), np.array(tri_dec))
    lbl_abca = fof_mid.group(np.array([*tri_ra, tri_ra[0]]), np.array([*tri_dec, tri_dec[0]]))
    np.testing.assert_array_equal(lbl_abc, np.array([0, 0, 0], dtype=np.int64))
    np.testing.assert_array_equal(lbl_abca, np.array([0, 0, 0, 0], dtype=np.int64))

    # Near-antipodal chord tie: 2*sin(theta/2) rounds both 180 deg and 179.9999995 deg to 2.0, so
    # cKDTree k=1 can return the 180 deg point; chord_clear_no reconciles all permutations cleanly.
    fof_anti_tie = FriendsOfFriendsScenes(interaction_radius=647999.999)
    for perm_ra in (
        [0.0, 180.0, 179.9999995],
        [0.0, 179.9999995, 180.0],
        [180.0, 0.0, 179.9999995],
        [180.0, 179.9999995, 0.0],
        [179.9999995, 0.0, 180.0],
        [179.9999995, 180.0, 0.0],
    ):
        np.testing.assert_array_equal(
            fof_anti_tie.group(np.array(perm_ra), np.zeros(3)), np.array([0, 0, 0], dtype=np.int64)
        )
    np.testing.assert_array_equal(
        fof_anti_tie.group(np.array([0.0, 180.0, 179.9999995, 0.0]), np.zeros(4)),
        np.array([0, 0, 0, 0], dtype=np.int64),
    )

    # Exact RA-seam, pole, and small-radius boundary regressions (forward, reversed, duplicated).
    for radius, (r1, d1), (r2, d2) in (
        (9.0, (359.99998, 0.0), (0.00248, 0.0)),
        (7.03125, (0.0, 90.0), (4.0, 89.998046875)),
        (0.5, (359.0, 0.0), (359.0 + 0.5 / 3600.0, 0.0)),
    ):
        fof_r = FriendsOfFriendsScenes(interaction_radius=radius)
        lbl_f = fof_r.group(np.array([r1, r2]), np.array([d1, d2]))
        lbl_r = fof_r.group(np.array([r2, r1]), np.array([d2, d1]))
        lbl_d = fof_r.group(np.array([r1, r2, r1]), np.array([d1, d2, d1]))
        assert lbl_f[0] != lbl_f[1]
        assert lbl_r[0] != lbl_r[1]
        assert lbl_d[0] != lbl_d[1] and lbl_d[0] == lbl_d[2]

    # Tiny-radius fallback exercises np.unique(xyz, axis=0) path cleanly.
    lbl_tiny = FriendsOfFriendsScenes(interaction_radius=1e-10).group(
        np.array([10.0, 10.0, 10.001]), np.array([0.0, 0.0, 0.0])
    )
    assert lbl_tiny[0] == lbl_tiny[1] and lbl_tiny[0] != lbl_tiny[2]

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


def test_fof_group_hyper_dense_coincident_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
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

    # Two coincident clusters right at the exact 10" boundary deduplicate angular checks (O(1) calls).
    import emulynx.scenes.fof as fof_mod

    orig_sep = fof_mod.angular_separation_arcsec
    calls = 0

    def _counting_sep(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_sep(*args, **kwargs)

    monkeypatch.setattr(fof_mod, "angular_separation_arcsec", _counting_sep)
    n_dup = 500
    ra_bd = np.concatenate([np.zeros(n_dup), np.full(n_dup, 10.0 / 3600.0)])
    dec_bd = np.zeros(2 * n_dup)
    lbl_bd = fof.group(ra_bd, dec_bd)
    assert len(set(lbl_bd[:n_dup].tolist())) == 1 and len(set(lbl_bd[n_dup:].tolist())) == 1
    assert lbl_bd[0] != lbl_bd[n_dup]
    assert calls == 1


def test_fof_check_compatibility_stamp_geometry_and_zero_visit_obstable(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """check_compatibility enforces rotated half-diagonal and handles 0-visit ObsTable safely (Focus #4)."""
    info_std = make_survey_info("test_fof", n_visits=2, pixel_scale=0.2)
    df_std = pd.DataFrame(
        {"ra": [180.0, 180.1], "dec": [0.0, 0.0], "time": [60000.0, 60001.0], "filter": ["r", "g"]}
    )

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
    df_var = df_std.assign(pixel_scale=[0.2, 0.35])
    info_var = _wrap_obstable(ObsTable(df_var, survey_name="test_fof"), info_std)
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
    info_empty_col = _wrap_obstable(ObsTable(empty_col_df, survey_name="test_fof"), info_std)
    assert info_empty_col.obstable.survey_values["pixel_scale"] is None
    FriendsOfFriendsScenes(1.0).check_compatibility(info_empty_col, stamp_size=51)

    # 0-visit ObsTable with scalar pixel_scale default.
    info_empty_scalar = make_survey_info("test_fof", n_visits=0, pixel_scale=0.2)
    FriendsOfFriendsScenes(10.0).check_compatibility(info_empty_scalar, stamp_size=51)
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(7.0).check_compatibility(info_empty_scalar, stamp_size=51)

    # 0-visit ObsTable with per-band dict pixel_scale default -> checks max(dict.values()).
    empty_df = empty_col_df.drop(columns=["pixel_scale"])
    info_empty_dict = _wrap_obstable(
        ObsTable(empty_df, pixel_scale={"r": 0.2, "g": 0.4}, survey_name="test_fof"), info_std
    )
    with pytest.raises(CompatibilityError):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_empty_dict, stamp_size=51)
    FriendsOfFriendsScenes(15.0).check_compatibility(info_empty_dict, stamp_size=51)

    # 0-visit ObsTable with empty dict {} passes cleanly.
    info_empty_edict = _wrap_obstable(ObsTable(empty_df, pixel_scale={}, survey_name="test_fof"), info_std)
    FriendsOfFriendsScenes(1.0).check_compatibility(info_empty_edict, stamp_size=51)

    # Missing or invalid pixel_scale raises CompatibilityError (full validator matrix in test_stages.py).
    info_missing = _wrap_obstable(ObsTable(df_std, survey_name="test_fof"), info_std)
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        FriendsOfFriendsScenes(10.0).check_compatibility(info_missing, stamp_size=51)
    with pytest.raises(CompatibilityError, match="pixel_scale"):
        FriendsOfFriendsScenes(10.0).check_compatibility(
            _wrap_obstable(ObsTable(df_std, pixel_scale=-0.2, survey_name="test_fof"), info_std),
            stamp_size=51,
        )

    # Column precedence: a valid pixel_scale column overrides malformed survey_values["pixel_scale"].
    df_override = df_std.assign(pixel_scale=[0.2, 0.2])
    info_override = _wrap_obstable(
        ObsTable(df_override, pixel_scale={"r": True, "g": True}, survey_name="test_fof"), info_std
    )
    FriendsOfFriendsScenes(10.0).check_compatibility(info_override, stamp_size=51)


def test_fof_check_interaction_radius_bounds_and_details(
    make_survey_info: Callable[..., SurveyInfo],
) -> None:
    """FriendsOfFriendsScenes.check_interaction_radius enforces >= bound and formats diagnostics."""
    info = make_survey_info("fof_diag", n_visits=3, pixel_scale=0.2, seeing=[0.7, 1.5, 0.9])
    fof = FriendsOfFriendsScenes(interaction_radius=5.0)

    # Pass when interaction_radius >= required_radius (including exact equality).
    fof.check_interaction_radius(0.0, survey_info=info)
    fof.check_interaction_radius(5.0, survey_info=info, details=(("StageA (stage 1)", 5.0),))

    # Fail when interaction_radius < required_radius, reporting survey, breakdown, and worst obs_idx=1.
    with pytest.raises(CompatibilityError) as exc_info:
        fof.check_interaction_radius(
            6.5,
            survey_info=info,
            details=(("GaussianDetection (stage 2)", 5.5), ("BipartiteAssociation (stage 3)", 1.0)),
        )
    msg = str(exc_info.value)
    assert "fof_diag" in msg
    assert "GaussianDetection (stage 2)" in msg
    assert "BipartiteAssociation (stage 3)" in msg
    assert "obs_idx=1" in msg
    assert "psf_sigma=" in msg

    # Clean handling with details=() and with ObsTable lacking PSF metadata or having 0 visits.
    with pytest.raises(CompatibilityError, match="fof_diag"):
        fof.check_interaction_radius(6.5, survey_info=info, details=())

    df_no_psf = pd.DataFrame({"ra": [180.0], "dec": [0.0], "time": [60000.0], "filter": ["r"]})
    info_no_psf = _wrap_obstable(ObsTable(df_no_psf, pixel_scale=0.2, survey_name="no_psf"), info)
    with pytest.raises(CompatibilityError, match="no_psf") as no_psf_exc:
        fof.check_interaction_radius(6.5, survey_info=info_no_psf, details=(("Assoc (stage 1)", 6.5),))
    assert "obs_idx=" not in str(no_psf_exc.value)

    info_empty = make_survey_info("empty_fof", n_visits=0, pixel_scale=0.2)
    with pytest.raises(CompatibilityError, match="empty_fof"):
        fof.check_interaction_radius(6.5, survey_info=info_empty, details=())
