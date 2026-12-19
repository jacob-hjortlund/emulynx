"""Friends-of-friends spatial scene grouping on the unit sphere."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .._validation import require_float, require_int
from ..exceptions import CompatibilityError
from ..hats_io import (
    _FULL_SKY_ARCSEC,
    DEFAULT_MAX_HATS_ORDER,
    _canonicalize_1d_sky_coords,
    _chord_upper_bound,
    _sky_to_unit_vectors_canon,
    angular_separation_arcsec,
    angular_separation_arcsec_unit,
)
from ..sampler import compute_psf_sigma
from ..stages import SceneStage, _validate_obstable_float_col

__all__ = ["FriendsOfFriendsScenes"]

_MIN_CELL_WIDTH: float = 1e-15


@dataclass(frozen=True)
class _CellLinkState:
    """Shared cell-index arrays, cached sub-trees, and linking thresholds for FoF queries."""

    ra_c: NDArray[np.float64]
    dec_c: NDArray[np.float64]
    xyz: NDArray[np.float64]
    order_idx: NDArray[np.int64]
    cell_offsets: NDArray[np.int64]
    local_trees: dict[int, cKDTree]
    r_lim: float
    r_clear_yes: float
    r_clear_no: float
    chord_clear_no: float
    query_ub: float


def _uf_find(parent: list[int], x: int) -> int:
    """Return the union-find root of ``x`` with path compression."""
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


def _has_ambiguous_exact_link(
    ambig_pos: NDArray[np.int64],
    small_idx: NDArray[np.int64],
    large_idx: NDArray[np.int64],
    pts_small: NDArray[np.float64],
    sub_tree: cKDTree,
    state: _CellLinkState,
) -> bool:
    """Reconcile near-boundary candidate pairs via ``query_ball_point`` and exact sky separation."""
    ra_c, dec_c = state.ra_c, state.dec_c
    _, uniq_s_pos = np.unique(
        np.column_stack((ra_c[small_idx[ambig_pos]], dec_c[small_idx[ambig_pos]])),
        axis=0,
        return_index=True,
    )
    for p_local in ambig_pos[uniq_s_pos].tolist():
        ia = int(small_idx[p_local])
        # Check all near-boundary neighbors in the large cell in case of float64 norm ties.
        cand_large = sub_tree.query_ball_point(pts_small[p_local], r=state.query_ub)
        if cand_large:
            ib_arr = large_idx[np.asarray(cand_large, dtype=np.int64)]
            uniq_b = np.unique(np.column_stack((ra_c[ib_arr], dec_c[ib_arr])), axis=0)
            exact_seps = angular_separation_arcsec(
                float(ra_c[ia]), float(dec_c[ia]), uniq_b[:, 0], uniq_b[:, 1]
            )
            if bool(np.any(exact_seps < state.r_lim)):
                return True
    return False


def _cells_should_link(ca: int, cb: int, state: _CellLinkState) -> bool:
    """Return True if any component in cell ``ca`` lies strictly within ``r_lim`` of cell ``cb``."""
    ra_c, dec_c, xyz = state.ra_c, state.dec_c, state.xyz
    idx_a = state.order_idx[int(state.cell_offsets[ca]) : int(state.cell_offsets[ca + 1])]
    idx_b = state.order_idx[int(state.cell_offsets[cb]) : int(state.cell_offsets[cb + 1])]

    if idx_a.size == 1 and idx_b.size == 1:
        ia, ib = int(idx_a[0]), int(idx_b[0])
        sep = float(angular_separation_arcsec_unit(xyz[ia], xyz[ib]))
        if sep < state.r_clear_yes:
            return True
        if sep > state.r_clear_no:
            return False
        exact = float(
            angular_separation_arcsec(float(ra_c[ia]), float(dec_c[ia]), float(ra_c[ib]), float(dec_c[ib]))
        )
        return exact < state.r_lim

    # Query the smaller cell against a cached cKDTree on the larger cell.
    if idx_a.size <= idx_b.size:
        small_idx, large_cid, large_idx = idx_a, cb, idx_b
    else:
        small_idx, large_cid, large_idx = idx_b, ca, idx_a

    pts_small, pts_large = xyz[small_idx], xyz[large_idx]
    sub_tree = state.local_trees.get(large_cid)
    if sub_tree is None:
        sub_tree = state.local_trees[large_cid] = cKDTree(pts_large)

    dists, nn_idx = sub_tree.query(pts_small, k=1, distance_upper_bound=state.query_ub)
    hit_pos = np.flatnonzero(np.isfinite(dists) & (nn_idx < len(pts_large)))
    if hit_pos.size == 0:
        return False
    seps = angular_separation_arcsec_unit(pts_small[hit_pos], pts_large[nn_idx[hit_pos]])
    if bool(np.any(seps < state.r_clear_yes)):
        return True
    ambig_pos = hit_pos[(seps <= state.r_clear_no) | (dists[hit_pos] <= state.chord_clear_no)]
    if ambig_pos.size == 0:
        return False
    return _has_ambiguous_exact_link(ambig_pos, small_idx, large_idx, pts_small, sub_tree, state)


def _relabel_roots_by_first_appearance(
    parent: list[int], comp_cell_ids: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Compress cell union-find roots into canonical ``0..n_scenes-1`` labels by first appearance."""
    n_cells = len(parent)
    n_comp = comp_cell_ids.shape[0]
    cell_roots = np.array([_uf_find(parent, c) for c in range(n_cells)], dtype=np.int64)
    comp_roots = cell_roots[comp_cell_ids]
    first_pos = np.full(n_cells, n_comp, dtype=np.int64)
    np.minimum.at(first_pos, comp_roots, np.arange(n_comp, dtype=np.int64))
    active_roots = np.flatnonzero(first_pos < n_comp)
    ordered_roots = active_roots[np.argsort(first_pos[active_roots], kind="mergesort")]
    root_to_label = np.empty(n_cells, dtype=np.int64)
    root_to_label[ordered_roots] = np.arange(ordered_roots.size, dtype=np.int64)
    return root_to_label[comp_roots]


class FriendsOfFriendsScenes(SceneStage):
    """Group components separated by less than ``interaction_radius`` into scenes.

    Components are canonicalized onto the 3D unit sphere and linked via a
    bounded-degree 3D cell-collapsed union-find / ``cKDTree`` algorithm so
    grouping is exact across RA ``0/360`` wraparound, near the celestial poles,
    and on hyper-dense or coincident clusters without quadratic edge blowup.

    Parameters
    ----------
    interaction_radius : float, default 10.0
        Fixed angular linking radius in arcseconds [arcsec]. Two components are
        linked into the same scene whenever their great-circle separation is
        strictly less than ``interaction_radius`` (transitively via
        friends-of-friends). Must be finite and strictly positive.
    max_rows_per_region : int, default 100_000
        Soft target maximum number of active components per HEALPix sky region.
    margin : float, optional
        Sky border margin in arcseconds [arcsec] for whole-scene region evaluation.
        Defaults to ``interaction_radius`` when ``None``.
    max_order : int, default 10
        Maximum HEALPix order in ``[0, 10]`` allowed for HATS region alignment.

    Raises
    ------
    ValueError
        If ``interaction_radius`` is not a finite strictly positive float (booleans
        rejected), or if ``max_rows_per_region``, ``margin``, or ``max_order`` fails
        validation.
    """

    def __init__(
        self,
        interaction_radius: float = 10.0,
        *,
        max_rows_per_region: int = 100_000,
        margin: float | None = None,
        max_order: int = DEFAULT_MAX_HATS_ORDER,
    ) -> None:
        radius_f = require_float(interaction_radius, name="interaction_radius", min_val=0.0, strict_min=True)
        self.interaction_radius: float = radius_f
        resolved_margin = radius_f if margin is None else margin
        super().__init__(
            max_rows_per_region=max_rows_per_region,
            margin=resolved_margin,
            max_order=max_order,
        )

    def check_compatibility(
        self,
        survey_info: SurveyInfo,
        *,
        stamp_size: int | None = None,
        output_path: Path | None = None,
        group_cols: Mapping[str, str] | None = None,
        class_labels: Sequence[str] | None = None,
    ) -> None:
        """Verify ``interaction_radius`` covers the worst-case rotated stamp corner distance.

        Enforces ``interaction_radius >= (sqrt(2) / 2) * stamp_size * max(pixel_scale)``
        so scene-scoped truth maps and reliability features see all scene components
        inside any rotated stamp.

        Parameters
        ----------
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        stamp_size : int, optional
            Square cutout width in pixels [px] configured on ``PipelineEmulator``.
            When ``None`` (standalone call), the stamp check is skipped.
        output_path : pathlib.Path, optional
            Unused output directory argument from the ``Stage`` protocol.
        group_cols : mapping of str to str, optional
            Unused grouping column mapping from the ``Stage`` protocol.
        class_labels : sequence of str, optional
            Unused active class labels from the ``Stage`` protocol.

        Raises
        ------
        CompatibilityError
            If ``stamp_size`` is invalid, ``ObsTable`` lacks valid positive
            ``pixel_scale`` metadata, or ``interaction_radius`` is smaller than
            ``(sqrt(2) / 2) * stamp_size * max(pixel_scale)`` [arcsec].
        """
        _ = (output_path, group_cols, class_labels)
        if stamp_size is None:
            return
        s_size = require_int(stamp_size, name="stamp_size", min_val=1, exc_type=CompatibilityError)
        survey_name = survey_info.survey_name
        max_pixel_scale = _validate_obstable_float_col(
            survey_info.obstable,
            "pixel_scale",
            survey_name=survey_name,
            min_val=0.0,
            strict_min=True,
        )
        if max_pixel_scale is None:
            return

        min_required = (math.sqrt(2.0) / 2.0) * float(s_size) * max_pixel_scale
        if self.interaction_radius < min_required:
            raise CompatibilityError(
                f"FriendsOfFriendsScenes(interaction_radius={self.interaction_radius:.4f} arcsec) "
                f"is too small for survey '{survey_name}': must be >= {min_required:.4f} arcsec "
                f"(rotated half-diagonal of stamp_size={s_size} px at "
                f"max pixel_scale={max_pixel_scale:.4f} arcsec/px)."
            )

    def check_interaction_radius(
        self,
        required_radius: float,
        *,
        survey_info: SurveyInfo,
        details: Sequence[tuple[str, float]] = (),
    ) -> None:
        """Verify ``interaction_radius`` covers the summed downstream stage radii.

        Enforces ``interaction_radius >= required_radius`` as a necessary configured
        lower bound (exact equality is a measure-zero boundary between strict ``<``
        FoF linking and inclusive ``<=`` association matching).

        Parameters
        ----------
        required_radius : float
            Minimum required interaction radius in arcseconds [arcsec] (``>= 0.0``).
        survey_info : SurveyInfo
            Target survey metadata and observation table.
        details : sequence of (str, float), optional
            Per-stage ``(stage_label, radius_arcsec)`` breakdown of positive
            contributions summed to form ``required_radius``.

        Raises
        ------
        CompatibilityError
            If ``interaction_radius < required_radius``.
        """
        if self.interaction_radius >= required_radius:
            return
        detail_str = f" ({', '.join(f'{lbl}: {r:.4f} arcsec' for lbl, r in details)})" if details else ""
        psf_note = ""
        obstable = survey_info.obstable
        if len(obstable) > 0 and ("psf_footprint" in obstable or "seeing" in obstable):
            try:
                psf_sigmas = compute_psf_sigma(obstable, np.arange(len(obstable), dtype=np.int64))
                worst_idx = int(np.argmax(psf_sigmas))
                psf_note = (
                    f"; ObsTable max psf_sigma={float(psf_sigmas[worst_idx]):.4f} arcsec "
                    f"at obs_idx={worst_idx}"
                )
            except ValueError:
                pass
        raise CompatibilityError(
            f"FriendsOfFriendsScenes(interaction_radius={self.interaction_radius:.4f} arcsec) "
            f"is too small for survey '{survey_info.survey_name}': must be >= {required_radius:.4f} arcsec"
            f"{detail_str}{psf_note}."
        )

    def group(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.int64]:
        """Assign integer friends-of-friends scene labels for component sky coordinates.

        Parameters
        ----------
        ra, dec : numpy.ndarray of float64
            1D component sky coordinates in degrees [deg] of equal length ``N``.

        Returns
        -------
        numpy.ndarray of int64
            1D canonical scene labels in ``0..n_scenes-1`` ordered by first component
            appearance.

        Raises
        ------
        ValueError
            If ``ra`` or ``dec`` is not 1D, lengths mismatch, coordinates are non-finite,
            or any declination lies outside ``[-90, 90]`` degrees.
        """
        ra_c, dec_c = _canonicalize_1d_sky_coords(ra, dec, caller="FriendsOfFriendsScenes.group")
        n_comp = ra_c.shape[0]
        if n_comp == 0:
            return np.empty(0, dtype=np.int64)
        if n_comp == 1:
            return np.array([0], dtype=np.int64)
        if self.interaction_radius > _FULL_SKY_ARCSEC:
            return np.zeros(n_comp, dtype=np.int64)
        xyz = _sky_to_unit_vectors_canon(ra_c, dec_c)

        theta_rad = math.radians(self.interaction_radius / 3600.0)
        chord_limit = 2.0 * math.sin(0.5 * theta_rad)
        cell_width = chord_limit / (2.0 * math.sqrt(3.0))

        # Collapse points into bounded-diameter cells (diameter <= chord_limit / 2 < chord_limit),
        # guaranteeing bounded packing degree and O(N) candidate cell pairs without O(K^2) blowup.
        if cell_width >= _MIN_CELL_WIDTH:
            cell_keys = np.floor(xyz / cell_width).astype(np.int64)
            uniq_keys, comp_cell_ids_raw = np.unique(cell_keys, axis=0, return_inverse=True)
            comp_cell_ids = np.asarray(comp_cell_ids_raw, dtype=np.int64).reshape(-1)
            cell_centers = (uniq_keys.astype(np.float64) + 0.5) * cell_width
        else:
            cell_centers, comp_cell_ids_raw = np.unique(xyz, axis=0, return_inverse=True)
            comp_cell_ids = np.asarray(comp_cell_ids_raw, dtype=np.int64).reshape(-1)

        # Conservative candidate bounds; exact angular verification prevents false positives.
        pair_query_radius = 1.5 * chord_limit * (1.0 + 1e-6) + 4e-15
        query_ub = _chord_upper_bound(self.interaction_radius)
        ambig_tol = 1e-9 * max(1.0, self.interaction_radius) + 1e-9

        n_cells = cell_centers.shape[0]
        if n_cells == 1:
            return np.zeros(n_comp, dtype=np.int64)

        # CSR index of member component indices per occupied cell (O(N), zero Python loops over N).
        order_idx = np.argsort(comp_cell_ids, kind="mergesort")
        sorted_cells = comp_cell_ids[order_idx]
        cell_counts = np.bincount(sorted_cells, minlength=n_cells)
        cell_offsets = np.empty(n_cells + 1, dtype=np.int64)
        cell_offsets[0] = 0
        np.cumsum(cell_counts, out=cell_offsets[1:])

        cell_tree = cKDTree(cell_centers)
        cell_pairs = cell_tree.query_pairs(r=pair_query_radius, output_type="ndarray")

        parent = list(range(n_cells))
        r_lim = self.interaction_radius
        state = _CellLinkState(
            ra_c=ra_c,
            dec_c=dec_c,
            xyz=xyz,
            order_idx=order_idx,
            cell_offsets=cell_offsets,
            local_trees={},
            r_lim=r_lim,
            r_clear_yes=r_lim - ambig_tol,
            r_clear_no=r_lim + ambig_tol,
            chord_clear_no=chord_limit + 1e-13,
            query_ub=query_ub,
        )

        for ca_raw, cb_raw in cell_pairs.tolist():
            ca, cb = int(ca_raw), int(cb_raw)
            ra_root = _uf_find(parent, ca)
            rb_root = _uf_find(parent, cb)
            if ra_root == rb_root:
                continue
            if _cells_should_link(ca, cb, state):
                if ra_root < rb_root:
                    parent[rb_root] = ra_root
                else:
                    parent[ra_root] = rb_root

        return _relabel_roots_by_first_appearance(parent, comp_cell_ids)
