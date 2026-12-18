"""Friends-of-friends spatial scene grouping on the unit sphere."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from lightcurvelynx.survey_info import SurveyInfo
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .._validation import coerce_float64_array, require_float, require_int
from ..exceptions import CompatibilityError
from ..hats_io import (
    _FULL_SKY_ARCSEC,
    DEFAULT_MAX_HATS_ORDER,
    _sky_to_unit_vectors_canon,
    angular_separation_arcsec,
    angular_separation_arcsec_unit,
    canonicalize_sky_coords,
)
from ..stages import SceneStage, _validate_obstable_pixel_scale

__all__ = ["FriendsOfFriendsScenes"]

_MIN_CELL_WIDTH: float = 1e-15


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
        s_size = require_int(
            stamp_size,
            name="stamp_size",
            min_val=1,
            type_exc=CompatibilityError,
            value_exc=CompatibilityError,
        )
        survey_name = survey_info.survey_name
        max_pixel_scale = _validate_obstable_pixel_scale(
            survey_info.obstable,
            survey_name=survey_name,
            stage_name="FriendsOfFriendsScenes.check_compatibility",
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
        ra_arr = coerce_float64_array(ra, name="ra")
        dec_arr = coerce_float64_array(dec, name="dec")
        if ra_arr.ndim != 1 or dec_arr.ndim != 1:
            raise ValueError("FriendsOfFriendsScenes.group expects 1D ra and dec coordinate arrays.")
        if ra_arr.shape[0] != dec_arr.shape[0]:
            raise ValueError(
                "FriendsOfFriendsScenes.group ra and dec lengths must match "
                f"({ra_arr.shape[0]} vs {dec_arr.shape[0]})."
            )

        n_comp = ra_arr.shape[0]
        if n_comp == 0:
            return np.empty(0, dtype=np.int64)
        ra_c, dec_c = canonicalize_sky_coords(ra_arr, dec_arr)
        xyz = _sky_to_unit_vectors_canon(ra_c, dec_c)
        if n_comp == 1:
            return np.array([0], dtype=np.int64)
        if self.interaction_radius > _FULL_SKY_ARCSEC:
            return np.zeros(n_comp, dtype=np.int64)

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
        query_ub = chord_limit * (1.0 + 1e-6) + 4e-15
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

        def _find(x: int) -> int:
            """Return the union-find root of cell ``x`` with path compression."""
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:
                nxt = parent[x]
                parent[x] = root
                x = nxt
            return root

        def _union(a: int, b: int) -> None:
            """Merge the union-find components containing cells ``a`` and ``b``."""
            ra_root = _find(a)
            rb_root = _find(b)
            if ra_root != rb_root:
                if ra_root < rb_root:
                    parent[rb_root] = ra_root
                else:
                    parent[ra_root] = rb_root

        local_trees: dict[int, cKDTree] = {}
        r_lim = self.interaction_radius
        r_clear_yes = r_lim - ambig_tol
        r_clear_no = r_lim + ambig_tol

        for ca_raw, cb_raw in cell_pairs.tolist():
            ca = int(ca_raw)
            cb = int(cb_raw)
            if _find(ca) == _find(cb):
                continue

            sa, ea = int(cell_offsets[ca]), int(cell_offsets[ca + 1])
            sb, eb = int(cell_offsets[cb]), int(cell_offsets[cb + 1])
            len_a = ea - sa
            len_b = eb - sb

            if len_a == 1 and len_b == 1:
                ia = int(order_idx[sa])
                ib = int(order_idx[sb])
                sep = float(angular_separation_arcsec_unit(xyz[ia], xyz[ib]))
                if sep < r_clear_yes or (
                    sep <= r_clear_no
                    and float(
                        angular_separation_arcsec(
                            float(ra_c[ia]), float(dec_c[ia]), float(ra_c[ib]), float(dec_c[ib])
                        )
                    )
                    < r_lim
                ):
                    _union(ca, cb)
                continue

            # Query the smaller cell against a cached cKDTree on the larger cell.
            if len_a <= len_b:
                small_idx = order_idx[sa:ea]
                large_cid, large_idx = cb, order_idx[sb:eb]
            else:
                small_idx = order_idx[sb:eb]
                large_cid, large_idx = ca, order_idx[sa:ea]

            pts_small = xyz[small_idx]
            pts_large = xyz[large_idx]
            sub_tree = local_trees.get(large_cid)
            if sub_tree is None:
                sub_tree = cKDTree(pts_large)
                local_trees[large_cid] = sub_tree

            dists, nn_idx = sub_tree.query(pts_small, k=1, distance_upper_bound=query_ub)
            hit_mask = np.isfinite(dists) & (nn_idx < len(pts_large))
            if bool(np.any(hit_mask)):
                hit_pos = np.flatnonzero(hit_mask)
                seps = angular_separation_arcsec_unit(pts_small[hit_pos], pts_large[nn_idx[hit_pos]])
                if bool(np.any(seps < r_clear_yes)):
                    _union(ca, cb)
                    continue
                ambig_pos = hit_pos[seps <= r_clear_no]
                if ambig_pos.size > 0:
                    _, uniq_s_pos = np.unique(
                        np.column_stack((ra_c[small_idx[ambig_pos]], dec_c[small_idx[ambig_pos]])),
                        axis=0,
                        return_index=True,
                    )
                    for p_local in ambig_pos[uniq_s_pos].tolist():
                        ia = int(small_idx[p_local])
                        # Check all near-boundary neighbors in the large cell in case of float64 norm ties.
                        cand_large = sub_tree.query_ball_point(pts_small[p_local], r=query_ub)
                        if cand_large:
                            ib_arr = large_idx[np.asarray(cand_large, dtype=np.int64)]
                            uniq_b = np.unique(np.column_stack((ra_c[ib_arr], dec_c[ib_arr])), axis=0)
                            exact_seps = angular_separation_arcsec(
                                float(ra_c[ia]), float(dec_c[ia]), uniq_b[:, 0], uniq_b[:, 1]
                            )
                            if bool(np.any(exact_seps < r_lim)):
                                _union(ca, cb)
                                break

        # Compress roots to canonical 0..n_scenes-1 labels ordered by first appearance.
        cell_roots = np.array([_find(c) for c in range(n_cells)], dtype=np.int64)
        comp_roots = cell_roots[comp_cell_ids]
        root_to_label: dict[int, int] = {}
        labels = np.empty(n_comp, dtype=np.int64)
        next_label = 0
        for i, r_val in enumerate(comp_roots.tolist()):
            lbl = root_to_label.get(r_val)
            if lbl is None:
                lbl = next_label
                root_to_label[r_val] = lbl
                next_label += 1
            labels[i] = lbl
        return labels
