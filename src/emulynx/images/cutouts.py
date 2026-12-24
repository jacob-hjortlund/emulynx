"""Survey-neutral ``Cutouts`` post-association stage and cutout box/codec helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .._validation import (
    is_missing_scalar,
    require_bool,
    require_float,
    require_int,
    require_nonempty_str,
)
from ..stages import ProductSpec, Stage
from ..workspace import ColumnSpec
from ._stamp_format import CompactStampPayload, encode_flux_plane, encode_var_plane

if TYPE_CHECKING:
    from ..workspace import Workspace
    from .grid import ImagePlane

__all__ = [
    "Cutouts",
]

_MAX_INT16_CUTOUT_SIZE: int = 32767
_BASE_READS: tuple[str, ...] = (
    "detections",
    "psf",
    "template",
    "science_image",
    "warped_template",
    "difference_image",
)
_DET_WRITES: tuple[str | ProductSpec, ...] = ("detections",)
_DET_AND_FORCED_WRITES: tuple[str | ProductSpec, ...] = ("detections", "forced")
_FORCED_READS_COLS: tuple[str, ...] = ("local_object_id", "obj_ra", "obj_dec")
_DET_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("stamp_id", "detection", pd.Int64Dtype()),
    ColumnSpec("cutout_size", "detection", pd.Int16Dtype()),
)
_FORCED_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("stamp_id", "forced", pd.Int64Dtype()),
    ColumnSpec("cutout_size", "forced", pd.Int16Dtype()),
)


def _resolve_cutout_size(raw_size: Any, *, min_cutout_size: int, max_cutout_size: int) -> int:
    """Clamp a finite cutout width to [min_cutout_size, max_cutout_size] without odd forcing."""
    if is_missing_scalar(raw_size):
        return min_cutout_size
    if isinstance(raw_size, bool | np.bool_):
        raise TypeError(f"size_col values must be numeric, got {type(raw_size).__name__}.")
    if isinstance(raw_size, int | np.integer):
        size = int(raw_size)
    elif isinstance(raw_size, float | np.floating):
        fval = float(raw_size)
        if not math.isfinite(fval):
            return min_cutout_size
        size = round(fval)
    else:
        raise TypeError(f"size_col values must be numeric, got {type(raw_size).__name__}.")
    return max(min_cutout_size, min(max_cutout_size, size))


def _encode_plane_pair(
    plane: ImagePlane,
    j_sl: slice,
    i_sl: slice,
    *,
    label: str,
    quantization_divisor: float | None,
    compact_variance: bool,
) -> tuple[bytes, np.float32, bytes, np.float32]:
    """Encode a plane's flux and variance cutout slices as compact little-endian buffers."""
    if plane.variance is None:
        raise ValueError(f"{label} plane requires variance to be set.")
    bg_var = 0.0 if plane.bg_variance is None else plane.bg_variance
    flux_bytes, flux_scale = encode_flux_plane(
        plane.data[j_sl, i_sl], bg_variance=bg_var, quantization_divisor=quantization_divisor
    )
    var_bytes, var_scale = encode_var_plane(
        plane.variance[j_sl, i_sl], bg_variance=bg_var, compact_variance=compact_variance
    )
    return flux_bytes, flux_scale, var_bytes, var_scale


def _extract_compact_cutout(
    sci_plane: ImagePlane,
    tmpl_plane: ImagePlane,
    diff_plane: ImagePlane,
    *,
    x_c: float,
    y_c: float,
    cutout_size: int,
    stamp_id: int,
    obs_idx: int,
    is_detection: bool,
    science_psf_size: int,
    science_psf_bytes: bytes,
    template_psf_size: int,
    template_psf_bytes: bytes,
    quantization_divisor: float | None,
    compact_variance: bool,
) -> CompactStampPayload | None:
    """Slice, validate bounds, and encode a 3-plane cutout into a detached payload, or None."""
    x_cf, y_cf = float(x_c), float(y_c)
    half_w = 0.5 * cutout_size
    i_min = math.floor(x_cf - half_w + 1.0)
    j_min = math.floor(y_cf - half_w + 1.0)
    i_max = i_min + cutout_size
    j_max = j_min + cutout_size

    row_sl, col_sl = diff_plane.valid_slices
    if i_min < col_sl.start or i_max > col_sl.stop or j_min < row_sl.start or j_max > row_sl.stop:
        return None

    j_sl = slice(j_min, j_max)
    i_sl = slice(i_min, i_max)
    sci_f, sci_fs, sci_v, sci_vs = _encode_plane_pair(
        sci_plane,
        j_sl,
        i_sl,
        label="science_image",
        quantization_divisor=quantization_divisor,
        compact_variance=compact_variance,
    )
    tmpl_f, tmpl_fs, tmpl_v, tmpl_vs = _encode_plane_pair(
        tmpl_plane,
        j_sl,
        i_sl,
        label="warped_template",
        quantization_divisor=quantization_divisor,
        compact_variance=compact_variance,
    )
    diff_f, diff_fs, diff_v, diff_vs = _encode_plane_pair(
        diff_plane,
        j_sl,
        i_sl,
        label="difference_image",
        quantization_divisor=quantization_divisor,
        compact_variance=compact_variance,
    )

    ra_arr, dec_arr = diff_plane.pixel_to_sky(x_cf, y_cf)
    cd = diff_plane.local_tan_cd(x_cf, y_cf)
    return CompactStampPayload(
        stamp_id=stamp_id,
        obs_idx=obs_idx,
        is_detection=is_detection,
        cutout_size=cutout_size,
        science_flux=sci_f,
        science_flux_scale=sci_fs,
        science_var=sci_v,
        science_var_scale=sci_vs,
        template_flux=tmpl_f,
        template_flux_scale=tmpl_fs,
        template_var=tmpl_v,
        template_var_scale=tmpl_vs,
        diff_flux=diff_f,
        diff_flux_scale=diff_fs,
        diff_var=diff_v,
        diff_var_scale=diff_vs,
        science_psf_size=science_psf_size,
        science_psf_bytes=science_psf_bytes,
        template_psf_size=template_psf_size,
        template_psf_bytes=template_psf_bytes,
        ra=float(ra_arr.item()),
        dec=float(dec_arr.item()),
        crpix_x=x_cf - i_min + 1.0,
        crpix_y=y_cf - j_min + 1.0,
        cd11=float(cd[0, 0]),
        cd12=float(cd[0, 1]),
        cd21=float(cd[1, 0]),
        cd22=float(cd[1, 1]),
        rotpa=float(diff_plane.rotation),
    )


class Cutouts(Stage):
    """Post-association stage extracting compact variable-size alert cutouts to Parquet.

    Writes ``stamp_id`` (``pd.Int64Dtype()``) and ``cutout_size`` (``pd.Int16Dtype()``)
    columns on ``detections`` (and optionally on unshadowed ``forced`` rows when
    ``include_forced=True``). Cutouts slice ``science_image``, un-matched
    ``warped_template``, and ``difference_image`` using ``floor(x_c - 0.5 * W + 1.0)``
    centering without odd-parity forcing and require ``output_path`` to be set.

    Parameters
    ----------
    min_cutout_size : int
        Minimum square cutout width [pixels] in ``[1, 32767]``.
    max_cutout_size : int
        Maximum square cutout width [pixels] in ``[min_cutout_size, 32767]``.
    size_col : str or None, default None
        Optional detection column supplying per-row cutout widths [pixels]. When
        ``None``, ``min_cutout_size`` must equal ``max_cutout_size``.
    include_forced : bool, default False
        When ``True``, also emit fixed-size cutouts for unshadowed ``forced`` rows.
    forced_cutout_size : int or None, default None
        Square cutout width [pixels] in ``[1, 32767]`` for opt-in forced rows;
        defaults to ``min_cutout_size`` when ``None``.
    quantization_divisor : float or None, default 16.0
        Divisor setting the ``int16`` flux quantization scale relative to background
        RMS (strictly positive finite). Pass ``None`` for lossless ``float32`` flux.
    compact_variance : bool, default True
        When ``True``, store variance planes as scaled ``float16``; when ``False``,
        store lossless ``float32`` variance.

    Raises
    ------
    TypeError
        If integer bounds, ``include_forced``, or ``compact_variance`` have wrong types.
    ValueError
        If size bounds, ``size_col``, or ``quantization_divisor`` violate their contracts.
    """

    requires_output_path: bool = True
    reads: tuple[str, ...] = _BASE_READS
    writes: tuple[str | ProductSpec, ...] = _DET_WRITES
    reads_columns: Mapping[str, tuple[str, ...]] = {}
    columns: tuple[ColumnSpec, ...] = _DET_COLUMNS

    def __init__(
        self,
        *,
        min_cutout_size: int,
        max_cutout_size: int,
        size_col: str | None = None,
        include_forced: bool = False,
        forced_cutout_size: int | None = None,
        quantization_divisor: float | None = 16.0,
        compact_variance: bool = True,
    ) -> None:
        min_sz = require_int(
            min_cutout_size, name="min_cutout_size", min_val=1, max_val=_MAX_INT16_CUTOUT_SIZE
        )
        max_sz = require_int(
            max_cutout_size, name="max_cutout_size", min_val=1, max_val=_MAX_INT16_CUTOUT_SIZE
        )
        if min_sz > max_sz:
            raise ValueError(f"min_cutout_size ({min_sz}) must be <= max_cutout_size ({max_sz}).")
        col_name = None if size_col is None else require_nonempty_str(size_col, name="size_col")
        if col_name is None and min_sz != max_sz:
            raise ValueError(
                f"min_cutout_size ({min_sz}) must equal max_cutout_size ({max_sz}) when size_col is None."
            )
        inc_forced = require_bool(include_forced, name="include_forced")
        forced_sz = (
            min_sz
            if forced_cutout_size is None
            else require_int(
                forced_cutout_size, name="forced_cutout_size", min_val=1, max_val=_MAX_INT16_CUTOUT_SIZE
            )
        )
        quant_div = (
            None
            if quantization_divisor is None
            else require_float(
                quantization_divisor, name="quantization_divisor", min_val=0.0, strict_min=True
            )
        )
        compact_var = require_bool(compact_variance, name="compact_variance")

        self._min_cutout_size: int = min_sz
        self._max_cutout_size: int = max_sz
        self._size_col: str | None = col_name
        self._include_forced: bool = inc_forced
        self._forced_cutout_size: int = forced_sz
        self._quantization_divisor: float | None = quant_div
        self._compact_variance: bool = compact_var
        self._flux_dtype: str = "float32" if quant_div is None else "int16"
        self._var_dtype: str = "float16" if compact_var else "float32"

        self.reads = (*_BASE_READS, "forced") if inc_forced else _BASE_READS
        self.writes = _DET_AND_FORCED_WRITES if inc_forced else _DET_WRITES
        det_cols = tuple(
            dict.fromkeys(
                ([col_name] if col_name is not None else []) + (["local_object_id"] if inc_forced else [])
            )
        )
        reads_cols: dict[str, tuple[str, ...]] = {}
        if det_cols:
            reads_cols["detections"] = det_cols
        if inc_forced:
            reads_cols["forced"] = _FORCED_READS_COLS
        self.reads_columns = reads_cols
        self.columns = (*_DET_COLUMNS, *_FORCED_COLUMNS) if inc_forced else _DET_COLUMNS

    @property
    def min_cutout_size(self) -> int:
        """Return minimum square cutout width [pixels]."""
        return self._min_cutout_size

    @property
    def max_cutout_size(self) -> int:
        """Return maximum square cutout width [pixels]."""
        return self._max_cutout_size

    @property
    def size_col(self) -> str | None:
        """Return detection column name supplying per-row cutout widths, or ``None``."""
        return self._size_col

    @property
    def include_forced(self) -> bool:
        """Return whether unshadowed ``forced`` rows receive cutouts."""
        return self._include_forced

    @property
    def forced_cutout_size(self) -> int:
        """Return fixed square cutout width [pixels] used for opt-in ``forced`` rows."""
        return self._forced_cutout_size

    @property
    def quantization_divisor(self) -> float | None:
        """Return ``int16`` flux quantization divisor, or ``None`` for ``float32`` flux."""
        return self._quantization_divisor

    @property
    def compact_variance(self) -> bool:
        """Return whether variance planes are stored as scaled ``float16``."""
        return self._compact_variance

    def required_image_cutout_size(self, *, stamp_size: int) -> int:
        """Return minimum square image cutout width [pixels] required by this stage.

        Parameters
        ----------
        stamp_size : int
            Square output stamp width [pixels] configured on ``PipelineEmulator``.

        Returns
        -------
        int
            ``max(max_cutout_size, forced_cutout_size)`` when ``include_forced=True``,
            otherwise ``max_cutout_size``.
        """
        _ = stamp_size
        if self._include_forced:
            return max(self._max_cutout_size, self._forced_cutout_size)
        return self._max_cutout_size

    def run(self, work: Workspace) -> None:
        """Extract and defer compact cutout payloads for surviving visit rows.

        Parameters
        ----------
        work : Workspace
            Active per-scene workspace mediating product reads/writes and deferred payloads.

        Raises
        ------
        NotImplementedError
            Raised until cutout execution is implemented.
        """
        _ = work
        raise NotImplementedError("Cutouts.run(work) is not yet implemented.")
