"""Zero-extra multi-component Sersic ``GalaxyLight`` ``FunctionNode``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from lightcurvelynx.base_models import FunctionNode
from numpy.typing import NDArray
from scipy.special import gammaincinv

from emulynx._validation import coerce_float64_array, normalize_str_tuple
from emulynx.sampler import tangent_to_sky

from ._sersic import (
    MORPH_PARAMS,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    SERSIC_Q_MAX,
    SERSIC_Q_MIN,
    parse_galaxy_columns,
    sersic_b_n,
    validate_galaxy_identifier,
)

__all__ = ["GalaxyLight"]

_UNSET: Any = object()
_REQUIRED_SPEC_KEYS: frozenset[str] = frozenset({"flux", *MORPH_PARAMS})
_ALL_POS_OUTPUTS: tuple[str, ...] = ("offset_ra", "offset_dec", "ra_gal", "dec_gal")
_MORPH_RANGE: dict[str, tuple[float, float]] = {
    "n": (SERSIC_N_MIN, SERSIC_N_MAX),
    "q": (SERSIC_Q_MIN, SERSIC_Q_MAX),
}
_PositionMode = Literal["follow_light", "offset", "centre", "lens_uncentered"]


def _galaxy_light_noop(**_: Any) -> None:
    """Picklable no-op callable for FunctionNode subclasses overriding compute()."""
    return None


def _coerce_pos_const(val: Any) -> Any:
    """Coerce non-bool numeric scalar constants to float for Arrow float64 GraphState parity."""
    if isinstance(val, int | float | np.integer | np.floating) and not isinstance(val, bool | np.bool_):
        return float(val)
    return val


def _resolve_bands(
    components: Mapping[str, Mapping[str, Any]], bands: Sequence[str] | None
) -> tuple[str, ...]:
    """Validate component mappings and return canonical unique band names."""
    if not isinstance(components, Mapping) or not components:
        raise ValueError("components must be a non-empty mapping of component specs.")
    comp_names = sorted(components)
    for comp in comp_names:
        validate_galaxy_identifier(comp, name="component name", is_component=True)
        spec = components[comp]
        if not isinstance(spec, Mapping) or set(spec) != _REQUIRED_SPEC_KEYS:
            raise ValueError(f"Component {comp!r} must have keys {sorted(_REQUIRED_SPEC_KEYS)}.")
        flux_map = spec["flux"]
        if not isinstance(flux_map, Mapping) or not flux_map:
            raise ValueError(f"Component {comp!r} 'flux' must be a non-empty band mapping.")
        for band_key in flux_map:
            validate_galaxy_identifier(band_key, name="band")
    if bands is None:
        resolved = tuple(sorted(components[comp_names[0]]["flux"]))
    else:
        resolved = normalize_str_tuple(bands, name="bands", deduplicate=False)
        if not resolved or len(set(resolved)) != len(resolved):
            raise ValueError(f"bands must be non-empty and unique, got {list(resolved)!r}.")
    band_set = set(resolved)
    for comp in comp_names:
        if set(components[comp]["flux"]) != band_set:
            raise ValueError(f"Component {comp!r} flux bands do not match {sorted(band_set)}.")
    return resolved


def _resolve_mode(
    ra: Any,
    dec: Any,
    centre: tuple[Any, Any] | None,
    offset: Literal["follow_light"] | tuple[Any, Any] | None,
    offset_band: str | None,
    band_set: frozenset[str],
) -> tuple[_PositionMode, dict[str, Any], tuple[str, ...]]:
    """Validate positioning mode exclusivity and return mode, inputs, and outputs."""
    if centre is not None:
        bad_offset = offset is not _UNSET and offset is not None
        if ra is not None or dec is not None or offset_band is not None or bad_offset:
            raise ValueError("centre=(ra, dec) cannot be combined with ra, dec, offset, or offset_band.")
        if not isinstance(centre, tuple) or len(centre) != 2 or any(v is None for v in centre):
            raise ValueError("centre must be a 2-tuple (ra, dec) of non-None specs, or None.")
        inp = {"ra_gal": _coerce_pos_const(centre[0]), "dec_gal": _coerce_pos_const(centre[1])}
        return "centre", inp, ("offset_ra", "offset_dec")
    if offset is None:
        if ra is not None or dec is not None or offset_band is not None:
            raise ValueError("centre=None, offset=None cannot be combined with ra, dec, or offset_band.")
        return "lens_uncentered", {}, _ALL_POS_OUTPUTS
    if isinstance(offset, str) and offset == "follow_light":
        if ra is None or dec is None:
            raise ValueError("offset='follow_light' requires both ra and dec.")
        if not isinstance(offset_band, str) or offset_band not in band_set:
            raise ValueError(f"offset_band must be one of {sorted(band_set)}, got {offset_band!r}.")
        return "follow_light", {"ra": ra, "dec": dec}, _ALL_POS_OUTPUTS
    if isinstance(offset, tuple):
        if len(offset) != 2 or any(v is None for v in offset):
            raise ValueError("offset tuple must be (dx, dy) with two non-None specs.")
        if offset_band is not None or ra is None or dec is None:
            raise ValueError("offset=(dx, dy) requires ra/dec and forbids offset_band.")
        inp = {
            "ra": ra,
            "dec": dec,
            "offset_ra": _coerce_pos_const(offset[0]),
            "offset_dec": _coerce_pos_const(offset[1]),
        }
        return "offset", inp, ("ra_gal", "dec_gal")
    raise ValueError("Specify offset='follow_light', offset=(dx, dy), centre=(ra, dec), or both None.")


def _as_1d_float64(value: Any, *, name: str, n_samples: int) -> NDArray[np.float64]:
    """Coerce scalar or 1D input to a float64 array of length n_samples."""
    arr = coerce_float64_array(value, name=name)
    if arr.ndim == 0:
        return np.full(n_samples, float(arr), dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == n_samples:
        return arr
    raise ValueError(f"{name} must be scalar or 1D of length {n_samples}, got shape {arr.shape}.")


def _validate_and_collect_params(
    args: Mapping[str, Any],
    flux_keys: tuple[str, ...],
    morph_keys: tuple[tuple[str, str], ...],
    n_samples: int,
    node: str,
) -> dict[str, NDArray[np.float64]]:
    """Coerce and validate all component flux and morphology arrays upfront."""
    arrays: dict[str, NDArray[np.float64]] = {}
    for key in flux_keys:
        arr = _as_1d_float64(args[key], name=f"{node}.{key}", n_samples=n_samples)
        if not bool(np.all(np.isfinite(arr) & (arr >= 0.0))):
            raise ValueError(f"Node {node!r}: galaxy flux {key!r} must be finite and >= 0.")
        arrays[key] = arr
    for param, key in morph_keys:
        arr = _as_1d_float64(args[key], name=f"{node}.{key}", n_samples=n_samples)
        if param in _MORPH_RANGE:
            lo, hi = _MORPH_RANGE[param]
            ok = bool(np.all(np.isfinite(arr) & (arr >= lo) & (arr <= hi)))
        elif param == "r_eff":
            ok = bool(np.all(np.isfinite(arr) & (arr > 0.0)))
        else:
            ok = bool(np.all(np.isfinite(arr)))
        if not ok:
            raise ValueError(f"Node {node!r}: morphology parameter {key!r} is out of valid bounds.")
        arrays[key] = arr
    return arrays


def _sample_follow_light(
    arrays: Mapping[str, NDArray[np.float64]],
    offset_flux_keys: tuple[str, ...],
    offset_morph_keys: tuple[tuple[str, str, str, str], ...],
    n_samples: int,
    rng: np.random.Generator,
    node: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw flux-weighted component and elliptical Sersic sky-frame offsets."""
    flux_mat = np.stack([arrays[k] for k in offset_flux_keys], axis=0)
    total_flux = flux_mat.sum(axis=0)
    if not np.all(total_flux > 0.0):
        raise ValueError(f"Node {node!r}: total offset_band flux must be > 0 for offset='follow_light'.")
    cdf = np.cumsum(flux_mat / total_flux, axis=0)
    cdf[-1, :] = 1.0
    comp_idx = (rng.random(n_samples)[np.newaxis, :] >= cdf).sum(axis=0)
    s_idx = np.arange(n_samples)
    n_s, r_eff_s, q_s, pa_s = (
        np.stack([arrays[ks[i]] for ks in offset_morph_keys], axis=0)[comp_idx, s_idx] for i in range(4)
    )
    u_rad = rng.random(n_samples)
    psi = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)
    radius = r_eff_s * (gammaincinv(2.0 * n_s, u_rad) / sersic_b_n(n_s)) ** n_s
    a_maj, b_min = radius * np.cos(psi), q_s * radius * np.sin(psi)
    pa_rad = np.deg2rad(pa_s)
    return a_maj * np.sin(pa_rad) + b_min * np.cos(pa_rad), a_maj * np.cos(pa_rad) - b_min * np.sin(pa_rad)


def _offset_to_sky(
    offset_ra: NDArray[np.float64],
    offset_dec: NDArray[np.float64],
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    node: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project sky-frame offsets to galaxy sky coordinates with node context."""
    try:
        return tangent_to_sky(-offset_ra, -offset_dec, ra, dec)
    except ValueError as exc:
        raise ValueError(f"Node {node!r}: {exc}") from exc


class GalaxyLight(FunctionNode):
    """Sample multi-component Sersic galaxy photometry, morphology, and sky coordinates.

    Zero optional ``[images]`` packages are imported. Exposes ``ra_gal``, ``dec_gal``,
    ``offset_ra``, and ``offset_dec`` alongside ``<comp>_flux_<band>`` and
    ``<comp>_<morph>`` (or ``<comp>_<morph>_<band>``) parameters.

    Parameters
    ----------
    components : Mapping[str, Mapping[str, Any]]
        Component name to ``{"flux", "n", "r_eff", "q", "pa"}`` (``r_eff`` [arcsec],
        ``pa`` [deg E of N]). ``"flux"`` must be a required per-band mapping of intrinsic,
        unlensed observer-frame fluxes in **nJy**; morphology may be shared or per-band mappings.
    bands : Sequence[str] or None, optional
        Unique band keys; inferred from ``"flux"`` keys when ``None``.
    ra, dec : Any, optional
        Transient reference coordinates [deg] for ``follow_light`` / ``offset`` modes.
    centre : tuple[Any, Any] or None, optional
        ``(ra_gal, dec_gal)`` [deg], or ``None`` with ``offset=None`` for uncentered lenses.
    offset : {"follow_light"} or tuple[Any, Any] or None, optional
        ``"follow_light"``, explicit ``(dx, dy)`` [arcsec E, N], or ``None``.
    offset_band : str or None, optional
        Weighting and morphology band for ``offset="follow_light"``.
    node_label : str or None, optional
        Optional validated ``lightcurvelynx`` node label prefix.

    Raises
    ------
    ValueError
        If ``components``, ``bands``, ``node_label``, or mode arguments are invalid.
    """

    def __init__(
        self,
        components: Mapping[str, Mapping[str, Any]],
        *,
        bands: Sequence[str] | None = None,
        ra: Any = None,
        dec: Any = None,
        centre: tuple[Any, Any] | None = None,
        offset: Literal["follow_light"] | tuple[Any, Any] | None = _UNSET,
        offset_band: str | None = None,
        node_label: str | None = None,
    ) -> None:
        if node_label is not None:
            validate_galaxy_identifier(node_label, name="node_label")
        resolved_bands = _resolve_bands(components, bands)
        band_set = frozenset(resolved_bands)
        mode, mode_inputs, outputs = _resolve_mode(ra, dec, centre, offset, offset_band, band_set)

        inputs: dict[str, Any] = dict(mode_inputs)
        node_name = node_label if node_label is not None else type(self).__name__

        def add_input(key: str, value: Any) -> None:
            if key in inputs:
                raise ValueError(f"Colliding parameter key {key!r} on node {node_name!r}.")
            inputs[key] = value

        flux_keys: list[str] = []
        morph_keys: list[tuple[str, str]] = []
        offset_flux_keys: list[str] = []
        offset_morph_keys: list[tuple[str, str, str, str]] = []
        for comp in sorted(components):
            spec = components[comp]
            for band in resolved_bands:
                f_key = f"{comp}_flux_{band}"
                add_input(f_key, spec["flux"][band])
                flux_keys.append(f_key)
            if offset_band is not None:
                offset_flux_keys.append(f"{comp}_flux_{offset_band}")
            comp_m: dict[str, str] = {}
            for param in MORPH_PARAMS:
                raw_val = spec[param]
                if isinstance(raw_val, Mapping):
                    if set(raw_val) != band_set:
                        raise ValueError(
                            f"Component {comp!r} {param!r} bands != {sorted(band_set)} on node {node_name!r}."
                        )
                    for band in resolved_bands:
                        m_key = f"{comp}_{param}_{band}"
                        add_input(m_key, raw_val[band])
                        morph_keys.append((param, m_key))
                    if offset_band is not None:
                        comp_m[param] = f"{comp}_{param}_{offset_band}"
                else:
                    m_key = f"{comp}_{param}"
                    add_input(m_key, raw_val)
                    morph_keys.append((param, m_key))
                    comp_m[param] = m_key
            if offset_band is not None:
                offset_morph_keys.append((comp_m["n"], comp_m["r_eff"], comp_m["q"], comp_m["pa"]))

        parse_galaxy_columns([f"_g.{k}" for k in inputs], "_g")
        self._mode: _PositionMode = mode
        self._flux_keys = tuple(flux_keys)
        self._morph_keys = tuple(morph_keys)
        self._offset_flux_keys = tuple(offset_flux_keys)
        self._offset_morph_keys = tuple(offset_morph_keys)
        super().__init__(_galaxy_light_noop, node_label=node_label, outputs=list(outputs), **inputs)

    def compute(
        self, graph_state: Any, rng_info: np.random.Generator | None = None, **kwargs: Any
    ) -> list[Any]:
        """Validate drawn parameters and compute positioning outputs.

        Parameters
        ----------
        graph_state : GraphState
            Current ``lightcurvelynx`` graph state holding sampled inputs.
        rng_info : numpy.random.Generator or None, optional
            Random generator used when ``offset="follow_light"``.
        **kwargs : Any
            Optional input overrides forwarded to ``_build_inputs``.

        Returns
        -------
        list[float] or list[numpy.ndarray]
            Outputs matching ``self.outputs`` (scalars when ``num_samples == 1``).

        Raises
        ------
        ValueError
            If any drawn parameter, sky coordinate, or ``offset_band`` flux is invalid.
        """
        args = self._build_inputs(graph_state, **kwargs)
        n_samples = int(graph_state.num_samples)
        nn = self.node_string
        arrays = _validate_and_collect_params(args, self._flux_keys, self._morph_keys, n_samples, nn)

        if self._mode in ("follow_light", "offset"):
            ra = _as_1d_float64(args["ra"], name=f"{nn}.ra", n_samples=n_samples)
            dec = _as_1d_float64(args["dec"], name=f"{nn}.dec", n_samples=n_samples)
            if self._mode == "follow_light":
                rng = np.random.default_rng() if rng_info is None else rng_info
                offset_ra, offset_dec = _sample_follow_light(
                    arrays, self._offset_flux_keys, self._offset_morph_keys, n_samples, rng, nn
                )
                ra_gal, dec_gal = _offset_to_sky(offset_ra, offset_dec, ra, dec, nn)
                raw_out = [offset_ra, offset_dec, ra_gal, dec_gal]
            else:
                offset_ra = _as_1d_float64(args["offset_ra"], name=f"{nn}.offset_ra", n_samples=n_samples)
                offset_dec = _as_1d_float64(args["offset_dec"], name=f"{nn}.offset_dec", n_samples=n_samples)
                ra_gal, dec_gal = _offset_to_sky(offset_ra, offset_dec, ra, dec, nn)
                for key, arr in (("offset_ra", offset_ra), ("offset_dec", offset_dec)):
                    graph_state.set(nn, key, float(arr[0]) if n_samples == 1 else arr)
                raw_out = [ra_gal, dec_gal]
        else:
            if self._mode == "centre":
                ra_gal = _as_1d_float64(args["ra_gal"], name=f"{nn}.ra_gal", n_samples=n_samples)
                dec_gal = _as_1d_float64(args["dec_gal"], name=f"{nn}.dec_gal", n_samples=n_samples)
                if not np.all(np.isfinite(ra_gal)):
                    raise ValueError(f"Node {nn!r}: ra_gal must be finite.")
                if not np.all(np.isfinite(dec_gal) & (dec_gal >= -90.0) & (dec_gal <= 90.0)):
                    raise ValueError(f"Node {nn!r}: dec_gal must be finite and within [-90, 90] deg.")
                for key, arr in (("ra_gal", ra_gal), ("dec_gal", dec_gal)):
                    graph_state.set(nn, key, float(arr[0]) if n_samples == 1 else arr)
            raw_out = [np.full(n_samples, np.nan, dtype=np.float64) for _ in self.outputs]

        results: list[Any] = [float(arr[0]) for arr in raw_out] if n_samples == 1 else raw_out
        self._save_results(results, graph_state)
        return results
