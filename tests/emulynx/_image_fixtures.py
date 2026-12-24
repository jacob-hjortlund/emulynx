"""Shared duck-typed image plane and workspace IO helpers imported across image and survey tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from emulynx import GaussianPSFModel
from emulynx.images import ImagePlane, SceneGrid
from emulynx.stages import Stage
from emulynx.workspace import Workspace

__all__ = [
    "FakeStaticLightPlane",
    "SpyEstimatedPSFModel",
    "assert_ccddata_fits_roundtrip",
    "make_gaussian_galaxy",
    "make_test_plane",
    "pa_diff_deg",
    "read_product",
    "register_spy_producer",
    "write_product",
    "zero_science_noise",
]


class SpyEstimatedPSFModel(GaussianPSFModel):
    """Gaussian PSF wrapper recording accesses to ``.estimated``."""

    def __init__(self, obs: Any, calls: list[str]) -> None:
        super().__init__(obs)
        self._calls = calls

    @property
    def estimated(self) -> GaussianPSFModel:
        """Record ``'psf.estimated'`` access before returning ``self``."""
        self._calls.append("psf.estimated")
        return self


def register_spy_producer(
    work: Workspace, name: str, *, stage_index: int, calls: list[str], value: Any = None
) -> None:
    """Register a visit-scoped ``on_demand`` spy producer recording reads of ``name``."""

    class _SpyStage(Stage):
        scope, on_demand, writes = "visit", True, (name,)

        def run(self, w: Workspace) -> None:
            calls.append(name)
            w[name] = value

    w_set = frozenset({name})
    work._register_on_demand(
        name,
        stage_index=stage_index,
        stage=_SpyStage(),
        reads=frozenset(),
        writes=w_set,
        nested_specs={},
        scope="visit",
    )


class FakeStaticLightPlane:
    """Minimal duck-typed StaticLightPlane returning fixed oversampled FFTs without [images] deps."""

    def __init__(self, grid: SceneGrid, image_by_band: dict[str, np.ndarray]) -> None:
        self.grid = grid
        self._fft_by_band = {band: np.fft.rfft2(arr) for band, arr in image_by_band.items()}

    def fourier(self, band: str) -> np.ndarray:
        """Return precomputed rfft2 array for ``band``."""
        return self._fft_by_band[band]


def write_product(work: Workspace, stage_idx: int, name: str, value: Any) -> None:
    """Write a single workspace product inside a minimal write-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset(), writes=frozenset({name}), nested_specs={}):
        work[name] = value


def read_product(work: Workspace, name: str, *, stage_idx: int = 5) -> Any:
    """Read a single workspace product inside a minimal read-only stage scope."""
    with work._stage_scope(stage_idx, Stage(), reads=frozenset({name}), writes=frozenset(), nested_specs={}):
        return work[name]


def make_test_plane(
    data: NDArray[np.float64],
    variance: NDArray[np.float64] | None,
    *,
    ra0: float = 180.0,
    dec0: float = 0.0,
    rotation: float = 0.0,
    pixel_scale: float = 0.2,
    origin_i: int = 0,
    origin_j: int = 0,
    valid_bounds: tuple[int, int, int, int] | None = None,
) -> ImagePlane:
    """Build a lightweight ``ImagePlane`` for image and survey pixel-stage unit tests."""
    return ImagePlane(
        data, variance, ra0, dec0, rotation, pixel_scale, origin_i, origin_j, valid_bounds=valid_bounds
    )


def pa_diff_deg(a: float, b: float) -> float:
    """Return smallest angular difference between two position angles modulo 180 deg."""
    diff = abs(a - b) % 180.0
    return min(diff, 180.0 - diff)


def zero_science_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatch science-image visit noise draws to deterministic zeros."""
    import emulynx.images._science as science_mod

    monkeypatch.setattr(
        science_mod,
        "_draw_visit_unit_noise_grid",
        lambda *_a, rel_i_2d, **_kw: np.zeros(rel_i_2d.shape, dtype=np.float64),
    )


def assert_ccddata_fits_roundtrip(
    trip: Any,
    cut: Any,
    *,
    expected_rotpa: float,
    tmp_dir: Path,
    sample_u: NDArray[np.float64],
    sample_v: NDArray[np.float64],
    wcs_reload_tol_arcsec: float = 1e-8,
) -> dict[str, Any]:
    """Assert CCDData metadata/planes, zero-warning FITS round-trip, and return reloaded planes."""
    import warnings

    from astropy import units as u
    from astropy.io import fits
    from astropy.nddata import CCDData, VarianceUncertainty

    planes = (
        ("science", trip.science, cut.science, cut.science_var, cut.science_psf),
        ("template", trip.template, cut.template, cut.template_var, cut.template_psf),
        ("difference", trip.difference, cut.difference, cut.difference_var, cut.science_psf),
    )
    reloaded_map: dict[str, Any] = {}
    for label, ccd, exp_data, exp_var, exp_psf in planes:
        assert ccd.unit == u.nJy and isinstance(ccd.uncertainty, VarianceUncertainty)
        assert ccd.uncertainty.unit == u.nJy**2 and ccd.flags is None and ccd.mask is None
        assert isinstance(ccd.header["ROTPA"], float)
        assert ccd.header["ROTPA"] == pytest.approx(expected_rotpa)
        assert np.array_equal(ccd.data, exp_data) and np.array_equal(ccd.uncertainty.array, exp_var)
        assert np.array_equal(ccd.psf, exp_psf)
        world = ccd.wcs.pixel_to_world(sample_u, sample_v)
        fits_path = tmp_dir / f"{label}.fits"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ccd.write(
                fits_path,
                format="fits",
                hdu_uncertainty="UNCERT",
                hdu_psf="PSFIMAGE",
                hdu_mask=None,
                hdu_flags=None,
            )
            with fits.open(fits_path) as hdul:
                assert [h.name for h in hdul] == ["PRIMARY", "UNCERT", "PSFIMAGE"]
            reloaded = CCDData.read(fits_path, hdu_uncertainty="UNCERT", hdu_psf="PSFIMAGE")
        assert reloaded.unit == u.nJy and isinstance(reloaded.uncertainty, VarianceUncertainty)
        assert reloaded.uncertainty.unit == u.nJy**2 and reloaded.flags is None and reloaded.mask is None
        assert np.array_equal(reloaded.data, ccd.data)
        assert np.array_equal(reloaded.uncertainty.array, ccd.uncertainty.array)
        assert np.array_equal(reloaded.psf, ccd.psf)
        assert isinstance(reloaded.header["ROTPA"], float)
        assert reloaded.header["ROTPA"] == ccd.header["ROTPA"]
        sep = float(np.max(reloaded.wcs.pixel_to_world(sample_u, sample_v).separation(world).arcsec))
        assert sep < wcs_reload_tol_arcsec
        reloaded_map[label] = reloaded
    return reloaded_map


def make_gaussian_galaxy(
    grid: SceneGrid,
    *,
    sigma: float = 1.0,
    peak: float = 1e5,
    center: tuple[float, float] = (0.0, 0.0),
) -> FakeStaticLightPlane:
    """Build a smooth 2D Gaussian ``FakeStaticLightPlane`` in oversampled units."""
    xx, yy = np.meshgrid(
        (grid.origin_i + np.arange(grid.nx, dtype=np.float64)) * grid.pixel_scale - center[0],
        (grid.origin_j + np.arange(grid.ny, dtype=np.float64)) * grid.pixel_scale - center[1],
        indexing="xy",
    )
    amp = peak / float(grid.oversampling * grid.oversampling)
    return FakeStaticLightPlane(grid, {"r": amp * np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))})
