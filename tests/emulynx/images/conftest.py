"""Shared pytest fixtures for image-domain unit and oracle tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _image_fixtures import (
    FakeStaticLightPlane as FakeStaticLightPlane,
)
from _image_fixtures import (
    SpyEstimatedPSFModel as SpyEstimatedPSFModel,
)
from _image_fixtures import (
    assert_ccddata_fits_roundtrip as assert_ccddata_fits_roundtrip,
)
from _image_fixtures import (
    make_gaussian_galaxy as make_gaussian_galaxy,
)
from _image_fixtures import (
    pa_diff_deg as pa_diff_deg,
)
from _image_fixtures import (
    read_product as read_product,
)
from _image_fixtures import (
    register_spy_producer as register_spy_producer,
)
from _image_fixtures import (
    write_product as write_product,
)
from _image_fixtures import (
    zero_science_noise as zero_science_noise,
)
from _psf_fixtures import (
    DipolePSFModel as DipolePSFModel,
)
from _psf_fixtures import (
    EllipticalPSFModel as EllipticalPSFModel,
)
from _psf_fixtures import (
    NoisyEstimatedPSFModel as NoisyEstimatedPSFModel,
)
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.survey_info import SurveyInfo

from emulynx import GaussianPSFModel, VisitContext
from emulynx.images import SceneGrid
from emulynx.images._stamp_format import (
    CompactStampPayload,
    StampCutout,
    compute_stamp_id,
    decode_flux_plane,
    decode_var_plane,
    encode_flux_plane,
    encode_var_plane,
)
from emulynx.images.psf import render_native_psf_stamp
from emulynx.workspace import Workspace


def set_visit(work: Workspace, obs_idx: int) -> None:
    """Activate ``VisitContext`` for ``obs_idx`` on ``work``."""
    obs = work.survey_info.obstable
    raw_ps = obs["pixel_scale"]
    ps = float(raw_ps) if isinstance(raw_ps, int | float | np.floating) else float(raw_ps.iloc[obs_idx])
    rot = float(obs["rotation"].iloc[obs_idx]) if "rotation" in obs else 0.0
    mjd, flt = float(obs["time"].iloc[obs_idx]), str(obs["filter"].iloc[obs_idx])
    work._set_visit(VisitContext(obs_idx, mjd, flt, ps, rot, None, None))


def make_visit_context(obs_idx: int, mjd: float, band: str, *, pixel_scale: float = 0.2) -> VisitContext:
    """Build a minimal north-up ``VisitContext`` for template tests."""
    return VisitContext(
        obs_idx=obs_idx,
        mjd=mjd,
        filter=band,
        pixel_scale=pixel_scale,
        rotation=0.0,
        psf_sigma=None,
        sigma_f=None,
    )


def make_survey_from_obstable(obstable: ObsTable, *, survey_name: str = "none") -> SurveyInfo:
    """Build a lightweight unvalidated ``SurveyInfo`` wrapping ``obstable``."""
    return SurveyInfo(obstable, passbands=None, noise_model=None, survey_name=survey_name, validate=False)


def make_diagnostic_objects_frame(
    scene_id: int,
    ra: float,
    dec: float,
    **extra: Any,
) -> pd.DataFrame:
    """Build a single-row diagnostic ``objects`` DataFrame with standard typed core columns."""
    cols: dict[str, Any] = {
        "scene_id": np.array([scene_id], dtype=np.int64),
        "local_object_id": np.array([0], dtype=np.int64),
        "ra": np.array([ra], dtype=np.float64),
        "dec": np.array([dec], dtype=np.float64),
        "ra_err": np.array([0.0], dtype=np.float64),
        "dec_err": np.array([0.0], dtype=np.float64),
        "n_detections": np.array([0], dtype=np.int64),
        "first_mjd": np.array([60000.0], dtype=np.float64),
        "last_mjd": np.array([60000.0], dtype=np.float64),
    }
    for name, val in extra.items():
        if isinstance(val, str):
            cols[name] = pd.Series([val], dtype=pd.StringDtype())
        elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            cols[name] = np.array([val], dtype=np.int64)
        elif isinstance(val, (float, np.floating)):
            cols[name] = np.array([val], dtype=np.float64)
        else:
            cols[name] = val
    return pd.DataFrame(cols)


def eval_gaussian(u: np.ndarray) -> np.ndarray:
    """Evaluate dimensionless unit-variance Gaussian radial profile ``exp(-0.5 * u^2)``."""
    return np.asarray(np.exp(-0.5 * u * u), dtype=np.float64)


def _make_seeing_obstable(
    seeing: float = 0.8, *, pixel_scale: float = 0.2, rotation_deg: float = 0.0
) -> ObsTable:
    """Build a single-visit ObsTable with seeing, pixel scale, and optional rotation."""
    cols: dict[str, list[Any]] = {
        "ra": [180.0],
        "dec": [0.0],
        "time": [60000.0],
        "filter": ["r"],
        "seeing": [seeing],
    }
    if rotation_deg != 0.0:
        cols["rotation"] = [rotation_deg]
    return ObsTable(pd.DataFrame(cols), pixel_scale=pixel_scale, survey_name="psf_test_survey")


def make_noise_obstable(
    n_visits: int | None = None,
    *,
    ra: float | Sequence[float] = 180.0,
    dec: float | Sequence[float] = 0.0,
    seeing: float | Sequence[float] = 0.8,
    times: float | Sequence[float] | None = None,
    rotation: float | Sequence[float] | None = None,
    pixel_scale: float | Sequence[float] = 0.2,
    zp: float = 2.0,
    sky_bg_e: float = 100.0,
    read_noise: float = 5.0,
    dark_current: float = 0.05,
    survey_name: str = "img_test",
) -> ObsTable:
    """Build an ``ObsTable`` with pixel-variance and PSF metadata for image tests."""
    n = n_visits or max(
        (len(v) for v in (ra, dec, seeing, times, rotation, pixel_scale) if isinstance(v, Sequence)),
        default=1,
    )

    def _col(val: float | Sequence[float]) -> np.ndarray:
        return (
            np.asarray(val, dtype=np.float64)
            if isinstance(val, Sequence)
            else np.full(n, val, dtype=np.float64)
        )

    seeing_arr = _col(seeing)
    data: dict[str, Any] = {
        "ra": _col(ra),
        "dec": _col(dec),
        "time": 60000.0 + np.arange(n, dtype=np.float64) if times is None else _col(times),
        "filter": ["r"] * n,
        "seeing": seeing_arr,
    }
    if rotation is not None:
        data["rotation"] = _col(rotation)
    scale_val: float | np.ndarray = _col(pixel_scale) if isinstance(pixel_scale, Sequence) else pixel_scale
    data["psf_footprint"] = GAUSS_EFF_AREA2FWHM_SQ * (seeing_arr / scale_val) ** 2
    if isinstance(pixel_scale, Sequence):
        data["pixel_scale"] = scale_val
    return ObsTable(
        pd.DataFrame(data),
        **({} if isinstance(pixel_scale, Sequence) else {"pixel_scale": pixel_scale}),
        zp=zp,
        sky_bg_e=sky_bg_e,
        read_noise=read_noise,
        dark_current=dark_current,
        exptime=30.0,
        nexposure=1,
        zp_err_mag=0.0,
        survey_name=survey_name,
        radius=1.75,
    )


def _render_gaussian_psf(seeing_arcsec: float, *, pixel_scale: float = 0.2) -> np.ndarray:
    """Render a native pixel-convolved circular Gaussian PSF stamp for ``seeing_arcsec``."""
    return render_native_psf_stamp(
        GaussianPSFModel(_make_seeing_obstable(seeing_arcsec, pixel_scale=pixel_scale)),
        0,
        pixel_scale,
    )


def _make_scene_grid(
    ny: int, nx: int, *, oversampling: int = 2, native_pixel_scale: float = 0.2
) -> SceneGrid:
    """Build a centered even-sized SceneGrid for FFT PSF tests."""
    return SceneGrid(
        ra0=180.0,
        dec0=0.0,
        native_pixel_scale=native_pixel_scale,
        oversampling=oversampling,
        nx=nx,
        ny=ny,
        origin_i=-(nx // 2),
        origin_j=-(ny // 2),
        pad_native_px=0,
    )


def _assert_zero_shift_fft(
    psf_fft: np.ndarray,
    grid: SceneGrid,
    impulses: tuple[tuple[int, int], ...],
) -> None:
    """Assert read-only complex128 unit-DC zero-shift FFT across impulse positions."""
    assert psf_fft.dtype == np.complex128
    assert psf_fft.shape == (grid.ny, grid.nx // 2 + 1)
    assert not psf_fft.flags.writeable
    assert psf_fft[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert float(np.max(np.abs(psf_fft.imag))) < 1e-12
    for j0, i0 in impulses:
        delta = np.zeros(grid.shape, dtype=np.float64)
        delta[j0, i0] = 1.0
        conv = np.fft.irfft2(np.fft.rfft2(delta) * psf_fft, s=grid.shape)
        assert np.unravel_index(int(np.argmax(conv)), conv.shape) == (j0, i0)
        assert float(conv.sum()) == pytest.approx(1.0, abs=1e-12)
        dj = (np.arange(grid.ny, dtype=np.float64) - j0 + grid.ny // 2) % grid.ny - grid.ny // 2
        di = (np.arange(grid.nx, dtype=np.float64) - i0 + grid.nx // 2) % grid.nx - grid.nx // 2
        assert abs(float(np.sum(conv * dj[:, None]))) < 1e-12
        assert abs(float(np.sum(conv * di[None, :]))) < 1e-12


def make_stamp_payload(
    *,
    cutout_size: int,
    psf_sci: np.ndarray,
    psf_tmpl: np.ndarray,
    seed: int = 0,
    stamp_id: int | None = None,
    obs_idx: int = 0,
    is_detection: bool = True,
    quantization_divisor: float | None = 16.0,
    compact_variance: bool = True,
) -> CompactStampPayload:
    """Build a deterministic encoded ``CompactStampPayload`` for stamp storage and loader tests."""
    sci = np.random.default_rng(1417 + seed).normal(0.0, 10.0, (cutout_size, cutout_size))
    sci[cutout_size // 2, cutout_size // 2] = 500.0 + seed
    sci_var = np.full((cutout_size, cutout_size), 100.0 + seed, dtype=np.float64)
    tmpl_var = np.full((cutout_size, cutout_size), 25.0 + 0.5 * seed, dtype=np.float64)
    enc_f = [
        encode_flux_plane(arr, bg_variance=bg, quantization_divisor=quantization_divisor)
        for arr, bg in ((sci, 100.0), (sci * 0.4, 25.0), (sci * 0.6, 125.0))
    ]
    enc_v = [
        encode_var_plane(arr, bg_variance=bg, compact_variance=compact_variance)
        for arr, bg in ((sci_var, 100.0), (tmpl_var, 25.0), (sci_var + tmpl_var, 125.0))
    ]
    sid = (
        stamp_id
        if stamp_id is not None
        else compute_stamp_id(
            is_detection=is_detection,
            obs_idx=obs_idx,
            peak_px=(seed, seed + 1) if is_detection else None,
            sky_deg=(12.3 + seed * 1e-3, -45.6) if not is_detection else None,
        )
    )
    return CompactStampPayload(
        stamp_id=sid,
        obs_idx=obs_idx,
        is_detection=is_detection,
        cutout_size=cutout_size,
        science_flux=enc_f[0][0],
        science_flux_scale=enc_f[0][1],
        science_var=enc_v[0][0],
        science_var_scale=enc_v[0][1],
        template_flux=enc_f[1][0],
        template_flux_scale=enc_f[1][1],
        template_var=enc_v[1][0],
        template_var_scale=enc_v[1][1],
        diff_flux=enc_f[2][0],
        diff_flux_scale=enc_f[2][1],
        diff_var=enc_v[2][0],
        diff_var_scale=enc_v[2][1],
        science_psf_size=int(psf_sci.shape[0]),
        science_psf_bytes=np.ascontiguousarray(psf_sci, dtype="<f4").tobytes(),
        template_psf_size=int(psf_tmpl.shape[0]),
        template_psf_bytes=np.ascontiguousarray(psf_tmpl, dtype="<f4").tobytes(),
        ra=150.0 + seed * 1e-4,
        dec=-2.5 + seed * 1e-4,
        crpix_x=0.5 * cutout_size + 0.5,
        crpix_y=0.5 * cutout_size + 0.25,
        cd11=-5.5e-5,
        cd12=1.0e-6,
        cd21=1.2e-6,
        cd22=5.5e-5,
        rotpa=37.5 + seed * 0.1,
    )


def assert_stamp_matches_payload(
    rec: StampCutout,
    exp: CompactStampPayload,
    *,
    expected_oid: int,
    flux_dtype: str = "int16",
    var_dtype: str = "float16",
) -> None:
    """Assert decoded ``StampCutout`` fields, planes, read-only CD/PSFs match ``exp``."""
    w = exp.cutout_size
    assert isinstance(rec, StampCutout)
    assert (rec.stamp_id, rec.object_id, rec.obs_idx, rec.cutout_size) == (
        exp.stamp_id,
        expected_oid,
        exp.obs_idx,
        w,
    )
    assert rec.is_detection is exp.is_detection
    checks = (
        ("science", "science_flux", "science_flux_scale", decode_flux_plane, flux_dtype),
        ("science_var", "science_var", "science_var_scale", decode_var_plane, var_dtype),
        ("template", "template_flux", "template_flux_scale", decode_flux_plane, flux_dtype),
        ("template_var", "template_var", "template_var_scale", decode_var_plane, var_dtype),
        ("difference", "diff_flux", "diff_flux_scale", decode_flux_plane, flux_dtype),
        ("difference_var", "diff_var", "diff_var_scale", decode_var_plane, var_dtype),
    )
    for attr, b_attr, s_attr, fn, dt in checks:
        assert np.array_equal(
            getattr(rec, attr), fn(getattr(exp, b_attr), w, float(getattr(exp, s_attr)), dt)
        )
    assert (rec.ra, rec.dec, rec.crpix_x, rec.crpix_y, rec.rotpa) == (
        exp.ra,
        exp.dec,
        exp.crpix_x,
        exp.crpix_y,
        exp.rotpa,
    )
    assert rec.cd.shape == (2, 2) and rec.cd.dtype == np.float64 and not rec.cd.flags.writeable
    assert np.array_equal(rec.cd, np.array([[exp.cd11, exp.cd12], [exp.cd21, exp.cd22]]))
    for pb, ps, arr in (
        (exp.science_psf_bytes, exp.science_psf_size, rec.science_psf),
        (exp.template_psf_bytes, exp.template_psf_size, rec.template_psf),
    ):
        assert arr.dtype == np.float32 and not arr.flags.writeable
        assert np.array_equal(arr, np.frombuffer(pb, dtype="<f4").reshape(ps, ps))


@pytest.fixture
def make_seeing_obstable() -> Callable[..., ObsTable]:
    """Return a helper building a single-visit seeing-backed ``ObsTable``."""
    return _make_seeing_obstable


@pytest.fixture
def make_scene_grid() -> Callable[..., SceneGrid]:
    """Return a helper building a centered even-sized ``SceneGrid`` for FFT PSF tests."""
    return _make_scene_grid


@pytest.fixture
def assert_zero_shift_fft() -> Callable[..., None]:
    """Return an assertion helper checking unit-DC zero-shift FFT behavior."""
    return _assert_zero_shift_fft
