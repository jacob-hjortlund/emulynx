"""Unit tests for ``emulynx.surveys.lsst.science_and_difference.ScienceAndDifference``."""

from __future__ import annotations

import numpy as np
import pytest

import emulynx.surveys.lsst as lsst
from emulynx import ScienceAndDifferenceStage
from emulynx.images import ScienceAndDifference as BaseScienceAndDifference
from emulynx.images.astrometry import DEFAULT_ASTROMETRIC_ERROR_ARCSEC, DEFAULT_DETECTOR_CELL_PX
from emulynx.surveys.lsst import ScienceAndDifference


def test_lsst_science_and_difference_defaults_and_inheritance() -> None:
    """Verify exact LSST defaults, inheritance, and stateless stage attributes."""
    stage = ScienceAndDifference()
    assert lsst.ScienceAndDifference is ScienceAndDifference
    assert isinstance(stage, BaseScienceAndDifference)
    assert isinstance(stage, ScienceAndDifferenceStage)
    assert stage.params == {}
    assert stage.scope == "visit"
    assert stage.on_demand is True
    assert stage.reads == BaseScienceAndDifference.reads
    assert stage.writes == BaseScienceAndDifference.writes

    assert stage.alard_deg_gauss == (4, 2, 2)
    assert stage.alard_sig_gauss == (0.7, 1.5, 3.0)
    assert stage.alard_gauss_beta == 2.0
    assert stage.alard_min_sig == 0.7
    assert stage.alard_min_sig_deconv == 0.4
    assert stage.kernel_size_fwhm_scaling == 6.0
    assert stage.kernel_size_min == 21
    assert stage.kernel_size_max == 35
    assert stage.astrometric_error == DEFAULT_ASTROMETRIC_ERROR_ARCSEC == 0.010
    assert stage.flux_scale_error == 0.005
    assert stage.cell_size_px == DEFAULT_DETECTOR_CELL_PX == 4000
    assert stage.do_decorrelation is True
    assert stage.match_estimated_psf is False


def test_lsst_science_and_difference_overrides_all_parameters() -> None:
    """Verify every LSST default can be overridden cleanly, including sequence and array inputs."""
    stage = ScienceAndDifference(
        alard_deg_gauss=[3, 1],
        alard_sig_gauss=[0.8, 1.8],
        alard_gauss_beta=2.2,
        alard_min_sig=0.6,
        alard_min_sig_deconv=0.35,
        kernel_size_fwhm_scaling=5.5,
        kernel_size_min=19,
        kernel_size_max=31,
        astrometric_error=0.02,
        flux_scale_error=0.01,
        cell_size_px=2048,
        do_decorrelation=False,
        match_estimated_psf=True,
    )
    assert stage.alard_deg_gauss == (3, 1)
    assert stage.alard_sig_gauss == (0.8, 1.8)
    assert stage.alard_gauss_beta == 2.2
    assert stage.alard_min_sig == 0.6
    assert stage.alard_min_sig_deconv == 0.35
    assert stage.kernel_size_fwhm_scaling == 5.5
    assert stage.kernel_size_min == 19
    assert stage.kernel_size_max == 31
    assert stage.astrometric_error == 0.02
    assert stage.flux_scale_error == 0.01
    assert stage.cell_size_px == 2048
    assert stage.do_decorrelation is False
    assert stage.match_estimated_psf is True

    arr_stage = ScienceAndDifference(
        alard_deg_gauss=np.array([2, 1], dtype=np.int64),
        alard_sig_gauss=np.array([0.6, 1.4], dtype=np.float64),
    )
    assert arr_stage.alard_deg_gauss == (2, 1)
    assert arr_stage.alard_sig_gauss == (0.6, 1.4)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"astrometric_error": -0.01}, ValueError),
        ({"flux_scale_error": 0.2}, ValueError),
        ({"kernel_size_min": 20}, ValueError),
        ({"cell_size_px": 0}, ValueError),
        ({"do_decorrelation": 1}, TypeError),
    ],
)
def test_lsst_science_and_difference_forwards_validation(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    """Invalid overrides fail via ``BaseScienceAndDifference`` validation."""
    with pytest.raises(exc_type):
        ScienceAndDifference(**kwargs)  # type: ignore[arg-type]
