"""ASV performance benchmarks for emulynx keyed sampling and noise fields."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightcurvelynx.obstable.obs_table import ObsTable

from emulynx import KeyedSampler


class SamplerBenchmarks:
    """Benchmarks for vectorized keyed PRNG sampling and tangent-plane noise fields."""

    def setup(self) -> None:
        """Build a 1-visit ObsTable, KeyedSampler, and fixed query arrays."""
        table = pd.DataFrame(
            {
                "ra": [180.0],
                "dec": [0.0],
                "time": [60000.0],
                "filter": ["r"],
                "seeing": [0.7],
            }
        )
        obstable = ObsTable(table, pixel_scale=0.2, survey_name="lsst")
        self.sampler = KeyedSampler(42, "lsst", obstable=obstable)

        n_draws = 100_000
        self.ii = np.arange(n_draws, dtype=np.int64)
        self.jj = np.arange(n_draws, dtype=np.int64) - (n_draws // 2)

        rng = np.random.default_rng(12345)
        self.x = rng.uniform(-100.0, 100.0, size=1_000)
        self.y = rng.uniform(-100.0, 100.0, size=1_000)

    def time_keyed_normal(self) -> np.ndarray:
        """Measure vectorized 100k-point standard normal keyed draws."""
        return self.sampler.normal("bench.normal", 0, self.ii, self.jj)

    def time_noise_field_derivatives(self) -> object:
        """Measure 1,000-point tangent-plane noise field value, gradient, and Hessian."""
        return self.sampler.noise_field_tangent_derivatives(self.x, self.y, 0)
