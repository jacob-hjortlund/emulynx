import importlib
import importlib.util
from pathlib import Path

import emulynx
from emulynx.sampler import KeyedSampler


def test_version() -> None:
    """Package exposes a non-null version string."""
    assert isinstance(emulynx.__version__, str)
    assert len(emulynx.__version__) > 0


def test_template_placeholders_removed() -> None:
    """LINCC template placeholder modules and symbols are no longer exposed."""
    assert not hasattr(emulynx, "greetings")
    assert not hasattr(emulynx, "meaning")
    for mod_name in ("emulynx.example_module", "emulynx.example_benchmarks"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError(f"Template module {mod_name} should be removed.")


def test_top_level_exports() -> None:
    """Top-level package exports __version__ and KeyedSampler."""
    assert emulynx.KeyedSampler is KeyedSampler
    assert set(emulynx.__all__) == {"KeyedSampler", "__version__"}


def test_asv_benchmarks_smoke() -> None:
    """ASV benchmark module imports cleanly and executes its setup and timing methods."""
    bench_path = Path(__file__).resolve().parents[2] / "benchmarks" / "benchmarks.py"
    spec = importlib.util.spec_from_file_location("emulynx_benchmarks", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    suite = mod.SamplerBenchmarks()
    suite.setup()
    suite.time_keyed_normal()
    suite.time_noise_field_derivatives()
