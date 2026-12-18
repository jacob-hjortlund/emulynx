import importlib

import emulynx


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
    """Top-level package exports __version__."""
    assert set(emulynx.__all__) == {"__version__"}
