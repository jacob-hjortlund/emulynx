import ast
import importlib
import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import emulynx
from emulynx.batch import BatchContext, BatchWorkspace
from emulynx.sampler import KeyedSampler
from emulynx.vetting import (
    ConstantVettingModel,
    DetectionDraws,
    VettingModel,
    VettingStage,
    VettingStep,
)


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
    """Top-level package exports the survey-neutral public API surface."""
    expected = {
        "__version__",
        "ClassRound",
        "ComponentTable",
        "DEFAULT_CLASS_LABEL",
        "SimulationRounds",
        "emulate_products",
        "get_default_emulator",
        "register_default_emulator",
        "CompatibilityError",
        "EmulynxError",
        "FriendsOfFriendsScenes",
        "PipelineOrderError",
        "RegionBorderError",
        "WorkspaceAccessError",
        "PipelineEmulator",
        "KeyedSampler",
        "AssociationStage",
        "BaseVettingStage",
        "BatchContext",
        "BatchWorkspace",
        "CandidatesStage",
        "DetectionStage",
        "ForcedPhotometryStage",
        "ForcedSelectionStage",
        "MeasurementStage",
        "ObjectUpdateStage",
        "PSFStage",
        "SceneStage",
        "ScienceAndDifferenceStage",
        "Stage",
        "StaticLightStage",
        "TemplatesStage",
        "ColumnSpec",
        "ConstantVettingModel",
        "DetectionDraws",
        "DetectionRowRef",
        "GaussianCandidates",
        "GaussianDetection",
        "GaussianForced",
        "GaussianMeasurement",
        "GaussianPSFModel",
        "ObjectRowRef",
        "PSFGridSpec",
        "PSFModel",
        "ProductSpec",
        "ResolvedPayload",
        "SceneContext",
        "SceneHistory",
        "VettingModel",
        "VettingStage",
        "VettingStep",
        "VisitContext",
        "Workspace",
    }
    assert emulynx.BatchContext is BatchContext
    assert emulynx.BatchWorkspace is BatchWorkspace
    assert emulynx.KeyedSampler is KeyedSampler
    assert emulynx.ConstantVettingModel is ConstantVettingModel
    assert emulynx.DetectionDraws is DetectionDraws
    assert emulynx.VettingModel is VettingModel
    assert emulynx.VettingStage is VettingStage
    assert emulynx.VettingStep is VettingStep
    assert set(emulynx.__all__) == expected
    assert hasattr(emulynx, "images")
    for name in expected:
        assert hasattr(emulynx, name), f"Missing top-level export: {name}"


# pyarrow opportunistically imports cloudpickle (pyarrow/compat.pxi:37) whenever installed,
# including in dev and [images] CI environments via pandas -> pyarrow. AST isolation is
# enforced in test_images_optional_imports_isolated_and_deps_declared().
_OPTIONAL_PACKAGES = ("galsim", "pzflow", "torch", "astrophot", "caustics", "caskade")
_IMAGES_OPTIONAL_PACKAGES = ("astrophot", "torch", "caustics", "caskade", "cloudpickle")
_EXPECTED_IMAGES_DEPS = {
    "astrophot": ">=1.0.0",
    "torch": ">=2.0.0",
    "cloudpickle": ">=2.0.0",
    "caustics": ">=1.6.0",
}


def _imported_module_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module is not None:
        return [node.module]
    return []


def _iter_module_scope_nodes(stmts: list[ast.stmt]) -> list[ast.AST]:
    visited: list[ast.AST] = []
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        visited.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return visited


def test_no_optional_extras_imported() -> None:
    """Core emulynx import does not pull in optional flow or image dependencies."""
    code = (
        "import sys, emulynx; "
        f"bad = [p for p in {_OPTIONAL_PACKAGES!r} if p in sys.modules]; "
        "assert not bad, f'Unexpected optional imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_images_lazy_import_boundary() -> None:
    """Importing emulynx.images and its __all__ symbols never loads optional packages."""
    code = (
        "import sys\n"
        "sys.modules['cloudpickle'] = None\n"
        "import emulynx\n"
        "import emulynx.images as images\n"
        "lazy_mods = {\n"
        "    f'emulynx.images{mod}' if mod.startswith('.') else mod\n"
        "    for mod, _ in images._LAZY_EXPORTS.values()\n"
        "}\n"
        "assert lazy_mods, 'Expected non-empty images._LAZY_EXPORTS'\n"
        "loaded = sorted(m for m in lazy_mods if m in sys.modules)\n"
        "assert not loaded, f'Lazy submodules loaded on import: {loaded}'\n"
        "assert 'PixelForced' in images.__all__ and 'PixelForced' in dir(images)\n"
        "assert 'emulynx.images.pixel_forced' not in sys.modules\n"
        "surveys_before = {m for m in sys.modules if m.startswith('emulynx.surveys')}\n"
        "from emulynx.images import PixelForced\n"
        "assert 'emulynx.images.pixel_forced' in sys.modules and images.PixelForced is PixelForced\n"
        "assert {m for m in sys.modules if m.startswith('emulynx.surveys')} == surveys_before\n"
        "PixelForced()\n"
        "assert 'Cutouts' in images.__all__ and 'Cutouts' in dir(images)\n"
        "assert 'emulynx.images.cutouts' not in sys.modules\n"
        "from emulynx.images import Cutouts\n"
        "assert 'emulynx.images.cutouts' in sys.modules and images.Cutouts is Cutouts\n"
        "assert {m for m in sys.modules if m.startswith('emulynx.surveys')} == surveys_before\n"
        "Cutouts(min_cutout_size=30, max_cutout_size=30)\n"
        "for sym in ('StampCutout', 'StampCCDData', 'load_stamps'):\n"
        "    assert sym in images.__all__ and sym in dir(images)\n"
        "assert 'emulynx.images.stamps' not in sys.modules\n"
        "from emulynx.images import StampCCDData, StampCutout, load_stamps\n"
        "assert 'emulynx.images.stamps' in sys.modules\n"
        "assert images.StampCutout is StampCutout and images.StampCCDData is StampCCDData\n"
        "assert images.load_stamps is load_stamps and 'astropy.nddata' not in sys.modules\n"
        "assert {m for m in sys.modules if m.startswith('emulynx.surveys')} == surveys_before\n"
        "import emulynx.surveys.lsst as lsst\n"
        "assert 'emulynx.surveys.lsst.templates' not in sys.modules\n"
        "assert 'emulynx.surveys.lsst.pixel_detection' not in sys.modules\n"
        "assert 'emulynx.surveys.lsst.science_and_difference' not in sys.modules\n"
        "assert 'emulynx.images.science_and_difference' not in sys.modules\n"
        "assert isinstance(emulynx.get_default_emulator('lsst'), lsst.LSSTAlertEmulator)\n"
        "assert 'PixelDetection' in lsst.__all__ and 'PixelDetection' in dir(lsst)\n"
        "assert 'PixelMeasurement' in lsst.__all__ and 'PixelMeasurement' in dir(lsst)\n"
        "assert 'Templates' in lsst.__all__ and 'Templates' in dir(lsst)\n"
        "assert 'ScienceAndDifference' in lsst.__all__ and 'ScienceAndDifference' in dir(lsst)\n"
        "try:\n"
        "    getattr(lsst, '_nonexistent_lsst_attr')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown lsst attribute')\n"
        "assert 'emulynx.surveys.lsst.templates' not in sys.modules\n"
        "assert 'emulynx.surveys.lsst.pixel_detection' not in sys.modules\n"
        "assert 'emulynx.surveys.lsst.pixel_measurement' not in sys.modules\n"
        "assert 'emulynx.surveys.lsst.science_and_difference' not in sys.modules\n"
        "assert 'emulynx.images.science_and_difference' not in sys.modules\n"
        "from emulynx.surveys.lsst import PixelDetection\n"
        "assert 'emulynx.surveys.lsst.pixel_detection' in sys.modules\n"
        "assert lsst.PixelDetection is PixelDetection\n"
        "PixelDetection()\n"
        "from emulynx.surveys.lsst import PixelMeasurement\n"
        "assert 'emulynx.surveys.lsst.pixel_measurement' in sys.modules\n"
        "assert lsst.PixelMeasurement is PixelMeasurement\n"
        "PixelMeasurement()\n"
        "from emulynx.surveys.lsst import Templates\n"
        "assert 'emulynx.surveys.lsst.templates' in sys.modules and lsst.Templates is Templates\n"
        "assert 'emulynx.surveys.lsst.science_and_difference' not in sys.modules\n"
        "assert 'emulynx.images.science_and_difference' not in sys.modules\n"
        "from emulynx.surveys.lsst import ScienceAndDifference\n"
        "assert 'emulynx.surveys.lsst.science_and_difference' in sys.modules\n"
        "assert 'emulynx.images.science_and_difference' in sys.modules\n"
        "assert lsst.ScienceAndDifference is ScienceAndDifference\n"
        "ScienceAndDifference()\n"
        f"bad = [p for p in {_OPTIONAL_PACKAGES!r} if p in sys.modules]\n"
        "assert not bad, f'Unexpected optional imports after lsst.ScienceAndDifference: {bad}'\n"
        "assert sys.modules['cloudpickle'] is None\n"
        "assert set(images.__all__).issubset(dir(images))\n"
        "for name in images.__all__:\n"
        "    getattr(images, name)\n"
        "try:\n"
        "    getattr(images, '_nonexistent_emulynx_attr')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown emulynx.images attribute')\n"
        f"bad = [p for p in {_OPTIONAL_PACKAGES!r} if p in sys.modules]\n"
        "assert not bad, f'Unexpected optional imports: {bad}'\n"
        "assert sys.modules['cloudpickle'] is None\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_lsst_lazy_import_boundary() -> None:
    """Importing emulynx.surveys.lsst never eagerly loads images.*, pixel_measurement, or image_preset."""
    code = (
        "import sys\n"
        "import emulynx.surveys.lsst as lsst\n"
        "img_mods = sorted(m for m in sys.modules if m.startswith('emulynx.images.'))\n"
        "assert not img_mods, f'emulynx.surveys.lsst loaded emulynx.images.* on import: {img_mods}'\n"
        "assert 'emulynx.surveys.lsst.pixel_measurement' not in sys.modules\n"
        "assert 'emulynx.surveys.lsst.image_preset' not in sys.modules\n"
        "assert 'PixelMeasurement' in lsst.__all__ and 'PixelMeasurement' in dir(lsst)\n"
        "assert 'LSSTImageAlertEmulator' in lsst.__all__ and 'LSSTImageAlertEmulator' in dir(lsst)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_lsst_image_preset_lazy_import_without_images_extra() -> None:
    """Accessing lsst.LSSTImageAlertEmulator works with all optional [images] packages blocked."""
    code = "\n".join(
        [
            f"import sys; _BLOCKED = set({_IMAGES_OPTIONAL_PACKAGES!r})",
            "class _Block:",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname.split('.')[0] in _BLOCKED:",
            "            raise ModuleNotFoundError(fullname, name=fullname)",
            "sys.meta_path.insert(0, _Block())",
            "import emulynx.surveys.lsst as lsst",
            "assert 'LSSTImageAlertEmulator' in lsst.__all__ and 'LSSTImageAlertEmulator' in dir(lsst)",
            "assert 'emulynx.surveys.lsst.image_preset' not in sys.modules",
            "assert not [m for m in sys.modules if m.startswith('emulynx.images.')]",
            "from emulynx.surveys.lsst import LSSTImageAlertEmulator",
            "assert 'emulynx.surveys.lsst.image_preset' in sys.modules",
            "assert lsst.LSSTImageAlertEmulator is LSSTImageAlertEmulator",
            "assert not any(pkg in sys.modules for pkg in _BLOCKED)",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_images_optional_imports_isolated_and_deps_declared() -> None:
    """Isolate optional image deps to _optional.py function bodies and verify dependency pins."""
    repo_root = Path(__file__).resolve().parents[2]
    src_root = repo_root / "src" / "emulynx"
    optional_py = (src_root / "images" / "_optional.py").resolve()
    for py_path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        if py_path.resolve() == optional_py:
            nodes = _iter_module_scope_nodes(tree.body)
            scope = "Module-scope"
        else:
            nodes = list(ast.walk(tree))
            scope = "Direct"
        for node in nodes:
            for mod_name in _imported_module_names(node):
                root = mod_name.partition(".")[0]
                assert root not in _IMAGES_OPTIONAL_PACKAGES, f"{scope} {root} import forbidden in {py_path}"

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    dep_names = {d.split(">=")[0].split(">")[0].split("<")[0].split("=")[0].strip() for d in deps}
    assert {"astropy", "cdshealpix", "hats"}.issubset(dep_names)

    images_deps = pyproject["project"]["optional-dependencies"]["images"]
    parsed_images_deps = {}
    for entry in images_deps:
        compact = entry.replace(" ", "")
        name, sep, spec = compact.partition(">=")
        assert sep == ">=", f"Expected >= minimum version pin in [images] extra: {entry!r}"
        parsed_images_deps[name] = f">={spec}"
    for pkg, min_spec in _EXPECTED_IMAGES_DEPS.items():
        assert parsed_images_deps.get(pkg) == min_spec, (
            f"Expected {pkg}{min_spec} in [project.optional-dependencies].images, got {images_deps!r}"
        )


@pytest.mark.parametrize("pkg_name", _IMAGES_OPTIONAL_PACKAGES)
def test_optional_import_error_messages(monkeypatch: pytest.MonkeyPatch, pkg_name: str) -> None:
    """Each lazy loader wraps missing top-level imports without masking transitive errors."""
    from emulynx.images import _optional

    monkeypatch.setitem(sys.modules, pkg_name, None)
    with pytest.raises(ImportError, match=r"pip install 'emulynx\[images\]'") as exc_info:
        getattr(_optional, f"import_{pkg_name}")()
    assert pkg_name in str(exc_info.value)


def test_optional_import_preserves_transitive_module_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not rewrite ModuleNotFoundError raised by a missing transitive dependency."""
    from emulynx.images import _optional

    def fake_import_module(name: str) -> object:
        raise ModuleNotFoundError("No module named '_missing_transitive'", name="_missing_transitive")

    monkeypatch.setattr(importlib, "import_module", fake_import_module)
    with pytest.raises(ModuleNotFoundError, match="_missing_transitive") as exc_info:
        _optional.import_torch()
    assert exc_info.value.name == "_missing_transitive"
    assert "emulynx[images]" not in str(exc_info.value)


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
