import ast
import importlib
import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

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
    for name in expected:
        assert hasattr(emulynx, name), f"Missing top-level export: {name}"


def test_no_optional_extras_imported() -> None:
    """Core emulynx import does not pull in optional flow or image dependencies."""
    code = (
        "import sys, emulynx; "
        "bad = [p for p in ('galsim', 'pzflow', 'torch', 'astrophot', 'caustics') if p in sys.modules]; "
        "assert not bad, f'Unexpected optional imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_no_direct_cloudpickle_imports_and_core_deps_declared() -> None:
    """Core source modules never import cloudpickle directly, and direct HEALPix deps are declared."""
    repo_root = Path(__file__).resolve().parents[2]
    src_root = repo_root / "src" / "emulynx"
    for py_path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "cloudpickle" and not alias.name.startswith("cloudpickle."), (
                        f"Direct cloudpickle import forbidden in {py_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "cloudpickle" and not node.module.startswith("cloudpickle."), (
                    f"Direct cloudpickle import forbidden in {py_path}"
                )

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    dep_names = {d.split(">=")[0].split(">")[0].split("<")[0].split("=")[0].strip() for d in deps}
    assert {"astropy", "cdshealpix", "hats"}.issubset(dep_names)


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
