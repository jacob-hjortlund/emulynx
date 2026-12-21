"""Survey-neutral alert and catalog emulation framework stacked on ``lightcurvelynx``."""

from ._version import __version__
from .batch import BatchContext, BatchWorkspace
from .components import DEFAULT_CLASS_LABEL, ClassRound, ComponentTable, SimulationRounds
from .emulate import emulate_products, get_default_emulator, register_default_emulator
from .exceptions import (
    CompatibilityError,
    EmulynxError,
    PipelineOrderError,
    RegionBorderError,
    WorkspaceAccessError,
)
from .pipeline_emulator import PipelineEmulator
from .sampler import KeyedSampler
from .scenes import FriendsOfFriendsScenes
from .stages import (
    AssociationStage,
    BaseVettingStage,
    CandidatesStage,
    DetectionStage,
    ForcedPhotometryStage,
    ForcedSelectionStage,
    MeasurementStage,
    ObjectUpdateStage,
    PSFStage,
    SceneStage,
    ScienceAndDifferenceStage,
    Stage,
    StaticLightStage,
    TemplatesStage,
)
from .tabular import GaussianCandidates, GaussianDetection, GaussianForced, GaussianMeasurement
from .vetting import (
    ConstantVettingModel,
    DetectionDraws,
    VettingModel,
    VettingStage,
    VettingStep,
)
from .workspace import (
    ColumnSpec,
    DetectionRowRef,
    GaussianPSFModel,
    ObjectRowRef,
    ProductSpec,
    PSFGridSpec,
    PSFModel,
    ResolvedPayload,
    SceneContext,
    SceneHistory,
    VisitContext,
    Workspace,
)

__all__ = [
    "DEFAULT_CLASS_LABEL",
    "AssociationStage",
    "BaseVettingStage",
    "BatchContext",
    "BatchWorkspace",
    "CandidatesStage",
    "ClassRound",
    "ColumnSpec",
    "CompatibilityError",
    "ComponentTable",
    "ConstantVettingModel",
    "DetectionDraws",
    "DetectionRowRef",
    "DetectionStage",
    "EmulynxError",
    "ForcedPhotometryStage",
    "ForcedSelectionStage",
    "FriendsOfFriendsScenes",
    "GaussianCandidates",
    "GaussianDetection",
    "GaussianForced",
    "GaussianMeasurement",
    "GaussianPSFModel",
    "KeyedSampler",
    "MeasurementStage",
    "ObjectRowRef",
    "ObjectUpdateStage",
    "PSFGridSpec",
    "PSFModel",
    "PSFStage",
    "PipelineEmulator",
    "PipelineOrderError",
    "ProductSpec",
    "RegionBorderError",
    "ResolvedPayload",
    "SceneContext",
    "SceneHistory",
    "SceneStage",
    "ScienceAndDifferenceStage",
    "SimulationRounds",
    "Stage",
    "StaticLightStage",
    "TemplatesStage",
    "VettingModel",
    "VettingStage",
    "VettingStep",
    "VisitContext",
    "Workspace",
    "WorkspaceAccessError",
    "__version__",
    "emulate_products",
    "get_default_emulator",
    "register_default_emulator",
]

from . import images as images  # noqa: E402, F401
from . import surveys as surveys  # noqa: E402, F401
