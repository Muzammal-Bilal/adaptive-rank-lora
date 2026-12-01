"""Adaptive-Rank LoRA: spectral-entropy rank allocation for parameter-efficient fine-tuning."""

__version__ = "0.1.0"

from .compat import apply_all as _apply_compat

_apply_compat()

from .allocator import Allocation, allocate, uniform_allocation
from .probe import ProbeResult, effective_rank, run_probe
from .utils import TargetModule, discover_target_modules, set_seed

__all__ = [
    "Allocation",
    "ProbeResult",
    "TargetModule",
    "allocate",
    "discover_target_modules",
    "effective_rank",
    "run_probe",
    "set_seed",
    "uniform_allocation",
]
