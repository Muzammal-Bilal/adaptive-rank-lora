"""Model construction for every method under comparison."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from peft import AdaLoraConfig, LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .allocator import Allocation, allocate, uniform_allocation
from .probe import ProbeResult
from .utils import TargetModule, count_adapter_params, discover_target_modules

METHODS = ("full", "lora", "adalora", "arlora")


@dataclass
class BuiltModel:
    model: nn.Module
    adapter_params: int
    allocation: Allocation | None = None
    probe: ProbeResult | None = None
    info: dict = field(default_factory=dict)


def load_backbone(model_name: str, num_labels: int, is_regression: bool):
    cfg = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
    if is_regression:
        cfg.problem_type = "regression"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=cfg)
    return model


def load_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)


def _lora_from_allocation(
    targets: list[TargetModule], alloc: Allocation, dropout: float, r_ref: int, alpha_ref: int
) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r_ref,
        lora_alpha=alpha_ref,
        lora_dropout=dropout,
        target_modules=[t.name for t in targets],
        rank_pattern=alloc.rank_pattern(targets),
        alpha_pattern=alloc.alpha_pattern(targets),
        modules_to_save=["classifier", "pooler"],
        bias="none",
    )


def build_model(
    method: str,
    model_name: str,
    num_labels: int,
    is_regression: bool,
    *,
    r_ref: int = 8,
    alpha_ref: int = 16,
    dropout: float = 0.0,
    r_min: int = 2,
    r_max: int | None = None,
    alpha_mode: str = "proportional",
    probe_result: ProbeResult | None = None,
    targets: list[TargetModule] | None = None,
    base_model: nn.Module | None = None,
    total_steps: int | None = None,
    adalora_init_ratio: float = 1.5,
) -> BuiltModel:
    model = base_model if base_model is not None else load_backbone(model_name, num_labels, is_regression)
    targets = targets if targets is not None else discover_target_modules(model)

    if method == "full":
        return BuiltModel(model=model, adapter_params=sum(p.numel() for p in model.parameters()))

    if method == "lora":
        alloc = uniform_allocation(targets, r_ref=r_ref, alpha_ref=alpha_ref)
        peft_model = get_peft_model(model, _lora_from_allocation(targets, alloc, dropout, r_ref, alpha_ref))
        _assert_ranks(peft_model, alloc)
        return BuiltModel(peft_model, count_adapter_params(peft_model), allocation=alloc)

    if method == "arlora":
        if probe_result is None:
            raise ValueError("arlora requires a completed probe; run run_probe first.")
        alloc = allocate(
            targets,
            probe_result.scores,
            r_ref=r_ref,
            r_min=r_min,
            r_max=r_max,
            alpha_ref=alpha_ref,
            alpha_mode=alpha_mode,
        )
        peft_model = get_peft_model(model, _lora_from_allocation(targets, alloc, dropout, r_ref, alpha_ref))
        _assert_ranks(peft_model, alloc)
        return BuiltModel(
            peft_model,
            count_adapter_params(peft_model),
            allocation=alloc,
            probe=probe_result,
            info={"budget_utilisation": alloc.utilisation},
        )

    if method == "adalora":
        if total_steps is None:
            raise ValueError("adalora requires total_steps for its budget schedule.")
        init_r = max(r_ref + 1, int(round(r_ref * adalora_init_ratio)))
        tinit = max(1, int(0.1 * total_steps))
        tfinal = max(1, int(0.3 * total_steps))
        cfg = AdaLoraConfig(
            task_type=TaskType.SEQ_CLS,
            init_r=init_r,
            target_r=r_ref,
            tinit=tinit,
            tfinal=tfinal,
            deltaT=10,
            beta1=0.85,
            beta2=0.85,
            lora_alpha=alpha_ref,
            lora_dropout=dropout,
            target_modules=[t.name for t in targets],
            modules_to_save=["classifier", "pooler"],
            total_step=total_steps,
        )
        peft_model = get_peft_model(model, cfg)
        return BuiltModel(
            peft_model,
            count_adapter_params(peft_model),
            info={"init_r": init_r, "target_r": r_ref, "tinit": tinit, "tfinal": tfinal},
        )

    raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}.")


def _assert_ranks(peft_model: nn.Module, alloc: Allocation) -> None:
    """Verify PEFT realised the requested per-module ranks.

    ``rank_pattern`` keys are regex-matched inside PEFT, so a silent mismatch would
    quietly fall back to the uniform rank and invalidate the whole experiment.
    """
    realised: dict[str, int] = {}
    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module.lora_A, "keys"):
            for adapter in module.lora_A:
                realised[name] = module.lora_A[adapter].out_features
            continue

    requested = {}
    for full_name, r in alloc.ranks.items():
        requested[full_name.split(".")[-1] + "|" + full_name] = r

    if len(realised) != len(alloc.ranks):
        raise RuntimeError(
            f"PEFT created {len(realised)} adapters but {len(alloc.ranks)} were requested."
        )

    for module_name, r in realised.items():
        key = next((k for k in alloc.ranks if module_name.endswith(k)), None)
        if key is None:
            raise RuntimeError(f"Adapter {module_name} does not correspond to a requested target.")
        if r != alloc.ranks[key]:
            raise RuntimeError(
                f"Rank mismatch on {key}: requested {alloc.ranks[key]}, PEFT created {r}. "
                "The rank_pattern regex did not match."
            )


def set_precision(model: nn.Module, device: torch.device) -> nn.Module:
    return model.to(device)
