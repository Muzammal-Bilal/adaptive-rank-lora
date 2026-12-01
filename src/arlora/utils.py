"""Seeding, device selection and target-module discovery."""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

# Suffixes of the linear projections we adapt, in the order they appear in a block.
DEBERTA_SUFFIXES = (
    "attention.self.query_proj",
    "attention.self.key_proj",
    "attention.self.value_proj",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
ROBERTA_SUFFIXES = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)

SHORT_NAMES = {
    "attention.self.query_proj": "Wq",
    "attention.self.key_proj": "Wk",
    "attention.self.value_proj": "Wv",
    "attention.self.query": "Wq",
    "attention.self.key": "Wk",
    "attention.self.value": "Wv",
    "attention.output.dense": "Wo",
    "intermediate.dense": "Wf1",
    "output.dense": "Wf2",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class TargetModule:
    """One adapted linear layer."""

    name: str  # full dotted name, e.g. deberta.encoder.layer.0.attention.self.query_proj
    peft_key: str  # name with the backbone prefix stripped, used for PEFT rank_pattern
    layer: int
    kind: str  # Wq / Wk / Wv / Wo / Wf1 / Wf2
    in_features: int
    out_features: int

    @property
    def cost(self) -> int:
        """Trainable parameters contributed per unit of rank (A plus B)."""
        return self.in_features + self.out_features


def _layer_index(name: str) -> int:
    m = re.search(r"\.layer\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def discover_target_modules(model: nn.Module) -> list[TargetModule]:
    """Enumerate the encoder linear layers we adapt.

    Suffix matching alone would also capture ``pooler.dense`` and the classifier,
    so entries are additionally required to sit inside an indexed encoder block.
    """
    suffixes = DEBERTA_SUFFIXES + ROBERTA_SUFFIXES
    found: list[TargetModule] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if ".layer." not in name:
            continue
        match = next((s for s in suffixes if name.endswith(s)), None)
        if match is None:
            continue
        found.append(
            TargetModule(
                name=name,
                peft_key=strip_backbone_prefix(name),
                layer=_layer_index(name),
                kind=SHORT_NAMES[match],
                in_features=module.in_features,
                out_features=module.out_features,
            )
        )
    if not found:
        raise RuntimeError("No adaptable encoder linear layers were found.")
    order = {k: i for i, k in enumerate(["Wq", "Wk", "Wv", "Wo", "Wf1", "Wf2"])}
    found.sort(key=lambda t: (t.layer, order[t.kind]))
    return found


def strip_backbone_prefix(name: str) -> str:
    """Drop the leading backbone attribute so PEFT's ``.*\\.<key>$`` regex can match."""
    return name.split(".", 1)[1] if "." in name else name


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_adapter_params(model: nn.Module) -> int:
    """Trainable parameters excluding the task head, which every method shares."""
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "classifier" in name or "pooler" in name or "score" in name:
            continue
        total += p.numel()
    return total
