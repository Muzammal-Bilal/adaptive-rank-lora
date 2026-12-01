"""Stage 2: budget-constrained rank allocation with a stability floor.

Allocation is performed over a *parameter* budget rather than a total-rank budget.
A 768x3072 projection costs 3840 parameters per unit of rank while a 768x768
projection costs 1536, so equalising total rank would not equalise trainable
parameters and the comparison against fixed-rank LoRA would be unfair.

The per-module floor ``r_min`` is the structural difference from AdaLoRA: no module
can ever be reduced to zero rank, which is the degenerate state that AdaLoRA has been
shown to reach in low-data regimes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .utils import TargetModule


@dataclass
class Allocation:
    ranks: dict[str, int]  # module name -> rank
    alphas: dict[str, int]
    budget_params: int
    used_params: int
    r_ref: int

    @property
    def utilisation(self) -> float:
        return self.used_params / self.budget_params

    def rank_pattern(self, targets: list[TargetModule]) -> dict[str, int]:
        """PEFT matches rank_pattern keys as ``.*\\.<key>$``, so keys are escaped."""
        return {re.escape(t.peft_key): self.ranks[t.name] for t in targets}

    def alpha_pattern(self, targets: list[TargetModule]) -> dict[str, int]:
        return {re.escape(t.peft_key): self.alphas[t.name] for t in targets}


def allocate(
    targets: list[TargetModule],
    scores: dict[str, float],
    r_ref: int = 8,
    r_min: int = 2,
    r_max: int | None = None,
    alpha_ref: int = 16,
    alpha_mode: str = "proportional",
) -> Allocation:
    """Set each module's rank proportional to its score, scaled to fit the budget.

    The ideal rank is ``r_i = k * s_i`` where ``k`` is chosen so that
    ``sum(cost_i * r_i)`` equals the fixed-rank LoRA parameter count. A uniform score
    therefore reproduces plain LoRA exactly, which is what makes the ``uniform`` probe
    signal a valid control in the ablation.

    Greedy water-filling: every module starts at ``r_min`` and the next unit of rank
    always goes to whichever module currently sits furthest below its ideal rank.
    """
    if r_max is None:
        r_max = 4 * r_ref
    if r_min > r_ref:
        raise ValueError(f"r_min={r_min} exceeds r_ref={r_ref}; the floor would break the budget.")

    costs = {t.name: t.cost for t in targets}
    budget = sum(costs.values()) * r_ref

    raw = {t.name: max(scores[t.name], 0.0) for t in targets}
    weighted = sum(costs[n] * s for n, s in raw.items())
    if weighted <= 0:
        raw = {t.name: 1.0 for t in targets}
        weighted = sum(costs.values())
    scale = budget / weighted

    ranks = {t.name: r_min for t in targets}
    used = sum(costs[t.name] * r_min for t in targets)
    if used > budget:
        raise ValueError(f"Floor r_min={r_min} needs {used} params but the budget is {budget}.")

    ideal = {t.name: scale * raw[t.name] for t in targets}

    while True:
        best, best_deficit = None, 0.0
        for t in targets:
            if ranks[t.name] >= r_max:
                continue
            if used + costs[t.name] > budget:
                continue
            deficit = ideal[t.name] - ranks[t.name]
            if best is None or deficit > best_deficit:
                best, best_deficit = t.name, deficit
        if best is None or best_deficit <= 0:
            break
        ranks[best] += 1
        used += costs[best]

    if alpha_mode == "proportional":
        # Hold the effective scaling alpha/r constant so that measured differences come
        # from the allocation itself and not from a per-module change in update scale.
        alphas = {n: max(1, round(r * alpha_ref / r_ref)) for n, r in ranks.items()}
    elif alpha_mode == "fixed":
        alphas = {n: alpha_ref for n in ranks}
    else:
        raise ValueError(f"Unknown alpha_mode {alpha_mode!r}.")

    return Allocation(ranks, alphas, budget, used, r_ref)


def uniform_allocation(
    targets: list[TargetModule], r_ref: int = 8, alpha_ref: int = 16
) -> Allocation:
    """The fixed-rank LoRA reference whose parameter count defines the budget."""
    ranks = {t.name: r_ref for t in targets}
    budget = sum(t.cost for t in targets) * r_ref
    return Allocation(ranks, {t.name: alpha_ref for t in targets}, budget, budget, r_ref)
