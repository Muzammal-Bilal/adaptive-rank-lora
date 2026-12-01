"""Unit tests for the probe statistic and the allocator, runnable without a GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arlora.allocator import allocate, uniform_allocation  # noqa: E402
from arlora.probe import effective_rank  # noqa: E402
from arlora.utils import TargetModule  # noqa: E402


def _targets(n_layers: int = 2) -> list[TargetModule]:
    out = []
    for layer in range(n_layers):
        for kind, (din, dout) in {
            "Wq": (768, 768),
            "Wk": (768, 768),
            "Wv": (768, 768),
            "Wo": (768, 768),
            "Wf1": (768, 3072),
            "Wf2": (3072, 768),
        }.items():
            name = f"deberta.encoder.layer.{layer}.{kind}"
            out.append(TargetModule(name, name.split(".", 1)[1], layer, kind, din, dout))
    return out


class TestEffectiveRank:
    def test_rank_one_matrix_scores_one(self):
        s = torch.tensor([5.0, 0.0, 0.0, 0.0])
        assert effective_rank(s) == pytest.approx(1.0, abs=1e-6)

    def test_flat_spectrum_scores_full_rank(self):
        s = torch.ones(16)
        assert effective_rank(s) == pytest.approx(16.0, rel=1e-5)

    def test_is_scale_invariant(self):
        s = torch.tensor([4.0, 2.0, 1.0, 0.5])
        assert effective_rank(s) == pytest.approx(effective_rank(s * 1e6), rel=1e-6)

    def test_lies_between_one_and_full_rank(self):
        g = torch.randn(64, 32) @ torch.randn(32, 48)  # true rank 32
        er = effective_rank(torch.linalg.svdvals(g))
        assert 1.0 <= er <= 32.0 + 1e-6

    def test_decaying_spectrum_below_full_rank(self):
        s = torch.tensor([1.0, 0.1, 0.01, 0.001])
        assert 1.0 < effective_rank(s) < 2.5


class TestAllocator:
    def test_never_exceeds_the_lora_parameter_budget(self):
        t = _targets(4)
        scores = {m.name: float(abs(hash(m.name)) % 97 + 1) for m in t}
        alloc = allocate(t, scores, r_ref=8, r_min=2)
        assert alloc.used_params <= alloc.budget_params
        assert alloc.used_params == sum(alloc.ranks[m.name] * m.cost for m in t)

    def test_matches_lora_budget_within_five_percent(self):
        t = _targets(12)
        scores = {m.name: float(abs(hash(m.name)) % 97 + 1) for m in t}
        alloc = allocate(t, scores, r_ref=8, r_min=2)
        assert alloc.utilisation >= 0.95, f"only used {alloc.utilisation:.3f} of the budget"

    def test_respects_floor_and_cap(self):
        t = _targets(4)
        # One module dominates, so the allocator would starve the rest without a floor.
        scores = {m.name: (1000.0 if m.kind == "Wq" else 0.001) for m in t}
        alloc = allocate(t, scores, r_ref=8, r_min=2, r_max=16)
        assert min(alloc.ranks.values()) >= 2
        assert max(alloc.ranks.values()) <= 16

    def test_uniform_scores_reproduce_plain_lora(self):
        t = _targets(4)
        alloc = allocate(t, {m.name: 1.0 for m in t}, r_ref=8, r_min=2)
        reference = uniform_allocation(t, r_ref=8)
        assert alloc.ranks == reference.ranks
        assert alloc.used_params == reference.used_params

    def test_higher_score_never_gets_less_rank_at_equal_cost(self):
        t = _targets(4)
        scores = {m.name: float(m.layer + 1) for m in t}
        alloc = allocate(t, scores, r_ref=8, r_min=1, r_max=32)
        square = [m for m in t if m.kind == "Wq"]
        ranks = [alloc.ranks[m.name] for m in sorted(square, key=lambda m: m.layer)]
        assert ranks == sorted(ranks)

    def test_floor_above_reference_rank_is_rejected(self):
        t = _targets(2)
        with pytest.raises(ValueError):
            allocate(t, {m.name: 1.0 for m in t}, r_ref=4, r_min=8)

    def test_proportional_alpha_holds_scaling_constant(self):
        t = _targets(4)
        scores = {m.name: float(abs(hash(m.name)) % 50 + 1) for m in t}
        alloc = allocate(t, scores, r_ref=8, alpha_ref=16, alpha_mode="proportional")
        for name, r in alloc.ranks.items():
            assert alloc.alphas[name] / r == pytest.approx(16 / 8, rel=0.25)

    def test_rank_pattern_keys_are_regex_escaped(self):
        t = _targets(2)
        alloc = uniform_allocation(t, r_ref=8)
        pattern = alloc.rank_pattern(t)
        assert all("\\." in k for k in pattern)
        assert len(pattern) == len(t)

    def test_zero_scores_fall_back_to_uniform_shares(self):
        t = _targets(2)
        alloc = allocate(t, {m.name: 0.0 for m in t}, r_ref=8, r_min=2)
        assert alloc.used_params <= alloc.budget_params
        assert min(alloc.ranks.values()) >= 2
