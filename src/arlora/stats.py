"""Significance testing for paired, multi-seed method comparisons.

Reporting a mean difference across five seeds without a test is exactly the practice
the 2026 PEFT audits criticise, so every headline comparison in the paper is
accompanied by a paired bootstrap interval and a Wilcoxon signed-rank test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass
class PairedTest:
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_pairs: int
    wins: int
    losses: int
    ties: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def summary(self) -> str:
        star = "*" if self.significant else "n.s."
        return (
            f"delta={self.delta:+.2f} [{self.ci_low:+.2f}, {self.ci_high:+.2f}] "
            f"p={self.p_value:.3f} {star} ({self.wins}W/{self.losses}L/{self.ties}T)"
        )


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI for the paired mean difference ``a - b``."""
    rng = np.random.default_rng(seed)
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def compare(a: np.ndarray, b: np.ndarray, seed: int = 0) -> PairedTest:
    """Compare method ``a`` against method ``b`` over matched seeds."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Unpaired inputs: {a.shape} vs {b.shape}.")
    diffs = a - b
    lo, hi = paired_bootstrap(a, b, seed=seed)

    if np.allclose(diffs, 0):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(a, b, zero_method="zsplit").pvalue)
        except ValueError:
            p = 1.0

    return PairedTest(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=float(diffs.mean()),
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        n_pairs=len(a),
        wins=int((diffs > 0).sum()),
        losses=int((diffs < 0).sum()),
        ties=int((diffs == 0).sum()),
    )
