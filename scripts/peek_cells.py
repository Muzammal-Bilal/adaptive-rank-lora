"""Print per-seed scores for chosen task/method cells, to expose collapsed runs.

A cell's mean and standard deviation hide the difference between a method that is
genuinely stable and one where every seed has fallen to the same degenerate
predictor, which are the two readings of a near-zero spread.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))

from results_facade import Results  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["cb", "boolq"])
    ap.add_argument("--methods", nargs="+", default=["lora", "adalora", "arlora"])
    args = ap.parse_args()

    R = Results(ROOT / "results")
    d = R.matched
    rows = R.collapse_table()
    print(f"{'task':7s}{'method':9s}{'collapsed':>10s}{'of':>5s}")
    for task, method, bad, n in rows:
        print(f"{task:7s}{method:9s}{bad:10d}{n:5d}")
    print(f"\n{int(d.collapsed.sum())} collapsed of {len(d)} budget-matched runs")
    for task in args.tasks:
        print(f"\n=== {task} ===")
        for method in args.methods:
            sub = d[(d.task == task) & (d.method == method)].sort_values("seed")
            if sub.empty:
                print(f"  {method:9s} no runs")
                continue
            vals = ", ".join(f"s{int(r.seed)}={r.primary * 100:.2f}" for r in sub.itertuples())
            print(f"  {method:9s} {vals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
