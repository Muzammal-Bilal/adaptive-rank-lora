"""Print the measured cost comparison exactly as the manuscript reports it."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))

from results_facade import Results  # noqa: E402


def main() -> int:
    R = Results(ROOT / "results")
    print(f"core rows {len(R.core)}  matched rows {len(R.matched)}")
    print(f"ranks in core    {sorted(R.core.r_ref.unique())}")
    print(f"ranks in matched {sorted(R.matched.r_ref.unique())}\n")

    head = f"{'method':9s}{'train s':>9s}{'probe s':>9s}{'params':>12s}{'train/LoRA':>12s}{'total/LoRA':>12s}{'par/LoRA':>10s}"
    print(head)
    for m in ("lora", "adalora", "arlora"):
        c = R.cost(m)
        if not c:
            print(f"{m:9s}  no runs")
            continue
        print(f"{m:9s}{c['train_s']:9.1f}{c['probe_s']:9.1f}{c['params']:12,.0f}"
              f"{R.training_only_overhead(m):12.2f}{R.relative_overhead(m):12.2f}"
              f"{R.adapter_param_ratio(m):10.2f}")

    print(f"\nprobe is {R.probe_share() * 100:.0f}% of AR-LoRA training time")
    print(f"ranks swept for the baseline: {R.ranks_swept()}")
    print(f"{R.n_runs()} runs, {R.total_gpu_hours():.2f} GPU-hours")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
