"""Collect run records into tidy CSVs and run the paired significance tests.

Nothing here recomputes a metric. Every value is read from the JSON written by the
run that produced it, so the tables in the paper cannot drift from the experiments.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arlora.data import TASKS  # noqa: E402
from arlora.stats import compare  # noqa: E402

TASK_ORDER = ["cb", "rte", "mrpc", "stsb", "cola", "wic", "boolq"]


def load_runs(run_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        cfg = rec["config"]
        row = {
            "file": path.name,
            "task": cfg["task"],
            "method": cfg["method"],
            "seed": cfg["seed"],
            "r_ref": cfg.get("r_ref", 8),
            "r_min": cfg.get("r_min", 2),
            "lr": cfg.get("lr", float("nan")),
            "train_n": cfg.get("train_n"),
            "probe_signal": cfg.get("probe_signal", "") if cfg["method"] == "arlora" else "",
            "alpha_mode": cfg.get("alpha_mode", ""),
            "probe_batches": cfg.get("probe_batches", 0),
            "tag": cfg.get("tag", ""),
            "primary": rec["primary"],
            "metric_name": TASKS[cfg["task"]].metric,
            "adapter_params": rec.get("adapter_params", 0),
            "probe_seconds": rec.get("probe_seconds", 0.0),
            "train_seconds": rec.get("train_seconds", 0.0),
            "peak_memory_mb": rec.get("peak_memory_mb", 0.0),
            "steps": rec.get("steps", 0),
            "diverged": rec.get("diverged", False),
        }
        for k, v in (rec.get("test_metrics") or {}).items():
            row[f"test_{k}"] = v
        row["allocation"] = json.dumps(rec.get("allocation")) if rec.get("allocation") else ""
        row["eranks"] = json.dumps(rec.get("eranks")) if rec.get("eranks") else ""
        rows.append(row)
    if not rows:
        raise SystemExit(f"No run files found in {run_dir}.")
    return pd.DataFrame(rows)


def main_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per task and method for the headline grid."""
    core = df[(df.tag == "") & (df.train_n.isna()) & (~df.diverged)]
    g = core.groupby(["task", "method", "r_ref"])["primary"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["mean"] *= 100
    out["std"] *= 100
    out["task"] = pd.Categorical(out["task"], TASK_ORDER, ordered=True)
    return out.sort_values(["task", "method", "r_ref"])


def tuned_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Best fixed-rank LoRA per task, the 'hidden baseline' the 2026 audits require."""
    lora = df[(df.method == "lora") & (df.tag == "") & (df.train_n.isna()) & (~df.diverged)]
    per_rank = lora.groupby(["task", "r_ref"])["primary"].mean().reset_index()
    idx = per_rank.groupby("task")["primary"].idxmax()
    best = per_rank.loc[idx].rename(columns={"r_ref": "best_r", "primary": "best_mean"})
    best["best_mean"] *= 100
    return best.sort_values("task")


def significance(df: pd.DataFrame, reference_rank: int = 8) -> pd.DataFrame:
    """Paired comparisons of AR-LoRA against each baseline, matched on seed."""
    core = df[(df.tag == "") & (df.train_n.isna()) & (~df.diverged)]
    rows = []
    for task, (a_method, b_method) in product(
        sorted(core.task.unique()), [("arlora", "lora"), ("arlora", "adalora")]
    ):
        sub = core[core.task == task]
        a = sub[(sub.method == a_method) & (sub.r_ref == reference_rank)].set_index("seed")["primary"]
        b = sub[(sub.method == b_method) & (sub.r_ref == reference_rank)].set_index("seed")["primary"]
        shared = sorted(set(a.index) & set(b.index))
        if len(shared) < 3:
            continue
        test = compare(a.loc[shared].to_numpy() * 100, b.loc[shared].to_numpy() * 100)
        rows.append(
            {
                "task": task,
                "comparison": f"{a_method} vs {b_method}",
                "mean_a": test.mean_a,
                "mean_b": test.mean_b,
                "delta": test.delta,
                "ci_low": test.ci_low,
                "ci_high": test.ci_high,
                "p_value": test.p_value,
                "n_pairs": test.n_pairs,
                "wins": test.wins,
                "losses": test.losses,
                "significant": test.significant,
            }
        )
    return pd.DataFrame(rows)


def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    core = df[(df.tag == "") & (df.train_n.isna()) & (~df.diverged)]
    out = (
        core.groupby("method")
        .agg(
            train_seconds=("train_seconds", "mean"),
            probe_seconds=("probe_seconds", "mean"),
            peak_memory_mb=("peak_memory_mb", "mean"),
            adapter_params=("adapter_params", "mean"),
            runs=("primary", "count"),
        )
        .reset_index()
    )
    lora_time = out.loc[out.method == "lora", "train_seconds"]
    if len(lora_time):
        base = float(lora_time.iloc[0])
        out["total_seconds"] = out.train_seconds + out.probe_seconds
        out["overhead_pct"] = 100 * (out.total_seconds / base - 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/runs")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_runs(Path(args.run_dir))
    df.to_csv(out_dir / "all_runs.csv", index=False)

    n_div = int(df.diverged.sum())
    print(f"Loaded {len(df)} runs ({n_div} diverged) -> {out_dir / 'all_runs.csv'}")

    for name, table in [
        ("main_table", main_table(df)),
        ("tuned_baseline", tuned_baseline(df)),
        ("significance", significance(df)),
        ("cost", cost_table(df)),
    ]:
        if table is None or table.empty:
            print(f"  [skip] {name}: not enough runs yet")
            continue
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"\n=== {name} ===")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
