"""Run a named experiment grid, skipping any run that already has a result file.

Kaggle sessions are capped at 12 hours, so every grid is resumable: re-running the
same command picks up where the previous session stopped.

    python scripts/run_grid.py core --seeds 1 2 3 4 5
    python scripts/run_grid.py --list
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arlora.train import RunConfig, run  # noqa: E402


def free_gpu():
    """Release everything the previous run held before building the next model."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_isolated(cfg, args) -> tuple[bool, str]:
    """Run one config in a child process and report whether it produced a record.

    Freeing CUDA memory from inside the process is only best-effort. A raised
    exception keeps every frame of the failing call stack alive through its
    traceback, which pins the backbone, the optimizer and their gradients; one
    failure therefore leaves the card nearly full and every later config on the
    same worker dies of an out-of-memory error it did not cause. That is how a
    single bad run turned into three. Process exit hands the memory back to the
    driver unconditionally, so each config starts on an empty card.
    """
    cmd = [sys.executable, str(Path(__file__).resolve()), args.grid,
           "--only", result_path(cfg).stem,
           "--output-dir", args.output_dir,
           "--model", args.model,
           "--precision", args.precision,
           "--seeds", str(cfg.seed)]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    tail = (proc.stdout or "").strip().splitlines()
    if result_path(cfg).exists():
        return True, tail[-1].split("... ")[-1] if tail else "done"

    # Keep the child's whole traceback. Summarising it to one line is enough to see
    # that a run failed and never enough to see why, and the process it came from
    # is already gone by the time anyone reads the summary.
    log = Path(args.output_dir) / "_tracebacks" / f"{result_path(cfg).stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""),
                   encoding="utf-8")
    err = (proc.stderr or "").strip().splitlines()
    for line in reversed(err):
        if line and not line.startswith(" "):
            return False, line[:200]
    return False, f"child exited {proc.returncode} without writing a record"

CORE_TASKS = ["cb", "rte", "mrpc", "stsb", "cola", "wic", "boolq"]
# BoolQ is excluded from the sweep and ablations: at 8.5k examples and 256 tokens it
# costs more than the four small tasks combined.
SWEEP_TASKS = ["cb", "rte", "mrpc", "stsb", "cola", "wic"]
SMALL_TASKS = ["cb", "rte", "cola"]
# Ablations hold everything but one design choice fixed, so they need breadth of
# variants more than breadth of tasks. CoLA costs as much as CB and RTE together,
# and measured timings put the full plan over the 30 GPU-hour weekly quota, so the
# ablation grid runs on the two cheap tasks and the paper says so.
ABLATION_TASKS = ["cb", "rte"]
# The tasks where AdaLoRA at the shared learning rate falls furthest below the
# numbers its own paper reports, which is where an untuned baseline would do the
# most damage to a comparison.
ADALR_TASKS = ["cb", "rte", "wic", "boolq"]
ADALR_VALUES = [1e-4, 3e-4, 1e-3]
DEFAULT_SEEDS = [1, 2, 3, 4, 5]


def grid_core(seeds):
    for task, method, seed in product(CORE_TASKS, ["lora", "adalora", "arlora"], seeds):
        yield RunConfig(task=task, method=method, seed=seed)


def grid_sweep(seeds):
    """Tuned fixed-rank baseline: the 'hidden baseline' the 2026 audits demand."""
    for task, r, seed in product(SWEEP_TASKS, [2, 4, 16], seeds[:2]):
        yield RunConfig(task=task, method="lora", r_ref=r, alpha_ref=2 * r, seed=seed)


def grid_lr(seeds):
    for task, method, lr in product(["rte", "cola"], ["lora", "arlora"], [3e-4, 5e-4, 1e-3]):
        yield RunConfig(task=task, method=method, lr=lr, seed=seeds[0], tag=f"lr{lr:g}")


def grid_adalr(seeds):
    """Tuned AdaLoRA baseline.

    The fixed-rank baseline is swept over rank, so a comparison against AdaLoRA
    is only symmetric if AdaLoRA is swept over the axis that matters to it. Its
    own paper tunes the learning rate per task; this study shares one rate
    across every method, which is neutral between LoRA and AR-LoRA but need not
    be neutral towards an allocator that updates its own ranks. Sweeping it here
    makes the reported margin a margin over AdaLoRA at its best, not over
    AdaLoRA at someone else's learning rate.
    """
    for task, lr, seed in product(ADALR_TASKS, ADALR_VALUES, seeds[:2]):
        yield RunConfig(task=task, method="adalora", lr=lr, seed=seed, tag=f"adalr{lr:g}")


def grid_adalr_confirm(seeds):
    """Remaining seeds at whichever rate the sweep chose, read back from results."""
    import json as _json

    best = ROOT / "results" / "adalora_best_lr.json"
    if not best.exists():
        return
    for task, lr in _json.loads(best.read_text(encoding="utf-8")).items():
        for seed in seeds:
            # 5e-4 at any seed is already in the core grid, as is the sweep's own pair.
            if abs(float(lr) - 5e-4) < 1e-12:
                continue
            yield RunConfig(task=task, method="adalora", lr=float(lr), seed=seed,
                            tag=f"adalr{float(lr):g}")


def grid_budget(seeds):
    """Low-data robustness: the regime where AdaLoRA has been shown to collapse."""
    for task, method, n, seed in product(
        ["cola", "boolq", "wic"], ["lora", "adalora", "arlora"], [250, 500, 1000, 2000], seeds[:3]
    ):
        yield RunConfig(task=task, method=method, train_n=n, seed=seed)


def grid_ablate(seeds):
    for task, seed in product(ABLATION_TASKS, seeds[:2]):
        # Which signal? 'depth' is the free heuristic that reproduces the shape of the
        # measured allocation, so it bounds how much the probe itself is worth.
        for signal in ["sensitivity", "erank_x_sens", "nuclear", "depth", "uniform"]:
            yield RunConfig(task=task, method="arlora", probe_signal=signal, seed=seed, tag=signal)
        yield RunConfig(task=task, method="arlora", r_min=1, seed=seed, tag="rmin1")
        yield RunConfig(task=task, method="arlora", alpha_mode="fixed", seed=seed, tag="alphafixed")
        for nb in [8, 16, 32]:
            yield RunConfig(task=task, method="arlora", probe_batches=nb, seed=seed, tag=f"probe{nb}")
        # Does the randomly initialised head contaminate the probe?
        for hw in [0, 100]:
            yield RunConfig(task=task, method="arlora", probe_head_warmup=hw, seed=seed, tag=f"hw{hw}")


def grid_full(seeds):
    for task, seed in product(SMALL_TASKS, seeds[:3]):
        yield RunConfig(task=task, method="full", lr=2e-5, seed=seed)


GRIDS = {
    "core": grid_core,
    "sweep": grid_sweep,
    "lr": grid_lr,
    "adalr": grid_adalr,
    "adalr_confirm": grid_adalr_confirm,
    "budget": grid_budget,
    "ablate": grid_ablate,
    "full": grid_full,
}


def result_path(cfg: RunConfig) -> Path:
    stem = f"{cfg.task}_{cfg.method}_r{cfg.r_ref}_s{cfg.seed}"
    if cfg.train_n:
        stem += f"_n{cfg.train_n}"
    if cfg.tag:
        stem += f"_{cfg.tag}"
    return Path(cfg.output_dir) / f"{stem}.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="?", help=f"one of {sorted(GRIDS)}")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--tasks", nargs="+", default=None, help="restrict to these tasks")
    ap.add_argument("--output-dir", default="results/runs")
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--time-budget-min", type=float, default=None, help="stop before exceeding this")
    ap.add_argument("--only", help="run exactly this one config label, in this process")
    ap.add_argument("--in-process", action="store_true",
                    help="run every config here instead of isolating each in a child")
    args = ap.parse_args()

    if args.list or not args.grid:
        for name, fn in GRIDS.items():
            print(f"{name:8s} {len(list(fn(DEFAULT_SEEDS))):4d} runs")
        return 0

    configs = list(GRIDS[args.grid](args.seeds))
    for cfg in configs:
        cfg.output_dir = args.output_dir
        cfg.model_name = args.model
        cfg.precision = args.precision
    if args.tasks:
        configs = [c for c in configs if c.task in args.tasks]
    if args.only:
        configs = [c for c in configs if result_path(c).stem == args.only]
        if not configs:
            print(f"no config named {args.only} in grid {args.grid}")
            return 2

    pending = [c for c in configs if not result_path(c).exists()]
    print(f"[{args.grid}] {len(configs)} configs, {len(pending)} pending", flush=True)
    if args.dry_run:
        for c in pending:
            print("  ", result_path(c).name)
        return 0

    started = time.time()
    failures = []
    isolate = not args.in_process and not args.only
    for i, cfg in enumerate(pending, 1):
        elapsed_min = (time.time() - started) / 60
        if args.time_budget_min and elapsed_min > args.time_budget_min:
            print(f"Time budget reached after {i - 1} runs; rerun to continue.", flush=True)
            break
        label = result_path(cfg).stem
        print(f"[{i}/{len(pending)}] {label} ... ", end="", flush=True)
        t0 = time.time()
        if isolate:
            ok, detail = run_isolated(cfg, args)
            print(f"{detail} ({time.time() - t0:.0f}s)", flush=True)
            if not ok:
                failures.append((label, detail))
            continue
        try:
            res = run(cfg)
            flag = " DIVERGED" if res.diverged else ""
            print(f"{res.primary:.4f} ({time.time() - t0:.0f}s){flag}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad config must not kill the grid
            failures.append((label, repr(exc)))
            print(f"FAILED: {exc}", flush=True)
            traceback.print_exc()
        finally:
            free_gpu()

    if failures:
        out = Path(args.output_dir) / f"_failures_{args.grid}.json"
        out.write_text(json.dumps(dict(failures), indent=2), encoding="utf-8")
        print(f"\n{len(failures)} failures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
