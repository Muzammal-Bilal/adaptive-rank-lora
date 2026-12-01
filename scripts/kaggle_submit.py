"""Push experiment grids to Kaggle as batch GPU kernels, poll them, fetch results.

Kaggle caps a session at 12 hours and the free tier allows 30 GPU-hours a week, so
the work is split into kernels that each stay well inside one session. Every kernel
clones this repository, runs one slice of one grid and writes its run JSONs to
/kaggle/working/results/runs, which is downloaded back into the local results tree.

    python scripts/kaggle_submit.py plan
    python scripts/kaggle_submit.py push --job core_a
    python scripts/kaggle_submit.py status
    python scripts/kaggle_submit.py fetch --job core_a
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/Muzammal-Bilal/adaptive-rank-lora.git"


@dataclass(frozen=True)
class Job:
    name: str
    grid: str
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    budget_min: int
    note: str = ""


# Ordered by scientific priority: if quota runs out, the tail is what gets dropped.
JOBS: tuple[Job, ...] = (
    Job("core_small", "core", ("cb", "rte", "mrpc"), (1, 2, 3, 4, 5), 240,
        "main grid, cheap tasks"),
    Job("core_mid", "core", ("stsb", "cola", "wic"), (1, 2, 3, 4, 5), 400,
        "main grid, medium tasks"),
    Job("core_boolq", "core", ("boolq",), (1, 2, 3, 4, 5), 360,
        "main grid, the expensive task"),
    Job("budget", "budget", (), (1, 2, 3), 240,
        "low-data robustness; the AdaLoRA collapse regime"),
    Job("sweep", "sweep", (), (1, 2), 280,
        "tuned fixed-rank LoRA baseline"),
    Job("ablate", "ablate", (), (1, 2), 300,
        "probe signal, rank floor, alpha mode, probe length"),
    Job("full", "full", (), (1, 2, 3), 120,
        "full fine-tuning reference (optional)"),
)
BY_NAME = {j.name: j for j in JOBS}


def notebook_source(job: Job) -> str:
    task_arg = f" --tasks {' '.join(job.tasks)}" if job.tasks else ""
    seed_arg = f" --seeds {' '.join(str(s) for s in job.seeds)}"
    extra = (task_arg + seed_arg).strip()
    return "\n".join(
        [
            "import glob, os, pathlib, shutil, socket, subprocess, sys",
            "",
            "# Keep the model cache out of /kaggle/working, which is uploaded as output.",
            "os.environ['HF_HOME'] = '/tmp/hf'",
            "os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'",
            "",
            "print('python', sys.version.split()[0], flush=True)",
            "import torch",
            "gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'",
            "print('torch', torch.__version__, '| GPU:', gpu, flush=True)",
            "",
            "try:",
            "    socket.gethostbyname('pypi.org')",
            "except OSError as exc:",
            "    raise SystemExit(",
            "        'This kernel has no internet (DNS failed: %s).\\n'",
            "        'Enable Internet in the notebook sidebar; Kaggle requires a '",
            "        'phone-verified account for it.' % exc",
            "    )",
            "",
            "# transformers 5.x misparses DeBERTa-v3's spm.model, and datasets>=4 needs a",
            "# huggingface-hub that transformers 4.x caps out, so the stack is pinned.",
            "pins = ['transformers==4.57.6', 'peft==0.19.1', 'datasets==3.6.0',",
            "        'huggingface-hub==0.36.2', 'sentencepiece==0.2.3', 'tiktoken', 'protobuf']",
            "proc = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + pins)",
            "if proc.returncode != 0:",
            "    raise SystemExit('pip install failed with code %d' % proc.returncode)",
            "",
            "if pathlib.Path('repo').exists():",
            "    shutil.rmtree('repo')",
            f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', 'repo'], check=True)",
            "os.chdir('repo')",
            "",
            "out = '/kaggle/working/results/runs'",
            "os.makedirs(out, exist_ok=True)",
            "",
            f"cmd = [sys.executable, 'scripts/run_grid.py', '{job.grid}',",
            "       '--output-dir', out,",
            f"       '--time-budget-min', '{job.budget_min}']",
            f"cmd += {extra.split()!r}",
            "print(' '.join(cmd), flush=True)",
            "subprocess.run(cmd, check=False)",
            "",
            "files = glob.glob(out + '/*.json')",
            "print('\\n%d result files written' % len(files))",
        ]
    )


def build_notebook(job: Job) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# AR-LoRA: `{job.name}`\n",
                    f"\nGrid `{job.grid}` - {job.note}.\n",
                    f"\nTime budget {job.budget_min} min. Resumable: rerun to continue.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": notebook_source(job).splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def slug_for(job: Job) -> str:
    """Kaggle derives the kernel slug from the title, so both are built from one rule."""
    return "ar-lora-" + job.name.replace("_", "-")


def kernel_metadata(job: Job, username: str) -> dict:
    return {
        "id": f"{username}/{slug_for(job)}",
        "title": f"AR-LoRA {job.name.replace('_', ' ')}",
        "code_file": f"arlora_{job.name}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def kaggle_cli() -> list[str]:
    exe = shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle"]


def run_kaggle(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(kaggle_cli() + args, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def get_username() -> str:
    """Resolve the account name, which prefixes every kernel slug.

    Token auth writes ~/.kaggle/kaggle.json; the OAuth flow (``kaggle auth login``)
    does not, so fall back to asking the authenticated client.
    """
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        try:
            return json.loads(cfg.read_text())["username"]
        except (ValueError, KeyError):
            pass
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        name = api.get_config_value("username")
        if name:
            return name
    except Exception:  # noqa: BLE001 - fall through to the instruction below
        pass
    raise SystemExit(
        "Not signed in to Kaggle. Run 'kaggle auth login', or create a token at "
        "https://www.kaggle.com/settings/api and save it to ~/.kaggle/kaggle.json"
    )


def cmd_plan(_args) -> int:
    total = sum(j.budget_min for j in JOBS)
    print(f"{'job':12s} {'grid':8s} {'budget':>7s}  note")
    for j in JOBS:
        print(f"{j.name:12s} {j.grid:8s} {j.budget_min:5d}m  {j.note}")
    print(f"\nworst case {total} min = {total / 60:.1f} GPU-hours (quota is 30/week)")
    print("Jobs are listed in priority order; drop from the bottom if quota runs short.")
    return 0


def cmd_push(args) -> int:
    username = get_username()
    jobs = [BY_NAME[args.job]] if args.job else list(JOBS)
    staging = ROOT / "notebooks" / "_staging"
    for job in jobs:
        d = staging / job.name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"arlora_{job.name}.ipynb").write_text(
            json.dumps(build_notebook(job), indent=1), encoding="utf-8"
        )
        (d / "kernel-metadata.json").write_text(
            json.dumps(kernel_metadata(job, username), indent=2), encoding="utf-8"
        )
        proc = run_kaggle(["kernels", "push", "-p", str(d)], check=False)
        print(f"[{job.name}] {proc.stdout.strip() or proc.stderr.strip()}")
    return 0


def cmd_status(args) -> int:
    username = get_username()
    jobs = [BY_NAME[args.job]] if args.job else list(JOBS)
    for job in jobs:
        slug = f"{username}/{slug_for(job)}"
        proc = run_kaggle(["kernels", "status", slug], check=False)
        state = (proc.stdout or proc.stderr).strip().replace("\n", " ")
        print(f"{job.name:12s} {state}")
    return 0


def cmd_fetch(args) -> int:
    username = get_username()
    jobs = [BY_NAME[args.job]] if args.job else list(JOBS)
    dest = ROOT / "results" / "runs"
    dest.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        slug = f"{username}/{slug_for(job)}"
        tmp = ROOT / "results" / "_download" / job.name
        tmp.mkdir(parents=True, exist_ok=True)
        proc = run_kaggle(["kernels", "output", slug, "-p", str(tmp)], check=False)
        if proc.returncode != 0:
            print(f"[{job.name}] not ready: {(proc.stderr or proc.stdout).strip()[:160]}")
            continue
        copied = 0
        for src in tmp.rglob("*.json"):
            if src.name.startswith("_") or src.parent.name != "runs":
                continue
            shutil.copy2(src, dest / src.name)
            copied += 1
        print(f"[{job.name}] fetched {copied} run files")
    return 0


def cmd_wait(args) -> int:
    username = get_username()
    job = BY_NAME[args.job]
    slug = f"{username}/{slug_for(job)}"
    deadline = time.time() + args.timeout_min * 60
    while time.time() < deadline:
        proc = run_kaggle(["kernels", "status", slug], check=False)
        text = (proc.stdout or proc.stderr).strip()
        print(f"{time.strftime('%H:%M:%S')} {text.replace(chr(10), ' ')}", flush=True)
        if any(k in text.lower() for k in ("complete", "error", "cancel")):
            return 0
        time.sleep(args.poll_sec)
    print("timed out waiting")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    for name, fn in [("push", cmd_push), ("status", cmd_status), ("fetch", cmd_fetch)]:
        p = sub.add_parser(name)
        p.add_argument("--job", choices=sorted(BY_NAME))
        p.set_defaults(fn=fn)
    p = sub.add_parser("wait")
    p.add_argument("--job", choices=sorted(BY_NAME), required=True)
    p.add_argument("--poll-sec", type=int, default=120)
    p.add_argument("--timeout-min", type=int, default=720)
    p.set_defaults(fn=cmd_wait)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
