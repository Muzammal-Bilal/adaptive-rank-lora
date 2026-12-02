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
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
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
    # Hold this job back until the named job has every record it needs.
    defer_until: str = ""


# Ordered by scientific priority: if quota runs out, the tail is what gets dropped.
JOBS: tuple[Job, ...] = (
    Job("core_small", "core", ("cb", "rte", "mrpc"), (1, 2, 3, 4, 5), 240,
        "main grid, cheap tasks"),
    Job("core_mid", "core", ("stsb", "cola", "wic"), (1, 2, 3, 4, 5), 400,
        "main grid, medium tasks"),
    Job("core_boolq", "core", ("boolq",), (1, 2, 3, 4, 5), 360,
        "main grid, the expensive task"),
    # The sweep outranks the ablations because it is not an extra: it is the tuned
    # fixed-rank baseline the headline comparison is measured against. Without it
    # the gains could be read as beating an undertuned LoRA rather than LoRA.
    Job("sweep", "sweep", (), (1, 2), 280,
        "tuned fixed-rank LoRA baseline"),
    Job("ablate", "ablate", (), (1, 2), 300,
        "probe signal, rank floor, alpha mode, probe length"),
    Job("budget", "budget", (), (1, 2, 3), 240,
        "low-data robustness; the AdaLoRA collapse regime", defer_until="ablate"),
    # The AdaLoRA sweep is the counterpart of the LoRA rank sweep. Without it the
    # one margin this work reports in its own favour is a margin over a baseline
    # running at a learning rate chosen for a different method.
    Job("adalr_small", "adalr", ("cb", "rte", "wic"), (1, 2), 240,
        "tuned AdaLoRA baseline, cheap tasks"),
    Job("adalr_boolq", "adalr", ("boolq",), (1, 2), 360,
        "tuned AdaLoRA baseline, the expensive task"),
)
# grid_full is kept in run_grid for anyone with more quota, but a full fine-tuning
# reference supports no claim in the paper, so it is not scheduled here.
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
            "# The Kaggle image ships torchao 0.10, below the >0.16 that transformers 4.57",
            "# demands. Its mere presence makes PEFT's LoRA dispatcher raise on import,",
            "# which silently killed every lora and arlora run in the first attempt.",
            "# Nothing here uses quantisation, so remove it rather than upgrade it.",
            "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'])",
            "try:",
            "    import torchao  # noqa: F401",
            "    raise SystemExit('torchao is still importable; aborting before it breaks PEFT')",
            "except ImportError:",
            "    print('torchao removed', flush=True)",
            "",
            "if pathlib.Path('repo').exists():",
            "    shutil.rmtree('repo')",
            f"subprocess.run(['git', 'clone', '--depth', '1', '{REPO_URL}', 'repo'], check=True)",
            "os.chdir('repo')",
            "",
            "out = '/kaggle/working/results/runs'",
            "os.makedirs(out, exist_ok=True)",
            "",
            "# A Kaggle session starts with an empty output dir, so resumability has to be",
            "# carried in the repo: results fetched from earlier sessions are committed and",
            "# copied in here, and run_grid then skips them.",
            "seeded = 0",
            "for src in glob.glob('results/runs/*.json'):",
            "    dst = os.path.join(out, os.path.basename(src))",
            "    if not os.path.exists(dst):",
            "        shutil.copy2(src, dst)",
            "        seeded += 1",
            "print('seeded %d completed runs from the repo' % seeded, flush=True)",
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


def run_kaggle(args: list[str], check: bool = True,
               timeout: float = 900) -> subprocess.CompletedProcess:
    """Call the Kaggle CLI, never allowing it to block the loop indefinitely.

    A hung call is indistinguishable from a slow one until it has outlasted any
    plausible download, and an orchestrator that blocks forever silently stops
    supervising a grid that is still burning quota. A timeout is reported as a
    failed call so the caller's existing retry path handles it.
    """
    try:
        proc = subprocess.run(kaggle_cli() + args, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise SystemExit(f"kaggle {' '.join(args)} timed out after {timeout:.0f}s")
        return subprocess.CompletedProcess(args, 1, "", f"timed out after {timeout:.0f}s")
    if check and proc.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


# Kaggle has three credential formats and only the newest survives an unattended
# run. A 'KGAT_'-prefixed token belongs in ~/.kaggle/access_token; putting it in
# kaggle.json as a legacy key is silently rejected. OAuth tokens expire in under
# three hours, which is shorter than this grid takes.
TOKEN_PATH = Path.home() / ".kaggle" / "access_token"
TOKEN_HELP = (
    f"Create a token at https://www.kaggle.com/settings/api and save it to "
    f"{TOKEN_PATH} (a bare 'KGAT_...' line, not JSON). 'kaggle auth login' also "
    f"works but its token expires in under three hours."
)


def get_username() -> str:
    """Resolve the account name, which prefixes every kernel slug.

    Legacy token auth writes ~/.kaggle/kaggle.json; newer access-token and OAuth
    logins do not, so fall back to asking the authenticated client.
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
    raise SystemExit(f"Not signed in to Kaggle. {TOKEN_HELP}")


def cmd_plan(_args) -> int:
    total = sum(j.budget_min for j in JOBS)
    print(f"{'job':12s} {'grid':8s} {'budget':>7s}  note")
    for j in JOBS:
        wait = f" [waits for {j.defer_until}]" if j.defer_until else ""
        print(f"{j.name:12s} {j.grid:8s} {j.budget_min:5d}m  {j.note}{wait}")
    print(f"\nworst case {total} min = {total / 60:.1f} GPU-hours (quota is 30/week)")
    print("Jobs are listed in priority order; drop from the bottom if quota runs short.")
    return 0


def stage(job: Job, username: str) -> Path:
    """Write the notebook and metadata Kaggle's CLI uploads from."""
    d = ROOT / "notebooks" / "_staging" / job.name
    d.mkdir(parents=True, exist_ok=True)
    meta = kernel_metadata(job, username)
    (d / meta["code_file"]).write_text(json.dumps(build_notebook(job), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def cmd_push(args) -> int:
    username = get_username()
    jobs = [BY_NAME[args.job]] if args.job else list(JOBS)
    for job in jobs:
        proc = run_kaggle(["kernels", "push", "-p", str(stage(job, username))], check=False)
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
        for src in tmp.rglob("_failures_*.json"):
            fails = json.loads(src.read_text(encoding="utf-8"))
            if fails:
                kinds = sorted({v.split("(")[0] for v in fails.values()})
                print(f"[{job.name}] {len(fails)} runs FAILED: {', '.join(kinds)}")
        if copied and not args.no_commit:
            publish_results(job.name)
    return 0


def publish_results(label: str) -> None:
    """Commit fetched records so the next kernel can skip them.

    A Kaggle session starts with an empty output directory, so this is the only
    channel through which completed work survives into the next session.
    """
    git = shutil.which("git")
    if not git:
        return
    steps = [
        [git, "add", "results/runs"],
        [git, "commit", "-q", "-m", f"Add fetched run records from {label}"],
        [git, "push", "-q", "origin", "HEAD"],
    ]
    for cmd in steps:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            text = (proc.stderr or "") + (proc.stdout or "")
            # Re-fetching a finished job copies the same files back, which is normal.
            if "nothing to commit" in text or "no changes added to commit" in text:
                return
            last = text.strip().splitlines()
            print(f"[publish] {' '.join(cmd[1:3])} failed: {last[-1] if last else ''}")
            return
    print(f"[publish] committed and pushed run records from {label}")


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


MAX_CONCURRENT = 2  # Kaggle's batch GPU session limit


def pending_runs(job: Job) -> list[str]:
    """Which of this job's runs still have no record locally.

    Kernel status is not a sufficient signal: a kernel can report COMPLETE having
    produced only part of its grid, which is exactly what a mid-grid crash or a
    time-budget stop looks like. Driving off missing records instead means a job
    is re-pushed until its runs actually exist.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_grid import GRIDS, result_path

    have = {p.name for p in (ROOT / "results" / "runs").glob("*.json")}
    out = []
    for cfg in GRIDS[job.grid](list(job.seeds) or [1, 2, 3, 4, 5]):
        if job.tasks and cfg.task not in job.tasks:
            continue
        cfg.output_dir = "."
        name = result_path(cfg).name
        if name not in have:
            out.append(name)
    return out


AUTH_MARKERS = (
    "save the token to",
    "was denied",
    "401",
    "unauthorized",
    "credentials",
)


class AuthExpired(RuntimeError):
    """The Kaggle CLI can no longer authenticate."""


class EnvironmentUnusable(RuntimeError):
    """The account cannot run the kernel this grid needs; retrying cannot help."""


# Kaggle accepts enable_gpu and enable_internet in the metadata and stores them,
# then silently runs the session on CPU with networking off if the account is not
# phone-verified. The push succeeds, the status reads ERROR, and a retry loop will
# happily repeat that forever, so the log is the only place the real cause appears.
UNUSABLE_MARKERS = (
    ("has no internet", "the account cannot use the network from a kernel"),
    ("temporary failure in name resolution", "DNS is blocked inside the kernel"),
    ("gpu: none", "the session was given no GPU"),
    ("+cpu", "a CPU-only build of torch was loaded, so no GPU was attached"),
)


def kernel_log(username: str, job: "Job") -> str:
    """Download a finished kernel's log and return it as plain text."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = run_kaggle(["kernels", "output", f"{username}/{slug_for(job)}", "-p", tmp],
                          check=False)
        _check_auth((proc.stdout or "") + (proc.stderr or ""))
        parts = []
        for path in Path(tmp).glob("*.log"):
            try:
                entries = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            except (ValueError, OSError):
                continue
            parts += [str(e.get("data", "")) for e in entries if isinstance(e, dict)]
        return "\n".join(parts)


def diagnose_error(username: str, job: "Job") -> None:
    """Raise if a failed kernel failed for a reason that re-pushing cannot fix."""
    try:
        log = kernel_log(username, job).lower()
    except AuthExpired:
        raise
    except Exception:
        return  # a diagnosis is a convenience; never let it mask the real failure
    for marker, meaning in UNUSABLE_MARKERS:
        if marker in log:
            raise EnvironmentUnusable(meaning)


def auth_ok() -> bool:
    """Probe authentication with a call that does not name a specific kernel.

    Kaggle answers a request for a kernel that was never pushed with the same
    'Permission ... was denied' text it uses for an expired token, so a per-kernel
    error cannot distinguish the two. This asks a question that only needs a valid
    identity, and its answer does.
    """
    proc = run_kaggle(["kernels", "list", "--mine", "--page-size", "1"], check=False)
    text = ((proc.stdout or "") + (proc.stderr or "")).lower()
    return not any(m in text for m in AUTH_MARKERS)


def _check_auth(text: str) -> None:
    low = text.lower()
    if not any(m in low for m in AUTH_MARKERS):
        return
    if auth_ok():
        return  # the identity is fine; this kernel just does not exist yet
    raise AuthExpired(text.strip().splitlines()[0] if text.strip() else "auth failed")


def token_minutes_left() -> float | None:
    """Minutes before the OAuth token expires, or None if a permanent key is in use.

    An access_token outranks credentials.json, so a stale OAuth file left beside it
    is inert. Reporting its expiry would send the loop into a browser login every
    cycle to renew a credential nothing is reading.
    """
    if TOKEN_PATH.exists():
        return None
    path = Path.home() / ".kaggle" / "credentials.json"
    if not path.exists():
        return None
    try:
        exp = json.loads(path.read_text(encoding="utf-8")).get("access_token_expiration")
        if not exp:
            return None
        return (datetime.fromisoformat(exp) - datetime.now(timezone.utc)).total_seconds() / 60
    except (ValueError, OSError):
        return None


def token_expiry() -> str:
    left = token_minutes_left()
    return "" if left is None else f"{left:.0f} min"


def refresh_login(reason: str = "") -> bool:
    """Re-run the browser login to mint a fresh OAuth token.

    The OAuth token lasts under three hours, which is shorter than the grid takes.
    The login round-trip needs no clicks while the browser session is still signed
    in, so renewing it on a timer keeps an unattended run alive. A permanent API
    token at ~/.kaggle/access_token makes this unnecessary and is preferred.
    """
    print(f"[auth] refreshing Kaggle login{' - ' + reason if reason else ''}", flush=True)
    # --force is required: the CLI refuses to re-run the flow while a credential
    # file exists, even one that is minutes from expiring.
    proc = subprocess.run(kaggle_cli() + ["auth", "login", "--force"],
                          capture_output=True, text=True, timeout=300)
    text = (proc.stdout or "") + (proc.stderr or "")
    if "you are now logged in" in text.lower():
        print(f"[auth] refreshed; {token_expiry() or 'permanent key'} remaining", flush=True)
        return True
    print(f"[auth] refresh failed: {text.strip().splitlines()[-1:] or 'no output'}", flush=True)
    return False


def _status_word(username: str, job: Job) -> str:
    """Extract the KernelWorkerStatus token.

    Matching loose keywords is unsafe: a 404 for a kernel that was never pushed
    reads 'Client Error: Not Found', which would be misread as a failed run. An
    expired token is worse still: every status call fails, every job looks absent,
    and the orchestrator would push all of them at once and then report success.
    """
    proc = run_kaggle(["kernels", "status", f"{username}/{slug_for(job)}"], check=False)
    text = (proc.stdout or "") + (proc.stderr or "")
    m = re.search(r"KernelWorkerStatus\.(\w+)", text)
    if m:
        return m.group(1).lower()
    _check_auth(text)
    return "absent"


def cmd_pending(args) -> int:
    total = 0
    for job in JOBS:
        miss = pending_runs(job)
        total += len(miss)
        print(f"{job.name:12s} {len(miss):4d} missing"
              + (f"   e.g. {miss[0]}" if miss else "   complete"))
    print(f"\n{total} runs still to execute")
    return 0


def wait_for_account(expect: str | None, minutes: float) -> str:
    """Block until a usable account is signed in, so the run can be armed early.

    Dropping an API token into ~/.kaggle is a manual step. Polling for it means the
    grid starts the moment the file lands rather than whenever someone next looks.
    """
    deadline = time.time() + minutes * 60
    warned = False
    while True:
        user = get_username() if auth_ok() else None
        if user and (not expect or user.lower() == expect.lower()):
            return user
        if time.time() >= deadline:
            raise EnvironmentUnusable(
                f"no usable account after {minutes:.0f} min"
                + (f" (waiting for '{expect}', found '{user or 'none'}')" if expect else ""))
        if not warned:
            print(f"Waiting for {TOKEN_PATH}"
                  + (f" for account '{expect}'" if expect else "")
                  + f"; currently signed in as '{user or 'nobody'}'.", flush=True)
            warned = True
        time.sleep(30)


def cmd_orchestrate(args) -> int:
    """Keep both GPU slots busy, in priority order, fetching results as they land."""
    if getattr(args, "wait_for_auth", 0):
        try:
            username = wait_for_account(args.expect_user, args.wait_for_auth)
            print(f"Signed in as '{username}'; starting.", flush=True)
        except EnvironmentUnusable as exc:
            print(f"Stopping: {exc}", flush=True)
            return 3
    elif args.expect_user and get_username().lower() != args.expect_user.lower():
        print(f"Signed in as '{get_username()}', expected '{args.expect_user}'. "
              f"Refusing to push to the wrong account.", flush=True)
        return 3
    username = get_username()
    jobs = [j for j in JOBS if j.name in args.jobs] if args.jobs else list(JOBS)
    fetched: set[str] = set()
    deadline = time.time() + args.timeout_min * 60

    left = token_expiry()
    if left:
        print(f"NOTE: signed in with a short-lived OAuth token ({left} left); it will be "
              f"renewed automatically. A permanent token at {TOKEN_PATH} "
              f"would remove the need.", flush=True)

    while True:
        try:
            return _orchestrate_loop(args, username, jobs, fetched, deadline)
        except EnvironmentUnusable as exc:
            print(f"\nStopping: {exc}.\n"
                  f"Signed in as '{username}'. Kaggle grants GPU and kernel internet "
                  f"only to phone-verified accounts, and it allows one phone number "
                  f"per account, so verifying a second account removes verification "
                  f"from the first.\n"
                  f"Fix: verify '{username}' at kaggle.com/settings, or sign in as the "
                  f"verified account by saving its API token to "
                  f"{TOKEN_PATH}. Then rerun this command; "
                  f"it resumes from whatever records already exist.", flush=True)
            return 3
        except AuthExpired as exc:
            if time.time() >= deadline or not refresh_login(str(exc)[:60]):
                print(f"\nKaggle authentication failed: {exc}\n"
                      f"Re-authenticate, then rerun this command; it resumes from "
                      f"whatever records already exist.", flush=True)
                return 2


def _orchestrate_loop(args, username, jobs, fetched, deadline) -> int:
    while time.time() < deadline:
        # Renew before expiry rather than after: a token that dies between the
        # status call and the push leaves a job neither running nor recorded.
        left = token_minutes_left()
        if left is not None and left < 20:
            refresh_login(f"{left:.0f} min left")
        states = {j.name: _status_word(username, j) for j in jobs}
        active = [n for n, s in states.items() if s in ("running", "queued")]
        done = [n for n, s in states.items() if s in ("complete", "error")]

        for name in done:
            if name in fetched:
                continue
            job = BY_NAME[name]
            if not pending_runs(job):
                # Already has every record. Downloading a finished kernel's output
                # costs minutes, and a restarted orchestrator would otherwise pay
                # that for every job it has ever completed before doing any work.
                fetched.add(name)
                continue
            if states[name] == "complete":
                cmd_fetch(argparse.Namespace(job=name, no_commit=False))
            else:
                print(f"[{name}] ERROR - inspect with: kaggle kernels output {username}/{slug_for(job)}")
                diagnose_error(username, job)
            fetched.add(name)

        # A job is finished when its records exist, not when its kernel says so.
        pending = {j.name: pending_runs(j) for j in jobs}
        attempts: dict[str, int] = getattr(cmd_orchestrate, "_attempts", {})
        cmd_orchestrate._attempts = attempts

        for job in jobs:
            if len(active) >= MAX_CONCURRENT:
                break
            if not pending[job.name]:
                continue
            if states[job.name] in ("running", "queued"):
                continue
            if job.defer_until and pending.get(job.defer_until):
                # Two sessions draw on one weekly quota at the same time, so running
                # a lower-priority grid alongside a higher-priority one does not add
                # throughput, it just splits the hours. If the quota runs out both
                # end up half-finished instead of one being complete.
                continue
            if states[job.name] in ("complete", "error"):
                # Finished but short: re-push to pick up what it did not produce.
                if attempts.get(job.name, 0) >= args.max_attempts:
                    print(f"[{job.name}] {len(pending[job.name])} runs still missing after "
                          f"{attempts[job.name]} attempts; giving up on this job")
                    continue
                fetched.discard(job.name)
                print(f"[{job.name}] re-pushing for {len(pending[job.name])} missing runs")
            proc = run_kaggle(["kernels", "push", "-p", str(stage(job, username))], check=False)
            text = (proc.stdout or "") + (proc.stderr or "")
            out = text.strip().splitlines()[-1:]
            print(f"[{job.name}] push: {out[0] if out else 'no output'}")
            if "successfully pushed" in text.lower():
                # Only a push that landed counts against the retry budget.
                attempts[job.name] = attempts.get(job.name, 0) + 1
                active.append(job.name)
            else:
                _check_auth(text)

        exhausted = [n for n, p in pending.items()
                     if p and attempts.get(n, 0) > args.max_attempts]
        remaining = [n for n, p in pending.items() if p and n not in exhausted]
        stamp = time.strftime("%H:%M:%S")
        n_missing = sum(len(p) for p in pending.values())
        print(f"{stamp} active={active} missing={n_missing} remaining={remaining}"
              + (f" exhausted={exhausted}" if exhausted else ""), flush=True)
        if not remaining:
            if n_missing:
                print(f"Stopping with {n_missing} runs still missing: "
                      f"{', '.join(exhausted)} kept coming back incomplete.")
                return 1
            print("All runs complete.")
            return 0
        time.sleep(args.poll_sec)

    print("Orchestrator timed out; rerun to continue.")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    for name, fn in [("push", cmd_push), ("status", cmd_status), ("fetch", cmd_fetch)]:
        p = sub.add_parser(name)
        p.add_argument("--job", choices=sorted(BY_NAME))
        if name == "fetch":
            p.add_argument("--no-commit", action="store_true",
                           help="do not commit and push the fetched records")
        p.set_defaults(fn=fn)
    p = sub.add_parser("wait")
    p.add_argument("--job", choices=sorted(BY_NAME), required=True)
    p.add_argument("--poll-sec", type=int, default=120)
    p.add_argument("--timeout-min", type=int, default=720)
    p.set_defaults(fn=cmd_wait)

    p = sub.add_parser("orchestrate")
    p.add_argument("--jobs", nargs="+", choices=sorted(BY_NAME))
    p.add_argument("--poll-sec", type=int, default=240)
    p.add_argument("--timeout-min", type=int, default=1200)
    p.add_argument("--max-attempts", type=int, default=3,
                   help="stop re-pushing a job that keeps coming back incomplete")
    p.add_argument("--expect-user",
                   help="refuse to push unless this account is the one signed in")
    p.add_argument("--wait-for-auth", type=float, default=0, metavar="MIN",
                   help="poll for a usable account for up to MIN minutes before starting")
    p.set_defaults(fn=cmd_orchestrate)

    p = sub.add_parser("pending")
    p.set_defaults(fn=cmd_pending)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
