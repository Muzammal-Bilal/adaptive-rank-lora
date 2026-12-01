"""Produce the submission from the run records, in one command.

Runs the whole chain and refuses to publish a manuscript that still contains an
unmeasured value or that breaks a submission requirement:

    aggregate -> figures -> build_paper -> audit -> copy to the submission path

    python scripts/finalize.py
    python scripts/finalize.py --allow-gaps     # publish a draft anyway
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT.parent / "AR-LoRA - Muzammal Bilal.docx"


def step(name: str, cmd: list[str]) -> tuple[int, str]:
    print(f"\n--- {name} " + "-" * max(0, 56 - len(name)))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    print(out[-3000:] if out else "(no output)")
    return proc.returncode, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--allow-gaps", action="store_true",
                    help="publish even though some values are still unmeasured")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    chain = [("aggregate", [py, "scripts/aggregate.py"])]
    if not args.skip_figures:
        chain.append(("figures", [py, "scripts/make_figures.py"]))
    chain += [("manuscript", [py, "scripts/build_paper.py"])]

    for name, cmd in chain:
        code, _ = step(name, cmd)
        if code != 0:
            print(f"\n{name} failed; nothing was published.")
            return 1

    code, out = step("audit", [py, "scripts/audit_paper.py"])
    gaps_only = code != 0 and out.count("[FAIL]") == 1 and "INTEGRITY" in out
    if code != 0 and not (gaps_only and args.allow_gaps):
        print("\nAudit failed; nothing was published."
              + ("\nRe-run with --allow-gaps to publish a draft with the runs that exist."
                 if gaps_only else ""))
        return 1

    src = ROOT / "paper" / "AR-LoRA.docx"
    dest = Path(args.dest)
    shutil.copy2(src, dest)
    print(f"\nPublished {dest}")
    if gaps_only:
        print("NOTE: this is a draft; some values are still unmeasured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
