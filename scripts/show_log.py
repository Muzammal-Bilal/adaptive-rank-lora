"""Print a downloaded Kaggle kernel log as plain text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument("--tail", type=int, default=0)
    ap.add_argument("--grep", default="")
    args = ap.parse_args()

    entries = json.loads(Path(args.path).read_text(encoding="utf-8"))
    lines = []
    for e in entries:
        text = e.get("data", "") if isinstance(e, dict) else str(e)
        stream = e.get("stream_name", "") if isinstance(e, dict) else ""
        for line in text.rstrip("\n").split("\n"):
            if line.strip():
                lines.append(f"[{stream}] {line}")

    if args.grep:
        lines = [ln for ln in lines if args.grep.lower() in ln.lower()]
    if args.head:
        lines = lines[: args.head]
    if args.tail:
        lines = lines[-args.tail :]
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
