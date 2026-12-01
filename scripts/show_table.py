"""Print a table from the built manuscript, for eyeballing content and widths."""
from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document

ap = argparse.ArgumentParser()
ap.add_argument("--doc", default="paper/AR-LoRA.docx")
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--rows", type=int, default=0, help="0 for all")
args = ap.parse_args()

doc = Document(str(Path(args.doc)))
table = doc.tables[args.index]
header = [c.text.strip() for c in table.rows[0].cells]
print(f"table {args.index}: {len(table.rows)} rows x {len(header)} columns\n")
print(" | ".join(header))
print("-" * 70)
body = table.rows[1:]
if args.rows:
    body = body[: args.rows]
for row in body:
    for name, cell in zip(header, row.cells):
        text = cell.text.strip()
        if text:
            print(f"  {name}: {text}")
    print()
