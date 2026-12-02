"""Write the manuscript out as plain text, for reading it end to end."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_paper import paragraph_text  # noqa: E402


def iter_blocks(doc):
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=str(ROOT / "paper" / "AR-LoRA.docx"))
    ap.add_argument("--out", default=str(ROOT / "paper" / "_text.txt"))
    args = ap.parse_args()

    doc = Document(args.doc)
    lines = []
    for block in iter_blocks(doc):
        if isinstance(block, Paragraph):
            text = paragraph_text(block)
            if text.strip():
                lines.append(text)
        else:
            for row in block.rows:
                lines.append("    | " + " | ".join(c.text for c in row.cells))
            lines.append("")

    Path(args.out).write_text("\n\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} ({len(lines)} blocks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
