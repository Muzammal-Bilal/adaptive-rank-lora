"""Convert the built manuscript to PDF.

Word is tried first because it lays out the document with the same engine that
wrote it, so tables keep their column widths and figures keep their anchors.
LibreOffice is the fallback and is close but not identical: it substitutes
fonts it does not have, which can reflow a table onto an extra page.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOFFICE = [
    Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
    Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
    Path("/usr/bin/soffice"),
    Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
]

WD_FORMAT_PDF = 17


def via_word(src: Path, dst: Path) -> bool:
    try:
        import win32com.client  # type: ignore
    except ImportError:
        return False
    word = None
    try:
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        # Word resolves relative paths against its own working directory and
        # silently writes the output somewhere else, so both must be absolute.
        doc = word.Documents.Open(str(src.resolve()), ReadOnly=True)
        doc.SaveAs(str(dst.resolve()), FileFormat=WD_FORMAT_PDF)
        doc.Close(SaveChanges=False)
    except Exception as exc:  # pragma: no cover - depends on the local install
        print(f"  Word conversion failed: {exc}")
        return False
    finally:
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
    return dst.exists()


def via_libreoffice(src: Path, dst: Path) -> bool:
    exe = next((p for p in SOFFICE if p.exists()), None) or shutil.which("soffice")
    if exe is None:
        return False
    proc = subprocess.run(
        [str(exe), "--headless", "--convert-to", "pdf",
         "--outdir", str(dst.parent.resolve()), str(src.resolve())],
        capture_output=True, text=True, timeout=600,
    )
    # --convert-to names the output after the input, which is only what we want
    # when the caller asked for the default name.
    produced = dst.parent / (src.stem + ".pdf")
    if produced.exists() and produced != dst:
        produced.replace(dst)
    if not dst.exists():
        print(f"  LibreOffice conversion failed: {proc.stderr.strip()[:300]}")
    return dst.exists()


def main() -> int:
    ap = argparse.ArgumentParser(description="Export the manuscript as PDF.")
    ap.add_argument("--docx", default="paper/AR-LoRA.docx")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    src = (ROOT / args.docx) if not Path(args.docx).is_absolute() else Path(args.docx)
    if not src.exists():
        print(f"{src} does not exist; run scripts/build_paper.py first")
        return 1
    dst = Path(args.out).resolve() if args.out else src.with_suffix(".pdf")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    for name, fn in [("Word", via_word), ("LibreOffice", via_libreoffice)]:
        if fn(src, dst):
            size = dst.stat().st_size
            print(f"Wrote {dst} ({size / 1024:.0f} KB) via {name}")
            return 0

    print("No converter available. Install LibreOffice or pywin32 with Word.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
