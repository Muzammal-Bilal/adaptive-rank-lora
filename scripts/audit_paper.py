"""Audit the built manuscript against the assignment's explicit requirements.

Every check maps to one numbered requirement in the assignment brief. Exits
non-zero if any hard requirement fails so this can gate the final rebuild.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_paper import paragraph_text  # noqa: E402
from results_facade import MISSING  # noqa: E402

ABSTRACT_PARTS = ("Objectives", "Methodology", "Results", "Conclusion")
WORD_LIMIT = 10000
ABSTRACT_LIMIT = 200
REF_LIMIT = 25
MIN_STUDIES = 10


def iter_blocks(doc):
    """Yield paragraphs and tables in true document order."""
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, doc)
        elif child.tag.endswith("}tbl"):
            yield Table(child, doc)


def table_words(table: Table) -> int:
    return sum(len(c.text.split()) for row in table.rows for c in row.cells)


def table_text(table: Table) -> str:
    return " ".join(c.text for row in table.rows for c in row.cells)


class Audit:
    def __init__(self):
        self.rows: list[tuple[bool, str, str]] = []

    def check(self, ok: bool, name: str, detail: str = ""):
        self.rows.append((bool(ok), name, detail))

    def report(self) -> int:
        width = max(len(n) for _, n, _ in self.rows)
        failed = 0
        for ok, name, detail in self.rows:
            mark = "PASS" if ok else "FAIL"
            if not ok:
                failed += 1
            print(f"  [{mark}] {name.ljust(width)}  {detail}")
        print()
        print(f"{len(self.rows) - failed}/{len(self.rows)} checks passed")
        return failed


def commands_parse(cmds: list[str]) -> tuple[bool, str, str]:
    """Check every reproduction command the paper prints is one the code accepts.

    A command that is merely plausible is worse than no command: the reader finds
    out it is wrong only after installing the stack. Argparse rejects unknown
    flags, so asking each script to parse its own arguments catches a renamed or
    invented option without running any training.
    """
    import shlex
    import subprocess

    broken = []
    for cmd in cmds:
        parts = shlex.split(cmd)
        script = ROOT / parts[1]
        if not script.exists():
            broken.append(f"{parts[1]} does not exist")
            continue
        # Appending --help would not work: argparse acts on it the moment it is
        # read and exits zero, before it ever reports the unknown flags beside it.
        # Reading the options out of the help text and checking the command
        # against them tests the same thing without running anything.
        proc = subprocess.run([sys.executable, str(script), "--help"],
                              capture_output=True, text=True, cwd=ROOT, timeout=120)
        if proc.returncode != 0:
            broken.append(f"{parts[1]} --help failed")
            continue
        known = set(re.findall(r"--[\w-]+", proc.stdout))
        unknown = [a for a in parts[2:] if a.startswith("-") and a not in known]
        if unknown:
            broken.append(f"{parts[1]} rejects {' '.join(unknown)}")
    return (not broken, "R8f documented commands are valid",
            "all accepted" if not broken else "; ".join(broken))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default="paper/AR-LoRA.docx")
    args = ap.parse_args()

    path = ROOT / args.doc
    if not path.exists():
        print(f"missing {path}; run scripts/build_paper.py first")
        return 1

    doc = Document(str(path))
    paras = [p for p in doc.paragraphs]
    # Not p.text: that skips runs nested in a hyperlink, so the repository and
    # dataset URLs would vanish and R8b/R8c would fail on a correct document.
    texts = [paragraph_text(p).strip() for p in paras]
    tables = doc.tables
    a = Audit()

    # R1 single column, no cover page, first page starts with the title
    sect = doc.sections[0]
    cols = sect._sectPr.xpath("./w:cols")
    n_cols = int(cols[0].get(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}num", "1")) if cols else 1
    a.check(n_cols == 1, "R1a single-column layout", f"{n_cols} column(s)")
    first = next(t for t in texts if t)
    a.check("Adaptive-Rank LoRA" in first, "R1b first line is the title", first[:58])
    cover_words = ("Assignment No", "Submitted to", "Roll No", "Registration No")
    a.check(not any(w.lower() in " ".join(texts[:12]).lower() for w in cover_words),
            "R1c no cover page", "no cover-page fields found")

    # R1d word count
    total = sum(len(t.split()) for t in texts) + sum(table_words(t) for t in tables)
    a.check(total <= WORD_LIMIT, "R1d word count <= 10000", f"{total} words")

    # R2 structured abstract, <=200 words, four labelled parts
    labelled = {}
    for t in texts[:14]:
        for part in ABSTRACT_PARTS:
            if t.startswith(part + ":") or t.startswith(part + ". "):
                labelled[part] = t
    a.check(len(labelled) == 4, "R2a abstract has 4 labelled parts",
            ", ".join(labelled) or "none found")
    abs_words = sum(len(t.split()) for t in labelled.values())
    a.check(abs_words <= ABSTRACT_LIMIT, "R2b abstract <= 200 words", f"{abs_words} words")

    # R3 introduction ends with exactly three contribution bullets
    intro_i = next((i for i, p in enumerate(paras)
                    if re.fullmatch(r"1\.?\s+Introduction", p.text.strip())), None)
    nxt = next((i for i, p in enumerate(paras)
                if re.fullmatch(r"2\.?\s+\w.*", p.text.strip()) and i > (intro_i or 0)),
               len(paras))
    bullets = [p for p in paras[intro_i:nxt]
               if p.style.name.startswith("List Bullet")] if intro_i is not None else []
    a.check(len(bullets) == 3, "R3 exactly 3 contribution bullets", f"{len(bullets)} found")

    # R4 literature table with >= 10 studies
    lit = None
    for t in tables:
        head = " ".join(c.text for c in t.rows[0].cells).lower()
        if "method" in head and "dataset" in head and "limitation" in head:
            lit = t
            break
    n_studies = (len(lit.rows) - 1) if lit is not None else 0
    a.check(n_studies >= MIN_STUDIES, "R4 literature table >= 10 studies",
            f"{n_studies} studies")

    # R5 methodology completeness, numbered equations, an algorithm, a workflow figure
    joined = "\n".join(texts)
    need = {
        "dataset": r"\bdataset",
        "preprocessing": r"preprocess|tokeniz",
        "split": r"\bsplit",
        "architecture": r"architect|algorithm",
        "training setup": r"training setup|optimiser|optimizer",
        "baselines": r"baseline",
        "metrics": r"metric",
        "reproducibility": r"reproduc",
    }
    missing = [k for k, pat in need.items() if not re.search(pat, joined, re.I)]
    a.check(not missing, "R5a methodology covers all required parts",
            "missing: " + ", ".join(missing) if missing else "all present")
    eqs = re.findall(r"\((\d+)\)\s*$", joined, re.M)
    a.check(len(eqs) >= 4, "R5b numbered equations", f"{len(eqs)} numbered")
    alg = re.search(r"^Algorithm\s+1\.\s*(.{0,40})", joined, re.M)
    a.check(bool(alg), "R5c algorithm proposed", alg.group(1) if alg else "none")
    wf = re.search(r"^Figure\s+1\.\s*(.{0,40})", joined, re.M)
    a.check(bool(wf) and "workflow" in joined.lower(),
            "R5d labelled workflow diagram", wf.group(1) if wf else "none")

    # every figure and table is cited in the prose
    n_fig = len(re.findall(r"^Figure\s+(\d+)[.:]", joined, re.M))
    n_tab = len(re.findall(r"^Table\s+([\d.]+)[.:]", joined, re.M))
    fig_ids = set(re.findall(r"^Figure\s+(\d+)[.:]", joined, re.M))
    tab_ids = set(re.findall(r"^Table\s+([\d.]+)[.:]", joined, re.M))
    cited_f = set(re.findall(r"Figure\s+(\d+)(?![.:])", joined))
    cited_t = set(re.findall(r"Table\s+([\d.]+)(?![.:])", joined))
    a.check(fig_ids <= cited_f, "R5e every figure cited in text",
            f"uncited: {sorted(fig_ids - cited_f) or 'none'}")
    a.check(tab_ids <= cited_t, "R5f every table cited in text",
            f"uncited: {sorted(tab_ids - cited_t) or 'none'}")

    # R6 real editable tables, embedded images for figures
    n_images = len(doc.inline_shapes)
    a.check(len(tables) >= 6, "R6a native editable tables", f"{len(tables)} tables")
    a.check(n_images >= 1, "R6b figures embedded as images", f"{n_images} images")
    a.check(bool(re.search(r"matplotlib|generated by code|scripts/make_figures", joined, re.I)),
            "R6c figures stated to be code-generated", "statement present")
    pub = re.search(r"^Table\s+[\d.]+\.\s*Published results", joined, re.M)
    a.check(bool(pub), "R6d comparison with published studies",
            pub.group(0) if pub else "none")
    a.check(bool(re.search(r"not directly comparable|protocol differ|differ in", joined, re.I)),
            "R6e protocol differences identified", "caveat present")

    # R7 reference cap
    ref_i = next((i for i, t in enumerate(texts) if t.strip() == "References"), None)
    refs = [t for t in texts[ref_i + 1:] if re.match(r"^\[\d+\]", t)] if ref_i else []
    a.check(0 < len(refs) <= REF_LIMIT, "R7 references <= 25", f"{len(refs)} references")

    # every listed reference is actually cited in the body
    body = joined[:joined.rfind("\nReferences")] if "\nReferences" in joined else joined
    body += " " + " ".join(table_text(t) for t in tables)
    cited_refs: set[int] = set()
    for group in re.findall(r"\[([\d,\s]+)\]", body):
        cited_refs.update(int(x) for x in re.findall(r"\d+", group))
    listed = set(range(1, len(refs) + 1)) if refs else set()
    a.check(listed <= cited_refs, "R7b every reference is cited",
            f"uncited: {sorted(listed - cited_refs) or 'none'}")

    # internal section cross-references point at a section that exists
    heads = set(re.findall(r"^(\d+(?:\.\d+)?)[.\s]", joined, re.M))
    bad_xref = sorted({s for s in re.findall(r"Section\s+(\d+(?:\.\d+)?)", joined)
                       if s not in heads})
    a.check(not bad_xref, "R5g section cross-references resolve",
            f"dangling: {bad_xref or 'none'}")

    # R7c "prioritize the latest relevant studies while retaining foundational ones"
    years = [int(y) for y in re.findall(r"\((\d{4})\)", "\n".join(refs))]
    recent = sum(1 for y in years if y >= 2024)
    a.check(recent >= len(years) // 3 and recent >= 6,
            "R7c reference list favours recent work",
            f"{recent} of {len(years)} from 2024 or later")

    # R8 code availability with a working repo URL and dataset URLs
    avail = re.search(r"^Code (and Data )?Availability$", joined, re.I | re.M)
    a.check(bool(avail), "R8a code availability section", avail.group(0) if avail else "none")
    repo = re.search(r"https://github\.com/[\w.-]+/[\w.-]+", joined)
    a.check(bool(repo), "R8b public GitHub link", repo.group(0) if repo else "none")
    a.check(bool(re.search(r"huggingface\.co/datasets|gluebenchmark|super\.gluebenchmark", joined)),
            "R8c public dataset URLs", "")
    a.check(bool(re.search(r"requirements\.txt", joined)), "R8d requirements listed", "")
    cmds = sorted(set(re.findall(r"python\s+scripts/\S+(?:[^\n\S]+--?\S+|[^\n\S]+\w+)*", joined)))
    a.check(bool(cmds), "R8e reproduction commands", f"{len(cmds)} commands")
    a.check(*commands_parse(cmds))

    # R9 ethics without a blanket approval claim
    a.check(bool(re.search(r"Ethical Considerations", joined, re.I)), "R9a ethics statement", "")
    bad = re.search(r"(ethics (approval|committee).{0,40}(granted|obtained|approved))"
                    r"|(exempt(ion)? (was )?(granted|obtained))", joined, re.I)
    a.check(not bad, "R9b no unevidenced approval claim", bad.group(0)[:40] if bad else "clean")
    a.check(bool(re.search(r"licen[cs]e|permission|distributed for research", joined, re.I)),
            "R9c dataset permissions addressed", "")
    a.check(bool(re.search(r"personal|sensitive|privacy|human participants", joined, re.I)),
            "R9d privacy position stated", "")

    # Integrity: a missing measurement renders as the MISSING sentinel, and most of
    # those land in result table cells, so the body text alone is not enough to check.
    # Legitimately inapplicable cells use an em dash instead, so the two never collide.
    everywhere = joined + " " + " ".join(table_text(t) for t in tables)
    n_missing = everywhere.count(MISSING)
    a.check(n_missing == 0, "INTEGRITY every reported value measured",
            "all populated" if not n_missing else
            f"{n_missing} '{MISSING}' placeholders remain (runs still pending)")

    print(f"\nAudit of {path.name}\n")
    failed = a.report()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
