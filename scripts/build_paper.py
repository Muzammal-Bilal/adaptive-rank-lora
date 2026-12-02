"""Assemble the single-column Word manuscript from measured results.

Results prose is generated from results/all_runs.csv, so the text cannot disagree
with the experiments. Where a run is missing the text says so explicitly instead of
inventing a value. Figures are embedded from figures/, produced by make_figures.py.

    python scripts/build_paper.py --out paper/AR-LoRA.docx
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT / "src"))

from literature import REF_INDEX, cite, reference_strings, studies_table_rows  # noqa: E402
from results_facade import METRIC_LABEL, MISSING, PRETTY, Results  # noqa: E402

from arlora.data import TASKS  # noqa: E402

BODY = "Times New Roman"
CONTENT_WIDTH_IN = 6.5
LINK_BLUE = "0563C1"

# A URL ends at whitespace, but prose puts a full stop or a closing bracket
# immediately after one. Those belong to the sentence, not the address, so the
# match is trimmed rather than made more clever.
URL_RE = re.compile(r"https?://\S+")
URL_TRAIL = ".,;:)]"


def paragraph_text(p) -> str:
    """Every character a reader sees in a paragraph, hyperlinks included.

    python-docx's `.text` joins only the runs that are direct children of the
    paragraph. A hyperlink wraps its run in `w:hyperlink`, so its text is
    invisible there, which would quietly drop URLs from the word count and from
    anything that audits the document.

    Tabs and breaks are separators, not decoration: the equations put one
    between the formula and its number, so dropping them would run `(1)` onto
    the formula and lose a word.
    """
    out = []
    for node in p._p.iter():
        tag = node.tag
        if tag == qn("w:t"):
            out.append(node.text or "")
        elif tag == qn("w:tab"):
            out.append("\t")
        elif tag in (qn("w:br"), qn("w:cr")):
            out.append("\n")
    return "".join(out)


# --------------------------------------------------------------------------- #
# Document primitives
# --------------------------------------------------------------------------- #
class Paper:
    def __init__(self, numbering: dict[str, dict[str, int]] | None = None):
        self.doc = Document()
        self._setup()
        self.fig_n = 0
        self.tab_n = 0
        self.eq_n = 0
        self.alg_n = 0
        # Cross-references resolve forward only if numbering is known up front, so
        # the document is rendered twice: pass one learns the map, pass two uses it.
        self.known = numbering or {}
        self.figures: dict[str, int] = {}
        self.tables: dict[str, int] = {}
        self.algorithms: dict[str, int] = {}

    def _setup(self):
        for section in self.doc.sections:
            section.page_width = Inches(8.5)
            section.page_height = Inches(11)
            for attr in ("left_margin", "right_margin"):
                setattr(section, attr, Inches(1.0))
            section.top_margin = Inches(1.0)
            section.bottom_margin = Inches(1.0)
        style = self.doc.styles["Normal"]
        style.font.name = BODY
        style.font.size = Pt(11)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.15
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rfonts.set(qn(attr), BODY)

    # ---------------------------------------------------------------- blocks
    def title(self, text: str):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(16)
        p.paragraph_format.space_after = Pt(10)

    def centered(self, text: str, size=11, italic=False, bold=False):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.font.size = Pt(size)
        run.italic = italic
        run.bold = bold
        return p

    def h1(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(13)
        return p

    def h2(self, text: str):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(11.5)
        return p

    def para(self, text: str, justify=True, size=11, italic=False):
        p = self.doc.add_paragraph()
        # A URL is one unbreakable token. When it does not fit in the space left
        # on a line, justification pads the spaces before it until it does, which
        # opens visible rivers across the line. Ragged right is the lesser evil.
        if justify and not URL_RE.search(text):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pos = 0
        for m in URL_RE.finditer(text):
            url = m.group(0).rstrip(URL_TRAIL)
            if m.start() > pos:
                self._plain(p, text[pos:m.start()], size, italic)
            self._hyperlink(p, url, size)
            pos = m.start() + len(url)
        if pos < len(text):
            self._plain(p, text[pos:], size, italic)
        return p

    @staticmethod
    def _plain(p, text: str, size: float, italic: bool):
        run = p.add_run(text)
        run.font.size = Pt(size)
        run.italic = italic
        return run

    @staticmethod
    def _hyperlink(p, url: str, size: float):
        """A real clickable hyperlink; python-docx has no API for one.

        The URL is stored once as an external relationship of the part and the
        run refers to it by id, which is what makes it resolve in Word and
        survive the export to PDF as a live link rather than blue text.
        """
        r_id = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), r_id)
        run = OxmlElement("w:r")
        pr = OxmlElement("w:rPr")
        colour = OxmlElement("w:color")
        colour.set(qn("w:val"), LINK_BLUE)
        underline = OxmlElement("w:u")
        underline.set(qn("w:val"), "single")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(size * 2)))  # half-points
        for el in (colour, underline, sz):
            pr.append(el)
        run.append(pr)
        t = OxmlElement("w:t")
        t.text = url
        t.set(qn("xml:space"), "preserve")
        run.append(t)
        link.append(run)
        p._p.append(link)
        return link

    def labelled(self, label: str, text: str):
        """A run of bold label text followed by body text, used in the abstract."""
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(f"{label}: ")
        r.bold = True
        p.add_run(text)
        return p

    def bullet(self, text: str, bold_prefix: str = ""):
        p = self.doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_prefix:
            p.add_run(bold_prefix).bold = True
        p.add_run(text)
        return p

    def equation(self, text: str, key: str = "") -> int:
        """Equation centred on the column, with its number out at the margin.

        Both tab stops are needed. With only the right-hand one the opening tab
        jumps straight to it, which right-aligns the formula against the margin
        and leaves it jammed against its own number instead of centred.
        """
        self.eq_n += 1
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(Inches(CONTENT_WIDTH_IN / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Inches(CONTENT_WIDTH_IN), WD_TAB_ALIGNMENT.RIGHT)
        pf.left_indent = 0
        pf.first_line_indent = 0
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        body = p.add_run("\t" + text)
        body.italic = True
        # The tag identifies the equation, it is not part of the mathematics,
        # so it stays upright the way journals set it.
        p.add_run("\t(" + str(self.eq_n) + ")")
        return self.eq_n

    def figure(self, filename: str, caption: str, key: str, width_in: float = 6.4):
        path = ROOT / "figures" / filename
        self.fig_n += 1
        self.figures[key] = self.fig_n
        if path.exists():
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(path), width=Inches(min(width_in, CONTENT_WIDTH_IN)))
        else:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(f"[figure not generated: {filename}]")
            r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f"Figure {self.fig_n}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = cap.add_run(caption)
        r2.font.size = Pt(9.5)
        return self.fig_n

    def table(self, rows: list[list[str]], caption: str, key: str,
              widths: list[float] | None = None, font_size: float = 8.0,
              header_bold: bool = True):
        """A real, editable Word table. Caption goes above, per journal convention."""
        self.tab_n += 1
        self.tables[key] = self.tab_n
        cap = self.doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(8)
        r = cap.add_run(f"Table {self.tab_n}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = cap.add_run(caption)
        r2.font.size = Pt(9.5)

        n_cols = max(len(r) for r in rows)
        table = self.doc.add_table(rows=0, cols=n_cols)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        if widths:
            total = sum(widths)
            widths = [w / total * CONTENT_WIDTH_IN for w in widths]
        else:
            widths = [CONTENT_WIDTH_IN / n_cols] * n_cols

        for i, row in enumerate(rows):
            cells = table.add_row().cells
            for j in range(n_cols):
                text = row[j] if j < len(row) else ""
                cell = cells[j]
                cell.width = Inches(widths[j])
                para = cell.paragraphs[0]
                para.paragraph_format.space_after = Pt(1)
                para.paragraph_format.space_before = Pt(1)
                run = para.add_run(str(text))
                run.font.size = Pt(font_size)
                if i == 0 and header_bold:
                    run.bold = True
                    self._shade(cell, "D9E2F3")
        # A table that crosses a page break carries its header onto the next
        # page, so the continuation rows stay readable. Word and the PDF
        # exporter both honour tblHeader; python-docx has no API for it.
        self._repeat_header(table.rows[0])
        return self.tab_n

    @staticmethod
    def _repeat_header(row):
        pr = row._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:tblHeader"))

    @staticmethod
    def _shade(cell, hex_colour: str):
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), hex_colour)
        tc_pr.append(shd)

    def algorithm(self, rows: list[list[str]], caption: str, key: str,
                  widths: list[float] | None = None):
        """Pseudocode rendered as a real table so it stays editable, but numbered
        and captioned as an algorithm rather than counted among the data tables."""
        self.alg_n += 1
        self.algorithms[key] = self.alg_n
        cap = self.doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(8)
        r = cap.add_run(f"Algorithm {self.alg_n}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = cap.add_run(caption)
        r2.font.size = Pt(9.5)

        n_cols = max(len(row) for row in rows)
        table = self.doc.add_table(rows=0, cols=n_cols)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        widths = widths or [CONTENT_WIDTH_IN / n_cols] * n_cols
        total = sum(widths)
        widths = [w / total * CONTENT_WIDTH_IN for w in widths]
        for row in rows:
            cells = table.add_row().cells
            for j in range(n_cols):
                cell = cells[j]
                cell.width = Inches(widths[j])
                para = cell.paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.space_before = Pt(0)
                run = para.add_run(str(row[j] if j < len(row) else ""))
                run.font.size = Pt(8.5)
                run.font.name = "Consolas"
        return self.alg_n

    def _ref(self, kind: str, key: str, label: str) -> str:
        n = self.known.get(kind, {}).get(key)
        return f"{label} {n}" if n else f"{label} ?"

    def fig(self, key: str) -> str:
        return self._ref("figures", key, "Figure")

    def tab(self, key: str) -> str:
        return self._ref("tables", key, "Table")

    def alg(self, key: str) -> str:
        return self._ref("algorithms", key, "Algorithm")

    def numbering(self) -> dict[str, dict[str, int]]:
        return {"figures": dict(self.figures),
                "tables": dict(self.tables),
                "algorithms": dict(self.algorithms)}

    def word_count(self) -> int:
        n = sum(len(paragraph_text(p).split()) for p in self.doc.paragraphs)
        for t in self.doc.tables:
            for row in t.rows:
                for c in row.cells:
                    n += len(c.text.split())
        return n

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))


WORD_LIMIT = 10000
ABSTRACT_LIMIT = 200


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/AR-LoRA.docx")
    args = ap.parse_args()

    from sections import SECTIONS  # imported late so Paper is defined first

    R = Results(ROOT / args.results)

    def render(numbering=None) -> Paper:
        p = Paper(numbering)
        for section in SECTIONS:
            section(p, R)
        return p

    numbering = render().numbering()      # pass one: learn figure/table numbers
    paper = render(numbering)             # pass two: resolve cross-references
    assert paper.numbering() == numbering, "numbering is not stable across passes"

    out = ROOT / args.out
    paper.save(out)

    total = paper.word_count()
    abstract = sum(
        len(p.text.split())
        for p in paper.doc.paragraphs[:12]
        if p.text.startswith(("Objectives", "Methodology", "Results", "Conclusion"))
    )
    print(f"Wrote {out}")
    print(f"  words (incl. tables): {total}  / limit {WORD_LIMIT} "
          f"{'OK' if total <= WORD_LIMIT else 'OVER LIMIT'}")
    print(f"  structured abstract:  {abstract} / limit {ABSTRACT_LIMIT} "
          f"{'OK' if abstract <= ABSTRACT_LIMIT else 'OVER LIMIT'}")
    print(f"  figures: {paper.fig_n}   tables: {paper.tab_n}   equations: {paper.eq_n}")
    print(f"  references: {len(REF_INDEX)} / limit 25")
    R.report_gaps()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
