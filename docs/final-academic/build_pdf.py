#!/usr/bin/env python3
"""Build the FidelQubee final academic PDFs from the Markdown sources in src/.

This machine has no LaTeX and no pandoc, so the pipeline is:

    Markdown dialect -> HTML (+ inline SVG diagrams, PNG display equations)
                     -> Chromium --headless --print-to-pdf  (A4, bookmarks, links)
                     -> page-label and running-header overlay (matplotlib + qpdf)

Two render passes run for every document. The first carries a marker span beside
every heading and every figure and table caption, so `pdftotext` can report which
physical page each one landed on. The contents, list of figures and list of tables
are then filled in with real page labels and the document is rendered again with
the markers switched to `visibility:hidden`, which keeps every layout box the same
size. The page count is compared across the two passes and a change is reported.

Usage:
    python3 docs/final-academic/build_pdf.py              # all three documents
    python3 docs/final-academic/build_pdf.py report       # one document

It lives beside its sources rather than in scripts/ because scripts/ is covered by
`ruff check src tests scripts` and by mypy's strict `files` list, and a document
builder is not part of the project's typed surface.
"""

from __future__ import annotations

import base64
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = HERE / "src"
DIAGRAMS = HERE / "diagrams"
BUILD = HERE / "build"
EQCACHE = BUILD / "eq"

CHROMIUM = (
    shutil.which("chromium")
    or shutil.which("chromium-browser")
    or shutil.which("google-chrome-stable")
)

UNIVERSITY = "Adama Science and Technology University"
COURSE = "Natural Language Processing"
GROUP = "Group 02"
BUILD_DATE = "2026-12-10"


# --------------------------------------------------------------------------- #
# document specifications
# --------------------------------------------------------------------------- #


@dataclass
class DocSpec:
    key: str
    out: str
    subtitle: str
    kind: str
    front: list[str]
    body: list[str]
    appendix: list[str] = field(default_factory=list)
    compiled: str = BUILD_DATE
    repo_state: str = (
        "branch <code>round-06-model-fine-tuning</code>, 79 commits, "
        "nothing pushed or published"
    )
    word: bool = False


DOCS = [
    DocSpec(
        key="documentation",
        out="FidelQubee_Project_Documentation.pdf",
        subtitle=(
            "Large-Scale Direct Bidirectional Neural Machine Translation "
            "Between Amharic and Afaan Oromoo"
        ),
        kind="Project Documentation",
        front=["R00-abstract.md"],
        body=[
            "R01-problem.md",
            "R02-objectives.md",
            "R03-methodology.md",
            "R04-data.md",
            "R05-preprocessing.md",
            "R06-tokenization.md",
            "R07-algorithms.md",
            "R08-approaches.md",
            "R09-model-selection.md",
            "R10-transformer.md",
            "R11-training.md",
            "R12-evaluation.md",
            "R13-results.md",
            "R14-architecture.md",
            "R15-justification.md",
            "R16-limitations.md",
        ],
        appendix=["RA-references.md"],
        compiled="2026-12-20",
        repo_state="branch <code>round-06-model-fine-tuning</code>, Round 06 closed",
        word=True,
    ),
    DocSpec(
        key="report",
        out="FidelQubee_Final_Project_Report.pdf",
        subtitle=(
            "Large-Scale Direct Bidirectional Neural Machine Translation "
            "Between Amharic and Afaan Oromoo"
        ),
        kind="Final Project Report",
        front=["00-abstract.md"],
        body=[
            "01-introduction.md",
            "02-objectives.md",
            "03-literature.md",
            "04-methodology.md",
            "05-acquisition.md",
            "06-dataset-scaling.md",
            "07-alignment.md",
            "08-synthetic.md",
            "09-preprocessing.md",
            "10-tokenization.md",
            "11-model-selection.md",
            "12-transformer.md",
            "13-training.md",
            "14-optimization.md",
            "15-evaluation-methodology.md",
            "16-results.md",
            "17-application-architecture.md",
            "18-web-implementation.md",
            "19-testing.md",
            "20-challenges.md",
            "21-conclusion.md",
        ],
        appendix=[
            "A1-references.md",
            "A2-glossary.md",
            "A3-commands.md",
            "A4-study-guide-abridged.md",
            "A5-demonstration.md",
        ],
    ),
    DocSpec(
        key="study",
        out="FidelQubee_Group_Study_Guide.pdf",
        subtitle="Group Study Guide: the whole project in plain English",
        kind="Group Study Guide",
        front=["S0-preface.md"],
        body=["S1-plain-english.md", "S2-questions.md"],
        appendix=["A2-glossary.md"],
    ),
    DocSpec(
        key="defense",
        out="FidelQubee_Presentation_Defense_Guide.pdf",
        subtitle="Presentation and Defense Guide: demonstration, slides, and answers",
        kind="Presentation and Defense Guide",
        front=["D0-preface.md"],
        body=["D1-demonstration.md", "D2-slides.md", "D3-defense.md"],
        appendix=["A3-commands.md"],
    ),
]

# --------------------------------------------------------------------------- #
# CSS
# --------------------------------------------------------------------------- #

CSS = """
@page { size: A4; margin: 21mm 19mm 23mm 19mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "Noto Serif", "Noto Serif Ethiopic", "DejaVu Serif", serif;
  font-size: 10.2pt; line-height: 1.46; color: #16181d; margin: 0;
  text-align: justify; hyphens: auto;
}
h1, h2, h3, h4, .sans { font-family: "Noto Sans", "Noto Sans Ethiopic", sans-serif; }
h1 {
  font-size: 19pt; line-height: 1.18; margin: 0 0 13pt 0; padding-bottom: 7pt;
  border-bottom: 2.4pt solid #16181d; page-break-before: always; text-align: left;
  letter-spacing: -0.2pt;
}
h1.nobreak { page-break-before: auto; }
h1 .num {
  display: block; font-size: 9pt; letter-spacing: 1.7pt; text-transform: uppercase;
  color: #6c7079; margin-bottom: 5pt; font-weight: 600;
}
h2 { font-size: 13pt; margin: 16pt 0 6pt 0; text-align: left; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt 0; text-align: left; page-break-after: avoid; }
h4 { font-size: 10.2pt; margin: 10pt 0 3pt 0; text-align: left; font-style: italic;
     page-break-after: avoid; }
h2 .num, h3 .num, h4 .num { color: #6c7079; margin-right: 7pt; font-weight: 600; }
p { margin: 0 0 7.5pt 0; orphans: 2; widows: 2; }
ul, ol { margin: 0 0 8pt 0; padding-left: 17pt; }
li { margin-bottom: 3pt; }
li > ul, li > ol { margin-top: 3pt; margin-bottom: 2pt; }
strong { font-weight: 650; }
code, pre { font-family: "Noto Sans Mono", "DejaVu Sans Mono", monospace; }
code {
  font-size: 8.9pt; background: #f1f2f5; padding: 0.4pt 2.2pt; border-radius: 2pt;
  overflow-wrap: anywhere;
}
pre {
  font-size: 8.3pt; line-height: 1.38; background: #f7f8fa; border: 0.5pt solid #d9dce3;
  border-left: 2.4pt solid #4a5160; padding: 6pt 8pt; margin: 0 0 9pt 0;
  white-space: pre-wrap; word-wrap: break-word; text-align: left;
}
pre code { background: none; padding: 0; font-size: inherit; }
blockquote {
  margin: 0 0 9pt 0; padding: 5pt 10pt; background: #f4f6f9;
  border-left: 2.4pt solid #8a919e; font-size: 9.6pt;
}
blockquote p:last-child { margin-bottom: 0; }
table {
  border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 0 0 4pt 0;
  font-family: "Noto Sans", "Noto Sans Ethiopic", sans-serif; text-align: left;
}
thead { display: table-header-group; }
table { table-layout: fixed; }
th, td {
  border-bottom: 0.5pt solid #ccd0d8; padding: 2.9pt 4.5pt; vertical-align: top;
  overflow-wrap: anywhere; word-break: normal; hyphens: none;
}
th { background: #eceef2; border-bottom: 1pt solid #9aa0ad; font-weight: 650; }
tr.alt td { background: #f8f9fb; }
td.r, th.r { text-align: right; }
td.c, th.c { text-align: center; }
figure { margin: 11pt 0 12pt 0; page-break-inside: avoid; text-align: center; }
figure svg, figure img { max-width: 100%; height: auto; }
figcaption, .tcap {
  font-family: "Noto Sans", sans-serif; font-size: 8.4pt; color: #43484f;
  margin-top: 5pt; text-align: left; line-height: 1.34;
}
.tcap { margin: 0 0 11pt 0; }
.tcap b, figcaption b { color: #16181d; }
.eqblock {
  margin: 10pt 0 11pt 0; page-break-inside: avoid;
  display: flex; align-items: center; gap: 6pt;
}
.eqblock .eqimg { flex: 1 1 auto; text-align: center; }
.eqblock img { max-width: 92%; height: auto; }
.eqblock .eqnum { flex: 0 0 26pt; font-size: 9.4pt; color: #43484f; text-align: right; }
.eqblock .eqpad { flex: 0 0 26pt; }
.im { font-style: italic; }
.im .up { font-style: normal; }
a { color: #16181d; text-decoration: none; }
.pm-show { font-size: 1px; color: #ffffff; }
.pm-hide { visibility: hidden; font-size: 1px; }

.cover { page-break-after: always; height: 245mm; display: flex; flex-direction: column;
         text-align: left; }
.cover .uni { font-family: "Noto Sans", sans-serif; font-size: 12.5pt; font-weight: 650; }
.cover .dept { font-family: "Noto Sans", sans-serif; font-size: 9.6pt; color: #43484f;
               margin-top: 3pt; }
.cover .rule { border-top: 2.4pt solid #16181d; margin: 10pt 0 0 0; }
.cover .mid { flex: 1 1 auto; display: flex; flex-direction: column;
              justify-content: center; }
.cover .wordmark { font-family: "Noto Sans", sans-serif; font-size: 50pt; font-weight: 700;
                   letter-spacing: -1.6pt; line-height: 1; }
.cover .script { font-family: "Noto Serif Ethiopic", serif; font-size: 19pt; color: #43484f;
                 margin-top: 9pt; letter-spacing: 1pt; }
.cover .subtitle { font-family: "Noto Sans", sans-serif; font-size: 15.5pt; line-height: 1.3;
                   margin-top: 20pt; max-width: 152mm; font-weight: 500; }
.cover .kind { font-family: "Noto Sans", sans-serif; font-size: 9.6pt; letter-spacing: 1.9pt;
               text-transform: uppercase; color: #6c7079; margin-top: 21pt; font-weight: 600; }
.cover .meta { font-family: "Noto Sans", sans-serif; font-size: 9.4pt; }
.cover .meta table { font-size: 9.4pt; width: auto; }
.cover .meta th { background: none; border: none; padding: 1.2pt 16pt 1.2pt 0;
                  color: #6c7079; font-weight: 600; white-space: nowrap; }
.cover .meta td { border: none; padding: 1.2pt 0; }
.cover .note { font-size: 8.3pt; color: #43484f; margin-top: 15pt; max-width: 152mm;
               font-family: "Noto Sans", sans-serif; line-height: 1.45; text-align: left; }

.toc { font-family: "Noto Sans", sans-serif; font-size: 9.4pt; }
.toc div { display: flex; align-items: baseline; margin-bottom: 2.6pt; }
.toc .t { flex: 0 1 auto; }
.toc .d { flex: 1 1 auto; border-bottom: 0.5pt dotted #b6bac2; margin: 0 4pt 2.5pt 4pt;
          min-width: 10pt; }
.toc .p { flex: 0 0 auto; color: #43484f; font-variant-numeric: tabular-nums; }
.toc .l0 { font-weight: 650; margin-top: 8pt; }
.toc .l1 { padding-left: 13pt; }
.toc .l2 { padding-left: 26pt; color: #43484f; }
.lof { font-family: "Noto Sans", sans-serif; font-size: 8.7pt; }
.lof div { display: flex; align-items: baseline; margin-bottom: 2.6pt; }
.lof .t { flex: 1 1 auto; }
.lof .p { flex: 0 0 auto; color: #43484f; padding-left: 8pt; }
.callout { border: 0.5pt solid #c9ced8; border-left: 2.4pt solid #16181d; padding: 7pt 9pt;
           margin: 0 0 10pt 0; font-size: 9.6pt; background: #fafbfc;
           page-break-inside: avoid; }
.callout .lbl { font-family: "Noto Sans", sans-serif; font-size: 8.1pt; font-weight: 700;
                letter-spacing: 1.1pt; text-transform: uppercase; color: #6c7079;
                display: block; margin-bottom: 3pt; }
.eth { font-family: "Noto Serif Ethiopic", serif; }
"""

WORD_CSS = """
@page { size: A4; margin: 20mm 20mm 22mm 24mm; }
h1#list-of-tbl { page-break-before: auto; margin-top: 22pt; }
h1 { page-break-before: auto; margin-top: 26pt; page-break-after: avoid; }
h1#contents, h1#list-of-fig, div.lof + h1, h1[id^="references"] { page-break-before: always; margin-top: 0; }
h1 + h2, h1 + p { page-break-before: avoid; }
body, h1, h2, h3, h4, .sans, table, figcaption, .tcap, .toc, .lof, .cover * {
  font-family: "Liberation Serif", "Times New Roman", "Noto Serif Ethiopic", serif;
}
body { font-size: 10.5pt; line-height: 1.28; color: #000; }
p { margin-bottom: 6pt; }
code, pre { font-family: "Liberation Mono", "Courier New", monospace; }
code { background: none; padding: 0; font-size: 9.6pt; }
h1 { text-align: center; text-transform: uppercase; font-size: 14pt; border: none;
     padding: 0; margin: 0 0 16pt 0; letter-spacing: 0; }
h1 .num { font-size: 14pt; letter-spacing: 0; color: #000; font-weight: 700;
          margin-bottom: 6pt; }
h2 { font-size: 12pt; margin: 14pt 0 5pt 0; }
h3 { font-size: 11pt; margin: 10pt 0 4pt 0; }
h2 .num, h3 .num, h4 .num { color: #000; margin-right: 8pt; }
table { font-size: 9.4pt; margin: 0 0 11pt 0; text-align: left; line-height: 1.22;
        table-layout: auto; }
th, td { overflow-wrap: break-word; }
th, td { border: 0.75pt solid #000; padding: 2.6pt 4.5pt; }
th { background: #fff; border-bottom: 0.75pt solid #000; font-weight: 700; }
tr.alt td { background: #fff; }
.tcap { font-size: 10.5pt; color: #000; margin: 8pt 0 4pt 0; text-align: left;
        page-break-after: avoid; }
figcaption { font-size: 10.5pt; color: #000; text-align: center; }
.tcap b, figcaption b { font-weight: 700; }
blockquote { background: none; border: 0.75pt solid #000; }
.toc, .lof { font-size: 11pt; }
.toc .l0 { font-weight: 700; }
.toc .l2, .toc .p, .lof .p { color: #000; }
.cover { text-align: center; align-items: center; height: 250mm; }
.cover .uni, .cover .dept, .cover .wordmark, .cover .subtitle, .cover .kind, .cover .meta,
.cover .meta table, .cover .note { font-family: "Liberation Serif", "Times New Roman", serif; }
.cover .uni { font-size: 16pt; font-weight: 700; text-transform: uppercase; }
.cover .dept { font-size: 12pt; color: #000; margin-top: 6pt; }
.cover .rule { display: none; }
.cover .wordmark { font-size: 30pt; font-weight: 700; letter-spacing: 0; }
.cover .script { font-size: 16pt; color: #000; }
.cover .subtitle { font-size: 16pt; font-weight: 700; max-width: 150mm; margin: 18pt auto 0; }
.cover .kind { font-size: 12pt; letter-spacing: 1pt; color: #000; }
.cover .meta { font-size: 11.5pt; }
.cover .meta table { font-size: 11.5pt; margin: 0 auto; }
.cover .meta th { color: #000; font-weight: 700; text-align: right; }
.cover .meta td { text-align: left; }
.cover .meta th, .cover .meta td { border: none; }
.cover .note { font-size: 10pt; color: #000; margin: 14pt auto 0; text-align: center; }
"""

CHAPTER_WORDS = ["ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
                 "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
                 "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY"]

HTML_SHELL = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head><body>
{body}
</body></html>"""

# --------------------------------------------------------------------------- #
# inline math
# --------------------------------------------------------------------------- #

GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ",
    "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ",
    "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ",
    "psi": "ψ", "omega": "ω", "Delta": "Δ", "Sigma": "Σ",
    "Theta": "Θ", "Omega": "Ω", "Pi": "Π", "Phi": "Φ",
    "Gamma": "Γ", "Lambda": "Λ",
}
SYMBOLS = {
    "times": "×", "cdot": "·", "approx": "≈", "leq": "≤",
    "geq": "≥", "neq": "≠", "to": "→", "rightarrow": "→",
    "leftarrow": "←", "leftrightarrow": "↔", "in": "∈",
    "notin": "∉", "subset": "⊂", "ll": "≪", "gg": "≫",
    "infty": "∞", "sum": "∑", "prod": "∏", "mid": "∣",
    "ast": "∗", "top": "⊤", "sqrt": "√", "partial": "∂",
    "nabla": "∇", "forall": "∀", "exists": "∃",
    "emptyset": "∅", "pm": "±", "circ": "∘", "ldots": "…",
    "dots": "…", "cdots": "⋯", "langle": "⟨", "rangle": "⟩",
    "ell": "ℓ", "prime": "′", "propto": "∝", "equiv": "≡",
    "cup": "∪", "cap": "∩", "oplus": "⊕", "sim": "∼",
    "simeq": "≃", "perp": "⊥", "angle": "∠",
}
# accents: the braced argument followed by a combining mark
ACCENTS = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303",
           "vec": "\u20d7", "dot": "\u0307", "check": "\u030c"}
UPRIGHT = {"mathrm", "text", "mathbb", "mathcal", "operatorname", "mathsf",
           "texttt", "mathtt", "textsf", "textbf", "mathbf"}
SPACERS = {"quad", "qquad"}


def _braced(text: str, i: int) -> tuple[str, int]:
    while i < len(text) and text[i] != "{":
        i += 1
    if i >= len(text):
        return "", i
    depth = 0
    start = i + 1
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], i


def inline_math(text: str) -> str:
    """Render a short LaTeX fragment as HTML. Display equations use matplotlib."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+)", text[i:])
            if not m:
                i += 2
                continue
            name = m.group(1)
            i += m.end()
            if name in GREEK:
                out.append(f'<span class="up">{GREEK[name]}</span>')
            elif name in SYMBOLS:
                out.append(f'<span class="up">{SYMBOLS[name]}</span>')
            elif name in UPRIGHT:
                body, i = _braced(text, i)
                for esc in ("_", "&", "%", "#", "{", "}"):
                    body = body.replace("\\" + esc, esc)
                out.append(f'<span class="up">{escape(body)}</span>')
            elif name in ACCENTS:
                body, i = _braced(text, i)
                out.append(inline_math(body) + ACCENTS[name])
            elif name in SPACERS:
                out.append("&nbsp;&nbsp;")
            elif name in {"left", "right"}:
                pass
            else:
                out.append(f'<span class="up">{escape(name)}</span>')
            continue
        if ch in "_^":
            tag = "sub" if ch == "_" else "sup"
            i += 1
            if i < n and text[i] == "{":
                body, i = _braced(text, i)
            elif i < n:
                body, i = text[i], i + 1
            else:
                body = ""
            out.append(f"<{tag}>{inline_math(body)}</{tag}>")
            continue
        if ch in "{}":
            i += 1
            continue
        out.append(escape(ch))
        i += 1
    return f'<span class="im">{"".join(out)}</span>'


# matplotlib's mathtext is not LaTeX: these macros have no implementation there.
MATHTEXT_DROP = re.compile(r"\\(?:bigg?l|bigg?r|Bigg?l|Bigg?r|bigg?|Bigg?)(?=[\\({\[|.])")


def for_mathtext(latex: str) -> str:
    out = MATHTEXT_DROP.sub("", latex)
    return out.replace("\\texttt{", "\\mathtt{")


def display_equation(latex: str) -> str:
    """Render a display equation to a cached transparent PNG, as a data URI."""
    latex = for_mathtext(latex)
    EQCACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(latex.encode()).hexdigest()[:20]
    png = EQCACHE / f"{digest}.png"
    if not png.exists():
        import matplotlib

        matplotlib.use("agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=12)
        try:
            fig.savefig(png, dpi=360, bbox_inches="tight", pad_inches=0.03, transparent=True)
        except ValueError as exc:
            plt.close(fig)
            print(f"  ! equation will not parse: {latex}\n    {exc}", file=sys.stderr)
            fig = plt.figure(figsize=(0.01, 0.01))
            fig.text(0, 0, latex, fontsize=11, family="monospace", color="#b00000")
            fig.savefig(png, dpi=360, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
    raw = png.read_bytes()
    width_px = int.from_bytes(raw[16:20], "big")
    width_pt = width_px * 72.0 / 360.0
    data = base64.b64encode(raw).decode()
    return (
        f'<img src="data:image/png;base64,{data}" alt="{escape(latex)}" '
        f'style="width:{width_pt:.1f}pt">'
    )


# --------------------------------------------------------------------------- #
# diagrams
# --------------------------------------------------------------------------- #


def inline_svg(path: Path, width: str) -> str:
    if not path.exists():
        return f'<div style="color:#b00">[missing diagram: {escape(str(path))}]</div>'
    if path.suffix == ".dot":
        svg = subprocess.run(
            ["dot", "-Tsvg", str(path)], capture_output=True, text=True, check=True
        ).stdout
    else:
        svg = path.read_text(encoding="utf-8")
    svg = re.sub(r"<\?xml.*?\?>", "", svg, flags=re.S)
    svg = re.sub(r"<!DOCTYPE.*?>", "", svg, flags=re.S)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    svg = svg.strip()
    box = re.search(r'viewBox="\s*([\d.eE+-]+)[ ,]+([\d.eE+-]+)[ ,]+([\d.eE+-]+)[ ,]+([\d.eE+-]+)"', svg)
    svg = re.sub(r'(<svg[^>]*?)\swidth="[^"]*"', r"\1", svg, count=1)
    svg = re.sub(r'(<svg[^>]*?)\sheight="[^"]*"', r"\1", svg, count=1)
    if box:
        w, h = float(box.group(3)), float(box.group(4))
        style = f"width:{width};height:auto;max-height:210mm;aspect-ratio:{w:.3f}/{h:.3f}"
    else:
        style = f"width:{width};height:auto"
    return svg.replace("<svg", f'<svg style="{style}"', 1)


# --------------------------------------------------------------------------- #
# source model
# --------------------------------------------------------------------------- #


@dataclass
class Ref:
    kind: str
    label: str
    number: str
    caption: str
    anchor: str
    marker: str = ""


@dataclass
class Heading:
    level: int
    number: str
    text: str
    anchor: str
    marker: str


def split_blocks(text: str) -> list[list[str]]:
    """Split source into blocks, keeping fenced code together."""
    blocks: list[list[str]] = []
    cur: list[str] = []
    in_code = False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
            cur.append(line)
            if not in_code:
                blocks.append(cur)
                cur = []
            continue
        if in_code:
            cur.append(line)
            continue
        if not line.strip():
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append(cur)
    return blocks


def short_caption(caption: str) -> str:
    """The first sentence of a caption, for the list of figures or tables."""
    first = caption.split(". ")[0].rstrip(".")
    return first if len(first) <= 118 else first[:115].rstrip() + "..."


def is_table(block: list[str]) -> bool:
    return (
        len(block) >= 2
        and block[0].lstrip().startswith("|")
        and re.match(r"^\s*\|[\s:|-]+\|\s*$", block[1]) is not None
    )


def directive(line: str) -> tuple[str, list[str]] | None:
    if not line.startswith("@@"):
        return None
    name, _, rest = line[2:].partition(" ")
    return name, [a.strip() for a in rest.split("|")]


class Document:
    """One PDF: cover, front matter, contents, numbered chapters, lettered appendices."""

    def __init__(self, spec: DocSpec) -> None:
        self.spec = spec
        self.refs: dict[str, Ref] = {}
        self.fig_order: list[Ref] = []
        self.tbl_order: list[Ref] = []
        self.headings: list[Heading] = []
        self.chapter = ""
        self.counters = {"fig": 0, "tbl": 0, "eq": 0}
        self.sub = [0, 0]
        self.marker_n = 0
        self.anchors: set[str] = set()
        self.cap_sep = ":" if spec.word else ""

    # -- sequencing -------------------------------------------------------- #

    def numbered_files(self) -> list[tuple[str, Path]]:
        """Chapter number or appendix letter per source file, skipping ones not written yet."""
        body = [n for n in self.spec.body if (SRC / n).exists()]
        appx = [n for n in self.spec.appendix if (SRC / n).exists()]
        out = [(str(i), SRC / n) for i, n in enumerate(body, start=1)]
        out += [(chr(ord("A") + i), SRC / n) for i, n in enumerate(appx)]
        return out

    def prescan(self) -> None:
        """Assign every figure, table and equation its number before rendering."""
        for chapter, path in self.numbered_files():
            self.chapter = chapter
            self.counters = {"fig": 0, "tbl": 0, "eq": 0}
            for line in path.read_text(encoding="utf-8").split("\n"):
                d = directive(line)
                if d and d[0] in {"fig", "tbl", "eq"}:
                    caption = d[1][1] if len(d[1]) > 1 else ""
                    self.register(d[0], d[1][0], caption)

    def register(self, kind: str, label: str, caption: str) -> Ref:
        self.counters[kind] += 1
        number = f"{self.chapter}.{self.counters[kind]}"
        anchor = f"{kind}-{number.replace('.', '-')}"
        ref = Ref(kind, label, number, caption, anchor)
        self.refs[f"{kind}:{label}"] = ref
        if kind == "fig":
            self.fig_order.append(ref)
        elif kind == "tbl":
            self.tbl_order.append(ref)
        return ref

    def marker(self) -> str:
        self.marker_n += 1
        return f"QBM{self.marker_n:04d}"

    def anchor(self, text: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:46] or "s"
        name, k = base, 2
        while name in self.anchors:
            name, k = f"{base}-{k}", k + 1
        self.anchors.add(name)
        return name

    # -- inline ------------------------------------------------------------ #

    TOKEN = re.compile(
        r"(`[^`]+`)|(\$[^$]+\$)|(\*\*.+?\*\*)|(\*[^*\s][^*]*\*)"
        r"|(\{\{[a-z]+:[A-Za-z0-9_.-]+\}\})"
        r"|(\[[^\]]+\]\(#[A-Za-z0-9_-]+\))"
    )

    def spans(self, text: str) -> str:
        parts: list[str] = []
        pos = 0
        for m in self.TOKEN.finditer(text):
            parts.append(escape(text[pos : m.start()]))
            pos = m.end()
            raw = m.group(0)
            if raw.startswith("`"):
                parts.append(f"<code>{escape(raw[1:-1])}</code>")
            elif raw.startswith("$"):
                parts.append(inline_math(raw[1:-1]))
            elif raw.startswith("**"):
                parts.append(f"<strong>{self.spans(raw[2:-2])}</strong>")
            elif raw.startswith("*"):
                parts.append(f"<em>{self.spans(raw[1:-1])}</em>")
            elif raw.startswith("{{"):
                parts.append(self.resolve(raw[2:-2]))
            else:
                mm = re.match(r"\[([^\]]+)\]\((#[A-Za-z0-9_-]+)\)", raw)
                if mm:
                    parts.append(f'<a href="{mm.group(2)}">{self.spans(mm.group(1))}</a>')
        parts.append(escape(text[pos:]))
        return "".join(parts)

    def resolve(self, key: str) -> str:
        kind, _, _label = key.partition(":")
        ref = self.refs.get(key)
        if ref is None:
            return f'<span style="color:#b00">[?{escape(key)}]</span>'
        if kind == "eq":
            return f'<a href="#{ref.anchor}">({ref.number})</a>'
        word = "Figure" if kind == "fig" else "Table"
        return f'<a href="#{ref.anchor}">{word}&nbsp;{ref.number}</a>'

    # -- block rendering --------------------------------------------------- #

    def render_file(self, path: Path, chapter: str, *, numbered: bool, first: bool) -> str:
        self.chapter = chapter
        self.counters = {"fig": 0, "tbl": 0, "eq": 0}
        self.sub = [0, 0]
        blocks = split_blocks(path.read_text(encoding="utf-8"))
        out: list[str] = []
        pending: Ref | None = None
        i = 0
        is_first = first
        while i < len(blocks):
            block = blocks[i]
            line = block[0]
            d = directive(line)
            if d:
                name, args = d
                if name == "fig":
                    out.append(self.figure(args))
                elif name == "tbl":
                    self.counters["tbl"] += 1
                    ref = self.refs[f"tbl:{args[0]}"]
                    # the table may follow in the same block (no blank line) or the next
                    if len(block) > 1 and is_table(block[1:]):
                        out.append(self.table(block[1:], ref))
                    else:
                        pending = ref
                elif name == "eq":
                    # the $$ body may follow in the same block (no blank line) or the next
                    if len(block) > 1:
                        out.append(self.equation(args[0], block[1:]))
                        i += 1
                    else:
                        nxt = blocks[i + 1] if i + 1 < len(blocks) else []
                        out.append(self.equation(args[0], nxt))
                        i += 2
                    continue
                elif name == "pagebreak":
                    out.append('<div style="page-break-after:always"></div>')
                elif name == "raw":
                    out.append(" ".join(block)[len("@@raw ") :])
                i += 1
                continue
            if is_table(block):
                out.append(self.table(block, pending))
                pending = None
                i += 1
                continue
            if line.startswith("```"):
                end = -1 if block[-1].startswith("```") and len(block) > 1 else None
                code = "\n".join(block[1:end])
                out.append(f"<pre><code>{escape(code)}</code></pre>")
                i += 1
                continue
            if line.startswith("#"):
                out.append(self.heading(block[0], numbered=numbered, first=is_first))
                is_first = False
                i += 1
                continue
            if line.startswith(">"):
                inner = " ".join(b.lstrip(">").strip() for b in block)
                out.append(f"<blockquote><p>{self.spans(inner)}</p></blockquote>")
                i += 1
                continue
            if line.startswith("!! "):
                joined = " ".join(b.removeprefix("!! ").strip() for b in block)
                label, _, rest = joined.partition(" :: ")
                out.append(
                    f'<div class="callout"><span class="lbl">{escape(label)}</span>'
                    f"{self.spans(rest)}</div>"
                )
                i += 1
                continue
            if re.match(r"^([-*]|\d+\.) ", line):
                out.append(self.list_block(block))
                i += 1
                continue
            out.append(f"<p>{self.spans(' '.join(b.strip() for b in block))}</p>")
            i += 1
        return "\n".join(out)

    def heading(self, line: str, *, numbered: bool, first: bool) -> str:
        hashes = len(line) - len(line.lstrip("#"))
        text = line[hashes:].strip()
        marker = self.marker()
        anchor = self.anchor(text)
        number = ""
        if numbered:
            if hashes == 1:
                number = self.chapter
                self.sub = [0, 0]
            elif hashes == 2:
                self.sub[0] += 1
                self.sub[1] = 0
                number = f"{self.chapter}.{self.sub[0]}"
            elif hashes == 3:
                self.sub[1] += 1
                number = f"{self.chapter}.{self.sub[0]}.{self.sub[1]}"
        self.headings.append(Heading(hashes, number, text, anchor, marker))
        mark = f'<span class="{{pm}}">{marker}</span>'
        if hashes == 1:
            label = ""
            if number:
                word = "Chapter" if number.isdigit() else "Appendix"
                shown = number
                if self.spec.word and number.isdigit():
                    word, shown = "CHAPTER", CHAPTER_WORDS[int(number) - 1]
                label = f'<span class="num">{word} {shown}</span>'
            cls = ' class="nobreak"' if first else ""
            return f'<h1 id="{anchor}"{cls}>{mark}{label}{self.spans(text)}</h1>'
        num = f'<span class="num">{number}</span>' if number else ""
        return f'<h{hashes} id="{anchor}">{mark}{num}{self.spans(text)}</h{hashes}>'

    def figure(self, args: list[str]) -> str:
        label, caption, source = args[0], args[1], args[2]
        width = args[3] if len(args) > 3 else "100%"
        self.counters["fig"] += 1
        ref = self.refs[f"fig:{label}"]
        ref.marker = self.marker()
        path = ROOT / "docs" / source if source.startswith("charts/") else DIAGRAMS / source
        svg = inline_svg(path, width)
        mark = f'<span class="{{pm}}">{ref.marker}</span>'
        return (
            f'<figure id="{ref.anchor}">{svg}'
            f"<figcaption>{mark}<b>Figure {ref.number}{self.cap_sep}</b>&nbsp;"
            f"{self.spans(caption)}</figcaption></figure>"
        )

    def equation(self, label: str, block: list[str]) -> str:
        self.counters["eq"] += 1
        ref = self.refs[f"eq:{label}"]
        latex = " ".join(b.strip() for b in block).strip()
        latex = latex.removeprefix("$$").removesuffix("$$").strip()
        return (
            f'<div class="eqblock" id="{ref.anchor}"><span class="eqpad"></span>'
            f'<span class="eqimg">{display_equation(latex)}</span>'
            f'<span class="eqnum">({ref.number})</span></div>'
        )

    def table(self, block: list[str], ref: Ref | None) -> str:
        rows = [row.strip().strip("|").split("|") for row in block]
        aligns = []
        for cell in rows[1]:
            c = cell.strip()
            aligns.append("c" if c.startswith(":") and c.endswith(":") else
                          "r" if c.endswith(":") else "")
        caption = ""
        if ref is not None:
            ref.marker = self.marker()
            mark = f'<span class="{{pm}}">{ref.marker}</span>'
            caption = (
                f'<div class="tcap" id="{ref.anchor}">{mark}<b>Table {ref.number}'
                f"{self.cap_sep}</b>&nbsp;{self.spans(ref.caption)}</div>"
            )
        out = ["<table><thead><tr>"]
        for j, cell in enumerate(rows[0]):
            cls = f' class="{aligns[j]}"' if j < len(aligns) and aligns[j] else ""
            out.append(f"<th{cls}>{self.spans(cell.strip())}</th>")
        out.append("</tr></thead><tbody>")
        for k, row in enumerate(rows[2:]):
            alt = ' class="alt"' if k % 2 else ""
            out.append(f"<tr{alt}>")
            for j, cell in enumerate(row):
                cls = f' class="{aligns[j]}"' if j < len(aligns) and aligns[j] else ""
                out.append(f"<td{cls}>{self.spans(cell.strip())}</td>")
            out.append("</tr>")
        out.append("</tbody></table>")
        # report convention: table captions above the table, figure captions below
        if self.spec.word:
            return caption + "".join(out)
        return "".join(out) + caption

    ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")

    def list_block(self, block: list[str]) -> str:
        """A line without a bullet marker continues the item above it, never nests."""
        items: list[tuple[int, str]] = []
        for raw in block:
            m = self.ITEM.match(raw)
            if m:
                items.append((len(m.group(1)) // 2, m.group(3).strip()))
            elif items:
                items[-1] = (items[-1][0], f"{items[-1][1]} {raw.strip()}")
            else:
                items.append((0, raw.strip()))
        tag = "ol" if re.match(r"^\s*\d+\. ", block[0]) else "ul"
        out = [f"<{tag}>"]
        depth = 0
        for level, content in items:
            while level > depth:
                out.append(f"<{tag}>")
                depth += 1
            while level < depth:
                out.append(f"</{tag}>")
                depth -= 1
            out.append(f"<li>{self.spans(content)}</li>")
        while depth > 0:
            out.append(f"</{tag}>")
            depth -= 1
        out.append(f"</{tag}>")
        return "".join(out)

    # -- assembly ---------------------------------------------------------- #

    def cover(self) -> str:
        rows = [
            ("University", escape(UNIVERSITY)),
            ("Course", escape(COURSE)),
            ("Group", escape(GROUP)),
            (
                "Language pair",
                "Amharic <code>amh_Ethi</code> &#8596; Afaan Oromoo <code>gaz_Latn</code>",
            ),
            ("Document", escape(self.spec.kind)),
            (
                "Repository state",
                self.spec.repo_state,
            ),
            ("Compiled", self.spec.compiled),
        ]
        meta = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        return f"""
<div class="cover">
  <div>
    <div class="uni">{escape(UNIVERSITY)}</div>
    <div class="dept">School of Electrical Engineering and Computing &middot;
      {escape(COURSE)} &middot; {escape(GROUP)}</div>
    <div class="rule"></div>
  </div>
  <div class="mid">
    <div class="wordmark">FidelQubee</div>
    <div class="script">&#4936;&#4853;&#4621; &nbsp;&middot;&nbsp; Qubee</div>
    <div class="subtitle">{escape(self.spec.subtitle)}</div>
    <div class="kind">{escape(self.spec.kind)}</div>
  </div>
  <div class="meta"><table>{meta}</table>
    <div class="note">Every quantitative statement in this document is either a measurement
    produced by a named command in this repository, or is labelled as an estimate, a plan or
    a target. No training run, corpus size, benchmark score or citation is invented. Where an
    activity is still in execution, the status is stated in the same sentence as the number.
    </div>
  </div>
</div>"""

    def contents(self) -> str:
        out = ['<h1 id="contents">Contents</h1>', '<div class="toc">']
        for h in self.headings:
            if h.level > 3:
                continue
            num = f"{h.number} " if h.number else ""
            out.append(
                f'<div class="l{h.level - 1}"><span class="t">'
                f'<a href="#{h.anchor}">{num}{self.spans(h.text)}</a></span>'
                f'<span class="d"></span><span class="p">@@PG:{h.marker}@@</span></div>'
            )
        out.append("</div>")
        for kind, title, items in (
            ("fig", "List of Figures", self.fig_order),
            ("tbl", "List of Tables", self.tbl_order),
        ):
            if not items:
                continue
            word = "Figure" if kind == "fig" else "Table"
            out.append(f'<h1 id="list-of-{kind}">{title}</h1><div class="lof">')
            for ref in items:
                out.append(
                    f'<div><span class="t"><a href="#{ref.anchor}">{word} {ref.number}'
                    f"</a>&nbsp;&nbsp;{self.spans(short_caption(ref.caption))}</span>"
                    f'<span class="p">@@PG:{ref.marker}@@</span></div>'
                )
            out.append("</div>")
        return "\n".join(out)

    def html(self) -> str:
        self.prescan()
        front = [
            self.render_file(SRC / name, "", numbered=False, first=(i == 0))
            for i, name in enumerate(n for n in self.spec.front if (SRC / n).exists())
        ]
        body = [
            self.render_file(path, chapter, numbered=True, first=False)
            for chapter, path in self.numbered_files()
        ]
        css = CSS + WORD_CSS if self.spec.word else CSS
        return HTML_SHELL.format(
            title=escape(f"FidelQubee — {self.spec.kind}"),
            css=css,
            body="\n".join([self.cover(), *front, self.contents(), *body]),
        )


# --------------------------------------------------------------------------- #
# PDF rendering
# --------------------------------------------------------------------------- #


def render_pdf(html: str, out_pdf: Path, tag: str) -> None:
    if not CHROMIUM:
        raise SystemExit("chromium not found")
    BUILD.mkdir(parents=True, exist_ok=True)
    src = BUILD / f"{tag}.html"
    src.write_text(html, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="fq-chrome-") as profile:
        subprocess.run(
            [
                CHROMIUM,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--no-first-run",
                "--disable-extensions",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--generate-pdf-document-outline",
                f"--print-to-pdf={out_pdf}",
                src.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=1800,
        )


def pdf_info(pdf: Path) -> tuple[int, float, float]:
    info = subprocess.run(
        ["pdfinfo", str(pdf)], capture_output=True, text=True, check=True
    ).stdout
    pages = re.search(r"^Pages:\s+(\d+)", info, re.M)
    size = re.search(r"^Page size:\s+([\d.]+) x ([\d.]+)", info, re.M)
    if not pages or not size:
        raise SystemExit(f"cannot read pdfinfo for {pdf}")
    return int(pages.group(1)), float(size.group(1)), float(size.group(2))


def marker_pages(pdf: Path) -> dict[str, int]:
    raw = subprocess.run(
        ["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout
    found: dict[str, int] = {}
    for n, text in enumerate(raw.split("\f"), start=1):
        for marker in re.findall(r"QBM\d{4}", text):
            found.setdefault(marker, n)
    return found


ROMAN = [
    (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
    (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
]


def roman(n: int) -> str:
    out: list[str] = []
    for value, sym in ROMAN:
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)


def page_labels(total: int, body_start: int) -> list[str]:
    labels = []
    for p in range(1, total + 1):
        if p == 1:
            labels.append("")
        elif p < body_start:
            labels.append(roman(p - 1))
        else:
            labels.append(str(p - body_start + 1))
    return labels


def stamp(pdf: Path, labels: list[str], headers: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    _, w_pt, h_pt = pdf_info(pdf)
    w_mm, h_mm = w_pt / 72.0 * 25.4, h_pt / 72.0 * 25.4
    overlay = BUILD / f"{out.stem}-overlay.pdf"
    with PdfPages(overlay) as pp:
        for i, label in enumerate(labels):
            fig = plt.figure(figsize=(w_pt / 72.0, h_pt / 72.0))
            if label:
                fig.text(
                    0.5, 13.5 / h_mm, label, ha="center", va="center",
                    fontsize=8.6, color="#43484f", family="serif",
                )
            head = headers[i] if i < len(headers) else ""
            if head:
                fig.text(
                    1 - 19.0 / w_mm, 1 - 11.5 / h_mm, head, ha="right", va="center",
                    fontsize=7.0, color="#8a919e", family="sans-serif",
                )
                fig.text(
                    19.0 / w_mm, 1 - 11.5 / h_mm, "FidelQubee", ha="left", va="center",
                    fontsize=7.0, color="#8a919e", family="sans-serif",
                )
            pp.savefig(fig, transparent=True)
            plt.close(fig)
    subprocess.run(
        ["qpdf", str(pdf), "--overlay", str(overlay), "--", str(out)], check=True
    )


def running_headers(
    doc: Document, pages: dict[str, int], total: int, body_start: int
) -> list[str]:
    headers = [""] * total
    starts = sorted(
        (pages[h.marker], h) for h in doc.headings if h.level == 1 and h.marker in pages
    )
    for idx, (start, h) in enumerate(starts):
        end = starts[idx + 1][0] - 1 if idx + 1 < len(starts) else total
        prefix = ""
        if h.number:
            prefix = (
                f"Chapter {h.number} · " if h.number.isdigit()
                else f"Appendix {h.number} · "
            )
        for p in range(start, end + 1):
            if body_start <= p <= total:
                headers[p - 1] = f"{prefix}{h.text}"
    return headers


def build(spec: DocSpec) -> tuple[Path, int]:
    doc = Document(spec)
    raw = doc.html()

    probe = re.sub(r"@@PG:QBM\d{4}@@", "000", raw).replace("{pm}", "pm-show")
    probe_pdf = BUILD / f"{spec.key}-probe.pdf"
    render_pdf(probe, probe_pdf, f"{spec.key}-probe")
    total, _, _ = pdf_info(probe_pdf)
    pages = marker_pages(probe_pdf)

    first_chapter = next((h for h in doc.headings if h.level == 1 and h.number == "1"), None)
    body_start = pages.get(first_chapter.marker, 2) if first_chapter else 2
    labels = page_labels(total, body_start)

    def label_for(marker: str) -> str:
        page = pages.get(marker)
        return labels[page - 1] if page else "?"

    final = re.sub(
        r"@@PG:(QBM\d{4})@@", lambda m: label_for(m.group(1)), raw
    ).replace("{pm}", "pm-hide")
    unstamped = BUILD / f"{spec.key}-unstamped.pdf"
    render_pdf(final, unstamped, spec.key)
    final_total, _, _ = pdf_info(unstamped)
    if final_total != total:
        print(
            f"  ! page count moved between passes: probe {total}, final {final_total}; "
            "contents page numbers may be off",
            file=sys.stderr,
        )
    headers = running_headers(doc, pages, final_total, body_start)
    labels = page_labels(final_total, body_start)
    out = HERE / spec.out
    stamp(unstamped, labels, headers, out)
    missing = sorted(
        h.text for h in doc.headings if h.level <= 3 and h.marker not in pages
    )
    if missing:
        print(f"  ! no page found for {len(missing)} headings: {missing[:4]}", file=sys.stderr)
    return out, final_total


def main() -> int:
    wanted = sys.argv[1:]
    specs = [d for d in DOCS if not wanted or d.key in wanted]
    if not specs:
        print(f"no such document; known keys: {[d.key for d in DOCS]}", file=sys.stderr)
        return 2
    for spec in specs:
        print(f"building {spec.out} ...")
        out, pages = build(spec)
        size = out.stat().st_size // 1024
        print(f"  {out.relative_to(ROOT)} — {pages} pages, {size} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
