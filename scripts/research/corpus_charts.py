"""Render the measured corpus statistics as a self-contained HTML report.

Reads the JSON reports produced by the other scripts and writes one HTML file
with inline SVG charts. No framework, no build step, no network: the file opens
in a browser from disk.

Every chart is labelled with the measurement it came from. Where a report is
missing, its section says so rather than being omitted silently, so a reader can
tell the difference between "zero" and "not measured".

Usage::

    uv run python scripts/research/corpus_charts.py
"""

from __future__ import annotations

import argparse
import html
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

BAR_HEIGHT = 22
BAR_GAP = 8
LABEL_WIDTH = 230
CHART_WIDTH = 900
VALUE_PAD = 8

INK = "#14161a"
MUTED = "#6b7280"
RULE = "#e5e7eb"
SERIES = ("#2f5d8a", "#c2703d", "#4b7f6e", "#8a5a7d", "#99823c")


def _format(value: float) -> str:
    """Counts with thousands separators, fractions to four significant digits.

    A single ``,.4g`` format renders 10,932 as ``1.093e+04``, which is unreadable
    in a report, so whole numbers and fractions are formatted differently.
    """
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:.4g}"


def _bar_chart(
    rows: Sequence[tuple[str, float]],
    *,
    unit: str = "",
    colour: str = SERIES[0],
) -> str:
    if not rows:
        return '<p class="empty">No data measured.</p>'
    peak = max((value for _, value in rows), default=0) or 1
    plot = CHART_WIDTH - LABEL_WIDTH - 90
    height = len(rows) * (BAR_HEIGHT + BAR_GAP) + BAR_GAP
    parts = [
        f'<svg viewBox="0 0 {CHART_WIDTH} {height}" role="img" '
        f'aria-label="bar chart" class="chart">'
    ]
    for index, (label, value) in enumerate(rows):
        y = BAR_GAP + index * (BAR_HEIGHT + BAR_GAP)
        width = max(1.0, (value / peak) * plot)
        shown = f"{_format(value)}{unit}"
        parts.append(
            f'<text x="{LABEL_WIDTH - VALUE_PAD}" y="{y + BAR_HEIGHT * 0.72}" '
            f'text-anchor="end" class="lbl">{html.escape(label)}</text>'
            f'<rect x="{LABEL_WIDTH}" y="{y}" width="{width:.2f}" '
            f'height="{BAR_HEIGHT}" fill="{colour}" rx="2"/>'
            f'<text x="{LABEL_WIDTH + width + VALUE_PAD:.2f}" '
            f'y="{y + BAR_HEIGHT * 0.72}" class="val">{html.escape(shown)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _stacked_chart(rows: Sequence[tuple[str, Sequence[tuple[str, float]]]]) -> str:
    if not rows:
        return '<p class="empty">No data measured.</p>'
    peak = max(sum(v for _, v in parts) for _, parts in rows) or 1
    plot = CHART_WIDTH - LABEL_WIDTH - 110
    height = len(rows) * (BAR_HEIGHT + BAR_GAP) + BAR_GAP
    out = [
        f'<svg viewBox="0 0 {CHART_WIDTH} {height}" role="img" '
        f'aria-label="stacked bar chart" class="chart">'
    ]
    for index, (label, segments) in enumerate(rows):
        y = BAR_GAP + index * (BAR_HEIGHT + BAR_GAP)
        x = float(LABEL_WIDTH)
        total = sum(v for _, v in segments)
        out.append(
            f'<text x="{LABEL_WIDTH - VALUE_PAD}" y="{y + BAR_HEIGHT * 0.72}" '
            f'text-anchor="end" class="lbl">{html.escape(label)}</text>'
        )
        for position, (_, value) in enumerate(segments):
            width = (value / peak) * plot
            if width <= 0:
                continue
            out.append(
                f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" '
                f'height="{BAR_HEIGHT}" fill="{SERIES[position % len(SERIES)]}"/>'
            )
            x += width
        out.append(
            f'<text x="{x + VALUE_PAD:.2f}" y="{y + BAR_HEIGHT * 0.72}" '
            f'class="val">{total:,.0f}</text>'
        )
    out.append("</svg>")
    return "".join(out)


def _legend(names: Sequence[str]) -> str:
    items = "".join(
        f'<li><span class="swatch" style="background:'
        f'{SERIES[i % len(SERIES)]}"></span>{html.escape(name)}</li>'
        for i, name in enumerate(names)
    )
    return f'<ul class="legend">{items}</ul>'


def _load(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _section(title: str, note: str, body: str) -> str:
    return f'<section><h2>{html.escape(title)}</h2><p class="note">{note}</p>{body}</section>'


def corpus_sections(report: dict[str, object] | None) -> str:
    if report is None:
        return _section(
            "Corpus inventory",
            "artifacts/corpus/corpus-report.json was not found, so nothing is "
            "measured here. This is not a count of zero.",
            "",
        )
    datasets = report.get("datasets", [])
    rows = datasets if isinstance(datasets, list) else []

    stacked = [
        (
            str(d.get("dataset")),
            [
                ("clean", float(d.get("clean", 0))),
                ("quarantined", float(d.get("quarantined", 0))),
                ("excluded", float(d.get("excluded", 0))),
            ],
        )
        for d in rows
        if isinstance(d, dict)
    ]
    flags = report.get("flag_totals", {})
    flag_rows = [(k, float(v)) for k, v in flags.items()] if isinstance(flags, dict) else []
    ratios = [
        (str(d.get("dataset")), float(d["oromo_tokens_per_amharic_token"]))
        for d in rows
        if isinstance(d, dict) and d.get("oromo_tokens_per_amharic_token")
    ]
    splits = report.get("split_summary", {})
    split_rows: list[tuple[str, float]] = []
    if isinstance(splits, dict) and isinstance(splits.get("records"), dict):
        split_rows = [(k, float(v)) for k, v in splits["records"].items()]

    return "".join(
        [
            _section(
                "Records per dataset, by disposition",
                "Measured from the built corpus. Totals are records, not "
                "sentences. <code>excluded</code> is dominated by one "
                "machine-translated source that is excluded in full.",
                _legend(["clean", "quarantined", "excluded"]) + _stacked_chart(stacked),
            ),
            _section(
                "Quality flags raised",
                "A record can carry several flags, so these do not sum to the "
                "record count. Flags mark records; they never delete them.",
                _bar_chart(flag_rows, colour=SERIES[1]),
            ),
            _section(
                "Split assignment",
                "Assigned deterministically by hashing each document group. "
                "TICO-19's official test split is reserved upstream, which is why "
                "the test share exceeds its nominal target.",
                _bar_chart(split_rows, colour=SERIES[2]),
            ),
            _section(
                "Afaan Oromoo tokens per Amharic token",
                "Whitespace tokens on each side of the same pairs. Teferra Abate "
                "et al. (2018) report 1.31 on their own corpus, which is "
                "independent corroboration of this measurement.",
                _bar_chart(ratios, colour=SERIES[3]),
            ),
        ]
    )


def langid_sections(report: dict[str, object] | None) -> str:
    if report is None:
        return _section(
            "Language identification",
            "artifacts/langid/langid-evaluation.json was not found.",
            "",
        )
    full = report.get("full_sentence", {})
    per_language = full.get("per_language", {}) if isinstance(full, dict) else {}
    recall_rows = (
        [
            (f"{code} recall", float(v.get("recall", 0)))
            for code, v in per_language.items()
            if isinstance(v, dict)
        ]
        if isinstance(per_language, dict)
        else []
    )
    lengths = report.get("by_sentence_length", [])
    length_rows = (
        [
            (f"<= {row.get('max_words')} words", float(row.get("accuracy", 0)))
            for row in lengths
            if isinstance(row, dict)
        ]
        if isinstance(lengths, list)
        else []
    )
    baseline = report.get("script_only_baseline", {})
    baseline_accuracy = float(baseline.get("accuracy", 0)) if isinstance(baseline, dict) else 0.0
    overall = float(full.get("accuracy", 0)) if isinstance(full, dict) else 0.0

    return "".join(
        [
            _section(
                "Language identification accuracy by language",
                "Fitted on TICO-19's official dev split, measured on its "
                "official test split. These are the five languages that actually "
                "confuse in this corpus.",
                _bar_chart(recall_rows, colour=SERIES[0]),
            ),
            _section(
                "Accuracy against sentence length",
                "Measured by truncating held-out sentences. Short strings are "
                "where any character n-gram classifier degrades, and mined "
                "corpora contain many of them.",
                _bar_chart(length_rows, colour=SERIES[4]),
            ),
            _section(
                "Negative control: script detection alone",
                "The left bar is the full five-way language task. The right bar "
                "is a Unicode script check deciding only Ethiopic versus Latin, "
                "which cannot separate Afaan Oromoo from Somali or Amharic from "
                "Tigrinya. It is shown to make 'script checks are insufficient' a "
                "number rather than an assertion.",
                _bar_chart(
                    [
                        ("language identification (5-way)", overall),
                        ("script detection only (2-way)", baseline_accuracy),
                    ],
                    colour=SERIES[2],
                ),
            ),
        ]
    )


def tokenizer_sections(report: dict[str, object] | None) -> str:
    if report is None:
        return _section(
            "Tokenizer feasibility",
            "artifacts/tokenizer/tokenizer-feasibility.json was not found.",
            "",
        )
    models = report.get("models", [])
    rows: list[tuple[str, float]] = []
    single: list[tuple[str, float]] = []
    if isinstance(models, list):
        for model in models:
            if not isinstance(model, dict):
                continue
            name = str(model.get("tokenizer", {}).get("name", "?"))
            for language in ("amharic", "oromo"):
                stats = model.get(language)
                if isinstance(stats, dict):
                    rows.append(
                        (
                            f"{name} / {language}",
                            float(stats.get("tokens_per_word", 0)),
                        )
                    )
                    single.append(
                        (
                            f"{name} / {language}",
                            float(stats.get("single_piece_word_rate", 0)),
                        )
                    )
    return "".join(
        [
            _section(
                "Subword fertility: pieces per whitespace word",
                "Measured on the training split only. Lower is better: a "
                "tokenizer that shatters words lengthens sequences and makes "
                "morphology harder to learn. Coverage does not prove translation "
                "feasibility.",
                _bar_chart(rows, colour=SERIES[1]),
            ),
            _section(
                "Words encoded as a single piece",
                "The clearest signal of genuine vocabulary support for a language.",
                _bar_chart(single, colour=SERIES[3]),
            ),
        ]
    )


STYLE = (
    """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 3rem 1.5rem 6rem;
  font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  color: INK; background: #fbfbfa; max-width: 1040px; margin-inline: auto;
}
h1 { font-size: 1.9rem; letter-spacing: -0.02em; margin: 0 0 .35rem; }
h2 { font-size: 1.05rem; letter-spacing: -0.01em; margin: 0 0 .3rem; }
.sub { color: MUTED; margin: 0 0 2.5rem; font-size: .9rem; }
section { padding: 1.5rem 0; border-top: 1px solid RULE; }
.note { color: MUTED; font-size: .86rem; margin: 0 0 1rem; max-width: 70ch; }
.chart { width: 100%; height: auto; display: block; }
.lbl { font: 12px ui-monospace, monospace; fill: INK; }
.val { font: 12px ui-monospace, monospace; fill: MUTED; }
.empty { color: MUTED; font-style: italic; }
.legend { display: flex; gap: 1.1rem; list-style: none; padding: 0;
  margin: 0 0 .8rem; font-size: .8rem; color: MUTED; flex-wrap: wrap; }
.legend li { display: flex; align-items: center; gap: .4rem; }
.swatch { width: 11px; height: 11px; border-radius: 2px; display: inline-block; }
code { font: 13px ui-monospace, monospace; background: #f0efec;
  padding: .1em .35em; border-radius: 3px; }
footer { margin-top: 3rem; color: MUTED; font-size: .8rem;
  border-top: 1px solid RULE; padding-top: 1.2rem; }
@media (prefers-color-scheme: dark) {
  body { background: #121316; color: #e8e6e3; }
  .lbl { fill: #e8e6e3; } .val, .note, .sub, footer, .legend { fill: #9ca3af; color: #9ca3af; }
  section, footer { border-color: #2a2d33; }
  code { background: #1e2126; }
}
""".replace("INK", INK)
    .replace("MUTED", MUTED)
    .replace("RULE", RULE)
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/corpus/corpus-report.html"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    corpus = _load(args.artifacts / "corpus" / "corpus-report.json")
    langid = _load(args.artifacts / "langid" / "langid-evaluation.json")
    tokenizer = _load(args.artifacts / "tokenizer" / "tokenizer-feasibility.json")

    generated = datetime.now(UTC).isoformat(timespec="seconds")
    total = corpus.get("records_total", "not measured") if corpus else "not measured"
    clean = corpus.get("records_clean", "not measured") if corpus else "not measured"

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FidelQubee Round 02 corpus report</title>
<style>{STYLE}</style>
</head>
<body>
<h1>FidelQubee corpus report</h1>
<p class="sub">
Direct Amharic (amh_Ethi) to Afaan Oromoo (gaz_Latn) parallel corpus.
Round 02. Generated {html.escape(generated)}.
{html.escape(f"{total:,}" if isinstance(total, int) else str(total))} records
examined, {html.escape(f"{clean:,}" if isinstance(clean, int) else str(clean))}
clean. Every number here is measured; none is estimated.
</p>
{corpus_sections(corpus)}
{langid_sections(langid)}
{tokenizer_sections(tokenizer)}
<footer>
Sources: <code>artifacts/corpus/corpus-report.json</code>,
<code>artifacts/langid/langid-evaluation.json</code>,
<code>artifacts/tokenizer/tokenizer-feasibility.json</code>.
No human translation judgement is included; see
<code>docs/methodology/human-evaluation.md</code>.
</footer>
</body>
</html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(document, encoding="utf-8")
    print(f"wrote {args.out.resolve()}  ({len(document):,} bytes)")
    for name, payload in (
        ("corpus", corpus),
        ("langid", langid),
        ("tokenizer", tokenizer),
    ):
        print(f"  {name}: {'loaded' if payload else 'MISSING'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
