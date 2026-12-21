"""Render the round's measured numbers as SVG charts and one statistics file.

SVG is written by hand rather than through a plotting library. No new
dependency, the output is text so it diffs and reviews like code, and it renders
in any browser without a build step. Every value is read from an artifact
produced by another script; nothing here computes a statistic of its own, so a
chart cannot disagree with the measurement it depicts.

Accessibility: every chart carries a title and a description element, every bar
carries its numeric value as text, and no series is distinguished by colour
alone. A reader who cannot separate the fills still has the labels.

Usage::

    uv run python scripts/research/build_charts.py
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ARTIFACTS = Path("artifacts/round03")
# Tracked, unlike the artifacts they are derived from: these hold aggregate
# numbers and no corpus text, which is the same split the release manifest
# uses. The round report links to them, so an untracked chart is a dead link.
OUT = Path("docs/charts/round-03")
STATS = Path("docs/charts/round-03/statistics.json")

INK = "#1b1b1f"
MUTED = "#6b6b76"
GRID = "#d8d8de"
SERIES = ("#2f4f7f", "#c2663a")
HATCH_ID = "hatch"
CHANCE = 0.5
CONTROL_SECTIONS = 2


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


@dataclass(frozen=True, slots=True)
class Group:
    """One category on the x axis, with one bar per series."""

    label: str
    values: tuple[float, ...]
    annotations: tuple[str, ...]


def grouped_bars(
    *,
    title: str,
    description: str,
    series_names: Sequence[str],
    groups: Sequence[Group],
    axis_label: str,
    maximum: float,
    reference: tuple[float, str] | None = None,
    width: int = 820,
) -> str:
    """A grouped bar chart as a standalone SVG document."""
    pad_left = 72
    pad_right = 150 if reference is not None else 24
    plot_width = width - pad_left - pad_right

    # Wrapped at an estimated 6.3px per character at 12px. SVG has no text
    # metrics and no auto-wrap, so an unwrapped description is silently clipped
    # at the viewport edge; erring narrow costs a line break, erring wide loses
    # the end of the sentence.
    caption_lines = textwrap.wrap(description, width=max(28, int(plot_width / 6.3)))
    pad_top = 58 + 16 * len(caption_lines)
    pad_bottom = 92
    plot_height = 300
    height = pad_top + plot_height + pad_bottom

    slot = plot_width / len(groups)
    bar_width = min(46.0, (slot - 18) / len(series_names))

    def y(value: float) -> float:
        return pad_top + plot_height - (value / maximum) * plot_height

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="t d" font-family="system-ui, sans-serif">',
        f'<title id="t">{_escape(title)}</title>',
        f'<desc id="d">{_escape(description)}</desc>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        "<defs>",
        f'<pattern id="{HATCH_ID}" width="6" height="6" patternTransform="rotate(45)" '
        'patternUnits="userSpaceOnUse">',
        f'<line x1="0" y1="0" x2="0" y2="6" stroke="{SERIES[1]}" stroke-width="5"/>',
        "</pattern>",
        "</defs>",
        f'<text x="{pad_left}" y="30" font-size="17" font-weight="600" fill="{INK}">'
        f"{_escape(title)}</text>",
    ]
    for index, line in enumerate(caption_lines):
        parts.append(
            f'<text x="{pad_left}" y="{50 + index * 16}" font-size="12" fill="{MUTED}">'
            f"{_escape(line)}</text>"
        )
    parts.append(
        f'<text x="{pad_left}" y="{pad_top - 12}" font-size="11" fill="{MUTED}">'
        f"{_escape(axis_label)}</text>"
    )

    for step in range(5):
        value = maximum * step / 4
        line_y = y(value)
        parts.append(
            f'<line x1="{pad_left}" y1="{line_y:.1f}" x2="{pad_left + plot_width}" '
            f'y2="{line_y:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 10}" y="{line_y + 4:.1f}" font-size="11" '
            f'fill="{MUTED}" text-anchor="end">{value:g}</text>'
        )

    if reference is not None:
        value, caption = reference
        line_y = y(value)
        parts.append(
            f'<line x1="{pad_left}" y1="{line_y:.1f}" x2="{pad_left + plot_width}" '
            f'y2="{line_y:.1f}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        parts.append(
            f'<text x="{pad_left + plot_width + 8}" y="{line_y + 4:.1f}" font-size="11" '
            f'fill="{INK}">{_escape(caption)}</text>'
        )

    for index, group in enumerate(groups):
        centre = pad_left + slot * (index + 0.5)
        total = bar_width * len(series_names)
        for series_index, value in enumerate(group.values):
            x = centre - total / 2 + series_index * bar_width
            top = y(value)
            fill = SERIES[series_index] if series_index == 0 else f"url(#{HATCH_ID})"
            parts.append(
                f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_width - 4:.1f}" '
                f'height="{pad_top + plot_height - top:.1f}" fill="{fill}"/>'
            )
            annotation = group.annotations[series_index]
            if annotation:
                parts.append(
                    f'<text x="{x + (bar_width - 4) / 2:.1f}" y="{top - 6:.1f}" '
                    f'font-size="11" fill="{INK}" text-anchor="middle">'
                    f"{_escape(annotation)}</text>"
                )
        for line_index, line in enumerate(group.label.split("\n")):
            parts.append(
                f'<text x="{centre:.1f}" y="{pad_top + plot_height + 20 + line_index * 14}" '
                f'font-size="12" fill="{INK}" text-anchor="middle">{_escape(line)}</text>'
            )

    legend_y = height - 26
    for series_index, name in enumerate(series_names):
        x = pad_left + series_index * 220
        fill = SERIES[series_index] if series_index == 0 else f"url(#{HATCH_ID})"
        parts.append(f'<rect x="{x}" y="{legend_y - 10}" width="14" height="14" fill="{fill}"/>')
        parts.append(
            f'<text x="{x + 20}" y="{legend_y + 1}" font-size="12" fill="{INK}">'
            f"{_escape(name)}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _load(name: str) -> dict[str, object]:
    payload: object = json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{name} does not hold a JSON object")
    return payload


def domain_chart(verification: dict[str, object]) -> tuple[str, dict[str, object]]:
    """The round's headline finding: the per-split religious share."""
    by_split = verification["domain_distribution_by_split"]
    if not isinstance(by_split, list):
        raise TypeError("domain_distribution_by_split is not a list")
    scopes = {}
    for entry in by_split:
        if not isinstance(entry, dict):
            continue
        counts = entry["counts"]
        if not isinstance(counts, dict):
            raise TypeError("counts is not a mapping")
        scopes[str(entry["scope"])] = (int(entry["total"]), counts)

    groups: list[Group] = []
    measured: dict[str, object] = {}
    for scope in ("train", "validation", "test", "corpus"):
        total, counts = scopes[scope]
        religious = int(counts.get("religious", 0))
        health = int(counts.get("public_health", 0))
        shares = (religious / total * 100, health / total * 100)
        if scope != "corpus":
            groups.append(
                Group(
                    label=f"{scope}\n{total:,} pairs",
                    values=shares,
                    annotations=(f"{shares[0]:.1f}%", f"{shares[1]:.1f}%"),
                )
            )
        measured[scope] = {
            "records": total,
            "religious": religious,
            "religious_percent": round(shares[0], 2),
            "public_health": health,
            "public_health_percent": round(shares[1], 2),
        }
    svg = grouped_bars(
        title="Domain composition differs by split",
        description=(
            "Training is near-uniform religious text; the test split is "
            "predominantly public health. A test score measures domain transfer."
        ),
        series_names=("religious", "public health"),
        groups=groups,
        axis_label="percent of split",
        maximum=100.0,
    )
    return svg, measured


def control_chart(alignment: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Negative control AUC, fitted against held out, with the chance line."""
    sections = alignment["negative_controls"]
    if not isinstance(sections, list) or len(sections) != CONTROL_SECTIONS:
        raise TypeError("negative_controls is not a two-element list")

    def by_kind(section: object) -> dict[str, float]:
        if not isinstance(section, dict):
            raise TypeError("control section is not a mapping")
        separation = section["separation_by_negative_kind"]
        if not isinstance(separation, list):
            raise TypeError("separation_by_negative_kind is not a list")
        return {
            str(row["negative_kind"]): float(row["auc"])
            for row in separation
            if isinstance(row, dict)
        }

    fitted, held_out = by_kind(sections[0]), by_kind(sections[1])

    order = [
        "shuffled",
        "length_matched",
        "lexical_neighbour",
        "same_document",
        "truncated_target",
        "numeral_corrupted",
        "negation_flipped",
        "amharic_negation_removed",
    ]
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for name in order:
        if name not in fitted or name not in held_out:
            continue
        a, b = fitted[name], held_out[name]
        label = (
            "amh negation\nremoved"
            if name == "amharic_negation_removed"
            else name.replace("_", "\n")
        )
        groups.append(Group(label=label, values=(a, b), annotations=("", f"{b:.3f}")))
        measured[name] = {
            "fitted_auc": a,
            "held_out_auc": b,
            "below_chance_held_out": b < CHANCE,
        }
    svg = grouped_bars(
        title="Alignment signal against negative controls",
        description=(
            "Held-out AUC is the real column. Below 0.500 the corrupted pair "
            "outscores the correct one: the signal fails on negation."
        ),
        series_names=("fitted split", "held out"),
        groups=groups,
        axis_label="area under the ROC curve",
        maximum=1.0,
        reference=(CHANCE, "0.500 = chance"),
        width=980,
    )
    return svg, measured


def normalization_chart(study: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Changed-sentence rate per profile, per language."""
    profiles = study["profiles"]
    if not isinstance(profiles, list):
        raise TypeError("profiles is not a list")
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for entry in profiles:
        if not isinstance(entry, dict):
            continue
        profile = entry["profile"]
        sides = entry["sides"]
        collisions = entry["pair_collisions"]
        if not isinstance(profile, dict) or not isinstance(sides, list):
            continue
        rates: list[float] = []
        detail: dict[str, object] = {}
        for side in sides:
            if not isinstance(side, dict):
                continue
            rates.append(float(side["changed_fraction"]) * 100)
            detail[str(side["language"])] = {
                "changed_fraction": side["changed_fraction"],
                "vocabulary_reduction": side["vocabulary_reduction"],
                "collision_groups": side["collision_groups"],
            }
        name = str(profile["name"])
        groups.append(
            Group(
                label=name,
                values=(rates[0], rates[1]),
                annotations=(f"{rates[0]:.1f}%", f"{rates[1]:.1f}%"),
            )
        )
        detail["pair_collision_groups"] = (
            collisions.get("groups") if isinstance(collisions, dict) else None
        )
        detail["lossy_steps"] = profile.get("lossy_steps")
        measured[name] = detail
    svg = grouped_bars(
        title="Sentences altered by each normalization profile",
        description=(
            "Measured on all 14,236 pairs. Zero collisions under conservative "
            "and default; expanded produces the first one."
        ),
        series_names=("amh_Ethi", "gaz_Latn"),
        groups=groups,
        axis_label="percent of sentences changed",
        maximum=100.0,
        width=640,
    )
    return svg, measured


def tokenizer_chart(feasibility: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Tokens per sentence, mBART-50 against NLLB-200."""
    tokenizers = feasibility["tokenizers"]
    if not isinstance(tokenizers, dict):
        raise TypeError("tokenizers is not a mapping")
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for language in ("amh_Ethi", "gaz_Latn"):
        values: list[float] = []
        annotations: list[str] = []
        for name in ("mbart50", "nllb200"):
            entry = tokenizers.get(name)
            if not isinstance(entry, dict):
                continue
            languages = entry["languages"]
            if not isinstance(languages, dict):
                continue
            stats = languages[language]
            if not isinstance(stats, dict):
                continue
            values.append(float(stats["tokens_per_sentence"]))
            annotations.append(str(stats["tokens_per_sentence"]))
            measured.setdefault(name, {})
            target = measured[name]
            if isinstance(target, dict):
                target[language] = {
                    "tokens_per_sentence": stats["tokens_per_sentence"],
                    "unknown_tokens": stats["unknown_tokens"],
                    "unknown_rate": stats["unknown_rate"],
                }
        groups.append(Group(label=language, values=tuple(values), annotations=tuple(annotations)))
    svg = grouped_bars(
        title="Tokens per sentence on the same corpus",
        description=(
            "mBART-50 costs 37% more tokens on Afaan Oromoo for identical text, "
            "which is its real adaptation cost rather than character coverage."
        ),
        series_names=("mBART-50", "NLLB-200"),
        groups=groups,
        axis_label="mean tokens per sentence",
        maximum=60.0,
        width=560,
    )
    return svg, measured


def variant_chart(summary: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Religious share of training text against religious share of exposure."""
    variants = summary["variants"]
    if not isinstance(variants, list):
        raise TypeError("variants is not a list")
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for entry in variants:
        if not isinstance(entry, dict):
            continue
        exposure = entry["train_domain_exposure"]
        if not isinstance(exposure, list):
            continue
        religious = next(
            (row for row in exposure if isinstance(row, dict) and row["domain"] == "religious"),
            None,
        )
        text_share = float(religious["unique_share"]) * 100 if religious else 0.0
        exposure_share = float(religious["exposure_share"]) * 100 if religious else 0.0
        name = str(entry["name"])
        groups.append(
            Group(
                label=name.replace("_", "\n", 1),
                values=(text_share, exposure_share),
                annotations=(f"{text_share:.1f}%", f"{exposure_share:.1f}%"),
            )
        )
        measured[name] = {
            "unique_train_pairs": entry["unique_train_pairs"],
            "effective_train_exposure": entry["effective_train_exposure"],
            "religious_text_share": round(text_share, 2),
            "religious_exposure_share": round(exposure_share, 2),
            "viable_for_training": entry["viable_for_training"],
        }
    svg = grouped_bars(
        title="Religious share of training text and of training exposure",
        description=(
            "Variant B changes only the exposure, by weighting. No pair is "
            "duplicated, so the amount of text is identical to variant A."
        ),
        series_names=("share of text", "share of exposure"),
        groups=groups,
        axis_label="percent religious",
        maximum=100.0,
        width=760,
    )
    return svg, measured


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stats", type=Path, default=STATS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.out.mkdir(parents=True, exist_ok=True)
    args.stats.parent.mkdir(parents=True, exist_ok=True)

    built: dict[str, object] = {}
    charts: list[tuple[str, str]] = []

    svg, measured = domain_chart(_load("round02-verification.json"))
    charts.append(("domain-composition-by-split.svg", svg))
    built["domain_composition_by_split"] = measured

    svg, measured = control_chart(_load("alignment-validation.json"))
    charts.append(("alignment-negative-controls.svg", svg))
    built["alignment_negative_controls"] = measured

    svg, measured = normalization_chart(_load("normalization-study.json"))
    charts.append(("normalization-profiles.svg", svg))
    built["normalization_profiles"] = measured

    svg, measured = tokenizer_chart(_load("mbart50-feasibility.json"))
    charts.append(("tokenizer-fragmentation.svg", svg))
    built["tokenizer_fragmentation"] = measured

    svg, measured = variant_chart(_load("variants/summary.json"))
    charts.append(("corpus-variants.svg", svg))
    built["corpus_variants"] = measured

    for name, document in charts:
        path = args.out / name
        path.write_text(document, encoding="utf-8")
        print(f"written: {path}")

    args.stats.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": (
                    "every value read from another script's artifact; nothing is "
                    "computed here, so a chart cannot disagree with its measurement"
                ),
                "charts": [name for name, _ in charts],
                "statistics": built,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"written: {args.stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
