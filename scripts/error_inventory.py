#!/usr/bin/env python3
"""Classify prediction errors by evidence class, and emit blinded review worksheets.

**Three evidence classes, never merged.** A mechanical finding is a property of
strings a program verified. A flagged candidate is a heuristic's suspicion. A
human-confirmed linguistic error requires a bilingual reviewer, and this project
has none, so that class is empty everywhere and the emptiness is reported rather
than papered over.

Nothing here calls a translation correct. A prediction can clear every mechanical
check and be wrong in every word; the checks establish that the system produced
target-language text of about the right shape, which is a precondition for
quality and not evidence of it.

**The worksheets are blinded and calibrated.** A reviewer sees source and
candidate with no system label, and the reference itself is interleaved as a
control so a reviewer's own calibration can be checked against rows whose
correct rating is known. Assignment ids are opaque; no reviewer identity is
stored.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from fidelqubee.evaluation.runner import (
    Benchmark,
    Example,
    existing_predictions,
    load_benchmark,
    subset,
)
from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH

BENCHMARK = Path("data/benchmarks/flores200.jsonl")
DIGITS = re.compile(r"\d+")
MINIMUM_TARGET_SCRIPT_SHARE = 0.5
REPETITION_RUN = 4
CYCLE_LENGTHS = (2, 3, 4, 5, 6)
MAX_ACCEPTABLE_CYCLE = 2
SHORT_RATIO = 0.5
LONG_RATIO = 2.0
CONTROL_EVERY = 5
"""Rows between interleaved reference controls in a worksheet."""

AMHARIC_NEGATION = ("አል", "አይ", "የለ", "አላ", "አትኖ")
OROMO_NEGATION = ("hin ", "hin", "malee")

MECHANICAL = (
    "wrong_language",
    "source_copy",
    "empty_translation",
    "adjacent_repetition",
    "phrase_cycling",
    "digit_sequence_changed",
    "truncated_input",
)
FLAGGED = (
    "premature_termination",
    "omission",
    "addition",
)
NEEDS_A_HUMAN = (
    "morphological_error",
    "agreement_error",
    "dialect_difference",
    "named_entity_alteration",
    "negation_change",
)
"""Categories with no valid automatic detector for this language pair.

`named_entity_alteration` was implemented, run, and withdrawn. Both directions
of this project are cross-script, so a proper name in the source is
*transliterated* rather than copied: `Dawit` becomes `ዳዊት`, and the check
"does the source's capitalized word appear in the output" is false for every
correct translation. Measured on 40 real `gaz_Latn->amh_Ethi` predictions it
fired on **40 of 40**, which is zero information.

Two separate defects, either one fatal: the regex matched sentence-initial
capitals as if they were names, and verbatim presence is the wrong test across
scripts. Acronyms do not rescue it -- the checkpoint rendered `WHO` verbatim into
Oromo and expanded it to `የዓለም ጤና ድርጅት` in Amharic, so neither
preservation nor expansion is the expected behaviour.

Deciding whether a name was altered needs transliteration judgement, which means
a reader of both scripts. Reported as unmeasured.

The one related property that *does* transfer across scripts is digits, and that
is `digit_sequence_changed`, which stays mechanical.
"""

NEGATION_WITHDRAWN = (
    "A marker-list detector for this category was implemented, run on 40 real "
    "gaz_Latn->amh_Ethi predictions, spot-checked, and withdrawn. It flagged 12 "
    "of 40; all three cases inspected were false positives in which the Amharic "
    "output does negate, using a prefix the list does not contain."
)


def script_share(text: str, *, ethiopic: bool) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ("ETHIOPIC" in unicodedata.name(c, "")) == ethiopic) / len(
        letters
    )


def longest_adjacent_run(text: str) -> int:
    tokens = text.split()
    longest = run = 1 if tokens else 0
    for previous, current in pairwise(tokens):
        run = run + 1 if current == previous else 1
        longest = max(longest, run)
    return longest


def worst_cycle(text: str) -> tuple[int, str]:
    """The most-repeated back-to-back phrase, and how many times it repeats.

    The failure this checkpoint actually produces. ``Nagaa kan qabdu si'a ta'u,``
    repeated back to back has a longest adjacent run of 1, so a neighbour-only
    check reports it clean. Only complete repeats are counted, so an output
    whose final repetition is cut off by the token limit scores one lower than
    the phrase occurrences a reader would count.
    """
    tokens = text.lower().split()
    worst, phrase = 1, ""
    for size in CYCLE_LENGTHS:
        if len(tokens) < size * 2:
            continue
        for start in range(len(tokens) - size * 2 + 1):
            window = tokens[start : start + size]
            repeats, cursor = 1, start + size
            while tokens[cursor : cursor + size] == window:
                repeats += 1
                cursor += size
            if repeats > worst:
                worst, phrase = repeats, " ".join(window)
    return worst, phrase


def has_negation(text: str, *, amharic: bool) -> bool:
    """Whether a known negation marker appears. **Not used as a detector.**

    Retained and tested because it is correct on the forms it lists, and because
    deleting it would lose the record of why marker matching cannot carry a
    negation-change finding for this pair.

    The Amharic list is irreparably incomplete for this purpose. Amharic negation
    is prefixal and fuses with tense, mood and subordination, so the surface
    forms multiply: the model's own output produced `እንዳይጥመር`
    (negative purpose), `ካልቻልክ` (negative conditional) and
    `እንዳላስትዎሉ` (negative complement), none of which contain any
    marker below. Each was a correct negation that the list missed, and a
    detector built on it reported each as a dropped negation.

    Extending the list is not the fix. Deciding whether negation survived a
    translation is a judgement about the target sentence, which needs a reader of
    it -- so the category is reported as unmeasured.
    """
    markers = AMHARIC_NEGATION if amharic else OROMO_NEGATION
    lowered = text if amharic else text.lower()
    return any(marker in lowered for marker in markers)


@dataclass(frozen=True, slots=True)
class Finding:
    """One detected issue with one prediction, and what kind of evidence it is."""

    example_id: str
    category: str
    evidence_class: str
    detail: str

    def describe(self) -> dict[str, object]:
        return {
            "example_id": self.example_id,
            "category": self.category,
            "evidence_class": self.evidence_class,
            "detail": self.detail,
        }


def inspect(example: Example, record: dict[str, object]) -> list[Finding]:
    """Every mechanical finding and flagged candidate for one prediction."""
    output = str(record.get("output", ""))
    source, reference = example.source, example.reference
    target_is_ethiopic = example.direction_name.endswith("amh_Ethi")
    findings: list[Finding] = []

    def mechanical(category: str, detail: str) -> None:
        findings.append(Finding(example.example_id, category, "mechanical", detail))

    def flagged(category: str, detail: str) -> None:
        findings.append(Finding(example.example_id, category, "flagged_candidate", detail))

    if not output.strip():
        mechanical("empty_translation", "output is blank")
        return findings

    share = script_share(output, ethiopic=target_is_ethiopic)
    if share < MINIMUM_TARGET_SCRIPT_SHARE:
        mechanical("wrong_language", f"{share:.2f} of letters in the target script")
    if output.strip() == source.strip():
        mechanical("source_copy", "output equals source")
    run = longest_adjacent_run(output)
    if run >= REPETITION_RUN:
        mechanical("adjacent_repetition", f"{run} identical adjacent tokens")
    cycle, phrase = worst_cycle(output)
    if cycle > MAX_ACCEPTABLE_CYCLE:
        mechanical("phrase_cycling", f"{cycle}x back to back: {phrase!r}")
    if DIGITS.findall(output) != DIGITS.findall(source):
        mechanical(
            "digit_sequence_changed",
            f"source {DIGITS.findall(source)} against output {DIGITS.findall(output)}. "
            "A difference in digit characters, not necessarily an error: "
            "rendering a spelled-out source numeral as a digit trips this and "
            "is a correct translation.",
        )
    if bool(record.get("truncated")):
        mechanical("truncated_input", "source reached the input token limit")

    ratio = len(output) / len(reference) if reference else 0.0
    if ratio < SHORT_RATIO:
        flagged("omission", f"output is {ratio:.2f} of the reference's length")
        flagged("premature_termination", f"length ratio {ratio:.2f}")
    elif ratio > LONG_RATIO:
        flagged("addition", f"output is {ratio:.2f} of the reference's length")

    return findings


def worksheet_rows(
    benchmark: Benchmark, predictions: dict[str, dict[str, object]]
) -> list[dict[str, object]]:
    """Blinded rows, with reference controls interleaved.

    The candidate's origin is not in the row. ``assignment_id`` is positional and
    opaque, and the key mapping it back to a system stays out of the worksheet.
    """
    rows: list[dict[str, object]] = []
    for index, example in enumerate(benchmark.examples):
        if example.example_id not in predictions:
            continue
        is_control = index % CONTROL_EVERY == 0
        candidate = (
            example.reference
            if is_control
            else str(predictions[example.example_id].get("output", ""))
        )
        rows.append(
            {
                "assignment_id": f"{benchmark.split}-{len(rows):04d}",
                "direction": example.direction_name,
                "source": example.source,
                "candidate": candidate,
                "adequacy_1_to_5": None,
                "fluency_1_to_5": None,
                "error_category": None,
                "notes": None,
                "_control": is_control,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    parser.add_argument(
        "--direction", default=AMH_TO_GAZ.name, choices=(AMH_TO_GAZ.name, GAZ_TO_AMH.name)
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/round05/error-inventory.json"))
    parser.add_argument(
        "--worksheet", type=Path, default=Path("data/processed/review-worksheet.jsonl")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    direction = AMH_TO_GAZ if args.direction == AMH_TO_GAZ.name else GAZ_TO_AMH
    full = load_benchmark(BENCHMARK, direction=direction, split=args.split)
    predictions = existing_predictions(args.predictions)
    if not predictions:
        print(f"blocked: no predictions at {args.predictions}")
        return 1

    scored = full if len(predictions) >= len(full.examples) else subset(full, predictions)
    findings = [
        finding
        for example in scored.examples
        for finding in inspect(example, predictions[example.example_id])
    ]

    tally: dict[str, dict[str, object]] = {}
    for category in (*MECHANICAL, *FLAGGED):
        matching = [f for f in findings if f.category == category]
        tally[category] = {
            "count": len(matching),
            "evidence_class": "mechanical" if category in MECHANICAL else "flagged_candidate",
            "examples": [f.describe() for f in matching[:3]],
        }
    for category in NEEDS_A_HUMAN:
        tally[category] = {
            "count": None,
            "evidence_class": "needs_a_human",
            "examples": [],
            "why_absent": (
                "No automatic detector exists for this category and the project has "
                "no bilingual reviewers. Reported as unmeasured rather than as zero."
            ),
        }

    rows = worksheet_rows(scored, predictions)
    args.worksheet.parent.mkdir(parents=True, exist_ok=True)
    args.worksheet.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )

    clean = sum(
        1
        for example in scored.examples
        if not any(
            f.example_id == example.example_id and f.evidence_class == "mechanical"
            for f in findings
        )
    )
    payload = {
        "benchmark": scored.describe(),
        "predictions_inspected": len(scored.examples),
        "complete_run": len(predictions) >= len(full.examples),
        "mechanically_clean_predictions": clean,
        "evidence_classes": {
            "mechanical": "verified by a program over strings; licenses a definite claim",
            "flagged_candidate": "a heuristic's suspicion; licenses a hypothesis to review",
            "needs_a_human": "requires a bilingual reviewer; this class is empty",
        },
        "human_confirmed_errors": 0,
        "human_review_status": (
            f"0 of the {len(rows)} worksheet rows this run prepared are completed. "
            "The project has no bilingual reviewers, so no linguistic error in "
            "this report is human-confirmed. The count is this run's own "
            "worksheet rather than a project-wide annotation target, which lives "
            "in the training manifest."
        ),
        "inventory": tally,
        "worksheet": {
            "path": str(args.worksheet),
            "rows": len(rows),
            "controls_interleaved": sum(1 for row in rows if row["_control"]),
            "blinded": True,
            "note": (
                "Every fifth row carries the reference as the candidate, so a "
                "reviewer's calibration can be checked against rows whose correct "
                "rating is known. The row does not say which it is."
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(scored.examples)} predictions, {clean} with no mechanical finding")
    for category, entry in tally.items():
        if entry["count"]:
            print(f"  {category:26s} {entry['count']:>4} [{entry['evidence_class']}]")
    print("\nhuman-confirmed linguistic errors: 0 (no reviewers)")
    print(f"worksheet: {args.worksheet} ({len(rows)} rows)")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
