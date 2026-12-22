"""Build the bilingual review worksheets and the reviewer instructions.

Writes one worksheet per frame, with every judgement column empty, plus the
rubric as a readable document. Nothing in the output contains a judgement, and
no judgement will exist until a bilingual reviewer enters one.

Usage::

    uv run python pipeline/02_clean/build_annotation_worksheets.py --random 120 --difficult 60
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import ParallelRecord, read_jsonl
from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer
from fidelqubee.quality import annotation

CORPUS = Path("data/processed/corpus.jsonl")
QUARANTINE = Path("artifacts/round03/alignment-quarantine-candidates.json")
ALIGNMENT = Path("artifacts/round03/alignment-validation.json")
OUT_DIR = Path("artifacts/round03/annotation")
REVIEWERS = ("reviewer_a", "reviewer_b")


def load_concerns(path: Path) -> dict[str, list[str]]:
    """Per-pair alignment concerns from the Phase D diagnostics."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_concern = payload.get("by_concern", {})
    concerns: dict[str, list[str]] = {}
    for concern, pair_ids in by_concern.items():
        for pair_id in pair_ids:
            concerns.setdefault(str(pair_id), []).append(str(concern))
    for pair_id in payload.get("pair_ids", []):
        concerns.setdefault(str(pair_id), ["quarantine_candidate"])
    return concerns


def normalization_changes(records: Sequence[ParallelRecord]) -> dict[str, bool]:
    """Whether normalization altered either side of each pair."""
    amharic = AmharicNormalizer()
    oromo = OromoNormalizer()
    return {
        record.pair_id: (
            amharic(record.raw_am) != record.raw_am or oromo(record.raw_om) != record.raw_om
        )
        for record in records
    }


def write_worksheet(path: Path, rows: Sequence[annotation.Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(annotation.WORKSHEET_COLUMNS),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "row_id": row.row_id,
                    "pair_id": row.pair_id,
                    "frame": row.frame,
                    "stratum": row.stratum,
                    "reviewer_id": row.reviewer_id,
                    "amharic": row.amharic,
                    "afaan_oromoo": row.afaan_oromoo,
                }
            )


def write_instructions(path: Path) -> None:
    """The rubric, as the document a reviewer actually reads."""
    lines = [
        "# Reviewer instructions: Amharic to Afaan Oromoo pair review",
        "",
        "You are checking whether pairs of sentences in a research corpus are good",
        "translations of each other. Your judgements are the only evidence this",
        "project will have on that question: every other check it runs is statistical",
        "and none of them can tell whether a sentence means what its translation says.",
        "",
        "## How to work",
        "",
        "- Judge the Afaan Oromoo side against the Amharic side, and against the way",
        "  you would write it yourself. Not against any other translation.",
        "- Two reviewers answer every row independently. Do not discuss rows with the",
        "  other reviewer until both of you have finished.",
        "- `unsure` is a real answer. Use it rather than guessing; a guess is worse",
        "  than a gap, because it cannot be told apart from a judgement.",
        "- If a sentence needs context you do not have, say so in `reviewer_comment`",
        "  and set `reviewer_confidence` to 1.",
        "- Fill in `row_id`'s row only. Leave every other row to the other reviewer.",
        "- You will see some pairs that are deliberately difficult. The `frame` column",
        "  says which: `random` rows are a fair sample of the corpus, `difficult` rows",
        "  were picked because something looked wrong. Judge both the same way.",
        "",
        "## Fields",
        "",
    ]
    for field in annotation.RUBRIC:
        lines.append(f"### `{field.name}`")
        lines.append("")
        lines.append(field.question)
        lines.append("")
        if field.levels:
            lines.append("| value | means |")
            lines.append("| --- | --- |")
            lines.extend(f"| `{value}` | {meaning} |" for value, meaning in field.levels)
        else:
            lines.append("Free text. Leave empty if it does not apply.")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--quarantine", type=Path, default=QUARANTINE)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--random", type=int, default=120)
    parser.add_argument("--difficult", type=int, default=60)
    args = parser.parse_args(list(argv) if argv is not None else None)

    records: list[ParallelRecord] = list(read_jsonl(args.corpus))
    by_id = {record.pair_id: record for record in records}
    concerns = load_concerns(args.quarantine)
    changed = normalization_changes(records)
    print(f"{len(records)} pairs, {len(concerns)} with an alignment concern")

    strata = {
        record.pair_id: annotation.describe_stratum(
            record, concerns=concerns, normalization_changed=changed
        ).key()
        for record in records
    }
    print(f"{len(set(strata.values()))} distinct strata across seven dimensions")

    random_frame = annotation.draw_random_frame(records, strata, args.random)
    difficult_frame = annotation.draw_difficult_frame(
        records, strata, concerns, args.difficult, exclude=random_frame.pair_ids
    )

    for frame in (random_frame, difficult_frame):
        print(f"\n== {frame.frame} frame ==")
        print(f"  {frame.purpose}")
        print(
            f"  {len(frame.pair_ids)} pairs, {frame.strata_covered} of "
            f"{frame.strata_available} strata, rate estimation "
            f"{'supported' if frame.supports_rate_estimation else 'NOT supported'}"
        )

    rows = annotation.build_rows(by_id, (random_frame, difficult_frame), strata, REVIEWERS)
    for frame in (random_frame, difficult_frame):
        frame_rows = [row for row in rows if row.frame == frame.frame]
        path = args.out / f"worksheet-{frame.frame}.tsv"
        write_worksheet(path, frame_rows)
        print(f"written: {path} ({len(frame_rows)} rows)")

    instructions = args.out / "reviewer-instructions.md"
    write_instructions(instructions)
    print(f"written: {instructions}")

    status = annotation.programme_status(
        rows_written=len(rows), rows_returned=0, reviewers_recruited=0
    )
    print(f"\nhuman validation complete: {status['human_validation_complete']}")
    print(f"blocker: {status['blocker']}")

    summary = args.out / "programme.json"
    summary.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "corpus": str(args.corpus),
                "pairs": len(records),
                "seed": annotation.SEED,
                "reviewers": list(REVIEWERS),
                "strata_dimensions": [
                    "dataset",
                    "domain",
                    "length",
                    "alignment",
                    "lid_confidence",
                    "normalization",
                    "dialect_uncertainty",
                ],
                "distinct_strata": len(set(strata.values())),
                "frames": [random_frame.describe(), difficult_frame.describe()],
                "frames_pooled": False,
                "worksheet_rows": len(rows),
                "rubric": [field.describe() for field in annotation.RUBRIC],
                "judgements_present": False,
                "status": status,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"written: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
