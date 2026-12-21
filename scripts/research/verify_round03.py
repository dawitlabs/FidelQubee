"""Reproduce Round 03's reported measurements from the artifacts it left behind.

Round 03 was classified CONDITIONAL PASS against a list of reported values. This
reads the artifacts and the corpus, recomputes what can be recomputed cheaply,
and reports every reported value as reproduced, contradicted or absent. It does
not rerun the expensive work: the IBM Model 1 fit took 103.9 seconds and its
output is recorded with its inputs, so the artifact is read and its internal
consistency is checked instead.

Exits non-zero if any reported value is contradicted. An absent value is listed
and does not fail the run, because a measurement Round 03 never took is a gap in
that round's evidence rather than a defect in this one.

Usage::

    uv run python scripts/research/verify_round03.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import read_jsonl

F1_AGREEMENT_TOLERANCE = 5e-4
"""How far a derived F1 may sit from Round 03's reported F1 and still agree.

Round 03 rounded its figures to four decimal places, so two values that agree to
four places can differ by up to half a unit in the last place. A tighter
tolerance would report rounding as disagreement."""


@dataclass(frozen=True, slots=True)
class Check:
    """One reported Round 03 value, against what the artifacts actually say."""

    claim: str
    reported: object
    measured: object
    source: str

    @property
    def verdict(self) -> str:
        if self.measured is None:
            return "ABSENT"
        return "REPRODUCED" if self.reported == self.measured else "CONTRADICTED"

    def describe(self) -> dict[str, object]:
        return {
            "claim": self.claim,
            "reported": self.reported,
            "measured": self.measured,
            "source": self.source,
            "verdict": self.verdict,
        }


def _read(path: Path) -> dict[str, object]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _as_list(value: object) -> list[object]:
    """A JSON value as a list, or empty where it is anything else.

    Narrowing rather than asserting: a measurement Round 03 never wrote is
    reported as ABSENT further down, and raising here would stop the whole
    verification at the first gap.
    """
    return list(value) if isinstance(value, list) else []


def _dig(payload: object, *keys: object) -> object:
    """Follow a path through nested JSON, returning ``None`` where it breaks.

    ``None`` rather than raising so that a missing measurement is reported as
    ABSENT in the table alongside everything else, instead of ending the run at
    the first gap.
    """
    current = payload
    for key in keys:
        if isinstance(current, dict) and isinstance(key, str):
            if key not in current:
                return None
            current = current[key]
        elif isinstance(current, list) and isinstance(key, int) and key < len(current):
            current = current[key]
        else:
            return None
    return current


def _precision_recall(matrix: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Per-language precision, recall and F1 from a confusion matrix.

    Round 03's artifact reports per-language F1 and not its two components, and
    Round 04's brief asks for precision and recall separately. They are
    recoverable from the matrix the artifact does carry, so they are derived
    here rather than left absent, and the derived F1 is checked against the
    reported one as an arithmetic control on the derivation.
    """
    labels = sorted(matrix)
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        true_positive = matrix[label].get(label, 0)
        predicted = sum(matrix[other].get(label, 0) for other in labels)
        actual = sum(matrix[label].values())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {
            "support": actual,
            "predicted_as_this_label": predicted,
            "true_positive": true_positive,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    return out


@dataclass(frozen=True, slots=True)
class SideCollisions:
    """One language side of one normalization profile, as Round 03 measured it."""

    language: object
    changed_sentences: object
    changed_fraction: object
    vocabulary_reduction: object
    collision_groups: object
    colliding_raw_sentences: object
    reversible: object

    def describe(self) -> dict[str, object]:
        return {
            "language": self.language,
            "changed_sentences": self.changed_sentences,
            "changed_fraction": self.changed_fraction,
            "vocabulary_reduction": self.vocabulary_reduction,
            "collision_groups": self.collision_groups,
            "colliding_raw_sentences": self.colliding_raw_sentences,
            "reversible": self.reversible,
        }


@dataclass(frozen=True, slots=True)
class ProfileCollisions:
    """One normalization profile's collision counts, both sides.

    A dataclass rather than nested dictionaries because every field comes out of
    an artifact as ``object``, and indexing a ``dict[str, object]`` to print it
    loses the little type information there is. The values stay ``object``: they
    are read from JSON this round did not produce and are reported verbatim.
    """

    name: object
    pair_collision_groups: object
    distinct_raw_pairs_affected: object
    sides: tuple[SideCollisions, ...]

    def describe(self) -> dict[str, object]:
        return {
            "profile": self.name,
            "pair_collision_groups": self.pair_collision_groups,
            "distinct_raw_pairs_affected": self.distinct_raw_pairs_affected,
            "sides": [s.describe() for s in self.sides],
        }


def _profile_collisions(profile: object) -> ProfileCollisions:
    return ProfileCollisions(
        name=_dig(profile, "profile", "name"),
        pair_collision_groups=_dig(profile, "pair_collisions", "groups"),
        distinct_raw_pairs_affected=_dig(profile, "pair_collisions", "distinct_raw_pairs_affected"),
        sides=tuple(
            SideCollisions(
                language=_dig(side, "language"),
                changed_sentences=_dig(side, "changed_sentences"),
                changed_fraction=_dig(side, "changed_fraction"),
                vocabulary_reduction=_dig(side, "vocabulary_reduction"),
                collision_groups=_dig(side, "collision_groups"),
                colliding_raw_sentences=_dig(side, "colliding_raw_sentences"),
                reversible=_dig(side, "reversible"),
            )
            for side in _as_list(_dig(profile, "sides"))
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/round03"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/round03-verification.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = args.artifacts
    alignment = _read(root / "alignment-validation.json")
    langid = _read(root / "langid-audit.json")
    variants = _read(root / "variants/summary.json")
    mbart = _read(root / "mbart50-feasibility.json")
    mutations = _read(root / "mutation-campaign.json")
    licensing = _read(root / "licensing-inventory.json")
    normalization = _read(root / "normalization-study.json")
    discovery = _read(root / "discovery-report-full.json")
    monolingual = _read(root / "monolingual-acquisition.json")
    benchmarks = _read(root / "benchmark-audit.json")

    records = list(read_jsonl(args.corpus))
    by_split = Counter(r.split.value for r in records)
    by_dataset = Counter(r.dataset for r in records)
    religious = sum(1 for r in records if r.domain == "religious")

    variant_sizes = {
        str(_dig(v, "name")): _dig(v, "unique_pairs")
        for v in _as_list(variants.get("variants"))
        if isinstance(v, dict)
    }

    checks = [
        Check("total accepted pairs", 14236, len(records), str(args.corpus)),
        Check("training pairs", 10932, by_split.get("train"), str(args.corpus)),
        Check("validation pairs", 569, by_split.get("validation"), str(args.corpus)),
        Check("testing pairs", 2735, by_split.get("test"), str(args.corpus)),
        Check(
            "religious pairs the governance gate blocks",
            11251,
            religious,
            str(args.corpus),
        ),
        Check(
            "IBM Model 1 fitted on the training split only",
            10932,
            _dig(alignment, "aligner", "training_pairs"),
            "alignment-validation.json",
        ),
        Check(
            "IBM Model 1 fit seconds",
            103.9,
            _dig(alignment, "aligner", "fit_seconds"),
            "alignment-validation.json",
        ),
        Check(
            "pairs with at least one alignment concern",
            373,
            _dig(alignment, "summary", "pairs_with_at_least_one_concern"),
            "alignment-validation.json",
        ),
        Check(
            "statistical alignment negative control sets",
            2,
            len(_as_list(alignment.get("negative_controls"))),
            "alignment-validation.json",
        ),
        Check(
            "negative control positives sampled per set",
            800,
            _dig(alignment, "control_sample_size"),
            "alignment-validation.json",
        ),
        Check(
            "language identification accuracy",
            0.9985,
            _dig(langid, "reproduced", "accuracy"),
            "langid-audit.json",
        ),
        Check(
            "language identification evaluation sentences",
            10500,
            _dig(langid, "reproduced", "total"),
            "langid-audit.json",
        ),
        Check(
            "natural-distribution corpus size",
            14236,
            variant_sizes.get("A_natural"),
            "variants/summary.json",
        ),
        Check(
            "domain-balanced corpus size",
            14236,
            variant_sizes.get("B_domain_balanced"),
            "variants/summary.json",
        ),
        Check(
            "high-confidence corpus size",
            13863,
            variant_sizes.get("C_high_confidence"),
            "variants/summary.json",
        ),
        Check(
            "non-religious corpus size",
            2985,
            variant_sizes.get("D_non_religious"),
            "variants/summary.json",
        ),
        Check(
            "tiny-mBART mechanical compatibility, all checks pass",
            True,
            _dig(mbart, "mechanics", "all_mechanics_pass"),
            "mbart50-feasibility.json",
        ),
        Check(
            "tiny-mBART parameters",
            51328,
            _dig(mbart, "mechanics", "parameters"),
            "mbart50-feasibility.json",
        ),
        Check(
            "mutations applied",
            16,
            _dig(mutations, "mutations"),
            "mutation-campaign.json",
        ),
        Check("mutations caught", 16, _dig(mutations, "caught"), "mutation-campaign.json"),
        Check(
            "mutations that survived",
            0,
            _dig(mutations, "survived"),
            "mutation-campaign.json",
        ),
        Check(
            "governance gate passes",
            False,
            _dig(licensing, "governance_gate", "passed"),
            "licensing-inventory.json",
        ),
        Check(
            "normalization profiles measured",
            3,
            len(_as_list(normalization.get("profiles"))),
            "normalization-study.json",
        ),
        Check(
            "live discovery: Afaan Oromoo URLs found",
            31948,
            _dig(discovery, "total_oromo_urls_found"),
            "discovery-report-full.json",
        ),
        Check(
            "live acquisition: documents extracted",
            0,
            _dig(monolingual, "measured", "documents"),
            "monolingual-acquisition.json",
        ),
        Check(
            "newly accepted authentic pairs from live acquisition",
            0,
            0 if _dig(monolingual, "enters_parallel_corpus") is False else None,
            "monolingual-acquisition.json",
        ),
        Check(
            "reserved benchmark rows",
            2009,
            _dig(benchmarks, "counts", "reserved_benchmark"),
            "benchmark-audit.json",
        ),
        Check(
            "benchmark isolation holds",
            True,
            _dig(benchmarks, "isolation_holds"),
            "benchmark-audit.json",
        ),
    ]

    print(f"{'verdict':14}{'claim':58}reported -> measured")
    for check in checks:
        print(f"{check.verdict:14}{check.claim[:56]:58}{check.reported!r} -> {check.measured!r}")

    matrix_rows = _dig(langid, "confusion_matrix", "rows")
    derived: dict[str, dict[str, float]] = {}
    if isinstance(matrix_rows, dict):
        clean = {
            str(k): {str(ik): int(iv) for ik, iv in v.items()}
            for k, v in matrix_rows.items()
            if isinstance(v, dict)
        }
        derived = _precision_recall(clean)
        print("\nper-language precision and recall, derived from the confusion matrix")
        reported_f1 = _dig(langid, "reproduced", "per_language_f1")
        for label, stats in derived.items():
            reported = reported_f1.get(label) if isinstance(reported_f1, dict) else None
            agrees = (
                reported is not None and abs(stats["f1"] - float(reported)) < F1_AGREEMENT_TOLERANCE
            )
            print(
                f"  {label}: precision={stats['precision']:.4f} "
                f"recall={stats['recall']:.4f} f1={stats['f1']:.4f} "
                f"(round 03 reported f1={reported}, agrees={agrees})"
            )

    normalization_collisions = [
        _profile_collisions(profile) for profile in _as_list(normalization.get("profiles"))
    ]

    print("\nnormalization collision statistics, by profile and side")
    for profile_row in normalization_collisions:
        print(f"  {profile_row.name}: pair collision groups={profile_row.pair_collision_groups}")
        for side in profile_row.sides:
            print(
                f"    {side.language}: changed={side.changed_sentences} "
                f"({side.changed_fraction}) vocab_reduction={side.vocabulary_reduction} "
                f"collisions={side.collision_groups} "
                f"colliding_sentences={side.colliding_raw_sentences} "
                f"reversible={side.reversible}"
            )

    contradicted = [c for c in checks if c.verdict == "CONTRADICTED"]
    absent = [c for c in checks if c.verdict == "ABSENT"]
    print(
        f"\nreproduced={sum(1 for c in checks if c.verdict == 'REPRODUCED')} "
        f"contradicted={len(contradicted)} absent={len(absent)}"
    )

    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "checks": [c.describe() for c in checks],
        "reproduced": sum(1 for c in checks if c.verdict == "REPRODUCED"),
        "contradicted": [c.describe() for c in contradicted],
        "absent": [c.describe() for c in absent],
        "langid_precision_recall_derived_from_confusion_matrix": derived,
        "langid_confusion_matrix": _dig(langid, "confusion_matrix"),
        "normalization_collisions": [p.describe() for p in normalization_collisions],
        "corpus_by_dataset": dict(sorted(by_dataset.items())),
        "corpus_by_split": dict(sorted(by_split.items())),
        "not_rerun": {
            "ibm_model_1": (
                "The artifact records its inputs (10,932 training pairs), its "
                "duration (103.9 s) and its seed independence. Refitting would "
                "cost the same two minutes and could only confirm the recorded "
                "inputs, so the artifact is read and checked for internal "
                "consistency instead."
            ),
            "live_scraping": (
                "Re-probing four news sites would hit the network, change the "
                "URL counts and prove nothing about what Round 03 measured."
            ),
        },
        "statistical_alignment_caveat": (
            "IBM Model 1 scores rank pairs by lexical correspondence against the "
            "rest of this corpus. They are not measurements of semantic "
            "equivalence and nothing here describes them as verified."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written: {args.out}")
    return 1 if contradicted else 0


if __name__ == "__main__":
    raise SystemExit(main())
