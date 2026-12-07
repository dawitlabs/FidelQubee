"""Break each important gate on purpose and record whether it noticed.

A test suite that has never failed is not evidence. Every gate below is mutated
in the source, the tests that should catch it are run, and the actual result is
recorded: SURVIVED means the mutation went undetected and the gate is not
protecting what it claims to.

**Files are copied aside and restored from the copy, never from git.** A git
checkout would discard uncommitted work in the same file, and the restore runs
in a finally block with a checksum comparison afterwards, because a mutation
left behind is worse than a mutation never tried.

Usage::

    uv run python scripts/mutation_campaign.py
    uv run python scripts/mutation_campaign.py --only numeral-mismatch-blind
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

OUT = Path("artifacts/round03/mutation-campaign.json")
TIMEOUT = 600


@dataclass(frozen=True, slots=True)
class Mutation:
    """One deliberate defect, and the gate that should object to it."""

    name: str
    gate: str
    path: Path
    find: str
    replace: str
    tests: tuple[str, ...]
    why: str


MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        name="numeral-mismatch-blind",
        gate="numeral consistency between the two sides",
        path=Path("src/fidelqubee/quality/signals.py"),
        find="matched=am_counts == om_counts,",
        replace="matched=True,",
        tests=("tests/unit/test_quality_signals.py",),
        why=(
            "digit_mismatch is the largest single rejection reason in the whole "
            "pipeline, 28 of TICO-19's 55 lost test rows, so a blind numeral check "
            "would let through exactly the errors the corpus is cleanest of."
        ),
    ),
    Mutation(
        name="vowel-length-gate-case-blind",
        gate="Afaan Oromoo vowel length and gemination are phonemic",
        path=Path("src/fidelqubee/normalization/oromo.py"),
        find="for m in _LETTER_RUN.finditer(text.casefold())",
        replace="for m in _LETTER_RUN.finditer(text)",
        tests=("tests/unit/test_normalization_study.py",),
        why=(
            "This is the exact defect found in Phase F: matching case-sensitively "
            "hid 261 word occurrences across 253 sentences, Eeyyee among them, and "
            "let a collapsed word-initial long vowel pass the project's central "
            "linguistic invariant."
        ),
    ),
    Mutation(
        name="invisible-characters-narrowed",
        gate="no zero-width character survives normalization",
        path=Path("src/fidelqubee/normalization/rules.py"),
        find="    0x2060,  # WORD JOINER",
        replace="    # 0x2060 removed by mutation",
        tests=("tests/unit/test_normalization_study.py",),
        why=(
            "The original set missed U+2060 and it reached production text in 8 "
            "records. An invisible character makes a token byte-distinct from and "
            "visually identical to another."
        ),
    ),
    Mutation(
        name="whitespace-edit-count-inflated",
        gate="the per-rule audit trail counts real changes",
        path=Path("src/fidelqubee/normalization/rules.py"),
        find='        if match.group(0) != " ":\n            changes += 1',
        replace="        changes += 1",
        tests=("tests/unit/test_normalization_study.py",),
        why=(
            "The inflating version claimed 14,231 of 14,236 Amharic sentences "
            "touched where the rule changed 358. An audit trail that inflates is "
            "worse than none, because it is the number that gets quoted."
        ),
    ),
    Mutation(
        name="benchmark-duplicate-counted-as-loss",
        gate="every official benchmark row is accounted for",
        path=Path("src/fidelqubee/audit/benchmarks.py"),
        find="if key not in wanted or key in kept_keys or key in counted:",
        replace="if key not in wanted or key in counted:",
        tests=("tests/unit/test_benchmark_audit.py",),
        why=(
            "The bug this audit found in itself: a dropped duplicate of a kept "
            "sentence counted as missing, which produced minus one unaccounted row."
        ),
    ),
    Mutation(
        name="split-leakage-gate-disabled",
        gate="no document group straddles two splits",
        path=Path("src/fidelqubee/audit/benchmarks.py"),
        find="straddling_groups=straddling,",
        replace="straddling_groups=0,",
        tests=("tests/unit/test_benchmark_audit.py",),
        why=(
            "Reporting zero straddling groups unconditionally is what a broken "
            "leakage gate looks like from the outside: green, and blind."
        ),
    ),
    Mutation(
        name="variant-weight-cap-ignored",
        gate="no training example exceeds the declared weight ceiling",
        path=Path("src/fidelqubee/corpus/variants.py"),
        find="min(weight / lightest, max_weight)",
        replace="weight / lightest",
        tests=("tests/unit/test_corpus_variants.py",),
        why=(
            "Found by a test during Phase H: capping before normalizing let a "
            "declared ceiling of 3.0 produce a weight of 4.44."
        ),
    ),
    Mutation(
        name="variant-identity-check-permissive",
        gate="every variant is a view of one corpus",
        path=Path("src/fidelqubee/corpus/variants.py"),
        find='"all_variants_are_views_of_one_corpus": not outside and not conflicts,',
        replace='"all_variants_are_views_of_one_corpus": True,',
        tests=("tests/unit/test_corpus_variants.py",),
        why=(
            "This check is the only thing stopping a variant inventing a pair or "
            "moving one into another split, which is how leakage would enter."
        ),
    ),
    Mutation(
        name="release-rebuilt-in-place",
        gate="a release identifier is never rebuilt over",
        path=Path("src/fidelqubee/corpus/release.py"),
        find="if target.exists():",
        replace="if False:",
        tests=("tests/unit/test_corpus_release.py",),
        why=(
            "A candidate that can be rebuilt in place makes every recorded defect "
            "unverifiable, because nobody can tell whether rc1 still has it."
        ),
    ),
    Mutation(
        name="content-hash-order-dependent",
        gate="the corpus content hash does not depend on write order",
        path=Path("src/fidelqubee/corpus/release.py"),
        find="    digests = sorted(",
        replace="    digests = list(",
        tests=("tests/unit/test_corpus_release.py",),
        why=(
            "An order-dependent content hash reports a reordered but identical "
            "rebuild as a different corpus, so reproducibility could never be shown."
        ),
    ),
    Mutation(
        name="missing-provenance-checksum-accepted",
        gate="provenance identifies the source bytes, not just a path",
        path=Path("src/fidelqubee/corpus/release.py"),
        find="still_empty = sum(1 for record in out if not record.provenance.file_checksum)",
        replace="still_empty = 0",
        tests=("tests/unit/test_corpus_release.py",),
        why=(
            "Round 02 shipped 14,236 empty checksums and nothing objected. Hiding "
            "the count is how that stays invisible."
        ),
    ),
    Mutation(
        name="kappa-undefined-reported-as-agreement",
        gate="inter-annotator agreement reports undefined rather than a number",
        path=Path("src/fidelqubee/quality/annotation.py"),
        find="    if expected_disagreement == 0.0:",
        replace="    if False:",
        tests=("tests/unit/test_annotation.py",),
        why=(
            "With no variance, kappa divides by zero. Returning a number there "
            "would report a chance-corrected result computed from no chance, and "
            "nobody can sanity-check a kappa by eye."
        ),
    ),
    Mutation(
        name="ordinal-agreement-treated-as-categorical",
        gate="ordinal scales are weighted by distance",
        path=Path("src/fidelqubee/quality/annotation.py"),
        find="    if not ordinal:\n        return 1.0",
        replace="    if True:\n        return 1.0",
        tests=("tests/unit/test_annotation.py",),
        why=(
            "Treating a five-point scale as unordered categories reports two "
            "reviewers who nearly agree as two who do not, which would make the "
            "corpus look more disputed than it is."
        ),
    ),
    Mutation(
        name="review-frames-pooled",
        gate="the difficult frame never reuses a random-frame row",
        path=Path("src/fidelqubee/quality/annotation.py"),
        find="        if record.pair_id not in taken and difficulty.get(record.pair_id)",
        replace="        if difficulty.get(record.pair_id)",
        tests=("tests/unit/test_annotation.py",),
        why=(
            "Pooling a deliberately biased sample with a fair one gives the biased "
            "number the authority of the fair one, and no later reader could detect it."
        ),
    ),
    Mutation(
        name="language-token-embeddings-tied-together",
        gate="the two new language tokens start as different vectors",
        path=Path("src/fidelqubee/models/mbart_adaptation.py"),
        find="            perturbation = torch.randn(centroid.shape, generator=generator) * noise",
        replace="            perturbation = torch.zeros(centroid.shape)",
        tests=("tests/unit/test_mbart_adaptation.py",),
        why=(
            "Two tokens that must come to mean different things cannot start as the "
            "same vector: their gradients stay identical and nothing in training "
            "breaks the symmetry."
        ),
    ),
    Mutation(
        name="logits-bias-resize-unchecked",
        gate="final_logits_bias grows with the vocabulary",
        path=Path("src/fidelqubee/models/mbart_adaptation.py"),
        find="    model.resize_token_embeddings(after)",
        replace=(
            "    model.resize_token_embeddings(after)\n"
            "    if getattr(model, 'final_logits_bias', None) is not None:\n"
            "        model.final_logits_bias = model.final_logits_bias[:, :before]"
        ),
        tests=("tests/unit/test_mbart_adaptation.py",),
        why=(
            "It is a buffer rather than a parameter, so a stale one survives an "
            "encoder-only forward pass and fails when logits are produced, which is "
            "after training has started. The mutation leaves the buffer at the old "
            "width, which is exactly what a transformers version that does not grow "
            "it would do."
        ),
    ),
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(tests: Sequence[str]) -> tuple[bool, str]:
    """Run pytest on specific files. True means the tests passed."""
    process = subprocess.run(
        [".venv/bin/python", "-m", "pytest", "-x", "-q", *tests],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    tail = (process.stdout or process.stderr).strip().splitlines()
    return process.returncode == 0, tail[-1] if tail else ""


def apply_mutation(mutation: Mutation) -> dict[str, object]:
    """Mutate, test, restore. The restore is guaranteed and then verified."""
    original = mutation.path.read_text(encoding="utf-8")
    occurrences = original.count(mutation.find)
    if occurrences != 1:
        return {
            "mutation": mutation.name,
            "gate": mutation.gate,
            "status": "NOT APPLIED",
            "detail": (
                f"anchor occurs {occurrences} times in {mutation.path}; a mutation "
                "must target exactly one site"
            ),
            "why_it_matters": mutation.why,
        }

    before = _digest(mutation.path)
    with tempfile.TemporaryDirectory() as directory:
        backup = Path(directory) / mutation.path.name
        shutil.copy2(mutation.path, backup)
        try:
            mutation.path.write_text(
                original.replace(mutation.find, mutation.replace), encoding="utf-8"
            )
            passed, summary = _run(mutation.tests)
        finally:
            shutil.copy2(backup, mutation.path)

    after = _digest(mutation.path)
    if after != before:
        raise RuntimeError(f"{mutation.path} was not restored correctly: {before} -> {after}")

    return {
        "mutation": mutation.name,
        "gate": mutation.gate,
        "file": str(mutation.path),
        "tests": list(mutation.tests),
        "status": "SURVIVED" if passed else "CAUGHT",
        "detail": summary,
        "why_it_matters": mutation.why,
        "file_restored": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", metavar="NAME")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    selected = MUTATIONS
    if args.only:
        names = set(args.only)
        unknown = names - {mutation.name for mutation in MUTATIONS}
        if unknown:
            raise SystemExit(f"unknown mutation(s): {sorted(unknown)}")
        selected = tuple(m for m in MUTATIONS if m.name in names)

    print(f"{len(selected)} mutation(s); each file is copied aside and restored\n")
    results: list[dict[str, object]] = []
    for index, mutation in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] {mutation.name} ... ", end="", flush=True)
        result = apply_mutation(mutation)
        results.append(result)
        print(f"{result['status']}  ({result.get('detail', '')})")

    caught = sum(1 for result in results if result["status"] == "CAUGHT")
    survived = [result for result in results if result["status"] == "SURVIVED"]
    not_applied = [result for result in results if result["status"] == "NOT APPLIED"]

    print(f"\ncaught {caught} of {len(results)}")
    if survived:
        print("SURVIVED, meaning these gates are not protecting what they claim:")
        for result in survived:
            print(f"  {result['mutation']}: {result['gate']}")
    if not_applied:
        print("not applied:")
        for result in not_applied:
            print(f"  {result['mutation']}: {result['detail']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "mutations": len(results),
                "caught": caught,
                "survived": len(survived),
                "not_applied": len(not_applied),
                "method": (
                    "Each mutation is written into the source, the tests that should "
                    "object are run, and the file is restored from a copy taken "
                    "beforehand and verified by checksum. Never restored from git, "
                    "which would discard uncommitted work in the same file."
                ),
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwritten: {args.out}")
    return 0 if not survived and not not_applied else 1


if __name__ == "__main__":
    raise SystemExit(main())
