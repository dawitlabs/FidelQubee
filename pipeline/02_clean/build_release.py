"""Build the immutable corpus release candidate.

Writes the release data under ``data/releases/<id>/``, which git ignores, and
the manifest to both that directory and ``docs/releases/<id>.json``, which git
tracks. The manifest holds no sentences: source checksums, configuration,
counts, content hashes and the open limitations. That is what lets someone who
obtains the sources under their own licences rebuild this exact corpus and prove
it matches.

Nothing is published or distributed.

Usage::

    uv run python pipeline/02_clean/build_release.py
    uv run python pipeline/02_clean/build_release.py --verify
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from fidelqubee.collection.schema import ParallelRecord, read_jsonl
from fidelqubee.collection.splits import DEFAULT_SEED, SplitRatios
from fidelqubee.corpus import release as release_module
from fidelqubee.normalization import study
from fidelqubee.quality import annotation

CORPUS = Path("data/processed/corpus.jsonl")
ACQUISITION = Path("data/raw/acquisition-manifest.json")
RELEASES = Path("data/releases")
TRACKED_MANIFESTS = Path("docs/releases")


def known_limitations() -> list[dict[str, object]]:
    """Every defect this candidate is known to carry, with its measurement.

    A release candidate earns the name by having these written down rather than
    resolved. Each one keeps its number so a later candidate can be compared
    against it.
    """
    return [
        {
            "id": "human-validation-absent",
            "severity": "blocking for any quality claim",
            "measured": "0 of 360 prepared worksheet rows reviewed, 0 reviewers recruited",
            "detail": (
                "No bilingual speaker has read any pair. Semantic equivalence is "
                "unverified, and the statistical signals standing in for it score "
                "AUC 0.487 against a flipped negation, below chance."
            ),
            "remedy": "pipeline/02_clean/build_annotation_worksheets.py has the worksheets ready",
        },
        {
            "id": "licensing-decision-pending",
            "severity": "blocking for publication",
            "measured": "11,251 pairs, 79.03% of the corpus and 92.51% of training",
            "detail": (
                "The AAU repository permits research and educational use and is not "
                "the rights holder of the underlying Jehovah's Witnesses "
                "publications, whose terms grant personal non-commercial use to an "
                "individual reader and do not mention research. Local research use "
                "therefore rests on a text-and-data-mining or research exception "
                "rather than on a licence, and the governance gate fails until the "
                "university accepts that basis in writing."
            ),
            "remedy": (
                "Two pending decisions are recorded in "
                "artifacts/round03/licensing-inventory.json for the owner to settle. "
                "No licence file has been added to this repository."
            ),
        },
        {
            "id": "train-test-domain-mismatch",
            "severity": "high",
            "measured": "train 92.51% religious, validation 99.47%, test 20.91%",
            "detail": (
                "Training is near-uniform religious text while the test split is "
                "79.09% public health, so a test score measures domain transfer. "
                "Model selection on the validation split selects for religious "
                "performance, since it holds 3 public-health records out of 569."
            ),
            "remedy": (
                "Corpus variants A to D are prepared; a stratified selection set "
                "should be carved from the training pool before variants are compared"
            ),
        },
        {
            "id": "adjacent-sentence-exposure",
            "severity": "low",
            "measured": (
                "6 adjacent source-line pairs above 30% token overlap straddle the "
                "train boundary: 4 in aau_jw_bible, 2 in tico19"
            ),
            "detail": (
                "The AAU files carry no document metadata, so all 11,251 of their "
                "records became groups of one and the leakage gate had nothing to "
                "hold together. Adjacent lines are 3.5 times more related than "
                "random ones, though the median adjacent overlap is zero."
            ),
            "remedy": (
                "conservative_group_ids joins the related chains and is deliberately "
                "not applied here: applying it moves records between splits, which "
                "would invalidate every Phase D, E, F and H measurement taken on "
                "these splits. It belongs to the next candidate, measured afresh."
            ),
        },
        {
            "id": "non-religious-data-ceiling",
            "severity": "high for generalization",
            "measured": "819 trainable non-religious pairs",
            "detail": (
                "All non-religious data is TICO-19, and 2,044 of its records are "
                "reserved official test rows. Variant D is reported as a ceiling "
                "rather than offered as a dataset."
            ),
            "remedy": (
                "Phase C established that fanamc.com and BBC publish Afaan Oromoo "
                "that their sitemaps omit, and that VOA Afaan Oromoo has 31,629 "
                "URLs. All of it is monolingual, so it needs alignment work, not "
                "just acquisition."
            ),
        },
        {
            "id": "dialect-coverage-unknown",
            "severity": "medium",
            "measured": "0 of 14,236 records carry a dialect label",
            "detail": (
                "gaz_Latn names West Central Oromo specifically, one member of ISO "
                "639-3 orm. Whether the corpus is West Central, mixed, or something "
                "else is unknown, and the language identifier cannot tell us: it "
                "abstained on 0.0000 of deliberately mixed gaz and som text and "
                "split it 1,132 to 968, a near coin flip answered confidently."
            ),
            "remedy": "the annotation rubric's dialect_observation field asks directly",
        },
        {
            "id": "pretraining-contamination-inherited",
            "severity": "unresolvable",
            "measured": "not quantifiable from here",
            "detail": (
                "FLORES-200 and TICO-19 predate NLLB-200's and mBART-50's training "
                "data and may sit inside it. Our deduplication protects our corpus "
                "from our benchmarks; it cannot protect a pretrained checkpoint "
                "from them."
            ),
            "remedy": (
                "none available. No result from this project will be described as "
                "contamination-free."
            ),
        },
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--acquisition", type=Path, default=ACQUISITION)
    parser.add_argument("--releases", type=Path, default=RELEASES)
    parser.add_argument("--tracked", type=Path, default=TRACKED_MANIFESTS)
    parser.add_argument("--release-id", default=release_module.RELEASE_ID)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="rebuild and compare against the tracked manifest instead of writing",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    records: list[ParallelRecord] = list(read_jsonl(args.corpus))
    print(f"{len(records)} pairs read from {args.corpus}")

    default_profile = next(p for p in study.profiles() if p.name == "default")
    config = release_module.configuration(
        normalization_profile=default_profile.name,
        amharic_rules=[rule.name for rule in default_profile.amharic.rules],
        oromo_rules=[rule.name for rule in default_profile.oromo.rules],
        lossy_steps=default_profile.lossy_steps,
        lid_detector="fidelqubee script-and-profile detector, Round 02",
        alignment={
            "model": "IBM Model 1, both directions",
            "iterations": 8,
            "min_count": 2,
            "fitted_on": "the 10,932 training pairs only",
            "role": "statistical ranking signal, not verified semantic equivalence",
        },
        ratios=SplitRatios(),
        split_seed=DEFAULT_SEED,
        reserved=[
            "flores200 dev and devtest, 2,009 pairs held out by construction",
            "tico19 official test, 2,044 records forced into our test split",
        ],
    )
    status = annotation.programme_status(rows_written=360, rows_returned=0, reviewers_recruited=0)

    built = release_module.build(
        records,
        release_id=args.release_id,
        manifest_path=args.acquisition,
        config=config,
        human_validation=status,
        known_limitations=known_limitations(),
    )

    backfill = built.backfill
    print(
        f"provenance checksums: {backfill.empty_before} empty, "
        f"{backfill.filled_by_path} filled from the exact file, "
        f"{backfill.filled_by_archive} from the source archive, "
        f"{backfill.still_empty} still empty"
    )
    if backfill.unmatched_paths:
        print(f"  unmatched source paths: {backfill.unmatched_paths}")

    manifest = built.manifest()
    hashes = manifest["content_hashes"]
    assert isinstance(hashes, dict)
    counts = manifest["counts"]
    assert isinstance(counts, dict)
    print(f"source files recorded: {len(built.source_files)}")
    print(f"content hash: {hashes['order_independent']}")
    print(f"splits: {counts['by_split']}")
    print(f"licences: {counts['by_license']}")
    print(f"known limitations: {len(built.known_limitations)}")
    for limitation in built.known_limitations:
        print(f"  [{limitation['severity']}] {limitation['id']}: {limitation['measured']}")

    tracked = args.tracked / f"{args.release_id}.json"
    if args.verify:
        if not tracked.exists():
            print(f"no tracked manifest at {tracked}")
            return 1
        recorded = json.loads(tracked.read_text(encoding="utf-8"))
        result = release_module.verify(built, recorded)
        print(f"\nverification: {result}")
        return 0 if result["content_matches"] and result["record_count_matches"] else 1

    try:
        written = release_module.write(built, args.releases)
    except FileExistsError as error:
        print(f"\n{error}")
        return 1
    print(f"\nwritten: {written['corpus']}")
    print(f"written: {written['manifest']}")

    tracked.parent.mkdir(parents=True, exist_ok=True)
    tracked.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written: {tracked} (tracked in git; metadata only, no sentences)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
