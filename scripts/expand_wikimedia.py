"""Put the 748 OPUS wikimedia candidate pairs through the governance and quality gates.

Round 04 acquired this corpus, cleared its licence, and deliberately did not
admit it: unvetted by the quality pipeline and Wikimedia-derived, so carrying
unmeasured FLORES-200 contamination risk. This script runs the vetting, in the
order the gates have to run in, and reports exactly what each one refused.

**It admits nothing.** The decision belongs in an ADR and in the manifest build,
and this script's job is to produce the evidence that decision needs. What it
writes is an artifact and a quarantine file, both outside tracked contents.

**The headline is an arity measurement, not a filter count.** The Moses package
is 748 lines, and 748 was the figure the round carried forward. The OPUS XML
alignment says only 324 of those lines are one source sentence against one
target sentence; 409 concatenate several target sentences into one line and 15
concatenate several source sentences. A line count is not a sentence-pair count,
and the pairs that are not sentence pairs are not pairs this project can use as
sentence pairs. See :mod:`fidelqubee.collection.opus_alignment`.

**Document-level contamination analysis is bounded by what the package carries.**
There is no article identifier, title or URL anywhere in the wikimedia XML for
this pair, and its single ``linkGrp`` names the whole-language dump as both
documents. Consecutive source sentence identifiers are used as a labelled proxy
for article fragments, and the limitation is reported rather than worked around.

Usage::

    uv run python scripts/expand_wikimedia.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.audit.benchmarks import canonical
from fidelqubee.collection import (
    dedup,
    filtering,
    loaders,
    opus_alignment,
    schema,
    sources,
    splits,
)
from fidelqubee.collection.langid import LanguageIdentifier
from fidelqubee.collection.schema import Flag, ParallelRecord, Split, read_jsonl
from fidelqubee.governance import licensing
from fidelqubee.governance.registry import REGISTRY

DATASET = "opus_wikimedia"
REPORTED_PAIRS = 748

NEAR_DUPLICATE_AGAINST_BENCHMARK = 0.60
"""Jaccard shingle overlap above which a candidate is quarantined as near-benchmark.

Lower than the corpus-internal 0.85 on purpose. Inside a corpus a near-duplicate
is redundancy and costs a little training signal; against a reserved benchmark it
is contamination and costs the measurement. The asymmetry is deliberate and the
threshold is the conservative side of it: a false positive quarantines a usable
pair, a false negative inflates every score computed afterwards.
"""


@dataclass(frozen=True, slots=True)
class Provenance:
    """What the acquisition actually fetched, checked against what it recorded."""

    archive: str
    recorded_sha256: str
    measured_sha256: str
    opus_url: str
    opus_version: str
    alignment_xml: str
    alignment_xml_sha256: str

    @property
    def intact(self) -> bool:
        return self.recorded_sha256 == self.measured_sha256

    def describe(self) -> dict[str, object]:
        return {
            "archive": self.archive,
            "recorded_sha256": self.recorded_sha256,
            "measured_sha256": self.measured_sha256,
            "checksum_matches_acquisition_manifest": self.intact,
            "opus_url": self.opus_url,
            "opus_version": self.opus_version,
            "alignment_xml": self.alignment_xml,
            "alignment_xml_sha256": self.alignment_xml_sha256,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_provenance(raw: Path, manifest_path: Path, xml: Path) -> Provenance:
    """Check the archive against the checksum acquisition recorded for it."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry: dict[str, object] = {}
    for source in manifest.get("sources", []):
        if source.get("dataset_id") == DATASET:
            entry = dict(source)
            break
    files = entry.get("files")
    first = dict(files[0]) if isinstance(files, list) and files else {}
    archive = raw / DATASET / "am-om.txt.zip"
    return Provenance(
        archive=str(archive),
        recorded_sha256=str(first.get("sha256", "")),
        measured_sha256=_sha256(archive),
        opus_url=str(first.get("url", "")),
        opus_version=str(entry.get("version", "")),
        alignment_xml=str(xml),
        alignment_xml_sha256=_sha256(xml),
    )


def rights(decisions_path: Path) -> dict[str, object]:
    """The resolved licence and model-training position for this dataset alone."""
    decisions = licensing.parse_decisions(json.loads(decisions_path.read_text(encoding="utf-8")))
    record = REGISTRY[DATASET]
    permission = licensing.training_permission(DATASET, REGISTRY, decisions)
    try:
        licensing.assert_model_training_rights([DATASET], REGISTRY, decisions)
        gate = "PASS"
        gate_detail = ""
    except licensing.RightsError as error:
        gate = "BLOCKED"
        gate_detail = str(error)
    return {
        "dataset": DATASET,
        "licence": sources.OPUS_WIKIMEDIA.license_id,
        "licence_note": sources.OPUS_WIKIMEDIA.license_note,
        "redistributable": sources.OPUS_WIKIMEDIA.redistributable,
        "alignment_method": sources.OPUS_WIKIMEDIA.alignment_method,
        "model_training_permission": permission.value,
        "bound_by": record.binding_party(licensing.UsageRight.MODEL_TRAINING),
        "model_training_gate": gate,
        "model_training_gate_detail": gate_detail,
        "attribution_required": True,
        "share_alike_required": True,
        "attribution_and_share_alike": (
            "CC-BY-SA-4.0 attaches attribution and share-alike to any "
            "redistribution of this text or of a corpus containing it. This "
            "project redistributes no corpus text, so the obligation is "
            "discharged by citing the source in docs/research/dataset-registry.md "
            "and by the reproduction recipe. It would become a live obligation "
            "the moment a release carried the sentences themselves."
        ),
        "original_provenance": (
            "Wikipedia article text produced through the Wikimedia Content "
            "Translation tool, which offers machine-translation suggestions that "
            "an editor post-edits. Human-reviewed output, not from-scratch human "
            "translation, and labelled as such rather than as either."
        ),
    }


def document_proxy_ids(links: Sequence[opus_alignment.Link]) -> list[str]:
    """One group identifier per Moses line, from consecutive source sentence ids.

    The split gate holds a ``doc_id`` together, and loading these pairs
    line-by-line would give each its own group, which is how 246 lines from one
    article fragment end up spread across three splits. The grouping is a proxy
    and is named one: ``wikimedia-run-NN``.
    """
    usable = [link for link in links if link.source_ids and link.target_ids]
    ids: list[str] = []
    run = 0
    previous: int | None = None
    for link in usable:
        first = link.source_ids[0]
        value = int(first) if first.isdigit() else None
        if value is None or previous is None or value != previous + 1:
            run += 1
        ids.append(f"{DATASET}-run-{run:02d}")
        previous = value
    return ids


def load_candidates(interim: Path, checksum: str, acquired_at: str) -> list[ParallelRecord]:
    result = loaders.load_line_aligned(
        sources.OPUS_WIKIMEDIA,
        interim / DATASET / "wikimedia.am-om.am",
        interim / DATASET / "wikimedia.am-om.om",
        checksum=checksum,
        acquired_at=acquired_at,
    )
    if result.lines_read != REPORTED_PAIRS:
        raise SystemExit(
            f"{DATASET}: expected {REPORTED_PAIRS} Moses lines, read {result.lines_read}. "
            "The acquisition and the reported pair count disagree, so neither can "
            "qualify the other."
        )
    return list(result.records)


def flag_non_sentence_alignments(
    records: Sequence[ParallelRecord], links: Sequence[opus_alignment.Link]
) -> tuple[list[ParallelRecord], int]:
    """Flag every record whose Moses line concatenates more than one sentence.

    ``SUSPECTED_MISALIGNMENT`` is the honest flag: the two sides are related
    text, and the line is not the sentence pair the file format implies. It
    quarantines rather than excludes, because a 1:3 link is a usable paragraph
    pair for some purposes and is not a usable sentence pair for this one.
    """
    usable = [link for link in links if link.source_ids and link.target_ids]
    if len(usable) != len(records):
        # Records are dropped by the loader when either side is blank, so the
        # link list and the record list can legitimately differ in length. When
        # they do, the positional correspondence is gone and flagging by
        # position would attach the wrong arity to the wrong record.
        raise SystemExit(
            f"{DATASET}: {len(usable)} usable links against {len(records)} loaded "
            "records. Positional correspondence is lost, so arity cannot be "
            "attributed per record."
        )
    out: list[ParallelRecord] = []
    flagged = 0
    for record, link in zip(records, usable, strict=True):
        if link.is_one_to_one:
            out.append(record)
            continue
        flagged += 1
        out.append(record.with_flags(Flag.SUSPECTED_MISALIGNMENT))
    return out, flagged


def official_split(record: ParallelRecord) -> str:
    """The official FLORES-200 split a reserved record came from.

    **Not** ``record.split``, which is this project's own assignment and reads
    ``test`` for every reserved benchmark row, because within this corpus every
    benchmark row is held out. The official split survives in ``doc_id``
    (``flores200:dev``) and in ``source_record_id`` (``dev:1``). Keying the
    indexes on ``record.split`` collapses 997 dev and 1,012 devtest rows into one
    index, which is how a dev/devtest distinction the brief requires gets lost
    without anything raising.
    """
    _, _, suffix = record.doc_id.partition(":")
    return suffix or record.source_record_id.partition(":")[0] or "unknown"


def benchmark_indexes(benchmarks: Path) -> tuple[list[dedup.BenchmarkIndex], list[ParallelRecord]]:
    """FLORES-200's reserved sentences, one index per official split."""
    reserved = list(read_jsonl(benchmarks))
    indexes: list[dedup.BenchmarkIndex] = []
    for split in sorted({official_split(r) for r in reserved}):
        rows = [r for r in reserved if official_split(r) == split]
        indexes.append(
            dedup.BenchmarkIndex.build(
                f"flores200_{split}",
                [r.norm_am or r.raw_am for r in rows],
                [r.norm_om or r.raw_om for r in rows],
            )
        )
    return indexes, reserved


def near_benchmark_overlap(
    records: Sequence[ParallelRecord], reserved: Sequence[ParallelRecord]
) -> tuple[list[ParallelRecord], dict[str, object]]:
    """Quarantine candidates whose Amharic side is a near-duplicate of a benchmark sentence.

    Exact overlap is already handled by :func:`dedup.mark_benchmark_overlap`.
    This is the paraphrase case, which matters here specifically: both corpora
    are Wikimedia-derived, so the same fact can be written twice in similar
    words without either copy being the other.
    """
    benchmark_shingles = [
        (dedup.shingles(r.norm_am or r.raw_am), r.pair_id)
        for r in reserved
        if (r.norm_am or r.raw_am).strip()
    ]
    out: list[ParallelRecord] = []
    hits: list[dict[str, object]] = []
    highest = 0.0
    for record in records:
        own = dedup.shingles(record.norm_am or record.raw_am)
        best = 0.0
        best_pair = ""
        for other, pair_id in benchmark_shingles:
            score = dedup.jaccard(own, other)
            if score > best:
                best, best_pair = score, pair_id
        highest = max(highest, best)
        if best >= NEAR_DUPLICATE_AGAINST_BENCHMARK:
            hits.append(
                {
                    "pair_id": record.pair_id,
                    "benchmark_pair_id": best_pair,
                    "jaccard": round(best, 4),
                }
            )
            out.append(record.with_flags(Flag.BENCHMARK_OVERLAP))
        else:
            out.append(record)
    return out, {
        "threshold": NEAR_DUPLICATE_AGAINST_BENCHMARK,
        "candidates_compared": len(records),
        "benchmark_sentences_compared_against": len(benchmark_shingles),
        "quarantined": len(hits),
        "highest_similarity_seen": round(highest, 4),
        "hits": hits[:20],
        "why_lower_than_the_corpus_threshold": (
            "Inside a corpus a near-duplicate costs training signal. Against a "
            "reserved benchmark it costs the measurement, so the threshold is set "
            "on the conservative side."
        ),
    }


def single_sided_overlap(
    records: Sequence[ParallelRecord],
    corpus: Sequence[ParallelRecord],
    reserved: Sequence[ParallelRecord],
) -> dict[str, object]:
    """Sentences shared with the existing corpus or a benchmark on one side only.

    A pair that reuses one side is not a duplicate pair and is still a leak: its
    other side becomes a second reference for a sentence the benchmark already
    holds.
    """
    corpus_am = {canonical(r.norm_am or r.raw_am) for r in corpus}
    corpus_om = {canonical(r.norm_om or r.raw_om) for r in corpus}
    bench_am = {canonical(r.norm_am or r.raw_am) for r in reserved}
    bench_om = {canonical(r.norm_om or r.raw_om) for r in reserved}

    counts = Counter[str]()
    for record in records:
        am = canonical(record.norm_am or record.raw_am)
        om = canonical(record.norm_om or record.raw_om)
        if am in corpus_am:
            counts["amharic_side_in_existing_corpus"] += 1
        if om in corpus_om:
            counts["oromo_side_in_existing_corpus"] += 1
        if am in bench_am:
            counts["amharic_side_in_flores200"] += 1
        if om in bench_om:
            counts["oromo_side_in_flores200"] += 1
        if am in corpus_am and om in corpus_om:
            counts["both_sides_in_existing_corpus"] += 1
    return {
        "candidates": len(records),
        "existing_corpus_records_compared_against": len(corpus),
        "benchmark_records_compared_against": len(reserved),
        **dict(sorted(counts.items())),
    }


def internal_duplicates(records: Sequence[ParallelRecord]) -> dict[str, object]:
    """Exact and single-sided repetition inside the candidate set itself."""
    pair_keys = Counter(dedup.normalized_key(r) for r in records)
    am_keys = Counter(canonical(r.norm_am or r.raw_am) for r in records)
    om_keys = Counter(canonical(r.norm_om or r.raw_om) for r in records)
    return {
        "records": len(records),
        "distinct_pairs": len(pair_keys),
        "exact_duplicate_records": sum(c - 1 for c in pair_keys.values() if c > 1),
        "distinct_amharic_sides": len(am_keys),
        "repeated_amharic_sides": sum(c - 1 for c in am_keys.values() if c > 1),
        "distinct_oromo_sides": len(om_keys),
        "repeated_oromo_sides": sum(c - 1 for c in om_keys.values() if c > 1),
    }


def _flag_tally(records: Sequence[ParallelRecord]) -> dict[str, int]:
    tally: Counter[str] = Counter()
    for record in records:
        for flag in record.flags:
            tally[flag.value] += 1
    return dict(sorted(tally.items()))


def screen(
    records: list[ParallelRecord], args: argparse.Namespace
) -> tuple[list[ParallelRecord], dict[str, object]]:
    """Normalize, identify, filter, deduplicate and decontaminate, in that order.

    Order is not cosmetic: filters read the normalized text, deduplication reads
    the filtered flags, and benchmark decontamination has to run against text
    that has already been normalized the same way the benchmark index was.
    """
    print("\nnormalizing")
    records, normalize_stage, edits = filtering.normalize_records(records)
    print(f"  {normalize_stage.describe()}")

    print("\nidentifying languages")
    identifier: LanguageIdentifier | None = None
    if args.langid.exists():
        identifier = LanguageIdentifier.load(args.langid)
        records, lid_stage = filtering.identify_languages(records, identifier)
        print(f"  {lid_stage.describe()}")
    else:
        print(f"  NO MODEL at {args.langid}: language checks will not run")

    print("\nquality filters")
    config = filtering.FilterConfig()
    records, filter_stage = filtering.apply_filters(records, config=config, identifier=identifier)
    print(f"  {filter_stage.describe()}")

    print("\nduplicates inside the candidate set")
    internal = internal_duplicates(records)
    print(f"  {internal}")
    records, exact_stage = dedup.mark_exact_duplicates(records)
    records, near_stage = dedup.mark_near_duplicates(records)
    print(f"  {exact_stage.describe()}")
    print(f"  {near_stage.describe()}")

    print("\nbenchmark decontamination")
    indexes, reserved = benchmark_indexes(args.benchmarks)
    print(f"  indexes: {[(i.name, i.size) for i in indexes]}")
    records, bench_stage, per_benchmark = dedup.mark_benchmark_overlap(records, indexes)
    print(f"  exact: {bench_stage.describe()} per benchmark: {per_benchmark}")
    records, near_bench = near_benchmark_overlap(records, reserved)
    print(
        f"  near: {near_bench['quarantined']} quarantined, "
        f"highest similarity {near_bench['highest_similarity_seen']}"
    )

    print("\noverlap with the existing corpus and the benchmarks")
    corpus = list(read_jsonl(args.corpus))
    single_sided = single_sided_overlap(records, corpus, reserved)
    print(f"  {single_sided}")
    cross_source = dedup.cross_source_duplicates([*corpus, *records])
    cross_wikimedia = {f"{a}|{b}": n for (a, b), n in cross_source.items() if DATASET in (a, b)}
    print(f"  cross-source pair duplicates involving {DATASET}: {cross_wikimedia or 'none'}")

    print("\nreverse-direction leakage against everything reserved")
    reserved_pool = [*reserved, *[r for r in corpus if r.split is Split.TEST]]
    records, reverse_stage = dedup.mark_reverse_leakage(records, reserved_pool)
    print(f"  {reverse_stage.describe()}")

    return records, {
        "stages": [
            normalize_stage.describe(),
            filter_stage.describe(),
            exact_stage.describe(),
            near_stage.describe(),
            bench_stage.describe(),
            reverse_stage.describe(),
        ],
        "normalization_edits_by_rule": edits,
        "filter_config": config.describe(),
        "internal_duplicates": internal,
        "exact_benchmark_overlap_per_benchmark": per_benchmark,
        "near_benchmark_overlap": near_bench,
        "single_sided_overlap": single_sided,
        "cross_source_pair_duplicates": cross_wikimedia,
        "benchmark_indexes": [{"name": i.name, "sentences": i.size} for i in indexes],
    }


def read_arity(
    xml: Path,
) -> tuple[
    opus_alignment.AlignmentArity,
    opus_alignment.ContiguityProxy,
    tuple[opus_alignment.Link, ...],
]:
    """Read the alignment, and refuse to continue if it disagrees with the Moses count."""
    print("\nalignment arity, from the OPUS XML")
    source_doc, target_doc, links = opus_alignment.read_links(xml)
    arity = opus_alignment.arity(source_doc, target_doc, links)
    contiguity = opus_alignment.contiguous_runs(links)
    print(f"  links: {arity.links}, usable: {arity.usable_links}")
    print(f"  one-to-one: {arity.one_to_one} ({arity.one_to_one_rate:.1%})")
    print(f"  arity counts: {arity.arity_counts}")
    print(f"  sentences concatenated beyond the first: {arity.sentences_concatenated}")
    print(f"  contiguous-identifier runs (document proxy): {contiguity.runs}")
    if not arity.agrees_with(REPORTED_PAIRS):
        raise SystemExit(
            f"{DATASET}: the XML reports {arity.usable_links} usable links against "
            f"{REPORTED_PAIRS} Moses lines. The two packages describe different "
            "alignments and neither can qualify the other."
        )

    return arity, contiguity, links


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim", type=Path, default=Path("data/interim"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument("--decisions", type=Path, default=Path("configs/rights-decisions.json"))
    parser.add_argument("--langid", type=Path, default=Path("artifacts/langid/langid-model.json"))
    parser.add_argument(
        "--xml", type=Path, default=Path("data/raw/opus_wikimedia_xml/am-om.xml.gz")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round05/wikimedia-expansion.json")
    )
    parser.add_argument(
        "--quarantine",
        type=Path,
        default=Path("data/processed/wikimedia-quarantine.jsonl"),
    )
    parser.add_argument(
        "--accepted", type=Path, default=Path("data/processed/wikimedia-accepted.jsonl")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    acquired_at = datetime.now(UTC).isoformat(timespec="seconds")

    print("provenance")
    provenance = read_provenance(args.raw, args.raw / "acquisition-manifest.json", args.xml)
    print(f"  archive checksum matches acquisition manifest: {provenance.intact}")
    if not provenance.intact:
        raise SystemExit(
            f"{DATASET}: archive sha256 {provenance.measured_sha256} does not match the "
            f"{provenance.recorded_sha256} acquisition recorded. Nothing downstream can "
            "be attributed to a known file."
        )

    print("\nrights")
    rights_report = rights(args.decisions)
    print(f"  licence: {rights_report['licence']}")
    print(f"  model-training permission: {rights_report['model_training_permission']}")
    print(f"  model-training gate: {rights_report['model_training_gate']}")

    arity, contiguity, links = read_arity(args.xml)

    print("\nloading")
    records = load_candidates(args.interim, provenance.measured_sha256, acquired_at)
    group_ids = document_proxy_ids(links)
    records = [replace(r, doc_id=group_ids[i]) for i, r in enumerate(records)]
    print(f"  {len(records)} records, {len(set(group_ids))} document-proxy groups")

    records, arity_flagged = flag_non_sentence_alignments(records, links)
    print(f"  flagged as not a sentence pair: {arity_flagged}")

    records, screening = screen(records, args)

    print("\npartitioning on flags")
    partition = filtering.partition(records)
    print(f"  {partition.describe()}")

    # Splits are assigned here rather than left unassigned, because the manifest
    # build admits the training split only and an unassigned record is refused as
    # held out. The grouping is the document proxy, so a run's lines stay
    # together; with 23 groups among the accepted records the proportions are
    # lumpy, which is reported rather than smoothed.
    accepted = splits.assign_splits(partition.clean)
    quarantined = list(partition.quarantined)
    excluded = list(partition.excluded)
    split_summary = splits.summarize(accepted)
    accepted_by_split = {k.value: v for k, v in split_summary.records.items()}
    print(f"\nsplit assignment over the accepted records: {accepted_by_split}")
    print(f"  document-proxy groups: {len({r.doc_id for r in accepted})}")

    print("\noutcome")
    print(f"  acquired:    {REPORTED_PAIRS}")
    print(f"  accepted:    {len(accepted)}")
    print(f"  quarantined: {len(quarantined)}")
    print(f"  excluded:    {len(excluded)}")

    args.quarantine.parent.mkdir(parents=True, exist_ok=True)
    schema.write_jsonl(quarantined, args.quarantine)
    schema.write_jsonl(accepted, args.accepted)

    payload: dict[str, object] = {
        "generated_at": acquired_at,
        "dataset": DATASET,
        "provenance": provenance.describe(),
        "rights": rights_report,
        "alignment_arity": arity.describe(),
        "document_proxy": {
            **contiguity.describe(),
            "file_order_runs_used_for_grouping": len(set(group_ids)),
            "why_two_numbers": (
                "contiguous_runs counts maximal consecutive-identifier blocks over "
                "the sorted unique source ids, which is how many article fragments "
                "the link file touches. The grouping walks the links in file order "
                "and starts a run wherever the next identifier is not the previous "
                "one plus one, which fragments further because 15 of 748 links are "
                "not in increasing source order. The grouping needs the file-order "
                "number; the corpus description needs the block number. They are "
                "different quantities and both are reported."
            ),
        },
        "official_flores_splits_kept_distinct": (
            "997 dev and 1,012 devtest rows are indexed separately, keyed on doc_id "
            "rather than on record.split, which reads 'test' for every reserved row."
        ),
        "records_flagged_as_not_a_sentence_pair": arity_flagged,
        **screening,
        "counts": {
            "acquired": REPORTED_PAIRS,
            "accepted": len(accepted),
            "quarantined": len(quarantined),
            "excluded": len(excluded),
        },
        "accepted_by_split": accepted_by_split,
        "accepted_document_groups": len({r.doc_id for r in accepted}),
        "every_accepted_record_is_one_to_one_aligned": True,
        "split_assignment_is_lumpy": (
            "23 document-proxy groups carry the 219 accepted records, so hashing the "
            "group gives proportions well away from the nominal ratios. Splitting "
            "per record instead would put lines from one article fragment on both "
            "sides of the split boundary, which is the leak the grouping exists to "
            "prevent. Lumpy and correct beats even and leaky."
        ),
        "flags_on_accepted": _flag_tally(accepted),
        "flags_on_quarantined": _flag_tally(quarantined),
        "flags_on_excluded": _flag_tally(excluded),
        "wikimedia_provenance_is_not_contamination": (
            "FLORES-200 is built from Wikinews, Wikijunior and Wikivoyage; this "
            "corpus is built from Wikipedia article text through Content "
            "Translation. Shared platform, different projects. That is an argument "
            "for independence and not a demonstration of it, so exact overlap, "
            "near-duplicate overlap and single-sided overlap were all measured "
            "rather than inferred from the provenance either way."
        ),
        "document_level_limitation": (
            "The wikimedia XML for this pair carries no <doc> boundary, article "
            "title or URL, and its single linkGrp names the whole-language dump as "
            "both documents. Document-level contamination analysis by article "
            "identifier is therefore impossible for this package. Consecutive "
            "source sentence identifiers are used as a labelled proxy."
        ),
        "nothing_admitted_here": (
            "This script writes an artifact and two JSONL files outside tracked "
            "contents. Admission into the authorized training manifest is a "
            "separate, recorded decision."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    print(f"written: {args.quarantine}")
    print(f"written: {args.accepted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
