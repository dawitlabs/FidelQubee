"""Build the parallel corpus from acquired sources, measuring every stage.

Order matters and is enforced:

1. **Benchmarks are reserved first.** FLORES-200 is loaded into a decontamination
   index and written to ``data/benchmarks/``, never into the training corpus.
2. Sources are parsed, normalized, language-identified, then filtered.
3. Duplicates are marked, then benchmark overlap, then reverse-direction leakage
   against everything already reserved for evaluation.
4. Records are partitioned into clean, quarantined and excluded.
5. Splits are assigned deterministically, with upstream official splits winning.
6. ``assert_no_leakage`` runs as a **hard gate** before anything is written.

Usage::

    uv run python pipeline/02_clean/build_corpus.py
    uv run python pipeline/02_clean/build_corpus.py --raw data/raw --out data/processed
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection import acquire, dedup, filtering, loaders, schema, sources, splits, stats
from fidelqubee.collection.langid import LanguageIdentifier
from fidelqubee.collection.schema import Flag, ParallelRecord, Split

FLORES_AMHARIC = "amh_Ethi"
FLORES_OROMO = "gaz_Latn"


def extract_archives(raw: Path, interim: Path) -> dict[str, Path]:
    """Extract the archive sources, reusing an existing extraction."""
    roots: dict[str, Path] = {}
    for dataset_id, archive_name, marker in (
        ("tico19", "tico19-testset.zip", "tico19-testset"),
        ("flores200", "flores200_dataset.tar.gz", "flores200_dataset"),
    ):
        archive = raw / dataset_id / archive_name
        target = interim / dataset_id
        if not archive.exists():
            print(f"  {dataset_id}: archive missing at {archive}, skipping")
            continue
        if not (target / marker).exists():
            acquire.safe_extract(archive, target)
        roots[dataset_id] = target / marker
        print(f"  {dataset_id}: {roots[dataset_id]}")
    return roots


def load_flores_benchmark(root: Path, split: str) -> tuple[list[str], list[str]]:
    """Amharic and Afaan Oromoo sides of one FLORES-200 split."""
    folder = root / split
    am_path = folder / f"{FLORES_AMHARIC}.{split}"
    om_path = folder / f"{FLORES_OROMO}.{split}"
    if not am_path.exists() or not om_path.exists():
        candidates = sorted(p.name for p in folder.glob("*amh*")) if folder.exists() else []
        raise SystemExit(
            f"FLORES-200 {split}: expected {am_path.name} and {om_path.name} in "
            f"{folder}; found e.g. {candidates[:5]}"
        )
    return list(acquire.read_lines(am_path)), list(acquire.read_lines(om_path))


def flores_records(root: Path, split: str, acquired_at: str) -> list[ParallelRecord]:
    am, om = load_flores_benchmark(root, split)
    if len(am) != len(om):
        raise SystemExit(f"FLORES-200 {split}: {len(am)} vs {len(om)} lines")
    source = sources.FLORES200
    provenance = schema.Provenance(
        source_url=source.canonical_url,
        acquired_at=acquired_at,
        file_checksum="",
        file_path=str(root / split),
    )
    return [
        ParallelRecord(
            pair_id=schema.compute_pair_id(source.dataset_id, a, o),
            dataset=source.dataset_id,
            source_record_id=f"{split}:{i}",
            raw_am=a,
            raw_om=o,
            doc_id=f"{source.dataset_id}:{split}",
            domain=source.domain,
            license_id=source.license_id,
            align_method=source.alignment_method,
            provenance=provenance,
            split=Split.TEST,
        )
        for i, (a, o) in enumerate(zip(am, om, strict=True), start=1)
    ]


def load_tico(root: Path, split: str, acquired_at: str) -> loaders.LoadResult:
    """Join TICO-19's en-am and en-om files on ``stringID`` to get am-om pairs.

    Both sides are translations of the same English source, which is recorded as
    the alignment method so the English-pivoted provenance travels with the data.
    """
    am_rows = list(loaders.read_tico_tsv(root / split / f"{split}.en-am.tsv"))
    om_rows = list(loaders.read_tico_tsv(root / split / f"{split}.en-om.tsv"))
    oromo_by_id = {string_id: target for string_id, _, _, target in om_rows}
    urls = {string_id: url for string_id, url, _, _ in am_rows}

    multi = [
        loaders.MultiParallelRow(
            key=f"{split}:{string_id}",
            document=f"{split}:{loaders.document_from_url(urls.get(string_id, ''))}",
            texts={FLORES_AMHARIC: target, FLORES_OROMO: oromo_by_id[string_id]},
        )
        for string_id, _, _, target in am_rows
        if string_id in oromo_by_id
    ]
    return loaders.join_multiparallel(
        sources.TICO19,
        multi,
        amharic_language=FLORES_AMHARIC,
        oromo_language=FLORES_OROMO,
        align_method="human_translation_via_english_source",
        acquired_at=acquired_at,
        file_path=str(root / split),
    )


@dataclass
class Pipeline:
    """Mutable pipeline state, so each stage stays a small named function."""

    records: list[ParallelRecord]
    stage_reports: list[dict[str, object]]
    identifier: LanguageIdentifier | None = None


def reserve_benchmarks(
    roots: dict[str, Path], acquired_at: str
) -> tuple[list[ParallelRecord], list[dedup.BenchmarkIndex]]:
    """Load FLORES-200 and index it for decontamination, before anything else."""
    records: list[ParallelRecord] = []
    indexes: list[dedup.BenchmarkIndex] = []
    if "flores200" not in roots:
        print("  FLORES-200 NOT AVAILABLE: decontamination cannot run")
        return records, indexes
    for split in ("dev", "devtest"):
        split_records = flores_records(roots["flores200"], split, acquired_at)
        records.extend(split_records)
        indexes.append(
            dedup.BenchmarkIndex.build(
                f"flores200-{split}",
                [r.raw_am for r in split_records],
                [r.raw_om for r in split_records],
            )
        )
        print(f"  flores200 {split}: {len(split_records)} pairs reserved")
    return records, indexes


def load_candidates(
    raw: Path, roots: dict[str, Path], acquired_at: str
) -> tuple[list[ParallelRecord], list[dict[str, object]], dict[str, int]]:
    """Parse every acquired training-candidate source."""
    candidates: list[ParallelRecord] = []
    reports: list[dict[str, object]] = []

    for source in (sources.AAU_JW, sources.AAU_JW_DAILY):
        base = raw / source.dataset_id
        if not (base / "amh_oa.txt").exists():
            print(f"  {source.dataset_id}: NOT ACQUIRED, skipping")
            continue
        result = loaders.load_line_aligned(
            source, base / "amh_oa.txt", base / "oro_oa.txt", acquired_at=acquired_at
        )
        candidates.extend(result.records)
        reports.append({"dataset": source.dataset_id, **result.describe()})
        print(f"  {source.dataset_id}: {result.describe()}")

    tico_official: dict[str, int] = {}
    if "tico19" in roots:
        for split in ("dev", "test"):
            result = load_tico(roots["tico19"], split, acquired_at)
            assigned = (
                list(result.records)
                if split == "dev"
                else [replace(r, split=Split.TEST) for r in result.records]
            )
            candidates.extend(assigned)
            tico_official[split] = len(assigned)
            reports.append({"dataset": f"tico19-{split}", **result.describe()})
            print(f"  tico19 {split}: {result.describe()}")

    jeremaion_path = raw / sources.JEREMAION_MT.dataset_id / "amh_omo.txt"
    if jeremaion_path.exists():
        result = loaders.load_tsv_pairs(
            sources.JEREMAION_MT, jeremaion_path, acquired_at=acquired_at
        )
        candidates.extend(r.with_flags(Flag.MACHINE_TRANSLATED_SOURCE) for r in result.records)
        reports.append({"dataset": "jeremaion_mt", **result.describe()})
        print(f"  jeremaion_mt: {result.describe()} (all flagged machine-translated)")

    return candidates, reports, tico_official


def annotate(pipeline: Pipeline, model_path: Path) -> None:
    """Normalize, then identify languages, recording both audit trails."""
    print("\nnormalizing")
    pipeline.records, stage, edits = filtering.normalize_records(pipeline.records)
    pipeline.stage_reports.append({**stage.describe(), "edits_by_rule": edits})
    for rule, count in list(edits.items())[:12]:
        print(f"  {rule:36} {count:>9,} edits")

    print("\nidentifying languages")
    if not model_path.exists():
        print(f"  NO MODEL at {model_path}: language checks will not run")
        return
    pipeline.identifier = LanguageIdentifier.load(model_path)
    pipeline.records, stage = filtering.identify_languages(pipeline.records, pipeline.identifier)
    pipeline.stage_reports.append(stage.describe())
    print(f"  detector languages: {pipeline.identifier.labels}")


def screen(
    pipeline: Pipeline,
    benchmark_indexes: list[dedup.BenchmarkIndex],
    benchmark_records: list[ParallelRecord],
) -> None:
    """Filter, deduplicate, decontaminate, and block reverse-direction leakage."""
    print("\napplying quality filters")
    config = filtering.FilterConfig()
    pipeline.records, stage = filtering.apply_filters(
        pipeline.records, config=config, identifier=pipeline.identifier
    )
    pipeline.stage_reports.append({**stage.describe(), "config": config.describe()})
    for flag, count in sorted(stage.flagged.items(), key=lambda kv: -kv[1]):
        print(f"  {flag.value:28} {count:>9,}")

    print("\nmarking exact duplicates")
    pipeline.records, stage = dedup.mark_exact_duplicates(pipeline.records)
    pipeline.stage_reports.append(stage.describe())
    print(f"  {stage.flagged.get(Flag.EXACT_DUPLICATE, 0):,} exact duplicates")

    print("marking near duplicates")
    pipeline.records, stage = dedup.mark_near_duplicates(pipeline.records)
    pipeline.stage_reports.append(stage.describe())
    print(f"  {stage.flagged.get(Flag.NEAR_DUPLICATE, 0):,} near duplicates")

    if benchmark_indexes:
        print("decontaminating against benchmarks")
        pipeline.records, stage, per_benchmark = dedup.mark_benchmark_overlap(
            pipeline.records, benchmark_indexes
        )
        pipeline.stage_reports.append({**stage.describe(), "per_benchmark": per_benchmark})
        print(f"  {stage.flagged.get(Flag.BENCHMARK_OVERLAP, 0):,} overlaps {per_benchmark}")

    reserved = [r for r in pipeline.records if r.split is Split.TEST] + benchmark_records
    print(f"checking reverse leakage against {len(reserved):,} reserved pairs")
    unreserved = [r for r in pipeline.records if r.split is not Split.TEST]
    unreserved, stage = dedup.mark_reverse_leakage(unreserved, reserved)
    pipeline.stage_reports.append(stage.describe())
    print(f"  {stage.flagged.get(Flag.REVERSE_LEAKAGE, 0):,} reverse-direction leaks")
    pipeline.records = unreserved + [r for r in pipeline.records if r.split is Split.TEST]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim", type=Path, default=Path("data/interim"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks"))
    parser.add_argument(
        "--langid-model", type=Path, default=Path("artifacts/langid/langid-model.json")
    )
    parser.add_argument("--reports", type=Path, default=Path("artifacts/corpus"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    acquired_at = datetime.now(UTC).isoformat(timespec="seconds")

    print("extracting archives")
    roots = extract_archives(args.raw, args.interim)

    print("\nreserving benchmarks before anything else")
    benchmark_records, benchmark_indexes = reserve_benchmarks(roots, acquired_at)

    print("\nloading training-candidate sources")
    candidates, load_reports, tico_official = load_candidates(args.raw, roots, acquired_at)
    if not candidates:
        print("\nNO RECORDS LOADED. Nothing to report.")
        return 1
    print(f"\n{len(candidates):,} candidate records loaded")

    pipeline = Pipeline(records=candidates, stage_reports=[])
    annotate(pipeline, args.langid_model)
    screen(pipeline, benchmark_indexes, benchmark_records)

    print("\npartitioning on flags")
    partition = filtering.partition(pipeline.records)
    print(f"  {partition.describe()}")

    print("assigning splits deterministically")
    assigned = splits.assign_splits(partition.clean)
    summary = splits.summarize(assigned)
    print(f"  {summary.describe()['records']}")

    assigned, demoted = enforce_split_isolation(pipeline, assigned)

    usable = [r for r in assigned if r.split is not Split.EXCLUDED]
    summary = splits.summarize(usable)
    print(f"  final splits: {summary.describe()['records']}")
    all_records = list(assigned) + list(partition.quarantined) + list(partition.excluded)
    validation = schema.validate(all_records)
    if not validation.ok:
        print(f"\nSCHEMA VALIDATION FAILED: {validation.problems[:5]}")
        return 1
    print(f"  schema validation: {validation.checked:,} records, no problems")

    written = write_outputs(args, usable, partition, benchmark_records, also_excluded=demoted)
    corpus_report = stats.corpus_report(all_records, stages=pipeline.stage_reports)
    corpus_report.update(
        {
            "generated_at": acquired_at,
            "files_written": written,
            "load_results": load_reports,
            "split_summary": summary.describe(),
            "grouping_quality": [g.describe() for g in splits.grouping_quality(assigned)],
            "cross_source_duplicates": {
                f"{a}|{b}": n for (a, b), n in dedup.cross_source_duplicates(all_records).items()
            },
            "tico19_official_splits": tico_official,
            "benchmarks_reserved": {i.name: i.size for i in benchmark_indexes},
            "training_excluded_datasets": dict(sources.TRAINING_EXCLUDED),
        }
    )
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "corpus-report.json").write_text(
        json.dumps(corpus_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\nwritten:")
    for name, count in written.items():
        print(f"  {count:>8,} records  {name}")
    print(f"  report: {args.reports / 'corpus-report.json'}")
    return 0


def enforce_split_isolation(
    pipeline: Pipeline, assigned: list[ParallelRecord]
) -> tuple[list[ParallelRecord], list[ParallelRecord]]:
    """Resolve held-out sentence collisions, then prove no leakage remains.

    Returns the records with splits settled, and the records demoted out of
    training. Raises :class:`~fidelqubee.collection.dedup.LeakageError` if any
    leak survives, so a contaminated corpus can never be written.
    """
    assigned, collision_stage = dedup.demote_leaking_training_records(assigned)
    pipeline.stage_reports.append(collision_stage.describe())
    demoted = [r for r in assigned if r.split is Split.EXCLUDED]
    print(
        f"resolving held-out sentence collisions: {len(demoted)} training record(s) "
        "excluded in favour of the held-out copy"
    )
    for record in demoted[:5]:
        print(f"  {record.pair_id} {record.dataset}")

    train = [r for r in assigned if r.split is Split.TRAIN]
    held_out = [r for r in assigned if r.split in (Split.VALIDATION, Split.TEST)]
    print(f"\nleakage gate: {len(train):,} train against {len(held_out):,} held out")
    dedup.assert_no_leakage(train, held_out)
    print("  PASS: no content, sentence or document overlap")
    return assigned, demoted


def write_outputs(
    args: argparse.Namespace,
    assigned: list[ParallelRecord],
    partition: filtering.Partition,
    benchmark_records: list[ParallelRecord],
    *,
    also_excluded: Sequence[ParallelRecord] = (),
) -> dict[str, int]:
    """Write every record somewhere.

    ``also_excluded`` carries records excluded after splitting rather than during
    filtering, so that a record demoted out of training is still on disk and
    still auditable.
    """
    args.out.mkdir(parents=True, exist_ok=True)
    written = {
        "corpus.jsonl": schema.write_jsonl(assigned, args.out / "corpus.jsonl"),
        "quarantine.jsonl": schema.write_jsonl(
            partition.quarantined, args.out / "quarantine.jsonl"
        ),
        "excluded.jsonl": schema.write_jsonl(
            [*partition.excluded, *also_excluded], args.out / "excluded.jsonl"
        ),
    }
    if benchmark_records:
        args.benchmarks.mkdir(parents=True, exist_ok=True)
        written["flores200.jsonl"] = schema.write_jsonl(
            benchmark_records, args.benchmarks / "flores200.jsonl"
        )
    return written


if __name__ == "__main__":
    raise SystemExit(main())
