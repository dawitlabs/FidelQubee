"""Acquire registered corpora into ``data/raw/`` and write a manifest.

Reports what actually happened. A failed download appears in the manifest as a
failure with its error text, never as an acquisition.

Usage::

    uv run python pipeline/01_collect/acquire_corpora.py --root data/raw
    uv run python pipeline/01_collect/acquire_corpora.py --root data/raw --only tico19 aau_jw_bible
    uv run python pipeline/01_collect/acquire_corpora.py --root data/raw --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection import acquire, sources

MANIFEST_NAME = "acquisition-manifest.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--only",
        nargs="*",
        metavar="DATASET_ID",
        help="acquire only these dataset ids",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be acquired, download nothing",
    )
    args = parser.parse_args(argv)

    selected = _select(args.only)
    if not selected:
        print("no sources selected", file=sys.stderr)
        return 2

    print(f"{len(selected)} source(s) selected")
    for source in selected:
        marker = "acquirable" if source.files else f"BLOCKED: {source.blocker}"
        print(f"  {source.dataset_id:16} {source.availability.value:12} {marker}")

    if args.dry_run:
        return 0

    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    print(f"\nfree space at {root}: {acquire.free_space(root) / 1024**3:.1f} GiB\n")

    entries: list[dict[str, object]] = []
    failures = 0
    for source in selected:
        print(f"-- {source.dataset_id}")
        report = acquire.acquire_source(source, root)
        for result in report.results:
            size = f"{result.bytes_written:>12,} B" if result.ok else " " * 14
            print(f"   {result.status.value:11}{size}  {result.path.name}")
            if result.error:
                print(f"     error: {result.error}")
        if not report.complete:
            failures += 1
        entries.append(_manifest_entry(source, report))

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "root": str(root),
        "sources": entries,
        "sources_complete": sum(1 for e in entries if e["complete"]),
        "sources_failed": failures,
        "bytes_on_disk": acquire.disk_usage(root),
    }
    manifest_path = root / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\nmanifest: {manifest_path}")
    print(f"complete: {manifest['sources_complete']}/{len(entries)} sources")
    if failures:
        print(f"FAILED:   {failures} source(s) did not fully acquire")
    return 1 if failures else 0


def _select(only: list[str] | None) -> list[sources.Source]:
    if not only:
        return list(sources.REGISTRY.values())
    unknown = [name for name in only if name not in sources.REGISTRY]
    if unknown:
        raise SystemExit(f"unknown dataset id(s): {unknown}. known: {sorted(sources.REGISTRY)}")
    return [sources.REGISTRY[name] for name in only]


def _manifest_entry(source: sources.Source, report: acquire.AcquisitionReport) -> dict[str, object]:
    return {
        "dataset_id": source.dataset_id,
        "title": source.title,
        "canonical_url": source.canonical_url,
        "version": source.version,
        "license_id": source.license_id,
        "license_note": source.license_note,
        "redistributable": source.redistributable,
        "reported_pairs": source.reported_pairs,
        "domain": source.domain,
        "alignment_method": source.alignment_method,
        "official_splits": list(source.official_splits),
        "availability": source.availability.value,
        "blocker": source.blocker,
        "citation": source.citation,
        "complete": report.complete,
        "files": [
            {
                "url": r.url,
                "path": str(r.path),
                "status": r.status.value,
                "bytes": r.bytes_written,
                "sha256": r.sha256,
                "acquired_at": r.acquired_at,
                "error": r.error,
            }
            for r in report.results
        ],
    }


if __name__ == "__main__":
    raise SystemExit(main())
