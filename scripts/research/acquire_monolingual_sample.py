"""Fetch a bounded sample of real articles from a discovered site and measure it.

Phase C asks for a reproducible scraping demonstration with real acquired
records. This is that demonstration, and it is deliberately narrow:

**What this produces is monolingual text, not parallel data.** The discovery
pass found tens of thousands of Afaan Oromoo article URLs, and a publisher that
runs an Afaan Oromoo service and an Amharic service runs them as separate
newsrooms writing separate stories. Two articles about the same event are not
translations of each other, and treating them as a pair would manufacture
alignment the publisher never created. Nothing acquired here enters the parallel
corpus. Its uses are the ones monolingual text has: tokenizer vocabulary
evidence, orthographic and dialect analysis, and later back-translation if the
rights allow it.

**Rights are not settled by this script.** Each acquired document records its
URL and fetch time so a per-article rights check is possible later; the governance
registry holds the publisher's status and is the thing that decides use.

**Bounded by design.** A fixed sample, a seeded choice, one request every two
seconds minimum, robots.txt honoured and failing closed, and a hard request
budget. The point is to demonstrate the mechanism and measure what comes out,
not to mirror a news site.

Usage::

    uv run python scripts/research/acquire_monolingual_sample.py --site voa_afaanoromoo
    uv run python scripts/research/acquire_monolingual_sample.py --site voa_afaanoromoo --sample 10
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.langid import DETECTOR_NAME, LanguageIdentifier
from fidelqubee.collection.scraping import (
    DEFAULT_MIN_INTERVAL_SECONDS,
    CandidateDocument,
    PoliteScraper,
)

REPORT = Path("artifacts/round03/discovery-report-full.json")
LID_MODEL = Path("artifacts/langid/langid-model.json")
SAMPLE = 25
SEED = 20261207
_ARTICLE_MARKER = "/a/"


def article_urls(report: Path, site: str) -> list[str]:
    """Afaan Oromoo article URLs the discovery pass recorded for one site.

    Reads the discovery evidence rather than crawling again, so the sample is
    drawn from a recorded, re-readable population instead of a fresh fetch whose
    contents nobody can check.
    """
    payload = json.loads(report.read_text(encoding="utf-8"))
    for entry in payload["sites"]:
        if entry["site"] != site:
            continue
        urls = [
            url for url in entry["sitemap_walk"]["oromo_url_examples"] if _ARTICLE_MARKER in url
        ]
        if urls:
            return urls
        raise SystemExit(
            f"{site} recorded {entry['oromo_urls_found']} Afaan Oromoo URL(s) but no "
            f"article URL containing {_ARTICLE_MARKER!r} among its retained examples"
        )
    raise SystemExit(f"{site} is not in {report}")


def measure(documents: Sequence[CandidateDocument], lid: LanguageIdentifier) -> dict[str, object]:
    """Describe what was actually acquired, including where LID disagrees."""
    paragraphs = [p for document in documents for p in document.paragraphs]
    tokens = [token for paragraph in paragraphs for token in paragraph.split()]
    verdicts = Counter(lid.detect(document.text).label for document in documents)
    confidences = [lid.detect(document.text).confidence for document in documents]
    return {
        "documents": len(documents),
        "paragraphs": len(paragraphs),
        "characters": sum(document.characters for document in documents),
        "tokens": len(tokens),
        "distinct_token_types": len(set(tokens)),
        "median_paragraphs_per_document": (
            statistics.median(len(d.paragraphs) for d in documents) if documents else 0
        ),
        "median_characters_per_document": (
            statistics.median(d.characters for d in documents) if documents else 0
        ),
        "language_identification": {
            "detector": DETECTOR_NAME,
            "labels_the_detector_knows": list(lid.labels),
            "verdicts": dict(verdicts.most_common()),
            "median_confidence": (
                round(statistics.median(confidences), 4) if confidences else None
            ),
        },
        "distinct_content_hashes": len({d.content_sha256 for d in documents}),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--lid-model", type=Path, default=LID_MODEL)
    parser.add_argument("--sample", type=int, default=SAMPLE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL_SECONDS)
    parser.add_argument("--language", default="gaz_Latn")
    parser.add_argument("--out-dir", type=Path, default=Path("data/interim/monolingual"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/round03/monolingual-acquisition.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    population = article_urls(args.report, args.site)
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(population, min(args.sample, len(population))))
    print(
        f"{args.site}: {len(population)} recorded article URL(s); "
        f"fetching {len(chosen)} at >= {args.min_interval}s apart"
    )

    scraper = PoliteScraper(chosen[0], min_interval=args.min_interval)
    documents, failures = scraper.fetch_documents(chosen, args.language)
    print(f"  {len(documents)} document(s) extracted, {len(failures)} failure(s)")
    for failure in failures[:5]:
        print(f"  failed: {failure.url}: {failure.reason[:140]}")

    lid = LanguageIdentifier.load(args.lid_model)
    measured = measure(documents, lid)
    for key, value in measured.items():
        print(f"  {key}: {value}")

    site_dir = args.out_dir / args.site
    site_dir.mkdir(parents=True, exist_ok=True)
    text_path = site_dir / "documents.jsonl"
    with text_path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(
                json.dumps(
                    {
                        "url": document.url,
                        "language": document.language,
                        "title": document.title,
                        "paragraphs": list(document.paragraphs),
                        "fetched_at": document.fetched_at,
                        "content_sha256": document.content_sha256,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "site": args.site,
                "data_kind": "monolingual",
                "is_parallel": False,
                "parallel_claim": (
                    "None. These are single-language articles. The publisher's "
                    "Afaan Oromoo and Amharic services write independently, so no "
                    "pair of their articles is a translation of the other."
                ),
                "enters_parallel_corpus": False,
                "rights_status": (
                    "Unresolved per article. Recorded for a later per-article check; "
                    "see src/fidelqubee/governance/registry.py for the publisher's "
                    "status and data/configs/rights-decisions.json for what is pending."
                ),
                "population_size": len(population),
                "sample_requested": args.sample,
                "sample_seed": args.seed,
                "min_interval_seconds": args.min_interval,
                "requests_made": scraper.requests_made,
                "robots_txt": {
                    "url": scraper.policy.robots_url,
                    "fetched": scraper.policy.fetched,
                    "declared_crawl_delay_seconds": scraper.policy.crawl_delay(),
                    "effective_interval_seconds": scraper.effective_interval,
                },
                "urls_requested": chosen,
                "failures": [{"url": f.url, "reason": f.reason} for f in failures],
                "measured": measured,
                "written_to": str(text_path),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwritten: {text_path}")
    print(f"written: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
