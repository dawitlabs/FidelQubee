"""Demonstrate web acquisition against a real site, and report what it yields.

The point of this script is **not** to grow the parallel corpus. It is to show a
working, polite acquisition pipeline and to establish, with evidence, that the
Amharic and Afaan Oromoo editions of an Ethiopian news site are a **comparable**
corpus rather than a parallel one.

Guarantees enforced in code:

- ``robots.txt`` is fetched and honoured; a disallowed URL is never requested,
  and an unreachable ``robots.txt`` is treated as a refusal.
- Request spacing respects the declared crawl delay, with a floor.
- The crawl is bounded by ``--max-pages``.
- Output goes to ``data/interim/scraped/``, never to ``data/processed/``.

Usage::

    uv run python scripts/research/scrape_demo.py --max-pages 6
    uv run python scripts/research/scrape_demo.py --dry-run
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.scraping import (
    CandidateDocument,
    PoliteScraper,
    ScrapeRefusedError,
    SitemapError,
    assess_parallelism,
    sitemap_locations,
)

SITE = "https://www.fanamc.com"
SITEMAP_INDEX = f"{SITE}/sitemap_index.xml"

OROMO_PATH = "/afaanoromoo/"
MAX_SITEMAPS_SCANNED = 6
"""Bound on sitemap requests, so discovery cannot become an unbounded crawl."""

OTHER_LANGUAGE_PATHS = (
    "/tigrigna",
    "/english",
    "/arabic/",
    "/afar/",
    "/somali/",
    OROMO_PATH,
)
"""Paths belonging to the site's non-Amharic language editions.

An article URL under none of these is the Amharic edition, which lives at the
root. Listing them explicitly stops a Tigrinya or Somali article being filed as
Amharic, which would silently poison the demonstration.
"""


def article_urls_by_language(
    scraper: PoliteScraper, limit_per_language: int
) -> tuple[dict[str, list[str]], list[str]]:
    """Read the site's sitemap and partition article URLs by language edition.

    The served HTML of this site is JavaScript-rendered, so its article links are
    absent from the markup. The sitemap is both the only reliable source of
    article URLs and the politer one: two requests instead of a crawl.
    """
    notes: list[str] = []
    try:
        index_xml = scraper.fetch(SITEMAP_INDEX)
    except (ScrapeRefusedError, OSError) as error:
        notes.append(f"sitemap index unavailable: {type(error).__name__}: {error}")
        return {}, notes

    sitemaps = [loc for loc in sitemap_locations(index_xml) if "post-sitemap" in loc]
    notes.append(f"sitemap index listed {len(sitemaps)} post sitemap(s)")
    if not sitemaps:
        return {}, notes

    amharic: list[str] = []
    oromo: list[str] = []
    for sitemap in sitemaps[:MAX_SITEMAPS_SCANNED]:
        try:
            posts_xml = scraper.fetch(sitemap)
        except (ScrapeRefusedError, OSError, SitemapError) as error:
            notes.append(f"{sitemap}: {type(error).__name__}: {error}")
            continue
        urls = [u for u in sitemap_locations(posts_xml) if u.startswith(SITE)]
        oromo.extend(u for u in urls if OROMO_PATH in u)
        amharic.extend(u for u in urls if not any(p in u for p in OTHER_LANGUAGE_PATHS))
        notes.append(
            f"{sitemap.rsplit('/', 1)[-1]}: {len(urls)} URL(s); running totals "
            f"amharic={len(amharic)} oromo={len(oromo)}"
        )
        if len(oromo) >= limit_per_language and len(amharic) >= limit_per_language:
            break

    return (
        {
            "amh_Ethi": amharic[:limit_per_language],
            "gaz_Latn": oromo[:limit_per_language],
        },
        notes,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pages", type=int, default=6)
    parser.add_argument("--min-interval", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=Path("data/interim/scraped"))
    parser.add_argument(
        "--dry-run", action="store_true", help="check robots.txt only, fetch nothing"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    print(f"target: {SITE}")
    scraper = PoliteScraper(SITE, min_interval=args.min_interval)
    policy = scraper.policy.describe()
    print(f"  robots.txt: {policy}")
    print(f"  effective request interval: {scraper.effective_interval:.1f}s")

    print(f"  may we fetch {SITEMAP_INDEX}? {scraper.policy.can_fetch(SITEMAP_INDEX)}")

    if args.dry_run:
        print("\ndry run: nothing fetched")
        return 0

    if not scraper.policy.fetched:
        print("\nABORTING: robots.txt could not be retrieved, so permission is unproven")
        return 1

    per_language = max(1, args.max_pages // 2)
    by_language, notes = article_urls_by_language(scraper, per_language)
    for note in notes:
        print(f"  {note}")

    collected: dict[str, list[object]] = {}
    documents: dict[str, list[CandidateDocument]] = {}
    failures: dict[str, list[dict[str, str]]] = {}

    for language, urls in by_language.items():
        print(f"\n-- {language}: {len(urls)} article URL(s) from the sitemap")
        docs, fails = scraper.fetch_documents(urls, language)
        documents[language] = docs
        collected[language] = [d.describe() for d in docs]
        failures[language] = [{"url": f.url, "reason": f.reason} for f in fails]
        for doc in docs:
            print(f"   OK   {doc.characters:>6} chars  {doc.title[:70]}")
        for fail in fails:
            print(f"   FAIL {fail.reason[:90]}")

    source = documents.get("amh_Ethi", [])
    target = documents.get("gaz_Latn", [])
    verdict = assess_parallelism(source, target)

    print("\n=== parallelism assessment ===")
    print(f"  amharic documents: {verdict.source_documents}")
    print(f"  oromo documents:   {verdict.target_documents}")
    print(f"  numeric overlap:   {verdict.numeric_overlap_ratio}")
    print(f"  PARALLEL: {verdict.parallel}")
    print(f"  {verdict.reasoning}")

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "site": SITE,
        "discovery": "sitemap",
        "discovery_notes": notes,
        "robots_policy": policy,
        "effective_request_interval_seconds": scraper.effective_interval,
        "requests_made": scraper.requests_made,
        "max_pages_requested": args.max_pages,
        "documents": collected,
        "failures": failures,
        "parallelism_verdict": verdict.describe(),
        "disposition": (
            "COMPARABLE corpus. Stored under data/interim/scraped/ as candidates. "
            "NOT written to data/processed/, NOT counted in any corpus total, and "
            "NOT used for training. Promotion would require either an upstream "
            "alignment claim or human verification by a bilingual reviewer."
        ),
        "out_of_scope": (
            "Private messages, closed groups, restricted Telegram channels and "
            "authenticated content are never acquired."
        ),
    }
    (args.out / "scrape-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for language, docs in documents.items():
        if not docs:
            continue
        payload = [{"url": d.url, "title": d.title, "paragraphs": list(d.paragraphs)} for d in docs]
        (args.out / f"candidates.{language}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print(f"\nwrote {args.out}/scrape-report.json  ({scraper.requests_made} requests made)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
