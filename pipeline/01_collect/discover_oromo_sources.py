"""Measure whether Afaan Oromoo text is discoverable on candidate websites.

Runs two independent discovery mechanisms per site under one request budget: a
walk of the site's whole sitemap tree, and a probe of its own section pages.
Reporting them separately is the point, because a sitemap says what a site wants
indexed while a section page says what it actually links, and Round 02's finding
lives in exactly that gap.

Every request honours ``robots.txt``, fails closed when it cannot be read, and
waits at least the declared crawl delay or our own floor, whichever is longer.
No page text is retained: this produces counts and URLs, which is all that a
discoverability question needs, and avoids storing copyrighted article text from
sites whose terms have not been assessed.

Usage::

    uv run python pipeline/01_collect/discover_oromo_sources.py
    uv run python pipeline/01_collect/discover_oromo_sources.py --max-requests-per-site 20
    uv run python pipeline/01_collect/discover_oromo_sources.py --only fanamc
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection import discovery
from fidelqubee.collection.discovery import OROMO, SiteTarget
from fidelqubee.collection.scraping import DEFAULT_MIN_INTERVAL_SECONDS


def load_targets(path: Path) -> list[SiteTarget]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path}: expected a JSON object with a 'targets' list")
    raw = payload.get("targets")
    if not isinstance(raw, list):
        raise SystemExit(f"{path}: 'targets' must be a list")
    out: list[SiteTarget] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise SystemExit(f"{path}: each target must be an object")
        out.append(
            SiteTarget(
                name=str(entry["name"]),
                host=str(entry["host"]),
                oromo_markers=tuple(str(m) for m in entry.get("oromo_markers", [])),
                amharic_markers=tuple(str(m) for m in entry.get("amharic_markers", [])),
                section_urls=tuple(str(u) for u in entry.get("section_urls", [])),
                publisher_note=str(entry.get("publisher_note", "")),
            )
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=Path("configs/discovery-targets.json"))
    parser.add_argument("--max-requests-per-site", type=int, default=70)
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL_SECONDS)
    parser.add_argument("--only", nargs="*", metavar="NAME")
    parser.add_argument("--out", type=Path, default=Path("artifacts/round03/discovery-report.json"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    targets = load_targets(args.targets)
    if args.only:
        known = {t.name for t in targets}
        unknown = [name for name in args.only if name not in known]
        if unknown:
            raise SystemExit(f"unknown target(s): {unknown}. known: {sorted(known)}")
        targets = [t for t in targets if t.name in set(args.only)]

    print(
        f"probing {len(targets)} site(s), at most "
        f"{args.max_requests_per_site} request(s) each, "
        f"at least {args.min_interval}s apart"
    )
    results: list[discovery.SiteDiscovery] = []
    for result in discovery.discover_all(
        targets,
        max_requests=args.max_requests_per_site,
        min_interval=args.min_interval,
    ):
        results.append(result)
        walk = result.sitemap
        print(f"\n-- {result.target.name} ({result.target.host})")
        print(
            f"   robots fetched={result.robots['fetched']} "
            f"crawl_delay={result.robots['declared_crawl_delay_seconds']} "
            f"interval={result.effective_interval_seconds}s"
        )
        print(
            f"   sitemap entry={walk.entry_point} listed={walk.sitemaps_listed} "
            f"read={walk.sitemaps_read} urls={walk.urls_seen} "
            f"by_language={dict(sorted(walk.by_language.items()))}"
        )
        print(f"   stopped: {walk.stopped_because}")
        for error in walk.errors[:3]:
            print(f"   sitemap error: {error[:160]}")
        for probe in result.sections:
            state = "ok " if probe.fetched else "ERR"
            print(
                f"   section {state} links={probe.links_found:>5} "
                f"{dict(sorted(probe.by_language.items()))} {probe.url}"
            )
            if probe.error:
                print(f"       {probe.error[:170]}")
        print(
            f"   OROMO URLS FOUND: {result.oromo_urls_found} "
            f"(sitemap misses section content: {result.sitemap_misses_section_content})"
        )
        for example in result.sitemap.oromo_examples[:3]:
            print(f"     e.g. {example}")

    total_oromo = sum(r.oromo_urls_found for r in results)
    total_requests = sum(r.requests_made for r in results)
    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "request_budget_per_site": args.max_requests_per_site,
        "min_interval_seconds": args.min_interval,
        "sites_probed": len(results),
        "total_requests_made": total_requests,
        "total_oromo_urls_found": total_oromo,
        "sites": [r.describe() for r in results],
        "disposition": (
            "URL counts only. No article text was fetched or stored by this "
            "script, so nothing here is a corpus and nothing is parallel. A URL "
            "becoming usable data requires the publisher's terms to permit it "
            "and, for any alignment claim, a bilingual human."
        ),
        "oromo_url_examples": {
            r.target.name: list(r.sitemap.oromo_examples)
            + [u for p in r.sections for u in p.oromo_examples]
            for r in results
            if r.oromo_urls_found
        },
        "sites_with_no_oromo_urls": [r.target.name for r in results if r.oromo_urls_found == 0],
        "oromo_language_code": OROMO,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{total_requests} request(s) made; {total_oromo} Afaan Oromoo URL(s) found")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
