"""Find out whether Afaan Oromoo text is discoverable on a site, and measure it.

Round 02 sampled six of fanamc.com's sixty-five post sitemaps and found zero
Afaan Oromoo URLs. That established a *discoverability* limitation over 9% of
one site's sitemaps, which is not the same as establishing that the content does
not exist. This module exists to close that gap honestly: it walks a site's
sitemap tree to exhaustion within a stated request budget, and separately probes
the site's own section and archive pages, which is where a link absent from a
sitemap would still appear.

**Two discovery mechanisms, reported separately.** A sitemap says what a site
wants indexed. A section page says what a site actually links. When the two
disagree, the disagreement is the finding, and conflating them would hide it.

**Nothing here claims parallelism.** Classifying a URL by its path tells you
which language section published it, not that two pages are translations. The
output is counts and URLs. Promotion to parallel data needs an upstream
alignment claim or a bilingual human, as
:func:`fidelqubee.collection.scraping.assess_parallelism` records.
"""

from __future__ import annotations

import urllib.error
import urllib.parse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from fidelqubee.collection.scraping import (
    PoliteScraper,
    ScrapeRefusedError,
    SitemapError,
    discover_links,
    sitemap_locations,
)

AMHARIC = "amh_Ethi"
OROMO = "gaz_Latn"
UNKNOWN = "unknown"

MAX_RETAINED_OROMO_EXAMPLES = 200
"""How many Afaan Oromoo URLs to keep as evidence. The count is never capped."""

DEFAULT_SITEMAP_PATHS: tuple[str, ...] = (
    "/sitemap.xml",
    "/sitemap_index.xml",
    "/sitemap-index.xml",
    "/wp-sitemap.xml",
)
"""Conventional sitemap entry points, tried in order until one parses.

A site that publishes no sitemap at any of these is a finding in itself, not an
error, and the section probe still runs.
"""


@runtime_checkable
class Fetcher(Protocol):
    """What the discovery functions need from a scraper, and nothing more.

    Narrower than :class:`PoliteScraper` on purpose. These functions never load
    robots.txt or rate-limit anything themselves; they ask a fetcher for pages
    and respect its request counter. Declaring that as a protocol keeps the
    politeness policy in one place and lets a test drive the budget logic
    without a network.
    """

    requests_made: int

    def fetch(self, url: str) -> str: ...


@dataclass(frozen=True, slots=True)
class SiteTarget:
    """One host to probe, and how to tell its language sections apart.

    :param name: short identifier used in the report.
    :param host: scheme and host, used as the robots.txt base.
    :param oromo_markers: path or query substrings that mark an Afaan Oromoo
        URL on this site. Read from the site's own navigation, never guessed
        from a language name.
    :param amharic_markers: the same for Amharic. Used to give the Oromo count a
        denominator, so "zero Oromo" can be read against "how many Amharic".
    :param section_urls: pages whose outbound links should be examined. These
        are the alternate discovery mechanism the brief asks for.
    :param publisher_note: what is known about who publishes this and under what
        terms. Recorded because a usable URL is not usable data.
    """

    name: str
    host: str
    oromo_markers: tuple[str, ...]
    amharic_markers: tuple[str, ...] = ()
    section_urls: tuple[str, ...] = ()
    publisher_note: str = ""

    def classify(self, url: str) -> str:
        """Which language section ``url`` belongs to, by path, else ``unknown``.

        Oromo markers are tested first. On a site where one section nests inside
        another's path, the more specific marker must win, and the Oromo section
        is the specific one on every site probed here.
        """
        lowered = url.lower()
        if any(marker.lower() in lowered for marker in self.oromo_markers):
            return OROMO
        if any(marker.lower() in lowered for marker in self.amharic_markers):
            return AMHARIC
        return UNKNOWN


@dataclass(frozen=True, slots=True)
class SitemapWalk:
    """What walking one site's sitemap tree found, and where it stopped."""

    entry_point: str | None
    sitemaps_listed: int
    sitemaps_read: int
    urls_seen: int
    by_language: dict[str, int]
    oromo_examples: tuple[str, ...]
    exhausted: bool
    stopped_because: str
    errors: tuple[str, ...] = field(default=())

    def describe(self) -> dict[str, object]:
        return {
            "entry_point": self.entry_point,
            "sitemaps_listed": self.sitemaps_listed,
            "sitemaps_read": self.sitemaps_read,
            "urls_seen": self.urls_seen,
            "urls_by_language": dict(sorted(self.by_language.items())),
            "oromo_url_examples": list(self.oromo_examples),
            "whole_tree_read": self.exhausted,
            "stopped_because": self.stopped_because,
            "errors": list(self.errors),
        }


@dataclass(frozen=True, slots=True)
class SectionProbe:
    """What one section page's outbound links contained."""

    url: str
    fetched: bool
    links_found: int
    by_language: dict[str, int]
    oromo_examples: tuple[str, ...]
    error: str = ""

    def describe(self) -> dict[str, object]:
        return {
            "url": self.url,
            "fetched": self.fetched,
            "links_found": self.links_found,
            "links_by_language": dict(sorted(self.by_language.items())),
            "oromo_url_examples": list(self.oromo_examples),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class SiteDiscovery:
    """Everything measured for one site, from both discovery mechanisms."""

    target: SiteTarget
    robots: dict[str, object]
    sitemap: SitemapWalk
    sections: tuple[SectionProbe, ...]
    requests_made: int
    effective_interval_seconds: float

    @property
    def oromo_urls_found(self) -> int:
        from_sitemap = self.sitemap.by_language.get(OROMO, 0)
        from_sections = sum(p.by_language.get(OROMO, 0) for p in self.sections)
        return from_sitemap + from_sections

    @property
    def sitemap_misses_section_content(self) -> bool:
        """True when a section page links Oromo URLs the sitemap never listed.

        This is the Round 02 finding's actual shape, stated as a measurable
        property rather than an impression.
        """
        return (
            self.sitemap.by_language.get(OROMO, 0) == 0
            and sum(p.by_language.get(OROMO, 0) for p in self.sections) > 0
        )

    def describe(self) -> dict[str, object]:
        return {
            "site": self.target.name,
            "host": self.target.host,
            "publisher_note": self.target.publisher_note,
            "oromo_markers": list(self.target.oromo_markers),
            "robots_policy": self.robots,
            "sitemap_walk": self.sitemap.describe(),
            "section_probes": [p.describe() for p in self.sections],
            "oromo_urls_found_total": self.oromo_urls_found,
            "sitemap_misses_section_content": self.sitemap_misses_section_content,
            "requests_made": self.requests_made,
            "effective_request_interval_seconds": self.effective_interval_seconds,
        }


def _looks_like_sitemap(url: str) -> bool:
    path = urllib.parse.urlparse(url).path.lower()
    return path.endswith((".xml", ".xml.gz")) or "sitemap" in path


def _find_entry_point(
    scraper: Fetcher, target: SiteTarget
) -> tuple[str | None, list[str], list[str]]:
    """Try each conventional sitemap path until one parses.

    A ``robots.txt`` refusal stops the search rather than continuing: if the
    site refuses one sitemap path for our agent it will refuse the rest, and
    trying them anyway would be rude.
    """
    errors: list[str] = []
    for path in DEFAULT_SITEMAP_PATHS:
        candidate = urllib.parse.urljoin(target.host, path)
        try:
            locations = sitemap_locations(scraper.fetch(candidate))
        except ScrapeRefusedError as error:
            errors.append(f"{candidate}: refused: {error}")
            return None, [], errors
        except (SitemapError, urllib.error.URLError, OSError, TimeoutError) as error:
            errors.append(f"{candidate}: {type(error).__name__}: {error}")
            continue
        return candidate, list(locations), errors
    return None, [], errors


def walk_sitemaps(
    scraper: Fetcher,
    target: SiteTarget,
    *,
    max_requests: int,
) -> SitemapWalk:
    """Read a site's whole sitemap tree, or as much of it as the budget allows.

    Returns ``exhausted=True`` only when the queue emptied. A walk that ran out
    of budget reports that, so a zero count is never mistaken for a complete
    negative result.
    """
    entry, queue, errors = _find_entry_point(scraper, target)
    if entry is None:
        return SitemapWalk(
            entry_point=None,
            sitemaps_listed=0,
            sitemaps_read=0,
            urls_seen=0,
            by_language={},
            oromo_examples=(),
            exhausted=True,
            stopped_because="no sitemap could be read at any conventional path",
            errors=tuple(errors),
        )

    counts: dict[str, int] = {}
    oromo: list[str] = []
    seen: set[str] = set()
    read = 0
    listed = 0
    pending = [u for u in queue if _looks_like_sitemap(u)]
    for url in queue:
        if not _looks_like_sitemap(url):
            _tally(url, target, counts, oromo, seen)
    listed += len(pending)

    stopped = "whole sitemap tree read"
    while pending:
        if scraper.requests_made >= max_requests:
            stopped = (
                f"request budget of {max_requests} reached with {len(pending)} sitemap(s) unread"
            )
            break
        child = pending.pop(0)
        try:
            locations = sitemap_locations(scraper.fetch(child))
        except ScrapeRefusedError as error:
            errors.append(f"{child}: refused: {error}")
            continue
        except (SitemapError, urllib.error.URLError, OSError, TimeoutError) as error:
            errors.append(f"{child}: {type(error).__name__}: {error}")
            continue
        read += 1
        for url in locations:
            if _looks_like_sitemap(url):
                pending.append(url)
                listed += 1
            else:
                _tally(url, target, counts, oromo, seen)

    return SitemapWalk(
        entry_point=entry,
        sitemaps_listed=listed,
        sitemaps_read=read,
        urls_seen=len(seen),
        by_language=counts,
        oromo_examples=tuple(oromo[:MAX_RETAINED_OROMO_EXAMPLES]),
        exhausted=not pending,
        stopped_because=stopped,
        errors=tuple(errors),
    )


def _tally(
    url: str,
    target: SiteTarget,
    counts: dict[str, int],
    oromo: list[str],
    seen: set[str],
) -> None:
    if url in seen:
        return
    seen.add(url)
    language = target.classify(url)
    counts[language] = counts.get(language, 0) + 1
    if language == OROMO and len(oromo) < MAX_RETAINED_OROMO_EXAMPLES:
        oromo.append(url)


def probe_sections(
    scraper: Fetcher, target: SiteTarget, *, max_requests: int
) -> list[SectionProbe]:
    """Fetch each configured section page and classify its outbound links."""
    probes: list[SectionProbe] = []
    for url in target.section_urls:
        if scraper.requests_made >= max_requests:
            probes.append(
                SectionProbe(
                    url=url,
                    fetched=False,
                    links_found=0,
                    by_language={},
                    oromo_examples=(),
                    error=f"request budget of {max_requests} reached before this page",
                )
            )
            continue
        try:
            html = scraper.fetch(url)
        except ScrapeRefusedError as error:
            probes.append(SectionProbe(url, False, 0, {}, (), f"refused: {error}"))
            continue
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            probes.append(SectionProbe(url, False, 0, {}, (), f"{type(error).__name__}: {error}"))
            continue
        links = discover_links(url, html)
        counts: dict[str, int] = {}
        oromo: list[str] = []
        seen: set[str] = set()
        for link in links:
            _tally(link, target, counts, oromo, seen)
        probes.append(
            SectionProbe(
                url=url,
                fetched=True,
                links_found=len(links),
                by_language=counts,
                oromo_examples=tuple(oromo[:MAX_RETAINED_OROMO_EXAMPLES]),
            )
        )
    return probes


def discover(
    target: SiteTarget,
    *,
    max_requests: int,
    min_interval: float,
) -> SiteDiscovery:
    """Probe one site with both mechanisms under one shared request budget."""
    scraper = PoliteScraper(target.host, min_interval=min_interval)
    walk = walk_sitemaps(scraper, target, max_requests=max_requests)
    sections = probe_sections(scraper, target, max_requests=max_requests)
    return SiteDiscovery(
        target=target,
        robots=scraper.policy.describe(),
        sitemap=walk,
        sections=tuple(sections),
        requests_made=scraper.requests_made,
        effective_interval_seconds=scraper.effective_interval,
    )


def discover_all(
    targets: Sequence[SiteTarget], *, max_requests: int, min_interval: float
) -> Iterator[SiteDiscovery]:
    """Probe every target in order, yielding each result as it completes."""
    for target in targets:
        yield discover(target, max_requests=max_requests, min_interval=min_interval)
