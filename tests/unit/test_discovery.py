"""Tests for the two-mechanism site discovery.

Phase C's whole claim rests on telling three states apart: a site that has no
Afaan Oromoo content, a site whose Afaan Oromoo content our sitemap walk could
not see, and a walk that simply ran out of budget. Conflating them is how
Round 02 concluded "no Oromo content found" from 9% of one site's sitemaps, so
these tests pin each state separately.

No network: a stub scraper serves canned XML and HTML, and the request counter
behaves like the real one so the budget logic is exercised for real.
"""

from __future__ import annotations

import pytest

from fidelqubee.collection.discovery import (
    AMHARIC,
    MAX_RETAINED_OROMO_EXAMPLES,
    OROMO,
    UNKNOWN,
    SectionProbe,
    SiteDiscovery,
    SitemapWalk,
    SiteTarget,
    probe_sections,
    walk_sitemaps,
)
from fidelqubee.collection.scraping import ScrapeRefusedError


class StubScraper:
    """Serves canned responses and counts requests like the real scraper."""

    def __init__(self, pages: dict[str, str], *, refuse: frozenset[str] = frozenset()) -> None:
        self.pages = pages
        self.refuse = refuse
        self.requests_made = 0
        self.requested: list[str] = []

    def fetch(self, url: str) -> str:
        self.requested.append(url)
        if url in self.refuse:
            raise ScrapeRefusedError(f"robots.txt does not permit {url}")
        if url not in self.pages:
            raise OSError(f"404 {url}")
        self.requests_made += 1
        return self.pages[url]


def urlset(*urls: str) -> str:
    entries = "".join(f"<url><loc>{u}</loc></url>" for u in urls)
    return f'<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</urlset>'


def sitemapindex(*urls: str) -> str:
    entries = "".join(f"<sitemap><loc>{u}</loc></sitemap>" for u in urls)
    return (
        '<?xml version="1.0"?><sitemapindex '
        f'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</sitemapindex>'
    )


def links(*hrefs: str) -> str:
    anchors = "".join(f'<a href="{h}">x</a>' for h in hrefs)
    return f"<html><body>{anchors}</body></html>"


TARGET = SiteTarget(
    name="example",
    host="https://example.invalid",
    oromo_markers=("/afaanoromoo",),
    amharic_markers=("/amharic",),
    section_urls=("https://example.invalid/afaanoromoo",),
)


class TestClassify:
    def test_the_oromo_marker_wins_when_both_appear_in_one_url(self) -> None:
        """A nested section must not be read as its parent.

        If the Amharic marker were tested first, every Oromo URL on a site that
        nests one section under the other would be counted as Amharic, and the
        Oromo count would be zero for a structural reason.
        """
        target = SiteTarget("t", "https://h.invalid", ("/afaanoromoo",), ("/am",))
        assert target.classify("https://h.invalid/am/afaanoromoo/story") == OROMO

    def test_markers_are_matched_case_insensitively(self) -> None:
        assert TARGET.classify("https://example.invalid/AfaanOromoo/Story") == OROMO

    def test_a_url_matching_nothing_is_unknown_not_guessed(self) -> None:
        assert TARGET.classify("https://example.invalid/sport/1") == UNKNOWN

    def test_the_amharic_marker_gives_the_oromo_count_a_denominator(self) -> None:
        assert TARGET.classify("https://example.invalid/amharic/1") == AMHARIC


class TestSitemapWalk:
    def test_a_whole_tree_is_read_and_counted_by_language(self) -> None:
        scraper = StubScraper(
            {
                "https://example.invalid/sitemap.xml": sitemapindex(
                    "https://example.invalid/sm-1.xml", "https://example.invalid/sm-2.xml"
                ),
                "https://example.invalid/sm-1.xml": urlset(
                    "https://example.invalid/amharic/1", "https://example.invalid/amharic/2"
                ),
                "https://example.invalid/sm-2.xml": urlset(
                    "https://example.invalid/afaanoromoo/1", "https://example.invalid/sport/9"
                ),
            }
        )
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert walk.exhausted
        assert walk.stopped_because == "whole sitemap tree read"
        assert walk.sitemaps_read == 2
        assert walk.urls_seen == 4
        assert walk.by_language == {AMHARIC: 2, OROMO: 1, UNKNOWN: 1}

    def test_running_out_of_budget_is_reported_as_an_unfinished_walk(self) -> None:
        """The distinction Round 02 lost.

        A zero Oromo count from an unfinished walk is not a negative result, and
        the walk must say so in a form a report can quote.
        """
        scraper = StubScraper(
            {
                "https://example.invalid/sitemap.xml": sitemapindex(
                    *[f"https://example.invalid/sm-{i}.xml" for i in range(6)]
                ),
                **{
                    f"https://example.invalid/sm-{i}.xml": urlset(
                        f"https://example.invalid/amharic/{i}"
                    )
                    for i in range(6)
                },
            }
        )
        walk = walk_sitemaps(scraper, TARGET, max_requests=3)
        assert not walk.exhausted
        assert "unread" in walk.stopped_because
        assert walk.by_language.get(OROMO, 0) == 0

    def test_a_complete_walk_finding_nothing_is_a_real_negative_result(self) -> None:
        scraper = StubScraper(
            {
                "https://example.invalid/sitemap.xml": urlset(
                    "https://example.invalid/amharic/1", "https://example.invalid/amharic/2"
                )
            }
        )
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert walk.exhausted
        assert walk.by_language.get(OROMO, 0) == 0

    def test_a_url_listed_in_two_sitemaps_is_counted_once(self) -> None:
        scraper = StubScraper(
            {
                "https://example.invalid/sitemap.xml": sitemapindex(
                    "https://example.invalid/a.xml", "https://example.invalid/b.xml"
                ),
                "https://example.invalid/a.xml": urlset("https://example.invalid/afaanoromoo/1"),
                "https://example.invalid/b.xml": urlset("https://example.invalid/afaanoromoo/1"),
            }
        )
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert walk.urls_seen == 1
        assert walk.by_language == {OROMO: 1}

    def test_a_robots_refusal_stops_the_entry_point_search_instead_of_retrying(self) -> None:
        """Four refused requests to one host, to learn what one already said.

        A site that refuses our agent at one sitemap path refuses it at all of
        them, so continuing down the list is both pointless and impolite.
        """
        scraper = StubScraper({}, refuse=frozenset({"https://example.invalid/sitemap.xml"}))
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert scraper.requested == ["https://example.invalid/sitemap.xml"]
        assert walk.entry_point is None
        assert "no sitemap could be read" in walk.stopped_because

    def test_a_malformed_sitemap_is_recorded_and_the_walk_continues(self) -> None:
        scraper = StubScraper(
            {
                "https://example.invalid/sitemap.xml": sitemapindex(
                    "https://example.invalid/broken.xml", "https://example.invalid/good.xml"
                ),
                "https://example.invalid/broken.xml": "not xml at all",
                "https://example.invalid/good.xml": urlset("https://example.invalid/afaanoromoo/1"),
            }
        )
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert walk.by_language == {OROMO: 1}
        assert any("broken.xml" in error for error in walk.errors)
        assert walk.exhausted

    def test_a_missing_conventional_path_is_skipped_and_the_next_is_tried(self) -> None:
        scraper = StubScraper(
            {
                "https://example.invalid/sitemap_index.xml": urlset(
                    "https://example.invalid/afaanoromoo/1"
                )
            }
        )
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert walk.entry_point == "https://example.invalid/sitemap_index.xml"
        assert walk.by_language == {OROMO: 1}

    def test_retained_examples_stop_at_the_declared_cap_but_the_count_does_not(self) -> None:
        """The count is the evidence; the examples are a sample of it.

        A cap applied to both would understate a site by a factor of its own
        size, which is how a 31,629-URL finding once read as ten.
        """
        many = [
            f"https://example.invalid/afaanoromoo/{i}"
            for i in range(MAX_RETAINED_OROMO_EXAMPLES + 50)
        ]
        scraper = StubScraper({"https://example.invalid/sitemap.xml": urlset(*many)})
        walk = walk_sitemaps(scraper, TARGET, max_requests=10)
        assert walk.by_language[OROMO] == len(many)
        assert len(walk.oromo_examples) == MAX_RETAINED_OROMO_EXAMPLES


class TestSectionProbe:
    def test_outbound_links_are_classified_by_language(self) -> None:
        scraper = StubScraper(
            {
                "https://example.invalid/afaanoromoo": links(
                    "/afaanoromoo/story-1", "/afaanoromoo/story-2", "/amharic/x", "/sport/y"
                )
            }
        )
        (probe,) = probe_sections(scraper, TARGET, max_requests=10)
        assert probe.fetched
        assert probe.by_language == {OROMO: 2, AMHARIC: 1, UNKNOWN: 1}

    def test_a_refusal_is_recorded_without_pretending_the_page_was_empty(self) -> None:
        scraper = StubScraper({}, refuse=frozenset({"https://example.invalid/afaanoromoo"}))
        (probe,) = probe_sections(scraper, TARGET, max_requests=10)
        assert not probe.fetched
        assert probe.links_found == 0
        assert "refused" in probe.error

    def test_a_section_skipped_for_budget_says_so_rather_than_reporting_zero(self) -> None:
        scraper = StubScraper({"https://example.invalid/afaanoromoo": links("/afaanoromoo/1")})
        scraper.requests_made = 10
        (probe,) = probe_sections(scraper, TARGET, max_requests=10)
        assert not probe.fetched
        assert "budget" in probe.error


class TestTheCentralProperty:
    @staticmethod
    def discovery(sitemap_oromo: int, section_oromo: int) -> SiteDiscovery:
        return SiteDiscovery(
            target=TARGET,
            robots={},
            sitemap=SitemapWalk(
                entry_point="https://example.invalid/sitemap.xml",
                sitemaps_listed=1,
                sitemaps_read=1,
                urls_seen=sitemap_oromo,
                by_language={OROMO: sitemap_oromo} if sitemap_oromo else {},
                oromo_examples=(),
                exhausted=True,
                stopped_because="whole sitemap tree read",
            ),
            sections=(
                SectionProbe(
                    url="https://example.invalid/afaanoromoo",
                    fetched=True,
                    links_found=section_oromo,
                    by_language={OROMO: section_oromo} if section_oromo else {},
                    oromo_examples=(),
                ),
            ),
            requests_made=2,
            effective_interval_seconds=2.0,
        )

    def test_the_sitemap_is_called_blind_only_when_a_section_proves_it(self) -> None:
        """The exact shape of the Phase C finding, as a truth table.

        Measured on fanamc.com: 81 of 81 sitemaps read, 137,900 URLs, zero
        Afaan Oromoo; the site's own section page linked 81 and its second page
        119. That is this property being True, and it is the reason a sitemap
        result alone cannot settle whether a site publishes a language.
        """
        assert self.discovery(0, 81).sitemap_misses_section_content

    def test_a_sitemap_that_found_the_content_is_not_called_blind(self) -> None:
        assert not self.discovery(31629, 29).sitemap_misses_section_content

    def test_both_mechanisms_finding_nothing_is_not_a_blindness_claim(self) -> None:
        """Absence of evidence from both is not evidence that one failed."""
        assert not self.discovery(0, 0).sitemap_misses_section_content

    @pytest.mark.parametrize(
        ("sitemap", "section", "total"), [(0, 81, 81), (31629, 29, 31658), (0, 0, 0)]
    )
    def test_the_total_sums_both_mechanisms(self, sitemap: int, section: int, total: int) -> None:
        assert self.discovery(sitemap, section).oromo_urls_found == total
