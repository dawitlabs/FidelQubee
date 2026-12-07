"""Scraping: robots.txt is obeyed, rate limits apply, parallelism is never assumed.

No test here makes a network request. ``robots.txt`` fetching is driven through a
stub so the policy logic, including the fail-closed path, is exercised offline.
"""

from __future__ import annotations

import gzip
import io
import time
import urllib.error
import urllib.request
from collections.abc import Callable

import pytest

from fidelqubee.collection import scraping
from fidelqubee.collection.scraping import (
    CandidateDocument,
    RateLimiter,
    RobotsPolicy,
    ScrapeRefusedError,
    SitemapError,
    _decode,
    assess_parallelism,
    discover_links,
    extract_document,
    sitemap_locations,
)

ALLOW_ALL = "User-agent: *\nDisallow:\n"
DENY_ALL = "User-agent: *\nDisallow: /\n"
PARTIAL = "User-agent: *\nDisallow: /private/\nCrawl-delay: 7\n"


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@pytest.fixture
def serve_robots(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[str | Exception], None]:
    """Install a stub transport serving one robots.txt body, or raising."""

    def _serve(body: str | Exception) -> None:
        def fake_urlopen(
            request: object,  # noqa: ARG001  # urlopen's signature
            timeout: float = 0.0,  # noqa: ARG001
        ) -> _FakeResponse:
            if isinstance(body, Exception):
                raise body
            return _FakeResponse(body.encode("utf-8"))

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    return _serve


def sitemap_body(*urls: str) -> str:
    """A minimal well-formed ``urlset`` document."""
    entries = "".join(f"<url><loc>{u}</loc></url>" for u in urls)
    return (
        '<?xml version="1.0"?><urlset '
        f'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</urlset>'
    )


def _policy() -> RobotsPolicy:
    """Load a policy from whatever ``serve_robots`` is currently serving."""
    policy = RobotsPolicy(base_url="https://example.invalid")
    policy.load()
    return policy


class TestRobotsPolicy:
    def test_an_allow_all_policy_permits_fetching(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(ALLOW_ALL)
        policy = _policy()
        assert policy.fetched
        assert policy.can_fetch("https://example.invalid/news/article")

    def test_a_disallow_all_policy_refuses_everything(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(DENY_ALL)
        policy = _policy()
        assert not policy.can_fetch("https://example.invalid/news/article")

    def test_a_disallowed_subtree_is_refused_while_the_rest_is_allowed(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(PARTIAL)
        policy = _policy()
        assert policy.can_fetch("https://example.invalid/news/article")
        assert not policy.can_fetch("https://example.invalid/private/secret")

    def test_a_declared_crawl_delay_is_read(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(PARTIAL)
        assert _policy().crawl_delay() == pytest.approx(7.0)

    def test_an_unreachable_robots_txt_fails_closed(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        """An unreachable policy is not an absent policy."""
        serve_robots(urllib.error.URLError("no route"))
        policy = _policy()
        assert not policy.fetched
        assert policy.fetch_error is not None
        assert not policy.can_fetch("https://example.invalid/anything")

    def test_the_policy_describes_itself_for_the_audit_record(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(PARTIAL)
        described = _policy().describe()
        assert described["fetched"] is True
        assert described["declared_crawl_delay_seconds"] == pytest.approx(7.0)
        assert "robots.txt" in str(described["robots_url"])

    def test_the_user_agent_identifies_the_project(self) -> None:
        assert "FidelQubee" in scraping.USER_AGENT


class TestScraperRefusal:
    def test_a_disallowed_url_is_never_requested(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(DENY_ALL)
        scraper = scraping.PoliteScraper("https://example.invalid", min_interval=0.0)
        with pytest.raises(ScrapeRefusedError):
            scraper.fetch("https://example.invalid/news")
        assert scraper.requests_made == 0

    def test_a_declared_crawl_delay_raises_the_interval_floor(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(PARTIAL)
        scraper = scraping.PoliteScraper("https://example.invalid", min_interval=1.0)
        assert scraper.effective_interval == pytest.approx(7.0)

    def test_our_own_floor_applies_when_the_site_declares_nothing(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(ALLOW_ALL)
        scraper = scraping.PoliteScraper("https://example.invalid", min_interval=2.5)
        assert scraper.effective_interval == pytest.approx(2.5)

    def test_a_refusal_is_recorded_as_a_failure_not_dropped(
        self, serve_robots: Callable[[str | Exception], None]
    ) -> None:
        serve_robots(DENY_ALL)
        scraper = scraping.PoliteScraper("https://example.invalid", min_interval=0.0)
        documents, failures = scraper.fetch_documents(
            ["https://example.invalid/a", "https://example.invalid/b"], "amh_Ethi"
        )
        assert documents == []
        assert len(failures) == 2
        assert all("refused" in f.reason for f in failures)


class TestRateLimiter:
    def test_the_first_request_does_not_wait(self) -> None:
        limiter = RateLimiter(min_interval=5.0)
        assert limiter.wait() <= 0.0

    def test_a_second_request_waits_the_interval(self) -> None:
        limiter = RateLimiter(min_interval=0.05)
        limiter.wait()
        start = time.monotonic()
        limiter.wait()
        assert time.monotonic() - start >= 0.04

    def test_a_zero_interval_does_not_block(self) -> None:
        limiter = RateLimiter(min_interval=0.0)
        limiter.wait()
        assert limiter.wait() <= 0.0


class TestExtraction:
    def test_the_title_and_paragraphs_are_pulled_out(self) -> None:
        html = (
            "<html><head><title>ignored</title></head><body>"
            "<h1>የዜና አርዕስት</h1>"
            "<p>" + "ይህ በቂ ርዝመት ያለው አንቀጽ ነው እና ይወጣል። " * 2 + "</p>"
            "<p>short</p>"
            "</body></html>"
        )
        document = extract_document("https://example.invalid/a", "amh_Ethi", html)
        assert document.title == "የዜና አርዕስት"
        assert len(document.paragraphs) == 1

    def test_navigation_and_scripts_are_discarded(self) -> None:
        html = (
            "<body><nav><p>" + "navigation filler text repeated " * 3 + "</p></nav>"
            "<script>var x = 1;</script>"
            "<p>" + "This is the real article body and it is long enough. " * 2 + "</p>"
            "</body>"
        )
        document = extract_document("https://example.invalid/a", "eng", html)
        assert len(document.paragraphs) == 1
        assert "navigation" not in document.text

    def test_a_page_with_no_article_text_yields_no_paragraphs(self) -> None:
        document = extract_document("https://example.invalid/a", "amh_Ethi", "<body></body>")
        assert document.paragraphs == ()
        assert document.characters == 0

    def test_the_content_hash_is_stable_for_identical_bodies(self) -> None:
        html = "<body><p>" + "the same body text repeated here. " * 3 + "</p></body>"
        first = extract_document("https://example.invalid/a", "eng", html)
        second = extract_document("https://example.invalid/b", "eng", html)
        assert first.content_sha256 == second.content_sha256

    def test_the_fetch_time_is_recorded(self) -> None:
        document = extract_document("https://example.invalid/a", "eng", "<body></body>")
        assert document.fetched_at.endswith("+00:00")


class TestLinkDiscovery:
    def test_relative_links_become_absolute(self) -> None:
        html = '<a href="/news/one">one</a>'
        assert discover_links("https://example.invalid/", html) == [
            "https://example.invalid/news/one"
        ]

    def test_other_hosts_are_excluded_by_default(self) -> None:
        html = '<a href="https://other.invalid/x">x</a><a href="/y">y</a>'
        assert discover_links("https://example.invalid/", html) == ["https://example.invalid/y"]

    def test_other_hosts_can_be_included_deliberately(self) -> None:
        """The real target serves its content from a second domain."""
        html = '<a href="https://other.invalid/x">x</a>'
        assert discover_links("https://example.invalid/", html, same_host_only=False) == [
            "https://other.invalid/x"
        ]

    def test_fragments_are_stripped_and_duplicates_collapsed(self) -> None:
        html = '<a href="/a#one">1</a><a href="/a#two">2</a>'
        assert discover_links("https://example.invalid/", html) == ["https://example.invalid/a"]

    def test_non_http_schemes_are_ignored(self) -> None:
        html = '<a href="mailto:x@example.invalid">mail</a><a href="tel:123">t</a>'
        assert discover_links("https://example.invalid/", html) == []


class TestSitemap:
    def test_locations_are_read_from_a_namespaced_sitemap(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<url><loc>https://example.invalid/a</loc></url>"
            "<url><loc>https://example.invalid/b</loc></url>"
            "</urlset>"
        )
        assert sitemap_locations(xml) == [
            "https://example.invalid/a",
            "https://example.invalid/b",
        ]

    def test_a_sitemap_index_is_read_the_same_way(self) -> None:
        xml = (
            '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sitemap><loc>https://example.invalid/post-sitemap.xml</loc></sitemap>"
            "</sitemapindex>"
        )
        assert sitemap_locations(xml) == ["https://example.invalid/post-sitemap.xml"]

    def test_malformed_xml_fails_loudly(self) -> None:
        with pytest.raises(SitemapError, match="well-formed"):
            sitemap_locations("<urlset><loc>unclosed")

    def test_an_empty_sitemap_yields_nothing(self) -> None:
        assert sitemap_locations("<urlset></urlset>") == []


class TestParallelismAssessment:
    def _documents(self, count: int, language: str, text: str) -> list[CandidateDocument]:
        return [
            extract_document(
                f"https://example.invalid/{language}/{i}",
                language,
                f"<body><p>{text} {i} in 2024 with 15 people present here.</p></body>",
            )
            for i in range(count)
        ]

    def test_two_language_editions_are_never_declared_parallel(self) -> None:
        """The whole point: co-publication is not translation."""
        amharic = self._documents(5, "amh_Ethi", "ይህ ረጅም የአማርኛ ጽሑፍ ነው")
        oromo = self._documents(5, "gaz_Latn", "Kun barreeffama afaan Oromoo dheeraa")
        verdict = assess_parallelism(amharic, oromo)
        assert verdict.parallel is False

    def test_equal_counts_do_not_imply_correspondence(self) -> None:
        amharic = self._documents(5, "amh_Ethi", "ይህ ረጅም የአማርኛ ጽሑፍ ነው")
        oromo = self._documents(5, "gaz_Latn", "Kun barreeffama dheeraa")
        verdict = assess_parallelism(amharic, oromo)
        assert verdict.equal_document_counts
        assert verdict.parallel is False

    def test_high_numeric_overlap_still_does_not_imply_correspondence(self) -> None:
        """Even strong evidence is reported as evidence, not as a decision."""
        amharic = self._documents(3, "amh_Ethi", "ተመሳሳይ ቁጥሮች ያሉት ረጅም ጽሑፍ")
        oromo = self._documents(3, "gaz_Latn", "Barreeffama lakkoofsa walfakkaataa")
        verdict = assess_parallelism(amharic, oromo)
        assert verdict.numeric_overlap_ratio > 0.0
        assert verdict.parallel is False

    def test_an_empty_target_set_is_reported_honestly(self) -> None:
        """The measured outcome: the Oromo edition was not discoverable at all."""
        verdict = assess_parallelism(self._documents(3, "amh_Ethi", "ጽሑፍ"), [])
        assert verdict.target_documents == 0
        assert not verdict.equal_document_counts
        assert verdict.numeric_overlap_ratio == 0.0

    def test_the_reasoning_names_the_corpus_type(self) -> None:
        verdict = assess_parallelism([], [])
        assert "COMPARABLE" in verdict.reasoning
        assert "describe" in dir(verdict)


class TestGzippedResponses:
    """A ``.gz`` sitemap must read as XML, not as a malformed-sitemap error.

    Several sites publish their sitemap tree as gzipped files. Reading the bytes
    as text produces a parse failure at line 1 column 0, which is
    indistinguishable from a site serving broken XML, so a real tree of 31,629
    URLs once read as a site with seven unreadable sitemaps.
    """

    def test_a_gzipped_body_is_decompressed(self) -> None:
        payload = sitemap_body("https://example.invalid/afaanoromoo/1")
        assert sitemap_locations(_decode(gzip.compress(payload.encode("utf-8")))) == [
            "https://example.invalid/afaanoromoo/1"
        ]

    def test_plain_text_is_untouched(self) -> None:
        payload = sitemap_body("https://example.invalid/a")
        assert _decode(payload.encode("utf-8")) == payload

    def test_bytes_that_start_like_gzip_but_are_truncated_do_not_raise(self) -> None:
        """A truncated archive must degrade to replacement text, not crash a crawl."""
        assert _decode(b"\x1f\x8b" + b"\x00" * 4) is not None

    def test_invalid_utf8_is_replaced_rather_than_raising(self) -> None:
        assert "�" in _decode(b"\xff\xfe\x00valid")
