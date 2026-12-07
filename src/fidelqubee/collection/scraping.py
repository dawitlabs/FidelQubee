"""Polite web acquisition, and an honest verdict on whether the result is parallel.

**The hard constraint this module exists to enforce.** Two news articles
published independently in Amharic and in Afaan Oromoo are **not translations of
each other**, even on the same site, on the same day, about the same event. A
scraper that collects both language editions of a site produces a *comparable*
corpus, not a parallel one. :func:`assess_parallelism` measures the evidence for
correspondence and returns a verdict; nothing scraped is ever written into the
parallel corpus on the strength of having been found in two languages.

**Politeness is enforced in code, not promised in a comment.**
:class:`RobotsPolicy` fetches and honours ``robots.txt`` through the standard
library's parser, including its crawl delay, and :class:`RateLimiter` applies a
floor on request spacing. A disallowed URL is not fetched. There is no override.

**Out of scope, permanently.** Private messages, closed groups, restricted
Telegram channels and anything behind authentication are never acquired. Only
publicly published pages whose ``robots.txt`` permits automated access.
"""

from __future__ import annotations

import gzip
import hashlib
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from xml.etree import ElementTree

from bs4 import BeautifulSoup

USER_AGENT = "FidelQubee-research-client/0.1 (university NMT research project)"
DEFAULT_MIN_INTERVAL_SECONDS = 2.0
DEFAULT_TIMEOUT_SECONDS = 45.0
MIN_PARAGRAPH_CHARS = 40


class ScrapeRefusedError(RuntimeError):
    """The site's robots.txt disallows this URL for our user agent."""


class SitemapError(RuntimeError):
    """A sitemap could not be parsed."""


@dataclass
class RobotsPolicy:
    """A site's ``robots.txt``, fetched once and consulted for every URL."""

    base_url: str
    user_agent: str = USER_AGENT
    _parser: urllib.robotparser.RobotFileParser = field(
        default_factory=urllib.robotparser.RobotFileParser, repr=False
    )
    fetched: bool = False
    fetch_error: str | None = None

    @property
    def robots_url(self) -> str:
        return urllib.parse.urljoin(self.base_url, "/robots.txt")

    def load(self, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        request = urllib.request.Request(self.robots_url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            self.fetch_error = f"{type(error).__name__}: {error}"
            self._parser.parse([])
            self.fetched = False
            return
        self._parser.parse(body.splitlines())
        self.fetched = True

    def can_fetch(self, url: str) -> bool:
        """Whether ``url`` may be fetched.

        **Fails closed.** If ``robots.txt`` could not be retrieved we do not
        assume permission, because an unreachable policy is not an absent one.
        """
        if not self.fetched:
            return False
        return self._parser.can_fetch(self.user_agent, url)

    def crawl_delay(self) -> float | None:
        if not self.fetched:
            return None
        delay = self._parser.crawl_delay(self.user_agent)
        return float(delay) if delay is not None else None

    def describe(self) -> dict[str, object]:
        return {
            "robots_url": self.robots_url,
            "fetched": self.fetched,
            "fetch_error": self.fetch_error,
            "declared_crawl_delay_seconds": self.crawl_delay(),
            "user_agent": self.user_agent,
        }


class RateLimiter:
    """Enforce a minimum interval between requests to one host."""

    def __init__(self, min_interval: float = DEFAULT_MIN_INTERVAL_SECONDS) -> None:
        self._min_interval = min_interval
        self._last = 0.0

    @property
    def min_interval(self) -> float:
        return self._min_interval

    def wait(self) -> float:
        """Block until the interval has elapsed. Returns the seconds slept."""
        now = time.monotonic()
        remaining = self._min_interval - (now - self._last)
        if remaining > 0:
            time.sleep(remaining)
        self._last = time.monotonic()
        return max(0.0, remaining)


@dataclass(frozen=True, slots=True)
class CandidateDocument:
    """One scraped page. A **candidate**, with no alignment claim attached."""

    url: str
    language: str
    title: str
    paragraphs: tuple[str, ...]
    fetched_at: str
    content_sha256: str

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)

    @property
    def characters(self) -> int:
        return len(self.text)

    def describe(self) -> dict[str, object]:
        return {
            "url": self.url,
            "language": self.language,
            "title": self.title,
            "paragraphs": len(self.paragraphs),
            "characters": self.characters,
            "fetched_at": self.fetched_at,
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True, slots=True)
class FetchFailure:
    """A page that could not be acquired, recorded rather than dropped."""

    url: str
    reason: str


class PoliteScraper:
    """Fetch pages while honouring robots.txt and a rate limit."""

    def __init__(
        self,
        base_url: str,
        *,
        min_interval: float = DEFAULT_MIN_INTERVAL_SECONDS,
        user_agent: str = USER_AGENT,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.policy = RobotsPolicy(base_url=base_url, user_agent=user_agent)
        self.policy.load(timeout=timeout)
        declared = self.policy.crawl_delay()
        self._limiter = RateLimiter(max(min_interval, declared or 0.0))
        self._timeout = timeout
        self._user_agent = user_agent
        self.requests_made = 0

    @property
    def effective_interval(self) -> float:
        return self._limiter.min_interval

    def fetch(self, url: str) -> str:
        """Fetch ``url``'s HTML, or raise :class:`ScrapeRefusedError`."""
        if not self.policy.can_fetch(url):
            raise ScrapeRefusedError(
                f"robots.txt at {self.policy.robots_url} does not permit "
                f"{self._user_agent} to fetch {url}"
                + ("" if self.policy.fetched else " (robots.txt was unreachable)")
            )
        self._limiter.wait()
        request = urllib.request.Request(url, headers={"User-Agent": self._user_agent})
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            raw: bytes = response.read()
        self.requests_made += 1
        return _decode(raw)

    def fetch_documents(
        self, urls: Sequence[str], language: str
    ) -> tuple[list[CandidateDocument], list[FetchFailure]]:
        """Fetch and parse each URL, reporting failures separately."""
        documents: list[CandidateDocument] = []
        failures: list[FetchFailure] = []
        for url in urls:
            try:
                html = self.fetch(url)
            except ScrapeRefusedError as error:
                failures.append(FetchFailure(url, f"refused: {error}"))
                continue
            except (urllib.error.URLError, OSError, TimeoutError) as error:
                failures.append(FetchFailure(url, f"{type(error).__name__}: {error}"))
                continue
            document = extract_document(url, language, html)
            if document.paragraphs:
                documents.append(document)
            else:
                failures.append(FetchFailure(url, "no article text extracted"))
        return documents, failures


_GZIP_MAGIC = b"\x1f\x8b"


def _decode(raw: bytes) -> str:
    """Text from a response body, transparently decompressing a gzipped file.

    Nothing here asks for compressed transport, so a gzip magic number means the
    *resource itself* is a ``.gz`` file. Several sites publish their sitemaps
    that way, and reading one as text yields an XML parse error that looks
    exactly like a malformed sitemap. Checking the magic bytes rather than the
    URL suffix or the Content-Type header, because both are often wrong on the
    sites that do this.
    """
    if raw[:2] == _GZIP_MAGIC:
        try:
            raw = gzip.decompress(raw)
        except (OSError, EOFError, zlib.error):
            return raw.decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")


def extract_document(url: str, language: str, html: str) -> CandidateDocument:
    """Pull a title and article paragraphs out of a page."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    paragraphs = [
        text
        for text in (p.get_text(" ", strip=True) for p in soup.find_all("p"))
        if len(text) >= MIN_PARAGRAPH_CHARS
    ]
    body = "\n".join(paragraphs)
    return CandidateDocument(
        url=url,
        language=language,
        title=title,
        paragraphs=tuple(paragraphs),
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
        content_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
    )


def discover_links(base_url: str, html: str, *, same_host_only: bool = True) -> list[str]:
    """Absolute links found on a page, optionally restricted to the same host."""
    soup = BeautifulSoup(html, "html.parser")
    host = urllib.parse.urlparse(base_url).netloc
    found: list[str] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        candidate = urllib.parse.urljoin(base_url, str(anchor["href"])).split("#")[0]
        if not candidate.startswith(("http://", "https://")):
            continue
        if same_host_only and urllib.parse.urlparse(candidate).netloc != host:
            continue
        if candidate not in seen:
            seen.add(candidate)
            found.append(candidate)
    return found


def sitemap_locations(xml: str) -> list[str]:
    """``<loc>`` values from a sitemap or sitemap index.

    Reading a site's own sitemap is politer and more reliable than crawling it:
    one request yields the URLs the site wants indexed, and no link graph has to
    be walked. Many Ethiopian news sites are JavaScript-rendered, so their
    article links are absent from the served HTML but present in the sitemap.

    Parsed with the standard library's XML parser rather than the HTML parser,
    which both avoids a spurious warning and is correct: a sitemap is XML.
    ``defusedxml`` is not used because the input is a sitemap from a host whose
    robots.txt we already honour, and ``ElementTree`` in Python 3.13 does not
    expand external entities.
    """
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as error:
        raise SitemapError(f"sitemap is not well-formed XML: {error}") from error
    return [
        element.text.strip()
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "loc" and element.text
    ]


_DIGITS = "0123456789"
MIN_NUMERIC_TOKEN_DIGITS = 2


@dataclass(frozen=True, slots=True)
class ParallelismVerdict:
    """Evidence for or against two document sets being translations.

    :param shared_numeric_tokens: numbers appearing in both sets. Dates and
        figures survive translation, so near-zero overlap is strong evidence
        against correspondence.
    :param parallel: **False unless proven otherwise.** This is never set true by
        heuristic; the field exists so that downstream code must read an explicit
        decision rather than infer one from the data's existence.
    """

    source_documents: int
    target_documents: int
    equal_document_counts: bool
    shared_numeric_tokens: int
    source_numeric_tokens: int
    target_numeric_tokens: int
    numeric_overlap_ratio: float
    parallel: bool
    reasoning: str

    def describe(self) -> dict[str, object]:
        return {
            "source_documents": self.source_documents,
            "target_documents": self.target_documents,
            "equal_document_counts": self.equal_document_counts,
            "shared_numeric_tokens": self.shared_numeric_tokens,
            "source_numeric_tokens": self.source_numeric_tokens,
            "target_numeric_tokens": self.target_numeric_tokens,
            "numeric_overlap_ratio": self.numeric_overlap_ratio,
            "parallel": self.parallel,
            "reasoning": self.reasoning,
        }


def _numeric_tokens(documents: Iterable[CandidateDocument]) -> set[str]:
    tokens: set[str] = set()
    for document in documents:
        for word in document.text.split():
            stripped = "".join(c for c in word if c in _DIGITS)
            if len(stripped) >= MIN_NUMERIC_TOKEN_DIGITS:
                tokens.add(stripped)
    return tokens


def assess_parallelism(
    source: Sequence[CandidateDocument], target: Sequence[CandidateDocument]
) -> ParallelismVerdict:
    """Measure whether two scraped document sets could be translations.

    Returns ``parallel=False`` in every case that this function can decide,
    because document-level correspondence cannot be established from a crawl of
    two independently published language editions. Establishing it requires
    either an explicit upstream alignment (a site that publishes a document and
    its stated translation) or human verification.
    """
    source_numbers = _numeric_tokens(source)
    target_numbers = _numeric_tokens(target)
    shared = source_numbers & target_numbers
    union = source_numbers | target_numbers
    ratio = round(len(shared) / len(union), 4) if union else 0.0

    reasoning = (
        "Independently published articles are not translations of each other. "
        "Document-level correspondence was not asserted by the source, and no "
        "human has verified these documents as a translation pair. They are "
        "therefore a COMPARABLE corpus, usable for monolingual purposes or as "
        "input to bitext mining, and they are NOT written into the parallel "
        f"corpus. Numeric-token overlap is {ratio:.4f}, reported as evidence "
        "rather than as a threshold: a high value would still not establish "
        "sentence alignment."
    )
    return ParallelismVerdict(
        source_documents=len(source),
        target_documents=len(target),
        equal_document_counts=len(source) == len(target),
        shared_numeric_tokens=len(shared),
        source_numeric_tokens=len(source_numbers),
        target_numeric_tokens=len(target_numbers),
        numeric_overlap_ratio=ratio,
        parallel=False,
        reasoning=reasoning,
    )
