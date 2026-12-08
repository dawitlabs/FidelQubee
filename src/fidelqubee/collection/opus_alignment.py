"""Read an OPUS ``cesAlign`` link file and report what each Moses line is made of.

**Why a Moses line count is not a sentence-pair count.** OPUS publishes every
corpus in Moses format, two files whose Nth lines are declared translations of
each other, and separately in XML, where the same alignment is a list of links
between sentence identifiers. The XML carries one fact the Moses files throw
away: how many sentences went into each side of each line.

A link reading ``xtargets="1;16 17 18"`` is one source sentence against three
target sentences. The Moses writer concatenates the three, so the line looks
like a sentence pair and is a paragraph pair. For the Amharic/Afaan Oromoo
``wikimedia`` corpus that is the usual case rather than the exception, which is
why :class:`AlignmentArity` exists and why admitting these pairs on a line count
would have been admitting something other than what the count described.

**What this module cannot tell you.** The ``wikimedia`` XML for this pair is a
flat ``<text>`` of ``<s>`` elements with no ``<doc>`` boundaries, no article
titles and no URLs, and its single ``linkGrp`` names the whole-language dump as
both documents. There is therefore no article identifier to do document-level
contamination analysis with, and :func:`contiguous_runs` offers a stated proxy
rather than a substitute: sentences whose identifiers run consecutively in the
source dump were adjacent in it, which for an article-ordered dump makes a run a
plausible article fragment. It is a proxy, it is labelled one everywhere it is
reported, and it is not evidence about which article anything came from.
"""

from __future__ import annotations

import gzip
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

_LINK = re.compile(r'<link\s+id="(?P<id>[^"]+)"\s+xtargets="(?P<targets>[^"]*)"\s*/>')
_LINK_GROUP = re.compile(r'<linkGrp[^>]*fromDoc="(?P<source>[^"]*)"[^>]*toDoc="(?P<target>[^"]*)"')

ONE_TO_ONE = (1, 1)
"""The only arity for which a Moses line is a sentence pair.

Named because every count in this module is reported relative to it."""


class AlignmentError(RuntimeError):
    """An OPUS link file could not be read, or disagrees with the Moses files."""


@dataclass(frozen=True, slots=True)
class Link:
    """One alignment link: the sentence ids on each side.

    :param source_ids: identifiers on the ``fromDoc`` side, in file order. Empty
        is legal in cesAlign and means a target-only insertion, which cannot
        become a Moses line and is counted separately.
    """

    link_id: str
    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]

    @property
    def arity(self) -> tuple[int, int]:
        return (len(self.source_ids), len(self.target_ids))

    @property
    def is_one_to_one(self) -> bool:
        return self.arity == ONE_TO_ONE

    @property
    def sentences_concatenated(self) -> int:
        """How many sentences beyond the first were merged into either side.

        Zero for a one-to-one link. This is the quantity that makes a Moses line
        longer than the sentence it claims to be.
        """
        return max(0, len(self.source_ids) - 1) + max(0, len(self.target_ids) - 1)


@dataclass(frozen=True, slots=True)
class AlignmentArity:
    """How many of a corpus's Moses lines are really sentence pairs.

    :param usable_links: links with at least one sentence on each side, which is
        the number of lines the Moses writer produces. Compared against the
        Moses line count by :meth:`agrees_with`, because a disagreement means
        the XML and the Moses files describe different alignments and neither
        can then be used to qualify the other.
    :param one_to_one: links that are genuinely one sentence against one.
    """

    source_document: str
    target_document: str
    links: int
    usable_links: int
    source_only: int
    target_only: int
    one_to_one: int
    source_multiple: int
    target_multiple: int
    both_multiple: int
    arity_counts: dict[str, int]
    sentences_concatenated: int
    largest_arity: tuple[int, int]

    @property
    def one_to_one_rate(self) -> float:
        return round(self.one_to_one / self.usable_links, 6) if self.usable_links else 0.0

    def agrees_with(self, moses_lines: int) -> bool:
        return self.usable_links == moses_lines

    def describe(self) -> dict[str, object]:
        return {
            "source_document": self.source_document,
            "target_document": self.target_document,
            "links": self.links,
            "usable_links": self.usable_links,
            "links_with_no_target": self.source_only,
            "links_with_no_source": self.target_only,
            "one_to_one_links": self.one_to_one,
            "one_to_one_rate": self.one_to_one_rate,
            "links_with_several_source_sentences": self.source_multiple,
            "links_with_several_target_sentences": self.target_multiple,
            "links_with_several_on_both_sides": self.both_multiple,
            "arity_counts": dict(sorted(self.arity_counts.items())),
            "sentences_concatenated_beyond_the_first": self.sentences_concatenated,
            "largest_arity": list(self.largest_arity),
            "what_one_to_one_means": (
                "Only a one-to-one link makes its Moses line a sentence pair. Every "
                "other arity concatenates sentences on one or both sides, so the "
                "line is a paragraph pair wearing a sentence pair's line number."
            ),
        }


def read_links(path: Path) -> tuple[str, str, tuple[Link, ...]]:
    """Parse a gzipped or plain cesAlign file into its links.

    :raises AlignmentError: if no ``linkGrp`` or no links are found. An empty
        parse of a well-formed file would otherwise be reported as a corpus with
        perfect alignment.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        text = handle.read()

    group = _LINK_GROUP.search(text)
    if group is None:
        raise AlignmentError(f"{path}: no linkGrp element, so there is no alignment to read")

    links = tuple(
        Link(
            link_id=match.group("id"),
            source_ids=tuple(_side(match.group("targets"), 0)),
            target_ids=tuple(_side(match.group("targets"), 1)),
        )
        for match in _LINK.finditer(text)
    )
    if not links:
        raise AlignmentError(f"{path}: linkGrp present but no link elements parsed")
    return group.group("source"), group.group("target"), links


def _side(targets: str, index: int) -> list[str]:
    parts = targets.split(";")
    if index >= len(parts):
        return []
    return [token for token in parts[index].split() if token]


def arity(source_document: str, target_document: str, links: Sequence[Link]) -> AlignmentArity:
    """Summarize every link's arity."""
    counts: Counter[str] = Counter()
    one_to_one = source_multiple = target_multiple = both_multiple = 0
    source_only = target_only = 0
    concatenated = 0
    largest = (0, 0)

    for link in links:
        left, right = link.arity
        if right == 0:
            source_only += 1
            continue
        if left == 0:
            target_only += 1
            continue
        counts[f"{left}:{right}"] += 1
        concatenated += link.sentences_concatenated
        if left * right > largest[0] * largest[1]:
            largest = (left, right)
        if link.is_one_to_one:
            one_to_one += 1
        elif left > 1 and right > 1:
            both_multiple += 1
        elif left > 1:
            source_multiple += 1
        else:
            target_multiple += 1

    return AlignmentArity(
        source_document=source_document,
        target_document=target_document,
        links=len(links),
        usable_links=sum(counts.values()),
        source_only=source_only,
        target_only=target_only,
        one_to_one=one_to_one,
        source_multiple=source_multiple,
        target_multiple=target_multiple,
        both_multiple=both_multiple,
        arity_counts=dict(counts),
        sentences_concatenated=concatenated,
        largest_arity=largest,
    )


@dataclass(frozen=True, slots=True)
class ContiguityProxy:
    """Consecutive-identifier runs, offered as a document proxy and labelled one.

    :param runs: maximal sets of source sentence ids that are consecutive
        integers. In a dump written article by article, a run is a plausible
        article fragment.
    :param monotonic_links: links whose source id is greater than the previous
        link's. A corpus whose links walk the source dump in order was written
        in document order; one that jumps around was reordered, and runs then
        say less.
    """

    runs: int
    largest_run: int
    singleton_runs: int
    monotonic_links: int
    total_links: int

    @property
    def adjacent_pairs(self) -> int:
        """Links that have a predecessor to be in order with.

        The denominator for :attr:`monotonic_rate`. Dividing by
        :attr:`total_links` instead caps the rate at ``(n-1)/n``, so a corpus in
        perfect source order reports 0.8 on five links and never reaches 1.0.
        """
        return max(0, self.total_links - 1)

    @property
    def monotonic_rate(self) -> float:
        return round(self.monotonic_links / self.adjacent_pairs, 6) if self.adjacent_pairs else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "contiguous_runs": self.runs,
            "largest_run": self.largest_run,
            "runs_of_one": self.singleton_runs,
            "links_in_increasing_source_order": self.monotonic_links,
            "adjacent_link_pairs": self.adjacent_pairs,
            "monotonic_rate": self.monotonic_rate,
            "this_is_a_proxy": (
                "The wikimedia XML carries no document boundary, article title or "
                "URL, so there is no article identifier to group by. A run of "
                "consecutive sentence identifiers was adjacent in the source dump "
                "and is a plausible article fragment. It is not evidence of which "
                "article anything came from and is never reported as one."
            ),
        }


def contiguous_runs(links: Iterable[Link]) -> ContiguityProxy:
    """Group links by consecutive source sentence identifiers.

    Non-numeric identifiers are each their own run: guessing at an ordering for
    them would invent the structure this function is supposed to measure.
    """
    ordered = [link for link in links if link.source_ids and link.target_ids]
    numbers: list[int] = []
    non_numeric = 0
    previous: int | None = None
    monotonic = 0
    for link in ordered:
        first = link.source_ids[0]
        if not first.isdigit():
            non_numeric += 1
            continue
        value = int(first)
        numbers.append(value)
        if previous is not None and value > previous:
            monotonic += 1
        previous = value

    lengths = _run_lengths(sorted(set(numbers)))
    return ContiguityProxy(
        runs=len(lengths) + non_numeric,
        largest_run=max(lengths) if lengths else 0,
        singleton_runs=sum(1 for length in lengths if length == 1) + non_numeric,
        monotonic_links=monotonic,
        total_links=len(ordered),
    )


def _run_lengths(ordered: Sequence[int]) -> list[int]:
    """Lengths of the maximal consecutive-integer runs in a sorted unique sequence."""
    if not ordered:
        return []
    lengths = [1]
    for previous, current in pairwise(ordered):
        if current == previous + 1:
            lengths[-1] += 1
        else:
            lengths.append(1)
    return lengths
