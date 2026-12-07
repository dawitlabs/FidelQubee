"""Negative controls for the alignment diagnostics, including difficult ones.

**A diagnostic that has never been shown to separate anything is not a
diagnostic.** These generators build pairs that are known to be wrong, so the
scoring can be measured rather than believed.

**Random shuffling is the easy case and proves almost nothing.** Two sentences
drawn at random from a corpus about different topics share no vocabulary, so any
lexical signal separates them. The controls that matter are the ones designed to
be hard: a target of the right length, a target from a lexically similar source,
a target from the same document, and a true pair corrupted in exactly one
respect. The last kind is the sharpest, because it tests one signal with
everything else held constant.

Every negative is **synthetic and labelled**. None of them is written to the
corpus, and each carries the kind of corruption applied, so a separation result
can be reported per kind instead of as one flattering average.
"""

from __future__ import annotations

import random
import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from fidelqubee.collection.dedup import jaccard, shingles
from fidelqubee.quality.signals import AMHARIC_NEGATION_PREFIXES, OROMO_NEGATION_TOKENS

_ASCII_NUMBER = re.compile(r"\d+")
_LENGTH_WINDOW = 1
_MIN_TOKENS_FOR_TRUNCATION = 6
_MIN_GROUP_FOR_WITHIN_DOCUMENT = 2
_MIN_TOKENS_TO_INSERT_NEGATOR = 2


class NegativeKind(StrEnum):
    """How a known-wrong pair was built. Ordered roughly easiest to hardest."""

    SHUFFLED = "shuffled"
    LENGTH_MATCHED = "length_matched"
    LEXICAL_NEIGHBOUR = "lexical_neighbour"
    SAME_DOCUMENT = "same_document"
    TRUNCATED_TARGET = "truncated_target"
    NUMERAL_CORRUPTED = "numeral_corrupted"
    NEGATION_FLIPPED = "negation_flipped"


@dataclass(frozen=True, slots=True)
class Candidate:
    """One pair to score, labelled with where it came from."""

    amharic: str
    oromo: str
    kind: str
    origin_pair_id: str


@dataclass(frozen=True, slots=True)
class Example:
    """The minimum a control generator needs about a real corpus record."""

    pair_id: str
    amharic: str
    oromo: str
    doc_id: str


def positives(examples: Sequence[Example]) -> list[Candidate]:
    """The real pairs, as candidates, so positives and negatives score alike."""
    return [Candidate(e.amharic, e.oromo, "positive", e.pair_id) for e in examples]


def shuffled(examples: Sequence[Example], *, seed: int) -> list[Candidate]:
    """Pair each Amharic side with another record's Oromo side, chosen at random.

    The easy control. Reported so the hard ones can be read against it: a signal
    that separates only this is a topic detector.
    """
    rng = random.Random(seed)
    targets = [e.oromo for e in examples]
    rotated = targets[1:] + targets[:1]
    rng.shuffle(rotated)
    return [
        Candidate(source.amharic, target, NegativeKind.SHUFFLED.value, source.pair_id)
        for source, target in zip(examples, rotated, strict=True)
        if target != source.oromo
    ]


def length_matched(examples: Sequence[Example], *, seed: int) -> list[Candidate]:
    """Pair each Amharic side with a wrong Oromo side of near-identical length.

    Removes length from the signal entirely, so anything that still separates is
    responding to content.
    """
    rng = random.Random(seed)
    by_length: dict[int, list[Example]] = {}
    for example in examples:
        by_length.setdefault(len(example.oromo.split()), []).append(example)

    out: list[Candidate] = []
    for source in examples:
        want = len(source.oromo.split())
        pool = [
            other
            for offset in range(-_LENGTH_WINDOW, _LENGTH_WINDOW + 1)
            for other in by_length.get(want + offset, ())
            if other.pair_id != source.pair_id
        ]
        if not pool:
            continue
        out.append(
            Candidate(
                source.amharic,
                rng.choice(pool).oromo,
                NegativeKind.LENGTH_MATCHED.value,
                source.pair_id,
            )
        )
    return out


def lexical_neighbour(examples: Sequence[Example], *, bucket_shingles: int = 2) -> list[Candidate]:
    """Give each Amharic side the target of the most similar *other* Amharic side.

    The hardest purely combinatorial control. Two verses that share most of
    their wording have translations that also share most of their wording, so a
    lexical model is being asked to tell near-synonymous sentences apart. A
    diagnostic that fails here is still useful; one that is *claimed* to detect
    semantic equivalence and fails here is being oversold.
    """
    signatures = [(e, shingles(e.amharic)) for e in examples]
    buckets: dict[str, list[int]] = {}
    for index, (_, signature) in enumerate(signatures):
        for key in sorted(signature)[:bucket_shingles] or [""]:
            buckets.setdefault(key, []).append(index)

    out: list[Candidate] = []
    for index, (source, signature) in enumerate(signatures):
        best_index = -1
        best_score = 0.0
        for key in sorted(signature)[:bucket_shingles] or [""]:
            for other in buckets.get(key, ()):
                if other == index:
                    continue
                score = jaccard(signature, signatures[other][1])
                if score > best_score:
                    best_score, best_index = score, other
        if best_index < 0:
            continue
        out.append(
            Candidate(
                source.amharic,
                signatures[best_index][0].oromo,
                NegativeKind.LEXICAL_NEIGHBOUR.value,
                source.pair_id,
            )
        )
    return out


def same_document(examples: Sequence[Example], *, seed: int) -> list[Candidate]:
    """Pair within one document, so topic and vocabulary are already shared.

    Only produces candidates for sources that have real document structure, so
    on a corpus of singleton groups it returns nothing, which is the honest
    outcome rather than a silently empty success.
    """
    rng = random.Random(seed)
    by_document: dict[str, list[Example]] = {}
    for example in examples:
        by_document.setdefault(example.doc_id, []).append(example)

    out: list[Candidate] = []
    for group in by_document.values():
        if len(group) < _MIN_GROUP_FOR_WITHIN_DOCUMENT:
            continue
        for source in group:
            others = [e for e in group if e.pair_id != source.pair_id]
            out.append(
                Candidate(
                    source.amharic,
                    rng.choice(others).oromo,
                    NegativeKind.SAME_DOCUMENT.value,
                    source.pair_id,
                )
            )
    return out


def truncated_target(examples: Sequence[Example]) -> list[Candidate]:
    """Drop the second half of the Oromo side, keeping the first half correct.

    Models the commonest real misalignment in the acquired Wikimedia data: one
    side covering more content than the other.
    """
    out: list[Candidate] = []
    for example in examples:
        tokens = example.oromo.split()
        if len(tokens) < _MIN_TOKENS_FOR_TRUNCATION:
            continue
        out.append(
            Candidate(
                example.amharic,
                " ".join(tokens[: len(tokens) // 2]),
                NegativeKind.TRUNCATED_TARGET.value,
                example.pair_id,
            )
        )
    return out


def numeral_corrupted(examples: Sequence[Example], *, seed: int) -> list[Candidate]:
    """Change one number on the Oromo side and leave everything else intact.

    A single-signal probe: only the numeral check should move. If the lexical
    score moves much too, it is reading something other than correspondence.
    """
    rng = random.Random(seed)
    out: list[Candidate] = []
    for example in examples:
        numbers = _ASCII_NUMBER.findall(example.oromo)
        if not numbers:
            continue
        target = rng.choice(numbers)
        replacement = str(int(target) + rng.randint(1, 9))
        out.append(
            Candidate(
                example.amharic,
                example.oromo.replace(target, replacement, 1),
                NegativeKind.NUMERAL_CORRUPTED.value,
                example.pair_id,
            )
        )
    return out


def negation_flipped(examples: Sequence[Example]) -> list[Candidate]:
    """Remove an Afaan Oromoo negator, or insert one where there was none.

    The pair becomes a near-opposite of itself while sharing almost every word,
    which is the case a lexical model is least equipped to notice. Treated as a
    control over the *negation* signal specifically, and as an upper bound on
    what the lexical score can be expected to catch.
    """
    out: list[Candidate] = []
    for example in examples:
        tokens = example.oromo.split()
        lowered = [t.casefold() for t in tokens]
        negators = [i for i, token in enumerate(lowered) if token in OROMO_NEGATION_TOKENS]
        if negators:
            kept = [t for i, t in enumerate(tokens) if i not in set(negators)]
            flipped = " ".join(kept)
        elif len(tokens) >= _MIN_TOKENS_TO_INSERT_NEGATOR:
            flipped = " ".join([tokens[0], "hin", *tokens[1:]])
        else:
            continue
        if flipped == example.oromo:
            continue
        out.append(
            Candidate(
                example.amharic,
                flipped,
                NegativeKind.NEGATION_FLIPPED.value,
                example.pair_id,
            )
        )
    return out


def amharic_negation_flipped(examples: Sequence[Example]) -> list[Candidate]:
    """The same corruption on the Amharic side, for symmetry of the control."""
    out: list[Candidate] = []
    for example in examples:
        tokens = example.amharic.split()
        negated = [
            i for i, token in enumerate(tokens) if token.startswith(AMHARIC_NEGATION_PREFIXES)
        ]
        if not negated:
            continue
        kept = [t for i, t in enumerate(tokens) if i not in set(negated)]
        if not kept:
            continue
        out.append(
            Candidate(
                " ".join(kept),
                example.oromo,
                NegativeKind.NEGATION_FLIPPED.value,
                example.pair_id,
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class Separation:
    """How well a score tells one negative kind from the real pairs.

    :param auc: the probability that a randomly chosen positive outscores a
        randomly chosen negative, computed exactly from the rank sum rather than
        sampled. ``0.5`` is chance; below ``0.5`` means the score is inverted.
    """

    kind: str
    positives: int
    negatives: int
    auc: float
    positive_median: float
    negative_median: float

    @property
    def median_gap(self) -> float:
        return self.positive_median - self.negative_median

    def describe(self) -> dict[str, object]:
        return {
            "negative_kind": self.kind,
            "positives": self.positives,
            "negatives": self.negatives,
            "auc": round(self.auc, 4),
            "positive_median_score": round(self.positive_median, 4),
            "negative_median_score": round(self.negative_median, 4),
            "median_gap": round(self.median_gap, 4),
        }


def area_under_curve(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Exact AUC from the Mann-Whitney rank sum, with ties counted as half.

    Computed rather than estimated, because the negative sets here are small
    enough that a sampled estimate would carry more noise than the effect.
    """
    if not positive or not negative:
        return float("nan")
    merged = sorted([(value, 1) for value in positive] + [(value, 0) for value in negative])
    rank_sum = 0.0
    index = 0
    while index < len(merged):
        end = index
        while end + 1 < len(merged) and merged[end + 1][0] == merged[index][0]:
            end += 1
        average_rank = (index + end) / 2 + 1
        for _, label in merged[index : end + 1]:
            if label == 1:
                rank_sum += average_rank
        index = end + 1
    n_pos, n_neg = len(positive), len(negative)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def separation(kind: str, positive: Sequence[float], negative: Sequence[float]) -> Separation:
    """Score one negative kind against the positives."""
    return Separation(
        kind=kind,
        positives=len(positive),
        negatives=len(negative),
        auc=area_under_curve(positive, negative),
        positive_median=statistics.median(positive) if positive else float("nan"),
        negative_median=statistics.median(negative) if negative else float("nan"),
    )


def all_generators(*, seed: int) -> dict[str, Callable[[Sequence[Example]], list[Candidate]]]:
    """Every control, keyed by name, with seeds already bound.

    Returned as data so a caller cannot forget one: the report iterates this
    mapping, so adding a control adds a row to the evidence automatically.
    """
    return {
        NegativeKind.SHUFFLED.value: lambda e: shuffled(e, seed=seed),
        NegativeKind.LENGTH_MATCHED.value: lambda e: length_matched(e, seed=seed + 1),
        NegativeKind.LEXICAL_NEIGHBOUR.value: lexical_neighbour,
        NegativeKind.SAME_DOCUMENT.value: lambda e: same_document(e, seed=seed + 2),
        NegativeKind.TRUNCATED_TARGET.value: truncated_target,
        NegativeKind.NUMERAL_CORRUPTED.value: lambda e: numeral_corrupted(e, seed=seed + 3),
        NegativeKind.NEGATION_FLIPPED.value: negation_flipped,
        "amharic_negation_removed": amharic_negation_flipped,
    }
