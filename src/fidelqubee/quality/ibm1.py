"""IBM Model 1 lexical translation probabilities, fitted on this corpus alone.

**Why a corpus-internal model rather than a multilingual encoder.** The obvious
choice would be a pretrained sentence encoder, and the obvious one of those is
LaBSE. LaBSE does not cover Afaan Oromoo: its published language list holds 109
languages including ``am`` and ``or`` (Odia), and no ``om``. The encoders that do
cover ``gaz_Latn`` are LASER3 and SONAR, and both need multi-gigabyte weights and
a ``fairseq`` stack this project cannot run yet. The measurements and the
decision are recorded in ``docs/research/semantic-alignment.md``.

So the signal used here is learned from the corpus itself: IBM Model 1, the
standard lexical translation model, trained by expectation maximization in both
directions. It needs no pretrained weights, no GPU and no network.

**What that buys and what it costs.** It buys a real, reproducible score that
reflects whether a pair's words correspond the way the rest of the corpus says
they should, and it detects a pair whose sides do not correspond at all. It
costs the thing that matters most: the model is fitted on the data it scores, so
it cannot detect a *systematic* misalignment shared by the whole corpus, and a
low score means "unlike the rest of this corpus" rather than "wrong". It is a
ranking signal. It is not verified semantic equivalence, and nothing in this
module should be reported as such.

**Fitted on the training split only.** Reserved evaluation data never
contributes a count. Held-out pairs are *scored* by the fitted model, which adds
nothing to it.

**Morphology limits this hard.** On the measured training split, 64% of Amharic
word types and 56% of Afaan Oromoo word types occur exactly once. A type seen
once has no estimable translation distribution, so rare types are folded into a
single symbol rather than given a meaningless one; see :data:`RARE`.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

NULL = "<null>"
"""The null source word Model 1 aligns unaligned target words to."""

RARE = "<rare>"
"""Stand-in for word types below ``min_count``.

Folding rather than dropping keeps sentence length and therefore the
length-normalized score comparable across pairs. Dropping rare words would make
a sentence full of rare words score like a short sentence, which is the opposite
of the truth.
"""

DEFAULT_ITERATIONS = 5
DEFAULT_MIN_COUNT = 2
_LOG_FLOOR = -32.0
"""Log-probability assigned where Model 1 has no mass at all.

A floor rather than negative infinity, so that one unseen word does not make an
otherwise coherent sentence pair indistinguishable from a complete mismatch.
"""


def tokenize(text: str) -> tuple[str, ...]:
    """Whitespace tokens.

    Deliberately not a morphological segmenter. Neither language has a validated
    one here, and the brief forbids aggressive segmentation without evidence, so
    "word" means "whitespace token" throughout and is labelled as such.
    """
    return tuple(text.split())


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """Word types kept for estimation, with everything else folded to :data:`RARE`."""

    index: Mapping[str, int]
    min_count: int
    folded_types: int
    kept_types: int

    @classmethod
    def build(cls, counts: Mapping[str, int], *, min_count: int) -> Vocabulary:
        kept = sorted(word for word, n in counts.items() if n >= min_count)
        index = {RARE: 0, NULL: 1}
        for word in kept:
            index[word] = len(index)
        return cls(
            index=index,
            min_count=min_count,
            folded_types=sum(1 for n in counts.values() if n < min_count),
            kept_types=len(kept),
        )

    def ids(self, words: Sequence[str]) -> tuple[int, ...]:
        rare = self.index[RARE]
        return tuple(self.index.get(word, rare) for word in words)

    @property
    def size(self) -> int:
        return len(self.index)

    def describe(self) -> dict[str, int]:
        return {
            "kept_types": self.kept_types,
            "folded_to_rare_types": self.folded_types,
            "min_count": self.min_count,
            "size_with_special_symbols": self.size,
        }


@dataclass(frozen=True, slots=True)
class Ibm1Model:
    """Lexical translation probabilities ``t(target | source)``.

    :param probs: packed ``source_id * target_vocab_size + target_id`` to
        probability. Packed into one integer key because a dict of dicts over
        millions of co-occurrences costs several times the memory for no gain.
    :param iterations: expectation-maximization passes actually run.
    :param pairs_trained: how many sentence pairs contributed counts.
    """

    source_vocab: Vocabulary
    target_vocab: Vocabulary
    probs: Mapping[int, float]
    iterations: int
    pairs_trained: int
    perplexity_per_iteration: tuple[float, ...]

    @property
    def _stride(self) -> int:
        return self.target_vocab.size

    def probability(self, source: str, target: str) -> float:
        """``t(target | source)`` for two surface words, zero when unseen."""
        rare_s = self.source_vocab.index[RARE]
        rare_t = self.target_vocab.index[RARE]
        s = self.source_vocab.index.get(source, rare_s)
        t = self.target_vocab.index.get(target, rare_t)
        return self.probs.get(s * self._stride + t, 0.0)

    def log_likelihood(self, source: Sequence[str], target: Sequence[str]) -> float:
        """Model 1 log likelihood of ``target`` given ``source``, length term dropped.

        The ``1/(len(source)+1)**len(target)`` normalizer is omitted because it
        is a pure function of the two lengths and would make this score a
        length statistic as much as a correspondence one. Length is measured
        separately, by its own signal.
        """
        source_ids = (self.source_vocab.index[NULL], *self.source_vocab.ids(list(source)))
        target_ids = self.target_vocab.ids(list(target))
        stride = self._stride
        total = 0.0
        for t in target_ids:
            mass = 0.0
            for s in source_ids:
                mass += self.probs.get(s * stride + t, 0.0)
            total += math.log(mass / len(source_ids)) if mass > 0.0 else _LOG_FLOOR
        return total

    def normalized_score(self, source: Sequence[str], target: Sequence[str]) -> float:
        """Mean log likelihood per target word, comparable across lengths.

        Returns :data:`_LOG_FLOOR` for an empty target, which is the worst
        possible score and the right answer for a pair with nothing to explain.
        """
        if not target:
            return _LOG_FLOOR
        return self.log_likelihood(source, target) / len(target)

    def describe(self) -> dict[str, object]:
        return {
            "iterations": self.iterations,
            "pairs_trained": self.pairs_trained,
            "source_vocabulary": self.source_vocab.describe(),
            "target_vocabulary": self.target_vocab.describe(),
            "nonzero_translation_entries": len(self.probs),
            "perplexity_per_iteration": [round(p, 4) for p in self.perplexity_per_iteration],
            "log_floor_for_unseen_target_word": _LOG_FLOOR,
        }

    @classmethod
    def train(
        cls,
        pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
        *,
        iterations: int = DEFAULT_ITERATIONS,
        min_count: int = DEFAULT_MIN_COUNT,
    ) -> Ibm1Model:
        """Fit ``t(target | source)`` by expectation maximization.

        Model 1's likelihood is concave, so EM converges to a global optimum and
        the per-iteration perplexity is recorded so that convergence is shown
        rather than assumed. A run whose perplexity stops falling has converged;
        one that is still falling at the last iteration has not, and the numbers
        say which.
        """
        if not pairs:
            raise ValueError("IBM Model 1 needs at least one sentence pair")
        source_counts: Counter[str] = Counter()
        target_counts: Counter[str] = Counter()
        for source, target in pairs:
            source_counts.update(source)
            target_counts.update(target)
        source_vocab = Vocabulary.build(source_counts, min_count=min_count)
        target_vocab = Vocabulary.build(target_counts, min_count=min_count)
        stride = target_vocab.size
        null_id = source_vocab.index[NULL]

        encoded = [
            ((null_id, *source_vocab.ids(list(source))), target_vocab.ids(list(target)))
            for source, target in pairs
        ]
        probs = _uniform_initialization(encoded, stride)

        perplexities: list[float] = []
        for _ in range(iterations):
            probs, perplexity = _expectation_maximization_step(encoded, probs, stride)
            perplexities.append(perplexity)

        return cls(
            source_vocab=source_vocab,
            target_vocab=target_vocab,
            probs=probs,
            iterations=iterations,
            pairs_trained=len(pairs),
            perplexity_per_iteration=tuple(perplexities),
        )


def _uniform_initialization(
    encoded: Sequence[tuple[tuple[int, ...], tuple[int, ...]]], stride: int
) -> dict[int, float]:
    """Spread each source word's mass evenly over the targets it co-occurs with.

    Restricting the table to observed co-occurrences, rather than the full
    cross-product of the two vocabularies, is what keeps this tractable: the
    full table would be tens of millions of entries, almost all of them zero
    for the whole run.
    """
    observed: dict[int, None] = {}
    for source_ids, target_ids in encoded:
        for s in source_ids:
            base = s * stride
            for t in target_ids:
                observed[base + t] = None
    per_source: defaultdict[int, float] = defaultdict(float)
    for key in observed:
        per_source[key // stride] += 1.0
    return {key: 1.0 / per_source[key // stride] for key in observed}


def _expectation_maximization_step(
    encoded: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    probs: Mapping[int, float],
    stride: int,
) -> tuple[dict[int, float], float]:
    """One EM pass. Returns the re-estimated table and the corpus perplexity."""
    counts: defaultdict[int, float] = defaultdict(float)
    source_mass: defaultdict[int, float] = defaultdict(float)
    log_likelihood = 0.0
    target_words = 0

    for source_ids, target_ids in encoded:
        target_words += len(target_ids)
        for t in target_ids:
            mass = 0.0
            for s in source_ids:
                mass += probs.get(s * stride + t, 0.0)
            if mass <= 0.0:
                log_likelihood += _LOG_FLOOR
                continue
            log_likelihood += math.log(mass / len(source_ids))
            for s in source_ids:
                key = s * stride + t
                share = probs.get(key, 0.0) / mass
                if share:
                    counts[key] += share
                    source_mass[s] += share

    updated = {
        key: value / source_mass[key // stride]
        for key, value in counts.items()
        if source_mass[key // stride] > 0.0
    }
    perplexity = math.exp(-log_likelihood / target_words) if target_words else float("inf")
    return updated, perplexity


@dataclass(frozen=True, slots=True)
class BidirectionalAligner:
    """Both translation directions, combined into one symmetric score.

    A single direction is not symmetric: ``t(om | am)`` rewards an Afaan Oromoo
    side whose words are individually common, whatever the Amharic side says.
    Averaging the two directions removes that asymmetry, and keeping both
    component scores makes a disagreement between them visible, which is itself
    a signal that one side carries content the other does not.
    """

    forward: Ibm1Model
    backward: Ibm1Model

    @classmethod
    def train(
        cls,
        pairs: Sequence[tuple[str, str]],
        *,
        iterations: int = DEFAULT_ITERATIONS,
        min_count: int = DEFAULT_MIN_COUNT,
    ) -> BidirectionalAligner:
        """Fit both directions from ``(amharic, oromo)`` text pairs."""
        tokenized = [(tokenize(am), tokenize(om)) for am, om in pairs]
        reversed_pairs = [(om, am) for am, om in tokenized]
        return cls(
            forward=Ibm1Model.train(tokenized, iterations=iterations, min_count=min_count),
            backward=Ibm1Model.train(reversed_pairs, iterations=iterations, min_count=min_count),
        )

    def score(self, amharic: str, oromo: str) -> AlignmentScore:
        """Score one pair in both directions."""
        am, om = tokenize(amharic), tokenize(oromo)
        return AlignmentScore(
            amharic_to_oromo=self.forward.normalized_score(am, om),
            oromo_to_amharic=self.backward.normalized_score(om, am),
        )

    def describe(self) -> dict[str, object]:
        return {
            "amharic_to_oromo": self.forward.describe(),
            "oromo_to_amharic": self.backward.describe(),
        }


@dataclass(frozen=True, slots=True)
class AlignmentScore:
    """One pair's lexical correspondence, per direction and combined."""

    amharic_to_oromo: float
    oromo_to_amharic: float

    @property
    def symmetric(self) -> float:
        return (self.amharic_to_oromo + self.oromo_to_amharic) / 2

    @property
    def disagreement(self) -> float:
        """How far the two directions differ. Large means one side has extra content."""
        return abs(self.amharic_to_oromo - self.oromo_to_amharic)

    def describe(self) -> dict[str, float]:
        return {
            "amharic_to_oromo": round(self.amharic_to_oromo, 4),
            "oromo_to_amharic": round(self.oromo_to_amharic, 4),
            "symmetric": round(self.symmetric, 4),
            "direction_disagreement": round(self.disagreement, 4),
        }
