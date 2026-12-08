"""Reference implementations of the segmentation algorithms, for teaching.

**What this module is for.** The production tokenizers are SentencePiece models
and the pretrained NLLB-200 vocabulary; nothing here is used to tokenize corpus
data. These implementations exist so that the claims made in
``docs/research/tokenization-foundations.md`` can be executed and checked rather
than believed, and so that a reader can watch a BPE merge table being built on
four Afaan Oromoo words and see why the first merge is ``a``+``a``.

**Why they are not the production path.** They are quadratic where
SentencePiece is not, they hold the whole corpus in memory, and the Unigram
implementation performs no EM pruning. Correct, small, readable, slow. Use
:mod:`fidelqubee.tokenization.spm` for anything real.

The two algorithms answer the same question from opposite directions. BPE starts
from characters and repeatedly *merges* the most frequent adjacent pair, so its
vocabulary is a history of decisions and segmentation is a replay of that
history. Unigram starts from a large candidate set and repeatedly *discards* the
pieces whose removal costs the least likelihood, so its vocabulary is a set of
pieces with probabilities and segmentation is a search for the most likely
split. The consequence for a morphologically rich language is in
:func:`viterbi_segment`'s docstring: BPE gives one segmentation, Unigram gives a
distribution over them, and only the second can be sampled during training.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

WORD_END = "</w>"
"""Marks a word's final character so a word-final piece differs from a medial one.

Needed because ``ti`` ending a word and ``ti`` inside one are different
morphological objects in Afaan Oromoo: word-final ``-ti`` is a case ending.
Without the marker BPE merges them into one piece and the distinction is gone
before the model ever sees it. SentencePiece achieves the same thing from the
other end, marking word *starts* with ``U+2581``.
"""


@dataclass(frozen=True, slots=True)
class Merge:
    """One BPE merge, with the evidence that selected it.

    :param rank: position in the merge table. Rank is the whole algorithm:
        segmentation applies merges in rank order, so an earlier merge can
        prevent a later one from ever matching.
    :param frequency: how many adjacent occurrences the pair had when it was
        chosen. Reported so a merge table can be read as a measurement of the
        training text rather than as an opaque list.
    """

    rank: int
    left: str
    right: str
    frequency: int

    @property
    def piece(self) -> str:
        return self.left + self.right

    def describe(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "left": self.left,
            "right": self.right,
            "piece": self.piece,
            "frequency": self.frequency,
        }


def word_counts(sentences: Iterable[str]) -> Counter[str]:
    """Whitespace-delimited word frequencies.

    Whitespace, not morphology. Both languages lack a validated morphological
    segmenter, so "word" throughout this project means "whitespace token"; see
    ``docs/methodology/tokenizer-evaluation.md`` for why that matters when
    reading a fertility number.
    """
    counts: Counter[str] = Counter()
    for sentence in sentences:
        counts.update(sentence.split())
    return counts


def _symbolize(word: str) -> tuple[str, ...]:
    return (*word, WORD_END)


def learn_bpe(
    sentences: Sequence[str],
    merges: int,
    *,
    min_frequency: int = 1,
) -> tuple[Merge, ...]:
    """Learn a BPE merge table by repeatedly merging the commonest adjacent pair.

    The algorithm, exactly (Sennrich, Haddow & Birch 2016):

    1. Represent every word as its characters plus :data:`WORD_END`.
    2. Count every adjacent symbol pair, weighted by word frequency.
    3. Merge the most frequent pair everywhere it occurs. Record it.
    4. Repeat until ``merges`` merges are made or no pair occurs
       ``min_frequency`` times.

    Ties are broken by the pair's own sort order so the table is deterministic;
    SentencePiece breaks them differently, which is one reason this table will
    not match a ``.model`` file piece for piece.

    :raises ValueError: if ``merges`` is negative, since a negative merge budget
        is a caller bug rather than an empty table.
    """
    if merges < 0:
        raise ValueError(f"merges must be non-negative, got {merges}")
    vocabulary = {_symbolize(word): count for word, count in word_counts(sentences).items()}
    table: list[Merge] = []

    for rank in range(merges):
        pairs: Counter[tuple[str, str]] = Counter()
        for symbols, count in vocabulary.items():
            for left, right in pairwise(symbols):
                pairs[(left, right)] += count
        if not pairs:
            break
        best, frequency = max(pairs.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
        if frequency < min_frequency:
            break
        table.append(Merge(rank=rank, left=best[0], right=best[1], frequency=frequency))
        vocabulary = {_apply_merge(symbols, best): count for symbols, count in vocabulary.items()}

    return tuple(table)


def _apply_merge(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    out: list[str] = []
    index = 0
    while index < len(symbols):
        if index + 1 < len(symbols) and symbols[index] == pair[0] and symbols[index + 1] == pair[1]:
            out.append(pair[0] + pair[1])
            index += 2
        else:
            out.append(symbols[index])
            index += 1
    return tuple(out)


def bpe_segment(word: str, table: Sequence[Merge]) -> tuple[str, ...]:
    """Segment one word by replaying the merge table in rank order.

    Replay order is why BPE segmentation is deterministic and why it can be
    locally wrong: once rank 3 has merged ``aa``, no later merge can split it,
    even where this particular word wanted the boundary between the two vowels.
    """
    if not word:
        return ()
    symbols = _symbolize(word)
    for merge in sorted(table, key=lambda m: m.rank):
        symbols = _apply_merge(symbols, (merge.left, merge.right))
    return symbols


def bpe_vocabulary(sentences: Sequence[str], table: Sequence[Merge]) -> tuple[str, ...]:
    """Every piece a merge table can produce over ``sentences``, sorted.

    The base characters plus the merged pieces that actually survive
    segmentation. A merge whose piece never appears in the output is in the
    table and not in the vocabulary, which is the gap between a configured
    ``vocab_size`` and an achieved one.
    """
    pieces: set[str] = set()
    for word in word_counts(sentences):
        pieces.update(bpe_segment(word, table))
    return tuple(sorted(pieces))


@dataclass(frozen=True, slots=True)
class UnigramPiece:
    """A candidate piece and its log probability under a unigram model."""

    piece: str
    log_probability: float

    def describe(self) -> dict[str, object]:
        return {"piece": self.piece, "log_probability": round(self.log_probability, 6)}


def unigram_seed_vocabulary(
    sentences: Sequence[str],
    *,
    max_piece_length: int = 6,
    min_frequency: int = 2,
) -> tuple[UnigramPiece, ...]:
    """Every substring up to ``max_piece_length``, scored by relative frequency.

    This is the seed set a Unigram trainer starts from before EM pruning, with
    probabilities from raw substring counts rather than from a fitted model.
    Every single character is kept regardless of ``min_frequency``: a character
    missing from the vocabulary makes some word unsegmentable, which is the one
    failure mode a subword model must not have.
    """
    counts: Counter[str] = Counter()
    for word, weight in word_counts(sentences).items():
        for start in range(len(word)):
            for end in range(start + 1, min(start + max_piece_length, len(word)) + 1):
                counts[word[start:end]] += weight

    characters = {char for word in word_counts(sentences) for char in word}
    kept = {
        piece: count
        for piece, count in counts.items()
        if count >= min_frequency or piece in characters
    }
    total = sum(kept.values())
    return tuple(
        sorted(
            (
                UnigramPiece(piece=piece, log_probability=math.log(count / total))
                for piece, count in kept.items()
            ),
            key=lambda p: (-p.log_probability, p.piece),
        )
    )


@dataclass(frozen=True, slots=True)
class Segmentation:
    """One segmentation of a word, and its total log probability."""

    pieces: tuple[str, ...]
    log_probability: float

    def describe(self) -> dict[str, object]:
        return {
            "pieces": list(self.pieces),
            "log_probability": round(self.log_probability, 6),
            "pieces_count": len(self.pieces),
        }


def viterbi_segment(word: str, vocabulary: Mapping[str, float]) -> Segmentation:
    """The most likely segmentation of ``word`` under a unigram model.

    Dynamic programming over character positions: ``best[i]`` is the best log
    probability of segmenting ``word[:i]``, and the answer is ``best[len(word)]``
    with the back-pointers followed. Linear in word length times vocabulary
    piece length, where the BPE replay above is linear in table size.

    **Why this matters for both project languages.** Because the result is a
    probability rather than a replay, a Unigram model can report the second-best
    segmentation and sample among them, which is what subword regularization
    (Kudo 2018) exploits. For an agglutinative language where one surface word
    carries several suffixes, that distribution is the only place a tokenizer
    expresses uncertainty about where the boundaries are. It is still not
    morphology: a high-probability split is a frequent split in the training
    text, and nothing in the model knows what a morpheme is.

    An unsegmentable word (a character missing from ``vocabulary``) yields an
    empty segmentation with ``-inf`` probability rather than raising, because
    that is exactly what a byte-fallback-free vocabulary does to unseen script.
    """
    length = len(word)
    best: list[float] = [-math.inf] * (length + 1)
    back: list[tuple[int, str] | None] = [None] * (length + 1)
    best[0] = 0.0

    for end in range(1, length + 1):
        for start in range(end):
            if best[start] == -math.inf:
                continue
            piece = word[start:end]
            score = vocabulary.get(piece)
            if score is None:
                continue
            candidate = best[start] + score
            if candidate > best[end]:
                best[end] = candidate
                back[end] = (start, piece)

    if best[length] == -math.inf:
        return Segmentation(pieces=(), log_probability=-math.inf)

    pieces: list[str] = []
    cursor = length
    while cursor > 0:
        step = back[cursor]
        if step is None:
            return Segmentation(pieces=(), log_probability=-math.inf)
        start, piece = step
        pieces.append(piece)
        cursor = start
    pieces.reverse()
    return Segmentation(pieces=tuple(pieces), log_probability=best[length])


def character_tokenize(sentence: str) -> tuple[str, ...]:
    """One token per Unicode scalar.

    The floor case for comparison. Vocabulary is tiny and nothing is ever
    unknown, and sequences are so long that a Transformer's quadratic attention
    becomes the binding cost: Amharic averages 28.9 characters per 5.1 words in
    this corpus, so character tokenization costs roughly six times NLLB's
    sequence length for the same sentence.
    """
    return tuple(sentence)


def word_tokenize(sentence: str) -> tuple[str, ...]:
    """One token per whitespace-delimited word.

    The ceiling case. Sequences are shortest and every unseen word is unknown,
    which for an agglutinative language means most of them: Afaan Oromoo inflects
    for case and number on the noun, so ``mana``, ``manaa``, ``manatti``,
    ``manichatti`` are four vocabulary entries for one lexeme.
    """
    return tuple(sentence.split())


def vocabulary_growth(sentences: Sequence[str]) -> dict[str, int]:
    """Distinct types at each granularity, for the Heaps'-law argument.

    The three numbers are what makes subword tokenization necessary rather than
    merely convenient: character types stay near the script's inventory however
    much text arrives, word types keep growing, and subword types are bounded by
    the configured vocabulary while still covering unseen words.
    """
    characters = {char for sentence in sentences for char in sentence if not char.isspace()}
    words = word_counts(sentences)
    return {
        "sentences": len(sentences),
        "character_types": len(characters),
        "word_types": len(words),
        "word_tokens": sum(words.values()),
        "hapax_word_types": sum(1 for count in words.values() if count == 1),
    }
