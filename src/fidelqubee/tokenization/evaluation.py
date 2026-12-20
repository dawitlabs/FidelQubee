"""Compare tokenizers on identical text under one explicit accounting policy.

**The accounting policy, stated once so every number in Round 04 means the same
thing.** Fertility figures are quoted everywhere in the literature and almost
never with their denominator, so the three choices that move the number are
fixed here:

*Word*
    A whitespace-delimited substring, ``str.split()``. Not a morpheme. Neither
    project language has a validated morphological segmenter, so a "word" here
    is an orthographic unit and a fertility of 2.19 means 2.19 pieces per
    whitespace token, nothing more.

*Token*
    A content piece. Special tokens are excluded: the language token, ``</s>``
    and any padding are structural overhead that does not depend on the text, and
    counting them inflates short sentences more than long ones. The overhead is
    reported separately by :attr:`Comparison.special_tokens_per_sequence`, so a
    reader who wants the model's true sequence length can add it back.

*Character*
    A Unicode scalar value, including spaces. ``len(str)``. Not a byte: Fidel is
    three UTF-8 bytes per character and Qubee is one, so a bytes-per-token
    figure would make Amharic look three times worse for an encoding reason.

**Why a lower fertility is not a better tokenizer.** It is a shorter sequence,
which is cheaper to train and cheaper to attend over. Whether the pieces are
units the model can learn translation from is a different question that no
measurement in this module touches, and Round 02's starting point is the warning:
NLLB-200 represents both languages in its vocabulary and still scores BLEU 1.31
to 4.53 on this pair (Mamo & Nigatu 2026). Every comparison here is a cost
measurement.

**Development data only.** The comparison runs on the authorized development
set, which is disjoint from the tokenizer training stream. Choosing a
configuration on the test split would be selecting on the one measurement the
project has left, and :mod:`fidelqubee.governance.training_manifest` refuses the
test split outright.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import sentencepiece as spm

if TYPE_CHECKING:
    # Annotation only, on HuggingFaceCandidate.tokenizer. Importing it at module
    # scope pulls transformers, and with it the whole training stack, into every
    # module that touches tokenizer evaluation -- including six test modules that
    # never use it. `from __future__ import annotations` keeps the annotation a
    # string at runtime.
    from transformers import PreTrainedTokenizerBase

LONG_WORD_CHARACTERS = 12
"""Where a word counts as long, for the fragmentation measurement.

Chosen from the corpus rather than convention: the median Afaan Oromoo word is
6 characters and the 95th percentile is 12, so this threshold selects the
agglutinated tail that vocabulary size is supposed to help with.
"""


class Candidate(Protocol):
    """Anything Round 04 compares. Five implementations, one interface."""

    name: str

    @property
    def vocabulary_size(self) -> int:
        """Declared as a read-only property, not a variable.

        Every implementation computes it from the underlying tokenizer, so a
        settable attribute in the protocol would reject all of them.
        """
        ...

    def pieces(self, text: str) -> Sequence[str]: ...

    def ids(self, text: str) -> Sequence[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    @property
    def unknown_id(self) -> int: ...

    @property
    def special_tokens_per_sequence(self) -> int: ...

    @property
    def artifact_bytes(self) -> int: ...


@dataclass(slots=True)
class SpmCandidate:
    """A raw SentencePiece model: the custom vocabularies, and the pretrained
    ``.bpe.model`` files read without the Transformers wrapper.

    Adds no special tokens, so ``special_tokens_per_sequence`` is zero and the
    content-token counts are directly comparable with the Transformers-wrapped
    candidates after their overhead is subtracted.
    """

    name: str
    processor: spm.SentencePieceProcessor
    artifact_bytes: int = 0

    @property
    def vocabulary_size(self) -> int:
        return int(self.processor.GetPieceSize())

    def pieces(self, text: str) -> Sequence[str]:
        return list(self.processor.EncodeAsPieces(text))

    def ids(self, text: str) -> Sequence[int]:
        return list(self.processor.EncodeAsIds(text))

    def decode(self, ids: Sequence[int]) -> str:
        return str(self.processor.DecodeIds(list(ids)))

    @property
    def unknown_id(self) -> int:
        return int(self.processor.unk_id())

    @property
    def special_tokens_per_sequence(self) -> int:
        return 0


@dataclass(slots=True)
class HuggingFaceCandidate:
    """A Transformers tokenizer conditioned on one explicit language.

    The language is a constructor argument and not a default, because both
    pretrained tokenizers fall back to English silently; see
    :func:`fidelqubee.tokenization.pretrained.conditioned`.

    Content pieces are taken with ``add_special_tokens=False`` and the overhead
    is measured once by encoding the empty string, so the two are never mixed.
    """

    name: str
    tokenizer: PreTrainedTokenizerBase
    language: str
    artifact_bytes: int = 0

    @property
    def vocabulary_size(self) -> int:
        return len(self.tokenizer)

    def pieces(self, text: str) -> Sequence[str]:
        return list(self.tokenizer.tokenize(text))

    def ids(self, text: str) -> Sequence[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))

    @property
    def unknown_id(self) -> int:
        return int(self.tokenizer.unk_token_id)

    @property
    def special_tokens_per_sequence(self) -> int:
        return len(self.tokenizer("")["input_ids"])


@dataclass(frozen=True, slots=True)
class Comparison:
    """One candidate measured on one language's development text."""

    candidate: str
    language: str
    sentences: int
    words: int
    characters: int
    content_tokens: int
    special_tokens_per_sequence: int
    tokens_per_word: float
    tokens_per_character: float
    unknown_tokens: int
    unknown_rate: float
    sentences_with_an_unknown: int
    length_p50: int
    length_p90: int
    length_p95: int
    length_p99: int
    length_max: int
    single_piece_word_rate: float
    long_words: int
    long_word_tokens_per_word: float
    vocabulary_size: int
    pieces_reached: int
    vocabulary_utilization: float
    exact_round_trip_rate: float
    character_preserving_round_trip_rate: float
    artifact_bytes: int

    def describe(self) -> dict[str, object]:
        return {
            "candidate": self.candidate,
            "language": self.language,
            "sentences": self.sentences,
            "words": self.words,
            "characters": self.characters,
            "content_tokens": self.content_tokens,
            "special_tokens_per_sequence": self.special_tokens_per_sequence,
            "tokens_per_word": self.tokens_per_word,
            "tokens_per_character": self.tokens_per_character,
            "unknown_tokens": self.unknown_tokens,
            "unknown_rate": self.unknown_rate,
            "sentences_with_an_unknown": self.sentences_with_an_unknown,
            "content_sequence_length": {
                "p50": self.length_p50,
                "p90": self.length_p90,
                "p95": self.length_p95,
                "p99": self.length_p99,
                "max": self.length_max,
            },
            "single_piece_word_rate": self.single_piece_word_rate,
            "long_words": {
                "threshold_characters": LONG_WORD_CHARACTERS,
                "count": self.long_words,
                "tokens_per_word": self.long_word_tokens_per_word,
            },
            "vocabulary_size": self.vocabulary_size,
            "pieces_reached": self.pieces_reached,
            "vocabulary_utilization": self.vocabulary_utilization,
            "exact_round_trip_rate": self.exact_round_trip_rate,
            "character_preserving_round_trip_rate": self.character_preserving_round_trip_rate,
            "artifact_bytes": self.artifact_bytes,
        }


def _percentile(ordered: Sequence[int], fraction: float) -> int:
    if not ordered:
        return 0
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def _characters_only(text: str) -> list[str]:
    return [c for c in text if not c.isspace()]


def compare(
    candidate: Candidate,
    language: str,
    sentences: Sequence[str],
) -> Comparison:
    """Measure one candidate on one language's sentences.

    :raises ValueError: on an empty sentence list, because every rate below
        would be a division by zero reported as 0.0 and read as a result.
    """
    if not sentences:
        raise ValueError(f"{candidate.name}/{language}: no sentences to measure")

    unknown_id = candidate.unknown_id
    lengths: list[int] = []
    reached: set[int] = set()
    total_tokens = 0
    total_unknown = 0
    sentences_with_unknown = 0
    total_words = 0
    single_piece_words = 0
    long_words = 0
    long_word_tokens = 0
    exact_round_trips = 0
    character_round_trips = 0

    for sentence in sentences:
        ids = candidate.ids(sentence)
        lengths.append(len(ids))
        total_tokens += len(ids)
        reached.update(ids)
        unknowns = sum(1 for i in ids if i == unknown_id)
        total_unknown += unknowns
        if unknowns:
            sentences_with_unknown += 1

        for word in sentence.split():
            total_words += 1
            word_ids = candidate.ids(word)
            if len(word_ids) == 1:
                single_piece_words += 1
            if len(word) >= LONG_WORD_CHARACTERS:
                long_words += 1
                long_word_tokens += len(word_ids)

        decoded = candidate.decode(ids)
        if decoded == sentence:
            exact_round_trips += 1
        if _characters_only(decoded) == _characters_only(sentence):
            character_round_trips += 1

    ordered = sorted(lengths)
    count = len(sentences)
    characters = sum(len(s) for s in sentences)
    return Comparison(
        candidate=candidate.name,
        language=language,
        sentences=count,
        words=total_words,
        characters=characters,
        content_tokens=total_tokens,
        special_tokens_per_sequence=candidate.special_tokens_per_sequence,
        tokens_per_word=round(total_tokens / total_words, 4) if total_words else 0.0,
        tokens_per_character=round(total_tokens / characters, 4) if characters else 0.0,
        unknown_tokens=total_unknown,
        unknown_rate=round(total_unknown / total_tokens, 8) if total_tokens else 0.0,
        sentences_with_an_unknown=sentences_with_unknown,
        length_p50=_percentile(ordered, 0.50),
        length_p90=_percentile(ordered, 0.90),
        length_p95=_percentile(ordered, 0.95),
        length_p99=_percentile(ordered, 0.99),
        length_max=ordered[-1],
        single_piece_word_rate=round(single_piece_words / total_words, 4) if total_words else 0.0,
        long_words=long_words,
        long_word_tokens_per_word=round(long_word_tokens / long_words, 4) if long_words else 0.0,
        vocabulary_size=candidate.vocabulary_size,
        pieces_reached=len(reached),
        vocabulary_utilization=round(len(reached) / candidate.vocabulary_size, 6)
        if candidate.vocabulary_size
        else 0.0,
        exact_round_trip_rate=round(exact_round_trips / count, 4),
        character_preserving_round_trip_rate=round(character_round_trips / count, 4),
        artifact_bytes=candidate.artifact_bytes,
    )


@dataclass(frozen=True, slots=True)
class Throughput:
    """Repeated timing of one operation, with its spread.

    Reported as a mean and a half-width rather than as a single number because
    on a four-core laptop under other load a single timing is not a measurement.
    The half-width is the sample standard deviation, not a confidence interval:
    with the repeat counts used here a normal-theory interval would claim more
    precision than five repeats can support.
    """

    candidate: str
    operation: str
    repeats: int
    sentences_per_repeat: int
    mean_seconds: float
    stdev_seconds: float
    sentences_per_second: float
    slowest_seconds: float
    fastest_seconds: float

    def describe(self) -> dict[str, object]:
        return {
            "candidate": self.candidate,
            "operation": self.operation,
            "repeats": self.repeats,
            "sentences_per_repeat": self.sentences_per_repeat,
            "mean_seconds": round(self.mean_seconds, 6),
            "stdev_seconds": round(self.stdev_seconds, 6),
            "sentences_per_second": round(self.sentences_per_second, 1),
            "fastest_seconds": round(self.fastest_seconds, 6),
            "slowest_seconds": round(self.slowest_seconds, 6),
        }


def time_operation(
    candidate_name: str,
    operation: str,
    run: Callable[[], object],
    sentences: int,
    repeats: int = 5,
) -> Throughput:
    """Run ``run`` ``repeats`` times and report the spread.

    One untimed warm-up call runs first. Without it the first repeat pays for
    lazy vocabulary construction inside the tokenizer and the spread measures
    initialization rather than throughput, which is the thing Phase L is
    separately about.
    """
    run()
    timings: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        run()
        timings.append(time.perf_counter() - started)
    mean = statistics.fmean(timings)
    return Throughput(
        candidate=candidate_name,
        operation=operation,
        repeats=repeats,
        sentences_per_repeat=sentences,
        mean_seconds=mean,
        stdev_seconds=statistics.stdev(timings) if len(timings) > 1 else 0.0,
        sentences_per_second=sentences / mean if mean else 0.0,
        slowest_seconds=max(timings),
        fastest_seconds=min(timings),
    )


def embedding_cost(vocabulary_size: int, model_dimension: int = 1024) -> dict[str, object]:
    """What a vocabulary size costs in embedding parameters.

    :param model_dimension: 1024 for both NLLB-200-distilled-600M and
        mBART-large-50, read from their published configurations.

    The trade-off this quantifies is the central one in Phase F. A tied
    embedding table costs ``vocabulary_size x model_dimension`` parameters and is
    paid for whether or not the text reaches it, while a smaller vocabulary buys
    that back and pays in sequence length, which costs attention quadratically
    and feed-forward linearly. Neither cost is a translation quality claim.
    """
    parameters = vocabulary_size * model_dimension
    return {
        "vocabulary_size": vocabulary_size,
        "model_dimension": model_dimension,
        "embedding_parameters": parameters,
        "embedding_parameters_millions": round(parameters / 1e6, 2),
        "float32_megabytes": round(parameters * 4 / 1e6, 2),
        "tied_output_projection": (
            "Shared with the input embedding in both checkpoints, so the table is "
            "counted once rather than twice."
        ),
    }


def aggregate(comparisons: Sequence[Comparison]) -> Mapping[str, object]:
    """Per-candidate totals across both languages.

    Fertility is recomputed from the summed numerators and denominators rather
    than averaged across the two per-language figures: averaging two ratios with
    different denominators weights the language with fewer words equally, and
    Afaan Oromoo carries 29% more words than Amharic over the same pairs.
    """
    by_candidate: dict[str, list[Comparison]] = {}
    for comparison in comparisons:
        by_candidate.setdefault(comparison.candidate, []).append(comparison)

    out: dict[str, object] = {}
    for name, rows in by_candidate.items():
        words = sum(r.words for r in rows)
        characters = sum(r.characters for r in rows)
        tokens = sum(r.content_tokens for r in rows)
        unknown = sum(r.unknown_tokens for r in rows)
        out[name] = {
            "languages": sorted(r.language for r in rows),
            "words": words,
            "characters": characters,
            "content_tokens": tokens,
            "tokens_per_word": round(tokens / words, 4) if words else 0.0,
            "tokens_per_character": round(tokens / characters, 4) if characters else 0.0,
            "unknown_tokens": unknown,
            "unknown_rate": round(unknown / tokens, 8) if tokens else 0.0,
            "vocabulary_size": rows[0].vocabulary_size,
            "worst_exact_round_trip_rate": min(r.exact_round_trip_rate for r in rows),
            "worst_character_preserving_round_trip_rate": min(
                r.character_preserving_round_trip_rate for r in rows
            ),
            "aggregation_note": (
                "Fertility recomputed from summed words and tokens, not averaged "
                "over the per-language ratios."
            ),
        }
    return out
