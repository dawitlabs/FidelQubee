"""Measure how NLLB-200's and mBART-50's subword tokenizers handle our corpus.

**What this answers.** Whether the pretrained vocabularies can represent Amharic
and Afaan Oromoo at all, and at what cost in sequence length. Fragmentation
drives both training cost and the model's ability to learn morphology, and it is
measurable now, before any GPU is involved.

**What this does not answer.** Tokenizer coverage does **not** prove translation
feasibility. A tokenizer that reproduces text perfectly says nothing about
whether the model can translate it; NLLB scores BLEU 1.31 to 4.53 on this pair
(Mamo & Nigatu 2026) despite representing both languages in its vocabulary.
Coverage is a necessary condition, never a sufficient one.

**Measured on training data only.** Every sample passed to these functions comes
from the training split. Measuring fertility on test data would be a mild form
of the contamination the pipeline exists to prevent, and would make the numbers
unusable as a pre-training diagnostic.

Only the ``sentencepiece`` library is needed: both models ship a
``sentencepiece.bpe.model`` that can be read directly, so no model weights, no
``transformers`` and no GPU are required.
"""

from __future__ import annotations

import json
import statistics
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm


@dataclass(frozen=True, slots=True)
class TokenizerInfo:
    """Static facts about a loaded SentencePiece model."""

    name: str
    model_path: str
    vocabulary_size: int
    unknown_id: int
    bos_id: int
    eos_id: int
    pad_id: int

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "model_path": self.model_path,
            "sentencepiece_vocabulary_size": self.vocabulary_size,
            "unk_id": self.unknown_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "pad_id": self.pad_id,
        }


@dataclass(frozen=True, slots=True)
class FragmentationStats:
    """How a tokenizer splits one language's text.

    :param tokens_per_word: mean subword pieces per whitespace-delimited word.
        The standard "subword fertility" measure. Higher means the tokenizer
        shatters the language's words, which lengthens sequences and makes
        morphology harder to learn.
    :param unknown_rate: fraction of pieces that are the unknown token. A
        non-zero value means characters the vocabulary cannot represent at all.
    :param character_coverage: fraction of input characters the tokenizer can
        represent without falling back to unknown.
    :param single_piece_word_rate: fraction of words encoded as exactly one
        piece, which is the clearest signal of real vocabulary support.
    """

    language: str
    sentences: int
    words: int
    tokens: int
    tokens_per_word: float
    tokens_per_sentence_mean: float
    tokens_per_sentence_median: float
    tokens_per_sentence_p95: int
    tokens_per_sentence_max: int
    unknown_tokens: int
    unknown_rate: float
    character_coverage: float
    single_piece_word_rate: float
    exact_round_trip_rate: float
    normalized_round_trip_rate: float

    def describe(self) -> dict[str, object]:
        return {
            "language": self.language,
            "sentences": self.sentences,
            "words": self.words,
            "tokens": self.tokens,
            "tokens_per_word": self.tokens_per_word,
            "tokens_per_sentence": {
                "mean": self.tokens_per_sentence_mean,
                "median": self.tokens_per_sentence_median,
                "p95": self.tokens_per_sentence_p95,
                "max": self.tokens_per_sentence_max,
            },
            "unknown_tokens": self.unknown_tokens,
            "unknown_rate": self.unknown_rate,
            "character_coverage": self.character_coverage,
            "single_piece_word_rate": self.single_piece_word_rate,
            "exact_round_trip_rate": self.exact_round_trip_rate,
            "normalized_round_trip_rate": self.normalized_round_trip_rate,
        }


def load(name: str, model_path: Path) -> tuple[spm.SentencePieceProcessor, TokenizerInfo]:
    """Load a ``sentencepiece.bpe.model`` and report its static properties."""
    processor = spm.SentencePieceProcessor()
    processor.Load(str(model_path))
    info = TokenizerInfo(
        name=name,
        model_path=str(model_path),
        vocabulary_size=processor.GetPieceSize(),
        unknown_id=processor.unk_id(),
        bos_id=processor.bos_id(),
        eos_id=processor.eos_id(),
        pad_id=processor.pad_id(),
    )
    return processor, info


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def measure(
    processor: spm.SentencePieceProcessor,
    language: str,
    sentences: Sequence[str],
) -> FragmentationStats:
    """Measure fragmentation, coverage and round-trip fidelity on ``sentences``."""
    if not sentences:
        raise ValueError(f"{language}: no sentences to measure")

    unk = processor.unk_id()
    lengths: list[int] = []
    total_tokens = 0
    total_words = 0
    total_unknown = 0
    single_piece_words = 0
    covered_chars = 0
    total_chars = 0
    exact_round_trips = 0
    normalized_round_trips = 0

    for sentence in sentences:
        ids = processor.EncodeAsIds(sentence)
        lengths.append(len(ids))
        total_tokens += len(ids)
        total_unknown += sum(1 for i in ids if i == unk)

        words = sentence.split()
        total_words += len(words)
        for word in words:
            if len(processor.EncodeAsIds(word)) == 1:
                single_piece_words += 1

        total_chars += len(sentence)
        covered_chars += len(sentence) - _unrepresentable_characters(processor, sentence)

        decoded = processor.DecodeIds(ids)
        if decoded == sentence:
            exact_round_trips += 1
        if _normalize_whitespace(decoded) == _normalize_whitespace(sentence):
            normalized_round_trips += 1

    ordered = sorted(lengths)
    count = len(ordered)
    return FragmentationStats(
        language=language,
        sentences=count,
        words=total_words,
        tokens=total_tokens,
        tokens_per_word=round(total_tokens / total_words, 4) if total_words else 0.0,
        tokens_per_sentence_mean=round(statistics.fmean(ordered), 2),
        tokens_per_sentence_median=round(statistics.median(ordered), 2),
        tokens_per_sentence_p95=ordered[int(0.95 * (count - 1))],
        tokens_per_sentence_max=ordered[-1],
        unknown_tokens=total_unknown,
        unknown_rate=round(total_unknown / total_tokens, 6) if total_tokens else 0.0,
        character_coverage=round(covered_chars / total_chars, 6) if total_chars else 0.0,
        single_piece_word_rate=round(single_piece_words / total_words, 4) if total_words else 0.0,
        exact_round_trip_rate=round(exact_round_trips / count, 4),
        normalized_round_trip_rate=round(normalized_round_trips / count, 4),
    )


def _unrepresentable_characters(processor: spm.SentencePieceProcessor, text: str) -> int:
    """Count characters that encode to the unknown token on their own."""
    unk = processor.unk_id()
    missing = 0
    for char in set(text):
        if char.isspace():
            continue
        ids = processor.EncodeAsIds(char)
        if not ids or all(i == unk for i in ids):
            missing += text.count(char)
    return missing


@dataclass(frozen=True, slots=True)
class LanguageTokenFinding:
    """Whether a model's tokenizer declares codes for our two languages."""

    model: str
    declared_codes: int
    amharic_codes: tuple[str, ...]
    oromo_codes: tuple[str, ...]
    source_file: str

    @property
    def supports_both(self) -> bool:
        return bool(self.amharic_codes) and bool(self.oromo_codes)

    def describe(self) -> dict[str, object]:
        return {
            "model": self.model,
            "declared_language_codes": self.declared_codes,
            "amharic_codes": list(self.amharic_codes),
            "oromo_codes": list(self.oromo_codes),
            "supports_both_natively": self.supports_both,
            "source_file": self.source_file,
        }


_AMHARIC_HINTS = ("amh", "am_", "am-")
_OROMO_HINTS = ("gaz", "orm", "om_", "om-")


def language_tokens(model: str, config_paths: Mapping[str, Path]) -> LanguageTokenFinding:
    """Read declared language codes from a tokenizer's JSON configuration.

    Looks in every supplied file, because NLLB lists its codes in
    ``special_tokens_map.json`` under ``additional_special_tokens`` while mBART
    lists them in ``tokenizer_config.json``. Reading rather than assuming is the
    point: Round 01 could not settle whether mBART-50 covers either language.
    """
    codes: set[str] = set()
    used: list[str] = []
    for label, path in config_paths.items():
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        found = _collect_codes(payload)
        if found:
            codes |= found
            used.append(label)

    return LanguageTokenFinding(
        model=model,
        declared_codes=len(codes),
        amharic_codes=tuple(sorted(c for c in codes if c.lower().startswith(_AMHARIC_HINTS))),
        oromo_codes=tuple(sorted(c for c in codes if c.lower().startswith(_OROMO_HINTS))),
        source_file=", ".join(used) or "none found",
    )


def _collect_codes(payload: object) -> set[str]:
    """Pull language-code-looking strings out of a tokenizer config."""
    found: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"additional_special_tokens", "language_codes", "lang_code_to_id"}:
                found |= _as_code_strings(value)
            else:
                found |= _collect_codes(value)
    elif isinstance(payload, list):
        for item in payload:
            found |= _collect_codes(item)
    return found


def _as_code_strings(value: object) -> set[str]:
    if isinstance(value, dict):
        return {str(k) for k in value}
    if isinstance(value, list):
        out: set[str] = set()
        for item in value:
            if isinstance(item, str):
                out.add(item)
            elif isinstance(item, dict) and isinstance(item.get("content"), str):
                out.add(item["content"])
        return out
    return set()


def script_character_inventory(sentences: Sequence[str]) -> dict[str, int]:
    """Unicode general categories present, for diagnosing coverage gaps."""
    counts: dict[str, int] = {}
    for sentence in sentences:
        for char in sentence:
            name = unicodedata.category(char)
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
