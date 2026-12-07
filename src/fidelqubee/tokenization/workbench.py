"""Assemble the authorized corpus and the five tokenizer candidates, once.

Three scripts need the same setup: the authorized manifest partitioned into a
fitting portion and a holdout, and every tokenizer Round 04 can compare. Doing
it here keeps the comparison, the visualization and the performance scripts from
each growing their own slightly different version of it, which is how two
numbers in one report come to be measured on different text.

**What counts as a candidate.** Five, from the brief:

1. NLLB-200's tokenizer, loaded with its language tokens actually present.
2. mBART-50's tokenizer.
3. A custom bilingual BPE vocabulary.
4. A custom bilingual Unigram vocabulary.
5. NLLB-200 extended with frequent whole words from the authorized corpus.

The custom ones exist only after :mod:`fidelqubee.tokenization.spm` has run, so
:func:`candidates` reports which of the five it could assemble rather than
failing when the artifacts are absent. A missing custom tokenizer is a state of
the working tree, not an error.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
from transformers import PreTrainedTokenizerBase

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.governance import training_manifest as manifests
from fidelqubee.governance.licensing import RightsDecision
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.governance.training_manifest import TrainingManifest
from fidelqubee.tokenization import pretrained
from fidelqubee.tokenization.evaluation import (
    Candidate,
    HuggingFaceCandidate,
    SpmCandidate,
)
from fidelqubee.tokenization.extension import extend_tokenizer

ARTIFACT_ROOT = Path("artifacts/round04")
TOKENIZER_ROOT = ARTIFACT_ROOT / "tokenizers"
CORPUS = Path("data/processed/corpus.jsonl")
BENCHMARKS = Path("data/benchmarks/flores200.jsonl")


@dataclass(frozen=True, slots=True)
class Workbench:
    """The authorized text, split, plus the language-tagged development sets."""

    whole: TrainingManifest
    fit: TrainingManifest
    development: TrainingManifest

    @property
    def development_by_language(self) -> dict[str, tuple[str, ...]]:
        return {
            pretrained.AMHARIC: self.development.amharic,
            pretrained.GAZ: self.development.oromo,
        }

    def describe(self) -> dict[str, object]:
        return {
            "authorized_pairs": self.whole.authorized_pairs,
            "authorized_sentences": self.whole.authorized_sentences,
            "authorized_content_hash": self.whole.content_hash,
            "fit_pairs": self.fit.authorized_pairs,
            "fit_content_hash": self.fit.content_hash,
            "development_pairs": self.development.authorized_pairs,
            "development_content_hash": self.development.content_hash,
            "development_fraction": manifests.TOKENIZER_DEVELOPMENT_FRACTION,
            "portions_are_disjoint": not (
                self.fit.authorized_pair_id_set & self.development.authorized_pair_id_set
            ),
            "portions_cover_the_whole": (
                self.fit.authorized_pair_id_set | self.development.authorized_pair_id_set
            )
            == self.whole.authorized_pair_id_set,
        }


def load(
    *,
    generated_at: str,
    corpus: Path = CORPUS,
    benchmarks: Path = BENCHMARKS,
    decisions: Sequence[RightsDecision] = (),
) -> Workbench:
    """Build the authorized manifest and partition it.

    :raises RuntimeError: if the two portions are not disjoint or do not cover
        the whole. The partition is the basis of every Phase F number, so it is
        checked here rather than trusted and asserted in a test only.
    """
    records = list(read_jsonl(corpus))
    reserved = manifests.load_reserved_sentences(benchmarks)
    whole = manifests.build(
        records,
        REGISTRY,
        reserved,
        generated_at=generated_at,
        corpus_path=str(corpus),
        decisions=decisions,
    )
    fit, development = manifests.partition(whole)
    bench = Workbench(whole=whole, fit=fit, development=development)
    summary = bench.describe()
    if not (summary["portions_are_disjoint"] and summary["portions_cover_the_whole"]):
        raise RuntimeError(f"authorized partition is unsound: {summary}")
    return bench


def custom_model_paths(root: Path = TOKENIZER_ROOT) -> dict[str, Path]:
    """Every custom SentencePiece model present, by configuration name."""
    if not root.exists():
        return {}
    return {path.stem: path for path in sorted(root.glob("*.model"))}


def candidates(
    bench: Workbench,
    *,
    languages: Sequence[str] = (pretrained.AMHARIC, pretrained.GAZ),
    root: Path = TOKENIZER_ROOT,
    include_extended: bool = True,
) -> dict[str, list[Candidate]]:
    """Assemble every available candidate, one entry per language.

    A Transformers tokenizer is conditioned per language, so each pretrained
    model yields one candidate per language rather than one shared object; a raw
    SentencePiece model has no language state, so one object serves both and is
    reused.
    """
    out: dict[str, list[Candidate]] = {language: [] for language in languages}

    nllb, nllb_diagnostic = pretrained.load_nllb()
    for language in languages:
        out[language].append(
            HuggingFaceCandidate(
                name="nllb-200 (pretrained)",
                tokenizer=nllb,
                language=language,
                artifact_bytes=(pretrained.NLLB_DIR / "sentencepiece.bpe.model").stat().st_size,
            )
        )

    mbart, _ = pretrained.load_mbart()
    for language in languages:
        out[language].append(
            HuggingFaceCandidate(
                name="mbart-50 (pretrained)",
                tokenizer=mbart,
                language=language,
                artifact_bytes=(pretrained.MBART_DIR / "sentencepiece.bpe.model").stat().st_size,
            )
        )

    for name, path in custom_model_paths(root).items():
        processor = spm.SentencePieceProcessor()
        processor.Load(str(path))
        candidate = SpmCandidate(
            name=f"custom {name}",
            processor=processor,
            artifact_bytes=path.stat().st_size,
        )
        for language in languages:
            out[language].append(candidate)

    if include_extended:
        extended = _extended_nllb(bench, nllb_diagnostic.length)
        for language in languages:
            out[language].append(
                HuggingFaceCandidate(
                    name="nllb-200 + 2k authorized words",
                    tokenizer=extended,
                    language=language,
                    artifact_bytes=(pretrained.NLLB_DIR / "sentencepiece.bpe.model").stat().st_size,
                )
            )

    return out


EXTENSION_WORDS = 2_000
"""How many whole words the vocabulary-extension candidate adds.

Chosen so the parameter cost is legible rather than negligible: 2,000 tokens at
NLLB's 1,024 dimensions is 2.05 million tied parameters, 8.2 MB in float32,
against the existing table's 262 million. Enough to measure a sequence-length
effect, small enough that the arithmetic is obviously affordable.
"""


def _extended_nllb(bench: Workbench, expected_length: int) -> PreTrainedTokenizerBase:
    """NLLB's tokenizer with the most frequent authorized words appended.

    A second, independently loaded tokenizer: extension mutates in place, and
    the unextended candidate has to keep measuring the unextended vocabulary.
    """
    tokenizer, diagnostic = pretrained.load_nllb()
    if diagnostic.length != expected_length:
        raise RuntimeError(
            f"second NLLB load reports len={diagnostic.length}, first reported {expected_length}"
        )
    words = frequent_authorized_words(bench, EXTENSION_WORDS)
    extend_tokenizer(tokenizer, words, name="nllb-200 extension candidate", as_special=False)
    return tokenizer


def frequent_authorized_words(bench: Workbench, count: int) -> tuple[str, ...]:
    """The commonest whole words in the authorized fitting portion.

    Read from the fitting portion only. Taking them from the development holdout
    would put holdout text into a candidate's vocabulary, which is the leak the
    partition exists to prevent, and it would show up as an implausibly good
    fertility rather than as an error.
    """
    counts: Counter[str] = Counter()
    for sentence in (*bench.fit.amharic, *bench.fit.oromo):
        counts.update(sentence.split())
    return tuple(word for word, _ in counts.most_common(count))
