"""Train custom SentencePiece vocabularies on authorized data only.

**The gate comes first.** :func:`train` will not read a file. It takes a
:class:`fidelqubee.governance.training_manifest.TrainingManifest` and the
sentences it was handed, checks every one of them against the manifest, and
raises before SentencePiece is called. A tokenizer is a fitted artifact: once
text is in a vocabulary it cannot be taken out, so the check has to happen
before training and not after.

**What this module measured about SentencePiece itself**, on version 0.2.3, by
running it rather than reading about it:

* There is no ``random_seed`` field in ``TrainerSpec``. The seed is process
  global, set through ``spm.SetRandomGeneratorSeed``, so a seed is a property of
  the process and not of a training call. :func:`train` sets it immediately
  before each call and records the value.
* ``hard_vocab_limit`` is the difference between a configuration that fails and
  one that quietly shrinks. With it on (the default), Unigram raises
  ``Vocabulary size too high (8000). Please set it to a value <= 6853`` on this
  project's authorized corpus. With it off, the same configuration returns 6,853
  pieces and calls itself an 8,000-piece vocabulary nowhere. Both are run, and
  the achieved size is always reported next to the requested one.
* BPE does not fail where Unigram does. It will fill 16,000 slots from 1,638
  sentences, because a merge table can always be extended with rarer merges.
  A configuration that trains is not a configuration that learned anything, so
  :class:`VocabularyUse` reports how much of each vocabulary the text reaches.

**Peak memory is a lower bound.** ``ru_maxrss`` is the high-water mark of the
whole process and never decreases, so the delta across one training call
attributes to that call only what exceeded every previous call's peak. It is
reported as a lower bound and labelled as one.

**A ``.model`` checksum is not a reproducibility key.** SentencePiece serializes
its ``TrainerSpec`` into the ``.model`` file, and that spec includes
``model_prefix``: the output path. Two runs that produce byte-identical
vocabularies therefore produce different ``.model`` checksums whenever they were
written to different directories, and the only differing byte is inside the
embedded path. The first version of :func:`thread_reproducibility` trained each
run into its own scratch directory and concluded that SentencePiece was
nondeterministic; the actual difference was one character of a temporary path.
:attr:`TrainingOutcome.vocabulary_hash` is the path-independent key, taken over
the piece list and its scores, and every reproducibility claim in Round 04 uses
it rather than the file checksum.
"""

from __future__ import annotations

import hashlib
import json
import resource
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import sentencepiece as spm

from fidelqubee.governance.training_manifest import TrainingManifest, assert_authorized

SENTENCEPIECE_VERSION = spm.__version__
"""Recorded in every artifact. A vocabulary is a function of the trainer that
built it, and this is the one field that cannot be recovered from the output."""


class Scope(StrEnum):
    """Which language's text a vocabulary is fitted on."""

    JOINT = "joint"
    """Both sides in one vocabulary. The configuration a bidirectional model
    needs: one embedding table serves both directions."""

    AMHARIC = "amharic_only"
    """Diagnostic. Isolates how much of a joint vocabulary each language gets."""

    OROMO = "oromo_only"
    """Diagnostic, as above."""


class Sampling(StrEnum):
    """How the two languages are mixed into the training stream."""

    NATURAL = "natural"
    """Every authorized sentence once. The corpus is pair-parallel, so this is
    already balanced one-for-one in sentences; it is not balanced in words,
    because Afaan Oromoo runs longer."""

    BALANCED_WORDS = "balanced_words"
    """Each side downsampled to the word count of the shorter side, so neither
    language contributes more subword evidence than the other. Measured because
    Round 02 found Afaan Oromoo carries 206,429 words against Amharic's 160,356
    over the same pairs, a 29% imbalance that a joint vocabulary would otherwise
    resolve in Afaan Oromoo's favour."""


@dataclass(frozen=True, slots=True)
class SpmConfig:
    """One SentencePiece configuration, hashed so a run can be identified.

    :param hard_vocab_limit: ``True`` makes an unreachable ``vocab_size`` an
        error; ``False`` makes it a smaller vocabulary. Both are experimental
        arms here, never a fallback applied silently.
    :param max_sentence_length: SentencePiece's own default is 4192 bytes.
        Recorded explicitly because an Amharic sentence is roughly three bytes
        per character, so the byte limit bites earlier for Fidel than for Qubee.
    """

    name: str
    model_type: str
    vocab_size: int
    scope: Scope = Scope.JOINT
    sampling: Sampling = Sampling.NATURAL
    character_coverage: float = 0.9995
    byte_fallback: bool = True
    hard_vocab_limit: bool = True
    num_threads: int = 1
    seed: int = 20261207
    max_sentence_length: int = 4192
    normalization_rule_name: str = "identity"
    split_digits: bool = True
    remove_extra_whitespaces: bool = False

    def trainer_options(self) -> dict[str, object]:
        """Exactly what is handed to SentencePiece, and nothing implicit.

        ``normalization_rule_name="identity"`` is the most consequential entry.
        SentencePiece's default is ``nmt_nfkc``, which applies NFKC and strips
        control characters inside the trainer, on top of the normalization the
        corpus pipeline already applied. Two normalizers in sequence would make
        the Phase G profile comparison measure their composition rather than the
        profiles, so the tokenizer's own normalizer is switched off and the
        corpus pipeline stays the single place text is changed.
        """
        return {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "character_coverage": self.character_coverage,
            "byte_fallback": self.byte_fallback,
            "hard_vocab_limit": self.hard_vocab_limit,
            "num_threads": self.num_threads,
            "max_sentence_length": self.max_sentence_length,
            "normalization_rule_name": self.normalization_rule_name,
            "split_digits": self.split_digits,
            "remove_extra_whitespaces": self.remove_extra_whitespaces,
            "unk_id": 0,
            "bos_id": 1,
            "eos_id": 2,
            "pad_id": 3,
        }

    @property
    def config_hash(self) -> str:
        payload = {
            "scope": self.scope.value,
            "sampling": self.sampling.value,
            "seed": self.seed,
            "sentencepiece_version": SENTENCEPIECE_VERSION,
            **self.trainer_options(),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "scope": self.scope.value,
            "sampling": self.sampling.value,
            "seed": self.seed,
            "config_hash": self.config_hash,
            "sentencepiece_version": SENTENCEPIECE_VERSION,
            "trainer_options": self.trainer_options(),
        }


class Status(StrEnum):
    TRAINED = "trained"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True, slots=True)
class VocabularyUse:
    """How much of a trained vocabulary the training text actually reaches.

    The number that separates a vocabulary from a vocabulary size. A 16,000-piece
    model fitted on 1,638 sentences trains without complaint and leaves most of
    its pieces unreachable or reachable exactly once, which is a vocabulary
    describing a sample rather than a language.
    """

    requested_size: int
    achieved_size: int
    pieces_reached: int
    pieces_reached_more_than_once: int
    reach: float
    word_types_in_training_text: int

    def describe(self) -> dict[str, object]:
        return {
            "requested_vocabulary_size": self.requested_size,
            "achieved_vocabulary_size": self.achieved_size,
            "pieces_reached_by_training_text": self.pieces_reached,
            "pieces_reached_more_than_once": self.pieces_reached_more_than_once,
            "vocabulary_reach": self.reach,
            "word_types_in_training_text": self.word_types_in_training_text,
            "vocabulary_exceeds_word_types": self.achieved_size > self.word_types_in_training_text,
        }


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    """What one configuration did, whether or not it produced a model.

    An infeasible configuration is an outcome and not an absence: it carries
    SentencePiece's own error text, which is the measurement.
    """

    config: SpmConfig
    status: Status
    training_sentences: int
    training_characters: int
    data_hash: str
    manifest_content_hash: str
    duration_seconds: float
    peak_rss_increase_bytes: int
    model_path: str = ""
    model_sha256: str = ""
    vocab_sha256: str = ""
    vocabulary_hash: str = ""
    model_bytes: int = 0
    use: VocabularyUse | None = None
    error: str = ""
    notes: tuple[str, ...] = field(default=())

    def describe(self) -> dict[str, object]:
        return {
            "config": self.config.describe(),
            "status": self.status.value,
            "training_sentences": self.training_sentences,
            "training_characters": self.training_characters,
            "training_data_hash": self.data_hash,
            "authorized_manifest_content_hash": self.manifest_content_hash,
            "duration_seconds": round(self.duration_seconds, 3),
            "peak_rss_increase_bytes": self.peak_rss_increase_bytes,
            "peak_rss_is_a_lower_bound": True,
            "model_path": self.model_path,
            "model_sha256": self.model_sha256,
            "model_sha256_is_path_dependent": True,
            "vocab_sha256": self.vocab_sha256,
            "vocabulary_hash": self.vocabulary_hash,
            "model_bytes": self.model_bytes,
            "vocabulary_use": self.use.describe() if self.use else None,
            "error": self.error,
            "notes": list(self.notes),
        }


def data_hash(sentences: Sequence[str]) -> str:
    """SHA-256 over the exact training stream, in the order it is written.

    Order matters to SentencePiece's sampling, so the hash commits to the order
    rather than to the set. Two runs with the same hash saw the same bytes.
    """
    digest = hashlib.sha256()
    for sentence in sentences:
        digest.update(sentence.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def vocabulary_hash(processor: spm.SentencePieceProcessor) -> str:
    """SHA-256 over every piece and its score, in id order.

    The reproducibility key for a trained vocabulary. Independent of where the
    model was written, which the ``.model`` file's own checksum is not: see the
    module docstring.
    """
    digest = hashlib.sha256()
    for index in range(processor.GetPieceSize()):
        digest.update(f"{index}\x1f{processor.IdToPiece(index)}\x1f".encode())
        digest.update(f"{processor.GetScore(index):.6f}\x1e".encode())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_sentences(
    manifest: TrainingManifest,
    config: SpmConfig,
) -> tuple[str, ...]:
    """The training stream for one configuration, drawn from the manifest.

    Deterministic for a given manifest and configuration: the balanced sampling
    truncates in manifest order, which is pair-id order, so no random number
    generator is involved and the result does not depend on the seed.
    """
    if config.scope is Scope.AMHARIC:
        return manifest.amharic
    if config.scope is Scope.OROMO:
        return manifest.oromo
    if config.sampling is Sampling.NATURAL:
        return (*manifest.amharic, *manifest.oromo)

    amharic_words = sum(len(s.split()) for s in manifest.amharic)
    oromo_words = sum(len(s.split()) for s in manifest.oromo)
    budget = min(amharic_words, oromo_words)
    return (
        *_truncate_to_words(manifest.amharic, budget),
        *_truncate_to_words(manifest.oromo, budget),
    )


def _truncate_to_words(sentences: Sequence[str], budget: int) -> tuple[str, ...]:
    out: list[str] = []
    used = 0
    for sentence in sentences:
        words = len(sentence.split())
        if used + words > budget:
            break
        out.append(sentence)
        used += words
    return tuple(out)


def train(
    config: SpmConfig,
    sentences: Sequence[str],
    manifest: TrainingManifest,
    output_directory: Path,
) -> TrainingOutcome:
    """Fit one SentencePiece vocabulary, or record why it cannot be fitted.

    :param sentences: the training stream. Checked against ``manifest`` before
        anything is written, so an unauthorized sentence raises rather than
        training.
    :raises fidelqubee.governance.training_manifest.UnauthorizedTrainingData: if
        any sentence is outside the authorized manifest.
    """
    assert_authorized(
        sentences,
        manifest,
        purpose=f"SentencePiece {config.model_type} vocabulary '{config.name}'",
    )
    if not sentences:
        raise ValueError(f"{config.name}: no authorized sentences to train on")

    output_directory.mkdir(parents=True, exist_ok=True)
    corpus_file = output_directory / f"{config.name}.input.txt"
    corpus_file.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    prefix = output_directory / config.name

    before_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    spm.SetRandomGeneratorSeed(config.seed)
    started = time.monotonic()
    error = ""
    try:
        # Passed as explicit keywords rather than by unpacking
        # trainer_options(): that mapping is typed for hashing and reporting, and
        # SentencePiece's Train takes positional parameters that a **dict[str,
        # object] silently collides with.
        spm.SentencePieceTrainer.Train(
            input=str(corpus_file),
            model_prefix=str(prefix),
            minloglevel=2,
            model_type=config.model_type,
            vocab_size=config.vocab_size,
            character_coverage=config.character_coverage,
            byte_fallback=config.byte_fallback,
            hard_vocab_limit=config.hard_vocab_limit,
            num_threads=config.num_threads,
            max_sentence_length=config.max_sentence_length,
            normalization_rule_name=config.normalization_rule_name,
            split_digits=config.split_digits,
            remove_extra_whitespaces=config.remove_extra_whitespaces,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
        )
    except RuntimeError as failure:
        error = str(failure)
    duration = time.monotonic() - started
    after_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # ru_maxrss is in kibibytes on Linux.
    peak_increase = max(0, after_rss - before_rss) * 1024
    characters = sum(len(s) for s in sentences)
    stream_hash = data_hash(sentences)

    if error:
        corpus_file.unlink(missing_ok=True)
        return TrainingOutcome(
            config=config,
            training_sentences=len(sentences),
            training_characters=characters,
            data_hash=stream_hash,
            manifest_content_hash=manifest.content_hash,
            duration_seconds=duration,
            peak_rss_increase_bytes=peak_increase,
            status=Status.INFEASIBLE,
            error=error,
            notes=(
                "SentencePiece refused this configuration. The message is its own "
                "and the suggested maximum in it is the achievable vocabulary for "
                "this quantity of authorized text.",
            ),
        )

    model_path = prefix.with_suffix(".model")
    processor = spm.SentencePieceProcessor()
    processor.Load(str(model_path))
    use = _vocabulary_use(processor, sentences, config.vocab_size)
    pieces_hash = vocabulary_hash(processor)
    corpus_file.unlink(missing_ok=True)

    return TrainingOutcome(
        config=config,
        training_sentences=len(sentences),
        training_characters=characters,
        data_hash=stream_hash,
        manifest_content_hash=manifest.content_hash,
        duration_seconds=duration,
        peak_rss_increase_bytes=peak_increase,
        status=Status.TRAINED,
        model_path=str(model_path),
        model_sha256=_sha256_file(model_path),
        vocab_sha256=_sha256_file(prefix.with_suffix(".vocab")),
        vocabulary_hash=pieces_hash,
        model_bytes=model_path.stat().st_size,
        use=use,
    )


def _vocabulary_use(
    processor: spm.SentencePieceProcessor,
    sentences: Sequence[str],
    requested: int,
) -> VocabularyUse:
    counts: dict[int, int] = {}
    for sentence in sentences:
        for token_id in processor.EncodeAsIds(sentence):
            counts[token_id] = counts.get(token_id, 0) + 1
    achieved = processor.GetPieceSize()
    word_types = len({word for sentence in sentences for word in sentence.split()})
    return VocabularyUse(
        requested_size=requested,
        achieved_size=achieved,
        pieces_reached=len(counts),
        pieces_reached_more_than_once=sum(1 for c in counts.values() if c > 1),
        reach=round(len(counts) / achieved, 6) if achieved else 0.0,
        word_types_in_training_text=word_types,
    )


@dataclass(frozen=True, slots=True)
class ThreadReproducibility:
    """Whether thread count changes the vocabulary a configuration produces.

    Asked because SentencePiece parallelizes the trainer, and a reproducibility
    claim that holds only at one thread count is a claim about one machine.

    **Two things this gets right that the first attempt did not.** Every run
    writes to the same path, because the output path is serialized into the
    ``.model`` file and a per-run directory makes every checksum differ for no
    interesting reason. And the comparison is on
    :func:`vocabulary_hash`, the piece list, rather than on the file bytes.

    **The control matters as much as the headline.** Each thread count is
    trained twice, so "4 threads differs from 1 thread" is only meaningful
    alongside "4 threads agrees with itself".

    :param repeatable_within_thread_count: every thread count agreed with its
        own second run. When this is true and
        :attr:`identical_across_threads` is false, thread count is the cause and
        ``num_threads`` has to be pinned in any reproducible build.
    """

    config_name: str
    thread_counts: tuple[int, ...]
    vocabulary_hashes: Mapping[int, str]
    repeat_hashes: Mapping[int, str]
    file_checksums: Mapping[int, str]
    repeatable_within_thread_count: bool
    identical_across_threads: bool

    @property
    def thread_count_is_the_cause(self) -> bool:
        return self.repeatable_within_thread_count and not self.identical_across_threads

    def describe(self) -> dict[str, object]:
        return {
            "config": self.config_name,
            "thread_counts": list(self.thread_counts),
            "compared_on": "vocabulary_hash (piece list and scores), not file bytes",
            "vocabulary_hash_by_thread_count": dict(self.vocabulary_hashes),
            "vocabulary_hash_on_a_repeat_run": dict(self.repeat_hashes),
            "model_file_sha256_by_thread_count": dict(self.file_checksums),
            "repeatable_within_thread_count": self.repeatable_within_thread_count,
            "identical_across_thread_counts": self.identical_across_threads,
            "thread_count_is_the_cause_of_any_difference": self.thread_count_is_the_cause,
            "consequence": (
                "num_threads must be pinned in any configuration whose vocabulary "
                "is part of a reproducibility claim."
                if self.thread_count_is_the_cause
                else "No thread-count effect on the vocabulary was measured."
            ),
        }


def thread_reproducibility(
    config: SpmConfig,
    sentences: Sequence[str],
    manifest: TrainingManifest,
    scratch: Path,
    thread_counts: Sequence[int] = (1, 4),
) -> ThreadReproducibility:
    """Train one configuration twice at each thread count, into one fixed path."""
    first: dict[int, str] = {}
    second: dict[int, str] = {}
    files: dict[int, str] = {}
    for threads in thread_counts:
        variant = replace(config, num_threads=threads)
        for run, store in ((0, first), (1, second)):
            shutil.rmtree(scratch, ignore_errors=True)
            outcome = train(variant, sentences, manifest, scratch)
            store[threads] = (
                outcome.vocabulary_hash or f"infeasible: {outcome.error[:60]}"
            )
            if run == 0:
                files[threads] = outcome.model_sha256
    shutil.rmtree(scratch, ignore_errors=True)
    return ThreadReproducibility(
        config_name=config.name,
        thread_counts=tuple(thread_counts),
        vocabulary_hashes=first,
        repeat_hashes=second,
        file_checksums=files,
        repeatable_within_thread_count=all(
            first[threads] == second[threads] for threads in thread_counts
        ),
        identical_across_threads=len(set(first.values())) == 1,
    )
