"""The model input contract: how a pair of sentences becomes a training batch.

**Why this is a module and not a few lines in a training script.** Every field
below is a place a sequence-to-sequence model fails silently. A reversed language
token trains the model to translate in the direction nobody asked for; a label
padded with the pad id instead of ``-100`` trains the decoder to emit padding; an
attention mask of ones over padding lets the encoder attend to nothing-tokens.
None of these raises, all of them cost a training run, and the cost is only
visible after GPU time has been spent. So the contract is built in one place,
measured here, and documented in ``docs/architecture/model-input-contract.md``.

**The leakage this module exists to catch.** ``src_lang`` and ``tgt_lang`` are
*mutable attributes* of a Transformers tokenizer, and the postprocessor that
appends the language token is rebuilt when they are set. A single tokenizer
instance shared across both translation directions therefore carries state
between calls, and a batch built after a direction switch can be tagged with the
previous direction's language. :func:`alternating_directions` drives the same
instance back and forth many times and checks every sequence, because the bug
only appears when the order of operations is wrong and a single-direction test
cannot see it.

**Mixed-direction batching.** The safe strategy this module establishes, and the
reason for it, is in :func:`mixed_direction_strategy`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

from fidelqubee.tokenization.pretrained import AMHARIC, GAZ, conditioned, token_id

LABEL_PAD_ID = -100
"""The value PyTorch's cross-entropy ignores, and therefore the only correct
padding for decoder labels. ``CrossEntropyLoss`` defaults to
``ignore_index=-100``; padding labels with the tokenizer's pad id instead trains
the decoder to predict padding, which is the single commonest silent defect in a
hand-rolled sequence-to-sequence collator."""

DIRECTIONS: tuple[tuple[str, str], ...] = ((AMHARIC, GAZ), (GAZ, AMHARIC))
"""Both translation directions. This project is bidirectional, so every check in
this module runs over both rather than over a representative one."""


@dataclass(frozen=True, slots=True)
class Arrangement:
    """Where the language token sits, measured rather than assumed.

    Transformers' NLLB tokenizer has two arrangements and a flag that selects
    between them, and which one a checkpoint expects is a property of the
    checkpoint. Both are measured so the project's choice is a reading rather
    than a guess:

    ``legacy_behaviour=False`` (default)
        ``[src_lang] tokens </s>`` on the encoder, ``[tgt_lang] tokens </s>`` as
        labels. The language token leads.

    ``legacy_behaviour=True``
        ``tokens </s> [src_lang]``. The language token trails.
    """

    legacy_behaviour: bool
    source_sequence: tuple[str, ...]
    target_sequence: tuple[str, ...]
    language_token_leads: bool
    language_token_trails: bool
    eos_position: int

    def describe(self) -> dict[str, object]:
        return {
            "legacy_behaviour": self.legacy_behaviour,
            "encoder_sequence": list(self.source_sequence),
            "decoder_label_sequence": list(self.target_sequence),
            "language_token_leads": self.language_token_leads,
            "language_token_trails": self.language_token_trails,
            "eos_index_in_encoder_sequence": self.eos_position,
        }


def arrangement(
    tokenizer: PreTrainedTokenizerBase,
    *,
    source: str,
    target: str,
    source_text: str,
    target_text: str,
) -> Arrangement:
    """Read the token arrangement off a tokenizer instance."""
    conditioned(tokenizer, source=source, target=target)
    encoded = tokenizer(source_text, text_target=target_text)
    source_tokens = tuple(tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    target_tokens = tuple(tokenizer.convert_ids_to_tokens(encoded["labels"]))
    eos = tokenizer.eos_token or "</s>"
    return Arrangement(
        legacy_behaviour=bool(getattr(tokenizer, "legacy_behaviour", False)),
        source_sequence=source_tokens,
        target_sequence=target_tokens,
        language_token_leads=source_tokens[0] == source,
        language_token_trails=source_tokens[-1] == source,
        eos_position=source_tokens.index(eos) if eos in source_tokens else -1,
    )


@dataclass(frozen=True, slots=True)
class BatchContract:
    """Every structural property of one encoded batch, checked.

    :param labels_pad_with_ignore_index: the check that costs a training run when
        it fails. ``False`` means the decoder is being taught to emit padding.
    :param attention_mask_matches_padding: an attention mask that is ``1``
        exactly where ``input_ids`` is not padding. A mask of all ones over a
        padded batch lets the encoder attend to pad embeddings.
    """

    source_language: str
    target_language: str
    batch_size: int
    padded_length: int
    source_language_token_id: int
    target_language_token_id: int
    every_sequence_starts_with_source_language: bool
    every_label_starts_with_target_language: bool
    every_sequence_ends_with_eos_before_padding: bool
    attention_mask_matches_padding: bool
    labels_pad_with_ignore_index: bool
    no_label_padded_with_pad_token: bool
    decoder_start_token_id: int | None
    truncated_sequences: int

    @property
    def holds(self) -> bool:
        return all(
            (
                self.every_sequence_starts_with_source_language,
                self.every_label_starts_with_target_language,
                self.every_sequence_ends_with_eos_before_padding,
                self.attention_mask_matches_padding,
                self.labels_pad_with_ignore_index,
                self.no_label_padded_with_pad_token,
            )
        )

    def describe(self) -> dict[str, object]:
        return {
            "direction": f"{self.source_language}->{self.target_language}",
            "batch_size": self.batch_size,
            "padded_length": self.padded_length,
            "source_language_token_id": self.source_language_token_id,
            "target_language_token_id": self.target_language_token_id,
            "every_sequence_starts_with_source_language": (
                self.every_sequence_starts_with_source_language
            ),
            "every_label_starts_with_target_language": (
                self.every_label_starts_with_target_language
            ),
            "every_sequence_ends_with_eos_before_padding": (
                self.every_sequence_ends_with_eos_before_padding
            ),
            "attention_mask_matches_padding": self.attention_mask_matches_padding,
            "labels_pad_with_ignore_index": self.labels_pad_with_ignore_index,
            "no_label_padded_with_pad_token": self.no_label_padded_with_pad_token,
            "decoder_start_token_id": self.decoder_start_token_id,
            "truncated_sequences": self.truncated_sequences,
            "contract_holds": self.holds,
        }


def encode_batch(
    tokenizer: PreTrainedTokenizerBase,
    source_sentences: Sequence[str],
    target_sentences: Sequence[str],
    *,
    source: str,
    target: str,
    max_length: int = 128,
) -> Mapping[str, torch.Tensor]:
    """Encode one direction into a padded batch with ignore-index labels.

    The reference implementation of the contract. Labels are padded with
    :data:`LABEL_PAD_ID` after tokenization rather than by the tokenizer,
    because the tokenizer pads with its own pad id and has no concept of an
    ignored position.

    :raises ValueError: if the two sides differ in length, since a
        sequence-to-sequence batch with unpaired rows is a caller bug that would
        otherwise train on misaligned pairs.
    """
    if len(source_sentences) != len(target_sentences):
        raise ValueError(
            f"{len(source_sentences)} source sentences against "
            f"{len(target_sentences)} target sentences: a batch must be paired"
        )
    conditioned(tokenizer, source=source, target=target)
    encoded = tokenizer(
        list(source_sentences),
        text_target=list(target_sentences),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = encoded["labels"].clone()
    labels[labels == tokenizer.pad_token_id] = LABEL_PAD_ID
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": labels,
    }


def check_batch(
    tokenizer: PreTrainedTokenizerBase,
    source_sentences: Sequence[str],
    target_sentences: Sequence[str],
    *,
    source: str,
    target: str,
    max_length: int = 128,
    decoder_start_token_id: int | None = None,
) -> BatchContract:
    """Build a batch and verify every property of the contract on it."""
    batch = encode_batch(
        tokenizer,
        source_sentences,
        target_sentences,
        source=source,
        target=target,
        max_length=max_length,
    )
    input_ids = batch["input_ids"]
    mask = batch["attention_mask"]
    labels = batch["labels"]
    pad = tokenizer.pad_token_id
    eos = tokenizer.eos_token_id
    source_id = token_id(tokenizer, source)
    target_id = token_id(tokenizer, target)

    truncated = sum(
        1
        for sentence in source_sentences
        if len(tokenizer(sentence, add_special_tokens=True)["input_ids"]) > max_length
    )

    return BatchContract(
        source_language=source,
        target_language=target,
        batch_size=int(input_ids.shape[0]),
        padded_length=int(input_ids.shape[1]),
        source_language_token_id=source_id,
        target_language_token_id=target_id,
        every_sequence_starts_with_source_language=bool((input_ids[:, 0] == source_id).all()),
        every_label_starts_with_target_language=bool((labels[:, 0] == target_id).all()),
        every_sequence_ends_with_eos_before_padding=_ends_with_eos(input_ids, mask, eos),
        attention_mask_matches_padding=bool(((input_ids != pad).long() == mask).all()),
        labels_pad_with_ignore_index=bool((labels == LABEL_PAD_ID).any())
        or int(labels.shape[1]) == _shortest_label(labels),
        no_label_padded_with_pad_token=not bool((labels == pad).any()),
        decoder_start_token_id=decoder_start_token_id,
        truncated_sequences=truncated,
    )


def _ends_with_eos(input_ids: torch.Tensor, mask: torch.Tensor, eos: int | None) -> bool:
    """Whether every row's last attended position is the end-of-sequence token."""
    if eos is None:
        return False
    lengths = mask.sum(dim=1)
    return all(
        int(input_ids[row, int(lengths[row]) - 1]) == eos for row in range(int(input_ids.shape[0]))
    )


def _shortest_label(labels: torch.Tensor) -> int:
    """The length of the shortest label row, ignoring the ignore index.

    Used so a batch whose rows happen to be the same length is not reported as
    failing the padding check: with nothing to pad, the absence of
    :data:`LABEL_PAD_ID` is correct rather than a defect.
    """
    valid = (labels != LABEL_PAD_ID).sum(dim=1)
    return int(valid.min())


@dataclass(frozen=True, slots=True)
class LeakageReport:
    """Whether a tokenizer instance carries language state across directions.

    :param sequences_checked: every sequence built during the alternation, not a
        sample. A leak that shows up one call in twenty is still a leak.
    :param first_mismatch: the failing sequence, for a report that can be acted
        on rather than only believed.
    """

    switches: int
    sequences_checked: int
    mismatches: int
    first_mismatch: str
    distinct_source_tokens_seen: tuple[str, ...]
    leak_free: bool

    def describe(self) -> dict[str, object]:
        return {
            "direction_switches": self.switches,
            "sequences_checked": self.sequences_checked,
            "mismatches": self.mismatches,
            "first_mismatch": self.first_mismatch,
            "distinct_source_language_tokens_seen": list(self.distinct_source_tokens_seen),
            "leak_free": self.leak_free,
        }


def alternating_directions(
    tokenizer: PreTrainedTokenizerBase,
    amharic: Sequence[str],
    oromo: Sequence[str],
    *,
    switches: int = 24,
) -> LeakageReport:
    """Drive one tokenizer instance back and forth and check every sequence.

    The point is to reuse a single instance, as a training loop would. Building
    a fresh tokenizer per direction would also pass and would prove nothing
    about the state the shared instance keeps.
    """
    mismatches = 0
    checked = 0
    first = ""
    seen: list[str] = []

    for index in range(switches):
        source, target = DIRECTIONS[index % len(DIRECTIONS)]
        source_text = amharic if source == AMHARIC else oromo
        target_text = oromo if source == AMHARIC else amharic
        batch = encode_batch(
            tokenizer,
            source_text,
            target_text,
            source=source,
            target=target,
        )
        source_id = token_id(tokenizer, source)
        target_id = token_id(tokenizer, target)
        for row in range(int(batch["input_ids"].shape[0])):
            checked += 1
            actual_source = int(batch["input_ids"][row, 0])
            actual_target = int(batch["labels"][row, 0])
            token = str(tokenizer.convert_ids_to_tokens([actual_source])[0])
            if token not in seen:
                seen.append(token)
            if actual_source != source_id or actual_target != target_id:
                mismatches += 1
                if not first:
                    first = (
                        f"switch {index} ({source}->{target}) row {row}: encoder "
                        f"began with {token}, labels began with "
                        f"{tokenizer.convert_ids_to_tokens([actual_target])[0]}"
                    )

    return LeakageReport(
        switches=switches,
        sequences_checked=checked,
        mismatches=mismatches,
        first_mismatch=first,
        distinct_source_tokens_seen=tuple(seen),
        leak_free=mismatches == 0,
    )


def mixed_direction_strategy() -> dict[str, object]:
    """The established strategy for batching both directions, and why.

    Measured conclusion rather than preference: a Transformers tokenizer's
    language tokens are applied by a postprocessor rebuilt when ``src_lang`` is
    assigned, so one call encodes one direction. A batch holding both directions
    therefore cannot be produced by a single call, and the two ways to get one
    differ in what they risk.
    """
    return {
        "chosen": "group by direction, one direction per batch",
        "why": (
            "The language token is applied per call, so a single call cannot "
            "produce a batch with two source languages. Grouping by direction "
            "keeps the tokenizer's state constant for the whole call and makes "
            "the encoded batch verifiable by the single check in "
            "check_batch: every row must start with the same language token."
        ),
        "rejected_alternative": {
            "approach": "encode each example separately, then collate",
            "why_not": (
                "It works and it is slower per example, and it moves the "
                "language-token correctness from one assertion over a batch to "
                "one assertion per row, which is the kind of check that gets "
                "dropped. It remains the fallback if a future round needs "
                "gradient updates that mix directions within one step."
            ),
        },
        "interleaving": (
            "Direction is alternated between optimizer steps rather than within "
            "them, so both directions are seen on the same schedule without a "
            "mixed batch. Whether alternating or grouping by epoch trains better "
            "is a question for Round 05 and cannot be answered by tokenization."
        ),
        "shared_instance_is_safe": (
            "alternating_directions measures this directly rather than assuming "
            "it: one instance, many switches, every sequence checked."
        ),
        "never": (
            "No code path may rely on the tokenizer's default language. Both "
            "pretrained tokenizers default to English (eng_Latn and en_XX), so a "
            "forgotten assignment tags Amharic as English and raises nothing."
        ),
    }


@dataclass(frozen=True, slots=True)
class SaveReload:
    """Whether a tokenizer survives a save and reload unchanged.

    Checks identity of encoded output rather than of files: a tokenizer that
    writes different bytes but encodes identically is fine, and one that writes
    identical bytes but loses its language tokens is not.
    """

    length_before: int
    length_after: int
    language_ids_preserved: bool
    encoding_identical: bool
    survives: bool

    def describe(self) -> dict[str, object]:
        return {
            "len_before": self.length_before,
            "len_after": self.length_after,
            "language_token_ids_preserved": self.language_ids_preserved,
            "encoding_identical": self.encoding_identical,
            "survives": self.survives,
        }


def check_save_reload(
    tokenizer: PreTrainedTokenizerBase,
    directory: str,
    probe: str = "ሰላም ነህ",
) -> SaveReload:
    """Save a tokenizer, load it back, and compare what it does."""
    conditioned(tokenizer, source=AMHARIC, target=GAZ)
    before_ids = tokenizer(probe)["input_ids"]
    before_language = (token_id(tokenizer, AMHARIC), token_id(tokenizer, GAZ))
    before_length = len(tokenizer)

    tokenizer.save_pretrained(directory)
    reloaded = type(tokenizer).from_pretrained(directory, local_files_only=True)
    conditioned(reloaded, source=AMHARIC, target=GAZ)
    after_ids = reloaded(probe)["input_ids"]
    after_language = (token_id(reloaded, AMHARIC), token_id(reloaded, GAZ))

    language_preserved = before_language == after_language
    encoding_identical = list(before_ids) == list(after_ids)
    return SaveReload(
        length_before=before_length,
        length_after=len(reloaded),
        language_ids_preserved=language_preserved,
        encoding_identical=encoding_identical,
        survives=language_preserved and encoding_identical,
    )
