"""Tokenize directional examples into the tensors the trainer is given.

The NLLB tokenizer is **stateful**: ``src_lang`` and ``tgt_lang`` are attributes
read at call time, so encoding a mixed-direction sequence in one call silently
labels every example with whichever direction was set last. :func:`encode`
therefore groups by direction, sets the pair once per group, and restores the
example order afterwards.

That state is also why :func:`verify` exists. A wrong language token produces no
error anywhere in the stack -- a 202-language model has a real token at nearly
every id in the range, which is the defect
:doc:`ADR-008 <../../docs/decisions/ADR-008-published-language-ids>` records --
so the only defence is to read the ids back off the encoded tensors and compare
them against the ids the direction asked for.

**Per-example target conditioning comes from the labels, not from a generation
flag.** The tokenizer puts the target language token first in ``labels``; the
model shifts labels right onto ``decoder_input_ids`` with ``eos`` as the start
token, so each example carries its own target language into the decoder and a
mixed-direction batch trains correctly. Generation has no such per-example
channel: ``forced_bos_token_id`` is one value for a whole ``generate`` call, so
evaluation batches must be direction-homogeneous. :func:`by_direction` builds
them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from transformers import NllbTokenizer

from fidelqubee.inference.session import Direction
from fidelqubee.tokenization.pretrained import token_id
from fidelqubee.training.examples import DirectionalExample

LABEL_PAD = -100
"""The id cross-entropy ignores. Padding labels with the tokenizer's pad id
instead trains the model to predict padding, and the loss still looks finite."""


class EncodingError(RuntimeError):
    """The encoded tensors do not carry the conditioning the direction asked for."""


@dataclass(frozen=True, slots=True)
class EncodedExample:
    """One tokenized example, with the measurements truncation decisions need.

    :param source_tokens: length with special tokens, after truncation.
    :param source_tokens_untruncated: length the same text encodes to with no
        limit. Equal to ``source_tokens`` unless the limit bit.
    """

    example_id: str
    direction_name: str
    source_language_id: int
    target_language_id: int
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]
    source_tokens_untruncated: int
    target_tokens_untruncated: int

    @property
    def source_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def target_tokens(self) -> int:
        return len(self.labels)

    @property
    def source_truncated(self) -> bool:
        return self.source_tokens_untruncated > self.source_tokens

    @property
    def target_truncated(self) -> bool:
        return self.target_tokens_untruncated > self.target_tokens

    def features(self) -> dict[str, list[int]]:
        return {
            "input_ids": list(self.input_ids),
            "attention_mask": list(self.attention_mask),
            "labels": list(self.labels),
        }


def _ids(encoded: object, key: str) -> list[int]:
    value = encoded[key]  # type: ignore[index]
    if not isinstance(value, list):
        raise EncodingError(f"tokenizer returned {type(value).__name__} for {key!r}")
    return [int(item) for item in value]


def encode(
    examples: Sequence[DirectionalExample],
    tokenizer: NllbTokenizer,
    *,
    max_source_tokens: int,
    max_target_tokens: int,
) -> tuple[EncodedExample, ...]:
    """Encode every example under its own direction, in the input order.

    Each side is tokenized twice: once unbounded, to record what the text really
    costs, and once under the limit that will be used. Inferring truncation from
    ``length == limit`` instead would report every sequence that happens to land
    exactly on the limit as truncated, and this round chooses its limits from
    these counts.

    :raises EncodingError: if any encoded tensor does not start with the
        language id its direction requires.
    """
    if not examples:
        raise EncodingError("nothing to encode")

    encoded: dict[str, EncodedExample] = {}
    for direction, group in by_direction(examples):
        tokenizer.src_lang = direction.source
        tokenizer.tgt_lang = direction.target
        source_id = token_id(tokenizer, direction.source)
        target_id = token_id(tokenizer, direction.target)
        for example in group:
            unbounded = tokenizer(example.source, text_target=example.target, truncation=False)
            bounded_source = tokenizer(
                example.source, truncation=True, max_length=max_source_tokens
            )
            # `text_target=` alone returns the target under `input_ids`; the
            # `labels` key appears only when a source is passed in the same
            # call, and passing one would re-truncate it to the target's limit.
            bounded_labels = tokenizer(
                text_target=example.target, truncation=True, max_length=max_target_tokens
            )
            encoded[example.example_id] = EncodedExample(
                example_id=example.example_id,
                direction_name=direction.name,
                source_language_id=source_id,
                target_language_id=target_id,
                input_ids=tuple(_ids(bounded_source, "input_ids")),
                attention_mask=tuple(_ids(bounded_source, "attention_mask")),
                labels=tuple(_ids(bounded_labels, "input_ids")),
                source_tokens_untruncated=len(_ids(unbounded, "input_ids")),
                target_tokens_untruncated=len(_ids(unbounded, "labels")),
            )

    ordered = tuple(encoded[example.example_id] for example in examples)
    verify(ordered, tokenizer)
    return ordered


def verify(encoded: Sequence[EncodedExample], tokenizer: NllbTokenizer) -> None:
    """Read the conditioning back off the tensors.

    :raises EncodingError: on a wrong source prefix, a wrong label prefix, a
        missing EOS suffix, a mask that disagrees with the ids, or a label
        sequence containing :data:`LABEL_PAD` before collation. Each of these is
        silent at training time and visible only as a bad score.
    """
    eos = tokenizer.eos_token_id
    for item in encoded:
        if not item.input_ids or item.input_ids[0] != item.source_language_id:
            raise EncodingError(
                f"{item.example_id}: input_ids start with {item.input_ids[:1]}, expected "
                f"source language id {item.source_language_id} for {item.direction_name}"
            )
        if not item.labels or item.labels[0] != item.target_language_id:
            raise EncodingError(
                f"{item.example_id}: labels start with {item.labels[:1]}, expected target "
                f"language id {item.target_language_id} for {item.direction_name}"
            )
        if item.input_ids[-1] != eos and not item.source_truncated:
            raise EncodingError(f"{item.example_id}: input_ids do not end with eos {eos}")
        if item.labels[-1] != eos and not item.target_truncated:
            raise EncodingError(f"{item.example_id}: labels do not end with eos {eos}")
        if len(item.attention_mask) != len(item.input_ids):
            raise EncodingError(
                f"{item.example_id}: mask of {len(item.attention_mask)} over "
                f"{len(item.input_ids)} ids"
            )
        if any(value != 1 for value in item.attention_mask):
            raise EncodingError(f"{item.example_id}: unpadded example has a zero in its mask")
        if LABEL_PAD in item.labels:
            raise EncodingError(
                f"{item.example_id}: labels already contain {LABEL_PAD} before collation"
            )


def by_direction(
    examples: Sequence[DirectionalExample],
) -> tuple[tuple[Direction, tuple[DirectionalExample, ...]], ...]:
    """Group examples by direction, preserving each group's internal order.

    Used for generation, where the target language is a single argument to
    ``generate`` and a mixed batch would force one language onto every example
    in it.
    """
    groups: dict[str, list[DirectionalExample]] = {}
    directions: dict[str, Direction] = {}
    for example in examples:
        groups.setdefault(example.direction.name, []).append(example)
        directions[example.direction.name] = example.direction
    return tuple((directions[name], tuple(group)) for name, group in sorted(groups.items()))


def truncation_report(
    encoded: Sequence[EncodedExample], *, max_source_tokens: int, max_target_tokens: int
) -> dict[str, object]:
    """How much the chosen limits actually cost, measured not estimated."""
    source = sorted(item.source_tokens_untruncated for item in encoded)
    target = sorted(item.target_tokens_untruncated for item in encoded)
    return {
        "examples": len(encoded),
        "max_source_tokens": max_source_tokens,
        "max_target_tokens": max_target_tokens,
        "source_truncated": sum(1 for item in encoded if item.source_truncated),
        "target_truncated": sum(1 for item in encoded if item.target_truncated),
        "source_tokens": _distribution(source),
        "target_tokens": _distribution(target),
    }


def _distribution(lengths: Sequence[int]) -> dict[str, int | float]:
    count = len(lengths)
    return {
        "mean": round(sum(lengths) / count, 2),
        "median": lengths[count // 2],
        "p95": lengths[min(count - 1, int(count * 0.95))],
        "p99": lengths[min(count - 1, int(count * 0.99))],
        "max": lengths[-1],
    }


class TranslationDataset(Dataset[dict[str, list[int]]]):
    """Pre-encoded examples, indexable by the trainer.

    Encoding happens once in the constructor rather than per epoch: the corpus
    is small enough that the whole tokenized set costs little memory, and
    encoding lazily would put the tokenizer's mutable language state inside the
    data loader, where the direction set by one worker would be read by another.
    """

    def __init__(self, encoded: Sequence[EncodedExample]) -> None:
        self.encoded = tuple(encoded)

    def __iter__(self) -> Iterator[dict[str, list[int]]]:
        # Yields the feature dicts, not the EncodedExample objects: Transformers'
        # LengthGroupedSampler infers lengths by iterating the dataset and doing
        # len(feature["input_ids"]) on each item, so iteration that yielded the
        # dataclasses would break length grouping inside the sampler.
        return (example.features() for example in self.encoded)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.encoded[index].features()


def frozen_parameter_fingerprint(model: torch.nn.Module) -> str:
    """A hash over every parameter that must not move during training.

    Compared before and after a run. A frozen tensor can change without any
    gradient: weight decay and an optimizer's momentum both move a parameter
    whose gradient is exactly zero, so "no gradient" is not evidence that the
    base model is intact.

    The bytes are fed through a ``memoryview`` rather than ``tobytes()``: the
    tied embedding alone is a gigabyte in fp32, and copying it to hash it is a
    gigabyte of peak RSS on a machine that has 15.
    """
    import hashlib  # noqa: PLC0415

    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if parameter.requires_grad:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(str(parameter.dtype).encode("utf-8"))
        digest.update(memoryview(parameter.detach().contiguous().numpy()).cast("B"))
    return digest.hexdigest()
