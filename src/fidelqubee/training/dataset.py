"""The trainer-facing dataset, which is the one piece of encoding that needs torch.

Separated from :mod:`fidelqubee.training.encoding` because it subclasses torch's
``Dataset``, and a base class is evaluated when the module is imported. Keeping it
beside the encoding functions put the whole training stack behind every importer of
those functions, so the gates over them could not run where torch is absent -- which
is every environment CI builds.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from torch.utils.data import Dataset

from fidelqubee.training.encoding import EncodedExample

__all__ = ["TranslationDataset"]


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
