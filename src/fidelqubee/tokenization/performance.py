"""Measure tokenization cost on this machine, and only what a decision needs.

**What is worth measuring before a training run exists.** Three things, because
each one has already changed a decision somewhere: whether batching the call
beats looping over sentences, what reconstructing the tokenizer costs per use,
and whether preprocessing the corpus twice gives the same bytes. Everything else
is premature: there is no training loop yet, so throughput of the encoder is not
the bottleneck of anything, and optimizing it would be optimizing a program that
has not been written.

**Why initialization is measured separately from throughput.** Loading
NLLB-200's tokenizer converts a 4.9 MB SentencePiece model into the fast format
at every construction. Doing that inside a dataset loop is the single easiest
way to make preprocessing dominate a run, and the ratio between construction and
encoding is the number that makes the point.

**Benchmark conditions are recorded, not assumed.** Four logical cores on an
i5-6300U with no GPU, under whatever else the machine is doing. Timings here are
not comparable with anyone else's and the environment report is written next to
them so that is checkable rather than implied.
"""

from __future__ import annotations

import hashlib
import os
import platform
import resource
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import sentencepiece as spm
import torch
import transformers
from transformers import PreTrainedTokenizerBase


def environment() -> dict[str, object]:
    """The machine and library versions a timing below was taken on."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cores": _cpu_count(),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "transformers": transformers.__version__,
        "sentencepiece": spm.__version__,
        "note": (
            "CPU only. Timings are specific to this machine under its load at "
            "the time and are not portable."
        ),
    }


def _cpu_count() -> int:
    return os.cpu_count() or 0


@dataclass(frozen=True, slots=True)
class BatchingResult:
    """Whether one batched call beats a Python loop, and by how much.

    The comparison is per-sentence throughput on identical text. Both arms
    encode the same sentences to the same ids, which is asserted rather than
    assumed: a batching win that changed the output would be a different
    measurement wearing the same name.
    """

    sentences: int
    loop_seconds: float
    batched_seconds: float
    speedup: float
    identical_output: bool
    loop_sentences_per_second: float
    batched_sentences_per_second: float

    def describe(self) -> dict[str, object]:
        return {
            "sentences": self.sentences,
            "loop_seconds": round(self.loop_seconds, 4),
            "batched_seconds": round(self.batched_seconds, 4),
            "speedup": round(self.speedup, 2),
            "identical_output": self.identical_output,
            "loop_sentences_per_second": round(self.loop_sentences_per_second, 1),
            "batched_sentences_per_second": round(self.batched_sentences_per_second, 1),
        }


def compare_batching(
    tokenizer: PreTrainedTokenizerBase,
    sentences: Sequence[str],
    repeats: int = 3,
) -> BatchingResult:
    """Time a per-sentence loop against one batched call on the same text."""
    if not sentences:
        raise ValueError("no sentences to time")

    def loop() -> list[list[int]]:
        return [tokenizer(s, add_special_tokens=False)["input_ids"] for s in sentences]

    def batched() -> list[list[int]]:
        return list(tokenizer(list(sentences), add_special_tokens=False)["input_ids"])

    identical = loop() == batched()
    loop_times = [_time(loop) for _ in range(repeats)]
    batched_times = [_time(batched) for _ in range(repeats)]
    loop_mean = statistics.median(loop_times)
    batched_mean = statistics.median(batched_times)

    return BatchingResult(
        sentences=len(sentences),
        loop_seconds=loop_mean,
        batched_seconds=batched_mean,
        speedup=loop_mean / batched_mean if batched_mean else 0.0,
        identical_output=identical,
        loop_sentences_per_second=len(sentences) / loop_mean if loop_mean else 0.0,
        batched_sentences_per_second=len(sentences) / batched_mean if batched_mean else 0.0,
    )


def _time(run: Callable[[], object]) -> float:
    started = time.perf_counter()
    run()
    return time.perf_counter() - started


@dataclass(frozen=True, slots=True)
class InitializationCost:
    """What constructing a tokenizer costs against what using it costs.

    :param encodes_equivalent_to_one_construction: how many sentences one
        construction is worth. The actionable number: if a loop reconstructs the
        tokenizer and encodes fewer sentences than this per construction, the
        run is spending most of its time building vocabularies.
    """

    name: str
    constructions_timed: int
    construction_seconds_median: float
    sentences_timed: int
    encode_seconds_median: float
    seconds_per_sentence: float
    encodes_equivalent_to_one_construction: int

    def describe(self) -> dict[str, object]:
        return {
            "tokenizer": self.name,
            "constructions_timed": self.constructions_timed,
            "construction_seconds_median": round(self.construction_seconds_median, 4),
            "sentences_timed": self.sentences_timed,
            "encode_seconds_median": round(self.encode_seconds_median, 4),
            "seconds_per_sentence": round(self.seconds_per_sentence, 8),
            "encodes_equivalent_to_one_construction": (self.encodes_equivalent_to_one_construction),
        }


def initialization_cost(
    name: str,
    construct: Callable[[], PreTrainedTokenizerBase],
    sentences: Sequence[str],
    constructions: int = 3,
) -> InitializationCost:
    """Time construction against encoding for one tokenizer."""
    tokenizer = construct()
    tokenizer(list(sentences[:8]), add_special_tokens=False)

    construction_times = [_time(construct) for _ in range(constructions)]
    encode_times = [
        _time(lambda: tokenizer(list(sentences), add_special_tokens=False)) for _ in range(3)
    ]
    construction_median = statistics.median(construction_times)
    encode_median = statistics.median(encode_times)
    per_sentence = encode_median / len(sentences) if sentences else 0.0

    return InitializationCost(
        name=name,
        constructions_timed=constructions,
        construction_seconds_median=construction_median,
        sentences_timed=len(sentences),
        encode_seconds_median=encode_median,
        seconds_per_sentence=per_sentence,
        encodes_equivalent_to_one_construction=(
            int(construction_median / per_sentence) if per_sentence else 0
        ),
    )


@dataclass(frozen=True, slots=True)
class DeterminismCheck:
    """Whether encoding the same corpus twice produces the same bytes.

    The property a cached preprocessing step needs. Without it a cache is a
    correctness hazard rather than a speed-up, because a cache hit and a cache
    miss would train on different inputs.
    """

    name: str
    sentences: int
    runs: int
    digest: str
    identical_across_runs: bool
    identical_across_fresh_instances: bool

    def describe(self) -> dict[str, object]:
        return {
            "tokenizer": self.name,
            "sentences": self.sentences,
            "runs": self.runs,
            "encoding_sha256": self.digest,
            "identical_across_runs": self.identical_across_runs,
            "identical_across_fresh_instances": self.identical_across_fresh_instances,
        }


def encoding_digest(tokenizer: PreTrainedTokenizerBase, sentences: Sequence[str]) -> str:
    """SHA-256 over every encoded id, in order. The cache key a run would use."""
    digest = hashlib.sha256()
    for ids in tokenizer(list(sentences), add_special_tokens=False)["input_ids"]:
        digest.update(",".join(str(i) for i in ids).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def check_determinism(
    name: str,
    construct: Callable[[], PreTrainedTokenizerBase],
    sentences: Sequence[str],
    runs: int = 3,
) -> DeterminismCheck:
    """Encode the same text repeatedly, on one instance and on fresh ones."""
    tokenizer = construct()
    same_instance = {encoding_digest(tokenizer, sentences) for _ in range(runs)}
    fresh = {encoding_digest(construct(), sentences) for _ in range(2)}
    return DeterminismCheck(
        name=name,
        sentences=len(sentences),
        runs=runs,
        digest=next(iter(same_instance)),
        identical_across_runs=len(same_instance) == 1,
        identical_across_fresh_instances=len(fresh | same_instance) == 1,
    )


def peak_memory_bytes() -> int:
    """Process peak resident set size, in bytes.

    ``ru_maxrss`` is in kibibytes on Linux and is a high-water mark that never
    falls, so a figure taken after several tokenizers have been loaded reports
    the largest moment and not the current one. Reported for the whole script
    rather than attributed to a step for that reason.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
