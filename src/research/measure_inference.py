#!/usr/bin/env python3
"""Measure what inference actually costs on this machine, and estimate the rest.

**Measured and estimated are kept apart.** Everything under ``measurements`` was
timed. Everything under ``estimates`` is arithmetic over those timings, labelled
with the throughput it was derived from. A full FLORES-200 run is not timed here
because the point of the estimate is to decide whether to attempt it.

**What varies and what does not.** Cold load, peak memory and per-sentence
latency are run-dependent on a laptop that is also running an editor: they move
with cache state, thermal headroom and whatever else holds the cores. Each is
measured with a warm-up pass discarded and a median over repeats, and the spread
is reported rather than smoothed. A single number for a quantity that moves 40%
between runs is a worse answer than a median and a range.

**Peak resident memory is the process's**, read from the OS rather than from
torch, because torch's allocator statistics do not include the 2.46 GB pickle
read that peaks during loading.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from fidelqubee.evaluation.runner import load_benchmark
from fidelqubee.inference.artifacts import ArtifactError
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    GAZ_TO_AMH,
    Direction,
    GenerationSettings,
    TranslationSession,
)

BENCHMARK = Path("data/benchmarks/flores200.jsonl")
WARMUP_SENTENCES = 2
MINIMUM_REPEATS_FOR_SPREAD = 2
LENGTH_BUCKETS = ((1, 15), (16, 30), (31, 50), (51, 400))


def peak_rss_mib() -> float:
    """Peak resident set size of this process, in MiB, from the kernel.

    ``VmHWM`` is a high-water mark the kernel maintains, so it captures the
    loading spike even though loading finished before this is read.
    """
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("/proc/self/status carries no VmHWM; peak memory is unmeasured")


def _total_memory_gib() -> float:
    """Total physical memory, from ``/proc/meminfo``.

    Read directly rather than through psutil, which is installed here only as
    somebody else's transitive dependency and is not declared by this project.
    """
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / (1 << 20)
    raise RuntimeError("/proc/meminfo carries no MemTotal")


@dataclass(frozen=True, slots=True)
class Timing:
    """A repeated measurement, with its spread kept."""

    label: str
    seconds: tuple[float, ...]
    sentences: int
    generated_tokens: int

    @property
    def median(self) -> float:
        return statistics.median(self.seconds)

    @property
    def per_sentence(self) -> float:
        return self.median / self.sentences if self.sentences else 0.0

    @property
    def sentences_per_second(self) -> float:
        return self.sentences / self.median if self.median else 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.generated_tokens / self.median if self.median else 0.0

    @property
    def spread(self) -> float:
        """Relative range across repeats.

        Above roughly 0.2 a point value misleads, which is why both the median
        and every individual timing are reported.
        """
        if len(self.seconds) < MINIMUM_REPEATS_FOR_SPREAD or not self.median:
            return 0.0
        return (max(self.seconds) - min(self.seconds)) / self.median

    def describe(self) -> dict[str, object]:
        return {
            "label": self.label,
            "repeats": len(self.seconds),
            "seconds_each": [round(s, 4) for s in self.seconds],
            "median_seconds": round(self.median, 4),
            "relative_spread": round(self.spread, 4),
            "sentences": self.sentences,
            "generated_tokens": self.generated_tokens,
            "seconds_per_sentence": round(self.per_sentence, 4),
            "sentences_per_second": round(self.sentences_per_second, 4),
            "generated_tokens_per_second": round(self.tokens_per_second, 4),
        }


def time_batch(
    session: TranslationSession,
    texts: Sequence[str],
    target: Direction,
    *,
    label: str,
    repeats: int,
    settings: GenerationSettings | None = None,
) -> Timing:
    """Time one batch ``repeats`` times, discarding the first pass."""
    seconds: list[float] = []
    tokens = 0
    for index in range(repeats + 1):
        start = time.perf_counter()
        results = session.translate(list(texts), target, settings=settings)
        elapsed = time.perf_counter() - start
        if index == 0:
            continue
        seconds.append(elapsed)
        tokens = sum(t.generated_tokens for t in results)
    return Timing(
        label=label,
        seconds=tuple(seconds),
        sentences=len(texts),
        generated_tokens=tokens,
    )


def by_length(session: TranslationSession, texts: Sequence[str]) -> dict[str, list[str]]:
    """Bucket sentences by their tokenized source length."""
    buckets: dict[str, list[str]] = {f"{low}-{high}": [] for low, high in LENGTH_BUCKETS}
    for text in texts:
        length = len(session.tokenizer(text, add_special_tokens=False)["input_ids"])
        for low, high in LENGTH_BUCKETS:
            if low <= length <= high:
                buckets[f"{low}-{high}"].append(text)
                break
    return buckets


def thread_sweep(
    texts: Sequence[str], target: Direction, *, counts: Sequence[int], repeats: int
) -> list[dict[str, object]]:
    """Re-time one batch at several intra-op thread counts.

    The model is reloaded for each count because ``torch.set_num_threads`` after
    a model is built does not reliably change the threads a running graph uses,
    and a sweep that silently measures one thread count four times is worse than
    no sweep.
    """
    rows: list[dict[str, object]] = []
    for count in counts:
        session = TranslationSession.load(
            preparation=CONSERVATIVE,
            settings=GenerationSettings(num_beams=1, max_new_tokens=64),
            threads=count,
        )
        timing = time_batch(session, texts, target, label=f"threads={count}", repeats=repeats)
        rows.append(
            {
                "threads_requested": count,
                "threads_reported": torch.get_num_threads(),
                "cold_load_seconds": round(session.timings.cold_load_seconds, 4),
                **timing.describe(),
            }
        )
        print(f"  threads={count}: {timing.per_sentence:.2f}s/sentence", flush=True)
        del session
    return rows


def measure(
    session: TranslationSession,
    *,
    probe_amharic: list[str],
    probe_oromo: list[str],
    amharic: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Every timed measurement that reuses one loaded session."""
    print("\nper-direction, beam 4")
    directions: list[dict[str, object]] = []
    for target, probes in ((AMH_TO_GAZ, probe_amharic), (GAZ_TO_AMH, probe_oromo)):
        timing = time_batch(session, probes, target, label=target.name, repeats=args.repeats)
        directions.append(timing.describe())
        print(
            f"  {target.name}: {timing.per_sentence:.2f}s/sentence, "
            f"{timing.tokens_per_second:.1f} tok/s, spread {timing.spread:.2f}",
            flush=True,
        )

    print("\ngreedy against beam 4, amh->gaz")
    strategies: list[dict[str, object]] = []
    for beams in (1, 4):
        timing = time_batch(
            session,
            probe_amharic,
            AMH_TO_GAZ,
            label=f"beam{beams}",
            repeats=args.repeats,
            settings=GenerationSettings(num_beams=beams),
        )
        strategies.append({"num_beams": beams, **timing.describe()})
        print(f"  beam{beams}: {timing.per_sentence:.2f}s/sentence", flush=True)

    print("\nbatch size, amh->gaz, greedy")
    batches: list[dict[str, object]] = []
    for size in args.batch_sizes:
        if size > len(probe_amharic):
            continue
        timing = time_batch(
            session,
            probe_amharic[:size],
            AMH_TO_GAZ,
            label=f"batch{size}",
            repeats=args.repeats,
            settings=GenerationSettings(num_beams=1, max_new_tokens=64),
        )
        batches.append({"batch_size": size, **timing.describe()})
        print(f"  batch{size}: {timing.per_sentence:.3f}s/sentence", flush=True)

    print("\nsource length, amh->gaz, greedy")
    lengths: list[dict[str, object]] = []
    for label, texts in by_length(session, amharic[:400]).items():
        sample = texts[:4]
        if not sample:
            continue
        timing = time_batch(
            session,
            sample,
            AMH_TO_GAZ,
            label=f"source_tokens_{label}",
            repeats=1,
            settings=GenerationSettings(num_beams=1),
        )
        lengths.append({"source_token_range": label, "available": len(texts), **timing.describe()})
        print(f"  {label}: {timing.per_sentence:.2f}s/sentence over {len(sample)}", flush=True)

    return (
        {
            "cold_load": session.timings.describe(),
            "by_direction_beam4": directions,
            "by_strategy": strategies,
            "by_batch_size": batches,
            "by_source_length": lengths,
        },
        directions,
    )


def estimate(beam4: dict[str, object]) -> dict[str, object]:
    """Arithmetic over one measured throughput, labelled as arithmetic."""
    measured = beam4["seconds_per_sentence"]
    assert isinstance(measured, (int, float))
    per_sentence = float(measured)
    sentences = (997 + 1012) * 2
    return {
        "derived_from": {
            "label": beam4["label"],
            "seconds_per_sentence": per_sentence,
            "relative_spread": beam4["relative_spread"],
        },
        "flores200_dev_one_direction_seconds": round(997 * per_sentence, 1),
        "flores200_devtest_one_direction_seconds": round(1012 * per_sentence, 1),
        "flores200_both_splits_both_directions_seconds": round(sentences * per_sentence, 1),
        "flores200_both_splits_both_directions_hours": round(sentences * per_sentence / 3600, 2),
        "caveat": (
            "Arithmetic over one measured throughput, not a timed run. The measured "
            "spread applies to every figure here, and a long run on a thermally "
            "limited laptop is slower per sentence than a short one."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentences", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--skip-thread-sweep", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/round05/inference-cost.json"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    dev = load_benchmark(BENCHMARK, direction=AMH_TO_GAZ, split="dev")
    amharic = [e.source for e in dev.examples]
    oromo = [e.reference for e in dev.examples]
    probe_amharic = amharic[WARMUP_SENTENCES : WARMUP_SENTENCES + args.sentences]
    probe_oromo = oromo[WARMUP_SENTENCES : WARMUP_SENTENCES + args.sentences]

    print("loading, cold")
    try:
        session = TranslationSession.load(
            preparation=CONSERVATIVE, settings=GenerationSettings(num_beams=4)
        )
    except ArtifactError as error:
        print(f"blocked: {error}")
        return 1
    cold = session.timings.describe()
    print(
        f"  tokenizer {cold['cold_tokenizer_load_seconds']}s, "
        f"model {cold['cold_model_load_seconds']}s"
    )

    measurements, directions = measure(
        session,
        probe_amharic=probe_amharic,
        probe_oromo=probe_oromo,
        amharic=amharic,
        args=args,
    )
    measurements["peak_resident_mib"] = round(peak_rss_mib(), 1)
    measurements["cpu_count_logical"] = os.cpu_count()
    measurements["torch_threads_default"] = torch.get_num_threads()
    print(f"\npeak resident {measurements['peak_resident_mib']} MiB")

    if not args.skip_thread_sweep:
        print("\nthread sweep, reloading the model for each count")
        del session
        measurements["by_thread_count"] = thread_sweep(
            probe_amharic, AMH_TO_GAZ, counts=args.threads, repeats=1
        )

    estimates = estimate(next(d for d in directions if d["label"] == AMH_TO_GAZ.name))

    payload = {
        "machine": {
            "cpu_count_logical": os.cpu_count(),
            "total_memory_gib": round(_total_memory_gib(), 2),
            "cuda_available": torch.cuda.is_available(),
        },
        "measurements": measurements,
        "estimates": estimates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nfull FLORES-200, both splits, both directions, beam 4: "
        f"{estimates['flores200_both_splits_both_directions_hours']} hours (estimated)"
    )
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
