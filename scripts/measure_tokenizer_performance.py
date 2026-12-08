"""Measure what tokenization actually costs on this machine.

Phase L. Four questions, each answered with a number rather than an opinion:
does batching help, what does constructing a tokenizer cost against using one,
is encoding deterministic, and how much memory does a full pass take.

**The hardware and software are recorded with every figure**, because a
throughput number without them is not a measurement. **Nothing is optimized
ahead of a measurement**: the batching comparison exists to find out whether
batching is worth doing at this corpus size, and the answer is allowed to be no.

Usage::

    uv run python scripts/measure_tokenizer_performance.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.tokenization import performance, pretrained, workbench


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/tokenizer-performance.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    environment = performance.environment()
    print("environment")
    for key, value in environment.items():
        print(f"  {key:30} {value}")

    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)
    sentences = list(bench.whole.amharic)
    nllb, _ = pretrained.load_nllb()

    print(f"\nbatching against a per-sentence loop, {len(sentences)} authorized sentences")
    batching = performance.compare_batching(nllb, sentences)
    print(
        f"  loop    {batching.loop_seconds:7.4f}s  "
        f"{batching.loop_sentences_per_second:9.1f} sentences/s"
    )
    print(
        f"  batched {batching.batched_seconds:7.4f}s  "
        f"{batching.batched_sentences_per_second:9.1f} sentences/s"
    )
    print(
        f"  speedup {batching.speedup:.2f}x  identical_output={batching.identical_output}"
    )

    print("\ntokenizer construction against use")
    cost = performance.initialization_cost(
        "nllb-200", lambda: pretrained.load_nllb()[0], sentences[:256]
    )
    print(
        f"  construct (median of {cost.constructions_timed}): "
        f"{cost.construction_seconds_median:.4f}s"
    )
    print(
        f"  encode {cost.sentences_timed} sentences: "
        f"{cost.encode_seconds_median:.4f}s "
        f"({cost.seconds_per_sentence * 1000:.3f} ms/sentence)"
    )
    print(
        f"  one construction costs as much as "
        f"{cost.encodes_equivalent_to_one_construction:.0f} sentences of encoding"
    )

    print("\ndeterminism")
    determinism = performance.check_determinism(
        "nllb-200", lambda: pretrained.load_nllb()[0], sentences[:512]
    )
    print(f"  digest over {determinism.sentences} sentences: {determinism.digest[:32]}")
    print(f"  identical across {determinism.runs} runs:        {determinism.identical_across_runs}")
    print(f"  identical across fresh instances: {determinism.identical_across_fresh_instances}")

    peak = performance.peak_memory_bytes()
    print(f"\npeak resident memory: {peak / 1_048_576:.1f} MiB (lower bound)")

    payload = {
        "generated_at": generated_at,
        "environment": environment,
        "sample": {
            "sentences": len(sentences),
            "source": "the authorized Amharic sides",
            "content_hash": bench.whole.content_hash,
        },
        "batching": batching.describe(),
        "initialization_cost": cost.describe(),
        "determinism": determinism.describe(),
        "peak_resident_bytes": peak,
        "peak_resident_is_a_lower_bound": (
            "ru_maxrss is the high-water mark of the whole process and never "
            "decreases, so it attributes to this pass only what exceeded every "
            "earlier peak in the same process."
        ),
        "not_optimized_prematurely": (
            "The batching comparison was run to find out whether batching is "
            "worth doing at this corpus size. Any recommendation follows from "
            "the measured speedup, not from the general principle."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
