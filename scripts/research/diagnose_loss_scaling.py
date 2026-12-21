"""Account for the training loss: what it should be, and what the Trainer reports.

Round 06's first pilot logged a training loss rising from 12.09 to 15.45 while
its learning-rate schedule decayed, on a checkpoint whose generation was healthy
(development chrF++ 34.4293 and 23.1504). Two measurements in this script
explain it, and the second is the one that mattered.

**Part one: what the loss should be.** The pretrained model's teacher-forced
cross-entropy on the authorized corpus, one example at a time with no padding,
beside the same measurement on FLORES-200 dev. If corpus targets were wildly
out of distribution, a high loss would be data and not a defect.

**Part two: what the Trainer reports.** The same model, collator and examples
trained for one epoch at a fixed effective batch, with the batch split between
micro-batch size and gradient accumulation steps four different ways. The loss
cannot depend on that split. If it does, the factor rides on the gradient too
and the effective learning rate is wrong by that factor.

``--scaled`` repeats part two with :func:`scale_loss_for_accumulation` applied,
which is the fix's own negative control: the same grid must come out flat.

Usage::

    nice -n 19 uv run python scripts/research/diagnose_loss_scaling.py
    nice -n 19 uv run python scripts/research/diagnose_loss_scaling.py --scaled
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.evaluation.runner import load_benchmark
from fidelqubee.inference.artifacts import resolve
from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH
from fidelqubee.tokenization.pretrained import load_nllb
from fidelqubee.training.config import ExperimentConfig
from fidelqubee.training.examples import DirectionalExample, build_examples
from fidelqubee.training.loop import (
    build,
    build_trainer,
    encode_for,
    scale_loss_for_accumulation,
)

DATASET = Path("artifacts/round06/training-dataset.json")
BENCHMARK = Path("data/benchmarks/flores200.jsonl")
CORPUS_FILES = (
    Path("data/processed/corpus.jsonl"),
    Path("data/processed/wikimedia-accepted.jsonl"),
)
OUT = Path("artifacts/round06/loss-accounting.json")

GRID = ((8, 1), (4, 2), (2, 4), (1, 8))
"""Four ways to reach an effective batch of 8. The loss must not notice."""

INVARIANCE_TOLERANCE = 0.10
"""How close the grid must be to call the loss independent of the split.

Not 1%, which was the first guess and is wrong for real data. Measured with the
fix applied, on eight real corpus sentences of very different lengths: ratios
1.0000, 1.0241, 1.0714, 1.0552. ``num_items_in_batch`` is counted per
micro-batch, so a batch of 1 and a batch of 8 pad differently and the
normalization differs with them; the residual is padding, not the defect.

10% separates the two cases without pretending to a precision that is not
there: the defect is a whole factor of the accumulation steps, measured at
8.4415 across this grid, and the residual is 7%.
"""

SAMPLE = 6
"""Examples per direction in part one. Each is a separate forward pass on a
615M-parameter model on four CPU cores, so this is a measurement of the loss
scale, not a corpus statistic."""


def authorized_examples(limit: int | None = None) -> list[DirectionalExample]:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    wanted = set(dataset["splits"]["train"]["pair_ids"])
    records = [
        record for path in CORPUS_FILES for record in read_jsonl(path) if record.pair_id in wanted
    ]
    examples = build_examples(records)
    return list(examples[:limit] if limit else examples)


def teacher_forced(
    model: object, tokenizer: object, rows: Sequence[tuple[str, str, str]]
) -> dict[str, dict[str, float]]:
    """Per-direction mean cross-entropy, one example per forward pass."""
    collected: dict[str, list[tuple[float, int]]] = {}
    for direction_name, source, target in rows:
        source_language, target_language = direction_name.split("->")
        tokenizer.src_lang = source_language  # type: ignore[attr-defined]
        tokenizer.tgt_lang = target_language  # type: ignore[attr-defined]
        encoded = tokenizer(  # type: ignore[operator]
            source, return_tensors="pt", truncation=True, max_length=256
        )
        labels = tokenizer(  # type: ignore[operator]
            text_target=target, return_tensors="pt", truncation=True, max_length=256
        )
        with torch.no_grad():
            output = model(**encoded, labels=labels["input_ids"])  # type: ignore[operator]
        collected.setdefault(direction_name, []).append(
            (float(output.loss), int(labels["input_ids"].shape[1]))
        )
    report: dict[str, dict[str, float]] = {}
    for name, rows_for_direction in sorted(collected.items()):
        losses = [value for value, _ in rows_for_direction]
        report[name] = {
            "examples": len(losses),
            "mean_cross_entropy": round(sum(losses) / len(losses), 4),
            "min": round(min(losses), 4),
            "max": round(max(losses), 4),
            "mean_target_tokens": round(
                sum(tokens for _, tokens in rows_for_direction) / len(rows_for_direction), 1
            ),
        }
    return report


def accumulation_grid(
    examples: Sequence[DirectionalExample], *, scaled: bool, threads: int
) -> dict[str, object]:
    """Logged training loss for each batch-and-accumulation split."""
    measured: dict[str, float] = {}
    accepts: dict[str, bool] = {}
    for batch, accumulation in GRID:
        config = ExperimentConfig(
            run_id=f"loss-accounting-{batch}x{accumulation}",
            threads=threads,
            epochs=1.0,
            per_device_train_batch_size=batch,
            gradient_accumulation_steps=accumulation,
            development_sentences_per_direction=1,
            development_beams=1,
            development_max_new_tokens=8,
            max_source_tokens=64,
            max_target_tokens=64,
            group_by_length=False,
        )
        model, tokenizer, _, _ = build(config)
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            trainer, _ = build_trainer(
                config,
                model,
                tokenizer,
                train=encode_for(examples, tokenizer, config),
                development=(),
                development_examples=(),
                output_dir=root / "checkpoints",
                log_dir=root / "logs",
                history_path=root / "development.json",
            )
            if not scaled:
                # build_trainer applies the fix, so the unscaled arm has to put
                # the Trainer's own default back to measure the defect.
                trainer.loss_is_scaled_for_ga = None
            else:
                scale_loss_for_accumulation(trainer)
            accepts[f"{batch}x{accumulation}"] = bool(trainer.model_accepts_loss_kwargs)
            outcome = trainer.train()
        measured[f"{batch}x{accumulation}"] = round(float(outcome.training_loss), 4)
        print(
            f"  batch {batch} x accumulation {accumulation}: "
            f"train_loss {measured[f'{batch}x{accumulation}']}",
            flush=True,
        )
    reference = measured[f"{GRID[0][0]}x{GRID[0][1]}"]
    return {
        "effective_batch": GRID[0][0] * GRID[0][1],
        "loss_is_scaled_for_ga": False if scaled else None,
        "model_accepts_loss_kwargs": accepts,
        "logged_training_loss": measured,
        "ratio_to_accumulation_1": {
            key: round(value / reference, 4) for key, value in measured.items()
        },
        "tolerance": INVARIANCE_TOLERANCE,
        "invariant_within_tolerance": all(
            abs(value / reference - 1.0) < INVARIANCE_TOLERANCE for value in measured.values()
        ),
        "largest_deviation_from_one": round(
            max(abs(value / reference - 1.0) for value in measured.values()), 4
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--scaled",
        action="store_true",
        help="apply the fix, so the grid must come out flat",
    )
    parser.add_argument("--skip-cross-entropy", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    examples = authorized_examples()
    payload: dict[str, object] = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "round": 6,
        "question": (
            "the first pilot's training loss rose from 12.09 to 15.45 while its "
            "learning rate decayed, on a checkpoint whose generation was healthy"
        ),
    }

    if not args.skip_cross_entropy:
        from transformers import AutoModelForSeq2SeqLM  # noqa: PLC0415

        torch.set_num_threads(args.threads)
        artifacts = resolve()
        tokenizer, _ = load_nllb()
        model = AutoModelForSeq2SeqLM.from_pretrained(artifacts.snapshot).eval()
        print("part one: pretrained teacher-forced cross-entropy", flush=True)
        by_direction: dict[str, list[DirectionalExample]] = {}
        for example in examples:
            by_direction.setdefault(example.direction.name, []).append(example)
        corpus_rows = [
            (name, item.source, item.target)
            for name, group in sorted(by_direction.items())
            for item in group[:SAMPLE]
        ]
        corpus = teacher_forced(model, tokenizer, corpus_rows)
        flores: dict[str, dict[str, float]] = {}
        for direction in (AMH_TO_GAZ, GAZ_TO_AMH):
            bench = load_benchmark(BENCHMARK, direction=direction, split="dev", limit=SAMPLE)
            flores.update(
                teacher_forced(
                    model,
                    tokenizer,
                    [(direction.name, e.source, e.reference) for e in bench.examples],
                )
            )
        payload["pretrained_cross_entropy"] = {
            "what_this_is": (
                "teacher-forced cross-entropy of the frozen checkpoint, one example "
                "per forward pass with no padding. It is the number a correctly "
                "normalized training loss starts from."
            ),
            "authorized_corpus": corpus,
            "flores200_dev": flores,
            "reading": (
                "corpus targets are only slightly harder than FLORES's professional "
                "translations, which is the expected relationship. Neither is near 12."
            ),
        }
        del model

    print("part two: the accumulation grid", flush=True)
    payload["accumulation_grid"] = accumulation_grid(
        examples[:8], scaled=args.scaled, threads=args.threads
    )
    payload["mechanism"] = {
        "transformers_version": "5.26.0",
        "trainer_py_518": (
            "model_accepts_loss_kwargs is set from the presence of **kwargs in the "
            "unwrapped model's forward signature alone"
        ),
        "trainer_py_2152": (
            "loss_is_scaled_for_ga is then inferred True, so the loss is NOT divided "
            "by the gradient accumulation steps"
        ),
        "measured_contradiction": (
            "the normalization by num_items_in_batch is applied per micro-batch, not "
            "over the accumulation window, so the division is still needed"
        ),
        "consequence": (
            "the effective learning rate is the registered one multiplied by the "
            "accumulation steps: 4e-4 against a registered 1e-4 in the first pilot"
        ),
        "fix": "fidelqubee.training.loop.scale_loss_for_accumulation",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    grid = payload["accumulation_grid"]
    if isinstance(grid, dict):
        print(f"ratios: {grid['ratio_to_accumulation_1']}")
        print(
            f"invariant within {grid['tolerance']:.0%}: "
            f"{grid['invariant_within_tolerance']} "
            f"(largest deviation {grid['largest_deviation_from_one']:+.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
