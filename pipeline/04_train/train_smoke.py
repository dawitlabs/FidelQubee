"""Bounded mechanical training tests, in three stages, each gating the next.

Stage 1 is a tiny synthetic model: the loss, the gradient, the optimizer step
and a checkpoint round-trip, in seconds, with nothing downloaded. It answers
whether the plumbing is connected.

Stage 2 is the real 600M checkpoint on a small authorized batch in both
directions. It answers whether the adapter receives gradients on the actual
model, whether the base weights stay bit-identical through an optimizer step,
and what one step costs in time and resident memory.

Stage 3 is a real-data pilot of a few optimizer steps with a development
evaluation, a checkpoint save, an adapter reload and a prediction-consistency
check. It answers whether the artifact a run produces reproduces the model that
produced it.

**Loss falling on a handful of steps is not generalization.** Every stage here
measures mechanism. Stage 3's loss movement over two steps on eight examples
says the optimizer is connected to the parameters; it says nothing whatever
about translation quality, and this script never claims otherwise.

Usage::

    uv run python pipeline/04_train/train_smoke.py --stage 1
    nice -n 19 uv run python pipeline/04_train/train_smoke.py --stage 2
    nice -n 19 uv run python pipeline/04_train/train_smoke.py --stage 3
    nice -n 19 uv run python pipeline/04_train/train_smoke.py --stage all
"""

from __future__ import annotations

import argparse
import json
import resource
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fidelqubee.training.examples import DirectionalExample
from pathlib import Path

BLOCKED = 1


BOTH_DIRECTIONS = 2
"""A bidirectional batch has to carry two directions, not one."""


def _peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def stage_one() -> dict[str, object]:
    """Tiny synthetic mBART through a real Seq2SeqTrainer."""
    import torch  # noqa: PLC0415

    from fidelqubee.models.parameter_efficient import exercise_trainer, tiny_model  # noqa: PLC0415

    start = time.perf_counter()
    integration = exercise_trainer(vocabulary_size=40, first_new_row=38, steps=4)

    # Loss must actually fall on a memorization task, or the optimizer is not
    # connected to the loss at all. Four steps on eight examples; the claim is
    # mechanical and nothing else.
    model = tiny_model(40)
    ids = torch.tensor([[10, 11, 12, 2]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    losses: list[float] = []
    for _ in range(8):
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
        losses.append(float(output.loss.detach()))
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return {
        "stage": 1,
        "what_this_is": "tiny synthetic model, deterministic fixtures, mechanism only",
        "trainer_integration": integration.describe(),
        "memorization_losses": [round(value, 4) for value in losses],
        "loss_fell": losses[-1] < losses[0],
        "generalization_demonstrated": False,
        "seconds": round(time.perf_counter() - start, 2),
        "passed": integration.integrates and losses[-1] < losses[0],
    }


def _stage_number(record: Mapping[str, object]) -> int:
    value = record["stage"]
    return int(value) if isinstance(value, int | float | str) else 0


def _authorized_examples(limit: int) -> tuple[DirectionalExample, ...]:
    """A few real authorized examples, both directions, pair ids preserved."""
    from fidelqubee.collection.schema import read_jsonl  # noqa: PLC0415
    from fidelqubee.training.examples import build_examples  # noqa: PLC0415

    dataset = json.loads(
        Path("artifacts/round06/training-dataset.json").read_text(encoding="utf-8")
    )
    wanted = set(dataset["splits"]["train"]["pair_ids"][: max(1, limit // 2)])
    records = [
        record
        for path in (
            Path("data/processed/corpus.jsonl"),
            Path("data/processed/wikimedia-accepted.jsonl"),
        )
        for record in read_jsonl(path)
        if record.pair_id in wanted
    ]
    return build_examples(records)[:limit]


def stage_two(threads: int) -> dict[str, object]:
    """The real checkpoint, a small authorized batch, both directions."""
    import torch  # noqa: PLC0415

    from fidelqubee.training.config import ExperimentConfig  # noqa: PLC0415
    from fidelqubee.training.encoding import LABEL_PAD, encode  # noqa: PLC0415
    from fidelqubee.training.loop import build, collator, gradient_evidence  # noqa: PLC0415

    start = time.perf_counter()
    config = ExperimentConfig(run_id="smoke-stage-2", threads=threads)
    examples = _authorized_examples(8)
    model, tokenizer, artifacts, counts = build(config)
    encoded = encode(
        examples,
        tokenizer,
        max_source_tokens=config.max_source_tokens,
        max_target_tokens=config.max_target_tokens,
    )
    directions = sorted({item.direction_name for item in encoded})
    batch = collator(tokenizer, model)([item.features() for item in encoded])
    evidence = gradient_evidence(model, dict(batch), learning_rate=config.learning_rate)

    decoder_inputs = model.get_base_model().prepare_inputs_for_generation  # existence probe
    return {
        "stage": 2,
        "what_this_is": "real pretrained checkpoint, real authorized text, mechanism only",
        "model": artifacts.repo_id,
        "revision": artifacts.revision,
        "examples": len(encoded),
        "directions_in_the_batch": directions,
        "both_directions_present": len(directions) == BOTH_DIRECTIONS,
        "padded_shape": [int(value) for value in batch["input_ids"].shape],
        "label_pad_positions": int((batch["labels"] == LABEL_PAD).sum()),
        "parameters": counts.describe(),
        "gradient_evidence": evidence.describe(),
        "generation_path_present": callable(decoder_inputs),
        "peak_resident_set_mib": _peak_rss_mib(),
        "torch_threads": torch.get_num_threads(),
        "seconds": round(time.perf_counter() - start, 2),
        "passed": evidence.demonstrates_adaptation and len(directions) == BOTH_DIRECTIONS,
    }


def stage_three(threads: int) -> dict[str, object]:
    """A bounded real-data pilot: train, evaluate, save, reload, compare."""
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    from fidelqubee.training.adapter import AdapterError, assert_compatible, build_card  # noqa: PLC0415
    from fidelqubee.training.checkpoints import checkpoint_names  # noqa: PLC0415
    from fidelqubee.training.config import ExperimentConfig  # noqa: PLC0415
    from fidelqubee.training.examples import content_hash  # noqa: PLC0415
    from fidelqubee.training.loop import (  # noqa: PLC0415
        build,
        build_trainer,
        encode_for,
        load_base,
        translate_for_development,
    )

    start = time.perf_counter()
    config = ExperimentConfig(
        run_id="smoke-stage-3",
        threads=threads,
        epochs=1.0,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        development_sentences_per_direction=1,
        development_beams=1,
        development_max_new_tokens=24,
        max_source_tokens=48,
        max_target_tokens=48,
    )
    examples = _authorized_examples(8)
    development = examples[:2]
    model, tokenizer, artifacts, counts = build(config)

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        trainer, callback = build_trainer(
            config,
            model,
            tokenizer,
            train=encode_for(examples, tokenizer, config),
            development=encode_for(development, tokenizer, config),
            development_examples=development,
            output_dir=root / "checkpoints",
            log_dir=root / "logs",
            history_path=root / "development.json",
        )
        result = trainer.train()
        callback.close()
        checkpoints = checkpoint_names(root / "checkpoints")

        before = translate_for_development(
            model,
            tokenizer,
            development,
            beams=1,
            max_new_tokens=config.development_max_new_tokens,
            max_source_tokens=config.max_source_tokens,
        )
        adapter_dir = root / "adapter"
        model.save_pretrained(str(adapter_dir))
        card = build_card(
            run_id=config.run_id,
            artifacts=artifacts,
            adapter_dir=adapter_dir,
            training_manifest_hash="smoke",
            training_examples_hash=content_hash(examples),
            development_examples_hash=content_hash(development),
            experiment_config_hash=config.content_hash(),
            seed=config.seed,
            checkpoint=checkpoints[-1] if checkpoints else "none",
            trainable_parameters=counts.trainable_parameters,
            total_parameters=counts.total_parameters,
            base_parameters_unchanged=True,
            development_results={},
            benchmark_status="smoke test; not evaluated",
            training_data_restrictions=("smoke test over authorized records only",),
            known_limitations=("two optimizer steps; no quality claim",),
        )
        card.write(adapter_dir)
        assert_compatible(card, artifacts)

        reloaded = PeftModel.from_pretrained(load_base(artifacts), str(adapter_dir))
        after = translate_for_development(
            reloaded,
            tokenizer,
            development,
            beams=1,
            max_new_tokens=config.development_max_new_tokens,
            max_source_tokens=config.max_source_tokens,
        )
        consistent = before == after

        mismatched = replace(card, base_revision="0" * 40)
        try:
            assert_compatible(mismatched, artifacts)
        except AdapterError as error:
            refusal = str(error)[:160]
        else:
            refusal = ""

        tensorboard_events = sorted(p.name for p in (root / "logs").glob("events.out.tfevents*"))
        history = json.loads((root / "development.json").read_text(encoding="utf-8"))

    return {
        "stage": 3,
        "what_this_is": "bounded real-data pilot; two optimizer steps, no quality claim",
        "global_step": int(result.global_step),
        "training_loss": round(float(result.training_loss), 6),
        "training_loss_is_finite": bool(result.training_loss == result.training_loss),
        "checkpoints_written": checkpoints,
        "development_evaluations": len(history["evaluations"]),
        "development_scores": [item["per_direction"] for item in history["evaluations"]],
        "tensorboard_event_files": tensorboard_events,
        "adapter_reload_predictions_identical": consistent,
        "incompatible_base_refused": bool(refusal),
        "refusal_message": refusal,
        "peak_resident_set_mib": _peak_rss_mib(),
        "torch_threads": torch.get_num_threads(),
        "seconds": round(time.perf_counter() - start, 2),
        "passed": bool(
            result.global_step > 0
            and checkpoints
            and consistent
            and refusal
            and tensorboard_events
            and len(history["evaluations"]) > 0
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("artifacts/round06/smoke-tests.json"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    wanted = ["1", "2", "3"] if args.stage == "all" else [args.stage]
    results: list[dict[str, object]] = []
    for stage in wanted:
        print(f"--- stage {stage} ---", flush=True)
        if stage == "1":
            result = stage_one()
        elif stage == "2":
            result = stage_two(args.threads)
        else:
            result = stage_three(args.threads)
        results.append(result)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        if not result["passed"]:
            print(f"stage {stage} FAILED; later stages not attempted")
            break

    existing: list[dict[str, object]] = []
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))["stages"]
        except (json.JSONDecodeError, KeyError):
            existing = []
    kept = [item for item in existing if item["stage"] not in {r["stage"] for r in results}]
    payload = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stages": sorted([*kept, *results], key=_stage_number),
        "gating": "each stage must pass before the next is attempted",
        "what_a_passing_suite_does_not_show": (
            "generalization. Every stage measures mechanism on at most eight examples."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0 if all(result["passed"] for result in results) else BLOCKED


if __name__ == "__main__":
    raise SystemExit(main())
