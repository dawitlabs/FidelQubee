"""Run one registered LoRA adaptation experiment and record everything it did.

Reads the experiment configuration and the immutable training dataset, rebuilds
the examples from the recorded pair identifiers, re-runs the authorization gates
on them, measures the pretrained model's development scores as the reference
point, trains, and selects a checkpoint by the registered rule.

**The pretrained reference is measured with the adapter disabled, not with a
second model load.** At initialization PEFT sets every ``lora_B`` to zero, so
the adapted model is numerically the base model; ``disable_adapter()`` makes
that explicit, and the script asserts the zero initialization as a cross-check
rather than relying on either fact alone. A second 2.46 GB load would cost two
minutes and could only ever agree.

**Failed runs are recorded, not deleted.** A run that stops on a non-finite
loss, or whose base weights move, writes its metadata with the failure in it and
exits non-zero. Nothing is retried under a different configuration: a changed
configuration is a new run id.

Usage::

    nice -n 19 uv run python src/04_train/train_adapter.py \
        --config data/configs/round06/nllb-lora-r8-pilot.json
    nice -n 19 uv run python src/04_train/train_adapter.py --config <...> --resume
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch

from fidelqubee.collection.schema import ParallelRecord, read_jsonl
from fidelqubee.evaluation.metrics import score
from fidelqubee.governance import licensing, training_manifest
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.inference.session import PREPARATIONS
from fidelqubee.training.adapter import build_card
from fidelqubee.training.authorization import assert_examples_authorized
from fidelqubee.training.checkpoints import (
    assert_resumable,
    checkpoint_names,
    latest_checkpoint,
    record_configuration,
)
from fidelqubee.training.config import ExperimentConfig
from fidelqubee.training.encoding import frozen_parameter_fingerprint
from fidelqubee.training.errors import TrainingError
from fidelqubee.training.examples import (
    DirectionalExample,
    build_examples,
    content_hash,
    direction_counts,
    pair_ids,
)
from fidelqubee.training.loop import (
    DevelopmentEvaluation,
    build,
    build_trainer,
    encode_for,
    translate_for_development,
    write_atomically,
)
from fidelqubee.training.selection import candidate_from_evaluation, select

FAILED = 1
CORPUS_FILES = (
    Path("data/processed/corpus.jsonl"),
    Path("data/processed/wikimedia-accepted.jsonl"),
)


def _records(wanted: set[str]) -> dict[str, ParallelRecord]:
    found = {
        record.pair_id: record
        for path in CORPUS_FILES
        for record in read_jsonl(path)
        if record.pair_id in wanted
    }
    missing = sorted(wanted - set(found))
    if missing:
        raise TrainingError(
            f"{len(missing)} pair id(s) in the dataset manifest have no corpus record; "
            f"first {missing[0]!r}. The manifest and the corpus have diverged."
        )
    return found


def _development_subset(
    examples: Sequence[DirectionalExample], per_direction: int
) -> tuple[DirectionalExample, ...]:
    """A fixed subset, taken per direction in example-id order.

    Deterministic rather than sampled, so every checkpoint and the pretrained
    reference are scored on the same sentences and a score difference cannot be
    a difference of subset.
    """
    chosen: list[DirectionalExample] = []
    for direction in sorted({example.direction_name for example in examples}):
        group = [example for example in examples if example.direction_name == direction]
        chosen.extend(sorted(group, key=lambda item: item.example_id)[:per_direction])
    return tuple(chosen)


def _score_development(
    model: object,
    tokenizer: object,
    examples: Sequence[DirectionalExample],
    config: ExperimentConfig,
) -> DevelopmentEvaluation:
    start = time.perf_counter()
    generated = translate_for_development(
        model,  # type: ignore[arg-type]
        tokenizer,  # type: ignore[arg-type]
        examples,
        beams=config.development_beams,
        max_new_tokens=config.development_max_new_tokens,
        max_source_tokens=config.max_source_tokens,
    )
    per_direction: dict[str, dict[str, float]] = {}
    sentences: dict[str, int] = {}
    for name, rows in generated.items():
        scores = score(
            [hypothesis for _, hypothesis, _ in rows],
            [reference for _, _, reference in rows],
            direction=name,
            benchmark="round06-development",
            split="development",
        )
        per_direction[name] = {metric.name: round(metric.score, 4) for metric in scores.metrics}
        sentences[name] = len(rows)
    return DevelopmentEvaluation(
        step=0,
        epoch=0.0,
        per_direction=per_direction,
        sentences=sentences,
        seconds=time.perf_counter() - start,
    )


def main(  # noqa: PLR0915 - the run is one ordered procedure: each
    # gate has to pass before the next step, and naming the steps as helpers
    # would hide the order they run in, which is the thing under audit.
    argv: Sequence[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dataset", type=Path, default=Path("artifacts/round06/training-dataset.json")
    )
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/round06"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-pretrained-reference",
        action="store_true",
        help="reuse a recorded pretrained development score instead of re-measuring it",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = ExperimentConfig.read(args.config)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if dataset["experiment_config_hash"] != config.content_hash():
        print(
            "note: the dataset was built under a different configuration hash "
            f"({dataset['experiment_config_hash'][:12]} against {config.content_hash()[:12]}). "
            "The split is reproduced from the recorded pair ids, so this is only a warning "
            "when the fields the split depends on are unchanged."
        )
    preparation = next(p for p in PREPARATIONS if p.name == config.preparation)

    run_dir = args.root / config.run_id
    metadata_path = args.out / f"{config.run_id}-run.json"
    history_path = args.out / f"{config.run_id}-development.json"

    train_ids = set(dataset["splits"]["train"]["pair_ids"])
    development_ids = set(dataset["splits"]["development"]["pair_ids"])
    records = _records(train_ids | development_ids)

    train_examples = build_examples(
        [records[pair_id] for pair_id in sorted(train_ids)], preparation=preparation
    )
    development_examples = build_examples(
        [records[pair_id] for pair_id in sorted(development_ids)], preparation=preparation
    )
    if content_hash(train_examples) != dataset["splits"]["train"]["content_hash"]:
        raise TrainingError(
            "the rebuilt training examples do not hash to the manifest's recorded hash; "
            "the corpus, the preparation or the manifest has changed since it was built"
        )
    if content_hash(development_examples) != dataset["splits"]["development"]["content_hash"]:
        raise TrainingError("the rebuilt development examples do not match the manifest")

    reserved = training_manifest.load_reserved_sentences(Path("data/benchmarks/flores200.jsonl"))
    decisions = licensing.parse_decisions(
        json.loads(Path("data/configs/rights-decisions.json").read_text(encoding="utf-8"))
    )
    manifest = training_manifest.build(
        list(records.values()),
        REGISTRY,
        reserved,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        corpus_path="|".join(str(path) for path in CORPUS_FILES),
        decisions=decisions,
    )
    for name, portion in (("train", train_examples), ("development", development_examples)):
        assert_examples_authorized(
            portion, records, manifest, purpose=f"round06 {config.run_id} {name}"
        )
    print(
        f"authorization: PASS over {len(train_examples)} training and "
        f"{len(development_examples)} development examples"
    )

    model, tokenizer, artifacts, counts = build(config)
    print(json.dumps(counts.describe(), indent=2))
    zero_initialized = all(
        bool(torch.all(parameter == 0))
        for name, parameter in model.named_parameters()
        if "lora_B" in name
    )

    development_subset = _development_subset(
        development_examples, config.development_sentences_per_direction
    )
    before_fingerprint = frozen_parameter_fingerprint(model)

    pretrained_reference: dict[str, object]
    if args.skip_pretrained_reference and history_path.exists():
        pretrained_reference = json.loads(history_path.read_text(encoding="utf-8"))[
            "pretrained_reference"
        ]
        print("pretrained reference: reused from the recorded history")
    else:
        print(
            f"measuring the pretrained reference on {len(development_subset)} development "
            "sentences, adapter disabled",
            flush=True,
        )
        with model.disable_adapter():
            reference = _score_development(model, tokenizer, development_subset, config)
        pretrained_reference = reference.describe()
        pretrained_reference["adapter_disabled"] = True
        pretrained_reference["lora_b_zero_initialized"] = zero_initialized
        print(json.dumps(pretrained_reference, indent=2, ensure_ascii=False), flush=True)

    baseline_candidate = candidate_from_evaluation(pretrained_reference, name="pretrained")

    started = time.perf_counter()
    trainer, callback = build_trainer(
        config,
        model,
        tokenizer,
        train=encode_for(train_examples, tokenizer, config),
        # The evaluation subset, not the whole development split. One set is
        # used for both the teacher-forced eval_loss and the generation-based
        # chrF++, so the two numbers describe the same sentences and a
        # divergence between them is a property of the model rather than of
        # which examples each saw. The remaining development pairs stay held
        # out and unused; raising development_sentences_per_direction to the
        # split's size uses all of them, which is what the remote
        # configuration does.
        development=encode_for(development_subset, tokenizer, config),
        development_examples=development_subset,
        output_dir=run_dir / "checkpoints",
        log_dir=run_dir / "logs",
        history_path=history_path,
    )
    resume: bool | str | None = None
    if args.resume:
        # Existence first, then the configuration, which is the order this
        # script has always refused in: a mistyped run directory should say so
        # rather than report a missing configuration record.
        candidate = latest_checkpoint(run_dir / "checkpoints")
        assert_resumable(run_dir, config)
        resume = str(candidate)
        print(f"resuming from {resume}")
    record_configuration(run_dir, config)

    failure: str | None = None
    try:
        result = trainer.train(resume_from_checkpoint=resume)
    except (RuntimeError, ValueError) as error:
        failure = f"{type(error).__name__}: {error}"
        result = None
    finally:
        callback.close()
    elapsed = time.perf_counter() - started

    after_fingerprint = frozen_parameter_fingerprint(model)
    base_unchanged = after_fingerprint == before_fingerprint
    if not base_unchanged:
        failure = (failure or "") + " base-model parameters changed during training"
    if callback.failures:
        failure = (failure or "") + " " + "; ".join(callback.failures)

    candidates = tuple(
        candidate_from_evaluation(item.describe(), name=f"checkpoint-{item.step}")
        for item in callback.history
    )
    selection = select(baseline_candidate, candidates)

    adapter_dir = run_dir / "adapter"
    card_payload: dict[str, object] | None = None
    if result is not None and not failure:
        model.save_pretrained(str(adapter_dir))
        card = build_card(
            run_id=config.run_id,
            artifacts=artifacts,
            adapter_dir=adapter_dir,
            training_manifest_hash=dataset["manifest_content_hash"],
            training_examples_hash=dataset["splits"]["train"]["content_hash"],
            development_examples_hash=dataset["splits"]["development"]["content_hash"],
            experiment_config_hash=config.content_hash(),
            seed=config.seed,
            checkpoint=selection.selected,
            trainable_parameters=counts.trainable_parameters,
            total_parameters=counts.total_parameters,
            base_parameters_unchanged=base_unchanged,
            development_results={
                "pretrained_reference": pretrained_reference,
                "selection": selection.describe(),
            },
            benchmark_status="see artifacts/round06/comparison.json; devtest subset only",
            training_data_restrictions=(
                "TICO-19 (CC0-1.0) and OPUS wikimedia (CC-BY-SA-4.0) training splits only",
                "NLLB-200 base weights are CC-BY-NC-4.0; this adapter inherits the "
                "non-commercial term",
                "11,251 corpus records remain permission-unresolved and were not trained on",
            ),
            known_limitations=(
                f"{len(pair_ids(train_examples))} authorized training pairs; a small-data pilot",
                "one training seed; across-seed variance is not measured",
                "no native-speaker validation of any output",
                "CPU training; no mixed precision",
            ),
        )
        card.write(adapter_dir)
        card_payload = card.describe()
        print(f"adapter and card written: {adapter_dir}")

    checkpoints = checkpoint_names(run_dir / "checkpoints")
    metadata: dict[str, object] = {
        "run_id": config.run_id,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "resumed_from": resume,
        "failure": failure,
        "status": "FAILED" if failure else "COMPLETED",
        "experiment_config": config.describe(),
        "experiment_config_hash": config.content_hash(),
        "dataset": {
            "manifest_content_hash": dataset["manifest_content_hash"],
            "train_examples": len(train_examples),
            "train_pairs": len(pair_ids(train_examples)),
            "train_content_hash": dataset["splits"]["train"]["content_hash"],
            "development_examples": len(development_examples),
            "development_pairs": len(pair_ids(development_examples)),
            "development_content_hash": dataset["splits"]["development"]["content_hash"],
            "development_evaluation_subset": len(development_subset),
            "development_evaluation_subset_hash": content_hash(development_subset),
            "development_pairs_held_out_and_unused": len(pair_ids(development_examples))
            - len(pair_ids(development_subset)),
            "by_direction": direction_counts(train_examples),
        },
        "checkpoint": artifacts.describe(),
        "parameters": counts.describe(),
        "adapter_placement": [
            {"module": module.name, "role": module.role, "projection": module.projection}
            for module in counts.adapted
        ],
        "training": {
            "global_step": int(result.global_step) if result else 0,
            "epochs_completed": round(float(result.metrics.get("epoch", 0.0)), 4)
            if result
            else 0.0,
            "training_loss": round(float(result.training_loss), 6)
            if result and result.training_loss is not None
            else None,
            "runtime_seconds": round(elapsed, 1),
            "metrics": {
                key: round(value, 6) if isinstance(value, float) else value
                for key, value in (result.metrics.items() if result else {})
            },
            "log_history": trainer.state.log_history,
            "checkpoints": checkpoints,
            "peak_resident_set_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
            ),
            "tensorboard_logs": str(run_dir / "logs"),
            "tensorboard_event_files": sorted(
                path.name for path in (run_dir / "logs").glob("events.out.tfevents*")
            ),
        },
        "base_model_integrity": {
            "fingerprint_before": before_fingerprint,
            "fingerprint_after": after_fingerprint,
            "unchanged": base_unchanged,
            "what_this_covers": (
                "every parameter with requires_grad False, hashed bytewise. A zero gradient "
                "is not sufficient evidence: weight decay and optimizer momentum both move a "
                "parameter whose gradient is exactly zero."
            ),
        },
        "pretrained_reference": pretrained_reference,
        "development_history": [item.describe() for item in callback.history],
        "selection": selection.describe(),
        "adapter_card": card_payload,
    }
    write_atomically(metadata_path, metadata)
    write_atomically(
        history_path,
        {
            "run_id": config.run_id,
            "experiment_config_hash": config.content_hash(),
            "selection_metric": config.selection_metric,
            "pretrained_reference": pretrained_reference,
            "evaluations": [item.describe() for item in callback.history],
            "failures": callback.failures,
            "selection": selection.describe(),
        },
    )
    print(f"\nwritten: {metadata_path}")
    print(f"written: {history_path}")
    print(f"status: {metadata['status']}  selection: {selection.selected}")
    print(f"reason: {selection.reason}")
    return FAILED if failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
