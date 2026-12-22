"""Freeze Round 06's experimental protocol before any adapted model is scored.

Written and committed *before* training, because a protocol registered after a
result is a description of that result. Everything a later reader would need in
order to say whether the reported comparison was the one planned is here: the
metrics, the three manifest checksums, the checkpoint and tokenizer revisions,
the normalization and generation configurations, the seeds, the compute budget,
the model-selection rule, the early-stopping rule, the failure criteria, and the
statistical method.

Two registrations are deliberately narrow.

**The final test set is the FLORES-200 devtest subset Round 05 already scored**,
the first 40 example ids per direction in sorted order. That subset is the only
one on which a *paired* baseline-versus-adapted comparison is affordable on this
machine, because the baseline predictions exist and the adapted ones cost about
twenty minutes rather than seven hours. Its 40 ids have already been inspected,
so it is registered as a comparison set and explicitly not as a selection set.

**The 972-example complement is registered now and not evaluated.** Its content
hash is recorded so that a later round can score it and the reader can confirm
it is the same set. Its outputs have never been inspected by anyone on this
project, which is the property that makes it worth keeping.

Usage::

    uv run python src/04_train/register_experiment.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.evaluation.metrics import (
    CHRF_CHAR_ORDER,
    CHRF_PLUS_WORD_ORDER,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    SPBLEU_TOKENIZER,
)
from fidelqubee.evaluation.runner import load_benchmark
from fidelqubee.inference.artifacts import LICENSE, REPO_ID, REVISION
from fidelqubee.inference.session import DIRECTIONS, PREPARATIONS, GenerationSettings
from fidelqubee.training.config import ExperimentConfig
from fidelqubee.training.selection import PRETRAINED, REGRESSION_TOLERANCE

BASELINE_SUBSET = 40
"""The devtest examples Round 05 scored, and the only ones scored again here."""

FINAL_GENERATION = GenerationSettings(num_beams=2, max_new_tokens=128)
"""Identical to Round 05's baseline run, so the comparison is paired on settings
as well as on examples. Changing it would make the existing baseline predictions
unusable and the comparison a two-variable one."""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument(
        "--dataset", type=Path, default=Path("artifacts/round06/training-dataset.json")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("data/configs/round06/nllb-lora-r8.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round06/experiment-registration.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = (
        ExperimentConfig.read(args.config)
        if args.config.exists()
        else ExperimentConfig(run_id="round06-nllb-lora-r8")
    )
    config.write(args.config)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    preparation = next(p for p in PREPARATIONS if p.name == config.preparation)

    benchmarks: dict[str, dict[str, dict[str, object]]] = {}
    subsets: dict[str, tuple[int, str]] = {}
    complements: dict[str, tuple[int, str]] = {}
    for direction in DIRECTIONS:
        full = load_benchmark(args.benchmarks, direction=direction, split="devtest")
        scored = load_benchmark(
            args.benchmarks, direction=direction, split="devtest", limit=BASELINE_SUBSET
        )
        uninspected = load_benchmark(
            args.benchmarks, direction=direction, split="devtest", offset=BASELINE_SUBSET
        )
        development = load_benchmark(args.benchmarks, direction=direction, split="dev")
        benchmarks[direction.name] = {
            "devtest_full": full.describe(),
            "devtest_comparison_subset": {
                **scored.describe(),
                "role": "the paired baseline-versus-adapted comparison",
                "already_inspected": True,
                "may_not_be_used_for": "model selection, decoding choice, normalization choice",
                "first_and_last_example_id": [
                    scored.examples[0].example_id,
                    scored.examples[-1].example_id,
                ],
            },
            "devtest_uninspected_complement": {
                **uninspected.describe(),
                "role": "secondary diagnostic, registered and not evaluated in this round",
                "already_inspected": False,
                "blocker": "CPU-only generation; see artifacts/round05/inference-cost.json",
            },
            "flores200_dev_full": development.describe(),
        }
        subsets[direction.name] = (len(scored.examples), scored.content_sha256)
        complements[direction.name] = (
            len(uninspected.examples),
            uninspected.content_sha256,
        )

    payload: dict[str, object] = {
        "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "round": 6,
        "registered_before": (
            "any adapted-model final-test score existed. The commit that adds this file "
            "precedes the commit that adds artifacts/round06/comparison.json."
        ),
        "metrics": {
            "primary": {
                "name": "chrF++",
                "char_order": CHRF_CHAR_ORDER,
                "word_order": CHRF_PLUS_WORD_ORDER,
                "reported_per_direction": True,
                "never_compared_across_directions": (
                    "chrF++ counts character n-grams, so its scale depends on the reference "
                    "language's character statistics. Amharic and Afaan Oromoo references are "
                    "in different scripts and their chrF++ values are not on one scale."
                ),
            },
            "secondary": [
                {"name": "BLEU", "tokenizer": "13a"},
                {"name": "spBLEU", "tokenizer": SPBLEU_TOKENIZER, "not_comparable_to": "BLEU 13a"},
                {"name": "chrF", "word_order": 0},
            ],
        },
        "checksums": {
            "training_manifest_content_hash": dataset["manifest_content_hash"],
            "training_examples_content_hash": dataset["splits"]["train"]["content_hash"],
            "development_examples_content_hash": dataset["splits"]["development"]["content_hash"],
            "all_directional_examples_content_hash": dataset["directional_examples"][
                "content_hash"
            ],
            "experiment_config_hash": config.content_hash(),
            "final_test_content_hashes": {name: digest for name, (_, digest) in subsets.items()},
        },
        "checkpoint": {
            "model": REPO_ID,
            "revision": REVISION,
            "tokenizer_revision": REVISION,
            "tokenizer_revision_note": "the tokenizer ships in the model repository",
            "license": LICENSE,
        },
        "normalization": {
            "source": preparation.describe(),
            "target": dataset["target_preparation"],
            "references": "never modified",
        },
        "generation": {
            "final_test": FINAL_GENERATION.describe(),
            "final_test_identical_for_both_models": True,
            "development": {
                "num_beams": config.development_beams,
                "max_new_tokens": config.development_max_new_tokens,
                "sentences_per_direction": config.development_sentences_per_direction,
                "direction_homogeneous_batches": True,
                "why_cheaper_than_final": (
                    "greedy and a 32-sentence subset per direction, because a development "
                    "evaluation runs once per epoch and generation is the dominant cost on CPU"
                ),
            },
        },
        "seeds": {
            "training": config.seed,
            "data_order": config.seed,
            "split": config.seed,
            "bootstrap": DEFAULT_SEED,
            "single_seed_limitation": (
                "one training seed. Variance across seeds is not measured, so a difference "
                "of a point or two between configurations cannot be attributed to the "
                "configuration."
            ),
        },
        "budget": {
            "initial_epochs": config.epochs,
            "maximum_epochs": config.max_epochs,
            "planned_runs": 1,
            "additional_controlled_candidate": "only if the first run completes within budget",
            "hardware": "4 logical cores, no CUDA GPU; see artifacts/round06/gpu-environment.json",
        },
        "model_selection": {
            "data": "development split of the authorized corpus only",
            "metric": config.selection_metric,
            "rule": config.selection_rule,
            "regression_tolerance_chrf_plus": REGRESSION_TOLERANCE,
            "statement": (
                "A checkpoint is admissible only if neither direction falls more than "
                f"{REGRESSION_TOLERANCE} chrF++ below its own pretrained development score. "
                "Admissible checkpoints are ranked by the lower of the two directions. If no "
                f"checkpoint is admissible, or none beats the pretrained balanced score, the "
                f"selection is {PRETRAINED!r}."
            ),
            "final_test_may_not_influence": True,
        },
        "early_stopping": {
            "watches": "balanced development chrF++, the lower of the two directions",
            "patience_evaluations": config.early_stopping_patience,
            "also_stops_on": "a non-finite training or evaluation loss",
        },
        "failure_criteria": [
            "a non-finite loss at any step",
            "any base-model parameter changing during training",
            "any adapter tensor receiving no gradient after the second step",
            "a development evaluation producing output in the wrong script",
            "both directions regressing beyond tolerance at every checkpoint",
            "a resumed run whose configuration hash differs from the run it resumes",
        ],
        "statistical_comparison": {
            "method": "paired sentence-level bootstrap plus two-sided approximate randomization",
            "resamples": DEFAULT_RESAMPLES,
            "level": 0.95,
            "what_is_not_claimed": (
                "Significance is never inferred from two independently computed confidence "
                "intervals overlapping or not overlapping."
            ),
            "document_level_resampling": (
                "not performed: data/benchmarks/flores200.jsonl records doc_id as "
                "'flores200:dev' or 'flores200:devtest', two values over 2,009 rows, which is "
                "the split and not the document. Sentence-level resampling of correlated "
                "sentences understates the interval, and that is a stated limit."
            ),
        },
        "experiment_config": config.describe(),
        "benchmarks": benchmarks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"registered: {args.out}")
    print(f"config:     {args.config} (hash {config.content_hash()[:16]})")
    for name, (examples, digest) in subsets.items():
        spare, spare_digest = complements[name]
        print(
            f"  {name}: comparison {examples} ex ({digest[:12]}), "
            f"uninspected {spare} ex ({spare_digest[:12]})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
