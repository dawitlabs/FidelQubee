"""Train the custom SentencePiece vocabularies on authorized data only.

**The experiment matrix is bounded on purpose.** Thirteen configurations, each
answering a question nothing else in the round answers. The full cross of
algorithm, vocabulary size, scope, sampling and hard-limit behaviour would be 64
runs that mostly repeat each other, and a combinatorial sweep on a four-core
laptop is how a round spends an afternoon learning nothing.

=========================================  ===========================================
configurations                             the question
=========================================  ===========================================
bpe and unigram at 2k, 4k, 8k, 16k         Does vocabulary size help, and where does
(joint, natural, hard limit on)            each algorithm stop being able to comply?
unigram 8k and 16k, hard limit off         What vocabulary is actually achievable from
                                           this much authorized text?
unigram 4k, Amharic only and Oromo only    How much of a joint vocabulary does each
                                           language get?
bpe 4k, word-balanced sampling             Does equalizing word counts change the
                                           split, given Afaan Oromoo runs 29% longer?
=========================================  ===========================================

Every configuration is fitted on the authorized **fitting** portion, which is
653 of the 819 authorized pairs; the other 166 are the development holdout
Phase F compares on, and no tokenizer here ever sees them.

Artifacts land under ``artifacts/round04/tokenizers``, which ``.gitignore``
excludes along with every ``*.model`` and ``*.vocab``. Nothing fitted on corpus
text is ever tracked.

Usage::

    uv run python scripts/train_tokenizers.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.governance.training_manifest import SUFFICIENT_AUTHORIZED_SENTENCES
from fidelqubee.tokenization import workbench
from fidelqubee.tokenization.spm import (
    SENTENCEPIECE_VERSION,
    Sampling,
    Scope,
    SpmConfig,
    Status,
    select_sentences,
    thread_reproducibility,
    train,
)

VOCABULARY_SIZES = (2_000, 4_000, 8_000, 16_000)
DIAGNOSTIC_SIZE = 4_000
"""The one size the scope and sampling arms use.

4,000 rather than 2,000 because it is the largest size both algorithms can
comply with on this corpus, so a scope comparison at this size is not confounded
by one arm having silently shrunk.
"""


def matrix() -> tuple[SpmConfig, ...]:
    """The thirteen configurations, in the order they are reported."""
    configs: list[SpmConfig] = []
    for model_type in ("bpe", "unigram"):
        for size in VOCABULARY_SIZES:
            configs.append(
                SpmConfig(
                    name=f"{model_type}-joint-{size}",
                    model_type=model_type,
                    vocab_size=size,
                )
            )
    for size in (8_000, 16_000):
        configs.append(
            SpmConfig(
                name=f"unigram-joint-{size}-soft-limit",
                model_type="unigram",
                vocab_size=size,
                hard_vocab_limit=False,
            )
        )
    for scope in (Scope.AMHARIC, Scope.OROMO):
        configs.append(
            SpmConfig(
                name=f"unigram-{scope.value}-{DIAGNOSTIC_SIZE}",
                model_type="unigram",
                vocab_size=DIAGNOSTIC_SIZE,
                scope=scope,
            )
        )
    configs.append(
        SpmConfig(
            name=f"bpe-joint-{DIAGNOSTIC_SIZE}-balanced",
            model_type="bpe",
            vocab_size=DIAGNOSTIC_SIZE,
            sampling=Sampling.BALANCED_WORDS,
        )
    )
    return tuple(configs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument("--tokenizers", type=Path, default=workbench.TOKENIZER_ROOT)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/tokenizer-training.json")
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing tokenizer artifacts before training",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)
    summary = bench.describe()

    print("authorized corpus")
    print(f"  pairs:     {summary['authorized_pairs']} ({summary['authorized_sentences']} sides)")
    print(f"  fitting:   {summary['fit_pairs']} pairs, hash {bench.fit.content_hash[:16]}")
    print(f"  holdout:   {summary['development_pairs']} pairs, never seen by any tokenizer")
    print(f"  sufficient for custom vocabulary engineering: "
          f"{bench.whole.sufficient_for_custom_vocabulary} "
          f"(threshold {SUFFICIENT_AUTHORIZED_SENTENCES} sentence sides)")
    print(f"  sentencepiece {SENTENCEPIECE_VERSION}")

    if args.fresh and args.tokenizers.exists():
        shutil.rmtree(args.tokenizers)
    args.tokenizers.mkdir(parents=True, exist_ok=True)

    print(f"\ntraining {len(matrix())} configurations")
    outcomes = []
    for config in matrix():
        sentences = select_sentences(bench.fit, config)
        outcome = train(config, sentences, bench.fit, args.tokenizers)
        outcomes.append(outcome)
        if outcome.status is Status.TRAINED and outcome.use is not None:
            use = outcome.use
            print(
                f"  {config.name:34} TRAINED  requested={use.requested_size:6} "
                f"achieved={use.achieved_size:6} reach={use.reach:.3f} "
                f"reached_twice={use.pieces_reached_more_than_once:5} "
                f"word_types={use.word_types_in_training_text:5} "
                f"{outcome.duration_seconds:.2f}s"
            )
            if use.achieved_size > use.word_types_in_training_text:
                print(
                    f"      note: the vocabulary has more pieces "
                    f"({use.achieved_size}) than the training text has distinct "
                    f"words ({use.word_types_in_training_text})"
                )
        else:
            print(f"  {config.name:34} INFEASIBLE")
            print(f"      {outcome.error.strip()[:160]}")

    print("\nthread-count reproducibility")
    scratch = args.tokenizers / "reproducibility-scratch"
    probe = SpmConfig(name="bpe-joint-4000-threads", model_type="bpe", vocab_size=4_000)
    reproducibility = thread_reproducibility(
        probe, select_sentences(bench.fit, probe), bench.fit, scratch
    )
    shutil.rmtree(scratch, ignore_errors=True)
    for threads in sorted(reproducibility.vocabulary_hashes):
        print(
            f"  {threads} thread(s): vocabulary {reproducibility.vocabulary_hashes[threads][:24]} "
            f"repeat {reproducibility.repeat_hashes[threads][:24]}"
        )
    print(f"  repeatable within a thread count: "
          f"{reproducibility.repeatable_within_thread_count}")
    print(f"  identical across thread counts:   "
          f"{reproducibility.identical_across_threads}")
    if reproducibility.thread_count_is_the_cause:
        print("  thread count changes the vocabulary; num_threads must be pinned")
    print(
        "  note: the .model file checksum is path-dependent (SentencePiece "
        "serializes model_prefix into it), so the comparison is on the piece list"
    )

    trained = [o for o in outcomes if o.status is Status.TRAINED]
    infeasible = [o for o in outcomes if o.status is Status.INFEASIBLE]
    print(f"\ntrained={len(trained)} infeasible={len(infeasible)}")

    payload = {
        "generated_at": generated_at,
        "sentencepiece_version": SENTENCEPIECE_VERSION,
        "authorized_corpus": summary,
        "fitting_portion_content_hash": bench.fit.content_hash,
        "development_portion_content_hash": bench.development.content_hash,
        "matrix_rationale": {
            "configurations": len(outcomes),
            "why_bounded": (
                "The full cross of algorithm, size, scope, sampling and hard-limit "
                "behaviour is 64 runs that mostly repeat each other. Each arm here "
                "answers a question no other arm answers."
            ),
            "arms": {
                "size_sweep": "both algorithms at 2k, 4k, 8k, 16k, joint, natural",
                "soft_limit": "unigram 8k and 16k with hard_vocab_limit off",
                "scope": f"unigram {DIAGNOSTIC_SIZE} fitted on each language alone",
                "sampling": f"bpe {DIAGNOSTIC_SIZE} with word-balanced sampling",
            },
        },
        "outcomes": [o.describe() for o in outcomes],
        "thread_reproducibility": reproducibility.describe(),
        "seed_behaviour": (
            "SentencePiece 0.2.3 has no random_seed field in TrainerSpec. The seed "
            "is process global and set through spm.SetRandomGeneratorSeed "
            "immediately before each training call; the value is recorded in every "
            "configuration hash."
        ),
        "double_normalization_avoided": (
            "normalization_rule_name is 'identity' in every configuration. "
            "SentencePiece's default nmt_nfkc would apply NFKC on top of the "
            "corpus pipeline's normalization, and the Phase G profile comparison "
            "would then measure the composition of two normalizers."
        ),
        "artifacts_untracked": (
            ".gitignore excludes artifacts/* and every *.model and *.vocab, so no "
            "vocabulary fitted on corpus text is ever committed."
        ),
        "not_claimed": (
            "A configuration that trained is not a configuration that learned "
            "anything. Vocabulary reach is reported for exactly that reason."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
