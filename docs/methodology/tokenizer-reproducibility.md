# Tokenizer reproducibility

How to rebuild every tokenizer artifact in Round 04, what is recorded about each,
and the one trap that made the first reproducibility check report a false
negative.

## One command

```bash
uv run python scripts/research/build_tokenizer_artifacts.py
```

It runs the authorized-manifest build, the Round 03 verification, the pretrained
audit, the algorithms demonstration, the vocabulary training matrix, the
comparison, the normalization study, the model-compatibility checks, the
performance measurements and the visualization report, in dependency order, and
reports each step's exit code. Individual scripts are listed in
`docs/rounds/ROUND_04_EVIDENCE.md` with their own commands and exit codes.

## A `.model` checksum is not a reproducibility key

SentencePiece serializes its `TrainerSpec` into the `.model` file, and that spec
includes `model_prefix`: the output path. Two runs that produce byte-identical
vocabularies therefore produce different `.model` checksums whenever they wrote
to different directories.

**The first version of `thread_reproducibility` trained each run into its own
scratch directory and concluded that SentencePiece was nondeterministic.** It
reported differing checksums at one thread count and across thread counts, which
looked like a serious finding about the trainer. Diffing the two files showed
exactly one differing byte, inside the embedded path:

```
A ...p/tmpo5wkbthk/in.txt\x12\x13/tmp/tmpo5wkbthk/m0\x18\x02 ...
B ...p/tmpo5wkbthk/in.txt\x12\x13/tmp/tmpo5wkbthk/m1\x18\x02 ...
```

`m0` against `m1`. The vocabularies were identical: same `.vocab` file, same
piece list, same byte count.

**`TrainingOutcome.vocabulary_hash` is the key.** SHA-256 over every piece and
its score in id order, which is independent of where the model was written. Every
reproducibility claim in Round 04 uses it. The `.model` checksum is still
recorded, labelled `model_sha256_is_path_dependent: true`.

Two lessons, both general. A reproducibility check whose input includes anything
derived from where or when it ran can never pass, and will blame the subject
instead of itself. And a check that reports a dramatic negative result deserves
the same distrust as one that reports a suspiciously clean positive: this one was
found by diffing the bytes, not by reading the code.

## What is recorded for every trained vocabulary

From `artifacts/round04/tokenizer-training.json`, per configuration:

| field | why |
|---|---|
| `config_hash` | every trainer option, including the seed, hashed |
| `data_hash` | the exact sentences fitted, in order |
| `fitting_portion_content_hash` | the authorized partition they came from |
| `sentencepiece_version` | 0.2.3 |
| `vocabulary_hash` | the piece list and scores: the reproducibility key |
| `model_sha256`, `vocab_sha256` | file checksums, the first path-dependent |
| `model_bytes` | artifact size |
| `requested_size`, `achieved_size` | these differ, and the difference is a result |
| `reach`, `pieces_reached_more_than_once` | whether the vocabulary is used |
| `word_types_in_training_text` | the ceiling the request should respect |
| `duration_seconds` | wall clock on the recorded hardware |
| `peak_memory_bytes_lower_bound` | `ru_maxrss` delta, labelled as a lower bound |
| `status`, `error` | an infeasible configuration keeps SentencePiece's message |

## Randomness

**SentencePiece 0.2.3 has no `random_seed` field in `TrainerSpec`.** The seed is
process-global and set through `spm.SetRandomGeneratorSeed` immediately before
each training call; the value is part of every configuration hash. Looking for a
per-trainer seed option and not finding one is worth recording, because the
absence is easy to mistake for an oversight in the calling code.

**The vocabulary is reproducible across runs and across thread counts.** Measured
with the path held constant and the comparison on the piece list: 1 thread and 4
threads produce the same `vocabulary_hash`, and each agrees with its own second
run. The control matters as much as the result: "4 threads differs from 1 thread"
would mean nothing without "4 threads agrees with itself".

## Deterministic partitioning

The 819 authorized pairs split into 653 fitting and 166 development by SHA-256 of
`pair_id`, taking the lowest fifth into development. **No seed, and no dependence
on corpus order.** A re-run after the corpus gains records keeps every existing
pair on the side it was on, which a shuffled split with a fixed seed would not.
`partition` raises unless the two sides are disjoint and covering.

## Avoiding double normalization

`normalization_rule_name` is `identity` in every configuration. SentencePiece
defaults to `nmt_nfkc`, which would apply NFKC on top of this project's own
pipeline, and the Phase G profile comparison would then measure the composition
of two normalizers rather than one. All four profiles are separately verified
idempotent, so a profile applied twice by accident is detectable rather than
silently different.

## Offline and CI

Every artifact is built from files already in the repository or under
`models/tokenizers/`, which Round 02 pinned and checksummed. Nothing downloads.
`make check` runs ruff, `ruff format --check`, mypy and the unit tests; the
tokenizer builds are not part of it, because fitting nine vocabularies takes
minutes and a lint run should not.

## Environment

Measured, not assumed, by `fidelqubee.tokenization.performance.environment` and
recorded in `artifacts/round04/tokenizer-performance.json`: Python version,
platform, processor, logical cores, `torch`, `transformers`, `tokenizers`,
`sentencepiece` and `peft` versions. A throughput figure without them is not a
measurement.
