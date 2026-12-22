# Testing, Gates and Reproducibility

A number in this report is worth what its verification is worth. This chapter describes how
the project tests itself, including the two cases where a test was found to be testing
nothing.

## The test suite

The repository's check target runs four things in order, and a commit is gated on all four:
`ruff check`, `ruff format --check`, `mypy` in strict mode, and `pytest`.

@@tbl test-scale | The scale of the test suite. **MEASURED**: 905 test functions counted across 46 files with `grep -c 'def test_'`; the collected count differs because of parametrization, and the per-round figures below are the counts the round reports recorded.
| Quantity | Value |
|---|---:|
| Test functions declared | 905 |
| Test files | 46 |
| Tests passing at Round 03 | 739 |
| Tests in `tests/test_training.py` at Round 06 | 78 |
| Mutations caught, Round 03 | 16 of 16 |
| Mutations caught, Round 06 | 20 of 20 |

## Property tests, not example tests

Where a guarantee is universal, it is tested universally.

- **Letter doubling is invariant under normalization**, checked over every word in the
  corpus rather than over a handful of chosen words.
- **The twelve batch properties** of the model input contract are asserted on real batches in
  both directions.
- **Round-trip fidelity** through the tokenizer is measured over all 819 authorized Afaan
  Oromoo sentences, not sampled.

## Gates that fail the build

@@tbl gates | The gates that stop work rather than report on it. A gate that can be ignored is a report.
| Gate | What it prevents | Verified by |
|---|---|---|
| Leakage gate, pipeline stage 13 | a reserved benchmark sentence in a training split | mutation: inserting one fails the build |
| `assert_authorized` | an unauthorized sentence reaching a training artifact | mutation: one unauthorized sentence among eight authorized is caught |
| Language id verification | training or generating with the wrong language token | asserts the published ids read from the tokenizer |
| LoRA placement verification | a configuration that silently adapts nothing | asserts 144 tensors and 72 modules |
| Accumulation scaling gate | the loss defect of Chapter 13 returning | mutation: removing the call from `build_trainer` fails a test |
| Resume configuration gate | resuming under a configuration the checkpoints did not come from | refuses with the mismatch named |
| Remote transfer gate | corpus text leaving the repository for a notebook host without a redistribution right | the export script's refusal is driven on a corpus of prohibited records: exit 1, nothing written |

## Mutation testing, and the three gates that were blind

A test that has never failed is not known to work. The project breaks its own code
deliberately and checks that the tests go red.

**Round 06 ran 20 mutations and caught 20.** That number is only meaningful because the same
campaign found two gates that were catching nothing, and because a third was found afterwards
by reading the round rather than by running it.

**The first blind gate.** The central fix of the training work, Chapter 13, was one line in
`build_trainer` setting the loss scaling. Both tests written for it called the scaling helper
*directly*, so the mutation that deleted the call from `build_trainer` **survived with 75
tests passing**. The replacement passes a tiny model through `build_trainer` and asserts the
attribute on the trainer that comes back. The lesson is general and is recorded in the
project's gotchas: break the fix where the production code calls it, not where the test calls
it.

**The second.** A mutation was reported CAUGHT on a run that said "no tests ran in 0.01s",
because the harness read every non-zero pytest exit code as a failing test and the test file
it named did not exist. A run that collected nothing is an error about the mutation, never a
verdict about the code. pytest's exit codes 4 and 5 are now treated as neither pass nor fail.

**The third, which no mutation could have found.** The remote transfer gate decides whether
corpus text may be uploaded to a notebook host at all, and Round 06 reported it as held. No
test had ever entered its refusing branch. The branch sat inside
`pipeline/06_export/export_remote_package.py`, which cannot be imported without the training stack, so
the only test over the rule pinned the contents of a constant and never drove a refusal. A
mutation campaign cannot find that, because a mutation is scored by whether named tests go
red and no test was looking. The rule now lives in `fidelqubee.governance.transfer`, the
script's refusal is driven end to end against a corpus of records whose redistribution is
prohibited, and a dataset missing from the rights registry is refused rather than raising
`KeyError`.

All three findings are in this report because a mutation campaign that reports 20 of 20
without mentioning that two of its gates were blind would be misleading, because the second is
a defect in a verification harness, which is the least visible kind, and because the third is
the kind a campaign is structurally unable to see.

## Reproducibility

@@tbl repro | The reproducibility mechanisms and what each makes checkable.
| Mechanism | Makes checkable |
|---|---|
| Content-addressed corpus releases | that the corpus has not drifted between rounds |
| Content-addressed training manifests | which sentences a run was permitted to read |
| Content-addressed evaluation subsets | that two systems were compared on byte-identical examples |
| Pinned model revision | that the baseline and the adapted model share a base |
| sacreBLEU signatures | which metric was actually computed |
| Recorded library versions | that a result can be reproduced against the same stack |
| Deterministic split by document hash | that splits reproduce without storing an index |
| `make env-report` | the measured environment a result was produced on |

Round 06 re-derived Round 05's two devtest subset hashes and the training manifest hash from
source and obtained the same values, which is the mechanism working as intended: a claim
about an earlier round checked rather than trusted.

## Known traps, recorded for whoever comes next

The project keeps a gotchas document. Five entries cost time to find and are recorded so they
cost nobody else any.

1. **Transformers 5.26 skips the gradient-accumulation division** for this model family,
   which multiplies the effective learning rate by the accumulation factor.
2. **`Seq2SeqTrainingArguments` fields were removed or renamed** in the major version:
   `overwrite_output_dir`, `warmup_ratio` and `logging_dir` are gone,
   `gradient_checkpointing` became `activation_checkpointing`, and `group_by_length` became
   `train_sampling_strategy`.
3. **Duplicate module names break mypy entirely**, which is why the exported trainer is
   renamed on the way out and `artifacts/` is excluded.
4. **pytest exit codes 4 and 5 are not failing tests.** They mean usage error and no tests
   collected.
5. **`python -I` hides a script's own directory**, so a script that imports a sibling module
   fails in a way that looks like a missing dependency.

## What is not tested

- **Translation quality.** No test asserts a score, because a score is a measurement and a
  measurement that is also a gate stops being a measurement.
- **Native-speaker correctness.** Nothing here substitutes for a bilingual reviewer, and the
  project has none.
- **The web application.** It does not exist, so it has no tests, and this report does not
  count its absence of failures as a pass.
