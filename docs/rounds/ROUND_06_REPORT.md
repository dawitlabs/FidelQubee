# Round 06: Model Fine-Tuning and Controlled Neural Adaptation

**Classification: PARTIAL.**

The adaptation path was built, verified and executed, and it produced an adapted
model whose quality is **not measurably different** from the frozen pretrained
baseline. The round's objective was measurable translation improvement. That was
not achieved, the result is reported as the negative result it is, and the
registered three-epoch experiment was never run because no GPU was available.

Supporting evidence, with every command and exit code:
[`ROUND_06_EVIDENCE.md`](ROUND_06_EVIDENCE.md). Results narrative:
[`../research/adaptation-results.md`](../research/adaptation-results.md).

## Executive summary

Six paired differences were measured on held-out FLORES-200 devtest, three
metrics in each direction, on 40 sentences per direction aligned by example
identifier. **All six confidence intervals include zero**, with p from 0.448 to
0.826. `amh_Ethi->gaz_Latn` chrF++ moved +0.2429 and `gaz_Latn->amh_Ethi` moved
-0.0652.

The round's substantive contribution is not the model. It is a defect found in
the training stack and the gates that now hold it:

**Transformers 5.26 does not divide the training loss by the gradient
accumulation steps for this model family.** `trainer.py:518` sets
`model_accepts_loss_kwargs` from the presence of `**kwargs` in the model's
`forward` alone; `M2M100ForConditionalGeneration` has it and normalizes per
micro-batch rather than over the accumulation window, so `trainer.py:2152` skips
a division that is still required. The factor lands on the gradient as well as
the log, so the effective learning rate was the registered one multiplied by the
accumulation steps.

| Evidence | Measurement |
|---|---|
| Accumulation grid, fixed effective batch 8 | 3.7421 / 7.6645 / 16.0362 / 31.5891 at accumulation 1 / 2 / 4 / 8 |
| Ratios, without the fix | 1.0000 / 2.0482 / 4.2853 / **8.4415** |
| Ratios, with the fix (its own control) | 1.0000 / 1.0241 / 1.0714 / **1.0552** |
| First pilot, step 5 | loss 12.087, grad norm 0.245, rose to 15.450 by step 30 |
| Corrected pilot, step 5 | loss 3.0216, grad norm 0.0624 |
| Pretrained teacher-forced CE on the same data | 3.3434 to 4.1253 corpus, 2.4640 to 3.7536 FLORES dev |

The first pilot was stopped at step 30 of 113 and the fix was measured, not
guessed, before the second was launched. The two grids are the defect and its
control: without the override the largest deviation from flat is +7.4415, with
it +0.0714. The residual is `num_items_in_batch` being counted per micro-batch,
so a batch of 1 and a batch of 8 pad differently. It is padding, not the
defect, and the round does not claim the loss is exactly invariant.

## Branch status

`round-06-model-fine-tuning`, created from the verified Round 05 branch. Nothing
pushed, nothing merged, no model or adapter published. Commits in this round:

| Commit | Subject |
|---|---|
| `8c29c81` | test(training): 70 gates over the adaptation path, each with a negative control |
| `6a80f3e` | test(training): the remote transfer gate, with the cases that make it fire |
| `e2ff38c` | docs(round06): the method, the registration, the selection rule and the evidence |
| `44d8a20` | fix(training): divide the loss by the accumulation steps, which Transformers does not |
| `cf35694` | feat(round06): a script that accounts for the training loss, and the corrected pilot |
| `585ffb2` | feat(round06): round 06 charts, and train and compare behind the one CLI |
| `dbd9969` | test(round06): four mutations over the training path, and two gates the campaign found blind |
| `22ab712` | fix(training): the remote trainer had the same accumulation defect |
| `c98e60b` | feat(training): refuse a resume under a configuration the checkpoints did not come from |
| `ac40885` | docs: gotchas, starting with the five traps this round cost time to find |
| `2f8ebf5` | docs(round06): the accumulation grid, the fix confirmed, and what the mutations found |
| `71b3078` | docs(round06): the adaptation result, which is negative |

## Round 05 verification

The ADR-008 wrong-language-token failure was reproduced independently, without
hardcoding replacement ids: the published ids are read from the tokenizer and
checked, and the Round 04 values 256010 and 256136 are shown to be `apc_Arab`
and `ory_Orya`. The two devtest comparison subset hashes
(`6f57ad41d00c5150...`, `7fa077bad68eef52...`) re-derive to the values Round 05
recorded, so the baseline predictions reused here are on byte-identical
examples. The training manifest hash `4519e10164fc09b9...` likewise re-derives
from source.

No Round 05 correction was required.

## Corpus inventory

| Quantity | Value |
|---|---|
| corpus records read | 14,455 |
| authorized pairs | 1,034 |
| refused: training permission unresolved | 11,251 |
| refused: held-out split | 3,308 |
| refused: reserved benchmark | 0 |
| directional examples | 2,068 |
| train / development | 1,820 / 248 |
| datasets surviving | `tico19` (1,638), `opus_wikimedia` (430) |
| truncation at 256 tokens | 0 source, 0 target |
| disjointness from 4,018 reserved sentences | PASS |

## GPU environment

**No GPU.** CUDA unavailable, `nvidia-smi` absent, 4 logical cores, 15.49 GiB
RAM, 50.25 GiB free disk. Measured step time at batch 8, sequence 21: 7.904 s,
peak RSS 5,070 MiB. All training in this round ran on CPU.

A portable training package was built for a remote session
(`artifacts/round06/remote-package/`, 2,068 examples, train hash
`a2cabdad9083da13`). **It was not uploaded and not executed.** No remote job is
reported as complete, because none was started. No computing resources were
purchased.

## Configurations and parameters

| | registered | pilot actually run |
|---|---|---|
| config hash | `14b8db6f46af404e...` | `78dcb572109b66a6...` |
| batch x accumulation | 8 x 2 | 4 x 4 |
| effective batch | 16 | 16 |
| epochs | 3.0 | **0.35** |
| optimizer steps | 342 | **40** |
| evaluation interval | per epoch | every 20 steps |

| Parameters | Value |
|---|---|
| total | 616,253,440 |
| trainable | 1,179,648 |
| frozen | 615,073,792 |
| trainable share | 0.191423% |
| adapter tensors | 144, all received a gradient |
| base tensors with a gradient | 0 |
| base weights bit-identical after training | yes |
| adapted modules | 72 (24 encoder self, 24 decoder self, 24 decoder cross) |

## Training run

| | |
|---|---|
| status | COMPLETED |
| optimizer steps | 40 |
| epochs | 0.3516 |
| wall clock | 3,673 s |
| `train_loss` final | 3.208 |
| `eval_loss` | 3.0248 at step 20, 3.0160 at step 40 |
| learning rate | 9.474e-05 at step 5 decaying to 2.632e-06 at step 40 |
| checkpoints | `checkpoint-20`, `checkpoint-40` |
| TensorBoard | `experiments/round06-nllb-lora-r8-pilot-b/logs`, 2 event files |

## Model selection

Development only, 32 sentences per direction, greedy, balanced on the weaker
direction with a 0.5 regression tolerance.

| Candidate | amh->gaz | gaz->amh | balanced |
|---|---|---|---|
| pretrained | 34.4293 | 23.1504 | 23.1504 |
| `checkpoint-20` | 34.6633 | 23.2017 | 23.2017 |
| **`checkpoint-40`** | 34.6633 | 23.2067 | **23.2067** |

Selected `checkpoint-40`: highest balanced development chrF++ with no direction
regressing beyond tolerance. The rule had two adapted candidates and a baseline,
so it chose rather than merely accepted. The final test played no part.

## Paired comparison, the result

40 FLORES-200 devtest sentences per direction, beam 2, identical decoding for
both systems, 1,000 bootstrap resamples, p by approximate randomization.

| Direction | Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---|---|---|---|---|---|
| amh->gaz | **chrF++** | 29.8940 | 30.1369 | **+0.2429** | [-0.3566, +0.9057] | 0.458 |
| amh->gaz | BLEU | 3.1889 | 3.2082 | +0.0193 | [-0.0237, +0.1092] | 0.584 |
| amh->gaz | chrF | 35.4170 | 35.7118 | +0.2948 | [-0.4119, +1.0728] | 0.448 |
| gaz->amh | **chrF++** | 22.7260 | 22.6607 | **-0.0652** | [-0.4564, +0.2635] | 0.786 |
| gaz->amh | BLEU | 4.4187 | 4.4099 | -0.0088 | [-0.1242, +0.0208] | 0.636 |
| gaz->amh | chrF | 25.0932 | 25.0381 | -0.0551 | [-0.4629, +0.2739] | 0.826 |

Coverage: 40 of 40 in the registered comparison view, status `complete`, out of
1,012 devtest examples per direction. The remaining 972 per direction are
registered and were **not** evaluated; this is a 40-sentence comparison and is
labelled as one, never as a devtest benchmark.

**Read as inconclusive, not negative.** The intervals include gains of most of a
chrF++ point as readily as small losses, and the test cannot resolve anything
under roughly half a point; why that is absence of evidence and not evidence of
absence is set out in
[`adaptation-results.md`](../research/adaptation-results.md#why-the-pilot-result-is-inconclusive-not-negative).

**Review of the paired evaluation.** `scripts/compare_models.py` failed with an
error, instead of reporting `PARTIAL`, when the two prediction files did not
hold the same example ids, and counted ids outside the benchmark view as
compared. Both are fixed. Neither affected this table, whose two files held the
same 40 ids. `tests/test_r06_wubgzer.py` now holds the id-mismatch cases and
checks that this table, the evidence file, the research note, chapter 16 and the
figure data agree. The review also found that the epochs, `checkpoint-40` and
the configuration implied 40 optimizer steps where this report said 39; item 6
under "What the gates caught about themselves" below corrects it
([evidence](ROUND_06_EVIDENCE.md#resolved-40-optimizer-steps-not-39)).

`gaz_Latn->amh_Ethi` **reversed sign** between development (+0.0563) and
held-out devtest (-0.0652). Both are noise, and noise disagrees. This is what
final-test-driven selection would have converted into a reported effect, and the
frozen registration prohibited it.

## mBART-50

**BLOCKED on download and compute, not on mechanism.** Measured without
downloading a single weight: revision `4ef55a20b36c6903...`, 2.282 GiB PyTorch
path (4.559 GiB whole repository), 56.6 minutes to download at the measured
705 KiB/s, 610,879,488 parameters, vocabulary 250,054, disk sufficient at
50.19 GiB free. A usable adaptation strategy was verified on a tiny model: LoRA
plus a masked tied embedding, new-rows gradient norm 2.340813, pretrained rows
bit-identical after 4 steps, embeddings still tied. **No weights were
downloaded.** Full statement:
[`../research/mbart-adaptation-results.md`](../research/mbart-adaptation-results.md).

## Error analysis and annotation status

Automated inspection found 4 findings per system for `amh->gaz` (2
digit-sequence changed, 1 phrase cycling, 1 addition) and 0 for `gaz->amh`. The
counts and classes are **identical** before and after adaptation, consistent
with a model that moved very little.

| | |
|---|---|
| blinded comparison worksheet rows | 40 per direction, randomised order, separate key |
| single-system worksheet rows | 360 |
| annotations returned | **0** |
| reviewers recruited | **0 of 2** |
| `human_confirmed` findings | **0**, empty by fact |

No automated inspection is represented as human evaluation anywhere in this
round.

## Governance status

| Constraint | Status |
|---|---|
| No English pivot | held; direct bidirectional conditioning, verified per example |
| No external translation API | held |
| No unauthorized training records | held; 11,251 refused on unresolved permission |
| No evaluation leakage | held; 3,308 held-out refused, 4,018 reserved sentences checked |
| No fabricated outputs or metrics | held |
| No weakening of existing gates | held; 4 gates added in the round and 11 in review, 0 relaxed |
| No final-test-driven selection | held; selection on development only |
| No AI agent files tracked | held; `CLAUDE.md` untracked |
| No paid computing resources | held; nothing purchased |
| No push, merge or public release | held |
| Remote transfer permission | checked before export: only `permitted` and `conditional` redistribution rights clear, `unknown` refused as firmly as `prohibited`; the refusal itself is now driven by a test rather than reported from a branch nothing entered |

## Verification

| Gate | Command | Result |
|---|---|---|
| lint | `ruff check src tests scripts` | passed |
| format | `ruff format --check src tests scripts` | 172 files already formatted |
| types | `mypy` | no issues in 172 source files |
| training suite | `pytest tests/test_training.py` | 78 passed |
| mutations | `scripts/mutation_campaign.py` | **20 of 20 caught**, 0 survived |
| loss accounting | `scripts/diagnose_loss_scaling.py` | exit 0, defect reproduced |
| loss accounting, control | `scripts/diagnose_loss_scaling.py --scaled` | exit 0, grid flat within 10% |

`mypy` found the Transformers removed-argument defect in
`scripts/remote_train.py` before any GPU session could, and the
duplicate-module-name trap that had turned `make check` red.

**Re-verified in review**, on an environment without the training extra, so the
file counts above now read 174 rather than 172:

| Gate | Command | Result |
|---|---|---|
| review suite | `pytest tests/test_r06_chala.py` | **11 passed, 0 skipped** |
| unit suite | `pytest tests/unit --ignore=tests/unit/test_mbart_adaptation.py` | 714 passed, 2 skipped, 1 pre-existing error |
| lint | `ruff check src tests scripts` | 2 pre-existing issues, neither in a changed file |
| format | `ruff format --check src tests scripts` | 174 files already formatted |

Every gate added in review runs on the environment `make install` produces, with
nothing skipped: that is why `optimizer_steps` moved to
`fidelqubee.training.config` and why the transfer rule moved out of the export
script. The ignored unit file and both lint issues are torch and tool versions
on the review machine, not findings: it has no torch installed and runs ruff
0.15 against the pinned 0.17, and the one error reproduces on a clean checkout.
`tests/test_training.py`, the mutation campaign and `mypy` over the whole tree
were **not** re-run: all three need the training stack. Whoever next has a
machine with it should run `make check` before this branch is merged.

**Addendum, 2026-12-20: the three gates above have now been run on a machine
with the training stack.** All three pass. The paragraph above stands as written
-- it records what review could reach at the time -- and this addendum records
what was still owed.

| Gate | Command | Result |
|---|---|---|
| whole-tree type check | `uv run mypy` | **no issues in 180 source files** |
| full suite, training stack installed | `uv run pytest -m "not integration"` | **1060 passed, 11 skipped** |
| mutation campaign | `uv run python scripts/mutation_campaign.py` | **20 of 20 caught, 0 survived** |

The campaign's `accumulation-loss-unscaled` mutation is among the 20 caught, so
the gate over this round's central defect is live.

Two of the review notes above are now settled. The "2 pre-existing lint issues"
were ruff 0.15 against the pinned 0.17 and do not exist under the pinned
version: `ruff check src tests scripts` is clean. The "1 pre-existing error" in
the unit suite was `tests/unit/test_mbart_adaptation.py` failing to import
without torch; it is one of four modules that genuinely need the stack, and
`tests/conftest.py` now names them and collects them only where torch is
present.

**CI had never passed on this branch, or on any other in this repository**, which
is why a red tick on the four merged pull requests was not the signal it looked
like. It failed at `uv run mypy` in about twenty seconds -- 31 errors in 22
files, every one of them from the environment rather than the code -- and so
never reached the tests. Behind it the test step would have aborted during
collection on eleven modules, running nothing at all. Both are fixed, and CI on
this branch now passes every step of both jobs: **917 passed, 21 skipped**, with
mypy clean over 180 files. The 21 skips are the existing guards for artifacts
and corpora that are never committed.

**`FidelQubee_Final_Project_Report.pdf` at the repository root is now one build
behind its sources.** Nine of the chapters corrected above feed it, so it still
prints 39 and 339. `docs/final-academic/build_pdf.py report` regenerates it and
needs Graphviz `dot`, which the review machine does not have; the study guide
and defense guide are not tracked and are a build behind for the same reason.

## What the gates caught about themselves

Three gates in this round were not protecting what they claimed, and all three
were found by a tool rather than by reading:

1. **The test for this round's central fix survived its own mutation.** Both
   tests called `scale_loss_for_accumulation` directly, so deleting its call
   from `build_trainer` left them green. A call-site test now closes it.
2. **The mutation harness scored pytest's "no tests collected" as a catch.** A
   mutation naming a test file that does not exist reported CAUGHT on
   `no tests ran in 0.01s`. Exit codes 4 and 5 now report NOT APPLIED.
3. **`scripts/remote_train.py` carried the same accumulation defect**, and it is
   the script intended for the three-epoch GPU run. It is standalone, so it
   carries its own copy of the fix and a test asserts that copy is present.

A fourth gate was missing entirely: `--resume` accepted an edited
configuration, which the test file's own docstring already listed among the
silent failures it guarded.

A fifth and a sixth were found reviewing this round rather than by a tool, and
both are now gates in `tests/test_r06_chala.py`.

5. **The remote transfer permission was reported as checked and never made to
   fire.** The only test over it pinned the contents of
   `TRANSFERABLE_TO_REMOTE`; nothing drove the refusal, because the branch that
   prints `BLOCKED` sat in `scripts/export_remote_package.py` and that script
   cannot be imported without torch. The rule is now
   `fidelqubee.governance.transfer`, the script's refusal path runs on a clean
   environment, and a dataset absent from the registry is refused rather than
   raising `KeyError`.
6. **This report printed 39 optimizer steps for a run that took 40.**
   `optimizer_steps` truncated the epoch product where the Trainer rounds it up,
   so the projection it returned for a fractional epoch budget was short by one:
   113 updates per epoch at 0.35 epochs is 39.55, and the run's own artifacts
   said 40 throughout -- `checkpoint-40`, an evaluation at step 40, and 0.3516
   epochs, which is 160 of 455 micro-batches and cannot be 39 steps at
   accumulation 4. The figures above and in
   [`../research/adaptation-results.md`](../research/adaptation-results.md) are
   corrected to 40 steps and 640 examples seen; the registered projection is
   corrected from 339 to 342, which is what the same function returns for the
   registered configuration. No measured value moves: the step count was never
   measured, and `warmup_steps` is 2 under either projection, so nothing that
   ran would have run differently.

## Skipped, and why

- **The registered three-epoch experiment.** No GPU; none purchased. The
  package is built and unexecuted.
- **mBART-50 training.** Documented blocker; weights not downloaded.
- **Hyperparameter matrix.** One registered configuration; the CPU budget bought
  40 optimizer steps.
- **Human validation.** 0 of 2 reviewers recruited. Blocking and unchanged.
- **972 uninspected devtest examples per direction.** Registered, unevaluated.
- **Seed variance.** One seed; no variance estimate, so an effect of a point or
  two could not have been attributed to adaptation even had one appeared.

## Limitations

The honest reading of this round is that the adaptation machinery is verified
and the science is inconclusive by construction: 40 optimizer steps over 0.3516
epochs, 0.19% of parameters trainable, 1,820 directional training examples from
two datasets one of which is single-domain, one seed, and 40 evaluation
sentences per direction whose paired bootstrap cannot resolve less than roughly
half a chrF++ point. A null result at that budget is uninformative about whether
LoRA adaptation helps this language pair.

Two unresolved items are recorded rather than smoothed over. First, in a full
mutation campaign two mutations reported "anchor occurs 0 times" and then both
registered CAUGHT when re-run individually minutes later, against a working tree
clean against HEAD both times; the cause was not found, so the harness now
records the file digest, the digest at HEAD and the nearest matching lines
whenever it refuses. Second, one machine-inspected example shows the adapted
model replacing an imperative with a declarative, which chrF++ would not
penalise; it is logged as a hypothesis for a bilingual reviewer and is not a
finding.

## Round 07

1. Execute the registered three-epoch configuration on a free remote GPU from
   the existing package, and compare against this round's baseline predictions.
2. Recruit the two bilingual reviewers. Every `human_confirmed` count in the
   project is zero and several questions now depend on them, including whether
   adaptation trades imperative mood for fluency.
3. Widen the comparison beyond 40 sentences per direction once a model shows a
   development effect worth spending devtest on.
4. Measure seed variance before reporting any difference of a point or two.
