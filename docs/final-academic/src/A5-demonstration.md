# Live Demonstration Script

This appendix is the running order for the live demonstration, with the exact commands, the
expected output, the timing, and for each of the six course requirements an explicit
statement of whether it can be demonstrated fully, partially, or not at all.

## Requirement coverage, stated before the demonstration

@@tbl demo-coverage | The six demonstration requirements against what exists. Nothing in this table is aspirational.
| Requirement | Status | What is shown |
|---|---|---|
| 1. Data collection and preprocessing pipeline | **Full** | The fifteen-stage pipeline, the quality report, the authorization gate refusing |
| 2. Subword tokenization in action | **Full** | `fq inspect` on real sentences in both scripts |
| 3. Training logs and visualization | **Partial** | TensorBoard on a real 40-step run; the registered 3-epoch run was never executed |
| 4. Model architecture explanation | **Full** | `fq metadata`, the parameter counts, the adapter placement |
| 5. Evaluation metrics and comparison | **Partial** | Real paired comparison with intervals, on 40 of 1,012 rows |
| 6. Live translation application | **Partial** | The command-line application; the browser interface does not exist |

**Three of six are partial, and the reasons are compute, data rights and an unbuilt
interface.** Saying this at the start is better than being caught by it at question time.

## Timing

The whole demonstration is about twelve minutes, and roughly two of those are a model
generating text. Start the model loading in a second terminal before you begin talking.

## The running order

### 1. The pipeline, two minutes

```
python -m fidelqubee.pipeline.run --stage all --dry-run
```

Show the fifteen stages. Then show the quality report's disposition counts and point at the
leakage gate. **Then show the gate refusing**: the authorization assertion raising on an
unauthorized sentence is the most convincing thing in the demonstration, because it is a
machine saying no.

### 2. Tokenization, two minutes

```
python pipeline/07_app/fq.py inspect --text "ሰላም ለሁላችሁ"
python pipeline/07_app/fq.py inspect --text "Akkam jirtu"
```

Point at the pieces and the fertility. Then show the measured failure: the hudhaa written as
U+2019 is lost, and normalization to U+0027 recovers 819 of 819 round trips. Demonstrating a
known failure and its mitigation is stronger than demonstrating only success.

### 3. Architecture, two minutes

```
python pipeline/07_app/fq.py metadata
```

616,253,440 total, 1,179,648 trainable, 0.191423%, 144 adapter tensors across 72 modules.
Point at {{fig:transformer-stack}} on the slide while the numbers are on screen.

### 4. Training, two minutes

```
tensorboard --logdir experiments/round06-nllb-lora-r8-pilot-b/logs
```

Show the loss curve of the real 40-step run. **Say the number out loud: 40 steps, 0.3516
epochs.** Then show the accumulation-scaling chart and explain the library defect in two
sentences, because that is the most interesting technical thing the project found.

### 5. Evaluation, two minutes

Show {{tbl:paired-amh}} and {{tbl:paired-gaz}}. Six intervals, six containing zero. Then show
the floors: 16.39 and 5.67, and the source-copy control under 1.2.

### 6. Live translation, two minutes

```
python pipeline/07_app/fq.py amharic --text "ሰላም ለሁላችሁ"
```

**Warn the audience that this takes 11 to 23 seconds**, and say why: four CPU cores, no GPU,
600 million parameters. Use the waiting time to say which model is answering and that the
adapter is a flag, not a default.

## What to say when asked about the missing pieces

Short, factual answers, prepared in advance.

**"Why is there no web interface?"** The directory is empty. Three reasons: the adapted model
is not measurably better than the baseline so there is nothing worth deploying, inference is
11 to 23 seconds per sentence on this hardware, and the base checkpoint is non-commercial.

**"Why only 40 test sentences?"** A full devtest pass in both directions is 26.08 hours on
four CPU cores. The 40 rows are content-hashed so the same rows are used in every comparison.

**"Why did the adaptation not work?"** It trained for 40 optimizer steps on 1,820 directional
examples, 0.35 of one epoch, with 0.19% of parameters trainable, and the measurement was made
on 40 sentences where the test cannot resolve anything under half a chrF++ point. The result
is that no difference was detected, not that no difference exists.

**"Why is there so little data?"** 13,421 of 14,455 cleaned records are blocked, and 11,251
of those on a single unresolved licensing question about two datasets whose terms are silent
on model training. It is a permissions problem, not a crawling problem.

## Things not to say

- Do not call the 40-step pilot "the trained model". It is a pilot artifact.
- Do not present the development-set improvement as a result. The held-out comparison
  reversed its sign in one direction, and that is the honest number.
- Do not describe the million-scale stages as completed. One stage is acquired.
- Do not call any inspection "human evaluation". Zero bilingual reviewers have annotated
  anything.
