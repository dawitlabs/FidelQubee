# The Live Demonstration

## Requirement coverage, stated up front

@@tbl demo-req | The six required demonstrations against what exists.
| Requirement | Status | What is shown |
|---|---|---|
| Data collection and preprocessing pipeline | **Full** | Fifteen stages, quality report, the authorization gate refusing |
| Subword tokenization in action | **Full** | `fq inspect` in both scripts, plus a measured failure and its fix |
| Training logs and visualization | **Partial** | TensorBoard on a real 39-step run; the registered run was never executed |
| Model architecture explanation | **Full** | `fq metadata`, parameter counts, adapter placement |
| Evaluation metrics and comparison | **Partial** | Paired comparison with intervals, on 40 of 1,012 rows |
| Live translation application | **Partial** | Command-line application; no browser interface |

## Setup, before anyone is watching

1. Open two terminals. In the second, run one translation to warm the model cache, then leave
   it ready.
2. Start TensorBoard in advance. **Ask before binding a port if you are on a shared machine.**
3. Have the report open at the paired-results tables.
4. Check the fonts: the terminal must render Fidel. If it does not, fix it now.

## The running order, about twelve minutes

### 1. Pipeline, two minutes

```
python -m fidelqubee.pipeline.run --stage all --dry-run
```

Show the fifteen stages and the disposition counts. Then **show the authorization gate
raising on an unauthorized sentence.** A machine refusing is the single most convincing
artifact in the demonstration.

Say: "14,455 cleaned records, 1,034 authorized. The trainer asserts, it does not filter."

### 2. Tokenization, two minutes

```
python pipeline/07_app/fq.py inspect --text "ሰላም ለሁላችሁ"
python pipeline/07_app/fq.py inspect --text "Akkam jirtu"
```

Point at the pieces, the ids and the fertility of 2.27. Then show the hudhaa failure and the
normalization that recovers 819 of 819 round trips.

Say: "We found two requirements the vocabulary fails. One is fully mitigated. One is not."

### 3. Architecture, two minutes

```
python pipeline/07_app/fq.py metadata
```

616,253,440 total, 1,179,648 trainable, 0.191423%, 144 tensors, 72 modules. Show the
architecture slide while those numbers are on screen.

### 4. Training, two minutes

```
tensorboard --logdir experiments/round06-nllb-lora-r8-pilot-b/logs
```

Show the loss curve. **Say "40 optimizer steps, 0.3516 epochs" out loud.** Then show the
accumulation chart and explain the library defect in two sentences.

Say: "Logged loss scaled 1, 2.05, 4.29, 8.44 with the accumulation factor. After the fix,
1, 1.02, 1.07, 1.06."

### 5. Evaluation, two minutes

Show the two paired tables. Six intervals, six containing zero, p from 0.448 to 0.826. Then
the floors: 16.39 and 5.67, and the source-copy control under 1.2.

Say: "We registered the rule before we measured: no interval excluding zero, no claim."

### 6. Live translation, two minutes

```
python pipeline/07_app/fq.py amharic --text "ሰላም ለሁላችሁ"
```

**Warn them it takes 11 to 23 seconds** and say why while it runs: four CPU cores, no GPU,
600 million parameters.

## If something fails live

- **The model is slow or appears stuck.** It is not stuck. Say the measured number and keep
  talking.
- **A command errors.** Show the error, name the cause, move on. Do not debug in front of the
  room.
- **TensorBoard will not start.** Have a screenshot of the loss curve ready.
- **The terminal cannot render Fidel.** Have the tokenization output saved as an image.
