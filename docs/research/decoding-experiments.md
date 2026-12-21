# Decoding experiments

Choosing generation settings on development data, then freezing them.

```bash
nice -n 19 uv run python scripts/research/decoding_experiments.py --sentences 16 --threads 2
```

Artifact: `artifacts/round05/decoding-experiments.json`.

## Development data only

Every configuration here is scored on the official FLORES-200 **dev** split. The
**devtest** split is not read by this script, and the artifact records
`devtest_was_read: false`.

That separation is the only thing that makes the final benchmark number mean
anything. A configuration chosen by its devtest score and then reported on
devtest is reporting its own selection criterion, and the number is an upper
bound on itself rather than an estimate of anything.

## Bounded on purpose

Seven configurations, not a grid:

| label | beams | length penalty | preparation | candidate |
|---|---|---|---|---|
| `greedy` | 1 | — | conservative | yes |
| `beam2` | 2 | 1.0 | conservative | yes |
| `beam4` | 4 | 1.0 | conservative | yes |
| `beam4-lp0.8` | 4 | 0.8 | conservative | yes |
| `beam4-lp1.2` | 4 | 1.2 | conservative | yes |
| `beam4-raw` | 4 | 1.0 | raw | yes |
| `beam4-folded` | 4 | 1.0 | folded | **no** |

Beam size, one length penalty either side of neutral, and the input
preparations. A full grid over four knobs would cost hours per point on this
machine and would select a winner largely by noise on a few hundred sentences.

**`beam4-folded` is measured and ineligible for selection.** Amharic homophone
folding is many-to-one and irreversible, and NLLB was trained on unfolded
Amharic, so folding moves the input away from the distribution the checkpoint
knows. It is measured because the brief asks for the comparison rather than the
assertion, and excluded from selection by `NOT_A_CANDIDATE` rather than by
whoever reads the table.

**Nothing here changes model weights.** The checkpoint is read-only; these are
generation-time settings only.

## Sample size, stated before the results

16 sentences per direction per configuration: 7 x 2 x 16 = **224 translations**.

That is a small sample, and it is small because of measurement, not preference:
at the rates in [ROUND_05_EVIDENCE.md](../rounds/ROUND_05_EVIDENCE.md) §6, one
full dev split in one direction is about 6.5 hours.

The consequence is stated rather than worked around. **Differences of a few
chrF++ points on 16 sentences are not resolvable.** The script computes the
margin between the best configuration and the runner-up and compares it against
`DECISIVE_MARGIN = 0.5`, and reports the choice as decisive or not. A
non-decisive result is the honest outcome of a small sample and is recorded as
such, not resolved by picking the larger number.

## Results

16 sentences per direction, official FLORES-200 dev, `--threads 2`.

| configuration | amh→gaz chrF++ | gaz→amh chrF++ | mean | amh→gaz BLEU | gaz→amh BLEU |
|---|---|---|---|---|---|
| `greedy` | 33.36 | 21.20 | 27.28 | 4.04 | 3.86 |
| **`beam2`** | **34.36** | **22.67** | **28.52** | 5.18 | 3.46 |
| `beam4` | 33.77 | 21.92 | 27.85 | 4.95 | 3.32 |
| `beam4-lp0.8` | 33.77 | 21.92 | 27.84 | 4.99 | 3.32 |
| `beam4-lp1.2` | 33.96 | 21.94 | 27.95 | 4.95 | 3.31 |
| `beam4-raw` | 33.73 | 22.26 | 27.99 | 5.05 | 2.64 |
| `beam4-folded` *(ineligible)* | 34.34 | 21.92 | 28.13 | 5.48 | 3.32 |

Read each column against its own direction's random-pairing floor — **16.389**
for Oromo references and **5.665** for Amharic ones. The two columns are not
comparable to each other.

### Selected: `beam2`, and the selection is not decisive

| | |
|---|---|
| Selected | `beam2` |
| Mean chrF++ | 28.517 |
| Runner-up | `beam4-raw` at 27.994 |
| Margin | **0.524** |
| Spread across all 6 candidates | **1.236** |
| **Decisive** | **No** |

**The first run of this script reported `decisive: true`, and that was wrong.**
`DECISIVE_MARGIN` was 0.5 chrF++ points, the margin was 0.5235, and the
comparison passed without ever consulting the sample size. A half-point chrF++
difference between two decoding configurations over 16 sentences is noise, and
all six candidates sit inside 1.24 points of each other.

The rule was corrected rather than the verdict edited: `decisive` now requires
the margin **and** at least `SENTENCES_FOR_A_DECISIVE_MARGIN = 300` sentences per
direction. The selection block was recomputed from the artifact's own recorded
scores via `--reselect`, so no translation was re-run and no per-configuration
score changed.

300 is a floor for the *claim*, not a claim about statistical power. Settling
whether one configuration genuinely beats another needs a paired bootstrap over
sentences, which needs the per-sentence hypotheses kept — this script does not
keep them, which is a known limitation and the reason the threshold is a blunt
sentence count.

**What this means for the benchmark.** `beam2` is used because a run needs one
configuration and a fixed rule is a better way to choose than preference. It is
not established as the best, and any of the top configurations would be a
defensible choice.

### Three consistency checks that came out of the table

**`beam4-lp0.8` scores identically to `beam4` in both directions** (33.77 and
21.92, to two decimals, with BLEU differing only in the third significant
figure). A length penalty of 0.8 against 1.0 changed essentially no output on 16
short sentences, which is plausible when the beams agree on length anyway.

**`beam4-folded` scores identically to `beam4` on gaz→amh** (21.92 on both).
This is the expected result and worth stating because it would be alarming
otherwise: homophone folding applies to **Amharic**, and in gaz→amh Amharic is
the target, not the input. The preparation touches the source only, so for this
direction `folded` and `conservative` are the same run. The identical score is
evidence the preparation is wired to the source side and nowhere else.

**`beam2` beat `beam4` in both directions.** More beams did not help here. On 16
sentences that is not a finding — see the margin above — but it is a reason not
to assume beam 4 for the benchmark, and beam 2 is also roughly 40% cheaper at the
measured rates.

### `beam4-folded` is measured and still ineligible

It posted the best amh→gaz chrF++ in the table, 34.34, and it remains excluded by
`NOT_A_CANDIDATE`. Amharic homophone folding is many-to-one and irreversible, and
NLLB was pretrained on unfolded Amharic. Admitting a configuration because it
won by 0.0 to 1.0 points on 16 sentences, at the cost of applying a lossy
transformation to a user's orthography, is the wrong trade — and the margin here
does not even establish that it won.

It is measured because the brief asks for the comparison rather than the
assertion, and because a later round with a real sample may find the effect is
genuine and worth revisiting as an explicit decision.

## What `beam4-raw` against `beam4` actually measured

The two differ only in input preparation: `conservative` normalization against
none. Connecting that to the prediction records turns a pair of near-identical
scores into something interpretable.

**On the benchmark predictions, the conservative preparation's only effect on
this data is the apostrophe fold.** Measured over the 40 `gaz_Latn->amh_Ethi`
devtest rows:

| | |
|---|---|
| Sources containing U+2019, U+2018 or U+02BC | **24** |
| Sources changed by normalization | **24** |
| Rows where the two agree | **40 of 40** |

Nothing else in `OromoNormalizer` fires on this text. For the forward direction
the source is Amharic, and the Amharic conservative profile changed only 2 of 22
inputs.

That explains both columns of the comparison:

| | `beam4` (conservative) | `beam4-raw` | difference |
|---|---|---|---|
| amh→gaz chrF++ | 33.77 | 33.73 | −0.04 |
| gaz→amh chrF++ | 21.92 | **22.26** | **+0.34** |

**Forward direction: all but a no-op**, as expected, since normalization barely
touches Amharic input. −0.04 is nothing.

**Reverse direction: raw scored higher.** Folding U+2019 to ASCII in the Oromo
input made things slightly worse. There is a plausible mechanism: NLLB-200 was
pretrained on web text that writes the hudhaa as U+2019, which is also what
FLORES-200 does, so folding to ASCII moves the input *away* from the
distribution the checkpoint knows and fragments the subword segmentation of
affected words.

**+0.34 chrF++ on 16 sentences is noise and this is not a finding.** It is
recorded because the direction of the effect matches a mechanism rather than
contradicting one, and because it is cheap to settle properly: score raw against
conservative on a full split in Round 06, where the hypothesis is that the
project's conservative preparation is mildly counterproductive for Oromo *input*
even though it is correct for Oromo *corpus storage*.

If that holds, the resolution is not to abandon normalization but to separate the
two uses: normalize for corpus comparison and deduplication, and feed the model
the orthography it was pretrained on.
