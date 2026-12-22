# Baseline results

The first measured translation scores in this project. **No fine-tuning.**
`facebook/nllb-200-distilled-600M` at revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d`, read-only, scored against
unmodified FLORES-200 references.

```bash
nice -n 19 uv run python pipeline/07_app/fq.py benchmark \
  --split devtest --direction "amh_Ethi->gaz_Latn" --limit 100 \
  --beams 2 --preparation conservative --threads 2 --batch-size 1 --resume
nice -n 19 uv run python pipeline/05_eval/run_baseline.py
```

Artifacts: `artifacts/round05/predictions/*.jsonl`,
`artifacts/round05/baseline-scores.json`.

## Read this section before reading any number

Four things make the difference between these figures being informative and
being misleading, and all four are measurements rather than caveats.

### 1. The results are PARTIAL, and a subset is never labelled with the split's name

A complete devtest run in both directions is **26.08 hours** on this machine at
beam 4, measured ([ROUND_05_EVIDENCE.md](../rounds/ROUND_05_EVIDENCE.md) §6). It
was not run. Every score here covers a prefix of the split, is marked
`"status": "PARTIAL"`, carries `hypotheses_scored` against
`expected_examples_in_split`, and is scored against a **re-hashed subset** whose
`content_sha256` differs from the full split's. There is no path in
`run_baseline.py` that lets a subset score inherit the split's identity.

### 2. Zero is the wrong reference point; the random-pairing floor is the right one

`shuffled_reference` pairs real target sentences with the wrong sources. It is
the score a system earns for emitting fluent target-language text that
translates nothing.

| direction | random-pairing chrF++ |
|---|---|
| `amh_Ethi->gaz_Latn` | **16.389** |
| `gaz_Latn->amh_Ethi` | **5.665** |

A result near its own direction's floor has not been shown to translate.

### 3. The two directions' chrF++ values are not comparable to each other

That the floors differ by a factor of three is the whole reason. chrF++ counts
character n-grams and Ge'ez syllabary characters are far more distinctive than
Latin letters, so random Amharic pairs share far fewer n-grams than random Oromo
ones. A higher raw chrF++ on amh→gaz does **not** mean that direction is better.

Where the two directions need comparing, the margin over each one's own floor is
the figure to use, and even that is an informal comparison rather than a
calibrated one.

### 4. amh→gaz chrF++ carries an orthographic penalty that is not an error

The benchmark writes the Afaan Oromoo hudhaa as **U+2019** in 2,113 of 2,199
occurrences (96.1%), across **1,262 of 2,009 rows (62.8%)**. The checkpoint
writes ASCII **U+0027** and **U+02BC**, inconsistently. chrF++ compares
characters, so each one is a mismatch inside an otherwise correct word.

**Measured, the effect is small: +0.6338 chrF++ for `amh_Ethi->gaz_Latn` and
exactly 0.0 for `gaz_Latn->amh_Ethi`**, despite touching 33 of 40 scored rows.
With char_order 6 a sentence contributes hundreds of n-grams and one character
spoils at most six per order, so a widespread one-character disagreement costs
well under a point. The concern was worth measuring and the measurement bounds
it.

References are scored **unmodified** regardless — editing a reserved benchmark's
references to match a model's habits destroys its value as a comparison point.
The size of the effect is reported separately as `orthographic_sensitivity`:
the same hypotheses and references scored again with apostrophe-like codepoints
folded on both sides, and the chrF++ difference between the two. That figure is
labelled a diagnostic and is never a reported result.

Anyone comparing these numbers against a published NLLB baseline on this pair
needs to know whether that pipeline normalized apostrophes. Ours does not.

## Metric configuration, frozen before the run

| | |
|---|---|
| Primary | **chrF++** — `char_order=6`, `word_order=2`, `beta=2` |
| Secondary | BLEU, and spBLEU with `tok:flores200` |
| Confidence intervals | bootstrap, 1,000 resamples, seed 20051208 |
| Case | mixed, recorded as `case:mixed` in every signature |
| References | 1, unmodified |

chrF++ is primary because BLEU over a morphologically rich language with a small
sample sits near zero for every system, and a choice between numbers that are all
almost zero is a choice made by noise. The BLEU figures below are reported
because the brief asks for them, not because they discriminate.

Every signature is captured **after** scoring, because SacreBLEU's
`get_signature()` raises until a metric has seen data. Each recorded signature
therefore provably describes a computation that ran.

### Decoding configuration

`beam2`, `conservative` preparation, selected on the **dev** split only. devtest
was not read during selection, and the artifact records
`devtest_was_read: false`.

**The selection is not decisive** — the margin was 0.524 chrF++ over 16 sentences
per direction, with all six candidates inside 1.236 points. See
[decoding-experiments.md](decoding-experiments.md). `beam2` is used because a
benchmark run needs one configuration and a fixed rule beats a preference, not
because it is established as best.

## BLEU with `tok:13a` understates both languages by roughly threefold

Measured on the same predictions, same references, same run:

| direction | BLEU (`tok:13a`) | spBLEU (`tok:flores200`) | ratio |
|---|---|---|---|
| `amh_Ethi->gaz_Latn` | **3.189** | **6.568** | 2.1x |
| `gaz_Latn->amh_Ethi` | **4.419** | **14.423** | 3.3x |

`tok:13a` is a light regex tokenizer built around European-language whitespace
and punctuation. Against these two languages it fails in two different ways at
once:

- **Afaan Oromoo is agglutinative.** `tok:13a` keeps whole words as units, so a
  hypothesis that gets the stem right and one suffix wrong scores zero on every
  n-gram containing that word. There is no partial credit for a nearly-right
  word.
- **Amharic is written in a syllabary with no inter-word punctuation that
  `tok:13a` knows.** Its segmentation of Ge'ez text does not correspond to
  anything morphological.

spBLEU uses FLORES-200's own 256k-piece sentencepiece model, which segments into
subwords in both scripts, so a nearly-right word earns most of its n-grams.

**Consequence for reading this document and for comparing against other work:**

- The **BLEU** column is reported because the brief asks for it. On these
  languages at this sample size it discriminates poorly and should not be used
  to compare systems.
- **spBLEU is the BLEU-family figure comparable with published FLORES-200
  results**, which is what it was introduced for.
- **chrF++ remains primary** here, because it is character-based and so avoids
  the tokenization question entirely.

A reader comparing a BLEU number from this project against a BLEU number from a
paper must check which tokenizer the paper used. Every signature in
`artifacts/round05/baseline-scores.json` records ours explicitly, which is the
reason signatures are captured and stored rather than summarized.

## The scores

Official FLORES-200 **devtest**, 40 of 1,012 rows per direction (**3.95%**),
`beam2` with `conservative` preparation. **PARTIAL** in both directions.

### `amh_Ethi->gaz_Latn`

| metric | score | 95% CI |
|---|---|---|
| **chrF++** | **29.894** | [27.334, 32.881] |
| chrF | 35.417 | |
| spBLEU | 6.568 | |
| BLEU | 3.189 | [0.954, 5.934] |

| | |
|---|---|
| Random-pairing floor | 16.389 |
| **chrF++ margin over the floor** | **+13.505** |
| chrF++ attributable to the hudhaa codepoint | +0.6338 |

### `gaz_Latn->amh_Ethi`

| metric | score | 95% CI |
|---|---|---|
| **chrF++** | **22.726** | [18.892, 26.269] |
| chrF | 25.093 | |
| spBLEU | 14.423 | |
| BLEU | 4.419 | [2.336, 6.316] |

| | |
|---|---|
| Random-pairing floor | 5.665 |
| **chrF++ margin over the floor** | **+17.060** |
| chrF++ attributable to the hudhaa codepoint | **0.0** |

Signatures, identical across both directions:

```
chrF++   nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0
chrF     nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
spBLEU   nrefs:1|case:mixed|eff:no|tok:flores200|smooth:exp|version:2.6.0
BLEU     nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
```

## What these scores support, and what they do not

### The model is translating, in both directions

Both chrF++ confidence intervals sit entirely above their own direction's
random-pairing floor: [27.3, 32.9] against 16.389, and [18.9, 26.3] against
5.665. **That is the claim this round establishes**, and it is the claim the
floor controls exist to make testable. A system emitting fluent target-language
text that translated nothing would land at the floor, and neither direction's
interval reaches it.

### The raw scores invert the directions, and the margins do not separate them

`amh_Ethi->gaz_Latn` scores chrF++ **29.894** and `gaz_Latn->amh_Ethi` scores
**22.726**. Read naively that says the forward direction is much stronger.
Against each direction's own floor the ordering reverses: **+13.505** forward
against **+17.060** reverse.

Neither reading should be reported as a finding. Propagating the chrF++
intervals through the floors gives roughly [10.9, 16.5] and [13.2, 20.6], which
**overlap substantially**. The honest statement is that this round does not
establish either direction as stronger, and that anyone who compares the raw
29.894 against the raw 22.726 is comparing two different scales.

### BLEU is uninformative at this sample size

The forward direction's BLEU interval is **[0.954, 5.934]** — the upper bound is
six times the lower. A metric whose interval spans a factor of six cannot
support a comparison. chrF++ is primary for this reason, and the BLEU figures are
reported because the brief asks for them.

### Everything here is 3.95% of one split

Each figure covers 40 of 1,012 rows, scored against a re-hashed subset. The
interval widths are the direct consequence: ±2.8 chrF++ forward and ±3.7
reverse. A full run would narrow them by roughly a factor of five, and it is
26.08 measured hours away on this machine.
