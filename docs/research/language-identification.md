# Language identification for Amharic and Afaan Oromoo

**Status:** measured, round 02. No native-speaker validation has been performed.

Every number on this page was produced by
`uv run python scripts/research/evaluate_langid.py` and is stored in
`artifacts/langid/langid-evaluation.json`.

## 1. Why this is a hard problem for this pair specifically

The two languages are easy to separate and their *contaminants* are not.

| Confusable pair | Shared script | Why a script check fails |
|---|---|---|
| Afaan Oromoo / Somali | Latin | Both Cushitic, both Latin-script, overlapping orthographic conventions |
| Afaan Oromoo / English | Latin | Same alphabet; short strings carry almost no signal |
| Amharic / Tigrinya | Ethiopic | Same abugida, large shared character inventory |

Both observed contaminants in mined `am`–`om` data sit inside these pairs:
ADR-003 recorded that two of the three *highest-scoring* OPUS-NLLB rows had an
apparently Somali target. A Unicode script test labels those rows correct.

This is the concrete content of the constraint "Unicode script checks alone are
insufficient", and §4 turns it into a number.

## 2. Candidate detectors considered

| Detector | Claimed `om` support | Why not used as the primary detector here |
|---|---|---|
| NLLB-200 LID (`lid218e.bin`, fastText) | `gaz_Latn` among 218 labels | ~1.2 GB model. Also the detector whose own pipeline produced the contaminated OPUS-NLLB rows, so using it to audit that data is circular. Worth a cross-check once bandwidth allows. |
| GlotLID (`model.bin`, fastText) | 2,000+ labels including Oromo varieties | ~1.1 GB for v3. A reasonable future cross-check; same bandwidth objection on this machine (`~705 KB/s`). |
| `langdetect` / `langid.py` | No Oromo label | Cannot express the answer. Would force Oromo into Somali, Swahili or English. |
| CLD3 | No Oromo label | Same. |
| Script detection only | n/a | Cannot separate either confusable pair. Retained as the **negative control**, §4. |
| **This project's character n-gram classifier** | `gaz` label, fitted locally | No download, auditable, trained on data whose provenance we control, and it reports a calibrated confidence. |

**Honest statement of scope.** The classifier below is not claimed to be better
than NLLB LID or GlotLID. It is claimed to be *measured*, *small*, and *free of
the circularity* of auditing NLLB-mined data with NLLB's own detector. Comparing
against those two models is an open task recorded in §7.

## 3. The classifier

Character n-gram multinomial Naive Bayes, orders 1 to 3, with a Unicode script
pre-filter and Lidstone smoothing. Implementation:
`src/fidelqubee/collection/langid.py`, detector id
`fidelqubee-charngram-nb`.

Four design decisions, each for a reason:

1. **Script pre-filter before scoring.** Ethiopic text is only ever scored
   against Ethiopic-script languages. This makes an Amharic/Oromo confusion
   structurally impossible and concentrates the model's work on the confusions
   that are actually hard.
2. **Word-boundary padded n-grams.** Word-initial and word-final sequences are
   distinguishable. Afaan Oromoo is suffixing, so much of its signal is at word
   ends.
3. **Average log-likelihood per n-gram**, not a sum. This makes the score scale
   comparable across sentence lengths, so a single confidence threshold works
   for a 4-word and a 40-word sentence.
4. **An explicit `und` label.** Text too short to judge is reported unknown
   rather than guessed. §5 shows why that matters.

**Fitted on** TICO-19's official `dev` split, 971 sentences per language.
**Measured on** TICO-19's official `test` split, 2,100 per language, 10,500 in
total. The two splits are the corpus's own; no sentence appears in both.

## 4. Measured accuracy, and the negative control

Full-sentence, 10,500 held-out sentences: **10,484 correct, accuracy 0.9985**.

| Language | Precision | Recall |
|---|---|---|
| `amh` Amharic | 0.9995 | 0.9971 |
| `gaz` Afaan Oromoo | 0.9995 | 0.9995 |
| `som` Somali | **1.0000** | 0.9995 |
| `tir` Tigrinya | 1.0000 | 0.9962 |
| `eng` English | 0.9934 | 1.0000 |

The confusion that matters most for this project — Somali text labelled Afaan
Oromoo — occurs **once in 10,500**. The largest remaining confusions are
Ethiopic-script sentences scored as English (7 Tigrinya, 6 Amharic), which are
sentences dominated by Latin-script technical tokens.

### The negative control

| Task | Accuracy |
|---|---|
| Five-way language identification | **0.9985** |
| Unicode script detection only (Ethiopic vs Latin, two-way) | **0.9169** |

The second row is not a weaker language detector. It is a detector of a
*different and easier question*, scored on the same 10,500 sentences, and it
still gets 8.3% wrong. Even a perfect score there would leave Oromoo/Somali and
Amharic/Tigrinya entirely unresolved, because those pairs share a script by
definition. That is the measured form of "script checks are insufficient".

## 5. Behaviour on short text

Mined corpora are full of fragments, so degradation on short input is the
practical limit of any character n-gram method. Measured by truncating the same
held-out sentences:

| Words kept | Accuracy | `gaz` recall | `amh` recall |
|---|---|---|---|
| 1 | 0.7130 | 0.8652 | 0.7571 |
| 2 | 0.9413 | 0.9557 | 0.9219 |
| 3 | 0.9773 | 0.9767 | 0.9648 |
| 5 | 0.9891 | 0.9895 | 0.9824 |
| 10 | 0.9959 | 0.9957 | 0.9919 |
| 20 | 0.9980 | 0.9986 | 0.9971 |
| full | 0.9985 | 0.9995 | 0.9971 |

At one word the dominant error is **abstention, not misclassification**: 974
Tigrinya, 530 English and 270 Amharic one-word strings are returned as `und`.
The classifier declines rather than guessing, which is the behaviour we want in
a filter, but it means **a single-word pair cannot be language-checked** and
must be judged on other grounds.

Accuracy by reported confidence, as a calibration check:

| Confidence bucket | n | Accuracy |
|---|---|---|
| 1.0 | 10,431 | 0.9988 |
| 0.9 | 68 | 0.9412 |
| 0.7 | 1 | 1.0000 |

Confidence tracks correctness in the right direction. The 0.60 threshold used by
`FilterConfig.min_lid_confidence` is therefore conservative rather than tuned.

## 6. What the detector found in the real corpus

Applied to the built corpus, the detector's disagreements concentrate exactly
where provenance predicts they should, which is the strongest available evidence
that it is measuring something real rather than producing noise. The per-dataset
contamination figures are in
[`../methodology/data-quality.md`](../methodology/data-quality.md).

## 7. Limitations, stated plainly

1. **Measured on clean prose, applied to messier data.** TICO-19 is
   professionally translated public-health text. Accuracy on mined web text is
   **not** established by this measurement and is probably lower.
2. **The dialect question is open.** TICO-19 labels its Oromo as the
   macrolanguage `om`. NLLB's `gaz_Latn` is specifically West Central Oromo.
   Whether the `gaz` label here means `gaz_Latn` is **not** established by any
   measurement on this page; it needs native-speaker judgement. This is the
   single most important open item.
3. **Five labels is a closed world.** A sentence in a sixth language is forced
   into one of the five. Somali and Tigrinya were chosen because they are the
   *observed* contaminants, not because they are the only possible ones.
4. **No human validation.** No label on this page is a linguistic ruling; each
   is this classifier's output. The review instrument that would change that is
   specified in [`../methodology/human-evaluation.md`](../methodology/human-evaluation.md)
   and is **awaiting participants**.
5. **No comparison against NLLB LID or GlotLID has been run.** Both are
   ~1.1–1.2 GB on a `~705 KB/s` link. Until that runs, no claim is made about
   relative accuracy.

## Reproducing

```bash
uv run python scripts/research/evaluate_langid.py
# writes artifacts/langid/langid-model.json
#        artifacts/langid/langid-evaluation.json
```
