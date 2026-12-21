# Dialect analysis

```bash
uv run python scripts/research/audit_langid.py    # artifacts/round03/langid-audit.json
```

## 1. The question

`gaz_Latn` is the NLLB-200 code for **West Central Oromo**, one variety within
ISO 639-3 `orm` (Oromo, macrolanguage). Building a system on that code and
describing it as Afaan Oromoo translation overclaims unless the corpus is
actually West Central, or unless the limitation is disclosed.

Round 02 recorded Oromo dialect coverage as unknown. This round tried to resolve
it and could not. **The answer is still unknown, and it is now unknown for
stated reasons.**

## 2. Zero records carry a dialect label

Measured: **0 of 14,236** corpus records, and **0 of 2,100** language-identification
evaluation sentences, carry any dialect annotation. No source supplies one. The
AAU corpora are line-aligned text files with no metadata beyond line number;
TICO-19 labels language, not variety.

So the corpus's variety composition cannot be read off its metadata, because
there is none to read.

## 3. The language identifier cannot answer it either

The classifier reproduces its reported accuracy exactly: **10,484 of 10,500 =
0.9985**, macro F1 0.9985 across six languages at 2,100 sentences each. On
language identification it is strong. On variety it is silent, and two measured
behaviours show it cannot be pressed into service.

**It never abstains on mixed-language text.** Four blends were constructed from
real sentences. Abstention rate: **0.0000** on all four. On a Afaan Oromoo and
Somali blend it split 1,132 to 968, which is a near coin flip answered with
confidence. For a filtering gate that is worse than abstaining, because a
confident wrong label is acted on.

**It is a script-and-profile detector, not a dialect model.** It was never
trained to distinguish Oromo varieties and has no label for them. Asking it
which variety a sentence is would be asking a question outside its output space.

Per-language confusion, each rate divided by the support of its true label
(2,100) rather than by the whole evaluation corpus:

| confusion | count | rate |
|---|---|---|
| tir to eng | 7 | 0.00333 |
| amh to eng | 6 | 0.00286 |
| gaz to eng | 1 | 0.00048 |
| **som to gaz** | **1** | **0.00048** |
| tir to amh | 1 | 0.00048 |

The Somali-to-Oromo false-positive rate is 1 in 2,100 Somali sentences. Dividing
by the 10,500-sentence corpus instead would have reported 0.0001 and made a
Somali-specific risk look like a corpus-wide non-issue.

Short text degrades it as expected: on the first three words accuracy falls to
0.9773, abstention 0.0002. Calibration is good, expected calibration error
0.00154.

## 4. A measured non-finding about circularity

Phase A raised the possibility that the evaluation was circular. Checked
directly, and the looser framing was wrong: the fitting and evaluation sets are
genuinely disjoint, with **zero exact overlap** in all five languages and
near-duplicate overlap only in English (5) and Tigrinya (1).

The real coupling is corpus membership, which is different and worth stating
plainly. **942 of 971 fitting pairs (97.0%)** are corpus records, and **2,045 of
2,100 evaluation sentences (97.4%)** are corpus records, all of them in our test
split. So 0.9985 is accuracy on text drawn from the same three sources as the
corpus. It is not an estimate of accuracy on Afaan Oromoo text in general, and
certainly not on web-mined text from an unknown variety.

A measurement artifact in the first version of this audit is recorded because it
would have been reported as a finding: matching raw TICO-19 strings against
`record.text()`, which returns normalized text, produced corpus overlap of 62%
Amharic against 28% Oromo. That was measuring how much each normalizer rewrites,
not overlap. Against the raw side both are about 97%, and the audit now matches
on raw text and reports the normalized-side match beside it.

## 5. What remains unknown, precisely

- Whether the corpus is West Central Oromo, another variety, or a mixture.
- Whether `gaz_Latn` is the right target code for this corpus.
- Whether the AAU translations and the TICO-19 translations are in the same
  variety as each other.

None of these can be answered by any instrument this project has. All three are
in the annotation rubric's `dialect_observation` field, which is the only route
to them:
[`../methodology/human-evaluation.md`](../methodology/human-evaluation.md).

## 6. Disclosure obligation

Until a bilingual reviewer has read the sample, every statement this project
makes about Afaan Oromoo must carry the limitation that the variety is
unverified. The corpus is recorded in
`docs/releases/fidelqubee-corpus-v1-rc1.json` with
`dialect-coverage-unknown` as an open, measured limitation at medium severity,
rather than as a caveat in prose that a later reader might miss.
