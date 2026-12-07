# Evaluation protocol

## 1. Metrics

| Metric | Role | Why |
|---|---|---|
| **chrF++** | **Primary** | Character n-grams give partial credit for a correct stem with a wrong affix. Both our languages are morphologically rich |
| **BLEU** | Reported, secondary | Required by the assignment and needed for comparability with published work |
| Morphological error classes | Qualitative | A single score cannot distinguish a wrong tense from a wrong word |
| Human judgement | Required for any quality claim | Adequacy, fluency, semantic preservation |

chrF++ is primary and BLEU secondary **by design, stated in advance** so the
choice cannot look post-hoc. BLEU is word-level: an Amharic token differing by
one affix scores zero, which systematically understates partially correct
output for exactly our language pair (see
[`../research/literature-review.md`](../research/literature-review.md) §9).

## 2. The chrF++ implementation trap — verified

**This is the single most likely way to publish a wrong number in this project.**

Read from `sacrebleu/metrics/chrf.py` on `master`:

```python
CHAR_ORDER = 6
WORD_ORDER = 0      # <-- default is ZERO
BETA = 2
```

and the score's own name is built as:

```python
name = f'chrF{self.beta}' + '+' * self.word_order
```

**`word_order` defaults to 0, so requesting `chrf` computes chrF, not chrF++.**
chrF++ is defined by `word_order=2` (Popović 2017). A run that asks for "chrf"
and reports it as "chrF++" is reporting the wrong metric under the right name.

**Mandatory usage:**

```python
from sacrebleu.metrics import CHRF
chrf_pp = CHRF(word_order=2)          # chrF2++  — this is chrF++
chrf_plain = CHRF()                   # chrF2    — this is NOT chrF++
```

CLI equivalent:

```bash
sacrebleu REF -i HYP -m bleu chrf --chrf-word-order 2
```

The signature must show `nw:2`. **If the signature does not contain `nw:2`, the
number is not chrF++.** Signature keys are `nc` (char order) and `nw` (word
order), confirmed in `CHRFSignature`.

## 3. Signatures are mandatory

Every reported score carries its sacreBLEU signature, following Post (2018). A
bare number is not a result.

- BLEU: tokenizer, smoothing, case sensitivity, sacreBLEU version.
- chrF++: `nc`, `nw`, `beta`, sacreBLEU version.

Evaluation runs on **detokenized** output, which is what sacreBLEU exists to
make comparable.

**Our own extra requirement.** Normalization is a preprocessing decision and
therefore a tokenization decision in disguise. A score is reported together
with the normalization configuration that produced it: whether homophones were
folded, whether `fold_velar_h` was on, whether references were normalized. Two
chrF++ scores with identical signatures but different normalization are not
comparable.

**Reference normalization rule.** References are evaluated **unnormalized** by
default, because normalizing the reference changes the target the score measures
and inflates it. Where a normalized-reference score is also reported, it is
labelled as such and never compared against an unnormalized one.

## 4. Test sets

| Set | Source | Sentences | Role | Training use |
|---|---|---|---|---|
| **Primary test** | FLORES-200 **devtest** | **1,012** | Headline comparable result | **Never** |
| Validation | FLORES-200 **dev** | **997** | Model selection, early stopping | **Never** |
| In-domain test | Held-out TICO-19 **official test split** | measured in Round 02 | Public-health domain | **Never** |
| Mined held-out | Held-out slice of filtered mined data | measured in Round 02 | Domain-shift check | **Never** |

### 4.1 FLORES-200 split sizes, stated explicitly

FLORES-200 is multi-parallel, so `amh_Ethi`↔`gaz_Latn` evaluation needs no extra
data collection. Its official splits are:

| Split | Sentences | Public references | Our use |
|---|---|---|---|
| `dev` | **997** | Yes | Validation and model selection |
| `devtest` | **1,012** | Yes | **Primary test set** |
| `test` | **992** | **No, references are withheld** | **Never used** |
| **Total** | **3,001** | | |

**We do not have access to the FLORES-200 hidden test references and make no
claim to them.** The 992-sentence `test` split's references are not publicly
released; scoring against it would require the maintainers' evaluation server.
Every FLORES-200 number we report is on `dev` or `devtest`, and names which.

### 4.2 TICO-19 official splits are preserved

TICO-19 ships **predefined dev and test splits**. The protocol is:

- **The official TICO-19 test split is never used for training, tokenizer
  fitting, or validation.** It is reserved as the in-domain test set.
- **If TICO-19 dev data is used for training, that use is documented explicitly**
  in the round report and in the dataset manifest, with counts. Silently folding
  an official dev split into training would make our in-domain result
  incomparable to anyone else's.
- Split assignment is carried per record in the corpus schema, so the
  provenance of every training sentence is auditable rather than assumed.

**Two disclosures that must accompany every FLORES-200 number:**

1. FLORES-200 is **NLLB-200's own benchmark**. Our baseline measures a model on
   its home benchmark, so the baseline is plausibly flattered. This does not
   invalidate the *comparison* — baseline and fine-tuned model are measured
   identically — but it forbids claims about NLLB's general quality.
2. FLORES-200 is **English-pivoted**: all 200+ versions are translations of a
   common English source. Both sides of our pair inherit English phrasing, so
   performance on it may overstate performance on naturally-authored text.

## 5. Required experimental conditions

Every result is reported for **both directions**:

| Condition | Model | am→om | om→am |
|---|---|---|---|
| **B0** Unadapted baseline | NLLB-200 600M, no fine-tuning | required | required |
| **B1** Fine-tuned | NLLB-200 600M + LoRA | required | required |
| C1 Size comparison | NLLB-200 1.3B + LoRA | required | required |
| C2 Coverage comparison | mBART-50 adapted | if feasible | if feasible |

**B0 is the deliverable that makes everything else meaningful.** Without the
unadapted model measured on the same test set with the same metric configuration
and the same normalization, a fine-tuned score is a number with no referent.
It must be produced first.

Because B0 is measurable **without any training**, it is the first task of the
training round rather than something deferred until a model exists.

## 6. Success criteria

Stated as a rule, not a target number.

**Success is a measurable improvement of B1 over B0 on the same test set, with
the same metric signature and normalization configuration, reported in both
directions, together with the limitations.**

Explicitly **not** our criteria:

- A fixed BLEU or chrF++ threshold. Published direct Amharic↔Afaan Oromoo
  scores **do exist** (see [`../research/literature-review.md`](../research/literature-review.md)
  §11), but **none is measured on a test set we can reuse**, and none carries a
  sacreBLEU signature, so none can anchor a threshold. Any threshold would still
  be invented, and setting one would create an incentive to report whichever
  configuration reached it.
- Beating published Amharic–English scores. Belay et al.'s BLEU 37.79 is a
  different language pair and is not a comparison.
- **Beating any score in literature-review §11.** Those are historical results on
  other test sets, not comparable baselines. Two of them (BLEU 67.82 and 91.56)
  are implausible and are recorded as suspect, not as targets. The single
  external number we treat as a sanity check is the published **NLLB** result on
  this pair (am→om BLEU 4.53 / chrF 40.29; om→am BLEU 1.31 / chrF 14.78, Mamo &
  Nigatu 2026, on Yeswa-Stories). If our own B0 lands far above it on a
  comparable set, we suspect a pipeline bug or contamination before we claim
  success.

A result showing **no improvement**, or showing fine-tuning hurts, is a valid
reportable outcome. So is "mBART-50 adaptation was not feasible within budget."

## 7. Statistical reliability

- Fixed seeds, recorded per run.
- **Paired bootstrap resampling** (sacreBLEU `--paired-bs`) for B0 against B1.
  With test sets of roughly 1,000 sentences, a small score difference can be
  noise; a difference reported without a significance test is not evidence.
- Where compute allows, multiple seeds with mean and spread. If only one seed is
  affordable, that is **stated**, not hidden.

## 8. Morphological error analysis

Required by the assignment. Defined over **observable error categories**, not
over a theory of Amharic or Afaan Oromoo morphology we have not validated (see
[`../research/linguistic-analysis.md`](../research/linguistic-analysis.md) §1.4).

| Class | Description | Language relevance |
|---|---|---|
| ME1 | Correct stem, wrong inflection | Both |
| ME2 | Wrong vowel length or gemination | Afaan Oromoo — changes the word |
| ME3 | Wrong agreement (person, number, gender) | Both |
| ME4 | Wrong tense or aspect | Both |
| ME5 | Affix omitted | Both |
| ME6 | Affix added spuriously | Both |
| ME7 | Homophone spelling variant | Amharic |
| ME8 | Untranslated token copied through | Both |
| ME9 | Wrong-language output | Both — the failure mode multilingual models have |
| ME10 | Correct meaning, different lexical choice | Both — not an error; prevents inflating the count |

Protocol: a fixed random sample from the test set, annotated by a competent
speaker per language, each error assigned one class, reported as a distribution
with the sample size. ME2 is tracked separately because it is the error our
Qubee normalization invariant exists to avoid creating.

**Blocker:** this requires a competent Afaan Oromoo speaker. None is confirmed.
ME9 and ME2 can be partially automated (script detection, doubling-profile
comparison) but the rest cannot.

## 9. Human evaluation

| Dimension | Scale | Question |
|---|---|---|
| Adequacy | 1–5 | Is the source meaning preserved? |
| Fluency | 1–5 | Is the output natural in the target language? |
| Semantic preservation | binary + note | Is any meaning lost, added or reversed? |

Requirements: annotators competent in the target language; a fixed random
sample; source and both system outputs presented **blind and order-randomized**;
inter-annotator agreement reported where two or more annotators exist. With a
single annotator, that is stated and agreement is not reported.

## 10. Reporting template

Every result table states, without exception:

1. Model and checkpoint identifier
2. Adaptation method and trainable-parameter count
3. Direction
4. Test set and split
5. **Metric signature**, including `nw:2` for chrF++
6. **Normalization configuration**, for hypothesis and reference
7. Seed
8. Significance test result, where a comparison is claimed

A score missing any of these is not reportable.
