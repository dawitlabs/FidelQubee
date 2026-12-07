# Round 01 — Remediation

**Date:** 2026-12-07 · **Branch:** `round-01-foundations` · **Not pushed**

Round 01 closed as CONDITIONAL PASS. The owner's review then identified four
defects in its output. This document records each defect, the evidence that
settles it, the root cause, the fix, and the commit that carried it.

[`ROUND_01_REPORT.md`](ROUND_01_REPORT.md) and [`../journal/day-001.md`](../journal/day-001.md)
are **kept as written**, with correction banners. Rewriting them to look correct
would destroy the record of how the errors were made.

---

## A1. "No previous direct Amharic–Afaan Oromoo translation scores exist"

### Status: WRONG. Prior direct work exists, including an NLLB baseline on this exact pair.

Round 01 stated, in the report's executive summary, in the literature review, in
the journal and as blocker B4, that no published direct Amharic↔Afaan Oromoo
translation score was found, and drew the conclusion that no external baseline
existed.

### What the sources actually say

Five sources were investigated. All five were reached at a primary source except
where noted.

#### 1. Teferra Abate et al. (2018) — https://aclanthology.org/W18-3812/

Phrase-based SMT (Moses + GIZA++ + SRILM), 80/10/10 split, BLEU.

| Field | Value |
|---|---|
| Dataset size | **11,457** am–om sentence pairs |
| Provenance | Corpora built by the authors; the AAU GitHub repository is the release |
| Amharic tokens / types | 163,816 / 37,283 |
| Afan-Oromo tokens / types | 214,335 / 24,005 |
| Architecture | Phrase-based SMT, Moses |
| Direction | **Both** |
| Train/test separation | **80% train / 10% tune / 10% test**, documented |
| **BLEU am→om** | **17.79** |
| **BLEU om→am** | **13.11** |
| Reproducibility issues | No tokenizer spec, no sacreBLEU signature, split not published |
| Availability / licensing | Public GitHub, **no licence file**, README requests citation |

#### 2. Mamo & Nigatu (2026), Yeswa-Stories — https://aclanthology.org/2026.gitt-1.7/

**The single most relevant source, and the one whose omission most damaged Round 01.**

| Field | Value |
|---|---|
| Dataset size | **1,300** three-way aligned sentences (am, om, ti) |
| Provenance | English Wikipedia sentences about notable African women, translated by **human translators**, augmented with locally sourced cultural content |
| Architecture evaluated | **NLLB** and **Google Translate**, zero-shot |
| Direction | All six among three languages |
| Train/test separation | Not applicable; a zero-shot benchmark |
| **NLLB am→om** | **BLEU 4.53 / chrF 40.29** |
| **NLLB om→am** | **BLEU 1.31 / chrF 14.78** |
| Google am→om | BLEU 13.65 / chrF 49.61 |
| Google om→am | BLEU 12.43 / chrF 36.76 |
| Reproducibility issues | NLLB variant and generation settings not restated; chrF not chrF++ |
| Availability / licensing | HF `bethelhemyemane/yeswa-stories`, **NOODL licence**, **not publicly accessible** when queried |

Qualitative finding: **NLLB hallucinates content unrelated to the source** on
this pair, and Google Translate beats it in every direction on both metrics.

#### 3. Gashaw, Meron (Jimma University) — https://repository.ju.edu.et/handle/123456789/6168

| Field | Value |
|---|---|
| Dataset size / provenance | **Not stated in the abstract.** Full text not retrieved |
| Architecture | Encoder–decoder, **bidirectional GRU**, with and without attention |
| Direction | **am→om only** |
| Train/test separation | **Not stated** |
| Reported BLEU | **61.49** without attention, **67.82** with |
| Reproducibility issues | **Severe.** See assessment below |
| Availability / licensing | Thesis record; no dataset released |

#### 4. Tulu, Gelan (Addis Ababa University, 2020-03-03) — https://etd.aau.edu.et/items/a8a5d74d-1211-4262-b621-46729c7ec29f

| Field | Value |
|---|---|
| Dataset size / provenance | **Not stated in the abstract.** A POS-tagged corpus was prepared manually. Full text not retrieved |
| Architecture | Hybrid: POS-based sentence reordering + SMT (IRSTLM LM, GIZA++ TM, decoder) |
| Direction | **Both** |
| Train/test separation | **Not stated** |
| Reported BLEU | SMT **89.39% / 80.33%**; hybrid **91.56% / 82.24%** (am→om / om→am) |
| Reproducibility issues | **Severe.** See assessment below |
| Availability / licensing | Thesis record; no dataset released |

#### 5. `jeremaion/amharic-afan-oromo-parallel-text-dataset`

Not a translation-score paper, a dataset. Investigated because it was named.
**It is Google Translate output double-pivoted through English**, by its own
README, with heavy exact duplication and a self-contradictory description. Full
analysis in [`../research/dataset-registry.md`](../research/dataset-registry.md) §2.10.
**Excluded from training data.**

### Assessment: two reported results are not credible

§3 and §4 report BLEU 67.82 and 91.56 on this pair. Set against the two
credible measurements:

| Source | System | BLEU am→om | Test set |
|---|---|---|---|
| Teferra Abate et al. 2018 | Phrase-based SMT | 17.79 | Own 10% split, 11,457-pair religious corpus |
| Mamo & Nigatu 2026 | NLLB, zero-shot | 4.53 | Yeswa-Stories, 1,300 sentences |
| Gashaw (JU) | BiGRU + attention | **67.82** | Unstated |
| Tulu (AAU) | Hybrid SMT | **91.56** | Unstated |

BLEU 91.56 would imply near-perfect translation, above typical inter-human
agreement, for a low-resource pair where a strong commercial system scores
13.65. Neither thesis states its train/test separation. The likeliest
explanations are **train/test overlap**, **evaluation on training data**, a
**small and highly repetitive test set**, or a **non-standard metric** (both of
§4's figures are written as percentages, which may not be corpus BLEU).

**We do not assert which.** The full texts were not retrieved, so the cause is
unknown. Both are recorded as **unverified historical results, explicitly not
baselines and not targets.**

One finding does replicate across all four: **am→om scores above om→am in every
study**. The direction of the asymmetry is the one robust cross-study result,
even where magnitudes are not credible, and it agrees with Teferra Abate et
al.'s morphological explanation (translating *into* the morphologically richer
Ethio-Semitic language is harder).

### Historical results versus directly comparable baselines

The distinction is now written into
[`../research/literature-review.md`](../research/literature-review.md) §11.6 as
six binding rules. In summary: **none** of the five sources is a directly
comparable baseline, because no two share a test set, none carries a sacreBLEU
signature, only one reports a character-level metric, and two have undocumented
train/test separation. **BLEU figures from different test corpora are not
measurements of the same quantity and are never ranked against each other.**

The one legitimate external use is as a **sanity check**: Yeswa-Stories gives a
published NLLB score on this pair, so if our own B0 lands far above BLEU 1.31 to
4.53 on a comparable set, the first hypothesis is a pipeline bug or
contamination, not success.

### Root cause

**Absence of evidence was reported as evidence of absence.** The Round 01 search
covered arXiv and the ACL Anthology. Its own closing caveat stated that
"Ethiopian university repositories were not searched and may well contain
relevant work" — and the search was then not extended, while the conclusion was
written up as a finding in four separate documents. The caveat correctly
predicted the failure and was ignored.

Two of the five sources are in the ACL Anthology, so the search was also
incomplete within its own stated scope.

### Documents corrected

| Document | Change |
|---|---|
| `research/literature-review.md` | **New §11** (11.1–11.7): all five sources with the eight required fields, the comparability matrix, six binding rules. Closing section rewritten |
| `methodology/evaluation-protocol.md` | "No published score" replaced; added the explicit rule that no §11 score is a target, and named the NLLB sanity check |
| `methodology/ethics-and-licensing.md` | The absence-of-evidence bullet now cites this failure as its worked example |
| `rounds/ROUND_01_REPORT.md` | §0 correction table added; the two affected findings annotated in place |
| `journal/day-001.md` | Correction banner |
| `decisions/ADR-003-dataset-strategy.md` | Round 02 amendment; EthioMT and AAU blockers resolved |

---

## A2. Dataset inventory: FLORES-200 splits, TICO-19 splits, and the "3,000 pairs" claim

### A2.1 FLORES-200 split sizes

Round 01 recorded only "3,001 sentences total". The explicit figures, now stated
wherever FLORES-200 appears:

| Split | Sentences | References public? |
|---|---|---|
| `dev` | **997** | Yes |
| `devtest` | **1,012** | Yes |
| `test` (hidden) | **992** | **No** |
| **Total** | **3,001** | |

**We do not have access to the hidden test references and claim none.** Scoring
against the 992-sentence split would require the maintainers' evaluation server.
Every FLORES-200 number we report names whether it is `dev` or `devtest`.

### A2.2 TICO-19 official splits

TICO-19 ships predefined dev and test splits. Protocol now written into
`methodology/evaluation-protocol.md` §4.2:

- The **official test split is never** used for training, tokenizer fitting or validation.
- Any training use of TICO-19 **dev** data is **documented explicitly**, with counts.
- Split assignment is carried per record in the corpus schema, so it is auditable rather than assumed.

### A2.3 AAU Parallel Corpora: located

Round 01 recorded this as "no accessible canonical endpoint found". **It is a
public GitHub repository**, `AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages`,
and it contains **two direct Amharic–Afaan Oromoo directories**:

| Path | Files |
|---|---|
| `Exp III Local to Local/Spritual/jw_bible/amh_oro/` | `amh_oa.txt` (1,571,194 B), `oro_oa.txt` (1,157,814 B) |
| `Exp III Local to Local/Spritual/jw_daily/amh_oro/` | `amh_oa.txt` (655,790 B), `oro_oa.txt` (430,155 B) |

It is the release behind Teferra Abate et al. (2018), which reports **11,457**
pairs for this language pair. It carries **no licence**; the README asks users to
cite the papers. The repository's own `action_log` records that a sibling domain
was withdrawn for "repeated and un-aligned sentences", so **alignment quality is
unverified and must be measured**. Domain is entirely religious.

### A2.4 EthioMT: resolved, and it is not a source

The paper's own contribution statement reads: *"We create a new parallel corpus
for 15 Ethiopian languages **paired with English**."* Every pair is X–English, so
**there is no direct am–om subset**. The per-language sizes in its Table 1 are
X–English counts. The only URL in the body is `bible.com`; **no public release
URL is stated**. Round 01's hope that EthioMT might be the major non-mined direct
source was misplaced; the AAU corpus fills that role instead.

### A2.5 Yeswa-Stories: registered, blocked

1,300 human-translated three-way pairs, **NOODL licence**, dataset on HF at
`bethelhemyemane/yeswa-stories`. **The endpoint returned "does not exist, or is
not accessible without authentication".** Two independent unresolved questions:
can it be obtained, and does NOODL permit MT training use? **No count from it is
included in any corpus total.** Owner decision required on contacting the authors.

### A2.6 The "only ~3,000 usable training pairs" claim

**Withdrawn as unsupported.** Round 01 asserted it in six places. It is
defective on two independent grounds:

1. **It was stated before acquisition and filtering had been attempted.** How
   many of ~110,000 mined pairs survive LID, deduplication and quality filtering
   is an empirical quantity that had not been measured.
2. **It was an undercount even as an inventory.** It omitted the AAU corpus
   (11,457 reported direct pairs) and Yeswa-Stories (1,300).

Every affected document now treats corpus size as **unmeasured until Round 02
measures it**. ADR-002's model choice was re-examined and **does not depend on
the figure**: "pretrained for translation beats pretrained for span corruption"
holds across the whole low-resource range, which is why the decision stands
unchanged.

What **does** survive, because it rests on direct inspection rather than
estimation: the mined corpus is badly contaminated, demonstrated on its
*highest-scoring* rows, so margin-score filtering alone is insufficient and LID
is mandatory.

### Documents corrected

`research/dataset-registry.md` (§1 scope correction, §2.2 split counts, §2.6
EthioMT resolved, **new §2.8 AAU**, **new §2.9 Yeswa-Stories**, **new §2.10
jeremaion**, §4 assessment rewritten, §5 blockers split into resolved and open),
`methodology/evaluation-protocol.md` (new §4.1, §4.2),
`decisions/ADR-002-primary-model.md`, `decisions/ADR-003-dataset-strategy.md`,
`methodology/experimental-design.md`, `rounds/ROUND_01_REPORT.md`.

---

## A3. Homophone folding is not "reversible"

### Status: WRONG. The claim is corrected and the three properties are now separated.

Round 01 described homophone folding as "**On by default but reversible by
flag**". A many-to-one character mapping cannot be inverted.

### The correction

| Property | Definition | Folding |
|---|---|---|
| **Reversible** | Some `g` satisfies `g(normalize(x)) == x` for all `x`, using **only the output** | **No** |
| **Auditable** | Raw input retained; rules applied and per-rule edit counts recorded | **Yes** |
| **Idempotent** | `normalize(normalize(x)) == normalize(x)` | **Yes** |

`ሀ` (U+1200), `ሐ` (U+1210) and `ኀ` (U+1280) all map to `ሀ`. Given `ሀ`, the input
is unrecoverable. This is a property of the mapping, not of the implementation.

**What the flag controls:** whether the transformation is **applied**, not
whether it can be **undone**. The decision is revisable before a run; the
transformation is not invertible after one. A differently normalized corpus is
produced by re-running normalization over **preserved raw text**, which is why
raw text is retained. That is *re-derivation*, not reversal.

Qubee normalization makes **no many-to-one letter mapping**, so it loses no
phonemic information. Its one many-to-one step unifies seven apostrophe variants
to a single hudhaa, discarding an encoding choice rather than a phoneme.

### Enforcement

`NormalizationResult`'s docstring now states all three properties and why
reversibility is unattainable. `tests/unit/test_normalization_properties.py`
pins each separately across 22 tests, including:

- `test_distinct_inputs_collide_on_one_output` — the irreversibility demonstration
- `test_every_mapped_family_is_many_to_one` — over every entry in `HOMOPHONE_MAP`
- `test_raw_is_the_only_route_back`
- idempotence across both normalizers, including with `fold_velar_h` enabled
- `test_edit_counts_localize_the_lossy_step` — the audit trail identifies folding as the destructive rule

**Verified by mutation:** removing one homophone family from the fold map turns
**5** of these tests red. The tests are not vacuous.

### Root cause

Imprecise language, not a mistaken belief about Unicode. The same document
already said, correctly, that folding is "**lossy and irreversible**" in its
prose, then contradicted itself in a summary table two hundred lines later, where
"reversible" was used to mean "configurable". A conflation of a *setting* with a
*transformation*.

### Documents and code corrected

`src/fidelqubee/normalization/rules.py`, `src/fidelqubee/normalization/amharic.py`,
`tests/unit/test_normalization_properties.py` (new),
`research/linguistic-analysis.md` (wording fixed plus a new three-property
section), `methodology/ethics-and-licensing.md`,
`architecture/data-pipeline.md` ("reversible by re-derivation" → "re-derivable,
not reversible"), `rounds/ROUND_01_REPORT.md`.

---

## A4. Repository hygiene re-verification

Re-run at the start of Round 02. Commands and output in
[`ROUND_02_EVIDENCE.md`](ROUND_02_EVIDENCE.md).

| Check | Result |
|---|---|
| Tracked agent instruction files | **0** |
| `CLAUDE.md` ignored | Yes, by `.gitignore:37` |
| Tracked AI session logs or transcripts | **0** |
| `LICENSE` / `COPYING` present | **No.** Deliberate: licensing is **not finalized without owner approval**, and none was given |
| Tracked binaries, checkpoints, corpora | **0** |
| Secrets in tracked files | **0** |
| `.env.example` completeness | Pass |

**No repository licence was added.** `pyproject.toml` still carries no `license`
field, for the same reason.

---

## Commits

Recorded as separate commits, one per defect, as required.

| Defect | Commit | Subject |
|---|---|---|
| A3 | `b989835` | `fix(normalization): correct reversibility claim and pin the three properties` |
| A1 + A2 | see `git log` | `docs(research): correct the prior-work and dataset-inventory findings` |
| A4 | n/a | Verification only; evidence in `ROUND_02_EVIDENCE.md` |

---

## What Round 01 got right, and why that matters for reading this

The defects above are concentrated in **claims of absence** and in **one piece of
imprecise wording**. The findings that rested on direct measurement held up, and
one was independently corroborated:

- The mined-corpus contamination finding, demonstrated on the highest-scoring rows.
- The Oromo-to-Amharic token ratio of **1.41** measured on OPUS. Teferra Abate et
  al. (2018) report 214,335 Oromo against 163,816 Amharic tokens over the same
  11,457 sentences, a ratio of **1.31**: independent corroboration from a source
  Round 01 never read.
- The direction asymmetry (am→om easier than om→am) now replicates across all
  four prior studies.
- `michsethowusu/amharic-oromo_sentence-pairs` identified as an OPUS-NLLB
  repackaging by exact row-count match.
- Unicode provides no Ethiopic homophone folding, verified against `unicodedata`.

**The pattern is consistent and worth stating:** every defect came from
asserting something unmeasured, and every finding that survived came from
measuring. That is the standard Round 02 is held to.
