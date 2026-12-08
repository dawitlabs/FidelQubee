# Round 05: Baseline translation and experimental infrastructure

**Group 02 — direct bidirectional Amharic ⇄ Afaan Oromoo, no English pivot.**

Branch `round-05-baseline-translation`. Not pushed, not merged.

## Executive summary

**Classification: CONDITIONAL PASS.** 14 of 15 acceptance criteria met, one
partially met, with the blocker measured rather than asserted.

The round produced what it existed to produce: **real translations from the
official NLLB-200 checkpoint, in both directions, scored with real metrics
against an uncontaminated benchmark**, plus the infrastructure to do it
reproducibly at scale once a GPU is available.

### The result

| | chrF++ | 95% CI | own floor | margin | spBLEU |
|---|---|---|---|---|---|
| `amh_Ethi->gaz_Latn` | **29.894** | [27.334, 32.881] | 16.389 | **+13.505** | 6.568 |
| `gaz_Latn->amh_Ethi` | **22.726** | [18.892, 26.269] | 5.665 | **+17.060** | 14.423 |

FLORES-200 devtest, 40 of 1,012 rows per direction (**3.95%, PARTIAL**), beam 2,
no fine-tuning.

**Both intervals sit entirely above their own direction's random-pairing floor.**
That is the claim this round establishes: the checkpoint translates, both ways.
It does **not** establish either direction as stronger — the margins' intervals
overlap, and the raw scores order the directions opposite to the margins.

### The finding that mattered most

**Round 04's language ids were wrong by one, and it would have silently
invalidated Round 06.** `amh_Ethi` was recorded as 256010, which is `apc_Arab`
(North Levantine Arabic); `gaz_Latn` as 256136, which is `ory_Orya` (Odia). The
published ids are 256009 and 256135.

Round 04's check — that both codes "resolve to real ids" — passed, because in a
202-language model almost every id in that range *is* a real token. Forcing
256136 on `ሰላም ነህ?` returns `ଶାନ୍ତି କ'ଣ?` in Odia script; forcing the correct
256135 returns Afaan Oromoo. A fine-tuning run on the old configuration would
have conditioned the encoder on Arabic, asked the decoder for Odia, converged
without complaint, and scored near zero for no visible reason.

Fixed, gated by 9 tests, and recorded in
[ADR-008](../decisions/ADR-008-published-language-ids.md). Every Round 04
tokenizer measurement survives: content piece ids are byte-identical and
fertility re-measures at exactly 2.2666 and 2.2723.

### The methodological finding

**The chrF++ random-pairing floor is not one number.** Wrong sentences in the
right language score **16.389** against Oromo references and **5.665** against
Amharic ones — a factor of three, because chrF++ counts character n-grams and
Ge'ez syllabary characters are far more distinctive than Latin letters.

Any comparison of this pair's two directions by raw chrF++ is therefore invalid.
This was not anticipated; it came out of running the controls in both directions
instead of once, which cost about a minute.

### The blocker

**A complete benchmark is 26.08 measured hours of CPU** for both splits in both
directions, on a machine with no GPU and none purchased. A bounded prefix was run
instead and is labelled PARTIAL everywhere, against a re-hashed subset that
cannot claim the split's identity. `scripts/remote_benchmark.py` is prepared and
contract-verified against the local reader for a GPU session; it has not been
run.

### Blockers retained

**11,251 pairs (79.03% of the corpus) still have unresolved training
permissions**, and **0 of the prepared worksheet rows are annotated** — the
project has no bilingual reviewers. Both gates still exit 1. The corpus grew
from 819 to 1,034 authorized pairs by vetting a separately licensed source, not
by weakening a gate.

**No model output is described as a correct translation anywhere in this round.**

### Where the round corrected itself

Four times, and each is recorded in place rather than quietly fixed:

- **The decoding selection was reported as decisive and is not.** A 0.524 chrF++
  margin over 16 sentences, with six candidates inside 1.236 points. The
  decisiveness rule now requires sample size; the verdict was recomputed from the
  stored scores rather than edited.
- **Two error detectors were withdrawn after being run.**
  `named_entity_alteration` fired on 40 of 40 — both directions are cross-script,
  so a correct translation transliterates a name rather than copying it.
  `negation_change` flagged 12 of 40 and all three inspected were false
  positives, because Amharic negation is prefixal and fuses with tense and mood.
  Five of twelve categories now have no automatic detector, which is a
  worse-looking inventory and a more honest one.
- **The hudhaa penalty was overstated before it was measured.** The benchmark
  writes U+2019 and the checkpoint writes ASCII and U+02BC, disagreeing on 33 of
  40 scored rows — and it is worth **+0.6338 chrF++** forward and **0.0**
  reverse. Real, widespread, under a point.
- **A committed 241-line document was overwritten and recovered.**
  `ethics-and-licensing.md` was written whole with a heredoc without checking
  whether it existed. Caught from `git status`, restored with
  `git show HEAD:<path>`, and the round's material is now a 95-line addition.

### Not done

Fine-tuning is designed and **not begun**. Nothing has been pushed or merged.
## Git status

Branch `round-05-baseline-translation`, created from the verified Round 04 tip.

**Nothing has been pushed and nothing has been merged.** The brief requires
explicit approval for both and none has been given.

No corpora, checkpoints, tokenizer binaries, adapters or tokens are tracked.
Verified: `artifacts/*` and `data/benchmarks/*` are matched by `.gitignore`, and
`git status` reports nothing under either. No AI agent instruction file,
configuration or transcript is tracked; `CLAUDE.md` remains ignored.

## 1. Round 04 verification

```bash
uv run python scripts/verify_round04.py   # exit 0
```

**75 checks, 0 CONTRADICTED**, 71 REPRODUCED, 2 DRIFT, 2 DRIFT_BEYOND_TOLERANCE.
56 recomputed from source data, 19 read from a committed artifact.

The two beyond tolerance are tokenizer training timings, which are load
dependent and were re-measured on a busier machine. Nothing measured about the
data or the vocabularies contradicted Round 04.

Five corrections are carried in the script's own table. Four were recorded in
Round 04. The fifth is this round's central finding.

## 2. The language-id defect

**This is the most consequential result of the round, and it invalidates a
configuration Round 04 would have handed to training.**

Round 04's tokenizer directory had no `tokenizer.json`, so the loader rebuilt the
vocabulary from `sentencepiece.bpe.model` and re-added the 202 language codes
itself. The rebuild put `<mask>` at 256001 and shifted every code up by one.

| token | published | Round 04 | what Round 04's id is |
|---|---|---|---|
| `amh_Ethi` | **256009** | 256010 | `apc_Arab`, North Levantine Arabic |
| `gaz_Latn` | **256135** | 256136 | `ory_Orya`, Odia |
| `eng_Latn` | 256047 | 256048 | — |
| `<mask>` | 256203 | 256001 | — |

Round 04's own check — assert both codes "resolve to real ids" — passed. They
were real ids of other languages. In a 202-language model almost every id in
that range is a real token, so existence is nearly vacuous as a check.

Confirmed against the checkpoint by forcing three different target ids on one
sentence, `ሰላም ነህ?`:

| forced id | output |
|---|---|
| 256135, published `gaz_Latn` | `Nagaa kan qabdu siʼa taʼu, …` — Afaan Oromoo |
| 256136, Round 04's id | `ଶାନ୍ତି କ'ଣ?` — **Odia script** |
| 256047, `eng_Latn` control | `Are You Peaceful?` |

A training run on Round 04's configuration would have conditioned the encoder on
North Levantine Arabic and asked the decoder for Odia. It would have converged,
shown nothing unusual in its loss curve, and scored near zero for no visible
reason.

**Fixed:** `tokenizer.json` is pinned, `PUBLISHED_LANGUAGE_IDS` is verified on
every load, and a missing required artifact raises rather than triggering a
silent rebuild. [ADR-008](../decisions/ADR-008-published-language-ids.md)
supersedes ADR-006's load-time assertion; the rest of ADR-006 stands.

**Nothing Round 04 measured is lost.** The shift affects only the codes appended
after the sentencepiece vocabulary, so content piece ids are byte-identical and
fertility re-measures at exactly 2.2666 and 2.2723. The defect was in the
conditioning, not the vocabulary.

Gate: `tests/test_published_language_ids.py`, 9 tests.

## 3. Corpus expansion

```bash
uv run python scripts/expand_wikimedia.py   # exit 0
```

| | |
|---|---|
| Moses lines acquired | 748 |
| **One source sentence against one target sentence** | **324** |
| Accepted | **219** |
| Quarantined | 527 |
| Excluded | 2 |

**748 lines were never 748 sentence pairs.** The cesAlign file records link
arity, and `xtargets="1;16 17 18"` is one source sentence against three targets:
usable text, not a usable sentence pair. 424 records are quarantined on that
basis rather than discarded.

### Contamination, measured in both directions

| check | result |
|---|---|
| Exact overlap with FLORES-200 dev or devtest | **0** |
| Near-duplicate Jaccard, threshold 0.60 | **0**; highest observed 0.1013 |
| Single-sided overlap | 0 |
| Cross-source pair duplicates | 0 |
| Reverse-direction leakage | 0 |

Shared Wikimedia provenance was treated as evidence of neither contamination nor
independence: FLORES-200 draws on Wikinews, Wikijunior and Wikivoyage, this
corpus on Wikipedia article text. That is an argument; the table is the
demonstration.

### The governance gates did not move

| | before | after |
|---|---|---|
| Authorized training pairs | 819 | **1,034** |
| Authorized sentence sides | 1,638 | **2,068** |
| `training_permission_unresolved` | 11,251 | 11,251 |
| Sufficient for custom vocabulary (10,000 sides) | false | false |
| Human validation | 0/360 | 0/360 |

`build_training_manifest.py` still exits 1. The new records passed the gate; the
gate was not weakened.

## 4. Checkpoint acquisition

| | |
|---|---|
| Repository | `facebook/nllb-200-distilled-600M` |
| Revision | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| License | **CC-BY-NC-4.0** |
| Files verified against the publisher's digests | **7 of 7** |
| Weight file | `pytorch_model.bin`, 2,460,457,927 bytes |
| sha256 | `c266c2cf…eefcc42` |
| safetensors at this revision | **does not exist** |

**Two digest kinds, used correctly.** The Hub serves LFS files with an
`x-linked-etag` carrying a sha256, and small files with an `ETag` carrying a git
blob SHA-1 — `sha1("blob <size>\0" + content)`. Comparing a small file's content
sha256 against its ETag fails in a way that looks like corruption. Three files
are verified by sha256 and four by git blob SHA-1, recorded per file.

## 5. Inference architecture

`fidelqubee.inference` with two modules: `artifacts` for supply-chain
verification, `session` for loading and translation. `fidelqubee.evaluation` with
`metrics`, `runner` and `baselines`.

Direct translation only. Exactly two directions exist, and `direction()` refuses
everything else — including `eng_Latn->gaz_Latn`, which the checkpoint would
happily serve. There is no English pivot anywhere in the call path.

### The guard that matters

`src_lang` is a mutable attribute on the tokenizer, so a session shared between
directions can leak conditioning across batches — a defect producing a model
that works one way and not the other, for a reason no loss curve shows.

The check reads the **encoded tensor**, not the attribute that was supposed to
set it:

```python
first = {int(row[0]) for row in input_ids}
if first != {expected}:
    raise LanguageStateError(...)
```

Verifying the attribute would verify that the assignment happened, which is not
the question. 20 tests in `tests/test_inference_session.py`.

## 6. Evaluation engine

SacreBLEU with full signatures. chrF++ is `word_order=2`, `char_order=6`; spBLEU
uses `tok:flores200`. Every signature is captured **after** scoring, because
`get_signature()` raises until a metric has seen data — which makes each
recorded signature provably describe a computation that ran.

Predictions are keyed by identifier, never by position, and the identifier is
derived from the benchmark's `pair_id` plus the direction. Appends are atomic
(`mkstemp`, `fsync`, `Path.replace`), and a run killed mid-write leaves a
partial final line that is dropped rather than parsed.

`configuration_hash` covers model, revision, generation settings, preparation,
benchmark content hash and direction, so a resume cannot silently mix two
configurations. A partial run is re-hashed as its own subset and can never claim
the full split's identity.

**The split distinction needed its own code.** Every benchmark row's project
`split` field reads `test`, so keying on it would collapse 997 dev and 1,012
devtest sentences into one set. `official_split()` reads `doc_id`. Measured: all
2,009 rows carry a `doc_id` suffix, 997 dev and 1,012 devtest, and the two share
no example id and no source string.

## 7. Diagnostic controls, and the floor that is not one number

```bash
uv run python scripts/run_baseline.py
```

FLORES-200 dev, 200 examples, both directions.

| control | amh→gaz BLEU | amh→gaz chrF++ | gaz→amh BLEU | gaz→amh chrF++ |
|---|---|---|---|---|
| `reference` | 100.000 | 100.000 | 100.000 | 100.000 |
| `source_copy` | 0.347 | 0.871 | 0.348 | 1.182 |
| **`shuffled_reference`** | 0.103 | **16.389** | 0.052 | **5.665** |
| `empty` | 0.000 | 0.000 | 0.000 | 0.000 |

**The random-pairing floor differs by a factor of three between the two
directions, and that was not anticipated.** `shuffled_reference` pairs real
target sentences with the wrong sources, by rotation rather than random shuffle
so no sentence can accidentally keep its own reference. chrF++ counts character
n-grams, and Ge'ez syllabary characters are far more distinctive than Latin
letters, so random Amharic pairs share far fewer n-grams than random Oromo ones.

The consequence is a reporting rule: **a raw chrF++ comparison between the two
directions is meaningless.** Every score below is reported against its own
direction's floor, and the two directions' absolute values are not compared.

`reference` at exactly 100.000 is a real check, not a tautology: it goes below
100 if identifier-keyed alignment misorders hypotheses against references.

## 8. Bidirectional smoke test

```bash
nice -n 19 uv run python scripts/smoke_translate.py \
  --threads 2 --beams 4 --max-new-tokens 96 --batch-size 2
```

36 probes, 16 amh→gaz and 20 gaz→amh, across greeting, everyday, question,
negation, numerals, proper_name, inflection, mixed_script, long_sentence,
long_vowel, gemination and hudhaa. Real outputs, recorded with source, direction,
input and generated token counts, decoded output, time, full generation
configuration, revision and warnings.

**35 of 36 mechanically clean.** A sample:

| source | output |
|---|---|
| `አልመጣም።` | `Ani hin dhufne.` |
| `ውሃ የለም።` | `Bishaan hin jiru.` |
| `ሦስት ልጆች አሉት።` | `Ijoollee sadii qaba.` |
| `አዲስ አበባ የኢትዮጵያ መዲና ናት።` | `Addis Ababa magaalaa guddoo Ityoophiyaa ti.` |
| `የ WHO ሪፖርት ዛሬ ወጣ።` | `Gabaasni WHO guyyaa har'aa ba'eera.` |
| `Bishaan hin jiru.` | `ውኃ የለም።` |
| `Hiriyaan koo waggaa saddeet booda deebi'e.` | `ጓደኛዬ ከስምንት ዓመት በኋላ ተመለሰ።` |
| `Finfinnee magaalaa guddoo Itoophiyaa ti.` | `ፊንፊኔ የኢትዮጵያ ዋና ከተማ ናት።` |

**No output is called a correct translation.** The script reports string
properties and says so in its own payload. The English glosses on the probes are
labelled author-supplied and not native-speaker validated.

### What the smoke test found

**The detector that fired was the detector's fault.** The single unclean probe
had source `ከሰማንያ` (eighty, spelled out) and output `80`. The digit sequences
differ, so the check fired, and the translation is correct. The category was
renamed `digit_sequence_changed` and its finding now carries the caveat in its
own `detail` field, because a category called `numeral_alteration` makes a tally
read as an error count. The case is pinned by a test.

**Phrase cycling needed its own detector.** At beam 4 the checkpoint rendered
`ሰላም ነህ?` as `Nagaa kan qabdu si'a ta'u,` three times over — which has a longest
adjacent repetition run of **1**. A neighbour-only repetition check passes it.
The n-gram cycle detector catches it, and the test suite pins that exact string.

**Hudhaa is written two ways, and it costs score.** Counting apostrophe-like
codepoints:

| codepoint | in the model's output | in the benchmark's Oromo side |
|---|---|---|
| U+0027 APOSTROPHE | **15** | 67 (3.0%) |
| U+02BC MODIFIER LETTER APOSTROPHE | 1 | 0 |
| U+2019 RIGHT SINGLE QUOTATION MARK | 0 | **2,113 (96.1%)** |

**1,262 of 2,009 benchmark rows (62.8%) contain a hudhaa**, the benchmark writes
it as U+2019, and the model writes ASCII. chrF++ charges for every one of those
characters and for the n-grams spanning them, so amh→gaz chrF++ carries a
systematic penalty that is not a translation error. References are still scored
**unmodified** — editing a reserved benchmark to suit a model's habits destroys
its value as a comparison point — and the size of the effect is reported
alongside as `orthographic_sensitivity`.

`OromoNormalizer` already folds all three forms to ASCII while preserving vowel
length and gemination. Verified, not assumed.

## 9. Computational feasibility, and the blocker

```bash
nice -n 19 uv run python scripts/measure_inference.py   # exit 0
```

| | |
|---|---|
| Cold tokenizer load | 4.748 s |
| Cold model load | 2.486 s |
| **Peak resident (VmHWM)** | **5,043.2 MiB** of 15.49 GiB |
| Session mean over 78 sentences | 11.17 s/sentence |

### By source length, greedy — the one clean trend

| source tokens | s/sentence |
|---|---|
| 1-15 | 2.24 |
| 16-30 | 3.95 |
| 31-50 | 4.82 |
| 51-400 | 6.79 |

### By thread count

| threads | s/sentence |
|---|---|
| **2** | **6.74** |
| 4 | 7.19 |

**2 threads beat 4.** The i5-6300U has 2 physical cores and 4 hyperthreads, and
GEMM-bound decoding gains nothing from sharing an execution unit. Later runs
used `--threads 2`.

### What is not measurable here

Beam 4 on amh→gaz was timed twice at **23.36 s** and **15.42 s** per sentence —
same configuration, same sentences, a 52% spread. The machine was carrying the
owner's own workload throughout at load averages of 4 to 9 on 4 cores. The
artifact's `relative_spread: 0.0` fields are an artifact of `repeats=1`: with one
timing after the warm-up discard there is no variance to compute, and reporting
0.00 would be false precision.

Batch size is also inconclusive: 6.34, 14.90 and 7.60 s/sentence at batches 1, 2
and 4, with no readable trend. Batching pads to the longest sentence in the
batch, and whatever real effect exists is smaller than the contention. Reported
as inconclusive rather than fitted.

### The blocker

| | |
|---|---|
| FLORES-200 dev, one direction | ~6.5 h |
| devtest, one direction | ~6.6 h |
| **Both splits, both directions, beam 4** | **26.08 h** |

Using the session mean instead of the slowest figure gives roughly 12.5 h.
**Either number rules out a complete CPU benchmark in this round.** Greedy is
about 2x faster and does not change the conclusion.

**No computing resources were purchased and no GPU access is claimed.**
`scripts/remote_benchmark.py` is prepared for a Kaggle or Colab GPU session:
274 lines, no `fidelqubee` imports (verified by AST — stdlib plus torch,
transformers and `huggingface_hub` only), it verifies the published language ids
and the weight sha256 itself, checks the source language at tensor level, and
writes resumable atomic predictions in the format `run_baseline.py` reads. Its
identifier construction and split derivation were verified line-for-line against
the local reader, and the local reader's `source_record_id` fallback was mirrored
into it so the two cannot diverge later.

It has not been run. A `--help` exit 0 and a verified output contract are what
this round establishes; a GPU run is Round 06 work.
## 10. Benchmark execution

```bash
nice -n 19 uv run python scripts/fq.py benchmark \
  --split devtest --direction "<direction>" --limit 40 \
  --beams 2 --preparation conservative --threads 2 --batch-size 1 --resume
```

Official FLORES-200 **devtest**, `beam2` with `conservative` preparation — the
configuration selected on **dev** only.

| | |
|---|---|
| Rows in devtest | 1,012 per direction |
| Translated, each direction | **40** |
| Coverage | **3.95%** per direction |
| Status | **PARTIAL**, both directions |
| Truncated inputs | **0** |
| Longest output | 162 tokens, under the 200 cap |

The subset is the split's first 40 rows in file order, not a random sample. Each
score is computed against a **re-hashed subset** whose `content_sha256` differs
from the full split's.

A cross-check worth recording. The `conservative` preparation changed **24 of 40**
Oromo source inputs, and exactly **24 of 40** contain a non-ASCII apostrophe —
the two sets agree on all 40 rows. So on this data the Oromo normalizer's only
effect is the apostrophe fold, and nothing else in it fires. For the forward
direction, where the source is Amharic, normalization changed 2 of 40.

## 11. Baseline scores

**The first measured translation scores in this project. No fine-tuning.**

Read each figure against **its own direction's** floor. The floors are 16.389 and
5.665, and the two directions' raw chrF++ values are not comparable.

### `amh_Ethi->gaz_Latn`, 40 of 1,012 — PARTIAL

| metric | score | 95% CI |
|---|---|---|
| **chrF++** | **29.894** | [27.334, 32.881] |
| chrF | 35.417 | |
| spBLEU | 6.568 | |
| BLEU | 3.189 | [0.954, 5.934] |

Floor 16.389 · **margin +13.505** · hudhaa codepoint accounts for +0.6338

### `gaz_Latn->amh_Ethi`, 40 of 1,012 — PARTIAL

| metric | score | 95% CI |
|---|---|---|
| **chrF++** | **22.726** | [18.892, 26.269] |
| chrF | 25.093 | |
| spBLEU | 14.423 | |
| BLEU | 4.419 | [2.336, 6.316] |

Floor 5.665 · **margin +17.060** · hudhaa codepoint accounts for **0.0**

### The one claim these scores establish

**The checkpoint translates, in both directions.** Both chrF++ intervals sit
entirely above their own direction's random-pairing floor — [27.3, 32.9] against
16.389, and [18.9, 26.3] against 5.665. A system emitting fluent
target-language text that translated nothing would land at the floor. Neither
interval reaches it.

That is the whole purpose of having measured the floors first, and it is the
headline result of the round.

### Three claims these scores do not establish

**Not that the forward direction is stronger.** Raw chrF++ says 29.894 against
22.726. Margins over the respective floors say +13.505 against +17.060 — the
opposite order. Propagating the intervals through the floors gives roughly
[10.9, 16.5] and [13.2, 20.6], which overlap substantially. **This round does
not establish either direction as stronger**, and comparing the raw numbers
compares two different scales.

**Not anything from BLEU.** The forward direction's BLEU interval is
[0.954, 5.934]: the upper bound is six times the lower. With `tok:13a`,
BLEU also understates both languages against spBLEU — 2.1x forward and 3.3x
reverse — because it keeps whole words as units in an agglutinative language and
segments Ge'ez meaninglessly. **spBLEU is the BLEU-family figure comparable with
published FLORES-200 work.**

**Not a quality judgement.** chrF++ 29.9 is a string statistic. No output has
been read by a speaker of either language.

### Coverage is the dominant limitation

Each figure covers 3.95% of one split. The interval half-widths — ±2.8 forward,
±3.7 reverse — are the direct consequence. A complete run would narrow them by
roughly a factor of five and is 26.08 measured hours away on this machine.
## 12. Error analysis

Three evidence classes, never merged. Full detail in
[error-analysis.md](../methodology/error-analysis.md).

| class | what licenses it | what it supports |
|---|---|---|
| **mechanical** | a program verified a property of strings | a definite claim |
| **flagged candidate** | a heuristic's suspicion | a hypothesis to review |
| **needs a human** | nothing available | reported as **unmeasured**, never as zero |

| class | categories |
|---|---|
| **mechanical** (7) | `wrong_language`, `source_copy`, `empty_translation`, `adjacent_repetition`, `phrase_cycling`, `digit_sequence_changed`, `truncated_input` |
| **flagged candidate** (3) | `premature_termination`, `omission`, `addition` |
| **needs a human** (5) | `morphological_error`, `agreement_error`, `dialect_difference`, `named_entity_alteration`, `negation_change` |

Each `needs_a_human` category carries a count of `null` rather than 0, and
records why in the artifact.

**`human_confirmed_errors: 0`, and no linguistic error in this round is
human-confirmed.** 0 of the 80 prepared worksheet rows are complete and the
project has no bilingual reviewers.

### Two detectors were run, measured and withdrawn

**`named_entity_alteration` fired on 40 of 40.** It asked whether a capitalized
source token appears in the output. Both directions are cross-script, so a
correct translation *transliterates* a name — `Dawit` becomes `ዳዊት` — making the
check false for every correct translation. Its regex also matched
sentence-initial capitals. Acronyms do not rescue it: the checkpoint rendered
`WHO` verbatim into Oromo and expanded it to `የዓለም ጤና ድርጅት` in Amharic, so
neither preservation nor expansion is the expected behaviour.

**`negation_change` flagged 12 of 40, and 3 of 3 inspected were false
positives.** The Amharic output does negate, via `እንዳይጨምር` (negative purpose),
`ካልቻልክ` (negative conditional) and `እንዳላስተዋሉ` (negative complement) — none in
the marker list. Amharic negation is prefixal and fuses with tense, mood and
subordination, so extending the list is not the fix.

Both moved to `needs_a_human`, with the real outputs pinned as test cases. **A
detector's firing rate is the first thing to look at, not the last**: 100% and 0%
both mean it may be measuring itself, and neither is visible from reading its
code.

### Findings on the 80 benchmark predictions

`gaz_Latn->amh_Ethi`: **40 of 40 mechanically clean**, no surviving flags.

`amh_Ethi->gaz_Latn`: **37 of 40 mechanically clean**, three findings on two
examples:

- **One genuine decoder runaway** (1 in 40 at beam 2). `phrase_cycling` caught
  `miiliyoonaan lakkaa'amutti fayyadamuudhaan, miidiyoofi miidiyoo` repeated
  three times to the token limit, and `addition` independently caught the same
  example at 3.64x the reference length. Two untuned detectors agreeing on one
  example is the useful part.
- **`digit_sequence_changed` fired twice**: once on `አስራ ሁለት` (twelve) correctly
  rendered as `12`, the known false-positive pattern; and once on
  `3 ደቂቃዎች` rendered as `Sa'aatii sadii`, where the digit became a word *and*
  the unit appears to shift from minutes to hours. **The digit change is
  verified; the unit reading is a hypothesis** resting on my own understanding of
  two words in languages I do not speak, and it goes to the worksheet.

The three surviving flagged detectors produced nothing on the reverse direction
because the data gives them nothing: length ratios ran 0.50 to 1.42 with a median
of **0.95**, so the model is neither truncating nor padding. That is distinct
from the withdrawn detectors, which produced findings that were artifacts of
their own construction — and a table of counts alone would have hidden the
difference.

### Flagged candidates from the smoke test, stated as hypotheses

**A tens morpheme appears to be lost.** `saddeetamaa ol` (eighty-plus) rendered
as `ከስምንት በላይ` (eight-plus). The same model on the mirrored probe produced `80 ol`
correctly. Listed as a candidate because the judgement rests on reading
`saddeetamaa` as eighty, which is a claim about Afaan Oromoo morphology; the
arithmetic, if that reading holds, is not in doubt.

**A content word appears to be substituted.** `Har'a gabaan ba'e` rendered as
`በዛሬው ጊዜ ሪፖርት ተደርጓል`, containing `ሪፖርት` (report). The same session translated
`Gabaasni WHO har'a ba'e` with a correct rendering of *report*, so the hypothesis
is a confusion between `gabaa` and `gabaasa`. Settling it needs a speaker.

**Gender agreement differs between the directions on the same content.**
`Ijoollee sadii qaba` was rendered with `አሏት` while the mirrored Amharic source
used `አሉት`. That is the `agreement_error` category: **unmeasured, not zero.**

### Blinded review worksheets

`scripts/error_inventory.py` emits JSONL worksheets to `data/processed/`
(gitignored). A row carries `assignment_id`, direction, source, candidate and
empty adequacy, fluency, category and notes fields.

- **No system label.** The row does not say which configuration produced the
  candidate, and the assignment id is positional and opaque.
- **Calibration controls interleaved.** Every fifth row carries the reference as
  the candidate, so a reviewer's own calibration can be checked against rows
  whose correct rating is known. The row does not say which it is.
- **No reviewer identity is stored.**

Pinned by tests: rows carry no `system`, `configuration` or `score` key; the
ratings are `None`; control rows hold the reference; assignment ids are unique.

## 13. Tests and adversarial testing

```bash
make check   # ruff + ruff format --check + mypy + pytest
```

All four commands are run, and `ruff format --check` is one of them rather than
inferred from `ruff check`.

| suite | tests | what it pins |
|---|---|---|
| `tests/test_published_language_ids.py` | 9 | the ids, against the checkpoint |
| `tests/test_inference_session.py` | 20 | direction, validation, mutable state |
| `tests/test_evaluation.py` | 27 | metrics, alignment, resumption, controls |
| `tests/test_cli.py` | 10 | exit codes and blocked paths |
| `tests/test_error_detectors.py` | 30 | the detectors, on known verdicts, including the two withdrawn |
| `tests/test_adversarial.py` | 33 | hostile inputs to the real paths |

**Whole suite: 917 passed**, with `ruff check`, `ruff format --check` and `mypy`
clean over 152 source files. Measured by running `make check` once at the end of
the round, exit code 0, logged to
`~/.local/share/fidelqubee-round05/make-check-final.log`.

### The adversarial cases worth naming

Each is a failure that would produce a **plausible wrong number** rather than an
error:

- **Positional alignment.** The same records scored by identifier reach chrF++
  100.0; scored in file order they score lower. The test asserts both, so the
  gap the identifier keying prevents is measured rather than asserted.
- **A missing prediction is refused, not scored as empty.** Scoring a gap as `""`
  would quietly lower the score with no signal.
- **A truncated final line** from a killed run is dropped, not half-parsed.
- **A subset is re-hashed**, so a partial run can never claim the split's
  identity.
- **Nine almost-right direction names are refused**, including `orm_Latn`,
  `gaz_latn`, the two shifted neighbours `ory_Orya` and `apc_Arab`, and
  `eng_Latn->gaz_Latn` — the one the checkpoint would happily serve.
- **A flooded hypothesis cannot win on recall**: a reference's words repeated 20
  times scores BLEU below 50.
- **The shuffle control never leaves a sentence on its own reference**, which a
  random shuffle can do by chance and rotation cannot.
- **`dev` and `devtest` share no example id and no source string.** Measured, not
  assumed.
- **Six configuration-identity cases**: beams, preparation, model revision,
  benchmark content and direction each change the hash; identical settings hash
  identically.

### A gate that fired against its author

The resumability guard refused one of my own runs. Having written 10 predictions
under `--limit 100`, I restarted with `--limit 40`; a different limit is a
different subset, which is a different `content_sha256`, which is a different
configuration hash. The run was refused:

```
blocked: ... holds predictions made under configuration(s) ['6d336e5d…']
but this run is d1d7f741…. Mixing them would score two systems as one.
```

That is the guard doing exactly what it exists for. The 10 predictions were kept
aside rather than deleted, and the forward direction was re-run cleanly at the
matching limit. **A guard that has never fired is not a gate**; this one has now
fired in anger.

Separately, a killed run's prediction file was checked line by line afterwards:
10 of 10 lines parsed as complete JSON, so the `mkstemp`/`fsync`/`Path.replace`
append survived a mid-run `SIGTERM` with no truncated record.

## 14. Charts

```bash
uv run python scripts/build_charts_round05.py
```

Hand-written SVG through the Round 03 helpers. **No plotting library is
installed and none was added**; `matplotlib` is absent and reaching for it would
have been a new dependency for seven bar charts.

Every value is read from another script's artifact under `artifacts/round05`.
Nothing is computed in the chart builder, so a chart cannot disagree with its
measurement, and a missing artifact skips its chart by name rather than drawing
a default. Validated: each output parses as XML and carries real bars and
wrapped captions.

| chart | source artifact |
|---|---|
| `wikimedia-acquisition.svg` | `wikimedia-expansion.json` |
| `inference-latency.svg` | `inference-cost.json` |
| `cost-by-source-length.svg` | `inference-cost.json` |
| `memory-headroom.svg` | `inference-cost.json` |
| `diagnostic-controls.svg` | `baseline-scores.json` |
| `decoding-configurations.svg` | `decoding-experiments.json` |
| `baseline-scores.svg` | `baseline-scores.json` |

Two chart-level decisions worth recording, both forced by measurement:

**The decoding chart plots margin over each direction's own floor**, not raw
chrF++. With floors of 16.389 and 5.665, a single reference line on a
two-direction chart would be wrong for one series, and raw bars would invite a
comparison that does not hold.

**The floors are read from `baseline-scores.json`, not written into the chart
builder.** An early version hardcoded them; that duplicates a measured value and
lets it drift. A chart whose floors are absent is skipped rather than drawn
against a remembered number.

An `_axis_maximum` guard also refuses to draw a chart whose values are all zero,
after a first run raised `ZeroDivisionError` from inside the shared drawing code
where the cause was invisible.

## 15. mBART-50 readiness

Documented, not executed. See
[mbart-adaptation.md](../research/mbart-adaptation.md).

**No mBART weights were downloaded.** The brief forbids unnecessary checkpoint
downloads and nothing in this round needed them.

What Round 05 settled: the vocabulary is **not** extended; every id in the
relocation table is corrected to the 256,009 → 257,415 range consistent with
ADR-008; and **no unrelated language identifier is repurposed.** Round 04's
mechanical evidence re-measured clean — new-row gradient norm 1.9170, pretrained
row norm 0.0000, and `modules_to_save` confirmed not to work for this case.

The unchanged blocker: mBART-50 has no pretraining in either language. Its
subword vocabulary already represents both scripts (4 unknown tokens in 503,588
on Amharic, none on Afaan Oromoo), so what it lacks is not coverage but
knowledge, and no embedding-table change supplies that.

## 16. Round 06 design

Prepared, **not executed.** No fine-tuning was begun. See
[training-experiment-design.md](../methodology/training-experiment-design.md).

Metrics are fixed **before** any training: primary chrF++, secondary BLEU and
spBLEU, three seeds, and a `eng_Latn->amh_Ethi` before/after control to detect
catastrophic forgetting.

### LoRA, measured on the real checkpoint

| rank | trainable | share | adapter tensors | AdamW state |
|---|---|---|---|---|
| 8 | 1,179,648 | 0.1914% | 144 | 9.0 MiB |
| **16** | **2,359,296** | **0.3821%** | **144** | **18.0 MiB** |
| 32 | 4,718,592 | 0.7613% | 144 | 36.0 MiB |

Counted off a built PEFT model, then confirmed by independent arithmetic from
the config: 12 encoder and 12 decoder layers give 36 attention blocks carrying
`q_proj` and `v_proj`, so 2 x 2 x 36 = 144 tensors and 2 x 36 x 2 x 16 x 1024 =
2,359,296 parameters at rank 16. The agreement is the point — it confirms the
adapters landed on the 36 intended blocks and nowhere else, which a count alone
would not establish.

**Why embeddings stay frozen, in one number: the tied embedding is
262,354,944 parameters, 42.65% of the model.** Unfreezing it would turn a 2.4 M
adaptation into a 265 M one, on **1,034 authorized sentence pairs**. The
mechanism for training only new rows works (Round 04 measured it); the reason not
to use it here is the data.

**Memory is not the binding constraint on fine-tuning this model.** Inference
peaks at 5,043 MiB against 15.49 GiB, and LoRA adds tens of MiB. The binding
constraints are compute time and authorized data.

**CPU training is ruled out by measurement, and no GPU access is claimed.**
## 17. Acceptance criteria

| # | criterion | verdict | evidence |
|---|---|---|---|
| 1 | Round 04 evidence independently checked, corrections documented | **met** | 75 checks, 0 contradicted; 5 corrections; §1-2 |
| 2 | Actual official NLLB checkpoint acquired with integrity recording | **met** | 7/7 files against the publisher's digests, two digest kinds; §4 |
| 3 | Direct inference correct in both directions | **met** | real outputs both ways, no English pivot in the call path; §5, §8 |
| 4 | Robust language-token validation | **met** | the defect found, fixed, gated; tensor-level source check; §2, §5 |
| 5 | Real pretrained translation outputs produced | **met** | 36 smoke probes + benchmark predictions; §8, §10 |
| 6 | Reproducible benchmark execution | **met** | content-addressed, resumable, configuration-hashed; guard fired in anger; §6, §13 |
| 7 | Measured BLEU and chrF++ where computing permits | **partially met** | measured on a bounded prefix; full run blocked at 26.08 h; §10, §11 |
| 8 | Clear partial/complete distinction | **met** | `status: PARTIAL`, re-hashed subsets, coverage recorded; §10 |
| 9 | Frozen evaluation configuration | **met** | metrics fixed before the run, full signatures captured post-scoring; §6, §10 |
| 10 | Measured inference performance | **met** | latency, memory, threads, length, batch; spread stated; §9 |
| 11 | Wikimedia corpus expansion results | **met** | 748 → 324 → 219; zero contamination measured; §3 |
| 12 | Benchmark integrity preserved | **met** | dev/devtest disjoint by measurement; devtest unread during selection; §3, §6, §11 |
| 13 | Engineering verification passing | **met** | `make check` exit 0: 917 tests, lint, formatter, mypy; §13 |
| 14 | Licensing and human-evaluation blockers retained | **met** | 11,251 refused; 0 of 360 target rows and 0 of this round's 80 annotated; both gates still exit 1; §18 |
| 15 | Practical Round 06 training plan | **met** | metrics pre-registered, LoRA measured, no training begun; §16 |

**14 met, 1 partially met.**

Criterion 7 is the one that is not fully met, and the brief anticipates it: *"If
the full checkpoint or benchmark cannot be executed, report the actual blocker
and classify the round accordingly."* The actual blocker is measured at 26.08
hours of CPU for a complete run, with no GPU on this machine and none purchased.
Real BLEU and chrF++ were produced from real pretrained translations; the
coverage is a prefix, and it is labelled as one everywhere it appears.

### Execution boundaries

| boundary | respected |
|---|---|
| Branch created from the verified Round 04 branch | yes |
| Existing legitimate work preserved | yes — one near-miss, below |
| Fine-tuning not begun | yes |
| Governance restrictions not bypassed | yes — gates still exit 1 |
| No training on unresolved-licence records | yes |
| Benchmark data not used for model adaptation | yes — no adaptation occurred at all |
| No fabricated translations or metrics | yes |
| No computing resources purchased | yes |
| No unnecessary checkpoints downloaded | yes — mBART not downloaded |
| Final web application not built | yes |
| No datasets or model weights published | yes |
| **Not pushed, not merged** | **yes — no approval given or assumed** |
| No agent instruction files, configs or logs tracked | yes |
| No original-code licence added | yes — `pyproject.toml` still declares none |

**The near-miss, recorded because it nearly cost committed work.**
`docs/methodology/ethics-and-licensing.md` was listed among this round's
documentation, and I wrote it whole with a heredoc without checking whether it
existed. It did: 241 committed lines covering model and dataset licences,
scraping policy and the dialect question, replaced by 112 of mine. It was caught
because `git status --short` printed ` M` where `??` was expected, recovered with
`git show HEAD:<path>`, and the Round 05 material is now a 95-line **addition**
to the original. Nothing was lost, and no other file in the round was written
without that check.
## 18. Remaining blockers

Both governance blockers are **retained, not resolved.** Neither gate was
weakened and the new corpus records passed rather than bypassed them.

### Licensing

| | |
|---|---|
| `training_permission_unresolved` | **11,251 pairs** |
| Of the corpus | 79.03% |
| Of the training split | 92.51% |
| Sources | `aau_jw_bible` (7,834), `aau_jw_daily` (3,417) |

AAU compiled these corpora and is not the rights holder of the underlying
Jehovah's Witnesses publications, so it cannot grant permissions over them. Local
research use of 79% of this corpus rests on a text-and-data-mining or research
exception rather than on a licence. That may be a sound basis in the relevant
jurisdiction and **it is not ours to assert.** Two decisions are recorded as
`pending` for the owner.

`scripts/build_training_manifest.py` exits 1 and
`sufficient_for_custom_vocabulary` is false (2,068 sides against a 10,000
threshold).

### Human evaluation

**0 of the 360 rows in the project's annotation target are complete, and 0 of
the 80 worksheet rows this round generated. The project has no bilingual
reviewers.** The two counts are different things: 360 is the sampling plan from
Round 03, and the 80 are this round's own blinded worksheets (40 per direction)
written to the gitignored `data/processed/`. Neither has a reviewer.

Consequences in force throughout this round: no model output is
described as a correct translation anywhere; `human_confirmed_errors` is 0;
`morphological_error`, `agreement_error`, `dialect_difference`,
`named_entity_alteration` and `negation_change` are reported as
unmeasured rather than zero; and every English gloss on a probe sentence is
labelled author-supplied and not native-speaker validated.

### The model licence is now operative, not prospective

Every figure in this round came from a **CC-BY-NC-4.0** checkpoint. A
commercially usable system is not possible from these weights, and any
fine-tuned derivative inherits the restriction. Acceptable for a university
research project, which is what this is, and stated wherever a result appears.

## 19. Known limitations

Stated alongside the results rather than in place of them.

1. **No complete benchmark run.** 26.08 hours measured; a bounded prefix was run
   instead. Every score is labelled PARTIAL against a re-hashed subset.
2. **Wide confidence intervals.** A direct consequence of the sample size, and
   the reason the intervals are reported rather than the point estimates alone.
3. **The decoding selection is not decisive.** 0.524 chrF++ over 16 sentences per
   direction, with six candidates inside 1.236 points. `beam2` is a fixed-rule
   choice, not an established best.
4. **A paired bootstrap would be the right test** for comparing configurations
   and this round cannot run one: `decoding_experiments.py` does not retain
   per-sentence hypotheses, so the sample-size floor is a blunt substitute.
5. **Timings are upper bounds under contention**, with a measured 52% spread
   between two timings of one configuration. `relative_spread: 0.0` in the
   artifact means unmeasured, not stable.
6. **Batch-size effects are not resolvable** at this noise level and are reported
   inconclusive.
7. **amh→gaz chrF++ carries an orthographic penalty** of unquantified-until-now
   size from the U+2019 against U+0027 hudhaa mismatch on 62.8% of rows. The
   reported figure is the unmodified one; the diagnostic is reported beside it.
8. **The two directions' chrF++ values are not comparable to each other.** Their
   random-pairing floors differ by a factor of three.
9. **No human validation of any translation.** The dominant limitation on every
   quality claim in this round.
10. **`gaz_Latn` is West Central Oromo**, one variety. Calling this "Afaan Oromoo
    translation" overclaims, and NLLB-200 offers no alternative code.
11. **`remote_benchmark.py` has not been run.** Its contract is verified against
    the local reader; a GPU execution is not claimed.
12. **The benchmark subset is a prefix, not a random sample**, and its
    representativeness is **unverified rather than known-bad.** All 1,012
    devtest rows in this project's benchmark file carry a single `domain`
    (`wikipedia`) and a single `doc_id`, so the file records no domain or
    document structure against which a prefix could be checked for balance.
    Upstream FLORES-200 does group sentences by source document; that grouping
    did not survive into this file. A random sample with a recorded seed is the
    correct design either way and is Round 06 work.

## 20. What Round 06 should do first

1. **Run the full benchmark on a GPU** using the prepared
   `remote_benchmark.py`, both splits, both directions, and replace every
   PARTIAL figure with a complete one.
2. **Re-run the decoding selection** at 300+ sentences per direction with
   per-sentence hypotheses retained, and settle it with a paired bootstrap.
3. **Quantify the orthographic penalty** against a published NLLB baseline on
   this pair, so our figures are comparable to the literature.
4. **Sample the benchmark subset randomly with a recorded seed** rather than
   taking a prefix, and carry the upstream document grouping into the benchmark
   file so representativeness becomes checkable at all.
5. **Resolve the licensing decisions** with the owner, or proceed on 1,034 pairs
   and say so.
6. **Find bilingual reviewers.** The worksheets are built, blinded and
   calibrated, and 360 rows are waiting.

Fine-tuning is designed and **not begun**.
## 21. Classification

**CONDITIONAL PASS.**

### Why not PASS

One acceptance criterion is only partially met. Criterion 7 asks for measured
BLEU and chrF++ "where computing resources permit", and the measured answer is
that they do not permit a complete run: **26.08 hours** of CPU for both splits in
both directions, on a machine with no GPU, with none purchased. Every score in
this round therefore covers a bounded prefix of one split and is labelled
PARTIAL.

The brief's own instruction for this case is what the round followed: *"If the
full checkpoint or benchmark cannot be executed, report the actual blocker and
classify the round accordingly."* The blocker is reported with the measurement
that establishes it, and the classification reflects it.

Three further qualifications belong in the same verdict rather than buried in
limitations:

- **The decoding selection is not decisive.** 0.524 chrF++ over 16 sentences per
  direction, six candidates inside 1.236 points. `beam2` is a fixed-rule choice.
- **No translation has been validated by a speaker of either language.** 0 of
  360 worksheet rows. Every quality claim in this round is mechanical.
- **amh→gaz chrF++ carries an orthographic penalty** of a size this round shows
  is non-zero and has not quantified on a full split.

### Why not FAIL

The round delivered the thing it existed to deliver. **Real translations from the
real official checkpoint, in both directions, scored with real metrics against an
uncontaminated benchmark**, with the infrastructure to do it reproducibly and at
scale when a GPU is available.

More importantly, it found and fixed a defect that would have invalidated Round
06 silently. Round 04's language ids were wrong by one: `amh_Ethi` as 256010 is
North Levantine Arabic and `gaz_Latn` as 256136 is Odia. A fine-tuning run on
that configuration would have conditioned the encoder on Arabic, asked the
decoder for Odia, converged without complaint, and scored near zero for no
visible reason. It was confirmed empirically rather than reasoned about — forcing
256136 returns `ଶାନ୍ତି କ'ଣ?` in Odia script — and the gate that now prevents it
checks published ids rather than merely valid ones.

The round also refused to let its own tooling overclaim in three places: the
decisiveness rule was corrected and the verdict recomputed rather than the number
edited; a detector whose name promised more than it could prove was renamed and
made to carry its caveat; and a hardcoded floor in the chart builder was replaced
by a read from the artifact that measured it.

### The one thing a reader should take from this round

**The chrF++ floor is not one number, and the two directions are not
comparable.** `shuffled_reference` scores 16.389 against Oromo references and
5.665 against Amharic ones — a factor of three, because Ge'ez characters are more
distinctive than Latin letters and chrF++ counts character n-grams. Any
comparison of this pair's two directions by raw chrF++ is wrong, including
comparisons in published work that does not control for it.

That was not anticipated when the round was planned. It came out of running the
controls in both directions instead of once, which cost about a minute.

## 22. Round 06

**Not begun.** Fine-tuning is designed, pre-registered and not executed. See
§20 for what to do first, and
[training-experiment-design.md](../methodology/training-experiment-design.md)
for the plan.
