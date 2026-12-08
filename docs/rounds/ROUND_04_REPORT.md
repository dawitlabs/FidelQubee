# Round 04: Tokenizer engineering and model compatibility

**Classification: CONDITIONAL PASS.**

> **Corrected by Round 05's independent verification.** Four figures in this
> report were re-measured by `scripts/verify_round04.py` and three of them were
> wrong, each in prose only — no artifact carried the figure being corrected.
> The hudhaa count was 1,115 and is 1,187; the 1,214 in the normalization
> section was attributed to U+2019 alone and is every non-ASCII variant
> (U+2019 1,187 plus U+2018 27); and the performance table's four timings are
> run-dependent and do not reproduce as point values. The numbers below are
> corrected in place; the performance table now carries its re-measured
> counterpart. Everything else in this report reproduced: 58 of 62 checks, 0
> contradicted. See `docs/rounds/ROUND_05_REPORT.md`.

Every tokenizer and compatibility objective was met with measured evidence. The
round is not a PASS because the two blockers it inherited are still blockers, and
because the authorized training corpus — 819 pairs, 1,638 sentence sides — is
below the 10,000-side threshold this round set for custom vocabulary engineering
before measuring anything. The experiments were therefore run at restricted
scope, and the scope is disclosed rather than redefined away.

- Branch `round-04-tokenizer-engineering`, nothing pushed.
- Evidence, commands and exit codes: `docs/rounds/ROUND_04_EVIDENCE.md`.

## Executive summary

**What the round was for.** Decide which tokenizer Round 05 trains with, and
establish that the model input contract is correct before a GPU hour is spent on
it.

**The decision: keep NLLB-200's tokenizer unmodified** (ADR-005). The nine custom
vocabularies fitted this round beat it on every tokenization metric — the best
reaches 1.70 tokens per Amharic word against NLLB's 2.27, at 16.4M embedding
parameters against 262.4M — and they are still the wrong choice, because adopting
one discards embeddings pretrained on 200 languages in exchange for embeddings
fitted on 653 sentence pairs. Published BLEU for this pair is 1.31 to 4.53; there
is no headroom to spend on a worse starting point.

**Five findings that changed what the code does**, each from a measurement that
contradicted what the code assumed:

1. **NLLB-200 silently loads with no language tokens.** `tokenizer_config.json`
   pins `additional_special_tokens` to `null`, overriding the 202 codes in
   `special_tokens_map.json`, and Transformers 5 no longer hard-codes the fairseq
   list. `len()` is 256,002 instead of 256,204, `amh_Ethi` resolves to `<unk>`,
   and the encoder sequence begins with `<unk>` where the source language token
   belongs. Nothing raises. A training run built this way converges and is
   conditioned on nothing.
2. **NLLB-200 has no piece for U+2019, and the raw corpus writes the Afaan
   Oromoo hudhaa that way 1,187 times.** The hudhaa is a glottal stop, a
   consonant: `ja'a` (six) and `jaa` (love) differ by it. 1,308 unknown tokens;
   268 of 819 Afaan Oromoo sentences survive a round trip. This makes
   `OromoNormalizer`'s apostrophe fold a correctness requirement.
3. **`add_tokens` preserves every pretrained id and makes fertility 6.8%
   worse.** The added-token matcher runs ahead of the SentencePiece model and
   splits the input around each match, so `▁` becomes a token of its own at every
   boundary. Merging into the model proto improves fertility 6.8% instead, and
   shifts 203 pretrained ids.
4. **LoRA alone gives new embedding rows no gradient at all**, and
   `modules_to_save` on the embeddings unties them into three tensors and still
   does not train them. Unfreezing the tied tensor with a masked gradient hook
   works: new-row gradient 1.9170, old-row gradient 0.0000, pretrained rows
   bit-identical, embeddings still tied.
5. **Constructing the NLLB tokenizer costs 13.7 seconds, as much as encoding
   47,925 sentences.** A pipeline that reinitializes per batch spends its entire
   budget on setup.

**Three errors of my own, corrected and recorded** rather than quietly fixed:
a requirement gate that tested the piece strings instead of the token ids and so
passed mBART-50 wrongly; a reproducibility check that concluded SentencePiece was
nondeterministic when the only differing byte was a temporary path inside the
`.model` proto; and a claim about Unigram recovering the stem `mana` that was
written from memory and reproduces nowhere. Details in the corrections section.

## Git status

| | |
|---|---|
| branch | `round-04-tokenizer-engineering` |
| base | `main` at `508d3de` (Round 03) |
| commits this round | 10 |
| pushed | **no** |
| merged | **no** |

```
75b78b6 chore(format): run ruff format, which had never gated a commit this round
b2c526c docs(rounds): the round 04 report, and why 14,236 minus 11,251 is wrong twice
17914a0 test(tokenization): break all seven gates on purpose, and declare protobuf
651ef57 feat(tokenization): the evidence scripts, and three research documents
e9c1d85 feat(models): tiny-model compatibility, and the two counts transformers disagrees on
d31a89f feat(tokenization): NLLB drops the Oromo glottal stop, and the extension that was supposed to help
027cb94 feat(tokenization): custom vocabularies from 819 authorized pairs, and what that costs
3e7f3a6 feat(tokenization): load NLLB's language tokens, and refuse the English default
95f480c feat(tokenization): the algorithms and the linguistic requirements, as code
32eda0d feat(governance): separate the right to train from the right to read
```

`95f480c`'s message contains the `mana` error described in the corrections
section. The commit is unpushed; the message is left as written and the
correction is recorded in `docs/research/tokenization-foundations.md` and in the
test docstring, because rewriting history to hide a documented mistake is worse
than carrying it.

## Round 03 evidence, reproduced

`scripts/verify_round03.py` exits 0: **28 values reproduced, 0 contradicted, 0
absent.** Including:

| | reported | measured |
|---|---|---|
| corpus hash prefix | `dde7e1df` | `dde7e1df` |
| accepted pairs | 14,236 | 14,236 |
| train / validation / test | 10,932 / 569 / 2,735 | identical |
| governance gate failures | 11,251 | 11,251 |
| annotation worksheet rows | 360 | 360 |
| human-reviewed rows | 0 | 0 |
| recruited reviewers | 0 | 0 |
| NLLB fertility, Amharic | 2.1907 | 2.1907 |
| NLLB fertility, Afaan Oromoo | 1.862 | 1.862 |
| tests passing | 739 | 739 (now 774) |

**Measurements Round 03 reported only partially, now extracted.** Round 03
reported LID F1 per language but not precision and recall; both were derived from
the stored confusion matrix, and each derived F1 was checked back against the
reported F1 as an arithmetic control. All five agree to four decimal places.

**The fertility difference is attributed, not reconciled.** On the authorized
819-pair sample the same byte-identical tokenizer gives 2.2381 and 2.2664. The
cause is the sample: Round 02 measured 92.5% religious prose, the authorized
corpus is 100% public-health prose from one English source. Fertility is a
property of the text as much as of the vocabulary and neither figure is more
correct.

## Authorized training corpus

| | |
|---|---|
| corpus records | 14,236 |
| **authorized training pairs** | **819** |
| authorized sentence sides | 1,638 |
| fitting portion | 653 pairs |
| development holdout | 166 pairs |
| sources | 1 (TICO-19, training split only) |
| content hash | `efe240943a174411...` |
| sufficient for custom vocabulary engineering | **no** (threshold 10,000 sides) |

**14,236 − 11,251 = 2,985 is wrong twice over.** The blocked 11,251 are the two
religious datasets, which happen to be exactly the two permission-unresolved
ones — a coincidence that ends at the fourth source. And 2,985 is TICO-19's
entire record count: 2,166 of those are validation and test. The authorized
figure is 819, under 28% of what the subtraction suggests. Full accounting:
`docs/methodology/training-data-authorization.md`.

**The development holdout exists because the authorized validation split holds
three pairs.** Three pairs cannot distinguish two tokenizers, and the test split
selects nothing in this project. The 819 are partitioned by SHA-256 of `pair_id`
into 653 fitting and 166 development, disjoint and covering, asserted.

## Experiment matrix

Thirteen configurations, bounded on purpose: the full cross of algorithm, size,
scope, sampling and hard-limit behaviour is 64 runs that mostly repeat each
other.

| arm | configurations | question |
|---|---|---|
| size sweep | BPE and Unigram at 2k, 4k, 8k, 16k | does size help, and where does each algorithm stop complying |
| soft limit | Unigram 8k and 16k, hard limit off | what vocabulary can this much text support |
| scope | Unigram 4k on each language alone | how much of a joint vocabulary does each language get |
| sampling | BPE 4k, word-balanced | does equalizing word counts change the split |

**Nine trained, four infeasible.** The refusals are the result.

| configuration | status | requested | achieved | reach |
|---|---|---|---|---|
| `bpe-joint-2000` | trained | 2,000 | 2,000 | 0.870 |
| `bpe-joint-4000` | trained | 4,000 | 4,000 | 0.903 |
| `bpe-joint-8000` | trained | 8,000 | 8,000 | 0.852 |
| `bpe-joint-16000` | trained | 16,000 | 16,000 | **0.608** |
| `unigram-joint-2000` | trained | 2,000 | 2,000 | 0.889 |
| `unigram-joint-4000` | trained | 4,000 | 4,000 | 0.944 |
| `unigram-joint-8000` | **infeasible** | 8,000 | — | — |
| `unigram-joint-16000` | **infeasible** | 16,000 | — | — |
| `unigram-joint-8000-soft-limit` | trained | 8,000 | **5,779** | 0.960 |
| `unigram-joint-16000-soft-limit` | trained | 16,000 | **5,779** | 0.960 |
| `unigram-amharic_only-4000` | **infeasible** | 4,000 | — | — |
| `unigram-oromo_only-4000` | **infeasible** | 4,000 | — | — |
| `bpe-joint-4000-balanced` | trained | 4,000 | 4,000 | 0.901 |

SentencePiece refused `unigram-joint-8000` in its own words, naming 6,853 as the
maximum. With the hard limit lifted, both the 8,000 and the 16,000 request
converge on 5,779 pieces: that number is a property of the data. Neither
language alone supports 4,000.

**BPE complies at every size and should not be believed for it.** At 16,000
pieces its reach is 0.608, pieces reached more than once fall from 5,918 to
3,595, and the vocabulary holds more pieces than the fitting text has distinct
words (10,458). Compliance is not capability.

## Per-language comparison

On the 166-pair authorized development holdout (hash `40a9ca35ff15a65d`),
disjoint from the 653 fitted on. Full tables:
`docs/research/tokenizer-comparison.md`.

| candidate | vocab | am tok/word | om tok/word | am p95 | om p95 | embedding params |
|---|---|---|---|---|---|---|
| `nllb-200` | 256,204 | 2.2666 | 2.2723 | 84 | 89 | 262.35M |
| `mbart-50` | 250,054 | 2.2888 | **2.8979** | 86 | 113 | 256.06M |
| `nllb-200 + 2k words` | 258,033 | 2.4208 | 2.4046 | 91 | 89 | 264.23M |
| `custom bpe 4000` | 4,000 | 2.1833 | 2.1634 | 85 | 85 | 4.10M |
| `custom bpe 8000` | 8,000 | 1.8808 | 1.9090 | 71 | 75 | 8.19M |
| `custom bpe 16000` | 16,000 | **1.7028** | 1.8030 | 65 | 70 | 16.38M |
| `custom unigram 4000` | 4,000 | 2.6833 | 2.2245 | 102 | 86 | 4.10M |
| `custom unigram 5779` | 5,779 | 2.6031 | 2.0262 | 98 | 82 | 5.92M |

**mBART-50 is 28% worse on Afaan Oromoo than on Amharic; NLLB-200 is even to
0.3%.** mBART represents one Afaan Oromoo word in seven as a single piece
(0.1462) against two in five for Amharic (0.4100). Its vocabulary was built from
50 languages including neither of these; NLLB's from 200 including both. This is
the main quantitative argument for NLLB, alongside mBART declaring no identifier
for either language.

**Unknown-token rate is 0.0 for every candidate on this holdout.** The AM-01 and
OM-03 failures are found by targeted probes, not by corpus statistics, because
the characters involved do not occur in TICO-19 public-health prose — and U+2019
occurs 1,187 times in the *raw* Afaan Oromoo sides — 1,214 counting every
non-ASCII variant — which the normalization fold
removes before this measurement. A corpus-statistics-only audit would have
reported both tokenizers clean.

**Throughput varies more between repeats than between candidates.** NLLB-200's
tokenize standard deviation is 32% of its mean over 5 repeats. Differences under
roughly 40% are not resolved.

## Normalization

Four profiles over 819 authorized pairs with the raw text preserved, tokenizer
held constant.

| profile | am changed | am word types | om changed | om exact round trip |
|---|---|---|---|---|
| `raw` | 0.0000 | 6,212 | 0.0000 | **268 / 819** |
| `conservative` | 0.0708 | 6,195 | 0.6728 | 819 / 819 |
| `default` | 0.3687 | 6,135 | 0.6728 | 819 / 819 |
| `expanded` | 0.3687 | 6,135 | 0.6728 | 819 / 819 |

**The `raw` row is the headline.** Without normalization, 551 of 819 Afaan Oromoo
sentences do not survive a round trip through NLLB-200, 1,308 tokens are unknown,
and the doubling profile is not preserved. With the conservative profile, all 819
survive and 0 tokens are unknown. The whole difference is the apostrophe fold.

**`expanded` measures identically to `default` because the velar-h series occurs
0 times in these 819 pairs.** `rule_reach` counts what each fold could touch —
421 standard homophone source characters, 0 velar-h, 23 Ethiopic word separators,
1,214 non-ASCII hudhaa characters — so an inert rule is distinguishable from an
ineffective one.

**Afaan Oromoo repeated letters are never collapsed, in any profile**, verified
by comparing `letter_doubling_profile` before and after on every sentence under
every profile. All four profiles are separately verified idempotent, and
SentencePiece's `normalization_rule_name` is `identity` everywhere so the two
normalizers cannot compose by accident.

**Two senses of round trip are reported separately**: exact preservation, and
preservation after normalization. A folding profile cannot satisfy the first by
construction, and one combined number would hide which sense a profile achieves.

## Language conditioning

Contract holds in both directions, 0 truncated sequences. 24 alternating
direction switches over 384 sequences on one shared tokenizer instance: **0
mismatches, leak-free.** Save and reload preserve length, every language id and
every encoding. Mixed-direction batches are encoded per direction and
concatenated. Full contract:
`docs/architecture/model-input-contract.md`.

## Vocabulary extension and gradients

| path | ids preserved | fertility | verdict |
|---|---|---|---|
| `add_tokens` with `single_word=True` | yes | 2.2666 → **2.4208** (worse) | mechanically sound, counterproductive |
| `add_tokens` with default matching | yes | → 2.8362, OM-01 and OM-02 broken | defective, fixed |
| merge into the SentencePiece proto | yes, within the piece range | 2.2666 → **2.1125** | works; moves 203 ids |

The merge shifts `<mask>` and all 202 language codes by 1,406 — `amh_Ethi` from
256,009 to 257,415 — so it needs a verified permutation of 203 trained embedding
rows, not a resize. `merge.plan_relocation` computes it and
`merge.apply_relocation` checks it row by row.

| strategy | usable | tensors | new-row grad | old-row grad | trainable |
|---|---|---|---|---|---|
| `lora_attention_only` | **no** | 1 | none | none | 768 |
| `lora_plus_modules_to_save` | **no** | 3 | none | none | 13,056 |
| `lora_plus_masked_tied_embedding` | **yes** | 1 | 1.9170 | 0.0000 | 4,864 |

`Seq2SeqTrainer` over 4 steps on the working strategy: loss recorded, new rows
changed, pretrained rows bit-identical, embeddings still tied, adapter saved and
reloaded. Full analysis: `docs/research/mbart-adaptation.md`.

## Performance

Measured on 4 logical cores (i5-6300U), CPU only, Python 3.13, torch 2.x,
transformers 5.26.0, sentencepiece 0.2.3.

| measurement | as reported | re-measured in Round 05 | run-dependent |
|---|---|---|---|
| batched against per-sentence loop | 2.35× faster, identical output | **2.76×** | yes |
| tokenizer construction | 13.7 s (median of 3) | **11.5 s** (median of 3), 12.3 s (single) | yes |
| encoding | 0.286 ms/sentence | **0.159 ms/sentence** | yes |
| construction cost in encodes | 47,925 sentences | **72,485 sentences** | yes, compounded |
| deterministic across runs | yes | yes | no |
| deterministic across fresh instances | yes | yes | no |
| peak resident memory | 1,304 MiB (lower bound) | **1,299 MiB** (lower bound) | yes |

**The four run-dependent rows are not point values and should not have been
written as ones.** They are properties of this laptop under its load at the
time, and this round measured its own tokenize standard deviation at 32% of the
mean. `construction cost in encodes` drifts furthest, 51%, because it is a ratio
of two independently varying timings and inherits both spreads. The two
determinism rows are properties of the code and reproduce exactly.

Batching is worth doing and was measured before being claimed. Construction is
the only cost worth engineering around, and the fix is to construct once per
process rather than to add a cache.

## Tests and mutations

| | |
|---|---|
| tests passing | 774 |
| new this round | 35 |
| ruff | clean |
| ruff format | clean, after a fix commit; see the evidence document |
| mypy strict | clean, 128 files |
| **mutations caught** | **7 of 7** |

Every mutation is applied in memory. No source file is edited, so nothing needs
restoring and an interrupted campaign cannot leave a mutated gate behind.

| mutation | gate | caught |
|---|---|---|
| train on an unauthorized sentence | `assert_authorized` | yes |
| train on a reserved benchmark sentence | `assert_authorized` | yes |
| reverse the language tokens | `check_batch` declared ids | yes |
| collapse Oromo repeated letters | `letter_doubling_profile` | yes, 3 of 4 probes |
| change an existing pretrained token id | `IdentityAudit.holds` | yes |
| prevent gradients reaching new embeddings | `GradientVerdict.usable` | yes |
| load a mismatched tokenizer and model | `revision_match` | yes |

**Two of the seven are weaker than the others and are labelled so.** The
unauthorized-sentence and reserved-benchmark mutations are caught by the same
gate for the same reason — the sentence is not in the manifest — so they are not
two independent protections; benchmark exclusion is a property of how the
manifest is built, not a check at write time. And the token-id mutation alters
the audit result rather than genuinely moving an id in the tokenizer, so it
proves the predicate responds and not that the detection logic finds a real
move.

**The reversed-language-token mutation found a limit worth stating.** The batch
contract still holds when Amharic text is declared `gaz_Latn`, because the
contract checks that declared tokens are placed correctly and they are. A batch
contract cannot tell which language a sentence is in. What the gate detects is
the id difference; language identification is a separate check and is not part
of the contract.

## Charts

Four SVGs under `docs/charts/round-04/`, built by
`scripts/build_charts_round04.py`, which reads values from the artifacts and
computes nothing of its own. **No chart contains a simulated, projected or
invented value.** All four are well-formed XML with a `<title>`, a `<desc>`, a
numeric annotation on every bar, no series distinguished by colour alone and
zero external references.

| chart | shows |
|---|---|
| `fertility-by-language.svg` | tokens per word per language, the mBART-50 gap |
| `vocabulary-requested-against-achieved.svg` | where each algorithm stops complying |
| `oromo-round-trips-by-profile.svg` | 268 of 819 raw against 819 of 819 folded |
| `embedding-cost-against-fertility.svg` | the trade the round declined |

Where SentencePiece refused a configuration, the achieved bar is zero and its
annotation reads `infeasible`. The absent bar is the result, not missing data.
Every charted value was cross-checked against its artifact after rendering, and
`docs/charts/round-04/statistics.json` records each one with its source.

## Corrections

Three claims of mine were wrong and were found by measurement rather than by
review.

**The requirement gate tested piece strings, not token ids.** It reported
mBART-50 preserving three rare Ethiopic syllables that NLLB-200 loses.
`MBart50Tokenizer.tokenize("ⶉ")` returns `['▁', 'ⶉ']` and
`convert_tokens_to_string` rebuilds the character; the ids are `[6, 3]` and 3 is
`<unk>`. Both tokenizers lose all three. Every check now runs through ids, and
requirement `XX-06` exists to catch the piece/id disagreement itself. Found by
distrusting a result that favoured the weaker candidate.

**The reproducibility check blamed SentencePiece for its own defect.** It
reported differing model checksums across runs and thread counts. Diffing the
files showed exactly one differing byte, inside the `model_prefix` path that
SentencePiece serializes into the `.model` proto, because each run wrote to its
own scratch directory. The vocabulary was identical throughout.
`vocabulary_hash` over the piece list is the key now, and with the path held
constant the vocabulary is reproducible across runs and thread counts.

**A claim written from memory did not reproduce.** `95f480c`'s message and an
early draft state that Unigram recovers the stem `mana` in `manatti` where BPE
splits it. Both algorithms return `man|atti` on the corpus, and on the test
fixture BPE returns the whole word. The claim is retracted in
`docs/research/tokenization-foundations.md` and in the test docstring.

A fourth, smaller one: `add_tokens` reported 2,000 tokens added while
`len(tokenizer)` grew by 1,829. The length delta is authoritative; the reported
figure is kept beside it rather than reconciled.

A fifth, procedural rather than factual: **`ruff format --check` had never
gated a commit this round, and was failing on the branch.** Eight files had
hand-wrapped lines that fit inside the 100-character limit, so `ruff check`
passed while the formatter did not, across two source files and four scripts
already committed. Fixed in `75b78b6`. The cause was assuming the lint pass
covered formatting; they are separate commands with separate exit codes.

## Acceptance criteria

| criterion | met | evidence |
|---|---|---|
| Round 03 evidence verified | yes | 28 reproduced, 0 contradicted |
| explicit training-data authorization controls | yes | 819 pairs, 3 refusal reasons, mutation-tested |
| actual SentencePiece BPE and Unigram experiments | yes | 9 trained, 4 infeasible with recorded reasons |
| reproducible tokenizer artifacts | yes | `vocabulary_hash`, config hash, data hash |
| controlled comparisons | yes | 12 candidates, one holdout, one accounting policy |
| both-language statistics | yes | every measurement separated |
| normalization preservation tests | yes | 4 profiles, doubling invariant, idempotence |
| correct NLLB language conditioning | yes | contract holds both directions, leak-free |
| mechanical mBART adaptation evidence | yes | 2 identifiers added, ids preserved |
| pretrained vocabulary compatibility tests | yes | 3 extension paths, 203-id relocation computed |
| functional visualization | yes | 57 KB self-contained HTML, well-formed, 0 external requests |
| meaningful passing engineering tests | yes | 774 passing, 7 of 7 mutations caught |
| governance and human-validation blockers retained | yes | both still fail, unchanged |

**The thirteenth criterion is why this is not a PASS.** The brief required that
if authorized training data is insufficient, the round be classified
appropriately and the restricted scope disclosed. 1,638 authorized sentence
sides against a 10,000-side threshold is insufficient, and the threshold was set
before the count was known.

## Remaining blockers

**Training-permission resolution.** 11,251 pairs, 79% of the corpus, have no
statement addressing model training. The Round 03 gate still fails with the same
count. Nothing in Round 04 widened it.

**Human validation at zero.** 360 worksheet rows, 0 reviewed, 0 reviewers
recruited. Five of twenty linguistic requirements are undecidable without a
native speaker. No measurement here substitutes for one.

**One source.** Every Round 04 number comes from TICO-19 public-health prose
translated from one English original. Generalization to the religious and general
text that makes up most of the corpus is unmeasured and unmeasurable while the
permission gate is closed.

## Known limitations

- The development holdout is carved from training data and shares source,
  domain and register with the fitting portion. It controls for memorization of
  specific sentences, not for domain overfitting.
- Tiny-model compatibility results establish interface correctness. They say
  nothing about whether the masked-embedding strategy behaves on a
  615M-parameter checkpoint with 1,406 new rows rather than 8.
- Throughput is 5 repeats on one loaded laptop. The order-of-magnitude gap
  between wrapped and raw tokenizers is real; finer distinctions are not.
- `opus_wikimedia`'s 748 licence-clean, training-permitted pairs were
  deliberately not admitted: unvetted by the quality pipeline and
  Wikipedia-derived, so carrying unmeasured FLORES-200 contamination risk.
  Admitting them would nearly double the authorized corpus and is a Round 05
  opportunity, with the quality pipeline run first.
- `protobuf` was added as a dependency. Transformers 5 needs it to extract a
  local `.bpe.model`, and without it `NllbTokenizer.from_pretrained` fails with a
  misleading error about `tiktoken`. `peft` and `accelerate` were installed; both
  were already declared in the `train` extra and present in `uv.lock`.

## Round 05

The decision and its reasoning are in
`docs/decisions/ADR-005-pretrained-tokenizer-retention.md`; the plan is
summarized here.

**Primary baseline: NLLB-200-distilled-600M with its published tokenizer,
unmodified**, loaded through `load_nllb`, conditioned explicitly in both
directions, adapted with LoRA on the attention projections. No vocabulary change.
This is the configuration with the least that can silently go wrong and the most
transferred representation.

**Research deliverable, not production: the custom vocabularies.** Kept
reproducible; cited, not used (ADR-007).

**Deferred until a baseline exists to measure against:** vocabulary extension by
proto merge, which needs the 203-id permutation; and mBART-50 adaptation, which
needs two new identifiers and has a measurably worse vocabulary for Afaan
Oromoo.

**Experiments that require training before any further tokenizer decision:** how
much of NLLB's pretrained Amharic and Afaan Oromoo representation actually
transfers at 819 authorized pairs; whether a 6.8% sequence-length reduction from
a proto merge is worth 1.44M new untrained embedding parameters; and whether the
masked-embedding gradient strategy holds at full scale.

**Round 05 does not begin here.**
