# Benchmark protocol

Which sentences may be used for what, and what makes a reported score
comparable to anything.

This is the operational companion to
[evaluation-protocol.md](evaluation-protocol.md), which is the governing
document and fixed the metric choice, the test-set roles and the required
disclosures in advance. Nothing here revises those decisions; this file records
how Round 05 executed them in code and what had to be fixed to do so.

## The splits, and which may be touched

| Set | Sentences | May be used for | May never be used for |
|---|---|---|---|
| FLORES-200 `dev` | 997 | decoding configuration selection, normalization comparison, length-limit choices, model selection during fine-tuning | tokenizer fitting, model weight training |
| FLORES-200 `devtest` | 1,012 | the final reported baseline | anything that influences a configuration choice |
| Authorized training corpus | 1,034 pairs / 2,068 sides | tokenizer fitting, future fine-tuning | evaluation |
| Held-out project test split | per `splits.group_bucket` | the project's own final evaluation | selection of any kind |
| FLORES-200 `test` | 992 | **nothing** | everything; its references are withheld by the maintainers and this project has no access to them |

**The two official splits are kept distinct.** FLORES-200 publishes them
separately and the distinction is the whole mechanism that stops a configuration
from being selected on the data it will be reported against.

This needed a fix. Every row in `data/benchmarks/flores200.jsonl` carries the
project `split` field `test`, because all 2,009 are reserved from training.
Keying a benchmark index on that field collapses 997 dev and 1,012 devtest
sentences into a single 2,009-sentence set, which is what an earlier draft of the
Round 05 corpus-expansion script did. `official_split()` reads the official split
off `doc_id` instead (`flores200:dev`, `flores200:devtest`), with
`source_record_id` as a fallback. The two loaded benchmarks are asserted to have
non-overlapping identifier sets and different content hashes.

Command: `.venv/bin/python -c "import json;from collections import Counter;
print(Counter(json.loads(l)['doc_id'].partition(':')[2] for l in
open('data/benchmarks/flores200.jsonl')))"` → `{'dev': 997, 'devtest': 1012}`.

## Protocol revision in Round 05

One revision, recorded before any configuration-selection experiment ran:

**Development experiments run on a `dev` subset, not all 997 sentences.**
`scripts/research/decoding_experiments.py` defaults to 40 sentences per direction, giving
7 configurations × 2 directions × 40 = 560 translations. The reason is measured
cost, not convenience: see
[baseline-results.md](../research/baseline-results.md) for the per-sentence
figures. A subset keeps its own recomputed content hash, so a subset score can
never be read as a split score.

The consequence is stated rather than hidden: a 40-sentence selection has wide
confidence intervals, and `select()` reports the margin over the runner-up and a
`decisive` flag that is false when the gap is under 0.5 chrF++. A non-decisive
selection is a tie-break, and the report says so.

## Content addressing

`Benchmark.content_sha256` hashes each example's identifier, source and
reference in sorted identifier order. It is invariant to file order and sensitive
to any edit of any sentence. Every score carries the hash of the exact content it
was computed against, and a `limit` changes the hash.

## Contamination

Benchmarks are protected by deduplication, not by assumption. The check runs
against both official splits separately and in both directions:

| Check | Threshold | Round 05 result |
|---|---|---|
| Exact sentence overlap | — | 0 |
| Near-duplicate Jaccard | 0.60 | 0; highest observed 0.1013 |
| Single-sided overlap | — | 0 |
| Cross-source pair duplicates | — | 0 |
| Reverse-direction leakage | — | 0 |

The 0.60 near-duplicate threshold against a reserved benchmark is deliberately
more conservative than the 0.85 used for corpus-internal deduplication: a false
quarantine costs one training pair, and a false clear costs the validity of
every score.

Shared provenance is not evidence either way. FLORES-200 is built from Wikinews,
Wikijunior and Wikivoyage; the OPUS `wikimedia` corpus from Wikipedia article
text via Content Translation. Different projects on one platform, which is an
argument; the measurement above is the demonstration.

## What makes a score comparable

A reported score carries all of:

- model identifier and revision
- tokenizer revision
- benchmark name, official split and content hash
- direction
- full SacreBLEU signature for each metric
- generation configuration and configuration hash
- the input preparation used
- whether the run was complete or partial, with both counts

A published number lacking a metric signature is not comparable to a number
here, and this project does not place it in the same table. In particular the
historical BLEU range of 1.31 to 4.53 reported for this language pair in earlier
work is **not treated as a target**: without matching checkpoints, benchmark
versions, directions and tokenization it is not the same measurement.

## Two disclosures that accompany every FLORES-200 number

Both are inherited from [evaluation-protocol.md](evaluation-protocol.md) §4.2
and restated here because they bound what a Round 05 baseline score means.

**FLORES-200 is NLLB-200's own benchmark.** This round measures NLLB on its home
benchmark, so the baseline is plausibly flattered. That does not invalidate a
later baseline-versus-fine-tuned comparison, since both would be measured
identically, but it forbids any claim about NLLB's general quality on these
languages.

**FLORES-200 is English-pivoted.** All its language versions are translations of
one English source, so both sides of this pair inherit English phrasing.
Performance on it may overstate performance on naturally authored
Amharic or Afaan Oromoo. The 219 newly authorized Wikimedia pairs are *not* a
substitute evaluation set -- they are training data -- so this round has no
naturally-authored test set and says so.

## Metric choice

**chrF++ is the primary metric** for this pair, and BLEU is reported alongside it
because it is the number people expect. Both choices were fixed in
[evaluation-protocol.md](evaluation-protocol.md) §1 before any score existed.

The reason is not preference. On the probe set in
`tests/test_evaluation.py`, near-perfect Afaan Oromoo output scores chrF++ 80 and
BLEU 0.0, because corpus BLEU with `eff:no` needs 4-gram matches and a
morphologically rich agglutinative language rarely supplies them across a short
test set. A metric that reports 0 for good output cannot rank two good systems.

spBLEU (`tok:flores200`) is reported where available because it is FLORES's own
methodology, and kept in its own row: it is not comparable to `tok:13a` BLEU.

## The floor to read scores against

`shuffled_reference` — each example scored against the *next* example's
reference, so every hypothesis is fluent, in the right language, in the right
domain, and the wrong sentence — scores **chrF++ 16.389** on 200 dev examples.

Any chrF++ near 16 is indistinguishable from random pairing. The number is
established before the baseline is read, not after.

## The benchmark's own orthographic convention, measured

A character-level metric compares characters, so the benchmark's spelling
conventions are part of the protocol and not a detail. Measured over all 2,009
rows' `raw_om` side:

| codepoint | name | occurrences | share |
|---|---|---|---|
| U+2019 | RIGHT SINGLE QUOTATION MARK | 2,113 | **96.1%** |
| U+0027 | APOSTROPHE | 67 | 3.0% |
| U+2018 | LEFT SINGLE QUOTATION MARK | 19 | 0.9% |

**1,262 of 2,009 rows (62.8%) contain a hudhaa.** FLORES-200 writes it as U+2019.
The checkpoint writes ASCII U+0027 and U+02BC, inconsistently -- 78 and 17
occurrences respectively across 40 scored hypotheses -- so it disagrees with the
benchmark either way, on the majority of the split.

**Measured cost: +0.6338 chrF++ on `amh_Ethi->gaz_Latn`, and exactly 0.0 on
`gaz_Latn->amh_Ethi`.** Real, affecting 33 of 40 scored rows, and under a
point. char_order 6 means a sentence contributes hundreds of n-grams and one
character spoils at most six per order, so a widespread one-character
disagreement is still a small score effect. The figure is bounded rather than
feared, which is the point of measuring it.

### The rule this does not change

**References are scored unmodified.** Editing a reserved benchmark's references
to match a model's habits destroys the benchmark's value as a comparison point
and makes every published number on it incomparable with ours. The headline
figures stay as-is.

### What is done instead

Every scored run also reports `orthographic_sensitivity`: the same hypotheses
and references scored a second time with apostrophe-like codepoints folded on
both sides, and the resulting chrF++ difference. That difference is labelled a
diagnostic, never a result.

This matters for interpretation in a specific way. chrF++ on
`amh_Ethi->gaz_Latn` carries a systematic penalty that is not a translation
error, and a reader comparing our number against a published NLLB baseline on
this pair needs to know whether that baseline's pipeline normalized apostrophes.
Ours does not.

The reverse direction is unaffected: Amharic has no equivalent codepoint
ambiguity here, so `gaz_Latn->amh_Ethi` chrF++ carries no such penalty, and the
two directions' scores are **not** comparable to each other on this axis.

`OromoNormalizer` already folds U+0027, U+02BC and U+2019 to ASCII while
preserving vowel length and gemination (verified, see
[error-analysis.md](error-analysis.md)), so the `conservative` preparation
affects the model's *input*. It does not and must not touch references.
