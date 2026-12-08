# Tokenizer evaluation methodology

What was measured, on what text, under what accounting policy, and which
inferences the measurements do not support.

## The accounting policy, fixed once

Fertility is quoted everywhere without its denominator. Three choices move the
number, so they are fixed here and every figure in Round 04 uses them.

**A word is a whitespace-delimited substring** (`str.split`). Not a morpheme. For
Amharic this is already a simplification: the traditional word separator `፡`
(U+1361) is a character, not a space, and the normalization pipeline rewrites it
as a space before this count is taken. 23 of the 819 authorized Amharic sides
contain it.

**A token is a content piece.** The language token and EOS are excluded and
reported separately as `special_tokens_per_sequence`, which is 2 for both
pretrained tokenizers. Including them would add roughly 0.07 tokens per word on
these sentence lengths and would make a short-sentence corpus look worse than it
is.

**A character is a Unicode scalar value, including spaces.** Not a byte. A byte
denominator would make Amharic look three times worse than Afaan Oromoo purely
because Ethiopic is three bytes per character in UTF-8, which is a fact about
UTF-8 and not about tokenization.

## The three corpora, and why the numbers differ between them

| sample | pairs | used for |
|---|---|---|
| full training split | 10,932 | reproducing Round 02's figures only |
| authorized | 819 | every Round 04 measurement |
| authorized fitting | 653 | fitting custom vocabularies |
| authorized development | 166 | comparing tokenizers |

**Round 02's figures reproduce exactly** on the identical sample: 2.1907 Amharic
and 1.862 Afaan Oromoo tokens per word, matching the reported values to four
decimal places.

**On the authorized sample the same tokenizer gives 2.2381 and 2.2664.** The
tokenizer is byte-identical in both measurements — same
`sentencepiece.bpe.model`, same checksum, same accounting policy. The cause is
the sample: Round 02 measured 92.5% religious prose, and the authorized corpus is
100% public-health prose translated from one English source. **Fertility is a
property of the text as much as of the vocabulary, and neither number is more
correct.** The difference is reported and attributed rather than reconciled.

Reading the full training split to count tokens is not training on it. No
artifact in Round 04 is fitted on anything but the authorized fitting portion,
and `assert_authorized` enforces it before any file is written.

## Why the development set is 166 pairs and not the validation split

The authorized validation split holds **three pairs**. Three pairs cannot
distinguish two tokenizers. The project test split selects nothing in this
project: it is read once, after the model and the data variant are fixed.

So the 819 authorized pairs are partitioned by SHA-256 of `pair_id` into 653
fitting and 166 development. This is a tokenizer-selection holdout carved out of
training data, not a new evaluation set, and it is disjoint from the fitting
portion by construction, which `partition` asserts.

**The honest limitation: both sides come from one source.** TICO-19,
public-health prose, translated from one English original. A tokenizer that looks
good on the development half may look good because the two halves share
vocabulary and register, not because it generalizes. Nothing in Round 04
measures how any candidate behaves on the religious and general text that makes
up most of the full corpus, because that text's training permission is
unresolved.

## What was measured

Per candidate, per language, on the 166-pair holdout:

- unknown-token count and rate, and sentences containing at least one
- tokens per word, tokens per character
- content sequence length at p50, p90, p95, p99 and max
- single-piece word rate
- long-word behaviour: words of 12+ characters and their fertility
- vocabulary utilization: distinct pieces reached, as a fraction of the vocabulary
- exact round-trip rate and character-preserving round-trip rate
- artifact size in bytes
- embedding parameter cost at 1,024 dimensions
- tokenize and detokenize throughput, 5 repeats after a warm-up
- twenty linguistic requirements, on the id path

## Confidence, and its absence

**Throughput is reported as a mean with a standard deviation over 5 repeats, not
as a confidence interval.** Five samples on a four-core laptop under variable
load do not support an interval. The standard deviation on NLLB-200's tokenize
timing is 0.0447 s against a mean of 0.1410 s, 32%, which is the useful
information: differences smaller than about 40% between candidates are not
resolved by this measurement.

**Fertility, utilization and round-trip rates are exact counts over a fixed
sample**, so they carry no sampling error with respect to that sample. They carry
all the generalization uncertainty described above, which is much larger and is
not expressible as an interval.

## Inferences these measurements do not support

**Translation quality.** Fertility, sequence length, utilization and throughput
are properties of tokenization. The custom vocabularies are better tokenizers by
every number here and are rejected for production in ADR-005, because the
comparison does not measure what the decision turns on. Published BLEU for this
pair is 1.31 to 4.53 (Mamo & Nigatu 2026) and nothing here moves it.

**Morphological correctness.** Five of the twenty linguistic requirements are
undecidable by measurement and are labelled `NATIVE_SPEAKER_REQUIRED`. An
observed token boundary is not a morpheme. See
`docs/research/tokenization-foundations.md`.

**That fewer tokens is better.** A shorter sequence is cheaper. It is also a
coarser representation, and at the extreme a vocabulary with one piece per
sentence in the training set would have perfect fertility and no ability to
represent anything else. `bpe-joint-16000` has the best fertility in the
comparison and holds more pieces than its fitting text has distinct words.

**Anything about the full corpus.** Every Round 04 number comes from 819 pairs of
one source, because that is what the authorization gate permits. The gate stays
closed; see `docs/methodology/ethics-and-licensing.md`.
