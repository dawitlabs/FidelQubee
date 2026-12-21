# Tokenizer comparison

Twelve candidates measured on the same 166 authorized development pairs, under
one accounting policy, with the pretrained artifacts byte-identical to the ones
Round 02 pinned.

Source artifacts: `artifacts/round04/tokenizer-comparison.json`,
`artifacts/round04/pretrained-audit.json`,
`artifacts/round04/tokenizer-training.json`. Commands and exit codes are in
`docs/rounds/ROUND_04_EVIDENCE.md`.

## What was measured, and on what

**The development set is 166 pairs held out of the 819 authorized pairs.** Not
the project test split, which selects nothing in this project and is read once
after the model and the data variant are fixed. Not the authorized validation
split, which holds three pairs: three pairs cannot distinguish two tokenizers.
The partition is by SHA-256 of `pair_id`, so it needs no seed and reproduces
exactly; the custom vocabularies were fitted on the disjoint 653.

**The accounting policy is fixed once.** A word is a whitespace-delimited
substring and not a morpheme. A token is a content piece; the language token and
EOS are counted separately and reported as `special_tokens_per_sequence`. A
character is a Unicode scalar value including spaces, not a byte. These three
choices move the fertility number, so they are stated rather than assumed.

## Fertility and sequence length

| candidate | vocab | am tok/word | om tok/word | am p95 | om p95 | am single-piece words | om single-piece words |
|---|---|---|---|---|---|---|---|
| `nllb-200 (pretrained)` | 256,204 | 2.2666 | 2.2723 | 84 | 89 | 0.3496 | 0.3269 |
| `mbart-50 (pretrained)` | 250,054 | 2.2888 | 2.8979 | 86 | 113 | 0.4100 | 0.1462 |
| `nllb-200 + 2k authorized words` | 258,033 | 2.4208 | 2.4046 | 91 | 89 | 0.5712 | 0.5779 |
| `custom bpe-joint-2000` | 2,000 | 2.7028 | 2.5594 | 103 | 101 | 0.2918 | 0.3336 |
| `custom bpe-joint-4000` | 4,000 | 2.1833 | 2.1634 | 85 | 85 | 0.4416 | 0.4431 |
| `custom bpe-joint-4000-balanced` | 4,000 | 2.1709 | 2.1755 | 85 | 86 | 0.4510 | 0.4369 |
| `custom bpe-joint-8000` | 8,000 | 1.8808 | 1.9090 | 71 | 75 | 0.5682 | 0.5467 |
| `custom bpe-joint-16000` | 16,000 | 1.7028 | 1.8030 | 65 | 70 | 0.6635 | 0.5868 |
| `custom unigram-joint-2000` | 2,000 | 3.0393 | 2.6050 | 112 | 104 | 0.2908 | 0.3743 |
| `custom unigram-joint-4000` | 4,000 | 2.6833 | 2.2245 | 102 | 86 | 0.3418 | 0.4252 |
| `custom unigram-joint-8000-soft-limit` | 5,779 | 2.6031 | 2.0262 | 98 | 82 | 0.3509 | 0.4385 |
| `custom unigram-joint-16000-soft-limit` | 5,779 | 2.6031 | 2.0262 | 98 | 82 | 0.3509 | 0.4385 |

Four things in that table are worth more than the ranking.

**mBART-50 is 28% worse on Afaan Oromoo than on Amharic, and NLLB-200 is
even.** mBART spends 2.8979 tokens per Afaan Oromoo word against 2.2888 for
Amharic, and its single-piece word rate on Afaan Oromoo is 0.1462: it represents
one Afaan Oromoo word in seven as a single piece, against two in five for
Amharic. NLLB sits at 2.2666 and 2.2723, within 0.3% of each other. mBART-50's
vocabulary was built from 50 languages including neither of these; NLLB-200's was
built from 200 including both. The measurement is the consequence of that, and it
is the main quantitative argument for NLLB over mBART in this project, alongside
the fact that mBART declares no identifier for either language.

**The two custom vocabularies are not the same kind of artifact at the same
size.** At 4,000 pieces, BPE gives 2.1833/2.1634 and Unigram gives 2.6833/2.2245.
Unigram is 23% worse on Amharic at the same vocabulary size, and the asymmetry
is specific: Unigram is 2.6031 on Amharic against 2.0262 on Afaan Oromoo at
5,779 pieces, so it allocates its vocabulary unevenly between the two scripts
where BPE does not.

**The 16,000-piece BPE vocabulary has the best fertility and should not be
used.** 1.7028/1.8030 is the lowest in the table, and the vocabulary holds more
pieces (16,000) than the fitting text has distinct words (10,458). Its
utilization on the development set is 0.1206: 1,930 of 16,000 pieces are ever
reached. It has not learned Amharic, it has memorized 653 sentences.

**Both 8,000 and 16,000 Unigram rows are the same artifact.** With
`hard_vocab_limit` lifted, both requests converge on 5,779 pieces, which is what
this much text can support. See the feasibility section.

## Vocabulary utilization and cost

| candidate | pieces used (am) | utilization (am) | embedding params | float32 MB | tokenize /s | detokenize /s |
|---|---|---|---|---|---|---|
| `nllb-200 (pretrained)` | 1,518 | 0.0059 | 262.35M | 1049.4 | 1,177 | 11,013 |
| `mbart-50 (pretrained)` | 1,477 | 0.0059 | 256.06M | 1024.2 | 989 | 11,350 |
| `nllb-200 + 2k authorized words` | 1,734 | 0.0067 | 264.23M | 1056.9 | 1,588 | 12,584 |
| `custom bpe-joint-2000` | 844 | 0.4220 | 2.05M | 8.2 | 14,482 | 15,205 |
| `custom bpe-joint-4000` | 1,422 | 0.3555 | 4.10M | 16.4 | 8,930 | 22,819 |
| `custom bpe-joint-4000-balanced` | 1,431 | 0.3578 | 4.10M | 16.4 | 6,767 | 9,779 |
| `custom bpe-joint-8000` | 1,759 | 0.2199 | 8.19M | 32.8 | 12,408 | 29,971 |
| `custom bpe-joint-16000` | 1,930 | 0.1206 | 16.38M | 65.5 | 7,637 | 8,599 |
| `custom unigram-joint-2000` | 767 | 0.3835 | 2.05M | 8.2 | 27,526 | 14,173 |
| `custom unigram-joint-4000` | 1,127 | 0.2818 | 4.10M | 16.4 | 12,721 | 14,488 |
| `custom unigram-joint-8000-soft-limit` | 1,261 | 0.2182 | 5.92M | 23.7 | 21,418 | 16,384 |
| `custom unigram-joint-16000-soft-limit` | 1,261 | 0.2182 | 5.92M | 23.7 | 23,402 | 29,567 |

Embedding parameters are computed at 1,024 dimensions with input and output
tied, which is NLLB-200-distilled-600M's configuration.

**Utilization is the number that makes the pretrained vocabularies look absurd
and is the weakest argument in this document.** NLLB-200 reaches 1,518 of its
256,204 pieces on 166 Amharic sentences, a utilization of 0.0059. That is not
waste: the other 254,686 pieces encode 199 other languages, and the 1,518 pieces
this project reaches carry pretrained embeddings fitted on far more Amharic than
this project will ever hold. A measurement taken on 166 sentences of one language
cannot speak to the value of a vocabulary built for 200.

**Throughput varies more between repeats than between candidates in the same
family.** The standard deviation on NLLB-200's tokenize timing is 0.0447 s
against a mean of 0.1410 s: 32%. Five repeats on a four-core laptop under load
cannot separate 8,930 from 12,408 sentences per second. What the numbers do
support is the order-of-magnitude gap between the pretrained tokenizers
(roughly 1,000/s) and the raw SentencePiece models (roughly 10,000/s), which is
the cost of the Transformers wrapper rather than of the vocabulary, and is
irrelevant to a training run that tokenizes once and caches.

## Embedding parameters against sequence length

The trade-off the table invites, stated as arithmetic rather than as a
preference.

**Vocabulary side.** A vocabulary of $|V|$ pieces at $d$ dimensions with tied
input and output embeddings costs $|V| \cdot d$ parameters. NLLB-200's 256,204
pieces at $d = 1024$ cost 262.35 million, which is 43% of a 615-million-parameter
checkpoint. A 4,000-piece vocabulary costs 4.10 million, a 64-fold reduction, and
frees 258 million parameters that could in principle go into depth.

**Sequence side.** Self-attention is $O(n^2 d)$ in sequence length and the
feed-forward blocks are $O(n d^2)$. A tokenizer with 15% higher fertility costs
roughly 32% more attention computation and 15% more feed-forward computation, per
example, per layer, for the whole run. At the 95th percentile the custom 8,000
BPE vocabulary gives 71-token Amharic sequences against NLLB-200's 84, a 15%
reduction, which is a real saving on every step.

**And neither side decides anything on its own.** The 258 million parameters
NLLB-200 spends on its vocabulary are not empty: they are pretrained on 200
languages, and discarding them is what a custom vocabulary does. This project
has 819 authorized pairs. The arithmetic above is the cost of pretrained
compatibility; the benefit is the only reason the task is attemptable at this
data scale, and it is not measurable without training.

**Nothing in this document supports a BLEU inference.** Fertility, utilization,
sequence length and throughput are all properties of tokenization. The published
figures for this language pair are BLEU 1.31 to 4.53 (Mamo & Nigatu 2026) and
nothing measured here moves them in either direction.

## Feasibility: what 819 pairs can support

From `artifacts/round04/tokenizer-training.json`, thirteen configurations fitted
on 1,306 authorized sentence sides holding 10,458 distinct words:

| configuration | status | requested | achieved | reach | pieces reached more than once |
|---|---|---|---|---|---|
| `bpe-joint-2000` | trained | 2,000 | 2,000 | 0.870 | 1,708 |
| `bpe-joint-4000` | trained | 4,000 | 4,000 | 0.903 | 3,464 |
| `bpe-joint-8000` | trained | 8,000 | 8,000 | 0.852 | 5,918 |
| `bpe-joint-16000` | trained | 16,000 | 16,000 | 0.608 | 3,595 |
| `unigram-joint-2000` | trained | 2,000 | 2,000 | 0.889 | 1,771 |
| `unigram-joint-4000` | trained | 4,000 | 4,000 | 0.944 | 3,753 |
| `unigram-joint-8000` | **infeasible** | 8,000 | — | — | — |
| `unigram-joint-16000` | **infeasible** | 16,000 | — | — | — |
| `unigram-joint-8000-soft-limit` | trained | 8,000 | 5,779 | 0.960 | 4,124 |
| `unigram-joint-16000-soft-limit` | trained | 16,000 | 5,779 | 0.960 | 4,124 |
| `unigram-amharic_only-4000` | **infeasible** | 4,000 | — | — | — |
| `unigram-oromo_only-4000` | **infeasible** | 4,000 | — | — | — |
| `bpe-joint-4000-balanced` | trained | 4,000 | 4,000 | 0.901 | 3,445 |

**Four configurations were refused by SentencePiece, with its own message.** For
`unigram-joint-8000`:

```
INTERNAL: src/trainer_interface.cc(744)
[(trainer_spec_.vocab_size()) == (model_proto->pieces_size())]
Vocabulary size too high (8000). Please set it to a value <= 6853
```

**The refusals are the result of this phase, not an obstacle to it.** Unigram's
pruning cannot reach 8,000 distinct useful pieces from 1,306 sentences, and when
the hard limit is lifted it converges on 5,779 from both the 8,000 and the 16,000
request: that number is a property of the data. Neither language alone supports
4,000.

**BPE complies at every size and should not be believed for it.** BPE merges
until its budget is spent whatever the data says, so it produces a 16,000-piece
vocabulary with reach 0.608 and 3,595 pieces reached more than once, down from
5,918 at 8,000 pieces. Compliance is not capability. The honest reading is that
Unigram's refusal and BPE's declining reach are two measurements of the same
fact.

**Word-balanced sampling changes almost nothing here.** `bpe-joint-4000-balanced`
gives 2.1709/2.1755 against the natural distribution's 2.1833/2.1634. The two
sides are already close to balanced in word count, so the correction had little
to correct.

## Linguistic requirements

Twenty requirements, each with probe text and a predicate, from
`src/fidelqubee/tokenization/requirements.py`. Five are undecidable by
measurement: they ask whether a boundary is a morpheme, and that needs a native
speaker.

**Every check runs through token ids, never through the piece strings.** This was
a defect here first. `MBart50Tokenizer.tokenize("ⶉ")` returns `['▁', 'ⶉ']` and
`convert_tokens_to_string` rebuilds the character, so a string-path check reports
it preserved; the id path returns `[6, 3]`, and 3 is `<unk>`. The first version of
AM-01 passed mBART-50 for exactly that reason, and `XX-06` now exists to catch
the piece/id disagreement itself.

The requirement results are regenerated with each run of
`scripts/research/evaluate_tokenizers.py` and recorded under `linguistic_requirements` in
`artifacts/round04/tokenizer-comparison.json`:

| candidate | blocking | cost | passed | undecidable |
|---|---|---|---|---|
| `nllb-200 (pretrained)` | AM-01, OM-03 | none | 14 | 5 |
| `mbart-50 (pretrained)` | AM-01 | none | 14 | 5 |
| `nllb-200 + 2k authorized words` | AM-01, OM-03 | none | 14 | 5 |
| every `custom bpe-*` | none | none | 16 | 5 |
| `custom unigram-*-2000`, `-4000` | none | OM-04, XX-05 | 14 | 5 |
| `custom unigram-*-soft-limit` | none | XX-05 | 15 | 5 |

**AM-01: three rare Ethiopic syllables are lost, by both pretrained
vocabularies.** U+2D89 (ⶉ), U+1331 (ጱ) and U+2D90 (ⶐ) map to the unknown id in
both NLLB-200's and mBART-50's SentencePiece models. Neither enables byte
fallback, so there is no recovery path. Both custom vocabularies enable it and
pass.

**OM-03: the Afaan Oromoo hudhaa written as U+2019 is lost by NLLB-200, 1,187
times.** The hudhaa is a glottal stop, a consonant, not punctuation: `ja'a`
(six) and `jaa` (love) differ by it. The raw corpus writes it as U+2019 RIGHT
SINGLE QUOTATION MARK, and NLLB-200 has no piece for U+2019:

```
nllb   qal’aan -> [14839, 3, 33031]  -> 'qal<unk>aan'
nllb   qal'aan -> [14839, 248116, 33031] -> "qal'aan"
mbart  qal’aan -> [16513, 26, 2755] -> 'qal’aan'
```

On the 819 authorized pairs that is 1,308 unknown tokens and 268 of 819 Afaan
Oromoo sentences surviving a round trip, against 819 of 819 once the fold runs.
**mBART-50 passes this requirement and NLLB-200 fails it**, which is the one
measured respect in which mBART's vocabulary is better for this project. It does
not come close to outweighing 28% worse Afaan Oromoo fertility and no language
identifier for either language, and it is recorded because a comparison that
only reported the findings favouring the recommendation would not be one.

**OM-03 passed until the probes were corrected.** Its original probes used ASCII
U+0027, which the corpus normalization produces, so the check tested the
normalized form rather than the form the corpus holds. The requirement now carries
`qal’aan`, `ce’eeraa`, `dhaga’amaa` and `ba’aa` written with U+2019, and
NLLB-200 fails it. This makes the apostrophe fold in `OromoNormalizer` a correctness
requirement rather than tidying: it is what keeps a phoneme in the sequence the
encoder receives.

The custom Unigram vocabularies fail two non-blocking requirements that BPE
passes: `XX-05` (a single character should be a single piece) and, at 2,000 and
4,000, `OM-04` (a Qubee digraph should not be split). Both are labelled as costs
rather than blockers, because a split digraph lengthens a sequence without losing
information, and the round trip is exact for every custom vocabulary.
