# Tokenization and Vocabulary

A translation model does not see words; it sees token ids. Everything the model can learn
about a language is bounded by how its text is cut into pieces, and for this language pair
that cut is not a neutral choice. This chapter reports a twelve-candidate study, the two
linguistic requirements the chosen vocabulary fails, the vocabulary training that was not
possible at this corpus size, and the decision that followed.

## Why subwords

A closed word vocabulary fails on both languages for the same reason from opposite
directions: Amharic is morphologically rich, so a word form carries affixes that multiply its
surface variants, and Afaan Oromoo is agglutinative, so it builds long words by concatenation.
Any fixed word list is immediately out of date, and the unseen forms become unknown tokens.

Subword segmentation replaces the word list with a learned inventory of pieces, so an unseen
word is covered by pieces that were seen. The cost is sequence length, and the measure of
that cost is **fertility**: tokens per word.

@@eq fertility
$$\mathrm{fertility} = \frac{\text{number of tokens produced}}{\text{number of whitespace words in the text}}$$

Fertility matters for three concrete reasons in this project. It multiplies sequence length,
which multiplies attention cost quadratically; it consumes the model's 1,024-position limit
faster; and it determines how much of a sentence fits in a training batch on a machine with
15.5 GiB of RAM.

## The two algorithms

**Byte pair encoding** starts from characters and repeatedly merges the most frequent
adjacent pair, recording the merge sequence. Segmentation at inference replays the merges in
order. It is deterministic, simple, and the merge list is interpretable: the project
inspected the first twelve merges learned on Amharic and they are the frequent syllable
sequences a linguist would expect, which is a cheap sanity check that the algorithm is
seeing the language rather than noise.

**Unigram language model** segmentation starts from a large candidate set and prunes it,
keeping the pieces that maximize the likelihood of the corpus under a unigram model over
segmentations:

@@eq unigram
$$\mathcal{L} = \sum_{s \in D} \log \sum_{\mathbf{x} \in S(s)} \prod_{i} p(x_i)$$

where $S(s)$ is the set of segmentations of sentence $s$. The inner sum over segmentations is
what distinguishes it from BPE and what allows subword regularization: sampling a
segmentation during training instead of always taking the best one.

Both are available in SentencePiece, which operates on raw text without language-specific
pre-tokenization. That property is not optional here: a pre-tokenizer written for Latin
whitespace conventions is the wrong tool for Ethiopic.

## The twelve candidates

Twelve tokenizers were measured: the two pretrained vocabularies, a pretrained vocabulary
extended with authorized words, and custom BPE and Unigram vocabularies at 2,000, 4,000,
8,000 and 16,000 pieces, joint across both languages.

## Fertility

@@fig fertility | Fertility, in tokens per word, by tokenizer and language. Lower is better. **MEASURED**, Round 04, over the authorized corpus. | charts/round-04/fertility-by-language.svg | 92%

@@tbl fertility | Measured fertility by candidate and language. **MEASURED**: `docs/charts/round-04/statistics.json`. The custom 16,000-piece BPE vocabulary is the best on this axis and loses on others.
| Tokenizer | Amharic | Afaan Oromoo |
|---|---:|---:|
| NLLB-200, pretrained | 2.2666 | 2.2723 |
| mBART-50, pretrained | 2.2888 | 2.8979 |
| custom BPE joint, 16,000 | **1.7028** | **1.8030** |

Two readings matter.

**NLLB-200 is balanced across the two languages and mBART-50 is not.** 2.2666 against 2.2723
is near-parity; 2.2888 against 2.8979 is 28% worse on Afaan Oromoo than on Amharic. An
unbalanced tokenizer penalizes one direction of a bidirectional model structurally, by giving
one language longer sequences for the same content, and this is one of the measured reasons
Chapter 11 chose NLLB-200.

**A custom vocabulary is 25% more efficient**, which is a real gain and not the deciding
factor. The reasons it does not decide are in Section 10.7.

## Fragmentation and unknown tokens

@@fig fragmentation | Tokens per sentence and unknown-token counts for the two pretrained vocabularies, by language. **MEASURED**, Round 03, over 503,588 corpus sentences. | charts/round-03/tokenizer-fragmentation.svg | 92%

@@tbl fragmentation | Tokens per sentence and unknown tokens for the two pretrained vocabularies. **MEASURED**, Round 03. The unknown rates are low enough that corpus statistics alone would have concluded both vocabularies were adequate, which is why the project also ran targeted probes.
| Tokenizer | Language | Tokens per sentence | Unknown tokens | Unknown rate |
|---|---|---:|---:|---:|
| mBART-50 | amh_Ethi | 35.65 | 4 | 0.0000079 |
| mBART-50 | gaz_Latn | 50.55 | 0 | 0.0 |
| NLLB-200 | amh_Ethi | 34.22 | 72 | 0.0001478 |
| NLLB-200 | gaz_Latn | 36.84 | 0 | 0.0 |

The `gaz_Latn` unknown rate is 0.0 for both. That is a measurement over the *normalized*
corpus, and the next section is about what it hides.

## The twenty linguistic requirements, applied to tokenizers

The requirements from Chapter 9 are reused as tokenizer tests. Each candidate is checked
through **token ids, never through piece strings**, for a reason the project found the hard
way: `MBart50Tokenizer.tokenize("ⶉ")` returns a piece list that `convert_tokens_to_string`
rebuilds correctly, so a string-path check reports the character preserved, while the id path
returns the unknown id. The first version of requirement AM-01 passed mBART-50 for exactly
that reason, and a new requirement `XX-06` now exists to catch the piece/id disagreement
itself.

@@tbl tok-requirements | Linguistic requirement results by tokenizer candidate. **MEASURED**: `artifacts/round04/tokenizer-comparison.json`. *Blocking* means the requirement is a correctness failure; *cost* means a penalty that loses no information; *undecidable* means it needs a native speaker.
| Candidate | Blocking | Cost | Passed | Undecidable |
|---|---|---|---:|---:|
| NLLB-200, pretrained | AM-01, OM-03 | none | 14 | 5 |
| mBART-50, pretrained | AM-01 | none | 14 | 5 |
| NLLB-200 + 2k authorized words | AM-01, OM-03 | none | 14 | 5 |
| every custom BPE | none | none | **16** | 5 |
| custom Unigram 2,000 and 4,000 | none | OM-04, XX-05 | 14 | 5 |
| custom Unigram, soft limit | none | XX-05 | 15 | 5 |

### AM-01: three Ethiopic syllables are lost

U+2D89 (ⶉ), U+1331 (ጱ) and U+2D90 (ⶐ) map to the unknown id in both pretrained SentencePiece
models. Neither enables byte fallback, so there is no recovery path: the character is gone
from the sequence the encoder receives. Both custom vocabularies enable byte fallback and
pass.

### OM-03: the hudhaa written as U+2019 is lost by NLLB-200

NLLB-200 has no piece for U+2019. The corpus writes the hudhaa that way, and the consequence
is measurable:

```
nllb    qal’aan  ->  [14839, 3, 33031]       ->  'qal<unk>aan'
nllb    qal'aan  ->  [14839, 248116, 33031]  ->  "qal'aan"
mbart   qal’aan  ->  [16513, 26, 2755]       ->  'qal’aan'
```

@@fig round-trips | Afaan Oromoo sentences surviving an exact tokenizer round trip, by normalization profile, out of 819 authorized sentences. **MEASURED**, Round 04. The raw corpus form loses 1,308 tokens to the unknown id; every normalization profile recovers all 819 sentences. | charts/round-04/oromo-round-trips-by-profile.svg | 92%

@@tbl round-trips | Round-trip fidelity by normalization profile, NLLB-200 vocabulary, 819 authorized Afaan Oromoo sentences. **MEASURED**. This table is the justification for the apostrophe fold in Chapter 9 being a correctness requirement rather than tidying.
| Profile | Exact round trips | Sentences | Unknown tokens |
|---|---:|---:|---:|
| raw | **268** | 819 | **1,308** |
| conservative | 819 | 819 | 0 |
| default | 819 | 819 | 0 |
| expanded | 819 | 819 | 0 |

**mBART-50 passes OM-03 and NLLB-200 fails it.** That is the one measured respect in which
mBART's vocabulary is better for this project, and it is recorded because a comparison that
reported only the findings favouring the recommendation would not be a comparison. It does
not outweigh 28% worse Afaan Oromoo fertility and the absence of either language from
mBART-50's 52 language codes.

**OM-03 passed until the probes were corrected**, and that correction is worth recording. The
original probes used ASCII U+0027, which is what the project's own normalization produces, so
the check tested the normalized form rather than the form the corpus actually holds. A test
that only exercises your own output tests nothing.

## The vocabulary that could not be trained

Custom vocabularies were trained to find out whether they were better. The measurement that
mattered was not their quality but their feasibility.

@@fig vocab-feasibility | Requested vocabulary size against achieved size, by algorithm. **MEASURED**, Round 04. BPE reaches every requested size; Unigram refuses 8,000 outright and, with a soft limit, returns 5,779 for both the 8,000 and the 16,000 request. | charts/round-04/vocabulary-requested-against-achieved.svg | 92%

@@tbl vocab-feasibility | Vocabulary training feasibility at 14,236 records. **MEASURED**. The Unigram rows are the finding: there is not enough text to support the requested inventory, and the algorithm says so rather than producing a degraded vocabulary silently.
| Candidate | Requested | Achieved | Status |
|---|---:|---|---|
| BPE joint 2,000 | 2,000 | 2,000 | trained |
| BPE joint 8,000 | 8,000 | 8,000 | trained |
| BPE joint 16,000 | 16,000 | 16,000 | trained |
| Unigram joint 2,000 | 2,000 | 2,000 | trained |
| Unigram joint 8,000 | 8,000 | — | **infeasible** |
| Unigram joint 8,000, soft limit | 8,000 | 5,779 | trained |
| Unigram joint 16,000, soft limit | 16,000 | **5,779** | trained |

The two soft-limit rows are the most informative in the chapter. Asking for 16,000 pieces and
asking for 8,000 both return 5,779, which means 5,779 is the ceiling the data supports, not a
parameter. The corpus simply does not contain enough distinct material to justify more
pieces, and the Unigram objective refuses to invent them. BPE has no equivalent refusal: it
will merge its way to any requested size, producing pieces supported by a handful of
occurrences.

The project's threshold for custom vocabulary engineering was registered as 10,000 sentence
sides per language. The authorized corpus has 1,638. **The vocabulary objective of Round 04
was therefore recorded as blocked rather than attempted and declared successful**, and that
classification is why Chapter 4's round table shows Round 04 as closed with a blocked
objective.

## Embedding cost

A vocabulary is not free. Each piece needs an embedding row, and in this model the embedding
is tied to the output projection, so the cost appears twice in effect and once in the
parameter count.

@@fig embedding-cost | Embedding parameters against Amharic fertility for each candidate. **MEASURED**, Round 04. The pretrained vocabularies spend about 260 million parameters on embeddings; a 16,000-piece custom vocabulary spends 16.4 million and achieves better fertility. | charts/round-04/embedding-cost-against-fertility.svg | 92%

@@tbl embedding-cost | Embedding parameter cost against fertility. **MEASURED**. The trade is real and the decision does not follow from this table alone.
| Tokenizer | Embedding parameters | Amharic tokens per word |
|---|---:|---:|
| NLLB-200, pretrained | 262,352,896 | 2.2666 |
| mBART-50, pretrained | 256,055,296 | 2.2888 |
| custom BPE 4,000 | 4,096,000 | 2.1833 |
| custom BPE 8,000 | 8,192,000 | 1.8808 |
| custom BPE 16,000 | 16,384,000 | 1.7028 |

Read alone, this table says to use a custom vocabulary: a sixteenth of the parameters and
25% better fertility. The reason the project did not is that those 262 million embedding
parameters are not empty. They are *pretrained*, and they carry everything NLLB-200 learned
about both languages from a corpus this project will never assemble. Replacing them means
discarding that and training embeddings from 1,638 authorized sentence sides.

## The decision

ADR-005 records the decision: **retain the pretrained NLLB-200 vocabulary**, keep the custom
vocabularies as a research deliverable, and revisit when the corpus crosses the registered
threshold.

The reasoning, with the measured evidence for each clause:

- **Retaining the pretrained vocabulary keeps the pretrained embeddings**, which is the whole
  reason to adapt a pretrained model rather than train one.
- **NLLB-200's fertility is balanced across the two languages** (2.2666 against 2.2723),
  which a bidirectional model needs.
- **Its two blocking failures are mitigable.** AM-01 affects three rare characters; OM-03 is
  fully mitigated by the normalization fold, measured at 819 of 819 round trips.
- **A custom vocabulary is not trainable at this corpus size.** The Unigram ceiling of 5,779
  is the measurement that settles it.
- **The custom vocabularies are kept**, with their measurements, because they are the
  evidence for this decision and the starting point for revisiting it.

## What changes at million scale

@@tbl tok-scale | How the tokenizer decision changes as the corpus grows. The threshold is registered, so the decision is already specified rather than left to judgement later.
| Stage | Authorized sentence sides | Custom vocabulary | Position |
|---|---|---|---|
| S1, today | 1,638 | infeasible, ceiling 5,779 | retain pretrained |
| S2, 50K | target ~90,000 | feasible at 8,000 pieces | re-measure; retain unless fertility and quality both improve |
| S4, 250K | target ~450,000 | feasible at 16,000 to 32,000 | a vocabulary extension becomes the live option |
| S6, 1M | target ~1,800,000 | fully feasible | a from-scratch model becomes arguable, Chapter 11 |

The intermediate option, which this project measured and which remains the most likely future
path, is **vocabulary extension**: keep the pretrained vocabulary and its embeddings, and add
pieces for material it handles badly, initializing the new rows from the pieces they replace.
Chapter 12 describes the mechanism, which is already implemented in
`src/fidelqubee/models/extend_vocabulary` and `initialize_from_language_tokens`.
