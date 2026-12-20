# Tokenization

## Tokenization and subword processing

A neural model reads integer token ids, not text. A tokenizer splits text into units from a
fixed vocabulary and maps each to an id. Word-level vocabularies fail on both languages:
Amharic is morphologically rich and Afaan Oromoo is agglutinative, so most word forms are
rare and unseen forms become unknown tokens. Subword tokenization splits rare words into
frequent pieces, so every word is covered by pieces seen in training. Both algorithms below
are implemented in SentencePiece (Kudo and Richardson, 2018), which works on raw text without
a language-specific pre-tokenizer, an essential property for Ethiopic script. The algorithms
themselves are defined in Sections 7.2 and 7.3.

## Token fertility

Fertility measures the cost of segmentation:

@@eq fertility
$$\mathrm{fertility} = \frac{\text{number of subword tokens}}{\text{number of whitespace-separated words}}$$

Lower fertility means shorter sequences. It matters here for three reasons: attention cost
grows with the square of sequence length; the model accepts at most 1,024 positions; and
shorter sequences fit larger batches in 15.5 GiB of RAM. Equal fertility across the two
languages also matters, because an unbalanced tokenizer penalizes one translation direction.

## The candidates compared

Twelve tokenizers were measured in Round 04: the pretrained NLLB-200 and mBART-50
vocabularies, NLLB extended with authorized words, and custom joint BPE and Unigram
vocabularies at 2,000, 4,000, 8,000 and 16,000 pieces, trained with SentencePiece on the
project corpus.

@@tbl fertility | Measured fertility (tokens per word). **MEASURED**, `docs/charts/round-04/statistics.json`.
| Tokenizer | Amharic | Afaan Oromoo | Embedding parameters |
|---|---:|---:|---:|
| NLLB-200, pretrained | 2.2666 | 2.2723 | 262,352,896 |
| mBART-50, pretrained | 2.2888 | 2.8979 | 256,055,296 |
| Custom BPE, 4,000 pieces | 2.1833 | not reported | 4,096,000 |
| Custom BPE, 8,000 pieces | 1.8808 | not reported | 8,192,000 |
| Custom BPE, 16,000 pieces | **1.7028** | **1.8030** | 16,384,000 |

Each tokenizer was also tested against the linguistic requirements of Chapter 5, through
token **ids** rather than piece strings, because a string round trip can hide an unknown id.

@@tbl requirements | Linguistic requirement results by tokenizer. *Blocking* means information is lost. **MEASURED**, `artifacts/round04/tokenizer-comparison.json`.
| Candidate | Blocking failures | Passed | Needs native speaker |
|---|---|---:|---:|
| NLLB-200, pretrained | AM-01, OM-03 | 14 | 5 |
| mBART-50, pretrained | AM-01 | 14 | 5 |
| Every custom BPE | none | 16 | 5 |
| Custom Unigram 2,000 and 4,000 | none (2 cost penalties) | 14 | 5 |

**AM-01:** three rare Ethiopic syllables (U+2D89, U+1331, U+2D90) map to the unknown id in
both pretrained vocabularies, which lack byte fallback. **OM-03:** NLLB has no piece for
U+2019, so a hudhaa written that way is lost; the normalizer's apostrophe fold removes this
failure completely (819 of 819 round trips).

## Why the NLLB tokenizer was retained

The decision is recorded in ADR-005.

- **It keeps the pretrained embeddings.** The 262 million embedding parameters encode what
  NLLB-200 learned about both languages from a corpus this project cannot assemble. A new
  vocabulary discards them and must relearn embeddings from 1,638 authorized sentence sides.
- **It is balanced.** 2.2666 against 2.2723 tokens per word; mBART-50 is 28% worse on Afaan
  Oromoo than on Amharic.
- **Its failures are mitigated.** OM-03 is fully fixed by normalization; AM-01 affects three
  rare characters.
- **It is the vocabulary the model was trained with.** Changing it requires resizing and
  retraining the embedding and output layers.

## Why a custom tokenizer was not selected

The custom BPE vocabulary is 25% more efficient and passes all blocking requirements, so it
was a serious candidate. It was rejected for this stage because the data cannot support it.

@@tbl feasibility | Custom vocabulary training at 14,236 records. **MEASURED**, Round 04.
| Candidate | Requested size | Achieved size | Status |
|---|---:|---:|---|
| BPE joint | 2,000 / 8,000 / 16,000 | as requested | trained |
| Unigram joint | 2,000 | 2,000 | trained |
| Unigram joint | 8,000 | none | infeasible |
| Unigram joint, soft limit | 8,000 | 5,779 | trained |
| Unigram joint, soft limit | 16,000 | **5,779** | trained |

Requesting 8,000 or 16,000 Unigram pieces both return 5,779: that is the ceiling the corpus
supports. BPE reaches any requested size, but only by creating pieces supported by a handful
of occurrences. The registered threshold for custom vocabulary work is 10,000 sentence sides
per language; the authorized corpus has 1,638. The custom vocabularies are kept as research
artifacts, and the planned path at larger data stages is **vocabulary extension**: add pieces
to the NLLB vocabulary and initialize them from existing rows, already implemented in
`src/fidelqubee/models/` (`extend_vocabulary`, `initialize_from_language_tokens`).
