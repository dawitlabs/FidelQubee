# Technical Justification

Each design choice is given with the alternative it was compared against and the evidence
that decided it.

@@tbl justify | Justification of each technical choice against its alternatives.
| Choice | Alternatives considered | Why the selected option | Evidence |
|---|---|---|---|
| OPUS inventory, AAU repository, TICO-19, Wikimedia | Web scraping, NLLB mined bitext, MT-generated datasets | Documented provenance and licence; human translations | Web discovery gave 0 pairs from 31,948 URLs; mined rows wrong-language; MT dataset excluded |
| Parallel data | Monolingual text | Supervised NMT needs aligned pairs; back-translation needs a reverse model first | 0 usable monolingual records obtained |
| Normalization profiles | Generic NFKC, lowercasing, repeat-collapsing | Removes spelling variants without merging words | 0 collisions (default); hudhaa fold 268 to 819 round trips |
| SHA-256 document-hash split | Random shuffle with a seed | Reproducible, stable as corpus grows, no document leakage | Corpus release hash re-derived across rounds |
| NLLB SentencePiece tokenizer | Custom BPE / Unigram, mBART tokenizer | Keeps pretrained embeddings; balanced fertility | 2.2666 vs 2.2723; Unigram ceiling 5,779 pieces |
| Transformer | RBMT, SMT, RNN/LSTM | Parallel training, long-range attention, pretrained models exist | Chapter 8 |
| NLLB-200-distilled-600M | mBART-50, M2M-100, mT5, 1.3B | Native support for both languages; translation objective | mBART lacks both languages; mT5 is not a translation model |
| LoRA | Full fine-tuning, adapters | Only feasible method on 15.5 GiB CPU | 1,179,648 vs 616,253,440 trainable; about 16 MB vs 8.6 GB state |
| AdamW | SGD, Adafactor | Robust default for Transformer fine-tuning | Stable pilot loss after the accumulation fix |
| FLORES-200 devtest | TICO-19 test, own test split | Multi-domain, professional, comparable | Own test split 79% public health |
| chrF++ (primary), with BLEU, chrF, spBLEU | BLEU only | Robust to morphological variation | Prior work: BLEU 4.53 with chrF 40.29 |
| Bootstrap CI and randomization | Point estimates only | A difference without an interval is not a result | Six CIs contain zero |
| Direct bidirectional model | English pivot; two one-way models | No compounding errors; shared learning | Equation {{eq:pivot}} |
| Beam 2 | Greedy, beam 4, length penalties | Highest development chrF++ in both directions | 34.36 / 22.67 vs 33.77 / 21.92 at beam 4 |

## Choices that were deliberately not made

- **Training on FLORES-200**, although its licence permits it: a benchmark seen in training
  measures nothing.
- **Quantizing the model for speed**: it would change the model being measured and confound
  the B0 to B1 comparison.
- **Automatic language detection in the interface**: on a scarce pair a detector would cause
  silent errors; an explicit choice fails visibly.
- **Training on the AAU corpus**: 11,251 clean pairs, refused because their licence does not
  address training.
