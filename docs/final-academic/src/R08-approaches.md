# Comparative Analysis of Approaches

## Translation paradigms

**Rule-based MT (RBMT)** uses hand-written dictionaries and grammar rules. It needs no
parallel data but requires linguists to encode the morphology and syntax of both languages,
which is very costly for two morphologically rich languages, and it is brittle outside its
rules. **Statistical MT (SMT)** learns word alignments (IBM models) and phrase tables from
parallel data (Koehn et al., 2003); the 2018 Moses system for this pair reached BLEU 17.79
on its own religious test split. SMT handles morphology poorly because each word form is a
separate symbol. **RNN/LSTM encoder-decoders** (Sutskever et al., 2014; Bahdanau et al.,
2014) learn continuous representations and, with attention, align words softly, but process
tokens sequentially, train slowly and struggle with long sentences. **Transformers**
(Vaswani et al., 2017) replace recurrence with attention, train in parallel, and are the
basis of every large multilingual translation model available today.

@@tbl paradigms | Comparison of translation paradigms for this language pair.
| Criterion | Rule-based | Statistical | RNN/LSTM | Transformer |
|---|---|---|---|---|
| Parallel data needed | none | moderate | large | large (small if pretrained) |
| Handles rich morphology | only if encoded by hand | poorly | with subwords | with subwords |
| Long-range dependencies | rule-limited | phrase-limited | weak | strong |
| Training parallelism | n/a | high | low (sequential) | high |
| Pretrained models for am/om | none | none | none | NLLB-200, M2M-100, mT5 |
| Suitability here | low | low | medium | **high** |

## English-pivot versus direct bidirectional translation

@@tbl pivot | Pivot and direct translation compared.
| Criterion | English pivot | Direct bidirectional (selected) |
|---|---|---|
| Models at inference | two (am-en, en-om) or two passes | one, one pass |
| Error behaviour | errors compound across legs | single model error |
| Information loss | gender, politeness, vowel-length distinctions lost at English | no intermediate language |
| Data used | abundant English-paired data | scarce direct data |
| Latency | two decoding passes | one decoding pass |
| Fit for this project | rejected for the translation path | selected |

The pivot's one real advantage is data: there is far more Amharic-English and English-Oromo
data. The project captures that advantage without the pivot's costs by using English-paired
corpora offline to **mine** direct pairs (Chapter 16), while keeping English out of
translation.

## Training from scratch versus fine-tuning a pretrained model

Koehn and Knowles (2017) report that NMT overtakes phrase-based SMT only beyond roughly one
million words of parallel text. The authorized corpus is about three orders of magnitude
smaller. A Transformer trained from scratch on 1,034 pairs would learn neither language.

@@tbl scratch | Training from scratch against fine-tuning.
| Criterion | From scratch | Fine-tune pretrained (selected) |
|---|---|---|
| Data needed | millions of pairs | hundreds to thousands |
| Compute | days to weeks of GPU time | hours on GPU; feasible pilot on CPU |
| Prior knowledge of am/om | none | NLLB-200 trained on both |
| Risk with 1,034 pairs | model fails to learn | model already translates (chrF++ 29.89 / 22.73) |
| Custom vocabulary | required | pretrained vocabulary retained |

## Why the selected approach suits this problem

The selected approach is a pretrained Transformer (NLLB-200), adapted with LoRA, translating
directly in both directions with one model. Each part answers one constraint: the pretrained
model answers data scarcity; LoRA answers the hardware limit; direct translation avoids
pivot information loss; and bidirectional sharing lets both directions learn from the same
1,034 pairs.
