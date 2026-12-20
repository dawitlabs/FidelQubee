# Pretrained Model Selection

## Candidates

Four multilingual sequence-to-sequence models were compared, with every value read from the
published `config.json` of each checkpoint (Round 02, `docs/research/model-landscape.md`).

@@tbl models | Verified configuration of the candidate models. **MEASURED** from each model's published configuration.
| Property | NLLB-200 distilled 600M | mBART-large-50 | M2M-100 418M | mT5-base |
|---|---|---|---|---|
| Training objective | translation | multilingual denoising | translation | span denoising |
| Encoder / decoder layers | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| Model dimension | 1,024 | 1,024 | 1,024 | 768 |
| Attention heads | 16 | 16 | 16 | 12 |
| Feed-forward dimension | 4,096 | 4,096 | 4,096 | 2,048 |
| Vocabulary | 256,206 | 250,054 | 128,112 | 250,112 |
| Supports Amharic | **yes** | **no** | yes | yes |
| Supports Afaan Oromoo | **yes** | **no** | yes | yes |
| Tokenizer fertility am / om | 2.27 / 2.27 | 2.29 / 2.90 | not measured | not measured |
| Licence | CC-BY-NC-4.0 | MIT | MIT | Apache-2.0 |

## Assessment

**NLLB-200-distilled-600M: selected.** It supports both languages natively (`amh_Ethi`,
`gaz_Latn`), it is trained for translation, its tokenizer is balanced, and it is distilled
from the larger NLLB-200 model (NLLB Team et al., 2022). Loaded, it has 616,253,440
parameters, which LoRA adapts within the available memory. Transformers 5.26.0 and PEFT
support it. Its licence, CC-BY-NC-4.0, permits non-commercial research and forbids
commercial distribution of derived models; the project records this as a constraint on
publication.

**mBART-50: rejected as primary.** Its 52 language codes include neither Amharic nor Afaan
Oromoo (verified from the published list). It was registered as a comparison for RQ5, but its
weights (2.282 GiB) would take 56.6 minutes at the measured 705 KiB/s line rate and were not
downloaded.

**M2M-100 418M: not selected.** It supports both languages and shares NLLB's architecture
class, but has half the vocabulary (128,112) and no advantage over the selected model.

**mT5-base: rejected.** It is pretrained by span denoising, not translation, so it would
have to learn the translation task itself from 1,034 pairs.

**NLLB-200 1.3B and 3.3B: not run.** The 1.3B model (24+24 layers) is registered for the
model-size question (RQ6) but does not fit adaptation in 15.5 GiB alongside a desktop.

## Why not train a model from scratch

A from-scratch model must learn both languages, both scripts and the translation task from
the training data alone. With 1,034 authorized pairs this is not possible (Chapter 8). The
frozen pretrained model already scores 29.89 chrF++ into Afaan Oromoo and 22.73 into Amharic,
far above the random floors of 16.39 and 5.67 (Chapter 12). Fine-tuning starts from that.

## Licensing and computational requirements

@@tbl modelcost | Adaptation cost on the project hardware. Memory is **ESTIMATE** at about 14 bytes per trainable parameter; parameter counts **MEASURED**.
| Method | Trainable parameters | Optimizer state | Feasible on 4-core CPU, 15.5 GiB |
|---|---:|---:|---|
| Full fine-tuning | 616,253,440 | about 8.6 GB | no |
| LoRA r=8 on q, v | 1,179,648 | about 16 MB | **yes** |

The checkpoint is pinned at revision `f8d333a098d1...` (ADR-002), so the baseline and the
adapted model are guaranteed to share the same base weights.
