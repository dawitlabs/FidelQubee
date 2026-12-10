# Model Selection and Comparative Analysis

Four pretrained multilingual architectures were compared on measured properties, and a fifth
option, training from scratch, was evaluated and rejected. This chapter gives the comparison,
the decision, and the two measurements that settled it.

## The candidates

@@tbl model-comparison | Verified configuration of the four candidate architectures. **MEASURED**: every row read from the published `config.json` of each checkpoint during Round 02, recorded in `docs/research/model-landscape.md`. Nothing in this table is quoted from a paper.
| | NLLB-200 distilled 600M | NLLB-200 distilled 1.3B | mBART-large-50 | M2M-100 418M | mT5-base |
|---|---|---|---|---|---|
| Hugging Face id | `facebook/nllb-200-distilled-600M` | `facebook/nllb-200-distilled-1.3B` | `facebook/mbart-large-50` | `facebook/m2m100_418M` | `google/mt5-base` |
| `model_type` | `m2m_100` | `m2m_100` | `mbart` | `m2m_100` | `mt5` |
| Architecture class | `M2M100ForConditionalGeneration` | same | `MBartForConditionalGeneration` | same as NLLB | `MT5ForConditionalGeneration` |
| Vocabulary | 256,206 | 256,206 | 250,054 | 128,112 | 250,112 |
| `d_model` | 1,024 | 1,024 | 1,024 | 1,024 | 768 |
| Encoder / decoder layers | 12 / 12 | 24 / 24 | 12 / 12 | 12 / 12 | 12 / 12 |
| Attention heads | 16 | 16 | 16 | 16 | 12 |
| Feed-forward dimension | 4,096 | 8,192 | 4,096 | 4,096 | 2,048 |
| Maximum positions | 1,024 | 1,024 | 1,024 | 1,024 | relative |
| Licence | CC-BY-NC-4.0 | CC-BY-NC-4.0 | MIT | MIT | Apache-2.0 |
| **Supports `amh_Ethi`** | **yes** | **yes** | **no** | yes | yes |
| **Supports `gaz_Latn`** | **yes** | **yes** | **no** | yes | yes |

One row decides most of the chapter. **mBART-50's 52 language codes include neither Amharic
nor Afaan Oromoo.** The project verified this by reading the published code list rather than
by assuming, and recorded all 52 codes verbatim in the model landscape document so the claim
is checkable.

### Parameter counts, derived rather than claimed

Published model names are marketing labels and are sometimes wrong. The project derived
parameter counts from measured checkpoint sizes, assuming fp32 storage, and compared them
with the labels.

@@tbl param-derivation | Checkpoint size, derived parameter count and published label. **MEASURED** checkpoint sizes; **DERIVED** parameter counts at 4 bytes per parameter. The 3.3B row is the reason this table exists.
| Model | Checkpoint size | Derived parameters | Published label |
|---|---:|---:|---|
| NLLB-200 distilled 600M | 2.460 GB | ~615M | "600M", consistent |
| NLLB-200 distilled 1.3B | 5.483 GB | ~1,371M | "1.3B", consistent |
| NLLB-200 3.3B | 17.577 GB | ~4,394M | "3.3B", **inconsistent** |
| mBART-large-50 | 2.445 GB | ~611M | ~611M, consistent |
| M2M-100 418M | 1.936 GB | ~484M | "418M", mild overshoot |
| mT5-base | 2.330 GB | ~582M | "580M", consistent |

The project's own trained model reports 616,253,440 total parameters when loaded, against the
~615M derived here, which is agreement at the precision the derivation supports.

## The decision criteria

Six criteria were registered before the comparison, in this priority order.

1. **Does it support both languages natively?** A model that does not must learn them from
   this project's corpus, which has 1,034 authorized pairs.
2. **Is it a translation model or a general text-to-text model?** mT5 is pretrained on a
   denoising objective, not on translation, so it would need to learn the task as well as the
   pair.
3. **Is the tokenizer balanced across the two languages?** Chapter 10 measured this.
4. **Does it fit in memory for adaptation on 15.5 GiB of RAM with no GPU?**
5. **Is it supported by the installed library version?** Transformers v5 is a major version
   and the project verified support rather than assuming it.
6. **What does the licence permit?**

## Candidate assessment

**NLLB-200 distilled 600M. Selected.** It supports both languages natively, it is a
translation model, its tokenizer is balanced at 2.2666 against 2.2723 tokens per word, it is
adaptable with LoRA inside the available memory, `Seq2SeqTrainer` and `peft` support it in
Transformers v5.26.0, and its licence is CC-BY-NC-4.0, which permits non-commercial research
use and forbids the project from publishing a commercial artifact. The licence is recorded as
a constraint on distribution rather than treated as an obstacle to the work.

The known limitations are recorded with the selection, not hidden by it: its training data is
machine-mined with the quality problems Chapter 5 measured, its quality across low-resource
languages is uneven, and its 1,024-position limit bounds input length.

**NLLB-200 distilled 1.3B. Registered for the model-size comparison, not run.** It is the
same architecture at 24+24 layers. RQ6 asks whether size helps when the bottleneck is data,
and the honest answer is that this project cannot run the experiment: the memory required for
adaptation exceeds what is available alongside a desktop.

**mBART-50. Registered as the comparison model, blocked.** It does not support either
language, which makes it the right vehicle for RQ5, "can a model be adapted to languages it
does not support". The measured obstacle is bandwidth.

@@fig mbart-cost | The measured download cost of mBART-50 on this project's connection. **MEASURED**, Round 06: 705 KiB/s line rate, 2.282 GiB for the PyTorch path alone and 4.559 GiB for the whole repository, which a bare `snapshot_download` would fetch because it includes a TensorFlow copy of the same weights. | charts/round-06/mbart-download-cost.svg | 92%

@@tbl mbart-cost | mBART-50 acquisition cost. **MEASURED**. `weights_downloaded` is 0: the cost was measured from the repository listing and the line rate, and the decision was taken before spending the time.
| Quantity | Value |
|---|---:|
| Measured line rate | 705 KiB/s |
| PyTorch path | 2.282 GiB |
| Whole repository | 4.559 GiB |
| Time for the PyTorch path | 56.6 minutes |
| Time for the whole repository | 113 minutes |
| Weights actually downloaded | **0** |

Restricting the download to the PyTorch path with `allow_patterns` halves the cost and is the
only affordable form. The experiment remains registered and unrun, and Chapter 20 lists it as
a limitation rather than as future work this project is pretending to have done.

**M2M-100 418M. Considered, not selected.** It supports both languages and shares NLLB's
architecture class, but its vocabulary is 128,112 against NLLB's 256,206 and it is not
distilled from a translation-specialised teacher of NLLB's scale. It offers no advantage over
the selected model for this pair.

**mT5-base. Considered and rejected.** It is a text-to-text model pretrained by denoising,
not a translation model. Adapting it would require teaching the translation task itself from
1,034 pairs. Its smaller `d_model` of 768 and relative position embeddings are not
disadvantages in themselves; the objective mismatch is decisive.

**Training from scratch. Rejected on measured grounds.** Koehn and Knowles (2017) place the
crossing point where neural translation overtakes phrase-based statistical translation at
roughly one million parallel words. The authorized corpus is three orders of magnitude below
that. A from-scratch Transformer trained on 1,034 pairs would underperform the 2018
phrase-based system reviewed in Chapter 3, and the project would have spent its compute
proving a known result.

## The adaptation method

Three methods were available for the selected model.

@@tbl adaptation-methods | Adaptation methods and their measured or derived cost on this hardware. **DERIVED** memory at roughly 14 bytes per trainable parameter for weights, gradients and Adam moments; **MEASURED** trainable counts.
| Method | Trainable parameters | Optimizer state memory | Viable here |
|---|---:|---:|---|
| Full fine-tuning | 616,253,440 | ~8.6 GB | **no**, against 15.5 GiB shared with a desktop |
| LoRA r=8 on `q_proj`, `v_proj` | 1,179,648 | ~16 MB | **yes**, selected |
| LoRA at higher rank | larger | proportional | registered as E3b, not run |

LoRA was selected and its placement measured rather than assumed.

@@fig adapter-placement | Where the adapter actually lands in the model: 72 modules across encoder self-attention, decoder self-attention and decoder cross-attention, 24 each, giving 144 adapter tensors. **MEASURED**, Round 06, read from the loaded model. | charts/round-06/adapter-placement.svg | 92%

@@fig parameter-budget | The trainable fraction of the model, drawn to scale. **MEASURED**: 1,179,648 trainable of 616,253,440 total, which is 0.191423%. | parameter-budget.svg | 97%

@@tbl adapter-placement | The measured adapter placement. **MEASURED**: `docs/charts/round-06/statistics.json`, with `torch` 2.15.0+cpu and `transformers` 5.26.0.
| Quantity | Value |
|---|---:|
| Total parameters | 616,253,440 |
| Trainable parameters | 1,179,648 |
| Frozen parameters | 615,073,792 |
| Trainable percentage | 0.191423% |
| Adapter tensors | 144 |
| Adapted modules | 72 |
| Encoder self-attention modules | 24 |
| Decoder self-attention modules | 24 |
| Decoder cross-attention modules | 24 |

Verifying placement matters because a LoRA configuration that silently matches nothing trains
nothing, and the loss curve of a model training zero parameters looks like a model that is
simply not learning. The project asserts the count rather than inspecting a log:
`verify_lora_only` and `verify_lora_with_modules_to_save` are gates, and Chapter 19 describes
the mutation that proves they fire.

## What the pretrained model already knows

Before adapting anything, the project measured how well the frozen model already explains its
own data, in teacher-forced cross-entropy.

@@fig pretrained-ce | Teacher-forced cross-entropy of the frozen pretrained model on the authorized corpus and on FLORES-200 dev, both directions. **MEASURED**, Round 06, 6 examples per direction. | charts/round-06/pretrained-cross-entropy.svg | 92%

@@tbl pretrained-ce | The frozen model's teacher-forced cross-entropy, in nats per token. **MEASURED**, 6 examples per direction. The small sample is stated because it bounds what can be concluded.
| Data | Direction | Mean cross-entropy | Min | Max | Mean target tokens |
|---|---|---:|---:|---:|---:|
| authorized corpus | amh to gaz | 4.1253 | 3.2221 | 5.3549 | 69.0 |
| authorized corpus | gaz to amh | 3.3434 | 2.5579 | 4.8860 | 64.0 |
| FLORES-200 dev | amh to gaz | 3.7536 | 3.0117 | 4.7778 | 51.7 |
| FLORES-200 dev | gaz to amh | 2.4640 | 1.7926 | 3.2653 | 51.2 |

Two uses were made of this measurement. It establishes the scale a training loss should be
compared against, which is how Chapter 13's defect was detected: a training loss of 12.087
against a pretrained cross-entropy of 3.34 to 4.13 is not a model learning slowly, it is a
model being driven by a wrong objective. And it shows the model finds FLORES-200 easier than
the project's own corpus in both directions, which is consistent with FLORES-200 being
general-domain Wikipedia-derived text and the corpus being religious and public-health text.

## The decision, recorded

ADR-002 records the selection of `facebook/nllb-200-distilled-600M` at revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d`, with LoRA adaptation, with mBART-50 registered as
the comparison and the 1.3B model registered for the size question.

Pinning the revision is not ceremony. A checkpoint that changes under a moving tag would
invalidate every comparison in Chapter 16, and the revision is what makes the baseline and
the adapted model the same base model.
