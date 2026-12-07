# Model landscape

Every value in the tables below was read from an authoritative source during
Round 01 — the model's `config.json` on the Hugging Face Hub, the Hugging Face
model API, or the tokenizer source in `huggingface/transformers` at tag
`v5.26.0`. Commands are in [`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md).

No model was downloaded. Parameter counts are **derived** from checkpoint file
sizes and are labelled as such.

---

## 1. Language identifier verification

The assignment names two identifiers and asks that they be verified
independently. They were, from three sources.

| Identifier | Language | FLORES-200 list | NLLB tokenizer source | HF dataset language list |
|---|---|---|---|---|
| `amh_Ethi` | Amharic | ✅ present | ✅ present | ✅ `amh` |
| `gaz_Latn` | West Central Oromo | ✅ present | ✅ present | ✅ `gaz` |

**Sources**

1. `facebookresearch/flores`, `flores200/README.md` — "Amharic | amh_Ethi" and
   "West Central Oromo | gaz_Latn".
2. `huggingface/transformers` v5.26.0,
   `src/transformers/models/nllb/tokenization_nllb.py` — both codes appear in
   `FAIRSEQ_LANGUAGE_CODES`, which holds **202** entries.
3. `Muennighoff/flores200` dataset card language list.

**Both identifiers are confirmed correct.**

### Two details that matter

**`gaz_Latn` is West Central Oromo, not generic Oromo.** The FLORES-101→200 code
map records `gaz_Latn | orm`: FLORES-101's macrolanguage "Oromo" (`orm`) was
narrowed to West Central Oromo (`gaz`) in FLORES-200. Whether this adequately
covers our corpus is an open linguistic question — see
[`linguistic-analysis.md`](linguistic-analysis.md) §2.6. There is **exactly one**
Oromo code among NLLB's 202, so there is no alternative to choose.

**The NLLB tokenizer has 202 codes; FLORES-200 lists 204.** The difference is
not an error in either, and the exact delta was computed:

- In FLORES-200 but not the NLLB tokenizer: `arb_Latn`, `min_Arab`, `sat_Olck`
- In the NLLB tokenizer but not FLORES-200: `sat_Beng`

Santali appears as `sat_Beng` in the model and `sat_Olck` in the benchmark — a
script difference. Neither affects our languages, but it is recorded because
"NLLB-200 supports 200 languages" is looser than the artefacts, and anyone
reproducing our counts will hit the same discrepancy.

### Ethiopic-script coverage in NLLB-200

Only **two** Ethiopic-script codes exist in the model: `amh_Ethi` and
`tir_Ethi` (Tigrinya). Consequences for us:

- There is no closely related Ethiopic-script language to borrow from beyond
  Tigrinya.
- Our source and target sit in **different scripts and different language
  families**, so the model cannot lean on surface overlap. Whatever transfer
  exists is semantic, learned in the shared representation space.

---

## 2. Verified architecture comparison

Read from each model's `config.json`:

| | NLLB-200 distilled 600M | NLLB-200 distilled 1.3B | mBART-large-50 | M2M-100 418M | mT5-base |
|---|---|---|---|---|---|
| HF id | `facebook/nllb-200-distilled-600M` | `facebook/nllb-200-distilled-1.3B` | `facebook/mbart-large-50` | `facebook/m2m100_418M` | `google/mt5-base` |
| `model_type` | `m2m_100` | `m2m_100` | `mbart` | `m2m_100` | `mt5` |
| Architecture class | `M2M100ForConditionalGeneration` | `M2M100ForConditionalGeneration` | `MBartForConditionalGeneration` | `M2M100ForConditionalGeneration` | `MT5ForConditionalGeneration` |
| `vocab_size` | 256,206 | 256,206 | 250,054 | 128,112 | 250,112 |
| `d_model` | 1024 | 1024 | 1024 | 1024 | 768 |
| Encoder layers | 12 | 24 | 12 | 12 | 12 |
| Decoder layers | 12 | 24 | 12 | 12 | 12 |
| Attention heads | 16 | 16 | 16 | 16 | 12 |
| FFN dim | 4096 | 8192 | 4096 | 4096 | 2048 (`d_ff`) |
| Max positions | 1024 | 1024 | 1024 | 1024 | relative |
| Licence | **CC-BY-NC-4.0** | **CC-BY-NC-4.0** | MIT | MIT | Apache-2.0 |
| Gated | No | No | No | No | No |

**Engineering note:** NLLB-200 is *implemented* as M2M-100 in `transformers`
(`model_type: m2m_100`). Code loading NLLB uses `M2M100ForConditionalGeneration`
with `NllbTokenizer`. This is easy to get wrong when reading the NLLB paper,
which describes a Mixture-of-Experts model: **the released distilled checkpoints
are dense**, not MoE.

### Parameter counts — derived, not claimed

The Hub API reports `safetensors` parameter totals only for repositories that
publish `.safetensors`. Most of these publish `pytorch_model.bin`, so the API
returned no count. Totals below are derived from measured file sizes assuming
fp32 weights (4 bytes/parameter).

The method is validated: `facebook/mbart-large-50-many-to-many-mmt` reports
**611,129,542** parameters via the API, and the same-architecture
`facebook/mbart-large-50` checkpoint is 2.445 GB → 611M by division. The method
agrees to three significant figures.

| Model | Checkpoint size (measured) | Derived params (fp32) | Published label |
|---|---|---|---|
| NLLB-200 distilled 600M | 2.460 GB | ~615M | "600M" ✅ consistent |
| NLLB-200 distilled 1.3B | 5.483 GB | ~1,371M | "1.3B" ✅ consistent |
| NLLB-200 3.3B | 17.577 GB (3 shards) | ~4,394M | "3.3B" ⚠️ **inconsistent** |
| mBART-large-50 | 2.445 GB | ~611M | ~611M ✅ verified via API |
| M2M-100 418M | 1.936 GB | ~484M | "418M" ⚠️ mild overshoot |
| mT5-base | 2.330 GB | ~582M | "580M" ✅ consistent |

**Unresolved:** the NLLB-200 3.3B checkpoint is ~33% larger than 3.3B fp32
weights would require. Hand-calculating the architecture gives roughly 3.3–3.9B
depending on whether the output projection is tied, which still does not reach
4.39B, so the checkpoint likely carries additional tensors. **We do not claim to
know why.** It does not affect the project — 3.3B is far outside our compute
budget — but the discrepancy is recorded rather than smoothed over.

---

## 3. Full model assessment

### NLLB-200 distilled 600M — **recommended primary**

| Property | Value |
|---|---|
| Architecture | Dense Transformer encoder–decoder, 12+12 layers, d_model 1024 |
| Parameters | ~615M (derived) |
| Languages | 202 codes, **including both of ours** |
| Our identifiers | `amh_Ethi`, `gaz_Latn` — both verified present |
| Tokenization | SentencePiece, 256,206 vocab, via `NllbTokenizer` |
| Pretraining objective | Supervised multilingual MT (distilled from the 54B MoE teacher) |
| Licence | **CC-BY-NC-4.0 — non-commercial** |
| Fine-tuning | `Seq2SeqTrainer`; LoRA via `peft`; verified present in Transformers v5.26.0 |
| Direct translation | **Yes, natively.** Target language set by `forced_bos_token_id`; no English pivot |
| Known limitations | Mined training data; quality uneven across low-resource languages; non-commercial licence; 1024-position limit |

**Why primary:** it is the only candidate that supports both languages out of
the box, it was pretrained *for translation* rather than for denoising, it gives
us a genuine zero-shot baseline to measure against, and ~615M parameters fit
free-tier GPU memory with LoRA. Full rationale in
[`../decisions/ADR-002-primary-model.md`](../decisions/ADR-002-primary-model.md).

### NLLB-200 distilled 1.3B — **recommended model-size comparison**

Same family, 24+24 layers, FFN 8192, ~1,371M parameters, same tokenizer and
language set. Serves the model-size experiment with **one variable changed**,
which is exactly what a size comparison requires. Memory is the risk; see §5.

### mBART-50 — **recommended comparison model, with a verified caveat**

| Property | Value |
|---|---|
| Architecture | Transformer encoder–decoder, 12+12, d_model 1024 |
| Parameters | ~611M (verified via API on the mmt variant) |
| Languages | **52 language codes** |
| Our identifiers | **Neither Amharic nor Afaan Oromoo is present** |
| Tokenization | SentencePiece, 250,054 vocab, via `MBart50Tokenizer` |
| Pretraining objective | Multilingual denoising (mBART), then multilingual MT fine-tuning |
| Licence | MIT |

**The assignment's premise is confirmed mechanically.** The full
`FAIRSEQ_LANGUAGE_CODES` list was extracted from
`src/transformers/models/mbart50/tokenization_mbart50.py` at v5.26.0 and
programmatically filtered: **no Amharic, no Oromo, no Tigrinya, no Somali.** The
list contains 52 codes despite the "50" in the name:

```
ar_AR cs_CZ de_DE en_XX es_XX et_EE fi_FI fr_XX gu_IN hi_IN it_IT ja_XX kk_KZ
ko_KR lt_LT lv_LV my_MM ne_NP nl_XX ro_RO ru_RU si_LK tr_TR vi_VN zh_CN af_ZA
az_AZ bn_IN fa_IR he_IL hr_HR id_ID ka_GE km_KH mk_MK ml_IN mn_MN mr_IN pl_PL
ps_AF pt_XX sv_SE sw_KE ta_IN te_IN th_TH tl_XX uk_UA ur_PK xh_ZA gl_ES sl_SI
```

The closest African languages are Afrikaans, Swahili and Xhosa — none
Ethio-Semitic or Cushitic, none Ethiopic-script.

**We state plainly: mBART-50 cannot translate Amharic or Afaan Oromoo, and no
language token can be invented to make it do so.** Adding a language is a
documented research procedure, not a configuration change.

**Why it is still a scientifically justified comparison.** Tang et al. (2020,
[arXiv:2008.00401](https://arxiv.org/abs/2008.00401)) — the mBART-50 paper
itself — is titled *Multilingual Translation with Extensible Multilingual
Pretraining and Finetuning* and demonstrates extending mBART-25 to 50 languages
without retraining from scratch. So the extension question has a published
method and a published precedent. Comparing "a model that already knows both
languages" against "a model that must learn them" is a real experiment about
whether pretraining coverage or architecture carries the result.

**Unresolved feasibility issues, stated as such:**

1. Tang et al. extended using **monolingual data at pretraining scale** per new
   language. We have not established that we can obtain or afford that.
2. Vocabulary: mBART-50's SentencePiece model was not trained on Ethiopic.
   **Unverified and a Round 02 task:** how badly Amharic fragments under it, and
   whether coverage is so poor that vocabulary extension is mandatory rather
   than optional. This is measurable without any training and will be measured.
3. New language embeddings must be initialized. Random initialization, mean
   initialization, and reuse of a related language's embedding are all
   defensible; which is best for our case is an open question.
4. It is entirely possible that adapting mBART-50 within our compute budget
   produces a model far worse than unadapted NLLB-200. **That is a legitimate
   and reportable result**, not a failure, and we will report it if it happens.

### M2M-100 418M — considered, not selected

~484M parameters derived, MIT licence, 128,112 vocab, 100 languages.
**[SOURCED]** It is the model Belay et al. (2022) fine-tuned for Amharic–English,
reaching BLEU 37.79 (am→en), so it is proven workable for Amharic. **Not
selected** because NLLB-200 is its successor from the same lineage, covers more
languages with a larger vocabulary, and critically we have **not verified**
whether M2M-100's 100-language set includes Oromo. Choosing it would mean
re-running the verification we already completed for NLLB. Kept as a documented
alternative, especially if its MIT licence later matters more than quality.

### mT5-base — considered and rejected

~582M derived, Apache-2.0, 250,112 vocab, 101 languages. Rejected as both
primary and comparison: mT5 is pretrained only on **span corruption**, so it is
not a translation model and must learn translation from our supervised data. We
have on the order of **thousands** of high-quality direct pairs. Starting from a
model with no translation ability is the wrong use of that data. Recorded so the
rejection is deliberate rather than an oversight.

### Other Ethiopian-language models surveyed

- **EthioLLM** (Tonja et al. 2024, [arXiv:2403.13737](https://arxiv.org/abs/2403.13737)) — models for Amharic, Ge'ez, Afaan Oromoo, Somali, English, plus Ethiobenchmark, via the `EthioNLP` organization. Covers **both** our languages, which makes it genuinely relevant, but it targets five downstream tasks rather than bidirectional MT for our pair. **Round 02 task:** evaluate whether any released checkpoint is a usable MT initialization.
- **NLLB-200 3.3B / 1.3B dense / 54B MoE** — out of compute budget.
- **Helsinki-NLP OPUS-MT** — Apache-2.0, but the multilingual `mul-en` models are English-centric and we found no direct Amharic↔Oromo model. Not pursued.

---

## 4. Transformers v5 compatibility — verified, because v5 is a major version

`transformers` is at **5.26.0**. A major version bump risks removing APIs the
assignment requires, so each was checked at tag `v5.26.0` rather than assumed.

| Requirement | Status at v5.26.0 | Evidence |
|---|---|---|
| `Seq2SeqTrainer` | ✅ Present | `src/transformers/trainer_seq2seq.py`, `class Seq2SeqTrainer(Trainer)` with `evaluate`, `predict`, `prediction_step` |
| NLLB support | ✅ Present | `models/nllb/` |
| mBART support | ✅ Present | `models/mbart/` |
| mBART-50 tokenizer | ✅ Present | `models/mbart50/tokenization_mbart50.py`, `class MBart50Tokenizer` |
| M2M-100 support | ✅ Present | `models/m2m_100/` |
| mT5 support | ✅ Present | `models/mt5/` |

**Breaking change found.** The slow/fast tokenizer split is gone. In v5,
`tokenization_nllb_fast.py` and `tokenization_mbart_fast.py` **return 404**, and
the remaining classes derive from a new `TokenizersBackend`:

```python
class NllbTokenizer(TokenizersBackend)
class MBart50Tokenizer(TokenizersBackend)
```

So `NllbTokenizerFast` and `MBart50TokenizerFast` should not be imported, and
`use_fast=` is no longer meaningful. Tutorials written against v4 will break
here. Recorded in [`../architecture/technical-specification.md`](../architecture/technical-specification.md).

**Confirmed present in `NllbTokenizer`:** `src_lang`, `tgt_lang` and the
`forced_bos_token_id` mechanism that selects the target language. The source
raises `ValueError("Translation requires a 'src_lang' and a 'tgt_lang' for this
model")` if either is missing, and sets
`inputs["forced_bos_token_id"] = tgt_lang_id`. This is the exact mechanism by
which translation is directed to Afaan Oromoo **without any English pivot**.

---

## 5. Hardware requirements — measured vs. estimated

**Measured** (see [`../rounds/ROUND_01_REPORT.md`](../rounds/ROUND_01_REPORT.md)):
this machine has an Intel i5-6300U, 4 logical cores, 15.49 GiB RAM, **no CUDA
GPU**. It cannot train any of these models in reasonable time.

**Estimated, with the arithmetic shown.** These are not measurements. For
Adam/AdamW in mixed precision, per trainable parameter: 2 bytes fp16 weight +
4 bytes fp32 master + 4 bytes momentum + 4 bytes variance ≈ **14 bytes**, plus
activations, which depend on batch size and sequence length and are not
estimated here.

| Scenario | Trainable params | Optimizer + weights estimate |
|---|---|---|
| 600M full fine-tune | ~615M | ~8.6 GB, **before activations** |
| 600M + LoRA | ~0.1–1% of 615M | frozen weights ~1.2 GB fp16 + ~0.1 GB adapter state |
| 1.3B full fine-tune | ~1,371M | ~19.2 GB, **before activations** — exceeds a 16 GB free-tier GPU |
| 1.3B + LoRA | ~0.1–1% of 1,371M | frozen weights ~2.7 GB fp16 + small adapter state |
| 600M inference fp16 | — | ~1.2 GB weights |
| 600M inference int8 | — | ~0.6 GB weights |

**Direct conclusion:** full fine-tuning of the 1.3B model is **not feasible** on
free-tier GPUs, while **LoRA makes both model sizes feasible**. This is the
decisive argument for LoRA in
[`../decisions/ADR-002-primary-model.md`](../decisions/ADR-002-primary-model.md),
and it is why the model-size comparison is planned with LoRA on both sides
rather than full fine-tuning.

**These estimates must be replaced by measurements** from `torch.cuda.max_memory_allocated()`
in Round 03. Until then they are labelled estimates everywhere they appear.

---

## 6. Recommendation

| Role | Model | Justification |
|---|---|---|
| **Primary** | NLLB-200 distilled 600M | Only candidate natively supporting both verified language codes; translation-pretrained; provides a real zero-shot baseline; fits free-tier GPU with LoRA |
| **Comparison (coverage)** | mBART-50 | Tests whether pretraining coverage or architecture drives quality; extension has a published method (Tang et al. 2020); **feasibility unresolved** |
| **Comparison (size)** | NLLB-200 distilled 1.3B | Isolates scale with one variable changed |
| Documented alternative | M2M-100 418M | Proven on Amharic by Belay et al.; MIT licence; Oromo support unverified |
| Rejected | mT5-base | No translation pretraining; wrong bet with thousands of pairs |
| Out of budget | NLLB-200 3.3B / 54B MoE | Exceeds available compute |

### Unresolved feasibility issues, consolidated

1. **mBART-50 vocabulary coverage for Ethiopic is unmeasured.** It may be bad
   enough to force vocabulary extension. Measurable without training; Round 02.
2. **mBART-50 language extension may exceed our data and compute budget.** Tang
   et al. used pretraining-scale monolingual data per language.
3. **Language-embedding initialization strategy for new mBART-50 languages is
   an open choice**, with no result of ours to prefer one.
4. **GPU memory numbers are estimates**, not measurements.
5. **`gaz_Latn`'s adequacy for our corpus needs native-speaker validation.**
6. **The NLLB-200 3.3B parameter discrepancy is unexplained.**
7. **No EthioLLM checkpoint has been assessed as an MT initialization.**
