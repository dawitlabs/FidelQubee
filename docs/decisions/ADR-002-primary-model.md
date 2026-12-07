# ADR-002: Primary and comparison models

- **Status:** Accepted, with unresolved feasibility issues recorded
- **Date:** 2026-12-07
- **Round:** 01

## Context

We need a model that translates **directly** between Amharic and Afaan Oromoo in
both directions, with **no English pivot at translation time**. The assignment
names NLLB-200 and mBART-50.

Verified in Round 01 (see
[`../research/model-landscape.md`](../research/model-landscape.md)):

- NLLB-200's tokenizer contains **202** language codes including **both**
  `amh_Ethi` and `gaz_Latn`, confirmed from three independent sources.
- mBART-50's tokenizer contains **52** codes and **neither** Amharic nor Afaan
  Oromoo — nor Tigrinya or Somali. Extracted programmatically from
  `models/mbart50/tokenization_mbart50.py` at `transformers` v5.26.0.
- This machine has **no CUDA GPU**. All training is remote on free-tier GPUs.
- Estimated full fine-tuning memory: ~8.6 GB for 600M, ~19.2 GB for 1.3B,
  **before activations**.

## Decision

| Role | Model |
|---|---|
| **Primary** | `facebook/nllb-200-distilled-600M` |
| **Comparison (coverage)** | `facebook/mbart-large-50` |
| **Comparison (size)** | `facebook/nllb-200-distilled-1.3B` |
| **Adaptation method** | **LoRA** via `peft`, with full fine-tuning as a contingent arm |

Language codes: `amh_Ethi` and `gaz_Latn`. Direction set by `tgt_lang`, which
the tokenizer converts to `forced_bos_token_id`.

## Rationale

### Why NLLB-200 600M is primary

1. **It is the only candidate supporting both languages natively.** Decisive.
2. **It was pretrained for translation**, unlike mT5 (span corruption). This is
   the right choice in *any* low-resource regime, which is what makes the
   decision robust: it does not depend on the exact corpus size, and the Round 01
   figure of ~3,000 trustworthy pairs has since proved to be an undercount (see
   [`ADR-003-dataset-strategy.md`](ADR-003-dataset-strategy.md)). The argument
   holds whether the final corpus is three thousand pairs or thirty thousand.
3. **It gives a real baseline.** Because it already supports both codes, B0
   (unadapted) is measurable with no training and is a genuine supervised
   multilingual baseline.
4. **Direct translation is native**, verified in tokenizer source: `src_lang`
   and `tgt_lang` are required, and `forced_bos_token_id` forces the decoder to
   begin in the target language. English appears nowhere in the path.
5. **It fits free-tier GPUs with LoRA** at ~615M parameters.

### Why LoRA

The memory arithmetic decides it. At roughly 14 bytes per trainable parameter
for AdamW in mixed precision, full fine-tuning needs ~8.6 GB (600M) and
~19.2 GB (1.3B) before activations. LoRA freezes the base weights, removing
optimizer state for them, which makes **both** model sizes trainable and lets
the size comparison (E5) change only scale. Supported by Hu et al. (2021) and
Houlsby et al. (2019).

### Why mBART-50 remains a justified comparison

It cannot translate our languages today, and no language token can be invented
to change that. But Tang et al. (2020,
[arXiv:2008.00401](https://arxiv.org/abs/2008.00401)) — the mBART-50 paper
itself — demonstrates extending mBART-25 to 50 languages without retraining from
scratch. So extension is a **published method with a published precedent**.

Comparing "a model that already knows both languages" against "a model that must
learn them" is a real experiment about whether pretraining coverage or
architecture carries the result. It is also the assignment's requirement, and
the honest way to satisfy it is to treat it as a research question with declared
abort points rather than to pretend it is a configuration change.

### Why the 1.3B model for size comparison

Same family, same tokenizer, same language set, 24+24 layers instead of 12+12.
**One variable changes.** A cross-family comparison would confound scale with
architecture and pretraining data.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| M2M-100 418M | Proven on Amharic by Belay et al. (BLEU 37.79 am→en) and MIT-licensed, but NLLB-200 is its successor with more languages and a larger vocabulary — and **we have not verified Oromo support**, which would mean redoing completed work. Kept as a documented alternative |
| mT5-base | No translation pretraining. Wrong bet with thousands of pairs |
| NLLB-200 3.3B / 54B MoE | Exceeds compute budget. The 3.3B checkpoint also shows an unexplained size discrepancy |
| NLLB-200 1.3B as primary | Memory risk for the main line of work; better as the size comparison |
| Train a Transformer from scratch | A low-resource corpus on any measured estimate. Koehn & Knowles (2017) is explicit about this regime. The conclusion is unchanged by the corpus-size correction in ADR-003 |
| Full fine-tuning as the default | ~8.6 GB before activations for 600M; LoRA is the safer default with full FT as a contingent arm |
| EthioLLM | Covers both languages, but targets five downstream tasks, not bidirectional MT. **Round 02 will assess it** |

## Consequences

**Positive:** both languages supported from day one; a meaningful zero-shot
baseline; direct translation with no pivot; LoRA makes both sizes trainable on
free GPUs; the mBART-50 comparison is grounded in a published method.

**Negative — and material:**

- **NLLB-200 is CC-BY-NC-4.0.** Any model we fine-tune inherits the
  non-commercial restriction. Acceptable for academic research; it forecloses
  commercial use and must be disclosed wherever results appear.
- **FLORES-200 is NLLB-200's own benchmark**, so our baseline is plausibly
  flattered. The B0-vs-B1 comparison stays valid because both are measured
  identically, but no claim about NLLB's general quality is permitted.
- `max_position_embeddings` is **1024**, a hard input limit.
- `gaz_Latn` is West Central Oromo specifically, and its adequacy for our corpus
  is unverified.

## Unresolved feasibility issues

Recorded rather than resolved:

1. **mBART-50 vocabulary coverage of Ethiopic is unmeasured.** It may be bad
   enough to make vocabulary extension mandatory. **Measurable without
   training**, and the first step of E4.
2. **mBART-50 extension may exceed our budget.** Tang et al. used monolingual
   data at pretraining scale per language. "Not feasible within budget" is a
   legitimate reportable outcome.
3. **Language-embedding initialization for new mBART-50 languages is an open
   choice** (random, mean, related-language), with no result of ours to prefer
   one.
4. **GPU memory figures are estimates**, to be replaced by
   `torch.cuda.max_memory_allocated()` measurements.
5. **`gaz_Latn` adequacy needs native-speaker validation.**
6. **The NLLB-200 3.3B parameter discrepancy (~4.39B derived vs "3.3B") is
   unexplained.** Does not affect us; recorded for honesty.

**Revisit when:** mBART-50 coverage is measured, memory is measured on a real
GPU, or EthioLLM proves usable as an initialization.
