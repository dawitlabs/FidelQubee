# Experimental design

## 1. Research questions

| # | Question | Measurable by |
|---|---|---|
| RQ1 | Can a pretrained multilingual model be adapted to translate directly between Amharic and Afaan Oromoo, in both directions, without an English pivot? | B1 vs B0, both directions |
| RQ2 | Does Amharic Fidel homophone normalization help, as Belay et al. (2022) found for Amharic–English? | E1 |
| RQ3 | How well does NLLB's SentencePiece vocabulary represent each language, and does its segmentation respect morphology? | E2, no training needed |
| RQ4 | Does parameter-efficient fine-tuning match full fine-tuning in our data regime? | E3 |
| RQ5 | Can mBART-50 be adapted to two languages it does not support, and how does it compare? | E4 |
| RQ6 | Does model size help when the bottleneck is data, not capacity? | E5 |

RQ1 is the project. RQ2–RQ6 are the controlled experiments.

## 2. Baseline first

**B0 — unadapted NLLB-200 600M, measured on FLORES-200 devtest, both
directions, with chrF++ (`word_order=2`) and BLEU, signatures recorded.**

This is the first measurement of the project, not the last. It requires **no
training**, only inference, so there is no reason to defer it. Every subsequent
claim is a comparison against it.

NLLB-200 already supports both language codes, so B0 is a genuine supervised
multilingual baseline rather than a zero-shot curiosity — the model was trained
on `amh_Ethi` and `gaz_Latn`, though not necessarily on that pairing.

Disclosures that travel with B0 are in
[`evaluation-protocol.md`](evaluation-protocol.md) §4.

## 3. Controlled experiments

Each changes **one** variable. All share: same splits, same seed, same metric
configuration, both directions, significance tested.

### E1 — Normalization effectiveness (RQ2)

| Arm | Amharic preprocessing |
|---|---|
| E1a | No normalization |
| E1b | Full normalization, homophones folded (default) |
| E1c | Normalization without homophone folding (`fold_homophones=False`) |
| E1d | Homophones folded plus `fold_velar_h=True` |

E1b vs E1c isolates **homophone folding** from the safe operations (NFC,
zero-width removal, whitespace, wordspace conversion). E1d tests the contested
ኸ series.

Afaan Oromoo normalization is **not** an arm, because its operations are
non-destructive by construction (apostrophe unification, zero-width removal) and
there is no defensible "collapse doubling" arm to compare against. Testing one
would mean deliberately corrupting the data.

Hypothesis: E1b ≥ E1c, following Belay et al. (2022). **Their result is for
Amharic–English and may not transfer**, which is precisely why this is an
experiment and not an assumption. E1d has no prior and may well hurt.

### E2 — Tokenization analysis (RQ3) — **no training required**

Measured per language on our corpus:

- **Fertility**: subwords per orthographic word. Expected higher for Amharic,
  since one word carries more morphemes; the asymmetry already visible in the
  OPUS token counts (651,635 Amharic vs 916,783 Oromo tokens for the same
  109,805 pairs) predicts this.
- **Character coverage**: unknown-character rate, especially Ethiopic.
- **Morpheme-boundary agreement**: how often a subword boundary coincides with a
  plausible morpheme boundary. Requires annotated segmentations, so this part is
  **blocked on native-speaker input** and will be reported as such if unmet.
- **Qubee integrity**: how often digraphs (`ch`, `dh`, `ny`, `ph`, `sh`) and
  doubled letters are split across tokens.

Also run for **mBART-50's** tokenizer, which answers the Ethiopic-coverage
question in [`../research/model-landscape.md`](../research/model-landscape.md)
§3 before committing compute to E4.

Deliverable: the subword visualization the assignment's demonstration requires.

### E3 — Fine-tuning method (RQ4)

| Arm | Method | Trainable params |
|---|---|---|
| E3a | LoRA, default rank | ~0.1–1% of ~615M |
| E3b | LoRA, higher rank | larger |
| E3c | Full fine-tuning | ~615M |

E3c is **contingent on memory**: the estimate in
[`../research/model-landscape.md`](../research/model-landscape.md) §5 is ~8.6 GB
for optimizer state and weights **before activations**, which may not fit a
free-tier GPU. If it does not, that is reported as a measured infeasibility, not
omitted.

Trainable-parameter counts are **reported, not assumed** — the PEFT claim is
itself a measurement.

### E4 — mBART-50 adaptation (RQ5)

Staged, with explicit abort points, because feasibility is unresolved:

1. **Measure** mBART-50 tokenizer coverage of Amharic and Afaan Oromoo (part of
   E2, costs nothing). **Abort point:** if coverage is catastrophic, vocabulary
   extension becomes mandatory and the cost is re-estimated before proceeding.
2. Add language tokens and initialize their embeddings. Compare random, mean,
   and related-language initialization.
3. Fine-tune on the same data as B1.
4. Compare against B1.

**Declared in advance:** mBART-50 may well lose badly to NLLB-200, because
NLLB-200 already knows both languages. **That is the informative result** — it
would be evidence that pretraining coverage dominates architecture in this
regime. The experiment is not designed to make mBART-50 win, and reporting a
loss is not a failure.

Tang et al. (2020) extended mBART using monolingual data at pretraining scale.
We likely cannot. If the honest outcome is "not feasible within our budget",
that is recorded with the evidence.

### E5 — Model size (RQ6)

NLLB-200 600M vs 1.3B, **both with LoRA** so only scale differs. Full
fine-tuning of the 1.3B model is excluded on the estimate of ~19.2 GB before
activations, which exceeds a 16 GB free-tier GPU.

Hypothesis: gains will be **modest**, because the bottleneck is corpus size and
quality rather than model capacity. The corpus size is **measured in Round 02,
not assumed here**; the Round 01 figure of ~3,000 trustworthy pairs was an
undercount (see [`../research/dataset-registry.md`](../research/dataset-registry.md)
§4). A null result here is informative either way.

### E6 — Inference optimization

Measured after a model exists: fp16 and int8 quantized inference against fp32,
reporting latency, memory and **quality change**. A speedup that costs quality
is reported with both numbers.

## 4. Data splitting

- **Document-level** where provenance exists. TICO-19's 30 documents make
  sentence-level splitting unsafe: sentences from one document would land in both
  train and test.
- The mined corpus has **no document provenance**, so that subset is split at
  sentence level and the weakness is recorded for it.
- Cross-source deduplication before splitting.
- Decontamination against FLORES-200 dev and devtest, with overlap counts
  recorded.
- Seeded and persisted to disk.

## 5. Threats to validity

| Threat | Mitigation | Residual risk |
|---|---|---|
| Benchmark contamination: mined web data may contain FLORES source text | Deduplicate against dev and devtest; record overlap | Near-duplicates that survive matching |
| FLORES-200 is NLLB's home benchmark | Disclose; report TICO-19 held-out too | Baseline may be flattered |
| English-pivoted evaluation and training data | Disclose | Scores may overstate quality on naturally-authored text |
| Wrong-language targets in mined data | Mandatory LID on both sides; native-speaker spot-check | LID is imperfect, especially Oromo vs Somali |
| Domain mismatch: training is religious/political, benchmarks are news/health | Report per-domain results separately | Aggregate scores remain misleading |
| Gender and toxicity skew (Nigatu et al. 2025) | Audit; see [`ethics-and-licensing.md`](ethics-and-licensing.md) | Cannot remove bias already in pretraining |
| `gaz_Latn` may not match our corpus variety | Flag; native-speaker review | **Unresolved** |
| No native Afaan Oromoo speaker confirmed | Flag as blocker | **Blocks** human evaluation and most of the error analysis |
| Single seed from limited compute | State it; use paired bootstrap | Reduced confidence in small differences |
| Normalization applied to references could inflate scores | References unnormalized by default | — |

## 6. What would falsify the project's premise

Stated so the project can be wrong:

- If B1 does not improve on B0 in either direction with significance, direct
  adaptation did not work with our data, and we report that.
- If filtering leaves too few usable pairs to fine-tune on, the limiting factor
  is data availability, and we report the measured yield.
- If the model emits the wrong language (ME9) at a meaningful rate after
  fine-tuning, direct bidirectional control was not achieved.

None of these is a reason to adjust the protocol after seeing results. The
protocol is fixed here, in advance.
