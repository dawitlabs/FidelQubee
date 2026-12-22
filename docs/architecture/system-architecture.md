# System architecture

## 1. Implementation status

The repository's directory layout describes the whole system. Only part of it is
built. This table is the authoritative statement of what exists, and the test
`test_planned_subpackages_expose_no_api_yet` enforces that planned packages
expose no API, so a stub cannot quietly start looking implemented.

| Package | Status | Round |
|---|---|---|
| `fidelqubee.normalization` | **Implemented and tested** | 01 |
| `fidelqubee.collection` | Planned | 02 |
| `fidelqubee.tokenization` | Planned | 02 |
| `fidelqubee.models` | Planned | 02 |
| `fidelqubee.training` | Planned | 03 |
| `fidelqubee.evaluation` | Planned | 03 |
| `fidelqubee.inference` | Planned | 04 |
| `app/` | Planned | 04 |

Planned packages contain an `__init__.py` with a docstring and nothing else.
They are not stubs returning fake values.

## 2. Target pipeline

```mermaid
flowchart TD
    subgraph C["Collection — Round 02"]
        A1[OPUS am-om: 6 corpora] --> A4[Raw store<br/>data/raw, immutable]
        A2[TICO-19<br/>3,071 human pairs] --> A4
        A3[FLORES-200<br/>evaluation only] --> A4
    end

    subgraph F["Filtering — Round 02"]
        A4 --> B1[Language ID<br/>both sides]
        B1 --> B2[Length + ratio filters]
        B2 --> B3[Cross-source dedup]
        B3 --> B4[Benchmark decontamination<br/>vs FLORES-200 devtest]
    end

    subgraph N["Normalization — Round 01, built"]
        B4 --> C1[AmharicNormalizer<br/>Fidel homophone folding]
        B4 --> C2[OromoNormalizer<br/>doubling preserved]
        C1 --> C3[Audit trail<br/>per-rule edit counts]
        C2 --> C3
    end

    subgraph T["Tokenization — Round 02"]
        C3 --> D1[NllbTokenizer<br/>SentencePiece, 256,206]
        D1 --> D2[Fertility + coverage<br/>analysis per language]
    end

    subgraph TR["Training — Round 03"]
        D2 --> E1[Document-level split<br/>train / val / test]
        E1 --> E2[NLLB-200 600M + LoRA<br/>Seq2SeqTrainer]
        E2 --> E3[TensorBoard logs]
    end

    subgraph EV["Evaluation — Round 03"]
        E3 --> G1[Unadapted baseline]
        E3 --> G2[Fine-tuned model]
        G1 --> G3[BLEU + chrF++<br/>with sacreBLEU signatures]
        G2 --> G3
        G3 --> G4[Morphological error analysis]
        G3 --> G5[Human evaluation]
    end

    subgraph I["Deployment — Round 04"]
        G2 --> H1[Bidirectional inference]
        H1 --> H2[Gradio: raw vs normalized,<br/>subwords, curves, translation]
    end
```

## 3. Translation path — no English pivot

The project's defining constraint. Verified mechanically in Round 01 against
`transformers` v5.26.0 source rather than assumed.

```mermaid
sequenceDiagram
    participant U as Caller
    participant T as NllbTokenizer
    participant M as M2M100ForConditionalGeneration
    U->>T: text, src_lang="amh_Ethi", tgt_lang="gaz_Latn"
    Note over T: raises ValueError if either is missing
    T->>T: prepend source language token
    T->>T: forced_bos_token_id = id("gaz_Latn")
    T->>M: input_ids + forced_bos_token_id
    M->>M: encoder → decoder, decoder forced to start in gaz_Latn
    M->>U: Afaan Oromoo tokens
    Note over U,M: English appears nowhere in this path
```

Reversing the direction swaps the two arguments. Nothing else changes, which is
what makes bidirectional support a configuration rather than a second system.

**Evidence** from `src/transformers/models/nllb/tokenization_nllb.py` at
`v5.26.0`:

```python
if src_lang is None or tgt_lang is None:
    raise ValueError("Translation requires a `src_lang` and a `tgt_lang` for this model")
...
inputs["forced_bos_token_id"] = tgt_lang_id
```

Both `amh_Ethi` and `gaz_Latn` are in that file's `FAIRSEQ_LANGUAGE_CODES`
(202 entries), so both can be a source and both can be a target.

## 4. Design principles

**Raw data is immutable.** `data/raw/` is written once and never edited.
Normalization produces new derived data and carries a per-rule audit trail, so
any transformation can be inspected, counted and reversed by re-deriving from
raw. This is why `NormalizationResult` holds `raw` alongside `text`.

**Linguistic invariants are executable, not documented.** The rule "never
collapse repeated letters in Qubee" is enforced by
`assert_preserves_letter_doubling` at runtime and by a negative-control test,
because a comment cannot prevent the bug. Round 01 mutation-tested it: adding a
collapsing rule turns 24 tests red.

**Evaluation data is structurally separated from training data.** Benchmark
decontamination is a pipeline stage before normalization, not a review step.

**The baseline comes before the improvement.** No fine-tuning result is
meaningful without the unadapted model measured on the same test set with the
same metric configuration. The baseline is a deliverable, not a formality.

**Estimates and measurements are never mixed.** `src/tools/environment_report.py`
reports only what it reads from the running system. GPU memory estimates live in
documentation, labelled, with the arithmetic shown.

## 5. Dependency layering

```mermaid
flowchart LR
    core["core<br/>stdlib only<br/>normalization"]
    data["data extra<br/>pandas, datasets,<br/>bs4, lxml, scrapy"]
    train["train extra<br/>torch, transformers,<br/>peft, sentencepiece"]
    evalx["eval extra<br/>sacrebleu"]
    app["app extra<br/>gradio"]
    dev["dev group<br/>ruff, mypy, pytest"]

    core --> data
    core --> train
    core --> evalx
    train --> app
    core --> dev
```

`fidelqubee.normalization` depends on **nothing outside the standard library**.
That is deliberate: the component most likely to be reused, audited or
reimplemented by a linguist should not require a 2.5 GB PyTorch install. It also
keeps CI fast and GPU-free.

CI installs `--extra eval --group dev` only. PyTorch is never installed in CI.

## 6. Interfaces for planned packages

Specified so Round 02 implements against a design rather than improvising.
Written as intent, not as existing API.

**`collection`** — fetch a named source into `data/raw/`, write a manifest
recording source URL, retrieval date, licence, row count and checksum. Never
overwrite an existing raw file.

**`collection.filtering`** — language identification on both sides, length and
length-ratio filters, cross-source deduplication, and decontamination against
FLORES-200 devtest. Reports counts rejected per stage, because the yield of
filtering is a result we need.

**`tokenization`** — wrap `NllbTokenizer` and report fertility (subwords per
word) and unknown-character coverage per language, which is how the mBART-50
vocabulary question gets answered without training.

**`models`** — load a checkpoint and attach a LoRA configuration; expose
trainable-parameter counts so the PEFT claim is measured, not assumed.

**`training`** — `Seq2SeqTrainer` configuration, seeded, with TensorBoard
logging and checkpoint recovery.

**`evaluation`** — BLEU and chrF++ via sacreBLEU with **`word_order=2`**, always
emitting metric signatures.

**`inference`** — bidirectional translation with explicit `src_lang`/`tgt_lang`.

## 7. Round 01 scope boundary

Deliberately **not** built, per the brief: no dataset downloads, no GPU
training, no frontend. `app/` is an empty directory. Nothing in this repository
loads a model or measures translation quality, and no file claims a BLEU or
chrF++ score.
