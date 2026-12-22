# Technical specification

## 1. Toolchain

| Component | Version | Why |
|---|---|---|
| Python | **3.13** (`requires-python` in `pyproject.toml`) | Compatibility ceiling set by Gradio; see [`../decisions/ADR-001-python-toolchain.md`](../decisions/ADR-001-python-toolchain.md) |
| uv | 0.13.9 (measured) | Resolver, lockfile and Python installation |
| Lockfile | `uv.lock`, committed | Reproducible resolution; CI runs `--frozen` and `uv lock --check` |
| Build backend | hatchling | `src/` layout |

`requires-python = ">=3.13,<3.14"`. The upper bound is deliberate: it makes an
incompatible interpreter fail at resolution time rather than at Gradio import
time in Round 04.

## 2. Verified dependency versions

Latest versions read from the PyPI JSON API in Round 01, with declared Python
support. The `py3_classifiers` column is what each package *claims*; `requires_python`
is what it *enforces*.

| Package | Latest | requires_python | Declares 3.13 | Declares 3.14 |
|---|---|---|---|---|
| torch | 2.15.0 | >=3.11 | ✅ | ✅ (cp314 wheels) |
| transformers | **5.26.0** | >=3.11.0 | ✅ | ✅ |
| tokenizers | 0.23.3 | >=3.10 | ✅ | ✅ |
| datasets | 5.2.0 | >=3.10.0 | ✅ | ✅ |
| sentencepiece | 0.2.3 | >=3.10 | ✅ | ✅ |
| accelerate | 1.16.0 | >=3.11.0 | — | — |
| peft | 0.22.0 | >=3.11.0 | ✅ | ✅ |
| sacrebleu | 2.6.0 | >=3.9 | — | — |
| **gradio** | **6.33.0** | >=3.10 | ✅ | ❌ **stops at 3.13** |
| pandas | 3.1.2 | >=3.11 | ✅ | ✅ |
| numpy | 2.5.5 | **>=3.12** | ✅ | ✅ |
| beautifulsoup4 | 4.15.0 | >=3.7.0 | — | — |
| scrapy | 2.20.0 | >=3.11 | ✅ | ✅ |
| tensorboard | 2.22.0 | >=3.9 | — | — |
| ruff | 0.17.6 | >=3.7 | ✅ | ✅ |
| mypy | 2.4.1 | >=3.10 | ✅ | ✅ |
| pytest | 9.2.0 | >=3.10 | ✅ | ✅ |

**The decisive row is Gradio.** It is an assignment requirement and the only
package that does not declare 3.14. Python 3.13 satisfies every package in the
table, so it is the compatibility choice even though 3.14.8 is the system
interpreter and PyTorch supports it.

Resolution was verified by actually installing: `uv sync --extra eval --group
dev` resolved **160 packages** on CPython 3.13.18 with no conflicts, and
`uv lock --check` passes.

## 3. Transformers v5 — breaking changes found

`transformers` 5.x is a major version. Each API the assignment requires was
checked against tag `v5.26.0` rather than assumed present.

### Present

| API | Location at v5.26.0 |
|---|---|
| `Seq2SeqTrainer` | `src/transformers/trainer_seq2seq.py` — `class Seq2SeqTrainer(Trainer)` with `evaluate`, `predict`, `prediction_step` |
| `NllbTokenizer` | `models/nllb/tokenization_nllb.py` |
| `MBart50Tokenizer` | `models/mbart50/tokenization_mbart50.py` |
| NLLB / mBART / M2M-100 / mT5 models | `models/{nllb,mbart,m2m_100,mt5}/` |

### Removed — the slow/fast tokenizer split is gone

Verified by HTTP status at tag `v5.26.0`:

| Path | Status |
|---|---|
| `models/nllb/tokenization_nllb.py` | 200 |
| `models/nllb/tokenization_nllb_fast.py` | **404** |
| `models/mbart/tokenization_mbart.py` | 200 |
| `models/mbart/tokenization_mbart_fast.py` | **404** |

The remaining classes derive from a new backend:

```python
class NllbTokenizer(TokenizersBackend)
class MBart50Tokenizer(TokenizersBackend)
```

**Consequences for our code:**

- Do **not** import `NllbTokenizerFast` or `MBart50TokenizerFast`.
- `use_fast=` is no longer meaningful; tokenizers are Rust-backed by default.
- Any tutorial written against `transformers` 4.x will fail here. This is the
  most likely source of wasted time in Round 02.

## 4. Model configuration

```python
MODEL_ID = "facebook/nllb-200-distilled-600M"
SRC_AMHARIC = "amh_Ethi"
SRC_OROMO = "gaz_Latn"
```

Verified facts that the implementation depends on:

- `model_type` is **`m2m_100`**, architecture class
  `M2M100ForConditionalGeneration`. NLLB is *not* a distinct architecture in
  `transformers`.
- `vocab_size` 256,206; `d_model` 1024; 12 encoder and 12 decoder layers;
  16 heads; FFN 4096.
- `max_position_embeddings` **1024** — a hard input limit, so sequence-length
  configuration must respect it.
- The released distilled checkpoints are **dense**, not the Mixture-of-Experts
  described in the NLLB paper.
- Licence **CC-BY-NC-4.0**.

Target language is selected by `forced_bos_token_id`, which the tokenizer sets
from `tgt_lang`. This is the entire no-English-pivot mechanism.

## 5. Normalization specification — implemented

### `AmharicNormalizer`

Rules, applied in order:

| Rule | Behaviour |
|---|---|
| `nfc` | Unicode NFC composition |
| `strip_zero_width` | Removes U+200B–U+200F, U+FEFF |
| `normalize_punctuation` | Curly quotes and dashes to ASCII |
| `wordspace_to_space` | ፡ U+1361 → space (**converted, never deleted**) |
| `fold_homophones` | ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ across all orders |
| `collapse_repeated_full_stop` | Runs of ። collapse to one |
| `collapse_whitespace` | Horizontal whitespace collapsed, string trimmed |

Flags: `fold_homophones=True`, `fold_velar_h=False`, `wordspace_to_space=True`.

`fold_velar_h` folds the ኸ (KXA) series onto ሀ and is **off by default** because
ኸ is arguably a distinct phoneme.

### `OromoNormalizer`

| Rule | Behaviour |
|---|---|
| `nfc` | Unicode NFC composition |
| `strip_zero_width` | Removes U+200B–U+200F, U+FEFF |
| `normalize_hudhaa` | 7 apostrophe variants → ASCII U+0027 |
| `normalize_punctuation` | Curly quotes and dashes to ASCII |
| `collapse_whitespace` | Horizontal whitespace collapsed, string trimmed |

Flags: `lowercase=False`, `verify_doubling=True`.

**There is no de-duplication rule, and there must never be one.**
`assert_preserves_letter_doubling` runs after every call and raises `ValueError`
if any letter-doubling run length changed.

### Contract

```python
@dataclass(frozen=True, slots=True)
class NormalizationResult:
    raw: str                              # the original, always preserved
    text: str                             # the normalized output
    applied: tuple[RuleApplication, ...]  # per-rule edit counts, in order
```

`edits_by_rule()` returns counts for **every** rule, including those that made
no change, so a run's audit trail has a fixed shape. This is what the Gradio
"raw versus normalized" demonstration will read.

## 6. Code standards

- `mypy` **strict**, plus `warn_unreachable` and `disallow_any_explicit`. `Any`
  is not available; use `unknown`-style narrowing from `object`.
- `ruff` with E, F, W, I, UP, B, SIM, RUF, N, PL, PTH, RET, C4, ARG.
- `RUF001`/`RUF002`/`RUF003` (ambiguous Unicode) are **disabled with a recorded
  reason**: this project necessarily writes Ethiopic and apostrophe variants in
  source and test data. `PLE2502`/`PLE2515` stay **enabled**, so genuinely
  invisible characters remain banned — zero-width characters are written as
  `chr(0x200B)`, never as literals. A Round 01 lint failure caught literal
  zero-width bytes in the source and this is the fix.
- `filterwarnings = ["error"]` in pytest: a warning fails the suite.

## 7. Reproducibility

- `uv.lock` committed; CI uses `--frozen` and `uv lock --check`.
- Seed from `FIDELQUBEE_SEED`, default 42.
- **The Unicode database version is part of the environment**, because
  normalization is character-level. The pinned 3.13.18 ships Unicode **15.1.0**;
  system 3.14.8 ships 16.0.0. `src/tools/environment_report.py` reports it.
  Tests assert against the *running* database, so they stay correct across
  versions instead of pinning an expectation that silently rots.
