# ADR-001: Python toolchain

- **Status:** Accepted
- **Date:** 2026-12-07
- **Round:** 01

## Context

The project needs one Python version compatible with PyTorch, Transformers,
Datasets, Tokenizers, SentencePiece, Accelerate, PEFT, SacreBLEU, pandas, NumPy,
BeautifulSoup, Scrapy, TensorBoard, Gradio, Ruff, mypy and pytest. Gradio is an
assignment requirement, so it is not negotiable.

The system interpreter is **Python 3.14.8**. The brief requires choosing a
version "based on compatibility rather than simply choosing the newest release."

Measured via the PyPI JSON API in Round 01:

| Package | Latest | requires_python | Declares 3.13 | Declares 3.14 |
|---|---|---|---|---|
| torch | 2.15.0 | >=3.11 | ✅ | ✅ cp314 wheels |
| transformers | 5.26.0 | >=3.11.0 | ✅ | ✅ |
| **gradio** | **6.33.0** | >=3.10 | ✅ | ❌ **stops at 3.13** |
| numpy | 2.5.5 | **>=3.12** | ✅ | ✅ |
| peft | 0.22.0 | >=3.11.0 | ✅ | ✅ |

An initial assumption that 3.14 would be too new **for PyTorch** was wrong:
torch 2.15.0 ships cp314 wheels. The real constraint is Gradio.

## Decision

**Python 3.13**, pinned in `.python-version`, with
`requires-python = ">=3.13,<3.14"`. **uv** manages the interpreter, resolution
and the committed `uv.lock`.

Dependencies are split so that foundation work and CI never install PyTorch:

| Group | Contents |
|---|---|
| core | **nothing** — `fidelqubee.normalization` is stdlib-only |
| `data` | pandas, datasets, beautifulsoup4, lxml, scrapy |
| `train` | torch, transformers, tokenizers, sentencepiece, accelerate, peft, tensorboard |
| `eval` | sacrebleu |
| `app` | gradio |
| `dev` group | ruff, mypy, pytest, pytest-cov |

## Rationale

1. **Gradio sets the ceiling.** It is the only required package not declaring
   3.14 support, and it is an assignment requirement. 3.13 satisfies everything.
2. **The upper bound fails fast.** `<3.14` makes a wrong interpreter fail at
   resolution time rather than at Gradio import in Round 04.
3. **Classifiers are advisory, `requires_python` is binding** — but for a
   graded project, installing a package outside its declared support is a risk
   with no upside.
4. **No download needed.** CPython 3.13.18 was already present via uv.
5. **Stdlib-only core** means the most reusable and auditable component needs no
   2.5 GB install, and CI stays fast and GPU-free.

## Alternatives considered

| Option | Why rejected |
|---|---|
| Python 3.14 (system) | Gradio does not declare support. Would likely work, but risks a late failure in a required deliverable |
| Python 3.12 | Unnecessarily old; NumPy already requires ≥3.12, leaving no headroom |
| Python 3.11 | Older still, no benefit |
| conda | Not installed; uv already present and faster |
| pip + requirements.txt | No lockfile by default; weaker reproducibility |
| One flat dependency set | Would install PyTorch in CI, making it slow and GPU-adjacent for no benefit |

## Consequences

**Positive:** every required package is within its declared support; CI installs
no PyTorch; `uv.lock` plus `uv lock --check` makes resolution reproducible;
normalization is usable without the ML stack.

**Negative:** we are one minor version behind the system interpreter, so two
interpreters coexist on the machine. Extras must be remembered —
`uv sync` alone does not install training dependencies.

**Verified:** `uv sync --extra eval --group dev` resolved **160 packages** on
CPython 3.13.18; `uv lock --check`, `ruff`, `mypy --strict` and `pytest` all
exit 0.

**Revisit when:** Gradio declares 3.14 support, or a required package drops 3.13.

## Note on a discovered trap

The pinned 3.13.18 ships Unicode **15.1.0** while system 3.14.8 ships **16.0.0**.
Since normalization is character-level, the Unicode database version is part of
the environment. It is reported by `src/tools/environment_report.py`, and tests
assert against the running database rather than hardcoded expectations. See
[`../methodology/reproducibility.md`](../methodology/reproducibility.md) §2.
