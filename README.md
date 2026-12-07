# FidelQubee

Direct bidirectional neural machine translation between **Amharic** (`amh_Ethi`) and
**Afaan Oromoo** (`gaz_Latn`).

English is never used as an intermediate pivot at translation time. The system
adapts multilingual pretrained translation models to the Amharic–Afaan Oromoo
pair directly, in both directions.

> **Status: Round 01 (foundations).** Infrastructure, research and methodology
> only. No model has been trained and no translation quality has been measured.
> Every number in this repository is either measured and labelled as such, or
> marked as an estimate. See
> [`docs/rounds/ROUND_01_REPORT.md`](docs/rounds/ROUND_01_REPORT.md).

## What works today

| Component | Status |
|---|---|
| `fidelqubee.normalization` | Implemented and tested: Amharic Fidel homophone folding, Afaan Oromoo Qubee normalization, per-rule audit trail |
| `fidelqubee.collection` | Planned (Round 02) |
| `fidelqubee.tokenization` | Planned (Round 02) |
| `fidelqubee.models` | Planned (Round 02) |
| `fidelqubee.training` | Planned (Round 03) |
| `fidelqubee.evaluation` | Planned (Round 03) |
| `fidelqubee.inference` | Planned (Round 04) |

Directories that exist but hold no implementation yet are empty on purpose. They
are not stubs pretending to work.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync --extra eval --group dev   # core + metrics + dev tooling, no PyTorch
make check                         # lint, format check, type check, tests
```

Normalization, with the audit trail that makes it reviewable:

```python
from fidelqubee.normalization import AmharicNormalizer, OromoNormalizer

amharic = AmharicNormalizer()
result = amharic.normalize("ሠላም ዓለም")
print(result.raw)              # ሠላም ዓለም
print(result.text)             # ሰላም ኣለም
print(result.edits_by_rule())  # {'nfc': 0, ..., 'fold_homophones': 2, ...}

oromo = OromoNormalizer()
print(oromo("Qu’aana"))   # Qu'aana   (hudhaa variants unified)
print(oromo("laafaa"))         # laafaa    (vowel length never collapsed)
```

The Afaan Oromoo normalizer refuses to change letter doubling, because vowel
length and gemination are phonemic in Qubee: `lafa` and `laafaa` are different
words. See [`docs/research/linguistic-analysis.md`](docs/research/linguistic-analysis.md).

## Heavier dependency groups

```bash
uv sync --extra train    # PyTorch, Transformers, PEFT, SentencePiece, TensorBoard
uv sync --extra data     # pandas, datasets, scraping stack
uv sync --extra app      # Gradio
```

`--extra train` pulls PyTorch and is deliberately excluded from CI, which stays
CPU-only and downloads no models.

## Documentation

| Area | Path |
|---|---|
| Literature review | [`docs/research/literature-review.md`](docs/research/literature-review.md) |
| Amharic & Afaan Oromoo linguistics | [`docs/research/linguistic-analysis.md`](docs/research/linguistic-analysis.md) |
| Candidate models | [`docs/research/model-landscape.md`](docs/research/model-landscape.md) |
| Dataset registry | [`docs/research/dataset-registry.md`](docs/research/dataset-registry.md) |
| System architecture | [`docs/architecture/system-architecture.md`](docs/architecture/system-architecture.md) |
| Technical specification | [`docs/architecture/technical-specification.md`](docs/architecture/technical-specification.md) |
| Data pipeline | [`docs/architecture/data-pipeline.md`](docs/architecture/data-pipeline.md) |
| Experimental design | [`docs/methodology/experimental-design.md`](docs/methodology/experimental-design.md) |
| Evaluation protocol | [`docs/methodology/evaluation-protocol.md`](docs/methodology/evaluation-protocol.md) |
| Reproducibility | [`docs/methodology/reproducibility.md`](docs/methodology/reproducibility.md) |
| Ethics & licensing | [`docs/methodology/ethics-and-licensing.md`](docs/methodology/ethics-and-licensing.md) |
| Decision records | [`docs/decisions/`](docs/decisions/) |

## Data and licensing

No corpora, model checkpoints or tokenizer binaries are committed. `data/` holds
a registry describing where each candidate dataset comes from and under what
licence, and nothing else.

Two licensing facts shape the project and are recorded in
[`docs/methodology/ethics-and-licensing.md`](docs/methodology/ethics-and-licensing.md):

- The NLLB-200 checkpoints are **CC-BY-NC-4.0** (non-commercial). Acceptable for
  academic research; it constrains any later release.
- This repository's own licence is **not yet chosen**, pending the owner's
  decision. Treat the code as all-rights-reserved until then.
