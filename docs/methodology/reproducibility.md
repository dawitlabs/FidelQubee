# Reproducibility

## 1. Environment

| Layer | Mechanism |
|---|---|
| Python | `pyproject.toml` pins 3.13: `requires-python = ">=3.13,<3.14"` makes a wrong interpreter fail at resolution |
| Dependencies | `uv.lock`, committed. CI runs `uv sync --frozen` and `uv lock --check` |
| Interpreter install | `uv python install 3.13` in CI; locally `uv sync` fetches a matching interpreter |
| Measured environment | `src/tools/environment_report.py` |

Verified in Round 01: `uv sync --extra eval --group dev` resolved **160
packages** on CPython 3.13.18, and `uv lock --check` passes.

## 2. The Unicode database is part of the environment

Easy to miss and directly relevant, because our normalization is character-level.

**Measured:** the pinned Python 3.13.18 ships Unicode **15.1.0**; the system
Python 3.14.8 ships **16.0.0**.

Mitigations:

1. `src/tools/environment_report.py` reports `unicodedata.unidata_version`, so it
   appears in every environment record.
2. Tests assert against the **running** database rather than hardcoded
   expectations. `test_every_homophone_mapping_is_between_assigned_ethiopic_characters`
   asks the live `unicodedata` whether each mapped character is an assigned
   Ethiopic syllable. The suite therefore stays correct across Unicode versions
   instead of pinning an expectation that silently rots.
3. The homophone table is derived from explicit code points and row arithmetic,
   not from character literals that could be normalized differently by an editor.

## 3. Seeds

`FIDELQUBEE_SEED`, default 42. Seeded: data splitting, shuffling, LoRA
initialization, training, and any sampling in evaluation. The seed is recorded
per run and reported with every result.

Full bitwise determinism on GPU is **not** claimed. cuDNN autotuning and
non-deterministic kernels make it expensive, and claiming it without testing it
would be a false claim. What is guaranteed is identical data, identical
configuration and a recorded seed.

## 4. Data reproducibility

- `data/raw/` is written once and never edited. Every derived artefact is
  re-derivable from it.
- Each source carries a manifest: URL, retrieval date, licence, row count,
  checksum.
- Splits are seeded and **persisted to disk**, so experiments differ only in the
  variable under test.
- Filtering reports per-stage rejection counts, so the pipeline's effect is
  itself reproducible evidence.
- Corpora are **not** committed. Reproduction uses the registry in
  [`../research/dataset-registry.md`](../research/dataset-registry.md), which
  records the exact API or URL and the count it returned.

**Honest limitation.** Two sources are not reproducible by us:
`facebook/flores` is **gated** and requires an `HF_TOKEN` with accepted terms,
and the OPUS-NLLB mirror has **no declared licence**, so we cannot rebundle it.
Anyone reproducing this work must obtain both themselves. Recording the exact
identifiers and counts is the most we can do.

## 5. Verification commands

```bash
make check      # ruff check, ruff format --check, mypy, pytest
make env-report # measured environment
uv lock --check # lockfile matches pyproject.toml
```

Round 01 results, with exit codes, are in
[`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md).

## 6. Gates are tested by making them fail

A check never observed failing is not known to work. Round 01 verified each gate
in both polarities:

| Gate | Negative control | Result |
|---|---|---|
| Qubee doubling invariant | Added a collapsing rule to `OromoNormalizer` | **24 tests red**, including the runtime `ValueError` guard |
| Fidel row alignment | Changed one homophone row's target base by +1 | **3 tests red**, caught by the order-preservation test |
| Tracked-binaries gate | Scratch repo tracking `model.safetensors` | Fired |
| Agent-files gate | Scratch repo tracking `CLAUDE.md`, `.claude/settings.json` | Fired |
| Secrets gate | Scratch repo tracking `.env` | Fired, and **a false positive on `.env.example` was found and fixed** |

The secrets gate is the reason this section exists. Its first version matched
`.env.example`, which is intentionally tracked, so it would have failed CI on
every run. Running the negative control found it; reading the regex had not.

Mutations were reverted from **file copies**, never with `git checkout`, so no
uncommitted work could be destroyed.

## 7. What is not yet reproducible

Stated plainly, because Round 01 trained nothing:

- **No training run exists**, so no training reproducibility is demonstrated.
- **No translation quality has been measured**, so no score can be reproduced.
- GPU memory figures in the documentation are **estimates with arithmetic
  shown**, not measurements. They must be replaced with
  `torch.cuda.max_memory_allocated()` readings in Round 03.
- Remote GPU environments (Colab, Kaggle) have **not** been tested, so their
  package resolution against our lockfile is unverified.
