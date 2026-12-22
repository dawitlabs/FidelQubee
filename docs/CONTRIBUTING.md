# Contributing to FidelQubee

## Environment

```bash
uv sync --extra eval --group dev
```

Python 3.13 is pinned by `requires-python` in `pyproject.toml`. The choice is explained in
[`docs/decisions/ADR-001-python-toolchain.md`](decisions/ADR-001-python-toolchain.md);
it is a compatibility decision, not a preference for the newest release.

## Before every commit

```bash
make check
```

This runs `ruff check`, `ruff format --check`, `mypy` and `pytest`. CI runs the
same targets, CPU-only, with no model downloads.

## Research integrity rules

These are not style preferences. They are the standards the project is graded by.

1. **Never invent a citation, a dataset size, a score or a paper's findings.**
   Every number in `docs/` must come with the command, URL or API response that
   produced it. `docs/rounds/ROUND_01_EVIDENCE.md` is the model to follow.
2. **Separate measured from estimated.** Measured values say what measured them.
   Estimates say they are estimates and show the arithmetic.
3. **Separate verified linguistic facts from hypotheses.** Anything needing a
   native speaker's judgement is labelled as awaiting validation. Glosses of
   Afaan Oromoo and Amharic words fall into this category unless sourced.
4. **Preserve raw text.** Normalization is a reproducible transformation over a
   preserved original, never an edit to the source corpus.
5. **Protect the evaluation sets.** Any new corpus is deduplicated against
   FLORES-200 and the held-out test set before it may be used for training.
   See [`docs/methodology/evaluation-protocol.md`](methodology/evaluation-protocol.md).

## Repository hygiene

- No checkpoints, tokenizer binaries or tokens are committed. Corpora are not
  either, except the openly licensed archives in `data/raw/README.md`. Check
  `git diff --cached --name-only` before every commit.
- AI coding-agent instruction files and directories (`CLAUDE.md`, `AGENTS.md`,
  `.claude/`, `.cursor/`, and the rest listed in `.gitignore`) may exist locally
  but are never tracked. Neither are agent transcripts or session logs.
- A new environment variable gets a row and a placeholder in
  [`environment-variables.md`](environment-variables.md) in the same commit.

## Commit format

`type(scope): description` — `feat`, `fix`, `chore`, `refactor`, `test`, `docs`,
`perf`, `ci`. Lowercase, imperative, no trailing period.

## Tests

Tests must verify behaviour that could actually break. A test that cannot fail
for a real reason should not exist. Negative controls matter: see
`test_the_doubling_guard_rejects_a_collapsing_transformation`, which proves the
Qubee doubling guard fires rather than assuming it does.

Tests needing network, large models or a GPU are marked `@pytest.mark.integration`
and are deselected in CI.
