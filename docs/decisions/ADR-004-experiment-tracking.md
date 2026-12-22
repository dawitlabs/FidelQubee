# ADR-004: Experiment tracking

- **Status:** Accepted
- **Date:** 2026-12-07
- **Round:** 01

## Context

The assignment requires "TensorBoard or Weights & Biases training logs", and the
final demonstration must show **actual training curves**. Training runs on
free-tier remote GPUs (Colab, Kaggle), where sessions are ephemeral and can be
interrupted.

Constraints:

- Curves must survive the session that produced them, or the demonstration
  requirement cannot be met.
- W&B requires an account and an API key — a secret, in a **public** repository.
- The repository must stay free of large artefacts.

## Decision

**TensorBoard is the default and the system of record. W&B is optional,
opt-in, and disabled by default.**

- `transformers` integrates TensorBoard via `report_to=["tensorboard"]`; the
  `train` extra includes `tensorboard` 2.22.0.
- [`docs/environment-variables.md`](../environment-variables.md) ships `WANDB_DISABLED=true` and an empty `WANDB_API_KEY`.
- CI sets `WANDB_DISABLED=true`.
- Event files are **not committed**: `.gitignore` excludes `runs/`, `wandb/`,
  `tensorboard/` and `experiments/*/logs/`.
- Each run writes a small, **committed** `experiments/<run-id>/config.json`
  recording model, adaptation method, trainable-parameter count, data splits,
  seed, normalization configuration and environment report. Curves stay out;
  the metadata that makes them interpretable goes in.
- Because remote sessions are ephemeral, **event files are copied to durable
  storage as part of the run**, not left in the session. A curve that dies with
  the runtime cannot be demonstrated.

## Rationale

1. **No secret needed.** TensorBoard writes local files, so nothing must be
   configured in a public repository, and there is no key to leak.
2. **It works offline.** Colab and Kaggle sessions can lose network; file-based
   logging does not care.
3. **Fewer moving parts.** `report_to=["tensorboard"]` is one setting.
4. **W&B's advantages do not apply yet.** Team collaboration and sweep
   orchestration are its strengths; we are running a handful of controlled
   experiments.
5. **Config in git, curves outside it** keeps the repository small while keeping
   every run reproducible and interpretable — the config is what lets someone
   regenerate the curve.

## Alternatives considered

| Option | Why rejected |
|---|---|
| W&B as default | Requires an API key in a public repository; needs network; adds an account dependency for a graded project |
| Both always on | Two systems to keep consistent, for no benefit at this scale |
| Commit TensorBoard event files | Binary artefacts in a public repo; excluded by policy and by the CI gate |
| Only final metrics in a CSV | The assignment requires actual training **curves**; a table cannot show divergence or early stopping |
| MLflow | Another service to run; TensorBoard is already a dependency via the train extra |

## Consequences

**Positive:** no secrets; works offline; one setting; small repository; every run
has committed, auditable metadata.

**Negative:** no hosted dashboard, so curves must be exported manually for the
demonstration. Event files live outside git, so **losing them loses the
curves** — mitigated by copying to durable storage during the run, which is a
step that must actually be performed, not assumed. No automatic cross-run
comparison UI; `experiments/*/config.json` plus exported scalars fill that gap.

**Revisit when:** multiple people run experiments concurrently, or sweeps are
needed.
