# Environment variables

None of these is required to translate. The project's own code reads none of them
directly: the Hugging Face libraries read `HF_*`, and Weights & Biases reads `WANDB_*`.
To set them, copy the block below into a file named `.env` at the repository root, or
export them in your shell. `.env` is git-ignored: never commit a real token.

| Variable | What it is for |
|---|---|
| `HF_TOKEN` | Hugging Face token, needed only for gated datasets such as `facebook/flores` |
| `HF_HOME` | Where downloaded models and datasets are cached; keep it outside the repository |
| `WANDB_DISABLED` | Leave `true`: training logs to TensorBoard only |
| `WANDB_API_KEY`, `WANDB_PROJECT` | Weights & Biases, which training does not use today |
| `FIDELQUBEE_SEED` | Reserved. Runs take their seed from the experiment config in [`data/configs/round06/`](../data/configs/round06) |

```bash
HF_TOKEN=
HF_HOME=~/.cache/huggingface
WANDB_DISABLED=true
WANDB_API_KEY=
WANDB_PROJECT=fidelqubee
FIDELQUBEE_SEED=42
```
