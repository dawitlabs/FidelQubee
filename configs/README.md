# Configs

Settings and decisions the scripts read, kept as data so they are reviewed like code.

| File | What it holds | Read by |
|---|---|---|
| [rights-decisions.json](rights-decisions.json) | Per dataset, what its licence permits and the open questions about it | [expand_wikimedia.py](../pipeline/01_collect/expand_wikimedia.py) and the training scripts in [04_train](../pipeline/04_train) |
| [discovery-targets.json](discovery-targets.json) | Sites probed for Afaan Oromoo text, with each site's URL markers | [discover_oromo_sources.py](../pipeline/01_collect/discover_oromo_sources.py) |
| [round02-reported-claims.json](round02-reported-claims.json) | The corpus counts Round 02 reported, kept to re-verify them | [verify_round02.py](../scripts/research/verify_round02.py) |
| [round06/](round06) | The registered LoRA training experiments | [04_train](../pipeline/04_train) |

The three Round 06 experiments share the base model revision and LoRA rank 8, and differ
in length:

| Config | Epochs | Status |
|---|---|---|
| [nllb-lora-r8.json](round06/nllb-lora-r8.json) | 3 | Registered, never run: no GPU was available |
| [nllb-lora-r8-pilot.json](round06/nllb-lora-r8-pilot.json) | 1 | Earlier pilot setting |
| [nllb-lora-r8-pilot-b.json](round06/nllb-lora-r8-pilot-b.json) | 0.35 | The pilot actually run: 40 optimizer steps |

Each file carries a `content_hash` that run records quote, so a run can be matched to the
exact settings it used. See [`docs/rounds/ROUND_06_REPORT.md`](../docs/rounds/ROUND_06_REPORT.md#configurations-and-parameters)
for the registered and actual settings side by side.
