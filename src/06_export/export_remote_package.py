"""Export the files a remote GPU host needs, after checking the data may go there.

Transferring corpus text to Kaggle or Colab is a redistribution question, not a
training question, so the gate here is ``dataset_redistribution`` and not
``model_training``. Resolved against the registry at export time:

- ``tico19`` is CC0-1.0 and resolves ``dataset_redistribution: permitted``.
- ``opus_wikimedia`` is CC-BY-SA-4.0 and resolves ``conditional``: attribution
  and share-alike attach to any redistribution.

Uploading to a **private** notebook session is processing by a service the owner
controls, and the conditional permission covers it. Publishing the same file as a
public Kaggle dataset would be redistribution to the world, and would require
carrying the attribution and the share-alike licence with it. This script writes
that distinction into the package's own README rather than leaving it for someone
to remember, and refuses to export a dataset whose redistribution right is
unknown or refused.

Usage::

    uv run python src/06_export/export_remote_package.py \\
        --config data/configs/round06/nllb-lora-r8.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.governance import transfer
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.inference.artifacts import LICENSE, REPO_ID, REVISION
from fidelqubee.training.config import ExperimentConfig

BLOCKED = 1
"""Exit code for every refusal here. One code, because every refusal has the
same consequence: nothing was written and nothing may be uploaded."""

CORPUS_FILES = (
    Path("data/processed/corpus.jsonl"),
    Path("data/processed/wikimedia-accepted.jsonl"),
)

README = """# Round 06 remote training package

Generated {generated_at}. Everything here is derived from
`artifacts/round06/training-dataset.json` and `{config_path}`.

## Files

| file | what it is |
|---|---|
| `fidelqubee_remote_train.py` | the training run, self-contained, no repository needed |
| `round06-examples.jsonl` | {examples} authorized directional examples, train and development |
| `round06-config.json` | the registered experiment configuration plus the expected content hashes |

## Licensing: what may go where

{licensing}

**Upload these files to a private notebook session only.** Do not publish
`round06-examples.jsonl` as a public Kaggle dataset, a public notebook output, a
repository or public storage: that is redistribution, and the Wikimedia portion
carries CC-BY-SA-4.0 attribution and share-alike obligations that a bare JSONL
upload would not discharge.

The base checkpoint is `{repo}` at `{revision}`, licensed {license}. Anything
derived from it, this adapter included, inherits the non-commercial term. Do not
publish the adapter without the owner's approval and a licence review.

## Kaggle

1. Notebook → Settings → Accelerator → **GPU T4 x2** or **P100**. One device is
   used; the script does not shard.
2. Settings → Internet → **On**. The checkpoint is downloaded from the Hub.
3. Upload the three files above as a private dataset, or drag them into
   `/kaggle/working`.
4. In a cell:

```
!pip install -q "transformers==5.26.0" "peft==0.22.0" "accelerate==1.16.0" \\
    "sentencepiece==0.2.3" "sacrebleu==2.6.0" "tensorboard"
!python fidelqubee_remote_train.py --inspect-only --examples round06-examples.jsonl \\
    --config round06-config.json --out /kaggle/working/round06-run
```

Read the printed environment report. It must show `cuda_available: true` and a
GPU with at least 7 GiB. Then:

```
!python fidelqubee_remote_train.py --examples round06-examples.jsonl \\
    --config round06-config.json --out /kaggle/working/round06-run
```

5. Download `/kaggle/working/round06-run` whole. It holds `adapter/`,
   `run.json`, `development.json`, `environment.json`, `logs/` (the TensorBoard
   event files) and `checkpoints/`.

## Colab

1. Runtime → Change runtime type → **T4 GPU**.
2. Upload the three files with the file browser, or mount Drive.
3. Run the same two cells. Use `--out /content/round06-run`.
4. `!zip -r round06-run.zip /content/round06-run` and download it. A Colab
   runtime is reclaimed without warning, so download before anything else.

## If the run is interrupted

```
!python fidelqubee_remote_train.py --examples round06-examples.jsonl \\
    --config round06-config.json --out <same --out> --resume
```

It restarts from the newest checkpoint with the optimizer and scheduler state,
and refuses if no checkpoint exists.

## Back on this machine

```
uv run python scripts/evaluate_adapter.py --adapter <unzipped>/adapter --split devtest --limit 40
```

That verifies the adapter's card against the local checkpoint's revision and
weight digest and refuses a mismatch, then scores it on the registered
comparison subset with the registered generation settings.
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("data/configs/round06/nllb-lora-r8.json")
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("artifacts/round06/training-dataset.json")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/round06/remote-package"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = ExperimentConfig.read(args.config)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))

    wanted = {
        pair_id: name
        for name in ("train", "development")
        for pair_id in dataset["splits"][name]["pair_ids"]
    }
    records = {
        record.pair_id: record
        for path in CORPUS_FILES
        for record in read_jsonl(path)
        if record.pair_id in wanted
    }
    missing = sorted(set(wanted) - set(records))
    if missing:
        print(f"BLOCKED: {len(missing)} manifest pair id(s) have no corpus record")
        return BLOCKED

    # The gate itself is fidelqubee.governance.transfer, not a branch written
    # out here. Round 06 reported this check as held while no test had ever
    # entered the refusing branch, because a script cannot be imported without
    # the training stack; tests/test_r06_chala.py now makes it fire.
    datasets_present = sorted({record.dataset for record in records.values()})
    answers = transfer.verdicts(datasets_present, REGISTRY)
    if blocked := transfer.refused(answers):
        print("BLOCKED: these datasets may not be transferred to a remote service:")
        for answer in blocked:
            print(f"  {answer.reason}")
        return BLOCKED
    licensing_rows = [
        f"| `{answer.dataset_id}` | {' / '.join(answer.licence_labels)} | "
        f"{answer.redistribution.value} | {answer.attribution_required.value} |"
        for answer in answers
    ]

    # Imported here rather than at module scope because both reach
    # fidelqubee.inference.session, which imports torch: a refused export must
    # not need the training stack to say no, and the refusal path above is what
    # a test can then drive on a clean environment. The deferred-import rule is
    # broken deliberately and only below the gate.
    from fidelqubee.inference.session import PREPARATIONS  # noqa: PLC0415
    from fidelqubee.training.examples import (  # noqa: PLC0415
        build_examples,
        content_hash,
        dataset_counts,
    )

    preparation = next(p for p in PREPARATIONS if p.name == config.preparation)
    examples = build_examples(
        [records[pair_id] for pair_id in sorted(records)], preparation=preparation
    )
    by_split: dict[str, list[dict[str, str]]] = {"train": [], "development": []}
    for example in examples:
        by_split[wanted[example.pair_id]].append(
            {
                "example_id": example.example_id,
                "pair_id": example.pair_id,
                "split": wanted[example.pair_id],
                "direction": example.direction_name,
                "dataset": example.dataset,
                "domain": example.domain,
                "source": example.source,
                "target": example.target,
            }
        )
    hashes = {
        name: content_hash(tuple(e for e in examples if wanted[e.pair_id] == name))
        for name in by_split
    }
    for name in by_split:
        recorded = dataset["splits"][name]["content_hash"]
        if hashes[name] != recorded:
            print(
                f"BLOCKED: exported {name} hashes to {hashes[name]} but the manifest "
                f"recorded {recorded}"
            )
            return BLOCKED

    args.out.mkdir(parents=True, exist_ok=True)
    examples_path = args.out / "round06-examples.jsonl"
    examples_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for name in ("train", "development")
            for row in by_split[name]
        ),
        encoding="utf-8",
    )

    remote_config = config.describe()
    remote_config["content_hash"] = config.content_hash()
    remote_config["expected_example_hashes"] = hashes
    remote_config["training_manifest_hash"] = dataset["manifest_content_hash"]
    remote_config["training_data_restrictions"] = [
        "TICO-19 (CC0-1.0) and OPUS wikimedia (CC-BY-SA-4.0) training splits only",
        f"base weights {REPO_ID}@{REVISION} are {LICENSE}; the adapter inherits it",
        "11,251 corpus records remain permission-unresolved and are absent from this file",
    ]
    remote_config["known_limitations"] = [
        f"{len(dataset['splits']['train']['pair_ids'])} authorized training pairs",
        "one training seed",
        "no native-speaker validation of any output",
    ]
    (args.out / "round06-config.json").write_text(
        json.dumps(remote_config, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Not "remote_train.py": mypy_path includes the repository root, so a second
    # module with the same name as src/06_export/remote_train.py makes mypy
    # refuse to check anything at all, and `make check` goes red the moment anyone
    # exports.
    (args.out / "fidelqubee_remote_train.py").write_text(
        Path("src/06_export/remote_train.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (args.out / "README.md").write_text(
        README.format(
            generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            config_path=args.config,
            examples=len(examples),
            licensing="\n".join(
                [
                    "| dataset | licence | dataset_redistribution | attribution_required |",
                    "|---|---|---|---|",
                    *licensing_rows,
                ]
            ),
            repo=REPO_ID,
            revision=REVISION,
            license=LICENSE,
        ),
        encoding="utf-8",
    )

    print(f"exported to {args.out}")
    print(f"  examples: {len(examples)} ({dataset_counts(examples)})")
    for name in ("train", "development"):
        print(f"  {name}: {len(by_split[name])} rows, hash {hashes[name][:16]}")
    print(f"  datasets cleared for transfer: {datasets_present}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
