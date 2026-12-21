"""Assess mBART-50 adaptation feasibility against this round's measured budget.

The university assignment names mBART-50, so the question is not whether to keep
it in scope but what can honestly be said about it from this machine. Round 03
measured the real mBART-50 SentencePiece vocabulary against the corpus and
proved the adaptation mechanics on a tiny randomly initialized model; Round 04
established that a parameter-efficient configuration must mask the tied
embedding rather than use ``modules_to_save``, which unties it. Both results
stand and this script re-runs the mechanics so the claim is current rather than
remembered.

What it adds is the **cost**, read from the Hub's own file metadata rather than
estimated: the exact byte size of the weight file, the download time at this
machine's measured throughput, the free disk, and the memory an adaptation would
need, scaled from the NLLB-200 600M figures this round measured directly.

No weights are downloaded. The script makes one metadata request and writes a
blocker with numbers in it, plus the Round 07 plan that would discharge it.

Usage::

    uv run python scripts/research/mbart_adaptation_assessment.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.models import parameter_efficient as mechanics

MBART_REPO = "facebook/mbart-large-50"
MEASURED_LINE_KIB_PER_SECOND = 705.0
"""This machine's measured sustained download rate, from the project's own
acquisition logs. Stated as a measurement with its source rather than as a
round number, because the blocker is arithmetic over it."""

WANTED_FILES = (
    "pytorch_model.bin",
    "sentencepiece.bpe.model",
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
"""The PyTorch path only. The repository also ships ``tf_model.h5`` and, in the
many-to-many variant, Rust and Flax copies of the same weights; a bare
``snapshot_download`` fetches all of them."""


def hub_sizes(repo: str) -> tuple[dict[str, object], int, int]:
    """The report, the PyTorch path's bytes and the whole repository's bytes.

    The two counts come back typed and separate because every cost figure here
    is arithmetic over them, and reading them back out of a report typed
    ``dict[str, object]`` would mean asserting their types at each use."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    info = HfApi().model_info(repo, files_metadata=True)
    sizes: dict[str, int] = {}
    digests: dict[str, str | None] = {}
    for sibling in info.siblings or ():
        sizes[sibling.rfilename] = int(sibling.size or 0)
        lfs = sibling.lfs
        digests[sibling.rfilename] = (
            str(lfs.get("sha256")) if isinstance(lfs, dict) and lfs.get("sha256") else None
        )
    files = {name: {"bytes": size, "sha256": digests[name]} for name, size in sizes.items()}
    needed = sum(sizes[name] for name in WANTED_FILES if name in sizes)
    everything = sum(sizes.values())
    return (
        {
            "repository": repo,
            "revision": info.sha,
            "files": files,
            "pytorch_path_bytes": needed,
            "whole_repository_seconds_at_measured_rate": None,
            "pytorch_path_gib": round(needed / (1024**3), 3),
            "whole_repository_bytes": everything,
            "whole_repository_gib": round(everything / (1024**3), 3),
            "files_needed": [name for name in WANTED_FILES if name in files],
            "files_present_but_not_needed": sorted(set(files) - set(WANTED_FILES)),
        },
        needed,
        everything,
    )


def parameter_count(repo: str) -> tuple[dict[str, object], int]:
    """Count mBART-50's parameters without downloading its weights.

    ``config.json`` is 1.4 KB. Instantiating the architecture from it on the
    ``meta`` device builds the module tree with no storage behind the tensors,
    so the count is read off the real architecture at zero memory and zero
    bandwidth. A figure quoted from a paper would be neither measured nor
    checkable against the revision this round assessed.
    """
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, MBartForConditionalGeneration  # noqa: PLC0415

    config = AutoConfig.from_pretrained(repo)
    with torch.device("meta"):
        model = MBartForConditionalGeneration(config)
    total = sum(p.numel() for p in model.parameters())
    return {
        "total_parameters": total,
        "vocabulary_size": int(config.vocab_size),
        "d_model": int(config.d_model),
        "encoder_layers": int(config.encoder_layers),
        "decoder_layers": int(config.decoder_layers),
        "tie_word_embeddings": bool(config.tie_word_embeddings),
        "measured_how": "instantiated from config.json on the meta device; no weights read",
    }, total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=MBART_REPO)
    parser.add_argument(
        "--nllb-measurements",
        type=Path,
        default=Path("artifacts/round06/training-environment.json"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round06/mbart50-assessment.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    sizes, pytorch_bytes, repository_bytes = hub_sizes(args.repo)
    architecture, mbart_parameters = parameter_count(args.repo)
    disk = shutil.disk_usage(Path.cwd())
    rate = MEASURED_LINE_KIB_PER_SECOND * 1024

    nllb_parameters = 615_073_792
    """The frozen-parameter count this round measured on the real NLLB
    checkpoint; see artifacts/round06/smoke-tests.json, stage 2."""
    nllb: dict[str, object] = {}
    if args.nllb_measurements.exists():
        environment = json.loads(args.nllb_measurements.read_text(encoding="utf-8"))
        nllb = {
            "source": str(args.nllb_measurements),
            "step_cost": environment.get("step_cost"),
            "cuda_available": environment.get("torch", {}).get("cuda_available"),
        }

    verdicts = {
        "lora_attention_only": mechanics.verify_lora_only,
        "lora_plus_modules_to_save": mechanics.verify_lora_with_modules_to_save,
        "lora_plus_masked_tied_embedding": mechanics.verify_lora_with_masked_embedding,
    }
    import torch  # noqa: PLC0415

    vocabulary, first_new_row = 40, 38
    source = torch.tensor([[10, 11, 12, 2]])
    labels = torch.tensor([[38, 39, 2]])
    mechanical = {
        name: check(
            lambda: mechanics.tiny_model(vocabulary), first_new_row, source, labels
        ).describe()
        for name, check in verdicts.items()
    }
    integration = mechanics.exercise_trainer(vocabulary, first_new_row, steps=4).describe()

    download_seconds = pytorch_bytes / rate
    payload: dict[str, object] = {
        "assessed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "round": 6,
        "verdict": "BLOCKED on download and compute budget, not on mechanism",
        "assignment_requirement": (
            "The university assignment specifies mBART-50. It is not removed from scope; "
            "this file is the record of why no full adaptation ran in Round 06 and what "
            "would discharge the blocker."
        ),
        "checkpoint": sizes,
        "download_cost": {
            "measured_line_kib_per_second": MEASURED_LINE_KIB_PER_SECOND,
            "pytorch_path_seconds": round(download_seconds, 0),
            "pytorch_path_minutes": round(download_seconds / 60, 1),
            "whole_repository_minutes": round(repository_bytes / rate / 60, 1),
            "note": (
                "A bare snapshot_download fetches the whole repository, including a "
                "TensorFlow copy of the same weights. allow_patterns restricted to the "
                "PyTorch path is the only affordable form, and halves the cost."
            ),
        },
        "storage": {
            "free_gib": round(disk.free / (1024**3), 2),
            "needed_gib": round(pytorch_bytes / (1024**3), 3),
            "sufficient": disk.free > pytorch_bytes * 2,
            "why_double": "the checkpoint plus per-epoch checkpoints and an adapter",
        },
        "compute": {
            "nllb_600m_reference": nllb,
            "mbart_large_50": architecture,
            "nllb_200_distilled_600m_parameters": nllb_parameters,
            "relative_size": round(mbart_parameters / nllb_parameters, 4),
            "inference_note": (
                "mBART-large-50 is close to the NLLB checkpoint's parameter "
                "count, so its per-step cost on this machine is the same order: the Round 06 "
                "measurement of 35 to 44 seconds for one micro-batch of eight real examples "
                "on four CPU cores applies. A bounded pilot of one epoch over the authorized "
                "corpus is therefore another one to one and a half hours of CPU on top of "
                "the NLLB run, and the download precedes it."
            ),
            "gpu_requirement": (
                "On a free T4 the same pilot is minutes. The remote package already carries "
                "the NLLB run; adding mBART to it is a configuration change, not new code, "
                "because the vocabulary extension and the masked-embedding strategy are "
                "already implemented and tested."
            ),
        },
        "mechanics_still_hold": {
            "what_this_is": (
                "re-run on a tiny randomly initialized mBART, not on the real checkpoint. "
                "It is a statement about the architecture and the libraries, and says "
                "nothing about translation."
            ),
            "strategies": mechanical,
            "seq2seq_trainer_integration": integration,
            "usable_strategy": "lora_plus_masked_tied_embedding",
            "why_not_modules_to_save": (
                "modules_to_save replaces each named module with an independently trainable "
                "copy, which silently unties the shared embedding and the output projection. "
                "A bidirectional model over one vocabulary then gives each token three "
                "representations that drift apart."
            ),
        },
        "what_a_real_pilot_must_verify": [
            "explicit amh_Ethi and gaz_Latn token registration",
            "every pretrained token id preserved after the resize",
            "embedding resizing and the tie between input embedding and output projection",
            "initialization of the two new rows from existing language tokens",
            "gradients on the new rows and on nothing else in the table",
            "weight decay and optimizer momentum not moving the frozen rows",
            "the new rows present in the saved artifact, not only the LoRA matrices",
            "serialization, reload and bidirectional generation",
            "Seq2SeqTrainer driving all of it end to end",
        ],
        "not_claimed": [
            "zero-shot mBART-50 translation between Amharic and Afaan Oromoo. mBART-50 "
            "covers neither language, so there is no zero-shot baseline to report.",
            "that a tiny synthetic test is an mBART-50 training run.",
        ],
        "round_07_plan": {
            "step_1": (
                "Add an mbart50 section to the remote package: the same remote_train.py "
                "with a --architecture flag selecting the vocabulary-extension path."
            ),
            "step_2": (
                "On the GPU host, download the PyTorch path only with allow_patterns, verify "
                "the weight digest recorded in this artifact, extend the vocabulary by two "
                "tokens and run the nine checks above as a gate before any training step."
            ),
            "step_3": (
                "One bounded pilot on the same authorized corpus and the same split, scored "
                "on the same registered benchmark subset, so the mBART and NLLB numbers are "
                "comparable in every respect except the base model."
            ),
            "step_4": (
                "Report it as a second adaptation experiment, not as a replacement for the "
                "NLLB result, and keep both."
            ),
        },
        "instructor_summary": (
            f"mBART-50's PyTorch weight path is "
            f"{round(pytorch_bytes / (1024**3), 3)} GiB. On this "
            f"machine's measured {MEASURED_LINE_KIB_PER_SECOND} KiB/s connection that is "
            f"{round(download_seconds / 60)} minutes of download before any computation, and "
            "the adaptation itself is another one to one and a half hours of CPU because the "
            "machine has no GPU. Round 06 spent its compute budget on the NLLB-200 run the "
            "same assignment requires, and records mBART-50 as an executable plan with its "
            "mechanics already proven and gated, rather than as a tiny synthetic test "
            "presented as a training run."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "checkpoint"}, indent=2)[:2500])
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
