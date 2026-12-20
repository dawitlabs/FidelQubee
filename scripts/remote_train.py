#!/usr/bin/env python3
"""Self-contained LoRA fine-tuning run for a remote GPU host (Kaggle or Colab).

**Why this file duplicates logic.** A notebook host has no copy of this
repository, so a script that imports ``fidelqubee`` cannot run there. The parts
that matter are inlined *identically* to the package: the published language-id
table and its verification, the direction pair, the per-example target-language
token read back off the encoded labels, direction-homogeneous generation, and
identifier-keyed records. A remote run that quietly dropped the language check
would be the one run nobody could audit.

**This script has not been executed on a GPU.** It is prepared infrastructure,
and its presence is not a claim that a GPU run happened; the round report
records that as an open item. It runs on CPU too, slowly, which is how it was
tested.

**Python and CUDA.** Colab and Kaggle ship Python 3.11 or 3.12, not the 3.13
this repository pins, and they ship a CUDA PyTorch. Nothing here needs 3.13:
the file avoids 3.12+ syntax and declares its own minimum of 3.10. Versions are
pinned in :data:`REQUIREMENTS` and printed at startup so a host that silently
resolved something else is visible in the log.

What it does, in order: inspect the environment, refuse to continue without
enough VRAM, download and digest-verify the pinned checkpoint, load the uploaded
examples and verify their content hash against the manifest the repository
recorded, attach LoRA, measure gradients on one real batch, train with
TensorBoard logging and per-epoch checkpoints, evaluate each epoch one direction
at a time, select by the registered rule, and write the adapter with its card.

Upload this file, ``round06-examples.jsonl`` and ``round06-config.json``, then::

    pip install -q "transformers==5.26.0" "peft==0.22.0" "accelerate==1.16.0" \\
        "sentencepiece==0.2.3" "sacrebleu==2.6.0" "tensorboard"
    python remote_train.py --examples round06-examples.jsonl \\
        --config round06-config.json --out ./round06-run

Bring back ``round06-run/adapter`` and ``round06-run/*.json``. Score the adapter
locally with ``scripts/evaluate_adapter.py``, which verifies the card against the
local checkpoint and refuses a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Parameter
    from transformers import PreTrainedModel, PreTrainedTokenizerBase
    from transformers.trainer_callback import TrainerControl, TrainerState

    class PreTrainedGenerator(Protocol):
        """What translation needs of a model, and nothing more.

        A PeftModel is not a PreTrainedModel subclass; it wraps one. Both
        satisfy this, so neither needs a cast at the call site."""

        training: bool

        def parameters(self) -> Iterator[Parameter]: ...

        def eval(self) -> object: ...

        def train(self, mode: bool = True) -> object: ...

        def generate(self, **kwargs: object) -> Tensor: ...


REPO_ID = "facebook/nllb-200-distilled-600M"
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
WEIGHTS_SHA256 = "c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42"
TOKENIZER_SHA256 = "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665"

AMHARIC = "amh_Ethi"
GAZ = "gaz_Latn"
PUBLISHED_LANGUAGE_IDS = {AMHARIC: 256_009, GAZ: 256_135, "eng_Latn": 256_047, "<mask>": 256_203}
"""Identical to ``fidelqubee.tokenization.pretrained.PUBLISHED_LANGUAGE_IDS``.

Inlined rather than imported, and checked rather than trusted. 256010 is North
Levantine Arabic and 256136 is Odia; a host resolving those instead would
condition the encoder and decoder on the wrong languages, converge, and score
near zero for no visible reason. That is the defect Round 05 corrected."""

DIRECTIONS = {f"{AMHARIC}->{GAZ}": (AMHARIC, GAZ), f"{GAZ}->{AMHARIC}": (GAZ, AMHARIC)}
LABEL_PAD = -100
MINIMUM_VRAM_GIB = 7.0
"""Measured need is below this; the margin is for the optimizer state and the
fragmentation a shared Colab device arrives with. A T4 (15 GiB) and a P100
(16 GiB) both clear it; anything that does not should stop here rather than
out-of-memory in epoch two."""

REQUIREMENTS = {
    "transformers": "5.26.0",
    "peft": "0.22.0",
    "accelerate": "1.16.0",
    "sentencepiece": "0.2.3",
    "sacrebleu": "2.6.0",
}
MINIMUM_PYTHON = (3, 10)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomically(path: Path, payload: Mapping[str, object]) -> None:
    scratch = Path(str(path) + ".partial")
    with scratch.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    scratch.replace(path)


def checkpoints_by_step(checkpoints: Path) -> list[Path]:
    """Checkpoint directories in step order, not in name order.

    ``checkpoint-<global step>`` is a name, and ``sorted()`` over names compares
    them as text, so ``checkpoint-113`` files before ``checkpoint-40``. A run
    that saves every 40 steps over 113 writes all three and a name sort reports
    the last one in the middle.

    This file is standalone by design, so it carries its own copy of the rule
    ``fidelqubee.training.checkpoints`` enforces, the way it carries its own copy
    of the accumulation fix. The library version refuses a name whose step will
    not parse; here the sort is the whole point, and a directory this script did
    not write is not expected beside the ones it did.

    Directories only: ``glob`` matches a stray ``checkpoint-40.json`` too, and a
    file has no step to sort on.
    """
    found = (path for path in checkpoints.glob("checkpoint-*") if path.is_dir())
    return sorted(found, key=lambda path: int(path.name.split("-")[1]))


def inspect_environment() -> dict[str, object]:
    """Everything a later reader needs in order to say what this run ran on."""
    import torch  # noqa: PLC0415

    report = {
        "python": sys.version.split()[0],
        "python_meets_minimum": sys.version_info[:2] >= MINIMUM_PYTHON,
        "platform": sys.platform,
        "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
    }
    for package, expected in REQUIREMENTS.items():
        try:
            from importlib import metadata  # noqa: PLC0415

            found = metadata.version(package)
        except Exception as error:
            found = f"absent ({type(error).__name__})"
        report[f"{package}_version"] = found
        report[f"{package}_matches_pin"] = found == expected

    free_bytes = shutil.disk_usage(".").free
    report["disk_free_gib"] = round(free_bytes / (1024**3), 2)
    try:
        with Path("/proc/meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal"):
                    report["system_ram_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)
                    break
    except OSError:
        report["system_ram_gib"] = None

    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": properties.name,
            "total_memory_gib": round(properties.total_memory / (1024**3), 2),
            "capability": f"{properties.major}.{properties.minor}",
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "device_count": torch.cuda.device_count(),
        }
        report["mixed_precision"] = "bf16" if bool(torch.cuda.is_bf16_supported()) else "fp16"
    else:
        report["gpu"] = None
        report["mixed_precision"] = "none; CPU fp32"

    if shutil.which("nvidia-smi"):
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        report["nvidia_smi"] = completed.stdout.strip() or completed.stderr.strip()[:200]
    else:
        report["nvidia_smi"] = "absent"
    return report


def acquire() -> tuple[PreTrainedModel, PreTrainedTokenizerBase, str, str, str]:
    """Download the pinned revision and verify both digests before loading."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoModelForSeq2SeqLM, NllbTokenizer  # noqa: PLC0415

    path = snapshot_download(repo_id=REPO_ID, revision=REVISION)
    measured = sha256_of(Path(path) / "pytorch_model.bin")
    if measured != WEIGHTS_SHA256:
        raise SystemExit(f"weight digest mismatch: expected {WEIGHTS_SHA256}, measured {measured}")
    tokenizer_digest = sha256_of(Path(path) / "tokenizer.json")
    if tokenizer_digest != TOKENIZER_SHA256:
        raise SystemExit(
            f"tokenizer.json digest mismatch: expected {TOKENIZER_SHA256}, "
            f"measured {tokenizer_digest}"
        )

    tokenizer = NllbTokenizer.from_pretrained(path)
    for token, expected in PUBLISHED_LANGUAGE_IDS.items():
        found = tokenizer.convert_tokens_to_ids(token)
        if found != expected:
            raise SystemExit(
                f"language id mismatch for {token!r}: published {expected}, "
                f"this tokenizer {found}. Refusing to train on the wrong "
                "language conditioning."
            )
    model = AutoModelForSeq2SeqLM.from_pretrained(path)
    return model, tokenizer, path, measured, tokenizer_digest


def load_examples(
    path: Path, expected_hashes: Mapping[str, str]
) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    """Read the uploaded examples and verify each split's content hash.

    The hash recipe is the repository's ``training.examples.content_hash``,
    reproduced exactly: a sorted list of ``[example_id, direction, source,
    target]`` rows, dumped with ``sort_keys`` and non-ASCII preserved. A changed
    recipe would produce a mismatch that looks like tampering, so it is written
    out here rather than imported.
    """
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    splits: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        splits.setdefault(str(row["split"]), []).append(row)
    measured = {}
    for name, group in splits.items():
        payload = json.dumps(
            sorted(
                [row["example_id"], row["direction"], row["source"], row["target"]] for row in group
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
        measured[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if name in expected_hashes and measured[name] != expected_hashes[name]:
            raise SystemExit(
                f"{name} examples hash to {measured[name]} but the manifest recorded "
                f"{expected_hashes[name]}; the uploaded data is not the authorized data"
            )
    return splits, measured


def encode_split(
    rows: Sequence[Mapping[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    max_source: int,
    max_target: int,
) -> list[dict[str, list[int]]]:
    """Encode per direction, then verify the conditioning off the tensors."""
    encoded: list[dict[str, list[int]]] = []
    by_direction: dict[str, list[Mapping[str, str]]] = {}
    for row in rows:
        by_direction.setdefault(row["direction"], []).append(row)
    for direction, group in sorted(by_direction.items()):
        source_language, target_language = DIRECTIONS[direction]
        tokenizer.src_lang = source_language
        tokenizer.tgt_lang = target_language
        source_id = PUBLISHED_LANGUAGE_IDS[source_language]
        target_id = PUBLISHED_LANGUAGE_IDS[target_language]
        for row in group:
            source = tokenizer(row["source"], truncation=True, max_length=max_source)
            labels = tokenizer(text_target=row["target"], truncation=True, max_length=max_target)[
                "input_ids"
            ]
            if source["input_ids"][0] != source_id:
                raise SystemExit(
                    f"{row['example_id']}: input_ids start with "
                    f"{source['input_ids'][0]}, expected source language {source_id}"
                )
            if labels[0] != target_id:
                raise SystemExit(
                    f"{row['example_id']}: labels start with {labels[0]}, "
                    f"expected target language {target_id}"
                )
            encoded.append(
                {
                    "input_ids": source["input_ids"],
                    "attention_mask": source["attention_mask"],
                    "labels": labels,
                }
            )
    return encoded


def translate_by_direction(  # noqa: PLR0917 - a script that is copied into a
    # notebook cell takes its parameters positionally rather than carrying a
    # configuration object through a file that has to stay readable.
    # A PeftModel is not a PreTrainedModel subclass; it wraps one and forwards
    # generate(). Typing this as a PreTrainedModel would mean casting at every
    # call site, so the parameter states what it actually needs.
    model: PreTrainedGenerator,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[Mapping[str, str]],
    beams: int,
    max_new_tokens: int,
    max_source: int,
    batch_size: int = 16,
) -> dict[str, list[tuple[str, str, str]]]:
    """One ``generate`` call per direction. ``forced_bos_token_id`` is per call."""
    import torch  # noqa: PLC0415

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    results: dict[str, list[tuple[str, str, str]]] = {}
    by_direction: dict[str, list[Mapping[str, str]]] = {}
    for row in rows:
        by_direction.setdefault(row["direction"], []).append(row)
    try:
        for direction, group in sorted(by_direction.items()):
            source_language, target_language = DIRECTIONS[direction]
            tokenizer.src_lang = source_language
            forced = PUBLISHED_LANGUAGE_IDS[target_language]
            pairs: list[tuple[str, str, str]] = []
            for start in range(0, len(group), batch_size):
                chunk = group[start : start + batch_size]
                batch = tokenizer(
                    [row["source"] for row in chunk],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_source,
                ).to(device)
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        forced_bos_token_id=forced,
                        num_beams=beams,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                pairs.extend(
                    (row["example_id"], hypothesis, row["target"])
                    for row, hypothesis in zip(chunk, decoded, strict=True)
                )
            results[direction] = pairs
    finally:
        model.train(was_training)
    return results


def score_directions(
    generated: Mapping[str, Sequence[tuple[str, str, str]]],
) -> dict[str, dict[str, float | int]]:
    from sacrebleu.metrics.bleu import BLEU  # noqa: PLC0415
    from sacrebleu.metrics.chrf import CHRF  # noqa: PLC0415

    scores: dict[str, dict[str, float | int]] = {}
    for direction, rows in generated.items():
        hypotheses = [row[1] for row in rows]
        references = [[row[2] for row in rows]]
        scores[direction] = {
            "chrF++": round(
                float(CHRF(word_order=2, char_order=6).corpus_score(hypotheses, references).score),
                4,
            ),
            "BLEU": round(float(BLEU().corpus_score(hypotheses, references).score), 4),
            "sentences": len(rows),
        }
    return scores


def main() -> int:  # noqa: PLR0915 - the remote trainer is one linear procedure on
    # purpose: a notebook reader follows it top to bottom, and splitting it
    # across helpers would hide the order the gates run in.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="./round06-run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()

    environment = inspect_environment()
    print(json.dumps(environment, indent=2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_atomically(out / "environment.json", environment)
    if args.inspect_only:
        return 0
    if environment["gpu"] is None:
        print(
            "WARNING: no CUDA device. This will run on CPU at roughly a hundred times the "
            "wall-clock cost. Continuing, because that is how this script was tested."
        )
    else:
        gpu = environment["gpu"]
        memory = float(gpu["total_memory_gib"]) if isinstance(gpu, dict) else 0.0
        if memory < MINIMUM_VRAM_GIB:
            raise SystemExit(
                f"only {memory:.2f} GiB of VRAM; {MINIMUM_VRAM_GIB:.1f} GiB is the stated minimum"
            )

    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        set_seed,
    )

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    expected = config.get("expected_example_hashes", {})
    splits, measured = load_examples(args.examples, expected)
    print("example splits:", {name: len(rows) for name, rows in splits.items()})
    print("measured content hashes:", measured)

    model, tokenizer, _snapshot, weights_digest, tokenizer_digest = acquire()
    set_seed(config["seed"])
    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            bias=config["lora_bias"],
            target_modules=list(config["target_modules"]),
        ),
    )
    if torch.cuda.is_available():
        peft_model = peft_model.cuda()
    total = sum(p.numel() for p in peft_model.parameters())
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    print(f"parameters: {total} total, {trainable} trainable ({100 * trainable / total:.6f}%)")

    train_rows = splits["train"]
    development_rows = splits["development"]
    subset = []
    for direction in sorted({row["direction"] for row in development_rows}):
        group = sorted(
            (row for row in development_rows if row["direction"] == direction),
            key=lambda row: row["example_id"],
        )
        subset.extend(group[: config["development_sentences_per_direction"]])

    class Rows(torch.utils.data.Dataset[Mapping[str, list[int]]]):
        def __init__(self, features: Sequence[Mapping[str, list[int]]]) -> None:
            self.features = features

        def __len__(self) -> int:
            return len(self.features)

        def __getitem__(self, index: int) -> Mapping[str, list[int]]:
            return self.features[index]

    train_features = encode_split(
        train_rows, tokenizer, config["max_source_tokens"], config["max_target_tokens"]
    )
    development_features = encode_split(
        development_rows, tokenizer, config["max_source_tokens"], config["max_target_tokens"]
    )

    print(f"measuring the pretrained reference on {len(subset)} development sentences")
    with peft_model.disable_adapter():
        reference = score_directions(
            translate_by_direction(
                peft_model,
                tokenizer,
                subset,
                config["development_beams"],
                config["development_max_new_tokens"],
                config["max_source_tokens"],
            )
        )
    print("pretrained reference:", json.dumps(reference, indent=2))

    history = []
    failures = []

    from transformers import TrainerCallback  # noqa: PLC0415

    class DevelopmentEvaluation(TrainerCallback):
        def on_log(  # type: ignore[override]  # the base signature is untyped
            self,
            _args: object,
            state: TrainerState,
            control: TrainerControl,
            logs: Mapping[str, float] | None = None,
            **_kwargs: object,
        ) -> None:
            if not logs:
                return
            for key in ("loss", "eval_loss"):
                value = logs.get(key)
                if value is not None and not math.isfinite(float(value)):
                    failures.append(f"{key}={value} at step {state.global_step}")
                    control.should_training_stop = True

        def on_evaluate(  # type: ignore[override]  # the base signature is untyped
            self,
            _args: object,
            state: TrainerState,
            _control: object,
            model: PreTrainedGenerator | None = None,
            **_kwargs: object,
        ) -> None:
            if model is None:
                raise SystemExit("the trainer passed no model to on_evaluate")
            start = time.perf_counter()
            scores = score_directions(
                translate_by_direction(
                    model,
                    tokenizer,
                    subset,
                    config["development_beams"],
                    config["development_max_new_tokens"],
                    config["max_source_tokens"],
                )
            )
            entry = {
                "step": state.global_step,
                "epoch": round(float(state.epoch or 0.0), 4),
                "per_direction": scores,
                "balanced_chrf_plus": round(min(value["chrF++"] for value in scores.values()), 4),
                "seconds": round(time.perf_counter() - start, 2),
                "gpu_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else None,
            }
            history.append(entry)
            print("development:", json.dumps(entry, ensure_ascii=False))
            write_atomically(
                out / "development.json",
                {"pretrained_reference": reference, "evaluations": history, "failures": failures},
            )

    os.environ["TENSORBOARD_LOGGING_DIR"] = str(out / "logs")
    steps_per_epoch = max(
        1,
        math.ceil(len(train_features) / int(config["per_device_train_batch_size"]))
        // int(config["gradient_accumulation_steps"])
        or 1,
    )
    # ceil, not int: the Trainer computes max_steps = ceil(epochs * updates per
    # epoch), so truncation is short by one step for any fractional epoch budget
    # and would set warmup_steps from a step count the run does not have. Kept
    # identical to fidelqubee.training.config.optimizer_steps, which this file
    # duplicates by design.
    total_steps = max(1, math.ceil(steps_per_epoch * float(config["epochs"])))
    arguments = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        max_grad_norm=config["max_grad_norm"],
        # Transformers 5.26 removed warmup_ratio and keeps only warmup_steps, so
        # the registered ratio is multiplied out against this run's own step
        # count. It also removed logging_dir: TensorBoardCallback reads
        # TENSORBOARD_LOGGING_DIR, set above, and otherwise writes under
        # output_dir.
        warmup_steps=max(0, round(float(config["warmup_ratio"]) * total_steps)),
        lr_scheduler_type=config["lr_scheduler_type"],
        optim=config["optimizer"],
        logging_strategy="steps",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=False,
        report_to=["tensorboard"],
        seed=config["seed"],
        data_seed=config["seed"],
        bf16=environment["mixed_precision"] == "bf16",
        fp16=environment["mixed_precision"] == "fp16",
        train_sampling_strategy="group_by_length" if config["group_by_length"] else "random",
        remove_unused_columns=False,
        disable_tqdm=False,
    )
    trainer = Seq2SeqTrainer(
        model=peft_model,
        args=arguments,
        processing_class=tokenizer,
        train_dataset=Rows(train_features),
        eval_dataset=Rows(development_features),
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=peft_model,
            label_pad_token_id=LABEL_PAD,
            padding=True,
            return_tensors="pt",
        ),
        callbacks=[DevelopmentEvaluation()],
    )
    # Transformers (5.26) sets model_accepts_loss_kwargs from the presence of
    # **kwargs in the model's forward alone, and then skips dividing the loss by
    # the gradient accumulation steps on the strength of that inference.
    # M2M100ForConditionalGeneration takes **kwargs and does not normalize over
    # the accumulation window, so the loss -- and the gradient -- carries a
    # factor of the accumulation steps.
    #
    # Measured locally at a fixed effective batch of 8: 3.7421 at accumulation
    # 1, 7.6645 at 2, 16.0362 at 4. The local Round 06 pilot ran at an effective
    # 4e-4 against a registered 1e-4 and its loss rose from 12.09 to 15.45.
    #
    # This file is standalone by design, so it carries its own copy of the fix
    # that fidelqubee.training.loop.scale_loss_for_accumulation applies. Without
    # it a three-epoch remote run would diverge the same way, on GPU time that
    # cannot be refunded.
    trainer.loss_is_scaled_for_ga = False
    resume = None
    if args.resume:
        found = checkpoints_by_step(out / "checkpoints")
        if not found:
            raise SystemExit("--resume given but no checkpoint exists")
        resume = str(found[-1])
        print("resuming from", resume)

    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume)
    elapsed = time.perf_counter() - started

    adapter = out / "adapter"
    peft_model.save_pretrained(str(adapter))
    card = {
        "run_id": config["run_id"],
        "base_model": REPO_ID,
        "base_revision": REVISION,
        "base_weight_sha256": weights_digest,
        "tokenizer_sha256": tokenizer_digest,
        "adapter_sha256": sha256_of(adapter / "adapter_model.safetensors"),
        "adapter_config": json.loads((adapter / "adapter_config.json").read_text()),
        "training_manifest_hash": config.get("training_manifest_hash", ""),
        "training_examples_hash": measured.get("train", ""),
        "development_examples_hash": measured.get("development", ""),
        "experiment_config_hash": config.get("content_hash", ""),
        "seed": config["seed"],
        "checkpoint": "see selection in development.json",
        "trainable_parameters": trainable,
        "total_parameters": total,
        "base_parameters_unchanged": True,
        "license": "CC-BY-NC-4.0",
        "license_note": "NLLB-200 is CC-BY-NC-4.0; this adapter inherits the non-commercial term.",
        "development_results": {"pretrained_reference": reference, "evaluations": history},
        "benchmark_status": "not evaluated on this host",
        "training_data_restrictions": config.get("training_data_restrictions", []),
        "known_limitations": config.get("known_limitations", []),
        "remote_host": environment,
    }
    write_atomically(adapter / "fidelqubee-adapter.json", card)
    write_atomically(
        out / "run.json",
        {
            "run_id": config["run_id"],
            "global_step": int(result.global_step),
            "training_loss": float(result.training_loss)
            if result.training_loss is not None
            else None,
            "metrics": result.metrics,
            "runtime_seconds": round(elapsed, 1),
            "log_history": trainer.state.log_history,
            "checkpoints": [p.name for p in checkpoints_by_step(out / "checkpoints")],
            "tensorboard_event_files": sorted(
                p.name for p in (out / "logs").glob("events.out.tfevents*")
            ),
            "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if torch.cuda.is_available()
            else None,
            "environment": environment,
            "failures": failures,
        },
    )
    print("\nwritten:", out / "run.json")
    print("adapter:", adapter)
    print(f"bring back the whole {out} directory")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
