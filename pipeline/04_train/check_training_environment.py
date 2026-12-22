"""Measure whether this host can train, and record exactly what it is.

Answers the questions a training run's reproducibility depends on, by reading
them off the running system rather than from a requirements file: CUDA
availability, the GPU and its memory, system memory, free disk, the driver, the
PyTorch build, and whether mixed precision is usable. Then it times one real
forward-backward-optimizer step on the pinned checkpoint, because a host that
satisfies every capability check and needs eleven seconds a step is a different
host from one that needs one.

**A dependency trap this project hit, recorded here because it costs hours.**
``uv sync --extra train`` resolves ``torch>=2.15.0`` from PyPI, which on Linux is
the **CUDA** build: it pulls the ``nvidia-*`` wheels, several gigabytes of CUDA
runtime, onto a machine with no GPU. On a slow connection that is hours of
download for code that will never execute. The local environment is therefore
built with the CPU wheel explicitly (``make install-train``) and this script
reports which build is actually loaded, so a silent switch is visible.

Usage::

    uv run python pipeline/04_train/check_training_environment.py
    uv run python pipeline/04_train/check_training_environment.py --skip-step
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "tokenizers",
    "sentencepiece",
    "sacrebleu",
    "tensorboard",
    "datasets",
)

MINIMUM_FREE_DISK_GIB = 8.0
"""A 2.46 GB checkpoint, per-epoch checkpoints and TensorBoard events. Stated as
a threshold so a run fails here rather than halfway through epoch three."""


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi() -> dict[str, object]:
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return {"present": False}
    try:
        output = subprocess.run(
            [
                binary,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"present": True, "error": str(error)}
    return {
        "present": True,
        "exit_code": output.returncode,
        "stdout": output.stdout.strip(),
        "stderr": output.stderr.strip()[:400],
    }


def _memory_gib() -> dict[str, float]:
    values: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, _, rest = line.partition(":")
        if key in {"MemTotal", "MemAvailable", "SwapTotal"}:
            values[key] = round(int(rest.split()[0]) / (1024 * 1024), 2)
    return values


def _torch_report() -> dict[str, object]:
    import torch  # noqa: PLC0415

    cuda = bool(torch.cuda.is_available())
    report: dict[str, object] = {
        "version": str(torch.__version__),
        "build_is_cpu_only": "+cpu" in str(torch.__version__),
        "cuda_available": cuda,
        "cuda_compiled_version": torch.version.cuda,
        "default_threads": torch.get_num_threads(),
        "bf16_cpu_supported": bool(torch.cpu.is_bf16_supported())
        if hasattr(torch.cpu, "is_bf16_supported")
        else None,
    }
    if cuda:
        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": properties.name,
            "total_memory_gib": round(properties.total_memory / (1024**3), 2),
            "capability": f"{properties.major}.{properties.minor}",
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "fp16_supported": True,
            "device_count": torch.cuda.device_count(),
        }
    else:
        report["gpu"] = None
        report["mixed_precision"] = (
            "unavailable: fp16 and bf16 autocast need a CUDA device. Training here runs in "
            "fp32 on CPU, which is why the configuration sets use_cpu and refuses fp16."
        )
    return report


def _step_cost(threads: int) -> dict[str, object]:
    """One real forward, backward and optimizer step on the pinned checkpoint."""
    import torch  # noqa: PLC0415

    from fidelqubee.inference.artifacts import ArtifactError, resolve  # noqa: PLC0415
    from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH  # noqa: PLC0415
    from fidelqubee.training.config import ExperimentConfig  # noqa: PLC0415
    from fidelqubee.training.encoding import encode  # noqa: PLC0415
    from fidelqubee.training.examples import DirectionalExample  # noqa: PLC0415
    from fidelqubee.training.loop import build, collator  # noqa: PLC0415

    try:
        artifacts = resolve()
    except ArtifactError as error:
        return {"measured": False, "blocker": str(error)}
    if not artifacts.weights_present:
        return {"measured": False, "blocker": "checkpoint weights are not present"}

    config = ExperimentConfig(run_id="environment-probe", threads=threads)
    model, tokenizer, _, inventory = build(config, artifacts=artifacts)
    probes = tuple(
        DirectionalExample(
            example_id=f"probe{index}:{direction.name}",
            pair_id=f"probe{index}",
            dataset="probe",
            domain="probe",
            direction=direction,
            source="ይህ የመለኪያ ዓረፍተ ነገር ነው እና ትርጉሙ አይገመገምም።",
            target="Himni kun himaa safartuu ti, hiikkaan isaa hin madaalamu.",
            raw_source="ይህ የመለኪያ ዓረፍተ ነገር ነው እና ትርጉሙ አይገመገምም።",
            raw_target="Himni kun himaa safartuu ti, hiikkaan isaa hin madaalamu.",
        )
        for index in range(4)
        for direction in (AMH_TO_GAZ, GAZ_TO_AMH)
    )
    encoded = encode(probes, tokenizer, max_source_tokens=256, max_target_tokens=256)
    batch = collator(tokenizer, model)([item.features() for item in encoded])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)

    timings: list[float] = []
    for _ in range(3):
        start = time.perf_counter()
        output = model(**batch)
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        timings.append(time.perf_counter() - start)
    return {
        "measured": True,
        "threads": threads,
        "batch_size": len(encoded),
        "padded_sequence_length": int(batch["input_ids"].shape[1]),
        "seconds_per_step": [round(value, 3) for value in timings],
        "median_seconds_per_step": round(sorted(timings)[len(timings) // 2], 3),
        "loss": round(float(output.loss.detach()), 4),
        "trainable_parameters": inventory.trainable_parameters,
        "peak_resident_set_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "note": ("measured under the owner's own workload; an upper bound, not a clean benchmark"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-step", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round06/training-environment.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    disk = shutil.disk_usage(Path.cwd())
    payload: dict[str, object] = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_logical": os.cpu_count(),
            "memory_gib": _memory_gib(),
            "disk_free_gib": round(disk.free / (1024**3), 2),
            "disk_total_gib": round(disk.total / (1024**3), 2),
            "disk_meets_minimum": disk.free / (1024**3) >= MINIMUM_FREE_DISK_GIB,
            "minimum_free_disk_gib": MINIMUM_FREE_DISK_GIB,
        },
        "packages": {name: _version(name) for name in PACKAGES},
        "torch": _torch_report(),
        "nvidia_smi": _nvidia_smi(),
        "dependency_trap": {
            "command": "uv sync --extra train",
            "effect": (
                "resolves torch from PyPI, which on Linux is the CUDA build, and downloads "
                "several gigabytes of nvidia-* runtime wheels onto a machine with no GPU"
            ),
            "local_remedy": "make install-train, which installs the CPU wheel explicitly",
            "remote_note": (
                "on a CUDA host the default resolution is the correct one; this trap is local "
                "only, which is why it is recorded rather than fixed in the extra"
            ),
        },
        "step_cost": {"measured": False, "skipped": True}
        if args.skip_step
        else _step_cost(args.threads),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
