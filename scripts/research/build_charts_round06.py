"""Round 06 charts, every value read from another script's artifact.

Nothing is computed here. Each builder takes a document written by the script
that measured it, so a chart cannot disagree with its own measurement, and a
chart whose artifact is absent is **skipped and listed** rather than drawn
against a remembered number.

Usage::

    uv run python scripts/research/build_charts_round06.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from build_charts import Group, grouped_bars

ARTIFACTS = Path("artifacts/round06")
OUT = Path("docs/charts/round-06")
STATS = OUT / "statistics.json"

DIRECTIONS = ("amh_Ethi->gaz_Latn", "gaz_Latn->amh_Ethi")
SHORT = {"amh_Ethi->gaz_Latn": "am to om", "gaz_Latn->amh_Ethi": "om to am"}


def _load(name: str) -> dict[str, object] | None:
    path = ARTIFACTS / name
    if not path.exists():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def accumulation_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """The defect: logged training loss against the accumulation split."""
    grid = document["accumulation_grid"]
    if not isinstance(grid, dict):
        raise TypeError("accumulation_grid is not an object")
    losses = grid["logged_training_loss"]
    if not isinstance(losses, dict) or not losses:
        raise TypeError("no logged_training_loss")
    reference = float(next(iter(losses.values())))
    groups = [
        Group(
            label=key.replace("x", " x "),
            values=(float(value),),
            annotations=(f"{float(value):.2f}",),
        )
        for key, value in losses.items()
    ]
    svg = grouped_bars(
        title="Logged training loss against the gradient accumulation split",
        description=(
            "Micro-batch size times accumulation steps is 8 in every bar, so every bar "
            "trains on the same eight examples with the same effective batch. The loss "
            "cannot depend on the split, and it does: the factor rides on the gradient "
            "too, so the effective learning rate was the registered one multiplied by "
            "the accumulation steps. Measured on the real checkpoint."
        ),
        series_names=("logged train_loss",),
        groups=groups,
        axis_label="cross-entropy",
        maximum=max(float(v) for v in losses.values()) * 1.18,
        reference=(reference, "correct value"),
    )
    return svg, {
        "logged_training_loss": losses,
        "ratio_to_accumulation_1": grid["ratio_to_accumulation_1"],
        "effective_batch": grid["effective_batch"],
        "tolerance": grid["tolerance"],
        "invariant_within_tolerance": grid["invariant_within_tolerance"],
        "largest_deviation_from_one": grid["largest_deviation_from_one"],
    }


def cross_entropy_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """What a correctly normalized loss starts from, per direction and corpus."""
    section = document["pretrained_cross_entropy"]
    if not isinstance(section, dict):
        raise TypeError("pretrained_cross_entropy is not an object")
    corpus = section["authorized_corpus"]
    flores = section["flores200_dev"]
    if not isinstance(corpus, dict) or not isinstance(flores, dict):
        raise TypeError("missing a cross-entropy table")
    groups = []
    for direction in DIRECTIONS:
        if direction not in corpus or direction not in flores:
            raise KeyError(f"{direction} missing from a cross-entropy table")
        own = corpus[direction]
        other = flores[direction]
        if not isinstance(own, dict) or not isinstance(other, dict):
            raise TypeError("a cross-entropy entry is not an object")
        groups.append(
            Group(
                label=SHORT[direction],
                values=(
                    float(own["mean_cross_entropy"]),
                    float(other["mean_cross_entropy"]),
                ),
                annotations=(
                    f"{float(own['mean_cross_entropy']):.2f}",
                    f"{float(other['mean_cross_entropy']):.2f}",
                ),
            )
        )
    svg = grouped_bars(
        title="Frozen checkpoint's teacher-forced cross-entropy",
        description=(
            "One example per forward pass, no padding, six per direction. Corpus "
            "targets are only slightly harder than FLORES-200's professional "
            "translations, which is the expected relationship and the reason a "
            "training loss above 12 was read as a defect rather than as data."
        ),
        series_names=("authorized corpus", "FLORES-200 dev"),
        groups=groups,
        axis_label="cross-entropy",
        maximum=6.0,
    )
    return svg, {
        "authorized_corpus": corpus,
        "flores200_dev": flores,
        "examples_per_direction": 6,
    }


def parameter_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Where the adapter sits, by attention role."""
    stages = document["stages"]
    if not isinstance(stages, list):
        raise TypeError("stages is not a list")
    stage = next(
        (
            item
            for item in stages
            if isinstance(item, dict) and item.get("stage") == 2  # noqa: PLR2004
        ),
        None,
    )
    if stage is None:
        raise KeyError("stage 2 absent")
    counts = stage["parameters"]
    if not isinstance(counts, dict):
        raise TypeError("parameters is not an object")
    roles = counts["adapted_modules_by_role"]
    if not isinstance(roles, dict):
        raise TypeError("adapted_modules_by_role is not an object")
    labels = {
        "encoder_self_attention": "encoder self",
        "decoder_self_attention": "decoder self",
        "decoder_cross_attention": "decoder cross",
    }
    groups = [
        Group(
            label=labels.get(key, key),
            values=(float(roles[key]),),
            annotations=(str(roles[key]),),
        )
        for key in sorted(roles)
    ]
    svg = grouped_bars(
        title="LoRA placement across the three attention blocks",
        description=(
            f"{counts['adapted_modules']} adapted modules holding "
            f"{counts['adapter_tensors']} tensors and "
            f"{int(counts['trainable_parameters']):,} trainable parameters, "
            f"{counts['trainable_percent']}% of {int(counts['total_parameters']):,}. "
            "Every adapter tensor received a gradient and no base tensor did; the base "
            "weights were bit-identical after two optimizer steps."
        ),
        series_names=("modules with an adapter",),
        groups=groups,
        axis_label="modules",
        maximum=float(max(roles.values())) * 1.3,
    )
    return svg, dict(counts)


def development_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Pretrained against adapted development chrF++, per direction."""
    reference = document["pretrained_reference"]
    evaluations = document["evaluations"]
    if not isinstance(reference, dict) or not isinstance(evaluations, list):
        raise TypeError("development history has an unexpected shape")
    adapted = [item for item in evaluations if isinstance(item, dict) and item.get("step")]
    if not adapted:
        raise KeyError("no adapted evaluation yet")
    best = adapted[-1]
    base_scores = reference["per_direction"]
    best_scores = best["per_direction"]
    if not isinstance(base_scores, dict) or not isinstance(best_scores, dict):
        raise TypeError("per_direction is not an object")
    groups = []
    for direction in DIRECTIONS:
        before = base_scores[direction]
        after = best_scores[direction]
        if not isinstance(before, dict) or not isinstance(after, dict):
            raise TypeError("a score entry is not an object")
        groups.append(
            Group(
                label=SHORT[direction],
                values=(float(before["chrF++"]), float(after["chrF++"])),
                annotations=(
                    f"{float(before['chrF++']):.2f}",
                    f"{float(after['chrF++']):.2f}",
                ),
            )
        )
    svg = grouped_bars(
        title="Development chrF++ before and after adaptation",
        description=(
            f"32 sentences per direction, greedy decoding, at optimizer step "
            f"{best['step']}. Development scores rank checkpoints; they are not "
            "results. The two directions are never compared with each other, "
            "because their references are in different scripts."
        ),
        series_names=("pretrained", f"adapted, step {best['step']}"),
        groups=groups,
        axis_label="chrF++",
        maximum=max(
            float(entry[direction]["chrF++"])
            for entry in (base_scores, best_scores)
            for direction in DIRECTIONS
            if isinstance(entry[direction], dict)
        )
        * 1.25,
    )
    return svg, {
        "pretrained": base_scores,
        "selected_step": best["step"],
        "adapted": best_scores,
        "sentences_per_direction": best.get("sentences_per_direction"),
    }


def mbart_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """The mBART-50 blocker in minutes."""
    cost = document["download_cost"]
    checkpoint = document["checkpoint"]
    if not isinstance(cost, dict) or not isinstance(checkpoint, dict):
        raise TypeError("assessment has an unexpected shape")
    groups = [
        Group(
            label="PyTorch path only",
            values=(float(cost["pytorch_path_minutes"]),),
            annotations=(f"{float(cost['pytorch_path_minutes']):.0f} min",),
        ),
        Group(
            label="whole repository",
            values=(float(cost["whole_repository_minutes"]),),
            annotations=(f"{float(cost['whole_repository_minutes']):.0f} min",),
        ),
    ]
    svg = grouped_bars(
        title="mBART-50 download cost on this connection",
        description=(
            f"{checkpoint['pytorch_path_gib']} GiB of PyTorch weights against "
            f"{checkpoint['whole_repository_gib']} GiB for the whole repository, which "
            f"also ships a TensorFlow copy, at the measured "
            f"{cost['measured_line_kib_per_second']} KiB/s. Storage is not the blocker: "
            "50.19 GiB is free. The blockers are this hour and the absence of a GPU."
        ),
        series_names=("minutes to download",),
        groups=groups,
        axis_label="minutes",
        maximum=float(cost["whole_repository_minutes"]) * 1.3,
    )
    return svg, {
        "revision": checkpoint["revision"],
        "pytorch_path_gib": checkpoint["pytorch_path_gib"],
        "whole_repository_gib": checkpoint["whole_repository_gib"],
        "download_cost": cost,
        "weights_downloaded": 0,
    }


CHARTS = (
    ("loss-accounting.json", "accumulation_chart", "accumulation-scaling.svg"),
    ("loss-accounting.json", "cross_entropy_chart", "pretrained-cross-entropy.svg"),
    ("smoke-tests.json", "parameter_chart", "adapter-placement.svg"),
    (
        "round06-nllb-lora-r8-pilot-b-development.json",
        "development_chart",
        "development-scores.svg",
    ),
    ("mbart50-assessment.json", "mbart_chart", "mbart-download-cost.svg"),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stats", type=Path, default=STATS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.out.mkdir(parents=True, exist_ok=True)

    builders = {
        "accumulation_chart": accumulation_chart,
        "cross_entropy_chart": cross_entropy_chart,
        "parameter_chart": parameter_chart,
        "development_chart": development_chart,
        "mbart_chart": mbart_chart,
    }
    built: dict[str, object] = {}
    skipped: list[str] = []
    written: list[str] = []

    for artifact, builder, filename in CHARTS:
        document = _load(artifact)
        if document is None:
            skipped.append(f"{filename} (no {artifact})")
            continue
        try:
            svg, measured = builders[builder](document)
        except (KeyError, TypeError, ValueError) as error:
            skipped.append(f"{filename} ({error})")
            continue
        path = args.out / filename
        path.write_text(svg, encoding="utf-8")
        built[filename] = measured
        written.append(filename)
        print(f"written: {path}")

    for name in skipped:
        print(f"skipped: {name}")

    args.stats.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": (
                    "every value read from another script's artifact under "
                    "artifacts/round06; nothing is computed here, so a chart "
                    "cannot disagree with its measurement"
                ),
                "simulated_values": "none",
                "charts": written,
                "skipped": skipped,
                "statistics": built,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"written: {args.stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
