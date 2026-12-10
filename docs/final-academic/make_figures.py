#!/usr/bin/env python3
"""Generate the report's own data figures as SVG into diagrams/.

Every value below is either copied from a measured artifact in this repository,
with the artifact named in the SOURCES dict, or is arithmetic over a measured
unit cost. Figures of the second kind carry "planning calculation" in their own
title, inside the image, so the label cannot be separated from the figure.

The 21 charts under docs/charts/round-0*/ are NOT regenerated here: they are the
measured evidence charts of rounds 03 to 06 and the report embeds them as they
were produced. This script only adds figures those rounds did not need.

    python3 docs/final-academic/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent / "diagrams"

INK = "#16181d"
MID = "#4a5160"
GREY = "#8a919e"
FAINT = "#d9dce3"
SURFACE = "#f4f6f9"
C1 = "#1f6fb2"
C2 = "#c4761a"
C3 = "#2f8f5b"
C4 = "#8e3fa0"

SOURCES = {
    "opus-asymmetry": "docs/research/dataset-registry.md section 2 (OPUS v2026-01 inventory)",
    "corpus-funnel": "docs/research/dataset-registry.md section 5a; ROUND_06_REPORT.md",
    "refusal-reasons": "docs/methodology/training-data-authorization.md",
    "stage-ladder": "planning calculation; 90/5/5 split rule",
    "compute-projection": "planning calculation over the measured 7.904 s step",
    "paired-differences": "docs/research/adaptation-results.md",
    "parameter-budget": "docs/charts/round-06/statistics.json",
}

matplotlib.rcParams.update(
    {
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans", "DejaVu Sans"],
        "font.size": 8.4,
        "text.color": INK,
        "axes.labelcolor": MID,
        "axes.edgecolor": FAINT,
        "xtick.color": MID,
        "ytick.color": MID,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9.0,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
    }
)


def frame(ax: plt.Axes, *, bottom: bool = True, left: bool = False) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(bottom)
    ax.spines["left"].set_visible(left)
    ax.tick_params(length=2.5, width=0.6, labelsize=8.0)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"{path.name}")


def thousands(n: float) -> str:
    return f"{int(n):,}"


# --------------------------------------------------------------------------- #


def opus_asymmetry() -> None:
    pairs = [
        ("Amharic – English", 16_835_878, GREY),
        ("Amharic – Afaan Oromoo", 114_916, C1),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 1.5))
    for i, (label, value, colour) in enumerate(pairs):
        ax.barh(i, value, height=0.5, color=colour, zorder=3)
        ax.text(value * 1.12, i, thousands(value), va="center", ha="left",
                fontsize=8.6, color=INK, fontweight="bold")
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs], fontsize=8.6)
    ax.set_xscale("log")
    ax.set_xlim(5e4, 1.1e8)
    ax.set_xlabel("sentence pairs in OPUS, log scale")
    ax.set_title("Parallel data available per language pair (measured)")
    ax.invert_yaxis()
    frame(ax)
    ax.text(
        0.0, -0.62,
        "Amharic–Afaan Oromoo holds 0.68% of the pairs that Amharic–English holds.",
        transform=ax.transAxes, fontsize=7.8, color=MID,
    )
    save(fig, "opus-asymmetry")


def corpus_funnel() -> None:
    stages = [
        ("records read from sources", 223_434, GREY),
        ("surviving the 14 quality flags", 14_236, C1),
        ("after Round 05 acquisition", 14_455, C1),
        ("authorized for training", 1_034, C2),
        ("directional training examples", 2_068, C3),
        ("the trainer actually saw once", 624, C4),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 2.55))
    for i, (label, value, colour) in enumerate(stages):
        ax.barh(i, value, height=0.52, color=colour, zorder=3)
        ax.text(value * 1.14, i, thousands(value), va="center", ha="left",
                fontsize=8.5, color=INK, fontweight="bold")
    ax.set_yticks(range(len(stages)), [s[0] for s in stages], fontsize=8.4)
    ax.set_xscale("log")
    ax.set_xlim(3e2, 1.2e6)
    ax.set_xlabel("records, log scale")
    ax.set_title("From acquired records to examples a gradient was taken on (measured)")
    ax.invert_yaxis()
    frame(ax)
    ax.text(
        0.0, -0.33,
        "The last three bars are pairs, directional examples (each pair used in both "
        "directions) and\nexamples reached in 0.3516 epochs. Bidirectional expansion is "
        "not additional unique data.",
        transform=ax.transAxes, fontsize=7.6, color=MID,
    )
    save(fig, "corpus-funnel")


def refusal_reasons() -> None:
    reasons = [
        ("permission unresolved\n(two AAU JW datasets)", 11_251, GREY),
        ("held-out split\n(validation and test records)", 3_308, C2),
        ("authorized\n(TICO-19 and Wikimedia train)", 1_034, C3),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 1.85))
    for i, (label, value, colour) in enumerate(reasons):
        ax.barh(i, value, height=0.5, color=colour, zorder=3)
        ax.text(value + 240, i, thousands(value), va="center", ha="left",
                fontsize=8.6, color=INK, fontweight="bold")
    ax.set_yticks(range(len(reasons)), [r[0] for r in reasons], fontsize=8.2)
    ax.set_xlim(0, 13_400)
    ax.set_xlabel("records carrying this disposition")
    ax.set_title("Why 13,421 of 14,455 corpus records cannot be trained on (measured)")
    ax.invert_yaxis()
    frame(ax)
    ax.text(
        0.0, -0.46,
        "These counts are dispositions, not a partition: one record can carry more than one "
        "refusal reason,\nso they do not sum to the corpus. Lifting one reason does not "
        "clear a record that also carries another.",
        transform=ax.transAxes, fontsize=7.6, color=MID,
    )
    save(fig, "refusal-reasons")


STAGES = [
    ("S1", 16_000), ("S2", 50_000), ("S3", 100_000), ("S4", 250_000),
    ("S5", 500_000), ("S6", 1_000_000), ("S7", 2_000_000),
]


def stage_ladder() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    names = [s[0] for s in STAGES]
    sizes = [s[1] for s in STAGES]
    train = [round(s * 0.90) for s in sizes]
    dev = [round(s * 0.05) for s in sizes]
    test = [s - t - d for s, t, d in zip(sizes, train, dev, strict=True)]
    x = range(len(STAGES))
    ax.bar(x, train, width=0.56, color=C1, label="train 90%", zorder=3)
    ax.bar(x, dev, width=0.56, bottom=train, color=C2, label="dev 5%", zorder=3)
    ax.bar(
        x, test, width=0.56, bottom=[t + d for t, d in zip(train, dev, strict=True)],
        color=C3, label="test 5%", zorder=3,
    )
    for i, size in enumerate(sizes):
        ax.text(i, size * 1.25, thousands(size), ha="center", fontsize=8.0,
                color=INK, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(1e4, 6e6)
    ax.set_xticks(list(x), [f"{n}\n{thousands(s)}" for n, s in STAGES], fontsize=8.0)
    ax.set_ylabel("sentence pairs, log scale")
    ax.set_title("Planned data stages and their 90/5/5 split (planning calculation)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left", ncols=3,
              handlelength=1.1, columnspacing=1.2)
    frame(ax, left=True)
    ax.text(
        0.0, -0.3,
        "Only S1 has been acquired, and only 1,034 of its pairs are authorized. "
        "S2 onwards are targets.",
        transform=ax.transAxes, fontsize=7.6, color=MID,
    )
    save(fig, "stage-ladder")


STEP_SECONDS = 7.904
STEP_EXAMPLES = 8
EPOCHS = 3
GPU_LOW, GPU_HIGH = 25, 40


def compute_projection() -> None:
    sizes = [s[1] for s in STAGES]
    names = [s[0] for s in STAGES]
    train_pairs = [round(s * 0.90) for s in sizes]
    cpu_hours = [
        p * 2 * EPOCHS / STEP_EXAMPLES * STEP_SECONDS / 3600 for p in train_pairs
    ]
    fig, ax = plt.subplots(figsize=(6.0, 2.45))
    x = list(range(len(STAGES)))
    ax.plot(x, cpu_hours, color=C1, lw=1.8, marker="o", ms=4.5, zorder=4,
            label="measured 4-core CPU unit cost")
    low = [h / GPU_HIGH for h in cpu_hours]
    high = [h / GPU_LOW for h in cpu_hours]
    ax.fill_between(x, low, high, color=C2, alpha=0.22, zorder=3,
                    label=f"if a GPU step were {GPU_LOW}–{GPU_HIGH}× faster")
    for i, h in enumerate(cpu_hours):
        ax.text(i, h * 1.5, f"{h:,.0f} h", ha="center", fontsize=7.8, color=INK)
    ax.axhline(24, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.text(6.35, 26, "one day", fontsize=7.4, color=GREY, ha="right")
    ax.axhline(24 * 30, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.text(6.35, 24 * 33, "one month", fontsize=7.4, color=GREY, ha="right")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{n}\n{thousands(s)}" for n, s in STAGES], fontsize=8.0)
    ax.set_ylabel("wall-clock hours for 3 epochs, log scale")
    ax.set_title("Training cost per data stage (planning calculation)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", handlelength=1.4)
    frame(ax, left=True)
    ax.text(
        0.0, -0.3,
        f"Arithmetic: pairs × 2 directions × {EPOCHS} epochs ÷ "
        f"{STEP_EXAMPLES} per step × {STEP_SECONDS} s, the measured median step. "
        f"The {GPU_LOW}–{GPU_HIGH}× band is an\nassumption this project has NOT "
        "measured: no GPU step has ever been timed here.",
        transform=ax.transAxes, fontsize=7.6, color=MID,
    )
    save(fig, "compute-projection")


PAIRED = [
    ("amh→gaz  chrF++", 0.2429, -0.3566, 0.9057, 0.458),
    ("amh→gaz  chrF", 0.2948, -0.4119, 1.0728, 0.448),
    ("amh→gaz  BLEU", 0.0193, -0.0237, 0.1092, 0.584),
    ("gaz→amh  chrF++", -0.0652, -0.4564, 0.2635, 0.786),
    ("gaz→amh  chrF", -0.0551, -0.4629, 0.2739, 0.826),
    ("gaz→amh  BLEU", -0.0088, -0.1242, 0.0208, 0.636),
]


def paired_differences() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 2.35))
    for i, (label, diff, lo, hi, p) in enumerate(PAIRED):
        ax.plot([lo, hi], [i, i], color=C1, lw=1.6, solid_capstyle="round", zorder=3)
        ax.plot([lo, lo], [i - 0.13, i + 0.13], color=C1, lw=1.2, zorder=3)
        ax.plot([hi, hi], [i - 0.13, i + 0.13], color=C1, lw=1.2, zorder=3)
        ax.plot([diff], [i], marker="o", ms=5.0, color=C1, mec="white", mew=0.9, zorder=5)
        ax.text(1.18, i, f"{diff:+.4f}", fontsize=8.0, color=INK, va="center",
                ha="right", fontweight="bold")
        ax.text(1.46, i, f"p = {p:.3f}", fontsize=8.0, color=MID, va="center", ha="right")
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    ax.set_yticks(range(len(PAIRED)), [p[0] for p in PAIRED], fontsize=8.2)
    ax.set_xlim(-0.75, 1.5)
    ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("adapted minus pretrained, 95% bootstrap interval")
    ax.set_title("Every interval contains zero: the pilot adaptation (measured)")
    ax.invert_yaxis()
    frame(ax)
    ax.text(
        0.0, -0.36,
        "40 FLORES-200 devtest sentences per direction, aligned by example identifier, "
        "1,000 bootstrap resamples,\np by approximate randomization. "
        "The two directions moved in opposite nominal directions.",
        transform=ax.transAxes, fontsize=7.6, color=MID,
    )
    save(fig, "paired-differences")


def parameter_budget() -> None:
    total = 616_253_440
    trainable = 1_179_648
    fig, ax = plt.subplots(figsize=(6.0, 1.3))
    ax.add_patch(Rectangle((0, 0), total, 1, color=SURFACE, ec=FAINT, lw=0.6))
    ax.add_patch(Rectangle((0, 0), trainable, 1, color=C2, lw=0))
    ax.annotate(
        f"trainable {thousands(trainable)}  (0.191423%)",
        xy=(trainable, 0.5), xytext=(total * 0.10, 1.9),
        arrowprops={"arrowstyle": "-", "color": MID, "lw": 0.8},
        fontsize=8.4, color=INK, fontweight="bold",
    )
    ax.text(total * 0.5, 0.5, f"frozen {thousands(total - trainable)}",
            ha="center", va="center", fontsize=8.4, color=MID)
    ax.set_xlim(0, total)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("What LoRA r=8 on q_proj and v_proj makes trainable (measured)")
    save(fig, "parameter-budget")


def main() -> None:
    opus_asymmetry()
    corpus_funnel()
    refusal_reasons()
    stage_ladder()
    compute_projection()
    paired_differences()
    parameter_budget()


if __name__ == "__main__":
    main()
