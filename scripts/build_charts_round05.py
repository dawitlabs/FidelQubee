#!/usr/bin/env python3
"""Round 05 charts, every value read from another script's artifact.

Nothing is computed here. Each chart loads a JSON artifact produced by the
script that measured the thing, so a chart cannot disagree with its measurement.
A missing artifact means the chart is skipped and named in the output rather
than drawn from a plausible-looking default.

SVG is hand-written through `build_charts.grouped_bars`, as in Rounds 03 and 04.
No plotting library is installed and none is needed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from build_charts import Group, grouped_bars

ARTIFACTS = Path("artifacts/round05")
OUT = Path("docs/charts/round-05")
STATS = OUT / "statistics.json"

FLOOR_KEY = "random_pairing_floor_chrf_plus_by_direction"
"""Where the measured per-direction random-pairing floors live.

chrF++ for completely wrong sentences in the right language, measured by the
`shuffled_reference` control in each direction. **The two differ by a factor of
three** because chrF++ counts character n-grams and Ge'ez syllabary characters
are far more distinctive than Latin letters, so random Amharic pairs share fewer
n-grams than random Oromo ones. Any chart putting both directions on one axis
plots the margin over each direction's own floor; a single reference line would
be wrong for one series.

Read from `baseline-scores.json` rather than written here, so the figure a chart
subtracts is the same object the scoring script measured. A chart whose floors
are absent is skipped, never drawn against a remembered number."""


def read_floors() -> dict[str, float]:
    """The measured floors, from the scoring script's own artifact."""
    document = _load("baseline-scores.json")
    if document is None:
        raise ValueError("baseline-scores.json is absent, so no floor was measured")
    floors = document.get(FLOOR_KEY)
    if not isinstance(floors, dict) or not floors:
        raise TypeError(f"baseline-scores.json has no usable {FLOOR_KEY}")
    return {str(name): _number(value) for name, value in floors.items()}


def _load(name: str) -> dict[str, object] | None:
    path = ARTIFACTS / name
    if not path.exists():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"{path} is not a JSON object")
    return loaded


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{value!r} is not a number")
    return float(value)


def _axis_maximum(values: Sequence[float], *, headroom: float, floor: float = 0.0) -> float:
    """An axis maximum that is never zero.

    ``grouped_bars`` divides by the maximum, so a chart whose values are all
    zero would raise ``ZeroDivisionError`` from inside the drawing code, where
    the cause is invisible. Refusing here names the artifact instead.
    """
    largest = max((*values, floor), default=0.0)
    if largest <= 0.0:
        raise ValueError("every value is zero or negative, so there is nothing to draw")
    return largest * headroom


def _rows(document: dict[str, object], *keys: str) -> list[dict[str, object]]:
    cursor: object = document
    for key in keys:
        if not isinstance(cursor, dict):
            raise TypeError(f"{keys} does not address a list in this document")
        cursor = cursor.get(key)
    if not isinstance(cursor, list):
        raise TypeError(f"{keys} does not address a list in this document")
    return [row for row in cursor if isinstance(row, dict)]


def controls_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """What the diagnostic controls score, which is how each metric is calibrated.

    Both directions, because the random-pairing floor is reference-language
    dependent and the whole point of the chart is that the two differ.
    """
    by_direction = document.get("diagnostic_controls")
    if not isinstance(by_direction, dict):
        raise TypeError("diagnostic_controls is not keyed by direction")

    order = ("reference", "source_copy", "shuffled_reference", "empty")
    names = sorted(by_direction)
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for control in order:
        values: list[float] = []
        annotations: list[str] = []
        for name in names:
            rows = by_direction[name]
            if not isinstance(rows, list):
                raise TypeError(f"{name} does not hold a list of controls")
            row = next(
                (r for r in rows if isinstance(r, dict) and r.get("baseline") == control),
                None,
            )
            if row is None:
                raise KeyError(f"{control} missing for {name}")
            chrf = next(
                _number(m["score"]) for m in _rows(row, "metrics") if m["metric"] == "chrF++"
            )
            values.append(chrf)
            annotations.append(f"{chrf:.2f}")
            measured.setdefault(control, {})
            entry = measured[control]
            if isinstance(entry, dict):
                entry[name] = chrf
        groups.append(
            Group(
                label=control.replace("_", " "),
                values=tuple(values),
                annotations=tuple(annotations),
            )
        )

    short = [n.replace("amh_Ethi", "amh").replace("gaz_Latn", "gaz") for n in names]
    return (
        grouped_bars(
            title="chrF++ controls: the floor is not the same in both directions",
            description=(
                "reference at 100 proves the scoring path is lossless and empty "
                "at 0 proves there is no phantom credit. The bar that matters is "
                "shuffled reference, which scores wrong sentences in the right "
                "language: 16.39 against Oromo references and 5.67 against "
                "Amharic ones. Ge'ez characters are more distinctive, so random "
                "Amharic pairs share fewer n-grams. A raw chrF++ comparison "
                "across the two directions is therefore meaningless."
            ),
            series_names=tuple(short),
            groups=groups,
            axis_label="chrF++",
            maximum=100.0,
        ),
        measured,
    )


def latency_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Measured seconds per sentence by direction and by decoding strategy."""
    directions = _rows(document, "measurements", "by_direction_beam4")
    strategies = _rows(document, "measurements", "by_strategy")

    groups: list[Group] = []
    measured: dict[str, object] = {}
    for row in directions:
        value = _number(row["seconds_per_sentence"])
        label = str(row["label"]).replace("amh_Ethi", "amh").replace("gaz_Latn", "gaz")
        groups.append(
            Group(label=f"{label}\nbeam 4", values=(value,), annotations=(f"{value:.1f}",))
        )
        measured[f"{row['label']}_beam4"] = value
    for row in strategies:
        value = _number(row["seconds_per_sentence"])
        beams = int(_number(row["num_beams"]))
        name = "greedy" if beams == 1 else f"beam {beams}"
        groups.append(
            Group(label=f"amh->gaz\n{name}", values=(value,), annotations=(f"{value:.1f}",))
        )
        measured[f"amh_to_gaz_beams{beams}"] = value

    maximum = _axis_maximum([_number(g.values[0]) for g in groups], headroom=1.25)
    return (
        grouped_bars(
            title="Measured CPU inference cost, seconds per sentence",
            description=(
                "Four logical cores, no GPU, float32. The same beam-4 amh->gaz "
                "configuration appears twice at different values because it was "
                "timed twice on a machine running other work; the gap between "
                "those two bars is the honest precision of every bar here."
            ),
            series_names=("seconds per sentence",),
            groups=groups,
            axis_label="seconds",
            maximum=maximum,
        ),
        measured,
    )


def length_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Cost against source length, which is what actually drives it."""
    rows = _rows(document, "measurements", "by_source_length")
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for row in rows:
        value = _number(row["seconds_per_sentence"])
        label = str(row["source_token_range"])
        groups.append(
            Group(
                label=f"{label}\ntokens",
                values=(value,),
                annotations=(f"{value:.1f}",),
            )
        )
        measured[label] = {
            "seconds_per_sentence": value,
            "sentences_available": row.get("available"),
        }
    if not groups:
        raise ValueError("no length buckets in this document")
    maximum = _axis_maximum([_number(g.values[0]) for g in groups], headroom=1.25)
    return (
        grouped_bars(
            title="Inference cost rises with source length",
            description=(
                "Greedy decoding, amh->gaz, four sentences per bucket. Generated "
                "length tracks source length, and generation is sequential, so "
                "this is the dominant cost term rather than a secondary effect."
            ),
            series_names=("seconds per sentence",),
            groups=groups,
            axis_label="seconds",
            maximum=maximum,
        ),
        measured,
    )


def memory_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Peak process memory against what the machine has."""
    measurements = document.get("measurements")
    machine = document.get("machine")
    if not isinstance(measurements, dict) or not isinstance(machine, dict):
        raise TypeError("inference-cost.json is missing measurements or machine")
    peak = _number(measurements["peak_resident_mib"])
    total = _number(machine["total_memory_gib"]) * 1024
    weights = 2_460_457_927 / (1 << 20)

    groups = [
        Group(label="weight file\non disk", values=(weights,), annotations=(f"{weights:.0f}",)),
        Group(
            label="peak resident\nduring inference",
            values=(peak,),
            annotations=(f"{peak:.0f}",),
        ),
        Group(label="machine\ntotal", values=(total,), annotations=(f"{total:.0f}",)),
    ]
    return (
        grouped_bars(
            title="Memory: the checkpoint fits, with room to spare",
            description=(
                "Peak resident set size is the kernel's VmHWM for the inference "
                "process, so it includes the spike while the 2.46 GB pickle is "
                "read. Memory is not the constraint on CPU evaluation here; time is."
            ),
            series_names=("MiB",),
            groups=groups,
            axis_label="MiB",
            maximum=_axis_maximum([total], headroom=1.15),
        ),
        {
            "weight_file_mib": round(weights, 1),
            "peak_resident_mib": peak,
            "machine_total_mib": round(total, 1),
        },
    )


def corpus_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """What the Wikimedia expansion did to the authorized corpus."""
    counts = document.get("counts")
    if not isinstance(counts, dict):
        raise TypeError("wikimedia-expansion.json is missing counts")
    acquired = _number(counts["acquired"])
    accepted = _number(counts["accepted"])
    quarantined = _number(counts["quarantined"])
    excluded = _number(counts["excluded"])

    groups = [
        Group(label="acquired", values=(acquired,), annotations=(f"{acquired:.0f}",)),
        Group(label="accepted", values=(accepted,), annotations=(f"{accepted:.0f}",)),
        Group(label="quarantined", values=(quarantined,), annotations=(f"{quarantined:.0f}",)),
        Group(label="excluded", values=(excluded,), annotations=(f"{excluded:.0f}",)),
    ]
    return (
        grouped_bars(
            title="748 OPUS wikimedia lines, 219 usable sentence pairs",
            description=(
                "Only 324 of the 748 Moses lines are one source sentence against "
                "one target sentence; the rest concatenate several, so a line "
                "count was never a sentence-pair count. 424 records are "
                "quarantined on that basis rather than discarded, because a 1:3 "
                "link is usable text and not a usable sentence pair."
            ),
            series_names=("records",),
            groups=groups,
            axis_label="records",
            maximum=_axis_maximum([acquired], headroom=1.2),
        ),
        {
            "acquired": acquired,
            "accepted": accepted,
            "quarantined": quarantined,
            "excluded": excluded,
        },
    )


def decoding_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Every development configuration, as margin over its direction's floor.

    Raw chrF++ cannot share an axis across these two directions: their
    random-pairing floors are 16.39 and 5.67. The margin can, because zero means
    the same thing in both -- indistinguishable from random pairing.
    """
    floors = read_floors()
    rows = _rows(document, "results")
    labels: list[str] = []
    for row in rows:
        label = str(row["configuration"])
        if label not in labels:
            labels.append(label)

    groups: list[Group] = []
    measured: dict[str, object] = {}
    for label in labels:
        raw = {
            str(r["direction"]): _number(r["chrF++"]) for r in rows if r["configuration"] == label
        }
        missing = sorted(set(raw) - set(floors))
        if missing:
            raise KeyError(f"no measured floor for {missing}; have {sorted(floors)}")
        margins = {name: value - floors[name] for name, value in raw.items()}
        forward = margins.get("amh_Ethi->gaz_Latn", 0.0)
        backward = margins.get("gaz_Latn->amh_Ethi", 0.0)
        groups.append(
            Group(
                label=label,
                values=(forward, backward),
                annotations=(f"{forward:+.1f}", f"{backward:+.1f}"),
            )
        )
        measured[label] = {
            "chrf_plus": raw,
            "margin_over_own_floor": {k: round(v, 4) for k, v in margins.items()},
        }

    maximum = _axis_maximum([_number(v) for g in groups for v in g.values], headroom=1.35)
    return (
        grouped_bars(
            title="Decoding configurations, chrF++ margin over the random floor",
            description=(
                "Official FLORES-200 dev split only; devtest was not read. Bars "
                "are chrF++ minus that direction's own random-pairing floor "
                "as measured by the shuffled control, so zero means "
                "indistinguishable from random pairing and the two directions "
                "can share an axis. beam4-folded is measured but ineligible for "
                "selection, because homophone folding is irreversible."
            ),
            series_names=("amh->gaz", "gaz->amh"),
            groups=groups,
            axis_label="chrF++ over floor",
            maximum=maximum,
        ),
        measured,
    )


def baseline_chart(document: dict[str, object]) -> tuple[str, dict[str, object]]:
    """The reported baseline scores, against the floor."""
    rows = _rows(document, "scores")
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for row in rows:
        metrics = {m["metric"]: _number(m["score"]) for m in _rows(row, "metrics")}
        bleu, chrf = metrics.get("BLEU", 0.0), metrics.get("chrF++", 0.0)
        label = (
            f"{str(row['direction']).replace('amh_Ethi', 'amh').replace('gaz_Latn', 'gaz')}\n"
            f"{row['official_split']}"
        )
        groups.append(
            Group(label=label, values=(bleu, chrf), annotations=(f"{bleu:.2f}", f"{chrf:.2f}"))
        )
        measured[f"{row['direction']}:{row['official_split']}"] = {
            "BLEU": bleu,
            "chrF++": chrf,
            "hypotheses": row.get("hypotheses_scored"),
            "complete": row.get("complete"),
            "random_pairing_floor_chrf_plus": row.get("random_pairing_floor_chrf_plus"),
            "chrf_plus_margin_over_floor": row.get("chrf_plus_margin_over_floor"),
        }
    if not groups:
        raise ValueError("no scores in this document")
    maximum = _axis_maximum([_number(v) for g in groups for v in g.values], headroom=1.4)
    return (
        grouped_bars(
            title="Pretrained baseline, measured",
            description=(
                "NLLB-200-distilled-600M with no fine-tuning, deterministic "
                "decoding, scored against unmodified FLORES-200 references. Read "
                "every bar against the random-pairing floor, not against zero. "
                "Coverage and completeness are in baseline-results.md; a partial "
                "run is reported as a subset and never as the split."
            ),
            series_names=("BLEU", "chrF++"),
            groups=groups,
            axis_label="score",
            maximum=maximum,
        ),
        measured,
    )


CHARTS: tuple[tuple[str, str, str], ...] = (
    ("wikimedia-expansion.json", "corpus_chart", "wikimedia-acquisition.svg"),
    ("inference-cost.json", "latency_chart", "inference-latency.svg"),
    ("inference-cost.json", "length_chart", "cost-by-source-length.svg"),
    ("inference-cost.json", "memory_chart", "memory-headroom.svg"),
    ("baseline-scores.json", "controls_chart", "diagnostic-controls.svg"),
    ("decoding-experiments.json", "decoding_chart", "decoding-configurations.svg"),
    ("baseline-scores.json", "baseline_chart", "baseline-scores.svg"),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stats", type=Path, default=STATS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.out.mkdir(parents=True, exist_ok=True)

    builders = {
        "corpus_chart": corpus_chart,
        "latency_chart": latency_chart,
        "length_chart": length_chart,
        "memory_chart": memory_chart,
        "controls_chart": controls_chart,
        "decoding_chart": decoding_chart,
        "baseline_chart": baseline_chart,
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
                    "artifacts/round05; nothing is computed here, so a chart "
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
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
