"""Render Round 04's measured numbers as SVG charts.

Reuses ``grouped_bars`` and ``Group`` from ``build_charts.py`` rather than
drawing its own: one chart style across rounds, one accessibility pass, one
place to fix. Every value is read from an artifact another script produced, so
a chart cannot disagree with the measurement it depicts, and nothing here
computes a statistic of its own.

No chart depicts a simulated, projected or invented value. Where a
configuration produced no measurement because SentencePiece refused to train
it, the chart shows zero and the annotation says ``infeasible`` — an absent
bar is a result here, not a gap.

Usage::

    uv run python scripts/research/build_charts_round04.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from build_charts import Group, grouped_bars

ARTIFACTS = Path("artifacts/round04")
OUT = Path("docs/charts/round-04")
STATS = OUT / "statistics.json"


def _load(name: str) -> dict[str, object]:
    document = json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"{name} is not a mapping")
    return document


def _number(value: object) -> float:
    """Validate a JSON value at the boundary rather than trusting the artifact."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"expected a number, got {value!r}")
    return float(value)


def _rows(document: dict[str, object], key: str) -> list[dict[str, object]]:
    rows = document[key]
    if not isinstance(rows, list):
        raise TypeError(f"{key} is not a list")
    return [row for row in rows if isinstance(row, dict)]


NLLB = "nllb-200 (pretrained)"
MBART = "mbart-50 (pretrained)"
AMHARIC = "amh_Ethi"
OROMO = "gaz_Latn"


def fertility_chart(comparison: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Tokens per word per language: the argument against mBART-50.

    NLLB-200 is even between the two languages to 0.3%. mBART-50 needs 28% more
    tokens for Afaan Oromoo than for Amharic, which is the measurement that
    decides the pretrained baseline.
    """
    wanted = ((NLLB, "NLLB-200"), (MBART, "mBART-50"), ("custom bpe-joint-16000", "custom BPE 16k"))
    by_key = {
        (str(row["candidate"]), str(row["language"])): row
        for row in _rows(comparison, "per_language")
    }
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for language, shown in ((AMHARIC, "Amharic"), (OROMO, "Afaan Oromoo")):
        values: list[float] = []
        annotations: list[str] = []
        for candidate, _ in wanted:
            fertility = _number(by_key[candidate, language]["tokens_per_word"])
            values.append(fertility)
            annotations.append(f"{fertility:.3f}")
            target = measured.setdefault(candidate, {})
            if isinstance(target, dict):
                target[language] = fertility
        groups.append(Group(label=shown, values=tuple(values), annotations=tuple(annotations)))
    svg = grouped_bars(
        title="Tokens per word, by language",
        description=(
            "Measured on the 166-pair authorized development holdout, which no "
            "candidate was fitted on. NLLB-200 is even between the two languages "
            "to 0.3 percent; mBART-50 needs 28 percent more tokens for Afaan "
            "Oromoo than for Amharic. Fewer tokens is not the same as better "
            "translation quality."
        ),
        series_names=tuple(shown for _, shown in wanted),
        groups=groups,
        axis_label="mean tokens per word",
        maximum=3.2,
        width=620,
    )
    return svg, measured


def feasibility_chart(training: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Requested against achieved vocabulary: where each algorithm stops complying.

    BPE complies at every size and should not be believed for it; Unigram
    refuses, and names its own ceiling.
    """
    wanted = (
        ("bpe-joint-2000", "BPE 2k"),
        ("bpe-joint-8000", "BPE 8k"),
        ("bpe-joint-16000", "BPE 16k"),
        ("unigram-joint-2000", "Unigram 2k"),
        ("unigram-joint-8000", "Unigram 8k"),
        ("unigram-joint-8000-soft-limit", "Unigram 8k soft"),
        ("unigram-joint-16000-soft-limit", "Unigram 16k soft"),
    )
    by_name: dict[str, dict[str, object]] = {}
    for outcome in _rows(training, "outcomes"):
        config = outcome["config"]
        if isinstance(config, dict):
            by_name[str(config["name"])] = outcome
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for name, shown in wanted:
        outcome = by_name[name]
        use = outcome["vocabulary_use"]
        trained = str(outcome["status"]) == "trained"
        if trained and isinstance(use, dict):
            requested = _number(use["requested_vocabulary_size"])
            achieved = _number(use["achieved_vocabulary_size"])
        else:
            config = outcome["config"]
            options = config["trainer_options"] if isinstance(config, dict) else {}
            requested = _number(options["vocab_size"]) if isinstance(options, dict) else 0.0
            achieved = 0.0
        groups.append(
            Group(
                label=shown,
                values=(requested, achieved),
                annotations=(f"{requested:,.0f}", f"{achieved:,.0f}" if trained else "infeasible"),
            )
        )
        measured[name] = {
            "requested": requested,
            "achieved": achieved if trained else None,
            "status": outcome["status"],
        }
    svg = grouped_bars(
        title="Vocabulary requested against vocabulary achieved",
        description=(
            "Fitted on 653 authorized pairs. An achieved bar of zero labelled "
            "infeasible means SentencePiece refused to train the configuration, "
            "which is a result rather than missing data. Both soft-limit requests "
            "converge on 5,779 pieces, so that number is a property of the data "
            "and not of the request."
        ),
        series_names=("requested", "achieved"),
        groups=groups,
        axis_label="vocabulary pieces",
        maximum=17000.0,
        width=820,
    )
    return svg, measured


def round_trip_chart(study: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Afaan Oromoo sentences surviving a round trip, by normalization profile.

    The round's main linguistic finding in one picture: without the apostrophe
    fold, NLLB-200 loses the hudhaa and two thirds of the sentences do not come
    back.
    """
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for row in _rows(study, "profiles"):
        if str(row["language"]) != OROMO:
            continue
        exact = _number(row["exact_round_trip"])
        total = _number(row["sentences"])
        groups.append(
            Group(
                label=str(row["profile"]),
                values=(exact,),
                annotations=(f"{exact:,.0f} of {total:,.0f}",),
            )
        )
        measured[str(row["profile"])] = {
            "exact_round_trip": exact,
            "sentences": total,
            "unknown_tokens": row["unknown_tokens"],
        }
    svg = grouped_bars(
        title="Afaan Oromoo sentences surviving a round trip through NLLB-200",
        description=(
            "819 authorized sentences, tokenizer held constant. The raw profile "
            "loses 551 of them because NLLB-200 has no piece for the hudhaa "
            "written as U+2019, and the hudhaa is a consonant. Every folding "
            "profile recovers all 819. The expanded profile measures identically "
            "to the default because the velar-h series occurs zero times in this "
            "corpus, not because the rule does nothing."
        ),
        series_names=("exact round trips",),
        groups=groups,
        axis_label="sentences of 819",
        maximum=900.0,
        reference=(819.0, "all 819"),
        width=700,
    )
    return svg, measured


def embedding_cost_chart(comparison: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Embedding parameters against fertility: the trade the round declined.

    The custom vocabularies win on both axes and are still not adopted, because
    neither axis measures transferred pretrained representation.
    """
    wanted = (
        (NLLB, "NLLB-200"),
        (MBART, "mBART-50"),
        ("custom bpe-joint-4000", "custom BPE 4k"),
        ("custom bpe-joint-8000", "custom BPE 8k"),
        ("custom bpe-joint-16000", "custom BPE 16k"),
    )
    costs = comparison["embedding_cost"]
    if not isinstance(costs, dict):
        raise TypeError("embedding_cost is not a mapping")
    fertility_by_candidate = {
        str(row["candidate"]): _number(row["tokens_per_word"])
        for row in _rows(comparison, "per_language")
        if str(row["language"]) == AMHARIC
    }
    groups: list[Group] = []
    measured: dict[str, object] = {}
    for candidate, shown in wanted:
        cost = costs[candidate]
        if not isinstance(cost, dict):
            raise TypeError(f"embedding cost for {candidate} is not a mapping")
        millions = _number(cost["embedding_parameters"]) / 1_000_000
        fertility = fertility_by_candidate[candidate]
        groups.append(
            Group(
                label=shown,
                values=(millions,),
                annotations=(f"{millions:,.1f}M at {fertility:.3f} tok/word",),
            )
        )
        measured[candidate] = {
            "embedding_parameters": cost["embedding_parameters"],
            "amharic_tokens_per_word": fertility,
        }
    svg = grouped_bars(
        title="Embedding parameters, with each candidate's Amharic fertility",
        description=(
            "At 1024 dimensions, counted once because the output projection is "
            "tied. The custom vocabularies are smaller and need fewer tokens per "
            "word, and were still not adopted: neither number measures how much "
            "pretrained representation transfers, and a custom vocabulary starts "
            "from 653 sentence pairs rather than from 200 languages."
        ),
        series_names=("embedding parameters",),
        groups=groups,
        axis_label="million parameters",
        maximum=280.0,
        width=760,
    )
    return svg, measured


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stats", type=Path, default=STATS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.out.mkdir(parents=True, exist_ok=True)

    comparison = _load("tokenizer-comparison.json")
    built: dict[str, object] = {}
    charts: list[tuple[str, str]] = []

    svg, measured = fertility_chart(comparison)
    charts.append(("fertility-by-language.svg", svg))
    built["fertility_by_language"] = measured

    svg, measured = feasibility_chart(_load("tokenizer-training.json"))
    charts.append(("vocabulary-requested-against-achieved.svg", svg))
    built["vocabulary_feasibility"] = measured

    svg, measured = round_trip_chart(_load("normalization-tokenization.json"))
    charts.append(("oromo-round-trips-by-profile.svg", svg))
    built["oromo_round_trips"] = measured

    svg, measured = embedding_cost_chart(comparison)
    charts.append(("embedding-cost-against-fertility.svg", svg))
    built["embedding_cost"] = measured

    for name, document in charts:
        path = args.out / name
        path.write_text(document, encoding="utf-8")
        print(f"written: {path}")

    args.stats.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": (
                    "every value read from another script's artifact under "
                    "artifacts/round04; nothing is computed here, so a chart "
                    "cannot disagree with its measurement"
                ),
                "simulated_values": "none",
                "charts": [name for name, _ in charts],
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
