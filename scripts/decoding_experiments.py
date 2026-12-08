#!/usr/bin/env python3
"""Choose a decoding configuration on development data, then freeze it.

**Development data only.** Every configuration here is scored on the official
FLORES-200 *dev* split. The *devtest* split is never read by this script, so the
selected configuration cannot have been chosen using the numbers it will later
be reported against. That separation is the whole point of running this
separately from the final benchmark.

**Bounded on purpose.** Seven configurations, not a grid. Beam size, one length
penalty either side of neutral, and the three input preparations. A sweep over
every combination of four knobs would produce a best configuration selected
largely by noise on a few hundred sentences, and would cost hours per point.

**Nothing here tunes model weights.** The checkpoint is read-only; these are
generation-time settings.

The selected configuration is written out with its score and its margin over the
runner-up, so a later reader can see whether the choice was decisive or a
coin-flip.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fidelqubee.evaluation import metrics
from fidelqubee.evaluation.runner import Benchmark, load_benchmark
from fidelqubee.inference.artifacts import ArtifactError
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    FOLDED,
    GAZ_TO_AMH,
    RAW,
    Direction,
    GenerationSettings,
    Preparation,
    TranslationSession,
)

BENCHMARK = Path("data/benchmarks/flores200.jsonl")
DEVELOPMENT_SPLIT = "dev"
"""The only split this script may read. devtest stays untouched."""


@dataclass(frozen=True, slots=True)
class Configuration:
    """One labelled decoding configuration, and why it is in the experiment."""

    label: str
    settings: GenerationSettings
    preparation: Preparation
    rationale: str

    def describe(self) -> dict[str, object]:
        return {
            "label": self.label,
            "rationale": self.rationale,
            "generation": self.settings.describe(),
            "preparation": self.preparation.describe(),
        }


CONFIGURATIONS: tuple[Configuration, ...] = (
    Configuration(
        "greedy",
        GenerationSettings(num_beams=1),
        CONSERVATIVE,
        "The cheapest deterministic decode and the floor every beam setting has to beat.",
    ),
    Configuration(
        "beam2",
        GenerationSettings(num_beams=2),
        CONSERVATIVE,
        "Whether most of beam search's benefit arrives at two beams.",
    ),
    Configuration(
        "beam4",
        GenerationSettings(num_beams=4),
        CONSERVATIVE,
        "The published NLLB evaluation setting, and the default here.",
    ),
    Configuration(
        "beam4-lp0.8",
        GenerationSettings(num_beams=4, length_penalty=0.8),
        CONSERVATIVE,
        "Favours shorter output; worth one point because Afaan Oromoo's "
        "agglutination makes length mismatch a plausible error mode.",
    ),
    Configuration(
        "beam4-lp1.2",
        GenerationSettings(num_beams=4, length_penalty=1.2),
        CONSERVATIVE,
        "Favours longer output, the other side of the same question.",
    ),
    Configuration(
        "beam4-raw",
        GenerationSettings(num_beams=4),
        RAW,
        "Whether conservative normalization helps at all. The checkpoint saw "
        "web text, so unnormalized input may be closer to its training "
        "distribution than cleaned input.",
    ),
    Configuration(
        "beam4-folded",
        GenerationSettings(num_beams=4),
        FOLDED,
        "Amharic homophone folding, which is lossy. Included to measure the "
        "cost rather than to assume it, and not a candidate for the baseline.",
    ),
)

DECISIVE_MARGIN = 0.5
"""chrF++ points between first and second place before a margin is even considered.

**A necessary condition, not a sufficient one.** See
:data:`SENTENCES_FOR_A_DECISIVE_MARGIN`: a margin this size means nothing on a
few dozen sentences, and the first run of this script reported
``decisive: true`` on a 0.52 margin over 16 sentences, which was wrong.

On a few hundred sentences a smaller gap than this is within resampling noise,
so the selection is recorded as a tie-break rather than a result."""

SENTENCES_FOR_A_DECISIVE_MARGIN = 300
"""Sentences per direction below which no margin is reported as decisive.

A sub-point chrF++ difference between two decoding configurations is well inside
the sentence-to-sentence variation of a few dozen sentences. Calling such a
choice decisive invites a later reader to treat a coin-flip as a finding, and
this script did exactly that on its first run: beam2 won by 0.5235 chrF++ over
16 sentences, with the top five configurations spanning 0.67 points in total.

300 is a floor for the *claim*, not a claim about statistical power. Properly
establishing that one configuration beats another needs a paired bootstrap over
sentences, which needs the per-sentence hypotheses kept. Until a run can afford
that, the honest output is a selection made by a fixed rule and labelled
indecisive, which is what this threshold produces.
"""

NOT_A_CANDIDATE = frozenset({"beam4-folded"})
"""Configurations measured for information but ineligible for selection.

Homophone folding is irreversible and moves the input away from what the
checkpoint was trained on. If it won, that would be a finding to investigate in
Round 06, not a baseline to freeze now."""


@dataclass(frozen=True, slots=True)
class Result:
    """One configuration's score in one direction."""

    configuration: str
    direction: str
    bleu: float
    chrf_plus: float
    seconds_per_sentence: float
    sentences: int

    def describe(self) -> dict[str, object]:
        return {
            "configuration": self.configuration,
            "direction": self.direction,
            "BLEU": round(self.bleu, 4),
            "chrF++": round(self.chrf_plus, 4),
            "seconds_per_sentence": round(self.seconds_per_sentence, 3),
            "sentences": self.sentences,
        }


def evaluate(
    session: TranslationSession,
    configuration: Configuration,
    benchmark: Benchmark,
    target: Direction,
) -> Result:
    """Translate and score one configuration on one direction."""
    session.preparation = configuration.preparation
    sources = [e.source for e in benchmark.examples]
    references = [e.reference for e in benchmark.examples]

    start = time.perf_counter()
    outputs: list[str] = []
    for index in range(0, len(sources), 4):
        batch = sources[index : index + 4]
        outputs.extend(
            t.text for t in session.translate(batch, target, settings=configuration.settings)
        )
    elapsed = time.perf_counter() - start

    scored = metrics.score(
        outputs,
        references,
        direction=target.name,
        benchmark=benchmark.name,
        split=benchmark.split,
        include_spbleu=False,
    )
    return Result(
        configuration=configuration.label,
        direction=target.name,
        bleu=scored.by_name("BLEU").score,
        chrf_plus=scored.by_name("chrF++").score,
        seconds_per_sentence=elapsed / len(sources),
        sentences=len(sources),
    )


def select(results: Sequence[Result], *, sentences_per_direction: int) -> dict[str, object]:
    """Pick the configuration with the best mean chrF++ across both directions.

    chrF++ rather than BLEU because BLEU on a few hundred sentences of a
    morphologically rich language sits near zero for every configuration, and a
    selection made between numbers that are all almost zero is a selection made
    by noise.

    A selection is always made, because a benchmark run needs one configuration
    and picking by a fixed rule beats picking by preference. Whether that
    selection is *decisive* is a separate field, and it requires both a margin
    over :data:`DECISIVE_MARGIN` and at least
    :data:`SENTENCES_FOR_A_DECISIVE_MARGIN` sentences per direction.
    """
    eligible = [r for r in results if r.configuration not in NOT_A_CANDIDATE]
    means: dict[str, float] = {}
    for result in eligible:
        means.setdefault(result.configuration, 0.0)
    for label in means:
        scores = [r.chrf_plus for r in eligible if r.configuration == label]
        means[label] = sum(scores) / len(scores)

    ranked = sorted(means.items(), key=lambda pair: pair[1], reverse=True)
    best, best_score = ranked[0]
    runner_up, runner_score = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = best_score - runner_score
    enough = sentences_per_direction >= SENTENCES_FOR_A_DECISIVE_MARGIN
    spread = round(best_score - ranked[-1][1], 4) if len(ranked) > 1 else 0.0
    return {
        "selected": best,
        "selection_metric": "mean chrF++ over both directions",
        "selected_score": round(best_score, 4),
        "runner_up": runner_up,
        "runner_up_score": round(runner_score, 4),
        "margin": round(margin, 4),
        "spread_across_all_candidates": spread,
        "decisive": margin > DECISIVE_MARGIN and enough,
        "why_not_decisive": (
            None
            if margin > DECISIVE_MARGIN and enough
            else (
                f"{sentences_per_direction} sentences per direction is below the "
                f"{SENTENCES_FOR_A_DECISIVE_MARGIN} this script requires before "
                f"calling a {margin:.4f} chrF++ margin decisive. All "
                f"{len(ranked)} candidates span {spread:.4f} points, so the "
                "selection is a fixed rule applied to numbers that are not "
                "separated. Any of the top configurations would be a defensible "
                "choice, and a paired bootstrap over sentences is what would "
                "settle it."
                if not enough
                else f"the {margin:.4f} chrF++ margin is below {DECISIVE_MARGIN}"
            )
        ),
        "excluded_from_selection": sorted(NOT_A_CANDIDATE),
        "ranking": [{"configuration": label, "mean_chrf_plus": round(v, 4)} for label, v in ranked],
        "selected_on": f"official FLORES-200 {DEVELOPMENT_SPLIT} split only",
    }


def reselect_from(path: Path) -> int:
    """Rewrite an existing artifact's selection block from its own results.

    The selection rule is arithmetic over scores that are already recorded, so
    correcting the rule should not cost another run of the model. Everything
    else in the artifact is left exactly as the run that measured it wrote it.
    """
    if not path.exists():
        print(f"blocked: {path} does not exist, so there is nothing to reselect from")
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("results")
    sentences = payload.get("sentences_per_direction")
    if not isinstance(rows, list) or not isinstance(sentences, int):
        print(f"blocked: {path} has no usable results or sentence count")
        return 1
    results = [
        Result(
            configuration=str(row["configuration"]),
            direction=str(row["direction"]),
            bleu=float(row["BLEU"]),
            chrf_plus=float(row["chrF++"]),
            seconds_per_sentence=float(row["seconds_per_sentence"]),
            sentences=int(row["sentences"]),
        )
        for row in rows
    ]
    payload["selection"] = select(results, sentences_per_direction=sentences)
    payload["selection_recomputed"] = (
        "The selection block was recomputed from this artifact's own recorded "
        "results after the decisiveness rule was corrected to account for "
        "sample size. No translation was re-run and no per-configuration score "
        "changed. The mean in `selected_score` can differ from the original run "
        "in its last decimal, because it is recomputed from the four-decimal "
        "scores stored in `results` rather than from the raw floats."
    )
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    choice = payload["selection"]
    print(
        f"selected: {choice['selected']} (mean chrF++ {choice['selected_score']}, "
        f"margin {choice['margin']}, decisive={choice['decisive']})"
    )
    if choice["why_not_decisive"]:
        print(f"  {choice['why_not_decisive']}")
    print(f"rewritten: {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentences", type=int, default=40)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--only", nargs="*", default=None, help="run a subset by label")
    parser.add_argument(
        "--reselect",
        action="store_true",
        help=(
            "recompute the selection block from an existing artifact's results "
            "and exit, without loading the model"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round05/decoding-experiments.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    selected = (
        CONFIGURATIONS
        if not args.only
        else tuple(c for c in CONFIGURATIONS if c.label in set(args.only))
    )
    if not selected:
        print(f"no configuration matched {args.only}")
        return 2

    if args.reselect:
        return reselect_from(args.out)

    benchmarks = {
        target: load_benchmark(
            BENCHMARK, direction=target, split=DEVELOPMENT_SPLIT, limit=args.sentences
        )
        for target in (AMH_TO_GAZ, GAZ_TO_AMH)
    }
    print(
        f"{len(selected)} configurations x 2 directions x {args.sentences} sentences "
        f"= {len(selected) * 2 * args.sentences} translations"
    )

    try:
        session = TranslationSession.load(preparation=CONSERVATIVE, threads=args.threads)
    except ArtifactError as error:
        print(f"blocked: {error}")
        return 1

    results: list[Result] = []
    for configuration in selected:
        for target, benchmark in benchmarks.items():
            result = evaluate(session, configuration, benchmark, target)
            results.append(result)
            print(
                f"  {configuration.label:14s} {target.name}  "
                f"chrF++ {result.chrf_plus:6.2f}  BLEU {result.bleu:5.2f}  "
                f"{result.seconds_per_sentence:.2f}s/sent",
                flush=True,
            )

    payload = {
        "development_split": DEVELOPMENT_SPLIT,
        "devtest_was_read": False,
        "sentences_per_direction": args.sentences,
        "model": session.artifacts.describe(),
        "configurations": [c.describe() for c in selected],
        "results": [r.describe() for r in results],
        "selection": select(results, sentences_per_direction=args.sentences),
        "benchmarks": {t.name: b.describe() for t, b in benchmarks.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    choice = payload["selection"]
    assert isinstance(choice, dict)
    print(
        f"\nselected: {choice['selected']} "
        f"(mean chrF++ {choice['selected_score']}, margin {choice['margin']} over "
        f"{choice['runner_up']}, decisive={choice['decisive']})"
    )
    if choice["why_not_decisive"]:
        print(f"  {choice['why_not_decisive']}")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
