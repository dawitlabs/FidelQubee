"""Paired comparison of two systems on identical examples.

Two independently computed confidence intervals say nothing about whether two
systems differ. Round 05's baseline chrF++ interval on ``amh_Ethi->gaz_Latn``
spans 27.33 to 32.88 over 40 examples; an adapted system scoring 31 would sit
inside it while beating the baseline on 35 of the 40 sentences. The overlap of
marginal intervals and the significance of a difference are different
questions, and only the second is asked here.

Both procedures resample or permute **sentence pairs**, so each draw keeps the
two systems on the same sentences and the sampling noise shared between them
cancels:

- :func:`paired_bootstrap` gives a confidence interval for the *difference* of
  the corpus statistics, recomputed from the resampled multiset each time.
- :func:`paired_randomization` gives a p-value by swapping which system
  produced each sentence, which assumes only exchangeability under the null and
  does not assume the difference is normally distributed.

**Document-level resampling is not performed, because this benchmark carries no
document grouping.** FLORES-200 is built from documents, but
``data/benchmarks/flores200.jsonl`` records ``doc_id`` as ``flores200:dev`` or
``flores200:devtest`` -- two values over 2,009 rows, which is the split, not the
document. Sentence-level resampling of correlated sentences understates the
interval; that limit is reported rather than papered over by inventing groups.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.chrf import CHRF

from fidelqubee.evaluation.metrics import (
    CHRF_CHAR_ORDER,
    CHRF_PLUS_WORD_ORDER,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    MetricError,
)

DEFAULT_TRIALS = 1000

SWAP_PROBABILITY = 0.5
"""Each sentence's two outputs are exchanged with this probability under the
null hypothesis that the systems are interchangeable."""


def _corpus_scorer(metric_name: str, lowercase: bool) -> object:
    if metric_name == "BLEU":
        return BLEU(lowercase=lowercase)
    if metric_name == "chrF++":
        return CHRF(
            word_order=CHRF_PLUS_WORD_ORDER, char_order=CHRF_CHAR_ORDER, lowercase=lowercase
        )
    if metric_name == "chrF":
        return CHRF(word_order=0, char_order=CHRF_CHAR_ORDER, lowercase=lowercase)
    raise MetricError(f"no paired comparison implemented for {metric_name!r}")


def _validate(baseline: Sequence[str], candidate: Sequence[str], references: Sequence[str]) -> None:
    if not baseline:
        raise MetricError("nothing to compare: the system outputs are empty")
    if not len(baseline) == len(candidate) == len(references):
        raise MetricError(
            f"a paired test needs one reference per system output: {len(baseline)} baseline, "
            f"{len(candidate)} candidate, {len(references)} references"
        )


@dataclass(frozen=True, slots=True)
class PairedDifference:
    """The difference between two systems, with its own interval and p-value.

    :param wins: sentences where the candidate's own sentence-level score beats
        the baseline's. A descriptive count, reported because a corpus
        difference of zero made of large wins and large losses means something
        different from one made of no change anywhere. It is *not* the test.
    """

    metric: str
    baseline_score: float
    candidate_score: float
    difference: float
    low: float
    high: float
    level: float
    resamples: int
    trials: int
    p_value: float
    seed: int
    examples: int
    wins: int
    losses: int
    ties: int

    @property
    def significant_at(self) -> float:
        return self.p_value

    @property
    def interval_excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0

    def describe(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "baseline": round(self.baseline_score, 4),
            "candidate": round(self.candidate_score, 4),
            "difference": round(self.difference, 4),
            "paired_bootstrap": {
                "confidence_level": self.level,
                "low": round(self.low, 4),
                "high": round(self.high, 4),
                "resamples": self.resamples,
                "excludes_zero": self.interval_excludes_zero,
                "method": (
                    "Paired sentence-level bootstrap. Each resample draws example indices with "
                    "replacement and recomputes both systems' corpus statistics over the same "
                    "multiset, so the interval is of the difference and not of either score."
                ),
            },
            "approximate_randomization": {
                "p_value": round(self.p_value, 5),
                "trials": self.trials,
                "method": (
                    "Two-sided approximate randomization. Each trial swaps the two systems' "
                    "outputs on a random subset of examples and recomputes the corpus "
                    "difference; p is the share of trials whose absolute difference is at "
                    "least the observed one, with the observed value counted."
                ),
            },
            "sentence_level_counts": {
                "examples": self.examples,
                "candidate_better": self.wins,
                "candidate_worse": self.losses,
                "tied": self.ties,
                "what_this_is": (
                    "descriptive only. A corpus metric is not the mean of sentence scores, "
                    "so these counts do not determine the corpus difference and are not the "
                    "significance test."
                ),
            },
            "seed": self.seed,
        }


def compare(
    baseline: Sequence[str],
    candidate: Sequence[str],
    references: Sequence[str],
    *,
    metric_name: str = "chrF++",
    resamples: int = DEFAULT_RESAMPLES,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    lowercase: bool = False,
) -> PairedDifference:
    """Paired bootstrap interval and randomization p-value in one pass.

    :raises MetricError: on empty or mismatched inputs, or an unsupported metric.
    """
    _validate(baseline, candidate, references)
    scorer = _corpus_scorer(metric_name, lowercase)

    def corpus(outputs: Sequence[str], indices: Sequence[int]) -> float:
        return float(
            scorer.corpus_score(  # type: ignore[attr-defined]
                [outputs[i] for i in indices], [[references[i] for i in indices]]
            ).score
        )

    size = len(baseline)
    everything = range(size)
    baseline_score = corpus(baseline, everything)
    candidate_score = corpus(candidate, everything)
    observed = candidate_score - baseline_score

    rng = random.Random(seed)
    draws = sorted(
        corpus(candidate, picked) - corpus(baseline, picked)
        for picked in ([rng.randrange(size) for _ in range(size)] for _ in range(resamples))
    )
    tail = (1.0 - level) / 2.0
    low = draws[min(len(draws) - 1, int(tail * len(draws)))]
    high = draws[min(len(draws) - 1, int((1.0 - tail) * len(draws)))]

    extreme = 1
    for _ in range(trials):
        swap = [rng.random() < SWAP_PROBABILITY for _ in range(size)]
        left = [candidate[i] if swap[i] else baseline[i] for i in everything]
        right = [baseline[i] if swap[i] else candidate[i] for i in everything]
        if abs(corpus(right, everything) - corpus(left, everything)) >= abs(observed):
            extreme += 1

    sentence = _sentence_counts(baseline, candidate, references, metric_name, lowercase)
    return PairedDifference(
        metric=metric_name,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        difference=observed,
        low=low,
        high=high,
        level=level,
        resamples=resamples,
        trials=trials,
        p_value=extreme / (trials + 1),
        seed=seed,
        examples=size,
        wins=sentence[0],
        losses=sentence[1],
        ties=sentence[2],
    )


def _sentence_counts(
    baseline: Sequence[str],
    candidate: Sequence[str],
    references: Sequence[str],
    metric_name: str,
    lowercase: bool,
) -> tuple[int, int, int]:
    scorer = _corpus_scorer(metric_name, lowercase)
    wins = losses = ties = 0
    for index, reference in enumerate(references):
        wrapped = [[reference]]
        before = float(
            scorer.corpus_score([baseline[index]], wrapped).score  # type: ignore[attr-defined]
        )
        after = float(
            scorer.corpus_score([candidate[index]], wrapped).score  # type: ignore[attr-defined]
        )
        if after > before:
            wins += 1
        elif after < before:
            losses += 1
        else:
            ties += 1
    return wins, losses, ties
