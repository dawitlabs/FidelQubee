"""Corpus-level BLEU, chrF++ and optional spBLEU, with their full signatures.

**Corpus-level means corpus-level.** The average of per-sentence BLEU scores is
a different and systematically different number from corpus BLEU, which pools
n-gram counts across the whole test set before computing the geometric mean.
:func:`score` never averages sentence scores, :func:`bootstrap` recomputes the
corpus statistic on each resample rather than resampling sentence scores, and
there is no function here that returns a sentence-level BLEU at all.

**chrF and chrF++ are not the same metric.** chrF++ adds word n-grams to
character n-grams; SacreBLEU spells the difference ``nw:2`` versus ``nw:0`` in
its signature, and a result reported as "chrF++" with ``nw:0`` in its signature
is chrF. Both are computed here, deliberately, so the signature distinction is
visible in the output rather than asserted in prose.

**Signatures are read after scoring, not before.** ``get_signature()`` raises
``ValueError: Number of references unknown`` until the metric has seen data,
because the reference count is part of the signature. A signature captured from
a fresh metric object would therefore be impossible to obtain, which is a useful
property: every signature here provably describes a computation that ran.

**spBLEU** is BLEU under the FLORES-200 SentencePiece tokenizer, which SacreBLEU
exposes as ``tokenize="flores200"`` and downloads on first use. It is reported
as its own metric and never merged with ``tok:13a`` BLEU; if the tokenizer is
unavailable the result is absent rather than substituted.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import sacrebleu
from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.chrf import CHRF

CHRF_PLUS_WORD_ORDER = 2
"""What makes chrF++ chrF++. Appears as ``nw:2`` in the signature."""

CHRF_CHAR_ORDER = 6
SPBLEU_TOKENIZER = "flores200"
DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 20_051_208


class MetricError(RuntimeError):
    """Hypotheses and references cannot be scored against each other."""


@dataclass(frozen=True, slots=True)
class Metric:
    """One corpus-level score, with the signature that identifies how it was got.

    :param signature: SacreBLEU's own signature string. Two scores are
        comparable only if these match; a published number quoted without one is
        not comparable to anything.
    :param detail: metric-specific internals, such as BLEU's per-order
        precisions and brevity penalty, which say whether a low score came from
        bad n-grams or from short output.
    """

    name: str
    score: float
    signature: str
    detail: dict[str, object]

    def describe(self) -> dict[str, object]:
        return {
            "metric": self.name,
            "score": round(self.score, 4),
            "signature": self.signature,
            **self.detail,
        }


@dataclass(frozen=True, slots=True)
class Interval:
    """A bootstrap confidence interval over the corpus statistic."""

    metric: str
    point: float
    low: float
    high: float
    resamples: int
    seed: int
    level: float

    def describe(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "point_estimate": round(self.point, 4),
            "confidence_level": self.level,
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "resamples": self.resamples,
            "seed": self.seed,
            "method": (
                "Sentence-level bootstrap resampling with replacement. The corpus "
                "statistic is recomputed from pooled counts on every resample; "
                "sentence scores are never averaged."
            ),
        }


@dataclass(frozen=True, slots=True)
class Scores:
    """Every metric for one direction on one benchmark, plus what was scored."""

    direction: str
    benchmark: str
    split: str
    hypotheses: int
    references: int
    metrics: tuple[Metric, ...]
    intervals: tuple[Interval, ...] = ()

    def by_name(self, name: str) -> Metric:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(f"{name} was not computed; have {[m.name for m in self.metrics]}")

    def describe(self) -> dict[str, object]:
        return {
            "direction": self.direction,
            "benchmark": self.benchmark,
            "official_split": self.split,
            "hypotheses_scored": self.hypotheses,
            "references_per_hypothesis": self.references,
            "sacrebleu_version": sacrebleu.__version__,
            "metrics": [m.describe() for m in self.metrics],
            "confidence_intervals": [i.describe() for i in self.intervals],
        }


def _validate(hypotheses: Sequence[str], references: Sequence[str]) -> None:
    if not hypotheses:
        raise MetricError("nothing to score: no hypotheses")
    if len(hypotheses) != len(references):
        raise MetricError(
            f"{len(hypotheses)} hypotheses against {len(references)} references. A "
            "metric computed over mismatched lists scores whichever pairs happen to "
            "line up."
        )
    empty = [i for i, ref in enumerate(references) if not ref.strip()]
    if empty:
        raise MetricError(f"references at {empty} are empty, so they cannot be matched")


def _bleu_detail(metric: BLEU, result: object) -> dict[str, object]:
    del metric
    precisions = getattr(result, "precisions", None)
    return {
        "precisions": [round(p, 4) for p in precisions] if precisions else None,
        "brevity_penalty": round(float(getattr(result, "bp", 0.0)), 4),
        "hypothesis_length": int(getattr(result, "sys_len", 0)),
        "reference_length": int(getattr(result, "ref_len", 0)),
        "length_ratio": round(float(getattr(result, "ratio", 0.0)), 4),
    }


def score(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    direction: str,
    benchmark: str,
    split: str,
    lowercase: bool = False,
    include_spbleu: bool = True,
) -> Scores:
    """Compute BLEU, chrF++ and chrF, plus spBLEU when its tokenizer is available.

    :param lowercase: case-insensitive scoring. Off by default, and recorded in
        every signature as ``case:mixed`` or ``case:lc`` so the choice cannot be
        lost between the computation and the table.
    :param include_spbleu: attempt FLORES-200 spBLEU. Absent from the result
        rather than substituted if the tokenizer cannot be loaded, because a
        ``tok:13a`` number presented as spBLEU is a wrong number.
    :raises MetricError: on empty, mismatched or unusable inputs.
    """
    _validate(hypotheses, references)
    wrapped = [list(references)]
    metrics: list[Metric] = []

    bleu = BLEU(lowercase=lowercase)
    result = bleu.corpus_score(list(hypotheses), wrapped)
    metrics.append(
        Metric(
            "BLEU", float(result.score), bleu.get_signature().format(), _bleu_detail(bleu, result)
        )
    )

    plus = CHRF(word_order=CHRF_PLUS_WORD_ORDER, char_order=CHRF_CHAR_ORDER, lowercase=lowercase)
    plus_result = plus.corpus_score(list(hypotheses), wrapped)
    metrics.append(
        Metric(
            "chrF++",
            float(plus_result.score),
            plus.get_signature().format(),
            {"char_order": CHRF_CHAR_ORDER, "word_order": CHRF_PLUS_WORD_ORDER},
        )
    )

    plain = CHRF(word_order=0, char_order=CHRF_CHAR_ORDER, lowercase=lowercase)
    plain_result = plain.corpus_score(list(hypotheses), wrapped)
    metrics.append(
        Metric(
            "chrF",
            float(plain_result.score),
            plain.get_signature().format(),
            {"char_order": CHRF_CHAR_ORDER, "word_order": 0},
        )
    )

    if include_spbleu:
        spbleu = _spbleu(hypotheses, wrapped, lowercase=lowercase)
        if spbleu is not None:
            metrics.append(spbleu)

    return Scores(
        direction=direction,
        benchmark=benchmark,
        split=split,
        hypotheses=len(hypotheses),
        references=1,
        metrics=tuple(metrics),
    )


def _spbleu(
    hypotheses: Sequence[str], wrapped: Sequence[Sequence[str]], *, lowercase: bool
) -> Metric | None:
    """BLEU under the FLORES-200 SentencePiece tokenizer, or nothing.

    The tokenizer model is fetched on first use. A failure here is reported as
    an absent metric by the caller rather than raised, because spBLEU is
    optional in this round's protocol and BLEU and chrF++ are not.
    """
    try:
        metric = BLEU(lowercase=lowercase, tokenize=SPBLEU_TOKENIZER)
        result = metric.corpus_score(list(hypotheses), [list(r) for r in wrapped])
    except (OSError, ValueError, RuntimeError):
        return None
    return Metric(
        "spBLEU",
        float(result.score),
        metric.get_signature().format(),
        {
            "tokenizer": SPBLEU_TOKENIZER,
            "not_comparable_to": "BLEU with tok:13a",
            **_bleu_detail(metric, result),
        },
    )


def bootstrap(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    metric_name: str = "chrF++",
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
    lowercase: bool = False,
) -> Interval:
    """Bootstrap a confidence interval by recomputing the corpus statistic.

    Each resample draws ``len(hypotheses)`` sentence indices with replacement and
    recomputes the corpus metric over that multiset. Resampling *sentence
    scores* instead would be cheaper and would answer a different question.

    :param seed: fixed so the interval is reproducible. A confidence interval
        that moves between runs of the same data cannot be checked.
    :raises MetricError: for an unsupported metric name or unusable inputs.
    """
    _validate(hypotheses, references)
    if not 0 < level < 1:
        raise MetricError(f"confidence level {level} is not in (0, 1)")

    def corpus(indices: Sequence[int]) -> float:
        hyp = [hypotheses[i] for i in indices]
        ref = [[references[i] for i in indices]]
        if metric_name == "BLEU":
            return float(BLEU(lowercase=lowercase).corpus_score(hyp, ref).score)
        if metric_name == "chrF++":
            return float(
                CHRF(word_order=CHRF_PLUS_WORD_ORDER, lowercase=lowercase)
                .corpus_score(hyp, ref)
                .score
            )
        if metric_name == "chrF":
            return float(CHRF(word_order=0, lowercase=lowercase).corpus_score(hyp, ref).score)
        raise MetricError(f"no bootstrap implemented for {metric_name!r}")

    size = len(hypotheses)
    point = corpus(range(size))
    rng = random.Random(seed)
    draws = sorted(corpus([rng.randrange(size) for _ in range(size)]) for _ in range(resamples))
    tail = (1.0 - level) / 2.0
    low = draws[min(len(draws) - 1, int(tail * len(draws)))]
    high = draws[min(len(draws) - 1, int((1.0 - tail) * len(draws)))]
    return Interval(
        metric=metric_name,
        point=point,
        low=low,
        high=high,
        resamples=resamples,
        seed=seed,
        level=level,
    )
