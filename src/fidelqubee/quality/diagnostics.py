"""Corpus-level alignment diagnostics and the per-pair verdict they combine into.

Some defects are invisible in a single pair and obvious across a corpus: a
target sentence serving several different sources, a sentence repeated hundreds
of times, a cluster of near-identical pairs. Those are computed here, over the
whole corpus, and then attached to each pair alongside its own surface signals.

**The verdict is a recommendation to quarantine, never a deletion.** Uncertain
pairs are set aside with the reasons recorded, so a threshold can be revisited
without re-acquiring anything. Deletion would destroy the evidence that the
threshold was wrong.

**None of this is verified translation accuracy.** Until bilingual reviewers
return judgements, the combined score is a ranking signal whose thresholds are
uncalibrated. ``docs/research/semantic-alignment.md`` states what would have to
happen for that to change.

**Signals are split into two tiers because measuring them demoted some.** A
first run over the measured corpus flagged 36.7% of pairs, which is not a
plausible defect rate, and the breakdown showed why: two signals were reporting
their own weaknesses rather than the corpus's. Negation disagreement fired on
25.0% of pairs, with Afaan Oromoo negation detected in 28.0% of them against
3.6% on the Amharic side, driven almost entirely by the token ``hin``; and
direction disagreement fired 931 times in the test split against 8 times in the
training split, which tracks whether the aligner had seen the pair rather than
whether the pair is wrong. Both are now recorded as *observations*: measured,
reported, and excluded from the quarantine decision until a bilingual reviewer
calibrates them. See ``docs/research/semantic-alignment.md`` for the numbers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from fidelqubee.collection.dedup import jaccard, shingles
from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord
from fidelqubee.quality.ibm1 import AlignmentScore, BidirectionalAligner
from fidelqubee.quality.signals import (
    LengthReference,
    entity_signal,
    is_boilerplate_shaped,
    negation_signal,
    numeral_signal,
    punctuation_signal,
)

NEAR_DUPLICATE_THRESHOLD = 0.85
LENGTH_Z_LIMIT = 6.0
"""Robust z-score beyond which a pair's length ratio is called anomalous.

Six median absolute deviations, not three: the corpus's own length distribution
is heavy-tailed because Afaan Oromoo compounds differ from Amharic ones, and a
tighter limit flags correct pairs. Chosen from the measured distribution, and
the measurement is in the Round 03 evidence rather than asserted here.
"""


class Concern(StrEnum):
    """A reason to quarantine a pair. Additive, never exclusive.

    Membership here is earned: each of these either rests on a property a
    translation cannot legitimately violate (a number must survive), or was
    measured to fire at a rate consistent with a real defect.
    """

    LOW_LEXICAL_ALIGNMENT = "low_lexical_alignment"
    LENGTH_ANOMALY = "length_anomaly"
    NUMERAL_MISMATCH = "numeral_mismatch"
    REPEATED_TARGET = "repeated_target"
    BOILERPLATE = "boilerplate"
    CONTRADICTORY_ALIGNMENT = "contradictory_alignment"
    NEAR_DUPLICATE_GROUP = "near_duplicate_group"


class Observation(StrEnum):
    """A measured property that is reported but does not quarantine a pair.

    These are the signals whose own error rate is not yet known, so acting on
    them would remove more correct pairs than wrong ones. They stay in the
    record because a bilingual reviewer can calibrate them, and because a
    reviewer reading a flagged pair benefits from seeing them.
    """

    DIRECTION_DISAGREEMENT = "direction_disagreement"
    ENTITY_DROPPED = "entity_dropped"
    PUNCTUATION_DISAGREEMENT = "punctuation_disagreement"
    NEGATION_DISAGREEMENT = "negation_disagreement"


def _canonical(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True, slots=True)
class CorpusContext:
    """Corpus-wide facts a single pair cannot know about itself."""

    length: LengthReference
    target_use_counts: Mapping[str, int]
    source_use_counts: Mapping[str, int]
    sentence_repeats: Mapping[str, int]
    near_duplicate_group_of: Mapping[str, int]
    near_duplicate_group_sizes: Mapping[int, int]

    @classmethod
    def build(
        cls, records: Sequence[ParallelRecord], *, threshold: float = NEAR_DUPLICATE_THRESHOLD
    ) -> CorpusContext:
        pairs = [(r.text(AMHARIC), r.text(OROMO)) for r in records]
        targets: Counter[str] = Counter(_canonical(om) for _, om in pairs)
        sources: Counter[str] = Counter(_canonical(am) for am, _ in pairs)
        repeats: Counter[str] = Counter()
        for am, om in pairs:
            repeats[_canonical(am)] += 1
            repeats[_canonical(om)] += 1
        groups, sizes = _near_duplicate_groups(records, threshold=threshold)
        return cls(
            length=LengthReference.of(pairs),
            target_use_counts=dict(targets),
            source_use_counts=dict(sources),
            sentence_repeats=dict(repeats),
            near_duplicate_group_of=groups,
            near_duplicate_group_sizes=sizes,
        )

    def describe(self) -> dict[str, object]:
        multi_target = sum(1 for n in self.target_use_counts.values() if n > 1)
        multi_source = sum(1 for n in self.source_use_counts.values() if n > 1)
        clustered = sum(n for n in self.near_duplicate_group_sizes.values() if n > 1)
        return {
            "length_reference": self.length.describe(),
            "distinct_oromo_sentences": len(self.target_use_counts),
            "oromo_sentences_serving_more_than_one_pair": multi_target,
            "distinct_amharic_sentences": len(self.source_use_counts),
            "amharic_sentences_serving_more_than_one_pair": multi_source,
            "near_duplicate_groups": len(self.near_duplicate_group_sizes),
            "records_in_a_near_duplicate_group_larger_than_one": clustered,
            "largest_near_duplicate_group": max(
                self.near_duplicate_group_sizes.values(), default=0
            ),
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        }


def _near_duplicate_groups(
    records: Sequence[ParallelRecord], *, threshold: float, bucket_shingles: int = 2
) -> tuple[dict[str, int], dict[int, int]]:
    """Assign each record a near-duplicate group id, blocked by leading shingles.

    Transitive closure within a block, so a chain of pairwise-similar pairs ends
    up in one group. Blocking bounds the cost and bounds the recall with it,
    which is why the threshold travels with the count everywhere it is reported.
    """
    signatures = [(r.pair_id, shingles(r.text(AMHARIC))) for r in records]
    buckets: defaultdict[str, list[int]] = defaultdict(list)
    for index, (_, signature) in enumerate(signatures):
        for key in sorted(signature)[:bucket_shingles] or [""]:
            buckets[key].append(index)

    parent = list(range(len(signatures)))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for members in buckets.values():
        for position, left in enumerate(members):
            for right in members[position + 1 :]:
                if jaccard(signatures[left][1], signatures[right][1]) >= threshold:
                    a, b = find(left), find(right)
                    if a != b:
                        parent[b] = a

    group_of: dict[str, int] = {}
    sizes: Counter[int] = Counter()
    for index, (pair_id, _) in enumerate(signatures):
        root = find(index)
        group_of[pair_id] = root
        sizes[root] += 1
    return group_of, dict(sizes)


@dataclass(frozen=True, slots=True)
class PairDiagnostics:
    """Every signal for one pair, plus the concerns they raise.

    ``concerns`` is a list because a pair can be wrong in several ways at once,
    and because collapsing them would lose the one piece of information a
    reviewer needs: what to look at.
    """

    pair_id: str
    dataset: str
    split: str
    alignment: AlignmentScore
    length_ratio: float
    length_z: float
    numerals_match: bool
    entity_overlap: float
    entity_comparable: bool
    punctuation_agrees: bool
    negation_agrees: bool
    target_shared_by: int
    source_shared_by: int
    boilerplate: bool
    near_duplicate_group_size: int
    concerns: tuple[Concern, ...]
    observations: tuple[Observation, ...]

    @property
    def quarantine_recommended(self) -> bool:
        """Only a :class:`Concern` quarantines. Observations never do."""
        return bool(self.concerns)

    def describe(self) -> dict[str, object]:
        return {
            "pair_id": self.pair_id,
            "dataset": self.dataset,
            "split": self.split,
            "alignment": self.alignment.describe(),
            "length_ratio": round(self.length_ratio, 4),
            "length_robust_z": round(self.length_z, 4),
            "numerals_match": self.numerals_match,
            "entity_overlap": round(self.entity_overlap, 4),
            "entity_comparable": self.entity_comparable,
            "punctuation_agrees": self.punctuation_agrees,
            "negation_agrees": self.negation_agrees,
            "oromo_side_shared_by_pairs": self.target_shared_by,
            "amharic_side_shared_by_pairs": self.source_shared_by,
            "boilerplate_shaped": self.boilerplate,
            "near_duplicate_group_size": self.near_duplicate_group_size,
            "concerns": [c.value for c in self.concerns],
            "observations": [o.value for o in self.observations],
            "quarantine_recommended": self.quarantine_recommended,
        }


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Where each signal starts raising a concern.

    **Provisional.** No bilingual reviewer has calibrated any of these. The
    lexical cut-off is set from the measured score distribution rather than from
    a judgement about correctness, which is why it is expressed as a percentile
    of the corpus rather than an absolute number.
    """

    lexical_percentile: float = 0.02
    direction_percentile: float = 0.02
    length_z: float = LENGTH_Z_LIMIT
    near_duplicate_group: int = 3
    target_shared_by: int = 2

    def describe(self) -> dict[str, float | int | bool | str]:
        return {
            "lexical_score_percentile_flagged": self.lexical_percentile,
            "direction_disagreement_percentile_observed": self.direction_percentile,
            "percentiles_computed": "within each split, never corpus-wide",
            "length_robust_z_limit": self.length_z,
            "near_duplicate_group_size_limit": self.near_duplicate_group,
            "oromo_side_shared_by_pairs_limit": self.target_shared_by,
            "calibrated_against_human_judgement": False,
        }


def diagnose(
    records: Sequence[ParallelRecord],
    aligner: BidirectionalAligner,
    context: CorpusContext,
    *,
    thresholds: Thresholds | None = None,
) -> list[PairDiagnostics]:
    """Score and diagnose every record, with the data-driven cut-offs set per split.

    Two passes: the first collects scores so the percentile cut-offs can be read
    off the data, the second raises concerns against them.

    **The cut-offs are computed within each split, not across the corpus.** The
    aligner is fitted on the training split, so its scores are systematically
    higher there and its two directions agree more closely. A corpus-wide
    percentile therefore flags held-out pairs almost exclusively, and measures
    split membership rather than alignment quality: on the measured corpus, a
    corpus-wide direction-disagreement limit fired 931 times in the test split
    against 8 times in the training split. Per-split percentiles ask the only
    question the model can answer, which is whether a pair is unusual *among
    pairs the model stands in the same relation to*.
    """
    limits = thresholds or Thresholds()
    scored = [
        (record, aligner.score(record.text(AMHARIC), record.text(OROMO))) for record in records
    ]
    lexical_cut = _percentile_by_split(
        scored, lambda score: score.symmetric, limits.lexical_percentile, highest=False
    )
    direction_cut = _percentile_by_split(
        scored, lambda score: score.disagreement, limits.direction_percentile, highest=True
    )
    return [
        _diagnose_one(
            record,
            score,
            context,
            limits,
            lexical_cut=lexical_cut[record.split.value],
            direction_cut=direction_cut[record.split.value],
        )
        for record, score in scored
    ]


def _percentile_by_split(
    scored: Sequence[tuple[ParallelRecord, AlignmentScore]],
    value: Callable[[AlignmentScore], float],
    fraction: float,
    *,
    highest: bool,
) -> dict[str, float]:
    """The cut-off for each split independently.

    :param highest: ``True`` to cut the top ``fraction`` of values, ``False`` to
        cut the bottom. A single ``fraction`` with an explicit direction, rather
        than two separate percentile fields, so the two cannot drift apart.
    """
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for record, score in scored:
        grouped[record.split.value].append(value(score))
    cuts: dict[str, float] = {}
    for split, values in grouped.items():
        values.sort(reverse=highest)
        index = min(len(values) - 1, int(fraction * len(values)))
        cuts[split] = values[index]
    return cuts


def _diagnose_one(
    record: ParallelRecord,
    score: AlignmentScore,
    context: CorpusContext,
    limits: Thresholds,
    *,
    lexical_cut: float,
    direction_cut: float,
) -> PairDiagnostics:
    """Raise every concern and observation one pair earns."""
    amharic, oromo = record.text(AMHARIC), record.text(OROMO)
    length = context.length.signal(amharic, oromo)
    numerals = numeral_signal(amharic, oromo)
    entities = entity_signal(amharic, oromo)
    punctuation = punctuation_signal(amharic, oromo)
    negation = negation_signal(amharic, oromo)
    target_uses = context.target_use_counts.get(_canonical(oromo), 1)
    source_uses = context.source_use_counts.get(_canonical(amharic), 1)
    group = context.near_duplicate_group_of.get(record.pair_id, -1)
    group_size = context.near_duplicate_group_sizes.get(group, 1)
    boilerplate = is_boilerplate_shaped(amharic) or is_boilerplate_shaped(oromo)

    concerns: list[Concern] = []
    if score.symmetric <= lexical_cut:
        concerns.append(Concern.LOW_LEXICAL_ALIGNMENT)
    if abs(length.token_ratio_z) > limits.length_z:
        concerns.append(Concern.LENGTH_ANOMALY)
    if not numerals.matched:
        concerns.append(Concern.NUMERAL_MISMATCH)
    if target_uses >= limits.target_shared_by:
        concerns.append(Concern.REPEATED_TARGET)
        if source_uses == 1:
            concerns.append(Concern.CONTRADICTORY_ALIGNMENT)
    if boilerplate:
        concerns.append(Concern.BOILERPLATE)
    if group_size >= limits.near_duplicate_group:
        concerns.append(Concern.NEAR_DUPLICATE_GROUP)

    observations: list[Observation] = []
    if score.disagreement >= direction_cut:
        observations.append(Observation.DIRECTION_DISAGREEMENT)
    if entities.comparable and entities.only_in_amharic:
        observations.append(Observation.ENTITY_DROPPED)
    if not (punctuation.question_agrees and punctuation.termination_agrees):
        observations.append(Observation.PUNCTUATION_DISAGREEMENT)
    if not negation.agrees:
        observations.append(Observation.NEGATION_DISAGREEMENT)

    return PairDiagnostics(
        pair_id=record.pair_id,
        dataset=record.dataset,
        split=record.split.value,
        alignment=score,
        length_ratio=length.token_ratio,
        length_z=length.token_ratio_z,
        numerals_match=numerals.matched,
        entity_overlap=entities.overlap,
        entity_comparable=entities.comparable,
        punctuation_agrees=punctuation.question_agrees and punctuation.termination_agrees,
        negation_agrees=negation.agrees,
        target_shared_by=target_uses,
        source_shared_by=source_uses,
        boilerplate=boilerplate,
        near_duplicate_group_size=group_size,
        concerns=tuple(concerns),
        observations=tuple(observations),
    )


def summarize(diagnostics: Sequence[PairDiagnostics]) -> dict[str, object]:
    """Concern and observation counts overall, per dataset and per split.

    Reported per split because a corpus-wide total can hide a defect
    concentrated in one of them, which is the lesson of Round 02's corpus-wide
    "79% religious" against a training split measured at 92.5%.
    """
    concerns: Counter[str] = Counter()
    observations: Counter[str] = Counter()
    per_dataset: defaultdict[str, Counter[str]] = defaultdict(Counter)
    per_split: defaultdict[str, Counter[str]] = defaultdict(Counter)
    observed_by_split: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for item in diagnostics:
        for concern in item.concerns:
            concerns[concern.value] += 1
            per_dataset[item.dataset][concern.value] += 1
            per_split[item.split][concern.value] += 1
        for observation in item.observations:
            observations[observation.value] += 1
            observed_by_split[item.split][observation.value] += 1
    flagged = sum(1 for d in diagnostics if d.quarantine_recommended)
    return {
        "pairs_diagnosed": len(diagnostics),
        "pairs_with_at_least_one_concern": flagged,
        "fraction_flagged": round(flagged / len(diagnostics), 4) if diagnostics else 0.0,
        "concern_totals": dict(concerns.most_common()),
        "observation_totals": dict(observations.most_common()),
        "observations_do_not_quarantine": True,
        "concerns_by_dataset": {
            dataset: dict(counts.most_common()) for dataset, counts in sorted(per_dataset.items())
        },
        "concerns_by_split": {
            split: dict(counts.most_common()) for split, counts in sorted(per_split.items())
        },
        "observations_by_split": {
            split: dict(counts.most_common()) for split, counts in sorted(observed_by_split.items())
        },
        "concerns_per_pair_histogram": dict(
            sorted(Counter(len(d.concerns) for d in diagnostics).items())
        ),
    }
