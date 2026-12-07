"""Candidate training-set variants over one corpus, as manifests rather than copies.

A variant is a selection of ``pair_id`` values plus a sampling weight for each,
resolved against the single accepted corpus. It is not a separate dataset: the
records, their provenance, their splits and their identifiers are shared, and
nothing here copies, duplicates or rewrites a pair. Four variants therefore cost
four lists of identifiers, and a pair that appears in all four is demonstrably
the same pair in all four.

**Weights express exposure, duplication is not used.** Balancing a domain by
writing its rows out twice inflates the corpus, breaks every count, and makes
deduplication claims false. A weight of 3.0 says the sampler should draw that
example about three times per epoch; the pair is still one pair with one
identifier. Both numbers are reported for every variant, because they answer
different questions: unique pairs is how much text there is, and effective
exposure is what the model actually sees.

**The variants exist to be chosen between before training, not after.** The test
split plays no part in building or ranking them, and selecting among them on
test results would make the test split a training signal. That ordering is the
point of preparing them now.

Why they are needed at all is measured, not assumed. The corpus is 79.03%
religious overall, which is the figure Round 02 reported, and that figure hides
the distribution that matters::

    split        religious   public health
    train          92.51%     7.49%   (10,113 / 819)
    validation     99.47%     0.53%   (566 / 3)
    test           20.91%    79.09%   (572 / 2,163)

Training is near-uniform religious text and the test split is predominantly
COVID-19 public-health text, so a score on it measures domain transfer rather
than translation quality on the training distribution. The cause is sound and
deliberate: TICO-19's 2,044 official test rows are reserved into our test split
by construction, while the training pool is dominated by 11,251 AAU religious
records. The protocol is right and the consequence still has to be managed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from fidelqubee.collection.schema import ParallelRecord, Split

TEMPERATURE = 5.0
"""Resampling temperature for the domain-balanced variant.

Weight is proportional to ``p ** (1 / TEMPERATURE)``, the standard temperature
resampling used for unbalanced multilingual and multi-domain training. At
``T = 1`` nothing changes; as ``T`` rises the distribution flattens toward
uniform. 5.0 is chosen so the smaller domain is lifted substantially without
any example being drawn an implausible number of times per epoch, and the
resulting exposure is reported rather than assumed.
"""

MAX_WEIGHT = 12.0
"""Ceiling on any single example's weight.

Full balance between this corpus's two training domains needs 12.35x on the
public-health side, which would show each of its 819 pairs a dozen times an
epoch and overfit them long before the religious majority was learned. The
ceiling makes that limit explicit instead of letting the arithmetic produce it
silently.

Applied **after** the weights are normalized so the lightest domain sits at 1.0.
Capping first and normalizing afterwards divides by the lightest weight, which
can lift a capped weight back above its own ceiling: a ceiling of 3.0 produced a
weight of 4.44 until a test asked.
"""


class VariantName(StrEnum):
    NATURAL = "A_natural"
    DOMAIN_BALANCED = "B_domain_balanced"
    HIGH_CONFIDENCE = "C_high_confidence"
    NON_RELIGIOUS = "D_non_religious"


@dataclass(frozen=True, slots=True)
class Member:
    """One pair's membership in a variant."""

    pair_id: str
    split: str
    domain: str
    dataset: str
    weight: float


@dataclass(frozen=True, slots=True)
class DomainExposure:
    """What a domain contributes to a variant, by text and by exposure."""

    domain: str
    unique_pairs: int
    unique_share: float
    effective_exposure: float
    exposure_share: float
    mean_weight: float

    def describe(self) -> dict[str, object]:
        return {
            "domain": self.domain,
            "unique_pairs": self.unique_pairs,
            "unique_share": round(self.unique_share, 4),
            "effective_exposure": round(self.effective_exposure, 1),
            "exposure_share": round(self.exposure_share, 4),
            "mean_weight": round(self.mean_weight, 3),
        }


@dataclass(frozen=True, slots=True)
class Variant:
    """A candidate training set, described entirely by identifiers and weights."""

    name: str
    rationale: str
    members: tuple[Member, ...]
    excluded_pairs: int
    exclusion_reason: str
    viable_for_training: bool
    viability_note: str

    @property
    def train(self) -> tuple[Member, ...]:
        return tuple(m for m in self.members if m.split == Split.TRAIN.value)

    @property
    def unique_train_pairs(self) -> int:
        return len(self.train)

    @property
    def effective_train_exposure(self) -> float:
        return sum(m.weight for m in self.train)

    def domain_exposure(self) -> tuple[DomainExposure, ...]:
        """Per-domain contribution to the training portion, text against exposure."""
        train = self.train
        total_pairs = len(train)
        total_exposure = sum(m.weight for m in train)
        domains = sorted({m.domain for m in train})
        rows: list[DomainExposure] = []
        for domain in domains:
            selected = [m for m in train if m.domain == domain]
            exposure = sum(m.weight for m in selected)
            rows.append(
                DomainExposure(
                    domain=domain,
                    unique_pairs=len(selected),
                    unique_share=len(selected) / total_pairs if total_pairs else 0.0,
                    effective_exposure=exposure,
                    exposure_share=exposure / total_exposure if total_exposure else 0.0,
                    mean_weight=exposure / len(selected) if selected else 0.0,
                )
            )
        return tuple(sorted(rows, key=lambda row: -row.unique_pairs))

    def split_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for member in self.members:
            counts[member.split] = counts.get(member.split, 0) + 1
        return dict(sorted(counts.items()))

    def manifest(self) -> list[dict[str, object]]:
        """The variant as rows of identifiers, which is all a variant ever is."""
        return [
            {
                "pair_id": m.pair_id,
                "split": m.split,
                "domain": m.domain,
                "dataset": m.dataset,
                "weight": round(m.weight, 6),
            }
            for m in self.members
        ]

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "rationale": self.rationale,
            "unique_pairs": len(self.members),
            "unique_train_pairs": self.unique_train_pairs,
            "effective_train_exposure": round(self.effective_train_exposure, 1),
            "exposure_to_unique_ratio": (
                round(self.effective_train_exposure / self.unique_train_pairs, 3)
                if self.unique_train_pairs
                else 0.0
            ),
            "split_counts": self.split_counts(),
            "excluded_pairs": self.excluded_pairs,
            "exclusion_reason": self.exclusion_reason,
            "viable_for_training": self.viable_for_training,
            "viability_note": self.viability_note,
            "train_domain_exposure": [row.describe() for row in self.domain_exposure()],
            "duplication_used": False,
            "max_weight": max((m.weight for m in self.members), default=0.0),
        }


def _member(record: ParallelRecord, weight: float) -> Member:
    return Member(
        pair_id=record.pair_id,
        split=record.split.value,
        domain=record.domain,
        dataset=record.dataset,
        weight=weight,
    )


def _temperature_weights(
    records: Sequence[ParallelRecord], *, temperature: float, max_weight: float
) -> dict[str, float]:
    """Per-domain weights that flatten the training distribution.

    Computed from the training portion only. Held-out records keep weight 1.0,
    because reweighting an evaluation set would change what the metric measures.
    """
    train = [r for r in records if r.split is Split.TRAIN]
    if not train:
        return {}
    counts: dict[str, int] = {}
    for record in train:
        counts[record.domain] = counts.get(record.domain, 0) + 1
    total = len(train)
    smoothed = {domain: (count / total) ** (1.0 / temperature) for domain, count in counts.items()}
    mass = sum(smoothed.values())
    target = {domain: value / mass for domain, value in smoothed.items()}
    raw = {domain: target[domain] / (counts[domain] / total) for domain in counts}
    lightest = min(raw.values())
    return {domain: min(weight / lightest, max_weight) for domain, weight in raw.items()}


def natural(records: Sequence[ParallelRecord]) -> Variant:
    """Variant A: every accepted pair, unweighted. The corpus as it is."""
    return Variant(
        name=VariantName.NATURAL.value,
        rationale=(
            "The corpus as acquired and split, every pair at weight 1.0. The "
            "baseline the other three are differences from, and the only variant "
            "whose training distribution matches the corpus it was measured on."
        ),
        members=tuple(_member(record, 1.0) for record in records),
        excluded_pairs=0,
        exclusion_reason="none",
        viable_for_training=True,
        viability_note=(
            "Viable. Trains on 92.51% religious text and is evaluated on a test "
            "split that is 79.09% public health, so its test score is a "
            "domain-transfer measurement."
        ),
    )


def domain_balanced(
    records: Sequence[ParallelRecord],
    *,
    temperature: float = TEMPERATURE,
    max_weight: float = MAX_WEIGHT,
) -> Variant:
    """Variant B: every pair kept, training exposure flattened across domains."""
    weights = _temperature_weights(records, temperature=temperature, max_weight=max_weight)
    members = tuple(
        _member(record, weights.get(record.domain, 1.0) if record.split is Split.TRAIN else 1.0)
        for record in records
    )
    return Variant(
        name=VariantName.DOMAIN_BALANCED.value,
        rationale=(
            f"Temperature resampling at T={temperature} over training domains, "
            f"weights capped at {max_weight}x. No pair is removed and no pair is "
            "copied: the public-health minority is drawn more often rather than "
            "written out more times. Held-out records keep weight 1.0, because "
            "reweighting an evaluation set changes what the metric measures."
        ),
        members=members,
        excluded_pairs=0,
        exclusion_reason="none",
        viable_for_training=True,
        viability_note=(
            "Viable, with the caveat that lifting 819 public-health pairs toward "
            "parity with 10,113 religious ones means revisiting a small set often. "
            "Whether that helps or overfits is an empirical question for a later "
            "round and is not claimed here."
        ),
    )


def high_confidence(records: Sequence[ParallelRecord], quarantined: Iterable[str]) -> Variant:
    """Variant C: variant A minus the pairs the alignment diagnostics flagged."""
    flagged = frozenset(quarantined)
    kept = [record for record in records if record.pair_id not in flagged]
    removed = len(records) - len(kept)
    return Variant(
        name=VariantName.HIGH_CONFIDENCE.value,
        rationale=(
            "Variant A minus every pair raising an alignment concern: low lexical "
            "alignment, length anomaly, numeral mismatch, repeated target, "
            "boilerplate, contradictory alignment or a near-duplicate group. The "
            "thresholds behind those concerns are percentile cut-offs that no "
            "bilingual reviewer has calibrated, so this variant is a ranking "
            "signal made into a filter, not a verified-quality subset."
        ),
        members=tuple(_member(record, 1.0) for record in kept),
        excluded_pairs=removed,
        exclusion_reason=(
            "at least one alignment concern from the Phase D diagnostics; the pairs "
            "are quarantined in the manifest, not deleted from the corpus"
        ),
        viable_for_training=True,
        viability_note=(
            "Viable. Removes a small fraction of the corpus and inherits variant "
            "A's domain skew unchanged."
        ),
    )


def non_religious(records: Sequence[ParallelRecord]) -> Variant:
    """Variant D: the non-religious portion, which is TICO-19 alone.

    Kept despite not being trainable, because the number is the argument for
    Phase C's domain expansion: the ceiling on non-religious training data in
    this corpus is 819 pairs, and that is worth stating as a measurement.
    """
    kept = [record for record in records if record.domain != "religious"]
    train = sum(1 for record in kept if record.split is Split.TRAIN)
    return Variant(
        name=VariantName.NON_RELIGIOUS.value,
        rationale=(
            "Every pair from a non-religious source. In this corpus that is "
            "TICO-19 and nothing else, so the variant is single-source and "
            "single-domain public health rather than general-domain text."
        ),
        members=tuple(_member(record, 1.0) for record in kept),
        excluded_pairs=len(records) - len(kept),
        exclusion_reason="domain == religious",
        viable_for_training=False,
        viability_note=(
            f"Not viable as a training set: only {train} of its pairs are in the "
            "training split, because 2,044 of TICO-19's records are the reserved "
            "official test rows and cannot be trained on. The remainder cannot "
            "support fine-tuning a 600M-parameter model, and re-splitting to "
            "enlarge it would destroy the benchmark protection that put those rows "
            "in test. Reported as the measured ceiling on non-religious data, "
            "which is the quantified case for domain expansion."
        ),
    )


def build_all(records: Sequence[ParallelRecord], quarantined: Iterable[str]) -> tuple[Variant, ...]:
    """All four variants over one corpus, sharing identifiers and provenance."""
    flagged = tuple(quarantined)
    return (
        natural(records),
        domain_balanced(records),
        high_confidence(records, flagged),
        non_religious(records),
    )


def shared_identifier_check(variants: Sequence[Variant]) -> dict[str, object]:
    """Prove the variants are views of one corpus, not four datasets.

    Every variant's members must be a subset of variant A's, and a pair_id
    appearing in two variants must carry the same split, domain and dataset in
    both. A failure here means a variant invented or altered a record.
    """
    base = {m.pair_id: m for m in variants[0].members}
    conflicts: list[dict[str, object]] = []
    outside: list[str] = []
    for variant in variants[1:]:
        for member in variant.members:
            reference = base.get(member.pair_id)
            if reference is None:
                outside.append(member.pair_id)
                continue
            if (member.split, member.domain, member.dataset) != (
                reference.split,
                reference.domain,
                reference.dataset,
            ):
                conflicts.append({"variant": variant.name, "pair_id": member.pair_id})
    return {
        "base_variant": variants[0].name,
        "base_pairs": len(base),
        "pairs_not_in_the_base_corpus": sorted(set(outside)),
        "records_disagreeing_with_the_base": conflicts[:10],
        "all_variants_are_views_of_one_corpus": not outside and not conflicts,
    }


def selection_policy() -> Mapping[str, object]:
    """How a variant may and may not be chosen. Recorded before training starts."""
    return {
        "chosen_variant": None,
        "chosen_on": "nothing yet; no translation model has been trained",
        "may_select_on_test_split": False,
        "may_select_on_flores200_dev": False,
        "may_select_on_validation_split": True,
        "validation_split_caveat": (
            "The validation split is 99.47% religious, 566 of 569 records, with 3 "
            "public-health records. Selecting on it is selecting for religious-domain "
            "performance, whichever variant is in use. For a domain-balanced "
            "comparison a stratified selection set should be carved out of the "
            "training pool, never from the test split or a reserved benchmark, and "
            "that change must be recorded before any training run."
        ),
        "rule": (
            "Variants are compared on the validation split or on a selection set "
            "taken from training data. The test split is read once, after the "
            "variant and the model are fixed."
        ),
    }
