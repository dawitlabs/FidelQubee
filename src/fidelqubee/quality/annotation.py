"""The human annotation programme: rubric, sampling frames, and agreement.

Everything measured in Phases D, E and F is a statistical signal. Lexical
alignment ranks pairs, language identification scores scripts, normalization
counts collisions, and not one of them can say whether a sentence means what its
translation says it means. Only a bilingual reader can, and that is why the
human-validation blocker stays open until one has read these rows.

**This module produces worksheets and arithmetic, never judgements.** No
function here writes a score into a judgement field, and none infers one from an
automatic flag. A model-generated opinion about semantic equivalence entered
into a reviewer column would be indistinguishable from a native speaker's and
would silently invalidate every number computed from it, so the loader refuses
rows whose reviewer identifier is not a declared human reviewer.

**The two frames stay separate, and that separation is the point.** The random
frame is a probability sample, so a defect rate measured on it estimates the
corpus's defect rate. The difficult frame deliberately over-samples the pairs
most likely to be wrong, so a defect rate measured on it estimates nothing at
all. Pooling them produces a number that looks like the first and behaves like
the second. They are drawn, written and analysed apart.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from fidelqubee.collection.sampling import length_band
from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord

SEED = "fidelqubee-round-03-annotation"
CONFIDENT_LID = 0.90
"""Below this, a language-identification score counts as uncertain for sampling."""

REVIEWERS_REQUIRED = 2
"""Two independent readings, because one reading has nothing to be checked against."""


class Frame(StrEnum):
    RANDOM = "random"
    DIFFICULT = "difficult"


class Scale(StrEnum):
    """Which kind of agreement arithmetic a field admits."""

    ORDINAL = "ordinal"
    CATEGORICAL = "categorical"
    FREE_TEXT = "free_text"


@dataclass(frozen=True, slots=True)
class Field:
    """One annotation field, with every level defined.

    A rubric level without a definition is not a rubric: two reviewers will read
    "3" differently and their disagreement will be measured as a property of the
    corpus instead of as a property of the instructions.
    """

    name: str
    question: str
    scale: Scale
    levels: tuple[tuple[str, str], ...] = ()
    required: bool = True

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "question": self.question,
            "scale": self.scale.value,
            "required": self.required,
            "levels": [{"value": value, "means": meaning} for value, meaning in self.levels],
        }


_YES_NO_UNSURE = (
    ("yes", "Yes."),
    ("no", "No."),
    ("unsure", "Cannot tell from this sentence alone. A legitimate answer, not a last resort."),
)

RUBRIC: tuple[Field, ...] = (
    Field(
        name="amharic_is_amharic",
        question="Is the Amharic side written in Amharic?",
        scale=Scale.CATEGORICAL,
        levels=(
            ("yes", "Amharic throughout, allowing loanwords and Latin acronyms."),
            ("no", "Another language, or not natural language at all."),
            ("mixed", "Contains a substantial stretch of another language."),
        ),
    ),
    Field(
        name="oromo_is_oromo",
        question="Is the Afaan Oromoo side written in Afaan Oromoo?",
        scale=Scale.CATEGORICAL,
        levels=(
            ("yes", "Afaan Oromoo throughout, allowing loanwords and Latin acronyms."),
            ("no", "Another language, or not natural language at all."),
            ("mixed", "Contains a substantial stretch of another language."),
        ),
    ),
    Field(
        name="semantic_equivalence",
        question="Do the two sides mean the same thing?",
        scale=Scale.ORDINAL,
        levels=(
            ("1", "Unrelated, or the meaning is contradicted."),
            ("2", "Same topic, but a substantial part of the meaning is wrong or missing."),
            ("3", "Broadly the same meaning, with a clear error or omission."),
            ("4", "Same meaning, with a minor loss of nuance or detail."),
            ("5", "Fully equivalent. A reader of either side learns the same thing."),
        ),
    ),
    Field(
        name="fluency",
        question="Does the Afaan Oromoo side read naturally to a native speaker?",
        scale=Scale.ORDINAL,
        levels=(
            ("1", "Unintelligible."),
            ("2", "Understandable only with effort; reads as machine output."),
            ("3", "Understandable, with awkward phrasing or word order."),
            ("4", "Natural, with a small infelicity."),
            ("5", "Reads as though originally written in Afaan Oromoo."),
        ),
    ),
    Field(
        name="grammar",
        question="Is the Afaan Oromoo side grammatically correct?",
        scale=Scale.ORDINAL,
        levels=(
            ("1", "Pervasive grammatical errors."),
            ("2", "Several errors affecting comprehension."),
            ("3", "Several errors not affecting comprehension."),
            ("4", "One minor error."),
            ("5", "Correct."),
        ),
    ),
    Field(
        name="morphology_correct",
        question=(
            "Are the Afaan Oromoo verb and noun forms correct, including case, number, "
            "gender agreement and possessive and verbal suffixes?"
        ),
        scale=Scale.CATEGORICAL,
        levels=(
            ("yes", "All inflected forms are correct."),
            ("no", "At least one form is wrong; name it in suggested_correction."),
            ("unsure", "Cannot tell."),
        ),
    ),
    Field(
        name="vowel_length_and_gemination_correct",
        question=(
            "Are long vowels and doubled consonants written correctly? Compare "
            "against the word you would write yourself, not against the Amharic."
        ),
        scale=Scale.CATEGORICAL,
        levels=(
            ("yes", "Correct as written."),
            ("no", "A vowel or consonant is wrongly single or wrongly doubled."),
            ("unsure", "Cannot tell."),
        ),
    ),
    Field(
        name="negation_preserved",
        question=(
            "If either side is negated, is the negation present and correctly scoped on "
            "the other? Answer not_applicable when neither side is negated."
        ),
        scale=Scale.CATEGORICAL,
        levels=(
            ("preserved", "Negation appears on both sides with the same scope."),
            ("lost", "One side is negated and the other is not."),
            ("scope_changed", "Both are negated but the negation covers something else."),
            ("not_applicable", "Neither side is negated."),
        ),
    ),
    Field(
        name="entities_preserved",
        question=(
            "Are names, places, organisations, numbers, dates and quantities carried "
            "across correctly?"
        ),
        scale=Scale.CATEGORICAL,
        levels=(
            ("yes", "All present and correct."),
            ("no", "One is missing, added, or altered; name it in suggested_correction."),
            ("not_applicable", "Neither side contains any."),
        ),
    ),
    Field(
        name="dialect_observation",
        question=(
            "Does the Afaan Oromoo wording point to a particular variety? Name it if "
            "so. Answer none_noted if nothing stands out. This is the only question "
            "whose answer the project cannot obtain any other way."
        ),
        scale=Scale.CATEGORICAL,
        levels=(
            ("none_noted", "Nothing marks a particular variety."),
            ("west_central", "Reads as West Central Oromo, which gaz_Latn names."),
            ("eastern", "Reads as Eastern Oromo."),
            ("southern", "Reads as Southern Oromo, including Borana and Arsi."),
            ("other", "A variety not listed; describe it in reviewer_comment."),
            ("unsure", "Cannot tell."),
        ),
    ),
    Field(
        name="accept",
        question="Should this pair be kept in a corpus used to train a translation model?",
        scale=Scale.CATEGORICAL,
        levels=(
            ("accept", "Keep as it is."),
            ("accept_with_correction", "Keep, with the correction given below."),
            ("reject", "Remove. Give the reason in reviewer_comment."),
        ),
    ),
    Field(
        name="suggested_correction",
        question=(
            "If you answered accept_with_correction, write the corrected Afaan Oromoo "
            "sentence in full. Leave empty otherwise."
        ),
        scale=Scale.FREE_TEXT,
        required=False,
    ),
    Field(
        name="reviewer_confidence",
        question="How confident are you in these answers?",
        scale=Scale.ORDINAL,
        levels=(
            ("1", "Guessing. The sentence needs context, or a subject expert."),
            ("2", "Reasonably confident."),
            ("3", "Certain."),
        ),
    ),
    Field(
        name="reviewer_comment",
        question="Anything else worth recording.",
        scale=Scale.FREE_TEXT,
        required=False,
    ),
)

ORDINAL_FIELDS = tuple(field.name for field in RUBRIC if field.scale is Scale.ORDINAL)
CATEGORICAL_FIELDS = tuple(field.name for field in RUBRIC if field.scale is Scale.CATEGORICAL)

WORKSHEET_COLUMNS: tuple[str, ...] = (
    "row_id",
    "pair_id",
    "frame",
    "stratum",
    "reviewer_id",
    "amharic",
    "afaan_oromoo",
    *(field.name for field in RUBRIC),
)
"""Worksheet columns. Every judgement column ships empty.

``automatic_flags`` is deliberately absent, unlike the Round 02 worksheet. Phase
D measured that this project's own lexical signals are near chance on a flipped
negation, at AUC 0.487, so showing a reviewer what the pipeline concluded would
anchor them to a signal that is wrong exactly where their judgement is most
needed. What the pipeline thought is recorded in the stratum, which the analysis
can join on afterwards and the reviewer can ignore.
"""


@dataclass(frozen=True, slots=True)
class Stratum:
    """The seven dimensions a row is stratified on."""

    dataset: str
    domain: str
    length: str
    alignment: str
    lid_confidence: str
    normalization: str
    dialect_uncertainty: str

    def key(self) -> str:
        return "|".join(
            (
                self.dataset,
                self.domain,
                self.length,
                self.alignment,
                self.lid_confidence,
                self.normalization,
                self.dialect_uncertainty,
            )
        )


def describe_stratum(
    record: ParallelRecord,
    *,
    concerns: Mapping[str, Sequence[str]],
    normalization_changed: Mapping[str, bool],
) -> Stratum:
    """Place one record in the stratification space.

    ``dialect_uncertainty`` is constant at ``unlabelled`` by construction: no
    source in this corpus carries a dialect label and Phase E found no evaluation
    sentence that did either. It is kept as an explicit dimension rather than
    dropped, because a stratum that reads ``unlabelled`` for every row is the
    honest record of a gap, and the moment any source does carry a label the
    sampling will start spreading across it without a code change.
    """
    lid_scores = [
        result.confidence for result in (record.lid_am, record.lid_om) if result is not None
    ]
    weakest = min(lid_scores) if lid_scores else 0.0
    return Stratum(
        dataset=record.dataset,
        domain=record.domain,
        length=length_band(record).value,
        alignment="concern" if concerns.get(record.pair_id) else "clean",
        lid_confidence="confident" if weakest >= CONFIDENT_LID else "uncertain",
        normalization=(
            "changed" if normalization_changed.get(record.pair_id, False) else "unchanged"
        ),
        dialect_uncertainty="unlabelled",
    )


def _rank(pair_id: str, salt: str) -> str:
    return hashlib.sha256(f"{SEED}\x00{salt}\x00{pair_id}".encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Row:
    """One worksheet row, assigned to one reviewer."""

    row_id: str
    pair_id: str
    frame: str
    stratum: str
    reviewer_id: str
    amharic: str
    afaan_oromoo: str


@dataclass(frozen=True, slots=True)
class SampleFrame:
    """A drawn frame, with the arithmetic that makes it reproducible."""

    frame: str
    purpose: str
    pair_ids: tuple[str, ...]
    strata_covered: int
    strata_available: int
    supports_rate_estimation: bool

    def describe(self) -> dict[str, object]:
        return {
            "frame": self.frame,
            "purpose": self.purpose,
            "pairs": len(self.pair_ids),
            "strata_covered": self.strata_covered,
            "strata_available": self.strata_available,
            "supports_rate_estimation": self.supports_rate_estimation,
        }


def draw_random_frame(
    records: Sequence[ParallelRecord], strata: Mapping[str, str], size: int
) -> SampleFrame:
    """Draw a stratified sample that can carry a rate estimate.

    One pass round the strata in a fixed order, taking the next-highest-ranked
    unused record from each, so every stratum is reached before any is revisited
    and the result is a function of the seed alone.
    """
    buckets: dict[str, list[str]] = {}
    for record in records:
        buckets.setdefault(strata[record.pair_id], []).append(record.pair_id)
    for bucket in buckets.values():
        bucket.sort(key=lambda pair_id: _rank(pair_id, "random"))

    chosen: list[str] = []
    order = sorted(buckets)
    depth = 0
    while len(chosen) < size and any(len(buckets[key]) > depth for key in order):
        for key in order:
            if len(chosen) >= size:
                break
            if len(buckets[key]) > depth:
                chosen.append(buckets[key][depth])
        depth += 1
    return SampleFrame(
        frame=Frame.RANDOM.value,
        purpose=(
            "Estimate how often the corpus is wrong. Stratified and seed-determined, "
            "so a defect rate measured here is an estimate of the corpus's rate."
        ),
        pair_ids=tuple(chosen),
        strata_covered=len({strata[pair_id] for pair_id in chosen}),
        strata_available=len(buckets),
        supports_rate_estimation=True,
    )


def draw_difficult_frame(
    records: Sequence[ParallelRecord],
    strata: Mapping[str, str],
    difficulty: Mapping[str, Sequence[str]],
    size: int,
    *,
    exclude: Iterable[str] = (),
) -> SampleFrame:
    """Draw the pairs most likely to be wrong, hardest first.

    Deliberately biased, which is why it is a separate frame. Ordering is by how
    many independent reasons a pair has for being suspect, then by seed, so the
    reviewer's effort lands where it is most informative about failure modes and
    tells us nothing about rates.
    """
    taken = frozenset(exclude)
    candidates = [
        record.pair_id
        for record in records
        if record.pair_id not in taken and difficulty.get(record.pair_id)
    ]
    candidates.sort(
        key=lambda pair_id: (
            -len(difficulty[pair_id]),
            _rank(pair_id, "difficult"),
        )
    )
    chosen = tuple(candidates[:size])
    return SampleFrame(
        frame=Frame.DIFFICULT.value,
        purpose=(
            "Find failure modes. Deliberately over-samples suspect pairs, so a defect "
            "rate measured here estimates nothing about the corpus and must never be "
            "reported as one."
        ),
        pair_ids=chosen,
        strata_covered=len({strata[pair_id] for pair_id in chosen}),
        strata_available=len({strata[pair_id] for pair_id in candidates}),
        supports_rate_estimation=False,
    )


def build_rows(
    records: Mapping[str, ParallelRecord],
    frames: Sequence[SampleFrame],
    strata: Mapping[str, str],
    reviewers: Sequence[str],
) -> list[Row]:
    """Assign every sampled pair to every reviewer, independently.

    Each pair goes to all reviewers rather than being divided among them.
    Agreement cannot be computed on rows only one person saw, and splitting the
    sample to cover more pairs would buy breadth at the cost of the only check on
    the reviewers themselves.
    """
    if len(reviewers) < REVIEWERS_REQUIRED:
        raise ValueError("independent review needs at least two reviewers")
    rows: list[Row] = []
    for frame in frames:
        for pair_id in frame.pair_ids:
            record = records[pair_id]
            for reviewer in reviewers:
                rows.append(
                    Row(
                        row_id=f"{frame.frame}:{pair_id}:{reviewer}",
                        pair_id=pair_id,
                        frame=frame.frame,
                        stratum=strata[pair_id],
                        reviewer_id=reviewer,
                        amharic=record.text(AMHARIC),
                        afaan_oromoo=record.text(OROMO),
                    )
                )
    return rows


@dataclass(frozen=True, slots=True)
class Agreement:
    """Agreement between two reviewers on one field."""

    field: str
    scale: str
    pairs_compared: int
    observed_agreement: float
    expected_agreement: float
    kappa: float | None
    kappa_undefined_reason: str | None

    def describe(self) -> dict[str, object]:
        return {
            "field": self.field,
            "scale": self.scale,
            "pairs_compared": self.pairs_compared,
            "observed_agreement": round(self.observed_agreement, 4),
            "expected_agreement": round(self.expected_agreement, 4),
            "kappa": None if self.kappa is None else round(self.kappa, 4),
            "kappa_undefined_reason": self.kappa_undefined_reason,
        }


def _weight(left: str, right: str, levels: Sequence[str], *, ordinal: bool) -> float:
    """Disagreement weight: 0 when identical, 1 at the extremes.

    Ordinal fields are weighted quadratically by distance, so 4 against 5 counts
    as a near miss and 1 against 5 as a full disagreement. Treating a
    five-point scale as unordered categories throws that away and reports two
    reviewers who nearly agree as two who do not.
    """
    if left == right:
        return 0.0
    if not ordinal:
        return 1.0
    try:
        distance = abs(levels.index(left) - levels.index(right))
    except ValueError:
        return 1.0
    span = len(levels) - 1
    return (distance / span) ** 2 if span else 1.0


def agreement(
    field: Field,
    first: Mapping[str, str],
    second: Mapping[str, str],
) -> Agreement:
    """Cohen's kappa, quadratically weighted for ordinal fields.

    Kappa is undefined when both reviewers use a single label throughout:
    expected agreement is then 1.0 and the formula divides by zero. Reporting
    0.0 there would read as total disagreement between two people who agreed on
    everything, and reporting 1.0 would claim a chance-corrected result from no
    variance at all. It is reported as undefined, with the reason.
    """
    shared = sorted(set(first) & set(second))
    levels = [value for value, _ in field.levels]
    ordinal = field.scale is Scale.ORDINAL
    if not shared:
        return Agreement(
            field=field.name,
            scale=field.scale.value,
            pairs_compared=0,
            observed_agreement=0.0,
            expected_agreement=0.0,
            kappa=None,
            kappa_undefined_reason="no row was answered by both reviewers",
        )

    first_counts: dict[str, int] = {}
    second_counts: dict[str, int] = {}
    for row_id in shared:
        first_counts[first[row_id]] = first_counts.get(first[row_id], 0) + 1
        second_counts[second[row_id]] = second_counts.get(second[row_id], 0) + 1

    total = len(shared)
    observed_disagreement = (
        sum(_weight(first[row_id], second[row_id], levels, ordinal=ordinal) for row_id in shared)
        / total
    )
    expected_disagreement = sum(
        (first_counts[left] / total)
        * (second_counts[right] / total)
        * _weight(left, right, levels, ordinal=ordinal)
        for left in first_counts
        for right in second_counts
    )
    observed = 1.0 - observed_disagreement
    expected = 1.0 - expected_disagreement
    if expected_disagreement == 0.0:
        return Agreement(
            field=field.name,
            scale=field.scale.value,
            pairs_compared=total,
            observed_agreement=observed,
            expected_agreement=expected,
            kappa=None,
            kappa_undefined_reason=(
                "both reviewers used a single label throughout, so chance agreement "
                "is 1.0 and kappa divides by zero"
            ),
        )
    return Agreement(
        field=field.name,
        scale=field.scale.value,
        pairs_compared=total,
        observed_agreement=observed,
        expected_agreement=expected,
        kappa=1.0 - (observed_disagreement / expected_disagreement),
        kappa_undefined_reason=None,
    )


@dataclass(frozen=True, slots=True)
class Adjudication:
    """Rows where the reviewers disagreed and a third reading is needed."""

    field: str
    disagreements: tuple[str, ...]

    def describe(self) -> dict[str, object]:
        return {
            "field": self.field,
            "rows_needing_adjudication": len(self.disagreements),
            "pair_ids": list(self.disagreements[:20]),
        }


def needs_adjudication(
    field: Field,
    first: Mapping[str, str],
    second: Mapping[str, str],
    *,
    ordinal_tolerance: int = 1,
) -> Adjudication:
    """Which rows a third reviewer must settle.

    Ordinal fields allow a one-step difference: a 4 against a 5 on a subjective
    five-point scale is not a dispute about the sentence, and sending every one
    to adjudication would bury the real disagreements. Categorical fields have
    no such slack, since adjacency means nothing there.
    """
    levels = [value for value, _ in field.levels]
    disputed: list[str] = []
    for row_id in sorted(set(first) & set(second)):
        left, right = first[row_id], second[row_id]
        if left == right:
            continue
        if (
            field.scale is Scale.ORDINAL
            and left in levels
            and right in levels
            and abs(levels.index(left) - levels.index(right)) <= ordinal_tolerance
        ):
            continue
        disputed.append(row_id)
    return Adjudication(field=field.name, disagreements=tuple(disputed))


def programme_status(
    *,
    rows_written: int,
    rows_returned: int,
    reviewers_recruited: int,
) -> dict[str, object]:
    """The state of human validation, stated so it cannot be mistaken for done."""
    complete = rows_returned > 0 and reviewers_recruited >= REVIEWERS_REQUIRED
    return {
        "worksheet_rows_prepared": rows_written,
        "rows_returned_by_reviewers": rows_returned,
        "reviewers_recruited": reviewers_recruited,
        "reviewers_required": REVIEWERS_REQUIRED,
        "adjudicator_required": 1,
        "human_validation_complete": complete,
        "blocker_open": not complete,
        "blocker": (
            "No bilingual reviewer has read any row. Every quality statement in this "
            "project rests on statistical signals, and Phase D measured those signals "
            "at AUC 0.487 against a flipped negation, which is below chance. Semantic "
            "equivalence remains unverified and no score here may be described as "
            "validated translation accuracy."
        )
        if not complete
        else "none",
        "responsibility": (
            "Recruiting the reviewers is the project owner's task. This module can "
            "prepare the worksheet and compute agreement; it cannot supply the "
            "judgements, and generating them would destroy the only independent "
            "check the project has."
        ),
    }
