"""Account for every official benchmark record, and state the reserved-data policy.

Round 02 asserted that the benchmarks are isolated, and Phase A reproduced that:
no overlap at any of six strictness levels. Isolation is necessary and it is not
the whole question. Two more have to be answered before an evaluation number
from this corpus means anything.

**Where did each official record go?** A benchmark has official splits. If rows
from the official development split end up in our test split, or official test
rows are dropped, then our test split is not the benchmark's test split, and a
score reported against it is not comparable to anyone else's. This module tracks
every official row to its destination and decomposes the ones that never
arrived into the three reasons they can be missing: a quality filter rejected
them, a duplicate check removed them, or they are unaccounted for.

**Why do the split proportions look wrong?** Round 02's validation split holds
three TICO-19 records. That is not a bug in the splitter; it is arithmetic.
Records are assigned by document group so that no group straddles a split, and
2,985 TICO-19 records form 32 groups whose largest holds 441. A hash over 32
indivisible units cannot land on a 4% validation share by record count, and
reporting the record count without the group count makes a sound mechanism look
broken.

Grouping constraints cost no records: they decide which split a record lands in,
never whether it is kept. Keeping the three causes apart is the point.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

from fidelqubee.collection.schema import ParallelRecord

DUPLICATE_FLAGS = frozenset({"exact_duplicate", "near_duplicate", "identical_sides"})
"""Flags that mean "this record is a copy", as distinct from "this record is bad"."""


class LossCause(StrEnum):
    """Why an official benchmark row is not in the corpus."""

    QUALITY_FILTER = "quality_filter"
    DUPLICATE_REMOVAL = "duplicate_removal"
    UNACCOUNTED = "unaccounted"


def canonical(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True, slots=True)
class OfficialSplitAccounting:
    """Every row of one official benchmark split, tracked to its destination.

    :param kept_by_our_split: how many arrived, and in which of our splits.
    :param lost_by_cause: how many did not, by :class:`LossCause`.
    :param lost_by_flag: the individual flags behind the losses. A record can
        carry several, so these sum above ``lost``; the cause counts do not.
    """

    benchmark: str
    official_split: str
    official_rows: int
    distinct_sentences: int
    kept_by_our_split: Mapping[str, int]
    distinct_kept: int
    lost_by_cause: Mapping[str, int]
    lost_by_flag: Mapping[str, int]

    @property
    def kept(self) -> int:
        return sum(self.kept_by_our_split.values())

    @property
    def lost(self) -> int:
        """Distinct official sentences with no record in the corpus.

        Measured against distinct sentences rather than rows, because two
        official rows carrying the same Amharic sentence cannot be told apart
        from this side and collapse to one record in the corpus.
        """
        return self.distinct_sentences - self.distinct_kept

    @property
    def fully_accounted(self) -> bool:
        """Whether every missing row has a recorded reason.

        An unaccounted row is the serious case: it means a record left the
        pipeline without saying why, and no amount of isolation testing would
        reveal it.
        """
        return self.lost_by_cause.get(LossCause.UNACCOUNTED.value, 0) == 0

    @property
    def leaked_into_our_test(self) -> int:
        """Official non-test rows that ended up in our test split.

        Not contamination of the model's training data, but it does mean our
        test split is a mixture rather than the benchmark's own test set.
        """
        if self.official_split == "test":
            return 0
        return self.kept_by_our_split.get("test", 0)

    def describe(self) -> dict[str, object]:
        return {
            "benchmark": self.benchmark,
            "official_split": self.official_split,
            "official_rows": self.official_rows,
            "distinct_official_sentences": self.distinct_sentences,
            "kept": self.kept,
            "distinct_official_sentences_kept": self.distinct_kept,
            "kept_by_our_split": dict(sorted(self.kept_by_our_split.items())),
            "lost": self.lost,
            "lost_by_cause": dict(sorted(self.lost_by_cause.items())),
            "lost_by_flag": dict(sorted(self.lost_by_flag.items())),
            "fully_accounted": self.fully_accounted,
            "official_non_test_rows_in_our_test_split": self.leaked_into_our_test,
        }


def account_for_split(
    benchmark: str,
    official_split: str,
    official_sentences: Sequence[str],
    accepted: Sequence[ParallelRecord],
    rejected: Sequence[ParallelRecord],
) -> OfficialSplitAccounting:
    """Track one official split's rows into the corpus or into a rejection reason.

    Matching is on the canonical **raw** Amharic side. Raw, because membership
    is a fact about the acquired record and the normalizer rewrites a large
    share of both languages; canonical, so whitespace and case cannot hide a
    match. One side is enough to identify a row because the benchmark's rows are
    translations of distinct English sentences.

    **A rejected copy of a sentence that was also kept is not a loss.** Exact
    duplicate removal drops the second copy of a row and keeps the first, so the
    sentence is in the corpus and counting its dropped copy as missing produces
    more causes than losses. The first version of this audit did exactly that
    and reported minus one unaccounted row, which is how the error announced
    itself.
    """
    wanted = {canonical(text) for text in official_sentences if text.strip()}

    kept: dict[str, int] = {}
    kept_keys: set[str] = set()
    for record in accepted:
        key = canonical(record.raw_am)
        if key in wanted:
            kept[record.split.value] = kept.get(record.split.value, 0) + 1
            kept_keys.add(key)

    causes: dict[str, int] = {}
    flags: dict[str, int] = {}
    counted: set[str] = set()
    for record in rejected:
        key = canonical(record.raw_am)
        if key not in wanted or key in kept_keys or key in counted:
            continue
        counted.add(key)
        record_flags = [flag.value for flag in record.flags]
        for flag in record_flags:
            flags[flag] = flags.get(flag, 0) + 1
        cause = (
            LossCause.DUPLICATE_REMOVAL
            if record_flags and set(record_flags) <= DUPLICATE_FLAGS
            else LossCause.QUALITY_FILTER
        )
        causes[cause.value] = causes.get(cause.value, 0) + 1

    lost = len(wanted) - len(kept_keys)
    unaccounted = lost - sum(causes.values())
    if unaccounted:
        causes[LossCause.UNACCOUNTED.value] = unaccounted

    return OfficialSplitAccounting(
        benchmark=benchmark,
        official_split=official_split,
        official_rows=len([text for text in official_sentences if text.strip()]),
        distinct_sentences=len(wanted),
        kept_by_our_split=kept,
        distinct_kept=len(kept_keys),
        lost_by_cause=causes,
        lost_by_flag=flags,
    )


@dataclass(frozen=True, slots=True)
class GroupingArithmetic:
    """Why document grouping decides the split proportions, not the target ratios.

    Reported together because neither number means anything alone: 3 records in
    validation reads as a defect until you know it is 1 group of 32, and 32
    groups reads as fine until you know the largest holds 441 records.
    """

    dataset: str
    records: int
    groups: int
    largest_group: int
    groups_by_split: Mapping[str, int]
    records_by_split: Mapping[str, int]
    straddling_groups: int

    @property
    def smallest_representable_share(self) -> float:
        """The share one group of the smallest size can give a split.

        A lower bound on how fine the splitter can slice, in record terms.
        """
        return 1 / self.records if self.records else 0.0

    @property
    def largest_group_share(self) -> float:
        """What fraction of the dataset moves when its largest group moves."""
        return self.largest_group / self.records if self.records else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "records": self.records,
            "document_groups": self.groups,
            "largest_group": self.largest_group,
            "largest_group_share_of_dataset": round(self.largest_group_share, 4),
            "groups_by_split": dict(sorted(self.groups_by_split.items())),
            "records_by_split": dict(sorted(self.records_by_split.items())),
            "groups_straddling_a_split": self.straddling_groups,
            "leakage_gate_holds": self.straddling_groups == 0,
        }


def grouping_arithmetic(dataset: str, records: Sequence[ParallelRecord]) -> GroupingArithmetic:
    """Measure the grouping constraint for one dataset."""
    group_splits: dict[str, set[str]] = {}
    group_sizes: dict[str, int] = {}
    records_by_split: dict[str, int] = {}
    for record in records:
        group_splits.setdefault(record.doc_id, set()).add(record.split.value)
        group_sizes[record.doc_id] = group_sizes.get(record.doc_id, 0) + 1
        records_by_split[record.split.value] = records_by_split.get(record.split.value, 0) + 1

    groups_by_split: dict[str, int] = {}
    straddling = 0
    for splits in group_splits.values():
        if len(splits) > 1:
            straddling += 1
            continue
        split = next(iter(splits))
        groups_by_split[split] = groups_by_split.get(split, 0) + 1

    return GroupingArithmetic(
        dataset=dataset,
        records=len(records),
        groups=len(group_splits),
        largest_group=max(group_sizes.values(), default=0),
        groups_by_split=groups_by_split,
        records_by_split=records_by_split,
        straddling_groups=straddling,
    )


@dataclass(frozen=True, slots=True)
class ReservedDataPolicy:
    """What each reserved set may and may not be used for, written down before use.

    Recorded in code rather than prose so that a change to it is a diff with an
    author and a date. The brief requires any revision to be recorded *before*
    training, and a policy that lives only in a report can be revised after the
    fact without trace.
    """

    reserved_set: str
    may_train_translation_model: bool
    may_train_tokenizer_vocabulary: bool
    may_be_used_for_model_selection: bool
    rationale: str

    def describe(self) -> dict[str, object]:
        return {
            "reserved_set": self.reserved_set,
            "may_train_translation_model": self.may_train_translation_model,
            "may_train_tokenizer_vocabulary": self.may_train_tokenizer_vocabulary,
            "may_be_used_for_model_selection": self.may_be_used_for_model_selection,
            "rationale": self.rationale,
        }


POLICY: tuple[ReservedDataPolicy, ...] = (
    ReservedDataPolicy(
        reserved_set="flores200_dev",
        may_train_translation_model=False,
        may_train_tokenizer_vocabulary=False,
        may_be_used_for_model_selection=False,
        rationale=(
            "Round 02 reserved 2,009 FLORES-200 pairs and used none of them. Model "
            "selection is kept off this set as well, and on our own validation split "
            "instead, for one reason: FLORES dev is the standard development set for "
            "this language pair, so selecting on it makes our numbers incomparable to "
            "every published result that selected elsewhere. Our validation split is "
            "worse data and the right data. Revising this needs a dated entry here "
            "before any training run, not a note in a report afterwards."
        ),
    ),
    ReservedDataPolicy(
        reserved_set="flores200_devtest",
        may_train_translation_model=False,
        may_train_tokenizer_vocabulary=False,
        may_be_used_for_model_selection=False,
        rationale=(
            "The published test set for this pair. Used once, at the end, for the "
            "final reported score, and never to choose anything."
        ),
    ),
    ReservedDataPolicy(
        reserved_set="our_test_split",
        may_train_translation_model=False,
        may_train_tokenizer_vocabulary=False,
        may_be_used_for_model_selection=False,
        rationale=(
            "Held out for the final score. It must not be modified in response to "
            "anything a model produces: a test set edited after seeing predictions "
            "measures the editing, not the model. Any future change to it has to be "
            "made for a reason that could have been given before the model existed."
        ),
    ),
    ReservedDataPolicy(
        reserved_set="tico19_official_test",
        may_train_translation_model=False,
        may_train_tokenizer_vocabulary=False,
        may_be_used_for_model_selection=False,
        rationale=(
            "2,044 of its 2,100 rows are in our test split and stay there. The other "
            "56 were rejected by quality filters at acquisition, so our test split is "
            "a strict subset of the official one on this benchmark, plus 119 official "
            "dev rows that the document-group hash sent to test. A score on our test "
            "split is therefore not a score on official TICO-19 test, and is not "
            "reported as one."
        ),
    ),
)

PRETRAINED_CONTAMINATION = {
    "limitation": (
        "NLLB-200 was trained on data that includes FLORES-200's source material and "
        "very probably the religious corpora this project uses, and mBART-50's "
        "pretraining corpus is CC25 web text. Neither model's training set can be "
        "inspected and neither can be un-trained."
    ),
    "consequence": (
        "Any score from a model adapted from either one is partly a measurement of "
        "what that model already saw. Deduplicating our corpus against the benchmarks "
        "bounds the contamination we introduce and does nothing about the "
        "contamination we inherit."
    ),
    "what_would_bound_it": (
        "A benchmark built after the pretrained checkpoint was released, or a "
        "from-scratch baseline trained only on this corpus. Both are out of scope for "
        "this round and the second is the honest comparison for the final report."
    ),
    "not_claimed": ("No result in this project is or will be described as contamination-free."),
}


ADJACENCY_OVERLAP_THRESHOLD = 0.30
"""Token overlap above which two neighbouring source lines count as related.

Set from the measured distribution rather than chosen. Adjacent lines in the AAU
files are more related than random ones by a factor of 3.5 in mean token Jaccard
(0.0271 against 0.0077 on the Bible corpus), which proves the files preserve
source order. But the median adjacent overlap is zero and the mean is under 3%,
so adjacency on its own is far too weak to group on: blanket blocks of ten would
collapse 7,834 groups to about 780 and make the split proportions hostage to
group sizes, which is exactly the problem TICO-19's 32 groups already
demonstrate. 30% is where the tail stops being noise: 23 of 7,763 adjacent pairs
reach it, against 0 of 7,763 random pairs.
"""


def _token_overlap(left: str, right: str) -> float:
    first, second = set(left.split()), set(right.split())
    union = first | second
    return len(first & second) / len(union) if union else 0.0


@dataclass(frozen=True, slots=True)
class AdjacencyExposure:
    """Related neighbouring source lines that landed in different splits.

    The AAU files are line-aligned plain text with no book, chapter, verse or
    document metadata, so every record became its own document group and the
    leakage gate had nothing to hold together. The gate is not wrong; it was
    given no groups to enforce. This measures what that costs.

    :param related_pairs: adjacent line pairs above the overlap threshold.
    :param straddling: those whose two records are in different splits.
    :param train_to_held_out: the subset that matters, where a held-out record
        has a substantially overlapping neighbour in the training data.
    """

    dataset: str
    adjacent_pairs: int
    related_pairs: int
    straddling: int
    train_to_held_out: int
    threshold: float
    examples: tuple[tuple[int, int, float, str, str], ...]

    @property
    def exposed_fraction_of_dataset(self) -> float:
        return self.train_to_held_out / self.adjacent_pairs if self.adjacent_pairs else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "adjacent_line_pairs": self.adjacent_pairs,
            "related_above_threshold": self.related_pairs,
            "overlap_threshold": self.threshold,
            "straddling_a_split_boundary": self.straddling,
            "train_to_held_out": self.train_to_held_out,
            "exposed_fraction_of_adjacent_pairs": round(self.exposed_fraction_of_dataset, 6),
            "examples": [
                {
                    "first_line": first,
                    "second_line": second,
                    "token_overlap": overlap,
                    "first_split": first_split,
                    "second_split": second_split,
                }
                for first, second, overlap, first_split, second_split in self.examples
            ],
        }


def _by_source_line(records: Sequence[ParallelRecord]) -> list[tuple[int, ParallelRecord]]:
    """Records ordered by their source line number, skipping any without one.

    The line number is the only ordering signal the AAU files carry, and a
    record whose identifier does not end in one cannot be placed, so it is left
    out rather than guessed into position.
    """
    ordered: list[tuple[int, ParallelRecord]] = []
    for record in records:
        tail = record.source_record_id.rsplit(":", 1)[-1]
        if tail.isdigit():
            ordered.append((int(tail), record))
    return sorted(ordered, key=lambda row: row[0])


def adjacency_exposure(
    dataset: str,
    records: Sequence[ParallelRecord],
    *,
    threshold: float = ADJACENCY_OVERLAP_THRESHOLD,
    max_examples: int = 5,
) -> AdjacencyExposure:
    """Measure how much related-neighbour leakage the missing metadata allows."""
    ordered = _by_source_line(records)
    adjacent = 0
    related = 0
    straddling = 0
    train_to_held_out = 0
    examples: list[tuple[int, int, float, str, str]] = []

    for (first_line, first), (second_line, second) in pairwise(ordered):
        if second_line - first_line != 1:
            continue
        adjacent += 1
        overlap = _token_overlap(first.raw_am, second.raw_am)
        if overlap < threshold:
            continue
        related += 1
        first_split, second_split = first.split.value, second.split.value
        if first_split == second_split:
            continue
        straddling += 1
        if "train" in {first_split, second_split}:
            train_to_held_out += 1
        if len(examples) < max_examples:
            examples.append((first_line, second_line, round(overlap, 4), first_split, second_split))

    return AdjacencyExposure(
        dataset=dataset,
        adjacent_pairs=adjacent,
        related_pairs=related,
        straddling=straddling,
        train_to_held_out=train_to_held_out,
        threshold=threshold,
        examples=tuple(examples),
    )


def conservative_group_ids(
    records: Sequence[ParallelRecord], *, threshold: float = ADJACENCY_OVERLAP_THRESHOLD
) -> dict[str, str]:
    """Group identifiers that join related neighbours and leave the rest alone.

    Returns ``pair_id`` to a group identifier. A chain of related neighbours
    becomes one group; everything else keeps a group of its own.

    **Targeted rather than blanket, and the measurement is why.** Only 0.3% of
    adjacent pairs are related enough to matter, so merging every block of
    neighbours would pay the TICO-19 price, where 32 indivisible groups make a
    4% validation share unreachable, to fix a 0.3% problem. Merging only the
    related chains removes the exposure and leaves the group count essentially
    unchanged.

    Applying this changes which split some records land in, so it belongs to a
    corpus rebuild under a new version identifier, never to an edit of an
    existing split.
    """
    ordered = _by_source_line(records)
    assignment: dict[str, str] = {}
    current: str | None = None
    for index, (line, record) in enumerate(ordered):
        if current is None:
            current = record.pair_id
        assignment[record.pair_id] = current
        if index + 1 >= len(ordered):
            break
        next_line, following = ordered[index + 1]
        joined = (
            next_line - line == 1 and _token_overlap(record.raw_am, following.raw_am) >= threshold
        )
        current = current if joined else None
    return assignment
