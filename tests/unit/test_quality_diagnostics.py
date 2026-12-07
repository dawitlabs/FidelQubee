"""Tests for the corpus-level diagnostics and the quarantine recommendation.

The gates proven here are the ones that would let a contaminated or misaligned
corpus through: a target sentence serving several sources, a near-duplicate
chain, a swapped number. Each test builds the smallest corpus that exhibits the
defect and asserts the concern is raised, and a matching test asserts a clean
corpus does not raise it.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from fidelqubee.collection.schema import ParallelRecord, Split
from fidelqubee.quality import diagnostics
from fidelqubee.quality.diagnostics import Concern, Observation
from fidelqubee.quality.ibm1 import AlignmentScore, BidirectionalAligner
from tests.factories import MakeRecord

AM = "ይህ የመጀመሪያው ዓረፍተ ነገር ነው"
OM = "Kun hima jalqabaa dha"


@pytest.fixture
def aligner() -> BidirectionalAligner:
    """A tiny aligner. Its scores are irrelevant to the concerns under test.

    The lexical concern is percentile-based, so it fires on a fixed fraction of
    any corpus by construction; the tests below therefore assert on the other
    concerns and treat the lexical flag separately.
    """
    return BidirectionalAligner.train(
        [(f"{AM} {i}", f"{OM} {i}") for i in range(8)], iterations=2, min_count=1
    )


def diagnose(
    records: Sequence[ParallelRecord], aligner: BidirectionalAligner
) -> dict[str, diagnostics.PairDiagnostics]:
    """Diagnose a corpus and key the result by pair id for readable assertions."""
    context = diagnostics.CorpusContext.build(records)
    return {d.pair_id: d for d in diagnostics.diagnose(records, aligner, context)}


class TestRepeatedTargets:
    def test_one_oromo_sentence_serving_two_amharic_sentences_is_flagged(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """The defect that caused Round 02's leakage failure, inside a split.

        Two different source sentences sharing one translation means at most one
        of them is correct, and the corpus cannot say which.
        """
        records = [
            make_record("አንደኛው ዓረፍተ ነገር ነው", OM, doc_id="d1"),
            make_record("ፈጽሞ የተለየ ዓረፍተ ነገር", OM, doc_id="d2"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        shared = [d for d in result.values() if d.target_shared_by > 1]
        assert len(shared) == 2
        for item in shared:
            assert Concern.REPEATED_TARGET in item.concerns
            assert Concern.CONTRADICTORY_ALIGNMENT in item.concerns

    def test_a_legitimately_repeated_pair_is_not_called_contradictory(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """Both sides repeating together is a duplicate, not a contradiction.

        Calling it contradictory would mislabel ordinary boilerplate as a
        semantic conflict and bury the real conflicts.
        """
        records = [
            make_record(AM, OM, dataset="a", doc_id="d1"),
            make_record(AM, OM, dataset="b", doc_id="d2"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        repeated = [d for d in result.values() if d.target_shared_by > 1]
        assert repeated
        for item in repeated:
            assert Concern.REPEATED_TARGET in item.concerns
            assert Concern.CONTRADICTORY_ALIGNMENT not in item.concerns

    def test_a_corpus_of_unique_pairs_raises_no_repetition_concern(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        records = [
            make_record(f"ዓረፍተ ነገር ቁጥር {i} ነው", f"Hima lakkoofsa {i} dha", doc_id=f"d{i}")
            for i in range(10)
        ]
        result = diagnose(records, aligner)
        assert all(Concern.REPEATED_TARGET not in d.concerns for d in result.values())


class TestNearDuplicates:
    def test_a_chain_of_pairwise_similar_pairs_becomes_one_group(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """Transitive closure, so a gradual chain is not reported as many pairs.

        A implementation that only recorded direct pairs would report group size
        2 for every member of a ten-long chain and understate the problem.
        """
        base = "እግዚአብሔር ሰማይንና ምድርን በመጀመሪያ ፈጠረ ሁሉንም ነገር"
        records = [
            make_record(f"{base} {'ተጨማሪ ' * i}", f"om {i}", doc_id=f"d{i}") for i in range(6)
        ]
        result = diagnose(records, aligner)
        sizes = {d.near_duplicate_group_size for d in result.values()}
        assert max(sizes) >= 4
        flagged = [d for d in result.values() if Concern.NEAR_DUPLICATE_GROUP in d.concerns]
        assert len(flagged) >= 4

    def test_genuinely_distinct_pairs_form_singleton_groups(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        records = [
            make_record("ውሃ ንጹህ መሆን አለበት", "Bishaan qulqulluu ta'uu qaba", doc_id="d1"),
            make_record("ትምህርት ለሁሉም ሰው ነው", "Barnoonni nama hundaaf", doc_id="d2"),
            make_record("ግብርና የአገሪቱ መሰረት ነው", "Qonnaan bulaa biyyaa", doc_id="d3"),
        ]
        result = diagnose(records, aligner)
        assert all(d.near_duplicate_group_size == 1 for d in result.values())


class TestSurfaceConcerns:
    def test_a_swapped_number_raises_the_numeral_concern(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        records = [
            make_record("15 ሰዎች ተገኝተዋል", "Namoonni 51 argamaniiru", doc_id="d1"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        bad = next(d for d in result.values() if not d.numerals_match)
        assert Concern.NUMERAL_MISMATCH in bad.concerns

    def test_matching_numbers_raise_no_numeral_concern(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        records = [
            make_record("15 ሰዎች ተገኝተዋል", "Namoonni 15 argamaniiru", doc_id="d1"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        assert all(Concern.NUMERAL_MISMATCH not in d.concerns for d in result.values())

    def test_a_dropped_latin_entity_is_recorded_but_does_not_quarantine(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """Cross-script entity comparison is too weak to remove a pair on.

        Amharic transliterates proper nouns into Fidel, so an absent Latin token
        is usually correct. The signal is kept because it finds real one-sided
        acronyms, and demoted because it cannot tell those from normal practice.
        """
        records = [
            make_record("የ UNICEF ድጋፍ ነው", "Deeggarsa dha", doc_id="d1"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        bad = next(d for d in result.values() if d.entity_comparable and d.entity_overlap < 1)
        assert Observation.ENTITY_DROPPED in bad.observations

    def test_boilerplate_on_either_side_is_flagged(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        records = [
            make_record("??? ???", "Kun gaarii dha", doc_id="d1"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        bad = next(d for d in result.values() if d.boilerplate)
        assert Concern.BOILERPLATE in bad.concerns

    def test_a_one_sided_negation_is_recorded_but_does_not_quarantine(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """Measured on the real corpus, this signal is dominated by false positives.

        It fired on 25.0% of the 14,236 pairs, with Afaan Oromoo negation
        detected in 28.0% against 3.6% on the Amharic side, almost entirely from
        the token ``hin``. A quarter of a corpus cannot be negation-mismatched,
        so the signal is reported and not acted on until a bilingual reviewer
        calibrates it.
        """
        records = [
            make_record("ይህ አልሆነም።", "Kun taane.", doc_id="d1"),
            *[make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"x{i}") for i in range(8)],
        ]
        result = diagnose(records, aligner)
        bad = next(d for d in result.values() if not d.negation_agrees)
        assert Observation.NEGATION_DISAGREEMENT in bad.observations
        assert Observation.NEGATION_DISAGREEMENT.value not in {c.value for c in Concern}


class TestTheTwoTiers:
    def test_an_observation_alone_never_recommends_quarantine(self) -> None:
        """The whole point of the two tiers, asserted on the structure itself.

        Stated here rather than through a corpus fixture because the lexical
        concern is a percentile and therefore fires on some pair of every
        corpus, which would make a fixture-based version of this test assert
        something about the fixture instead of about the tiers.
        """
        item = diagnostics.PairDiagnostics(
            pair_id="p1",
            dataset="d",
            split="train",
            alignment=AlignmentScore(-1.0, -1.0),
            length_ratio=1.25,
            length_z=0.0,
            numerals_match=True,
            entity_overlap=0.0,
            entity_comparable=True,
            punctuation_agrees=False,
            negation_agrees=False,
            target_shared_by=1,
            source_shared_by=1,
            boilerplate=False,
            near_duplicate_group_size=1,
            concerns=(),
            observations=(
                Observation.NEGATION_DISAGREEMENT,
                Observation.ENTITY_DROPPED,
                Observation.PUNCTUATION_DISAGREEMENT,
            ),
        )
        assert not item.quarantine_recommended
        assert item.describe()["observations"] == [
            "negation_disagreement",
            "entity_dropped",
            "punctuation_disagreement",
        ]

    def test_one_concern_is_enough_to_recommend_quarantine(self) -> None:
        item = diagnostics.PairDiagnostics(
            pair_id="p1",
            dataset="d",
            split="train",
            alignment=AlignmentScore(-1.0, -1.0),
            length_ratio=1.25,
            length_z=0.0,
            numerals_match=False,
            entity_overlap=1.0,
            entity_comparable=False,
            punctuation_agrees=True,
            negation_agrees=True,
            target_shared_by=1,
            source_shared_by=1,
            boilerplate=False,
            near_duplicate_group_size=1,
            concerns=(Concern.NUMERAL_MISMATCH,),
            observations=(),
        )
        assert item.quarantine_recommended

    def test_no_signal_name_is_both_a_concern_and_an_observation(self) -> None:
        """A name in both tiers would make the quarantine rule ambiguous."""
        assert {c.value for c in Concern}.isdisjoint({o.value for o in Observation})

    def test_the_percentile_cut_offs_are_computed_within_each_split(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """Both splits must contribute flagged pairs, not just the unseen one.

        The aligner is fitted on the training split, so its scores are higher
        there. A corpus-wide percentile therefore drains almost entirely into
        the held-out split: on the measured corpus a corpus-wide
        direction-disagreement limit fired 931 times in test against 8 in train.
        This pins that each split is cut against itself.
        """
        records = [
            make_record(f"{AM} {i} ነው", f"{OM} {i} dha", doc_id=f"t{i}", split=Split.TRAIN)
            for i in range(30)
        ] + [
            make_record(
                f"ፈጽሞ የተለየ ጽሑፍ {i}", f"Barreeffama adda {i}", doc_id=f"e{i}", split=Split.TEST
            )
            for i in range(30)
        ]
        context = diagnostics.CorpusContext.build(records)
        results = diagnostics.diagnose(records, aligner, context)
        flagged = {d.split for d in results if Concern.LOW_LEXICAL_ALIGNMENT in d.concerns}
        assert flagged == {"train", "test"}


class TestQuarantineAndSummary:
    def test_quarantine_is_recommended_exactly_when_a_concern_exists(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        records = [make_record(f"{AM} {i}", f"{OM} {i}", doc_id=f"d{i}") for i in range(12)]
        for item in diagnose(records, aligner).values():
            assert item.quarantine_recommended == bool(item.concerns)

    def test_the_summary_breaks_concerns_down_by_split_and_dataset(
        self, make_record: MakeRecord, aligner: BidirectionalAligner
    ) -> None:
        """A corpus-wide total can hide a defect concentrated in one split.

        Round 02's "79% religious" was corpus-wide while the training split was
        92.5%, so every distribution in this project is reported per split.
        """
        records = [
            make_record("15 ሰዎች", "Namoonni 51", dataset="bad", split=Split.TRAIN, doc_id="d1"),
            *[
                make_record(
                    f"{AM} {i}", f"{OM} {i}", dataset="good", split=Split.TEST, doc_id=f"x{i}"
                )
                for i in range(8)
            ],
        ]
        context = diagnostics.CorpusContext.build(records)
        summary = diagnostics.summarize(diagnostics.diagnose(records, aligner, context))
        by_split = summary["concerns_by_split"]
        assert isinstance(by_split, dict)
        assert Concern.NUMERAL_MISMATCH.value in by_split["train"]
        assert Concern.NUMERAL_MISMATCH.value not in by_split.get("test", {})
        by_dataset = summary["concerns_by_dataset"]
        assert isinstance(by_dataset, dict)
        assert Concern.NUMERAL_MISMATCH.value in by_dataset["bad"]

    def test_the_thresholds_record_that_no_human_has_calibrated_them(self) -> None:
        """The honesty gate. Flipping this to True without annotations is the lie."""
        assert diagnostics.Thresholds().describe()["calibrated_against_human_judgement"] is False

    def test_the_context_reports_its_own_near_duplicate_threshold(self) -> None:
        """A count without its threshold is not reproducible."""
        described = diagnostics.CorpusContext.build([]).describe()
        assert described["near_duplicate_threshold"] == diagnostics.NEAR_DUPLICATE_THRESHOLD

    def test_an_empty_corpus_summarizes_to_zero_rather_than_dividing_by_zero(
        self,
    ) -> None:
        summary = diagnostics.summarize([])
        assert summary["pairs_diagnosed"] == 0
        assert summary["fraction_flagged"] == 0.0
