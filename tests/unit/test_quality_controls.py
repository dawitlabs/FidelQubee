"""Tests for the negative controls and the separation statistic.

A control generator that quietly produces a *correct* pair would inflate every
AUC in the evidence, so these tests check that each kind is actually wrong in
the way it claims, and that the statistic reporting it is arithmetically right.
"""

from __future__ import annotations

import math

from fidelqubee.quality import controls
from fidelqubee.quality.controls import Example, NegativeKind


def examples(count: int = 12) -> list[Example]:
    return [
        Example(
            pair_id=f"p{index}",
            amharic=f"ይህ {index} ኛው ዓረፍተ ነገር ነው",
            oromo=f"Kun hima {index} affaa dha",
            doc_id=f"doc-{index % 3}",
        )
        for index in range(count)
    ]


class TestAreaUnderCurve:
    def test_perfect_separation_is_one(self) -> None:
        assert controls.area_under_curve([3.0, 4.0, 5.0], [0.0, 1.0, 2.0]) == 1.0

    def test_inverted_separation_is_zero(self) -> None:
        assert controls.area_under_curve([0.0, 1.0], [3.0, 4.0]) == 0.0

    def test_identical_distributions_are_chance(self) -> None:
        assert controls.area_under_curve([1.0, 2.0], [1.0, 2.0]) == 0.5

    def test_ties_count_as_half_rather_than_as_wins(self) -> None:
        """Counting a tie as a win is the classic way to overstate an AUC.

        Two positives and two negatives all at the same score is pure chance,
        and a rank-sum that ignored ties would report 1.0.
        """
        assert controls.area_under_curve([1.0, 1.0], [1.0, 1.0]) == 0.5
        assert controls.area_under_curve([2.0, 1.0], [1.0, 0.0]) == 0.875

    def test_an_empty_side_is_not_a_number_rather_than_a_default(self) -> None:
        assert math.isnan(controls.area_under_curve([], [1.0]))
        assert math.isnan(controls.area_under_curve([1.0], []))

    def test_the_reported_gap_is_the_difference_of_medians(self) -> None:
        result = controls.separation("k", [10.0, 12.0], [2.0, 4.0])
        assert result.positive_median == 11.0
        assert result.negative_median == 3.0
        assert result.median_gap == 8.0


class TestGenerators:
    def test_shuffling_never_hands_a_source_its_own_correct_target(self) -> None:
        """The defect that would silently turn negatives into positives."""
        pool = examples(30)
        truth = {e.pair_id: e.oromo for e in pool}
        for candidate in controls.shuffled(pool, seed=1):
            assert candidate.oromo != truth[candidate.origin_pair_id]

    def test_length_matched_negatives_are_wrong_but_the_right_length(self) -> None:
        pool = examples(30)
        truth = {e.pair_id: e.oromo for e in pool}
        produced = controls.length_matched(pool, seed=2)
        assert produced
        for candidate in produced:
            assert candidate.oromo != truth[candidate.origin_pair_id]
            assert (
                abs(len(candidate.oromo.split()) - len(truth[candidate.origin_pair_id].split()))
                <= 1
            )

    def test_the_lexical_neighbour_target_comes_from_a_different_pair(self) -> None:
        pool = examples(20)
        truth = {e.pair_id: e.oromo for e in pool}
        produced = controls.lexical_neighbour(pool)
        assert produced
        for candidate in produced:
            assert candidate.oromo != truth[candidate.origin_pair_id]

    def test_same_document_negatives_stay_inside_one_document(self) -> None:
        pool = examples(12)
        by_pair = {e.pair_id: e for e in pool}
        produced = controls.same_document(pool, seed=3)
        assert produced
        for candidate in produced:
            source = by_pair[candidate.origin_pair_id]
            siblings = {e.oromo for e in pool if e.doc_id == source.doc_id}
            assert candidate.oromo in siblings
            assert candidate.oromo != source.oromo

    def test_a_corpus_of_singleton_documents_yields_no_within_document_negative(
        self,
    ) -> None:
        """An empty result must be returned, not faked from another document.

        A generator that fell back to cross-document pairs here would report a
        "same document" AUC that was really the shuffled AUC.
        """
        singletons = [Example(f"p{i}", f"am {i}", f"om {i}", doc_id=f"doc-{i}") for i in range(5)]
        assert controls.same_document(singletons, seed=4) == []

    def test_truncation_keeps_the_first_half_and_drops_the_rest(self) -> None:
        pool = [Example("p", "am side", "one two three four five six", "d")]
        (candidate,) = controls.truncated_target(pool)
        assert candidate.oromo == "one two three"

    def test_truncation_skips_sentences_too_short_to_truncate_meaningfully(self) -> None:
        assert controls.truncated_target([Example("p", "am", "one two", "d")]) == []

    def test_numeral_corruption_changes_a_number_and_nothing_else(self) -> None:
        pool = [Example("p", "ይህ 15 ሰዎች", "Kun namoota 15 dha", "d")]
        (candidate,) = controls.numeral_corrupted(pool, seed=5)
        assert candidate.oromo != pool[0].oromo
        assert candidate.oromo.replace(candidate.oromo.split()[2], "15") == pool[0].oromo
        assert candidate.amharic == pool[0].amharic

    def test_numeral_corruption_skips_pairs_with_no_number(self) -> None:
        assert controls.numeral_corrupted([Example("p", "am", "om", "d")], seed=6) == []

    def test_removing_an_oromo_negator_produces_the_opposite_claim(self) -> None:
        pool = [Example("p", "ይህ አልሆነም።", "Kun hin taane.", "d")]
        (candidate,) = controls.negation_flipped(pool)
        assert candidate.oromo == "Kun taane."

    def test_inserting_a_negator_where_there_was_none_also_flips_the_claim(self) -> None:
        pool = [Example("p", "ይህ ጥሩ ነው።", "Kun gaarii dha.", "d")]
        (candidate,) = controls.negation_flipped(pool)
        assert candidate.oromo == "Kun hin gaarii dha."

    def test_removing_an_amharic_negation_prefix_is_a_separate_control(self) -> None:
        pool = [Example("p", "ይህ አልሆነም።", "Kun hin taane.", "d")]
        (candidate,) = controls.amharic_negation_flipped(pool)
        assert candidate.amharic == "ይህ"
        assert candidate.oromo == pool[0].oromo
        assert candidate.kind == NegativeKind.NEGATION_FLIPPED.value

    def test_every_generator_is_deterministic_under_one_seed(self) -> None:
        """A seeded control that drifts between runs makes its AUC unreproducible."""
        pool = examples(20)
        first = {
            name: [(c.amharic, c.oromo) for c in generate(pool)]
            for name, generate in controls.all_generators(seed=11).items()
        }
        second = {
            name: [(c.amharic, c.oromo) for c in generate(pool)]
            for name, generate in controls.all_generators(seed=11).items()
        }
        assert first == second

    def test_different_seeds_actually_produce_different_negatives(self) -> None:
        pool = examples(40)
        one = [c.oromo for c in controls.shuffled(pool, seed=1)]
        two = [c.oromo for c in controls.shuffled(pool, seed=2)]
        assert one != two

    def test_the_generator_registry_covers_every_declared_negative_kind(self) -> None:
        """A kind defined but never generated would be missing from the evidence."""
        registered = set(controls.all_generators(seed=0))
        assert {kind.value for kind in NegativeKind} <= registered

    def test_positives_are_labelled_so_they_cannot_be_mistaken_for_negatives(
        self,
    ) -> None:
        pool = examples(3)
        assert {c.kind for c in controls.positives(pool)} == {"positive"}
        assert {c.kind for c in controls.shuffled(pool, seed=1)} == {NegativeKind.SHUFFLED.value}
