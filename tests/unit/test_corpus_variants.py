"""Tests for the candidate corpus variants.

The brief's constraints on these are mostly prohibitions: do not duplicate data
to inflate sizes, keep identifiers and provenance shared, and do not select a
variant on test results. Prohibitions need tests more than features do, because
nothing in the output looks wrong when one is broken.
"""

from __future__ import annotations

import pytest

from fidelqubee.collection.schema import ParallelRecord, Split
from fidelqubee.corpus import variants
from tests.factories import MakeRecord


@pytest.fixture
def skewed(make_record: MakeRecord) -> list[ParallelRecord]:
    """A corpus with the real one's shape: a dominant domain and a small one.

    Nine religious training pairs to one public-health pair, against the real
    corpus's 10,113 to 819, plus held-out records in both domains.
    """
    records: list[ParallelRecord] = [
        make_record(f"ሃይማኖት {i}", f"amantii {i}", domain="religious", split=Split.TRAIN)
        for i in range(9)
    ]
    records.append(make_record("ጤና", "fayyaa", domain="public_health", split=Split.TRAIN))
    records.append(make_record("ጤና ሁለት", "fayyaa lama", domain="public_health", split=Split.TEST))
    records.append(
        make_record("ሃይማኖት አስር", "amantii kudhan", domain="religious", split=Split.VALIDATION)
    )
    return records


class TestNoDuplication:
    """The brief's hardest prohibition, because duplication is the easy fix.

    Writing the minority domain out twelve times would balance the exposure, and
    would also make the corpus size, the deduplication guarantee and every
    per-source count false at once.
    """

    def test_balancing_adds_no_rows(self, skewed: list[ParallelRecord]) -> None:
        natural = variants.natural(skewed)
        balanced = variants.domain_balanced(skewed)
        assert len(balanced.members) == len(natural.members)

    def test_balancing_adds_no_duplicate_identifiers(self, skewed: list[ParallelRecord]) -> None:
        balanced = variants.domain_balanced(skewed)
        ids = [member.pair_id for member in balanced.members]
        assert len(ids) == len(set(ids))

    def test_the_variant_reports_that_it_does_not_duplicate(
        self, skewed: list[ParallelRecord]
    ) -> None:
        assert variants.domain_balanced(skewed).describe()["duplication_used"] is False

    def test_unique_pairs_and_exposure_are_reported_separately(
        self, skewed: list[ParallelRecord]
    ) -> None:
        """They answer different questions and conflating them is how sizes inflate."""
        variant = variants.domain_balanced(skewed)
        assert variant.unique_train_pairs == 10
        assert variant.effective_train_exposure > 10


class TestDomainBalancing:
    def test_the_minority_domain_gains_exposure_share(self, skewed: list[ParallelRecord]) -> None:
        natural = {
            row.domain: row.exposure_share for row in variants.natural(skewed).domain_exposure()
        }
        balanced = {
            row.domain: row.exposure_share
            for row in variants.domain_balanced(skewed).domain_exposure()
        }
        assert balanced["public_health"] > natural["public_health"]
        assert balanced["religious"] < natural["religious"]

    def test_the_minority_domain_gains_no_text(self, skewed: list[ParallelRecord]) -> None:
        """Exposure rises, the amount of actual text does not. That is the whole point."""
        natural = {
            row.domain: row.unique_pairs for row in variants.natural(skewed).domain_exposure()
        }
        balanced = {
            row.domain: row.unique_pairs
            for row in variants.domain_balanced(skewed).domain_exposure()
        }
        assert natural == balanced

    def test_held_out_records_are_never_reweighted(self, skewed: list[ParallelRecord]) -> None:
        """Reweighting an evaluation set changes what the metric measures."""
        balanced = variants.domain_balanced(skewed)
        held_out = [m for m in balanced.members if m.split != Split.TRAIN.value]
        assert held_out
        assert all(member.weight == 1.0 for member in held_out)

    def test_no_weight_exceeds_the_declared_ceiling(self, skewed: list[ParallelRecord]) -> None:
        balanced = variants.domain_balanced(skewed, max_weight=3.0)
        assert max(member.weight for member in balanced.members) <= 3.0

    def test_temperature_one_changes_nothing(self, skewed: list[ParallelRecord]) -> None:
        """The identity case. A balancing scheme that cannot be turned off is untestable."""
        balanced = variants.domain_balanced(skewed, temperature=1.0)
        assert all(member.weight == pytest.approx(1.0) for member in balanced.members)

    def test_a_higher_temperature_flattens_further(self, skewed: list[ParallelRecord]) -> None:
        mild = variants.domain_balanced(skewed, temperature=2.0)
        strong = variants.domain_balanced(skewed, temperature=10.0)

        def minority_share(variant: variants.Variant) -> float:
            return next(
                row.exposure_share
                for row in variant.domain_exposure()
                if row.domain == "public_health"
            )

        assert minority_share(strong) > minority_share(mild)

    def test_a_single_domain_corpus_is_left_alone(self, make_record: MakeRecord) -> None:
        records: list[ParallelRecord] = [
            make_record(f"ጤና {i}", f"fayyaa {i}", domain="public_health", split=Split.TRAIN)
            for i in range(5)
        ]
        balanced = variants.domain_balanced(records)
        assert all(member.weight == pytest.approx(1.0) for member in balanced.members)

    def test_weights_are_deterministic(self, skewed: list[ParallelRecord]) -> None:
        first = [m.weight for m in variants.domain_balanced(skewed).members]
        second = [m.weight for m in variants.domain_balanced(skewed).members]
        assert first == second


class TestHighConfidence:
    def test_flagged_pairs_are_removed_from_the_variant(self, skewed: list[ParallelRecord]) -> None:
        flagged = [skewed[0].pair_id, skewed[1].pair_id]
        variant = variants.high_confidence(skewed, flagged)
        assert variant.excluded_pairs == 2
        assert not {m.pair_id for m in variant.members} & set(flagged)

    def test_an_empty_quarantine_leaves_the_variant_equal_to_natural(
        self, skewed: list[ParallelRecord]
    ) -> None:
        variant = variants.high_confidence(skewed, [])
        assert len(variant.members) == len(variants.natural(skewed).members)
        assert variant.excluded_pairs == 0

    def test_the_rationale_refuses_to_call_the_result_verified_quality(
        self, skewed: list[ParallelRecord]
    ) -> None:
        """The thresholds are uncalibrated percentiles, so the wording matters."""
        rationale = variants.high_confidence(skewed, []).rationale
        assert "not a verified-quality subset" in rationale

    def test_an_unknown_pair_id_in_the_quarantine_list_removes_nothing(
        self, skewed: list[ParallelRecord]
    ) -> None:
        variant = variants.high_confidence(skewed, ["not-a-real-pair-id"])
        assert variant.excluded_pairs == 0


class TestNonReligious:
    def test_religious_pairs_are_excluded(self, skewed: list[ParallelRecord]) -> None:
        variant = variants.non_religious(skewed)
        assert all(member.domain != "religious" for member in variant.members)

    def test_a_variant_with_too_little_training_data_declares_itself_unviable(
        self, skewed: list[ParallelRecord]
    ) -> None:
        """Measured on the real corpus: 819 training pairs, so it is a finding.

        Reporting it as a fourth dataset would imply a non-religious training set
        exists. It does not, and the number is the case for domain expansion.
        """
        variant = variants.non_religious(skewed)
        assert not variant.viable_for_training
        assert "Not viable" in variant.viability_note

    def test_it_still_reports_its_counts(self, skewed: list[ParallelRecord]) -> None:
        """An unviable variant is a measurement, so it must still be measured."""
        variant = variants.non_religious(skewed)
        assert variant.unique_train_pairs == 1
        assert variant.split_counts() == {"test": 1, "train": 1}


class TestSharedIdentifiers:
    def test_all_four_variants_are_views_of_one_corpus(self, skewed: list[ParallelRecord]) -> None:
        built = variants.build_all(skewed, [skewed[0].pair_id])
        check = variants.shared_identifier_check(built)
        assert check["all_variants_are_views_of_one_corpus"]
        assert check["base_pairs"] == len(skewed)

    def test_a_pair_invented_by_a_variant_is_caught(self, skewed: list[ParallelRecord]) -> None:
        """What the check exists for: a variant must not be able to add a record."""
        base = variants.natural(skewed)
        intruder = variants.Variant(
            name="rogue",
            rationale="",
            members=(variants.Member("not-in-the-corpus", "train", "religious", "x", 1.0),),
            excluded_pairs=0,
            exclusion_reason="",
            viable_for_training=False,
            viability_note="",
        )
        check = variants.shared_identifier_check([base, intruder])
        assert not check["all_variants_are_views_of_one_corpus"]
        assert check["pairs_not_in_the_base_corpus"] == ["not-in-the-corpus"]

    def test_a_variant_moving_a_pair_to_another_split_is_caught(
        self, skewed: list[ParallelRecord]
    ) -> None:
        """Silently moving a record between splits is how leakage would enter."""
        base = variants.natural(skewed)
        moved = variants.Variant(
            name="rogue",
            rationale="",
            members=(
                variants.Member(
                    skewed[0].pair_id, "test", skewed[0].domain, skewed[0].dataset, 1.0
                ),
            ),
            excluded_pairs=0,
            exclusion_reason="",
            viable_for_training=False,
            viability_note="",
        )
        check = variants.shared_identifier_check([base, moved])
        assert not check["all_variants_are_views_of_one_corpus"]
        assert check["records_disagreeing_with_the_base"]


class TestSelectionPolicy:
    def test_no_variant_has_been_chosen_yet(self) -> None:
        assert variants.selection_policy()["chosen_variant"] is None

    def test_the_test_split_may_not_be_used_to_choose_a_variant(self) -> None:
        """Choosing on test results turns the test split into a training signal."""
        assert variants.selection_policy()["may_select_on_test_split"] is False

    def test_the_reserved_flores_development_split_may_not_be_used_either(self) -> None:
        assert variants.selection_policy()["may_select_on_flores200_dev"] is False

    def test_the_validation_split_carries_its_domain_caveat(self) -> None:
        """It is 99.47% religious, so selecting on it selects for one domain."""
        policy = variants.selection_policy()
        assert policy["may_select_on_validation_split"] is True
        assert "99.47% religious" in str(policy["validation_split_caveat"])
