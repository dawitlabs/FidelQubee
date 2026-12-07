"""Quality filtering: each rule fires on its own defect and spares clean text.

Filtering never deletes. Every assertion here checks that a record is *flagged*
and still present, because a silently dropped record is unauditable.
"""

from __future__ import annotations

import pytest

from fidelqubee.collection.filtering import (
    EXCLUDING_FLAGS,
    FilterConfig,
    apply_filters,
    digit_sequences,
    has_encoding_corruption,
    has_markup,
    has_url_or_contact,
    length_ratio,
    normalize_records,
    partition,
    possible_pii,
)
from fidelqubee.collection.schema import Flag, ParallelRecord, Split
from tests.factories import MakeRecord


def _flags(record: ParallelRecord, *, config: FilterConfig | None = None) -> set[Flag]:
    """Every flag the filters raise on one record."""
    out, _ = apply_filters([record], config=config)
    return set(out[0].flags)


class TestStructuralRules:
    def test_an_empty_side_is_flagged(self, make_record: MakeRecord) -> None:
        assert Flag.EMPTY_SIDE in _flags(make_record(raw_om="   "))

    def test_a_too_short_pair_is_flagged(self, make_record: MakeRecord) -> None:
        assert Flag.TOO_SHORT in _flags(make_record(raw_am="ሀ", raw_om="a"))

    def test_an_over_long_pair_is_flagged(self, make_record: MakeRecord) -> None:
        long_text = "ቃል " * 400
        assert Flag.TOO_LONG in _flags(make_record(raw_am=long_text))

    def test_identical_sides_are_flagged(self, make_record: MakeRecord) -> None:
        """Identical sides mean the pair carries no translation at all."""
        same = "Mootummaan Itoophiyaa labse"
        assert Flag.IDENTICAL_SIDES in _flags(make_record(raw_am=same, raw_om=same))

    def test_a_wild_length_ratio_is_flagged(self, make_record: MakeRecord) -> None:
        assert Flag.LENGTH_RATIO in _flags(
            make_record(raw_am="ሰላም ለሁላችሁ ይሁን", raw_om="Nagaa " * 60)
        )

    def test_a_normal_pair_raises_nothing(self, make_record: MakeRecord) -> None:
        assert _flags(make_record()) == set()


class TestContentRules:
    @pytest.mark.parametrize("text", ["<p>ሰላም</p>", "ሰላም &amp; ጤና", "ሰላም <br/> ጤና", "&nbsp;ሰላም"])
    def test_markup_is_detected(self, text: str) -> None:
        assert has_markup(text)

    @pytest.mark.parametrize("text", ["ሰላም ለሁላችሁ", "a < b and c > d"])
    def test_plain_text_is_not_markup(self, text: str) -> None:
        assert not has_markup(text)

    @pytest.mark.parametrize(
        "text",
        ["see https://example.com", "www.moh.gov.et", "mail info@example.com"],
    )
    def test_urls_and_contacts_are_detected(self, text: str) -> None:
        assert has_url_or_contact(text)

    def test_a_python_bytes_literal_leak_is_corruption(self) -> None:
        """Observed in the real TICO-19 source: b'Coronaviruses are...'."""
        assert has_encoding_corruption("b'Coronaviruses are a large family")

    @pytest.mark.parametrize("text", ["Ã¢â‚¬â„¢", "� broken"])
    def test_mojibake_and_replacement_characters_are_corruption(self, text: str) -> None:
        assert has_encoding_corruption(text)

    def test_clean_text_is_not_corruption(self) -> None:
        assert not has_encoding_corruption("ሰላም ለሁላችሁ ይሁን")

    def test_an_email_is_possible_pii(self) -> None:
        assert possible_pii("contact dawit@example.com for details")

    def test_an_ethiopian_phone_number_is_possible_pii(self) -> None:
        assert possible_pii("ደውሉ 0911234567")

    def test_ordinary_prose_is_not_pii(self) -> None:
        assert not possible_pii("ሰላም ለሁላችሁ ይሁን")


class TestDigitMismatch:
    def test_a_missing_number_on_one_side_is_flagged(self, make_record: MakeRecord) -> None:
        """This rule found a real numeral-stripping defect in the AAU Oromo side."""
        assert Flag.DIGIT_MISMATCH in _flags(
            make_record(
                raw_am="በ2012 ዓ.ም. ተከሰተ እና ብዙ ሰዎች ተሳትፈዋል",
                raw_om="Bara keessa ta'e namoonni baay'een hirmaatan",
            )
        )

    def test_matching_numbers_are_not_flagged(self, make_record: MakeRecord) -> None:
        assert Flag.DIGIT_MISMATCH not in _flags(
            make_record(
                raw_am="በ2012 ዓ.ም. ተከሰተ እና ብዙ ሰዎች ተሳትፈዋል",
                raw_om="Bara 2012 keessa ta'e namoonni baay'een hirmaatan",
            )
        )

    def test_digit_sequences_counts_multiplicity(self) -> None:
        assert digit_sequences("12 and 12 and 7") == {"12": 2, "7": 1}


class TestLengthRatio:
    def test_the_ratio_is_symmetric(self) -> None:
        assert length_ratio("aaaa", "aa") == length_ratio("aa", "aaaa")

    def test_equal_lengths_give_one(self) -> None:
        assert length_ratio("abcd", "wxyz") == pytest.approx(1.0)

    def test_an_empty_side_does_not_divide_by_zero(self) -> None:
        assert length_ratio("abcd", "") >= 1.0


class TestConfigurability:
    def test_raising_the_minimum_length_flags_more(self, make_record: MakeRecord) -> None:
        record = make_record(raw_am="ሰላም ነው", raw_om="Nagaa dha")
        assert Flag.TOO_SHORT not in _flags(record)
        assert Flag.TOO_SHORT in _flags(record, config=FilterConfig(min_chars=50))

    def test_pii_checking_can_be_disabled(self, make_record: MakeRecord) -> None:
        record = make_record(raw_am="ደውሉ 0911234567 ለበለጠ መረጃ", raw_om="Bilbilaa 0911234567")
        assert Flag.POSSIBLE_PII in _flags(record)
        assert Flag.POSSIBLE_PII not in _flags(record, config=FilterConfig(check_pii=False))


class TestPartition:
    def test_clean_records_stay_usable(self, make_record: MakeRecord) -> None:
        result = partition([make_record()])
        assert len(result.clean) == 1
        assert not result.quarantined and not result.excluded

    def test_an_uncertain_record_is_quarantined_not_deleted(self, make_record: MakeRecord) -> None:
        """Quarantine is the point: a doubtful record must remain inspectable."""
        result = partition([make_record(flags=(Flag.LID_MISMATCH_AM,))])
        assert len(result.quarantined) == 1
        assert result.quarantined[0].split is Split.QUARANTINE
        assert result.describe()["total"] == 1

    @pytest.mark.parametrize("flag", sorted(EXCLUDING_FLAGS))
    def test_a_disqualifying_flag_excludes(self, make_record: MakeRecord, flag: Flag) -> None:
        result = partition([make_record(flags=(flag,))])
        assert len(result.excluded) == 1
        assert result.excluded[0].split is Split.EXCLUDED

    def test_nothing_is_lost_by_partitioning(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="one"),
            make_record(raw_am="two", flags=(Flag.LID_MISMATCH_AM,)),
            make_record(raw_am="three", flags=(Flag.EXACT_DUPLICATE,)),
        ]
        assert partition(records).describe()["total"] == len(records)


class TestNormalizeRecords:
    def test_raw_text_is_never_modified(self, make_record: MakeRecord) -> None:
        record = make_record(raw_am="ሐበሻ፡፡", norm_am=None)
        out, _, _ = normalize_records([record])
        assert out[0].raw_am == "ሐበሻ፡፡"

    def test_normalization_fills_both_sides(self, make_record: MakeRecord) -> None:
        out, _, _ = normalize_records([make_record(norm_am=None, norm_om=None)])
        assert out[0].norm_am and out[0].norm_om

    def test_rule_edit_counts_are_reported_per_language(self, make_record: MakeRecord) -> None:
        _, _, edits = normalize_records([make_record(raw_am="ሐበሻ")])
        assert any(key.startswith("am:") for key in edits)
        assert all(count > 0 for count in edits.values())

    def test_oromo_vowel_length_survives_normalization(self, make_record: MakeRecord) -> None:
        """Vowel length is phonemic; collapsing it would change the word."""
        out, _, _ = normalize_records([make_record(raw_om="laafaa dheeraa")])
        assert out[0].norm_om == "laafaa dheeraa"
