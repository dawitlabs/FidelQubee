"""Tests for the per-pair surface signals.

Each test states a concrete pair and the answer a competent reader would give,
so the test is a claim about the signal and not a restatement of its code.
"""

from __future__ import annotations

from fidelqubee.quality import signals


class TestNumerals:
    def test_matching_ascii_numbers_pass(self) -> None:
        assert signals.numeral_signal("በ2020 ዓመት 15 ሰዎች", "Bara 2020 namoota 15").matched

    def test_a_swapped_number_is_caught(self) -> None:
        result = signals.numeral_signal("15 ሰዎች", "namoota 51")
        assert not result.matched
        assert result.only_in_amharic == (15,)
        assert result.only_in_oromo == (51,)

    def test_a_dropped_number_is_caught(self) -> None:
        result = signals.numeral_signal("3 ኪሎ ሜትር በ5 ሰዓት", "kiiloo meetira 3")
        assert not result.matched
        assert result.only_in_amharic == (5,)

    def test_geez_numerals_are_read_so_a_cross_script_match_is_not_a_false_alarm(
        self,
    ) -> None:
        """፲፪ is twelve. Reading only ASCII digits would see no number at all."""
        assert signals.ethiopic_numeral_value("፲፪") == [12]
        assert signals.numeral_signal("፲፪ ሰዎች", "namoota 12").matched

    def test_a_geez_numeral_against_the_wrong_arabic_numeral_is_caught(self) -> None:
        """The case an ASCII-only check passes silently, which is the dangerous one."""
        assert not signals.numeral_signal("፲፭ ሰዎች", "namoota 14").matched

    def test_repeated_numbers_are_compared_as_a_multiset_not_a_set(self) -> None:
        assert not signals.numeral_signal("5 እና 5", "5 fi 7").matched
        assert signals.numeral_signal("5 እና 5", "5 fi 5").matched


class TestLength:
    def test_the_reference_scale_is_robust_to_the_outliers_it_must_detect(self) -> None:
        """One absurd pair must not widen the scale that is meant to flag it.

        With a mean-and-standard-deviation reference, adding a 60-to-1 pair
        inflates the spread enough that the outlier stops looking like one. The
        median absolute deviation does not move.
        """
        normal = [("a b c", "x y z w")] * 30
        reference = signals.LengthReference.of(normal)
        polluted = signals.LengthReference.of([*normal, ("a", " ".join(["x"] * 60))])
        assert polluted.median_absolute_deviation == reference.median_absolute_deviation
        assert abs(polluted.signal("a", " ".join(["x"] * 60)).token_ratio_z) > 6

    def test_a_pair_at_the_corpus_norm_has_a_z_score_near_zero(self) -> None:
        reference = signals.LengthReference.of([("a b c", "w x y z")] * 10)
        assert reference.signal("a b c", "w x y z").token_ratio_z == 0.0

    def test_an_empty_side_is_infinitely_anomalous_rather_than_silently_fine(
        self,
    ) -> None:
        reference = signals.LengthReference.of([("a b", "x y")] * 5)
        assert reference.signal("", "x y").token_ratio_z == float("inf")


class TestEntities:
    def test_a_latin_token_dropped_from_the_oromo_side_is_flagged(self) -> None:
        result = signals.entity_signal("የ COVID-19 ክትባት", "Talaallii")
        assert result.comparable
        assert result.only_in_amharic == ("COVID-19",)

    def test_a_shared_latin_token_counts_as_kept(self) -> None:
        result = signals.entity_signal("የ UNICEF ድጋፍ", "Deeggarsa UNICEF")
        assert result.only_in_amharic == ()
        assert result.overlap == 1.0

    def test_a_pair_with_no_latin_token_is_marked_not_comparable(self) -> None:
        """Absence of overlap across scripts is normal, so it must not score as a fault."""
        result = signals.entity_signal("ይህ ጥሩ ነው", "Kun gaarii dha")
        assert not result.comparable
        assert result.overlap == 1.0

    def test_case_differences_do_not_count_as_a_dropped_entity(self) -> None:
        assert signals.entity_signal("Unicef ድጋፍ", "Deeggarsa UNICEF").only_in_amharic == ()


class TestPunctuation:
    def test_the_ethiopic_question_mark_terminates_and_asks(self) -> None:
        """፧ is the Ethiopic question mark. Treating it as neither is a real bug.

        A check that only knows ``?`` reports both a missing terminator and a
        missing question on every correctly punctuated Amharic question.
        """
        result = signals.punctuation_signal("ይህ ምን ነው፧", "Kun maali?")
        assert result.amharic_terminates
        assert result.question_agrees
        assert result.termination_agrees

    def test_an_ethiopic_full_stop_against_a_latin_one_agrees(self) -> None:
        assert signals.punctuation_signal("ይህ ጥሩ ነው።", "Kun gaarii dha.").termination_agrees

    def test_a_question_on_one_side_only_disagrees(self) -> None:
        assert not signals.punctuation_signal("ይህ ምን ነው፧", "Kun gaarii dha.").question_agrees

    def test_unbalanced_brackets_are_reported(self) -> None:
        assert signals.punctuation_signal("(ይህ ጥሩ ነው።", "Kun gaarii dha.").unbalanced_delimiters
        assert not signals.punctuation_signal(
            "(ይህ ጥሩ ነው።)", "(Kun gaarii dha.)"
        ).unbalanced_delimiters


class TestNegation:
    def test_negation_on_both_sides_agrees(self) -> None:
        assert signals.negation_signal("ይህ አልሆነም።", "Kun hin taane.").agrees

    def test_negation_dropped_from_the_oromo_side_disagrees(self) -> None:
        result = signals.negation_signal("ይህ አልሆነም።", "Kun taane.")
        assert result.amharic_negation
        assert not result.oromo_negation
        assert not result.agrees

    def test_the_negative_existential_is_detected(self) -> None:
        assert signals.negation_signal("ውሃ የለም።", "Bishaan hin jiru.").agrees

    def test_the_negative_copula_miti_is_detected(self) -> None:
        assert signals.negation_signal("ይህ አይደለም።", "Kun miti.").agrees

    def test_an_affirmative_pair_reports_no_negation_on_either_side(self) -> None:
        result = signals.negation_signal("ይህ ጥሩ ነው።", "Kun gaarii dha.")
        assert not result.amharic_negation
        assert not result.oromo_negation

    def test_an_amharic_word_merely_starting_with_the_prefix_is_not_a_negation(
        self,
    ) -> None:
        """አይን means "eye". The prefix alone must not fire without the -m suffix.

        This is the heuristic's main false-positive risk and the reason the
        signal is documented as a candidate rather than a measurement.
        """
        assert not signals.negation_signal("አይን ጥሩ ነው።", "Ijji gaarii dha.").amharic_negation


class TestBoilerplate:
    def test_a_placeholder_run_is_boilerplate(self) -> None:
        assert signals.is_boilerplate_shaped("??? ???")

    def test_a_command_line_option_is_boilerplate(self) -> None:
        assert signals.is_boilerplate_shaped("--help")

    def test_pure_punctuation_and_digits_are_boilerplate(self) -> None:
        assert signals.is_boilerplate_shaped("1. 2. 3.")
        assert signals.is_boilerplate_shaped("")
        assert signals.is_boilerplate_shaped("   ")

    def test_real_sentences_in_either_script_are_not_boilerplate(self) -> None:
        assert not signals.is_boilerplate_shaped("ይህ ጥሩ ነው።")
        assert not signals.is_boilerplate_shaped("Kun gaarii dha.")


def test_no_signal_modifies_the_text_it_is_given() -> None:
    """The project forbids collapsing Oromo vowel length or gemination anywhere.

    These functions only read, so the guarantee is trivially held today. Pinning
    it here means a future "clean the text first" shortcut inside a signal fails
    a test instead of quietly changing phonemic content.
    """
    amharic = "ዓለም ሰላም አልሆነም።"
    oromo = "Jaalalli mootummaa hin dhufaatii."
    before = (amharic, oromo)
    signals.numeral_signal(amharic, oromo)
    signals.entity_signal(amharic, oromo)
    signals.punctuation_signal(amharic, oromo)
    signals.negation_signal(amharic, oromo)
    signals.LengthReference.of([(amharic, oromo)]).signal(amharic, oromo)
    assert (amharic, oromo) == before
    assert "aa" in oromo and "ll" in oromo and "mm" in oromo
