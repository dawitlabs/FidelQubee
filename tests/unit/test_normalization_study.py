"""Tests for the normalization study, and for the two gates it found broken.

The study's job is to turn "this folding is probably fine" into a count. Its own
correctness therefore rests on measuring collisions properly, and on the
underlying invariants actually holding. Two of them did not, and the tests that
prove they now do are mutation tests: each applies the loss the gate exists to
prevent and requires the gate to go red.
"""

from __future__ import annotations

import pytest

from fidelqubee.normalization import study
from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import (
    OromoNormalizer,
    assert_preserves_letter_doubling,
    letter_doubling_profile,
)
from fidelqubee.normalization.rules import (
    INVISIBLE_CODEPOINTS,
    collapse_whitespace,
    strip_invisible,
)

WORD_JOINER = chr(0x2060)
ZERO_WIDTH_SPACE = chr(0x200B)
SOFT_HYPHEN = chr(0x00AD)


class TestLetterDoublingGate:
    """The project's central linguistic invariant, and the hole it had.

    Vowel length and gemination are phonemic in Afaan Oromoo. The gate compared
    runs found case-sensitively and lowercased the result afterwards, which
    looks equivalent to case-folding first and is not: a run whose characters
    differ in case was invisible to it. Measured on the corpus, that hid 261
    word occurrences across 253 sentences, including ``Eeyyee`` 47 times.
    """

    def test_a_word_initial_long_vowel_is_seen_at_all(self) -> None:
        assert letter_doubling_profile("Eebbaa") == [("e", 2), ("b", 2), ("a", 2)]

    def test_case_does_not_change_the_profile(self) -> None:
        assert letter_doubling_profile("Eeyyee") == letter_doubling_profile("eeyyee")

    @pytest.mark.parametrize(
        ("raw", "mutated"),
        [
            ("Eebbaa", "Ebbaa"),
            ("Eeyyee", "Eyyee"),
            ("Uumaa", "Umaa"),
            ("Aanaa", "Anaa"),
            ("Eeshiyaa", "Eshiyaa"),
        ],
    )
    def test_collapsing_a_capitalised_long_vowel_is_caught(self, raw: str, mutated: str) -> None:
        """The mutation the gate used to pass. Every one of these is a real corpus word."""
        with pytest.raises(ValueError, match="phonemic"):
            assert_preserves_letter_doubling(raw, mutated)

    def test_collapsing_a_lowercase_long_vowel_is_still_caught(self) -> None:
        with pytest.raises(ValueError, match="phonemic"):
            assert_preserves_letter_doubling("eebbaa", "ebbaa")

    def test_collapsing_a_geminate_consonant_is_caught(self) -> None:
        with pytest.raises(ValueError, match="phonemic"):
            assert_preserves_letter_doubling("Jaalalli", "Jalali")

    def test_pure_case_folding_is_permitted(self) -> None:
        """Case is not phonemic, so lowercasing must not trip a phonemic gate."""
        assert_preserves_letter_doubling("Eeyyee Uumaa", "eeyyee uumaa")

    def test_the_real_normalizer_preserves_doubling_on_corpus_shaped_input(self) -> None:
        text = "Eeyyee, Uummataa fi Aanaa Eebla keessa jaalalli guddaa dhufe."
        assert letter_doubling_profile(OromoNormalizer()(text)) == letter_doubling_profile(text)


class TestInvisibleCharacters:
    """An invisible character makes a token byte-distinct and visually identical.

    The earlier set covered U+200B to U+200F and U+FEFF, and missed U+2060 WORD
    JOINER, which survived into the normalized Amharic of 8 corpus records.
    """

    def test_the_word_joiner_is_removed(self) -> None:
        text = f"ሰ{WORD_JOINER}ላም"
        assert strip_invisible(text) == ("ሰላም", 1)

    def test_the_word_joiner_does_not_survive_either_normalizer(self) -> None:
        assert WORD_JOINER not in AmharicNormalizer()(f"ሰ{WORD_JOINER}ላም ዓለም")
        assert WORD_JOINER not in OromoNormalizer()(f"Na{WORD_JOINER}gaa")

    def test_two_words_differing_only_by_an_invisible_character_become_one(self) -> None:
        """The defect, stated as the thing it causes.

        Without this, a vocabulary contains both spellings and a model sees two
        unrelated tokens where a reader sees one word.
        """
        normalize = AmharicNormalizer()
        assert normalize(f"ሰ{WORD_JOINER}ላም") == normalize("ሰላም")

    def test_the_previously_covered_characters_are_still_covered(self) -> None:
        assert strip_invisible(f"a{ZERO_WIDTH_SPACE}b")[0] == "ab"
        assert strip_invisible(f"a{chr(0xFEFF)}b")[0] == "ab"

    def test_the_soft_hyphen_is_removed(self) -> None:
        assert strip_invisible(f"na{SOFT_HYPHEN}gaa") == ("nagaa", 1)

    def test_visible_text_is_untouched(self) -> None:
        assert strip_invisible("Nagaa fi jaalala") == ("Nagaa fi jaalala", 0)

    def test_every_listed_codepoint_is_actually_removed(self) -> None:
        """A character in the list but absent from the pattern would be silent."""
        for codepoint in INVISIBLE_CODEPOINTS:
            text = f"a{chr(codepoint)}b"
            assert strip_invisible(text) == ("ab", 1), f"U+{codepoint:04X} survived"


class TestWhitespaceCounting:
    """An audit trail that inflates is worse than none, because it gets quoted.

    A plain ``subn`` counts every whitespace run it rewrites, including a single
    space rewritten as a single space. That reported 14,231 of 14,236 Amharic
    sentences touched where the rule changed 358.
    """

    def test_text_already_normalized_reports_no_edits(self) -> None:
        assert collapse_whitespace("ሰላም ዓለም ነው") == ("ሰላም ዓለም ነው", 0)

    def test_a_collapsed_run_is_counted_once(self) -> None:
        assert collapse_whitespace("ሰላም   ዓለም") == ("ሰላም ዓለም", 1)

    def test_two_collapsed_runs_are_counted_twice(self) -> None:
        assert collapse_whitespace("a  b  c") == ("a b c", 2)

    def test_trimming_alone_counts_as_one_edit(self) -> None:
        assert collapse_whitespace(" ሰላም ") == ("ሰላም", 1)

    def test_a_tab_between_words_is_a_change_even_though_it_is_one_character(self) -> None:
        assert collapse_whitespace("a\tb") == ("a b", 1)

    def test_newlines_are_left_alone(self) -> None:
        """Only horizontal whitespace collapses; a newline is structure, not spacing."""
        assert collapse_whitespace("a\nb")[0] == "a\nb"


class TestCollisionMeasurement:
    def test_two_sentences_folding_to_one_string_are_a_collision(self) -> None:
        """What the many-to-one folding risks, in its smallest form.

        ሐ and ሀ fold together, so two sentences differing only there stop being
        distinct and one is silently a duplicate of the other.
        """
        side = study.study_side(
            "amh_Ethi",
            "default",
            ["ሐኪም መጣ", "ሀኪም መጣ"],
            AmharicNormalizer(),
            script="ethiopic",
        )
        assert len(side.collisions) == 1
        assert side.colliding_sentences == 2

    def test_the_conservative_profile_does_not_create_that_collision(self) -> None:
        """Which is the entire reason the profile exists to be compared."""
        side = study.study_side(
            "amh_Ethi",
            "conservative",
            ["ሐኪም መጣ", "ሀኪም መጣ"],
            AmharicNormalizer(fold_homophones=False, wordspace_to_space=False),
            script="ethiopic",
        )
        assert side.collisions == ()

    def test_repeated_identical_sentences_are_not_reported_as_a_collision(self) -> None:
        """Existing corpus repetition is not something normalization caused."""
        side = study.study_side(
            "amh_Ethi", "default", ["ሰላም ዓለም"] * 5, AmharicNormalizer(), script="ethiopic"
        )
        assert side.collisions == ()

    def test_the_changed_count_is_over_occurrences_not_distinct_sentences(self) -> None:
        side = study.study_side(
            "amh_Ethi", "default", ["  ሰላም  "] * 4, AmharicNormalizer(), script="ethiopic"
        )
        assert side.changed_sentences == 4
        assert side.changed_fraction == 1.0

    def test_a_pair_collision_is_reported_when_both_sides_collapse(self) -> None:
        pairs = [("ሐኪም መጣ", "Hakiimni dhufe"), ("ሀኪም መጣ", "Hakiimni dhufe")]
        collisions = study.pair_collisions(pairs, AmharicNormalizer(), OromoNormalizer())
        assert len(collisions) == 1
        assert len(collisions[0].raw_pairs) == 2

    def test_no_pair_collision_when_only_one_side_collapses(self) -> None:
        pairs = [("ሐኪም መጣ", "Hakiimni dhufe"), ("ሀኪም መጣ", "Hakiimni deeme")]
        assert study.pair_collisions(pairs, AmharicNormalizer(), OromoNormalizer()) == []


class TestInventory:
    def test_a_latin_acronym_inside_amharic_prose_is_expected_content(self) -> None:
        """ "Unexpected" must mean residue, not "not Ethiopic"."""
        result = study.inventory(["የ UNICEF ድጋፍ"], script="ethiopic")
        assert result.unexpected_total == 0

    def test_a_replacement_character_is_unexpected(self) -> None:
        result = study.inventory(["ሰላም � ዓለም"], script="ethiopic")
        assert result.unexpected_total == 1

    def test_digits_and_ordinary_punctuation_are_expected_in_both_scripts(self) -> None:
        for script in ("ethiopic", "latin"):
            assert study.inventory(["abc 123, (x). 50%"], script=script).unexpected_total == 0

    def test_the_inventory_counts_distinct_characters_and_tokens(self) -> None:
        result = study.inventory(["aa bb", "aa cc"], script="latin")
        assert result.distinct_tokens == 3
        assert result.distinct_characters == 4


class TestProfiles:
    def test_three_profiles_are_offered_in_increasing_order_of_claim(self) -> None:
        names = [profile.name for profile in study.profiles()]
        assert names == ["conservative", "default", "expanded"]

    def test_the_conservative_profile_folds_no_letters(self) -> None:
        conservative = study.profiles()[0]
        assert conservative.lossy_steps == ()
        assert "fold_homophones" not in [rule.name for rule in conservative.amharic.rules]

    def test_the_default_profile_declares_its_lossy_steps(self) -> None:
        default = study.profiles()[1]
        assert "fold_homophones" in default.lossy_steps
        assert "fold_homophones" in [rule.name for rule in default.amharic.rules]

    def test_the_expanded_profile_declares_the_contested_steps_it_adds(self) -> None:
        expanded = study.profiles()[2]
        assert {"fold_velar_h", "lowercase"} <= set(expanded.lossy_steps)
        assert "contested" in expanded.claim

    def test_every_profile_states_what_it_claims(self) -> None:
        assert all(profile.claim.strip() for profile in study.profiles())

    def test_no_profile_is_described_as_reversible(self) -> None:
        """A hard rule of the project: lossy folding is never called reversible."""
        side = study.study_side(
            "amh_Ethi", "default", ["ሰላም"], AmharicNormalizer(), script="ethiopic"
        )
        described = side.describe()
        assert described["reversible"] is False
        assert "does not make it reversible" in str(described["reversibility_note"])
