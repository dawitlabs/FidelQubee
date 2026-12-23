"""Amharic Fidel normalization: correctness of the homophone table and the rules."""

from __future__ import annotations

import unicodedata

import pytest

from fidelqubee.normalization import AmharicNormalizer
from fidelqubee.normalization.amharic import (
    ETHIOPIC_FULL_STOP,
    ETHIOPIC_WORDSPACE,
    HOMOPHONE_MAP,
    VELAR_H_MAP,
)


def test_every_homophone_mapping_is_between_assigned_ethiopic_characters() -> None:
    """A mistyped code point would silently produce an unassigned character."""
    for source, target in HOMOPHONE_MAP.items():
        assert unicodedata.name(source).startswith("ETHIOPIC SYLLABLE"), source
        assert unicodedata.name(target).startswith("ETHIOPIC SYLLABLE"), target


def test_homophone_mapping_preserves_syllable_order() -> None:
    """ሐ→ሀ must imply ሑ→ሁ: source and target must share the vowel order.

    The order is the low 3 bits of the code point within an 8-character row, so
    a row misalignment shows up as a mismatch here.
    """
    for source, target in HOMOPHONE_MAP.items():
        assert ord(source) % 8 == ord(target) % 8, (source, target)


def test_homophone_map_has_no_cycles_or_chains() -> None:
    """Folding must reach a fixed point in one pass."""
    assert not set(HOMOPHONE_MAP).intersection(HOMOPHONE_MAP.values())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ሐ", "ሀ"),
        ("ሑ", "ሁ"),
        ("ሒ", "ሂ"),
        ("ሓ", "ሃ"),
        ("ኀ", "ሀ"),
        ("ኃ", "ሃ"),
        ("ሠ", "ሰ"),
        ("ሣ", "ሳ"),
        ("ዐ", "አ"),
        ("ዓ", "ኣ"),
        ("ፀ", "ጸ"),
        ("ፃ", "ጻ"),
    ],
)
def test_the_four_homophone_families_fold_across_orders(raw: str, expected: str) -> None:
    assert AmharicNormalizer()(raw) == expected


def test_unicode_normalization_alone_does_not_fold_homophones() -> None:
    """Documents why the explicit map exists: NFC/NFKC leave these distinct."""
    for source, target in HOMOPHONE_MAP.items():
        assert unicodedata.normalize("NFKC", source) != unicodedata.normalize("NFKC", target)


def test_folding_is_idempotent() -> None:
    normalizer = AmharicNormalizer()
    once = normalizer("ሐሠዐፀ ኀኃ")
    assert normalizer(once) == once


def test_homophone_folding_can_be_disabled() -> None:
    assert AmharicNormalizer(fold_homophones=False)("ሐ") == "ሐ"


def test_velar_h_series_is_not_folded_by_default() -> None:
    """ኸ is a distinct phoneme under many analyses, so folding it is opt-in."""
    assert AmharicNormalizer()("ኸ") == "ኸ"
    assert AmharicNormalizer(fold_velar_h=True)("ኸ") == "ሀ"
    assert set(VELAR_H_MAP).isdisjoint(HOMOPHONE_MAP)


def test_wordspace_becomes_a_space_rather_than_being_stripped() -> None:
    """፡ separates words; deleting it would merge two words into one."""
    result = AmharicNormalizer().normalize(f"ሰላም{ETHIOPIC_WORDSPACE}ዓለም")
    assert result.text == "ሰላም ኣለም"
    assert result.edits_by_rule()["wordspace_to_space"] == 1


def test_full_stop_is_preserved() -> None:
    assert AmharicNormalizer()(f"ሰላም{ETHIOPIC_FULL_STOP}").endswith(ETHIOPIC_FULL_STOP)


def test_repeated_full_stops_collapse() -> None:
    assert AmharicNormalizer()(f"ሰላም{ETHIOPIC_FULL_STOP * 3}") == f"ሰላም{ETHIOPIC_FULL_STOP}"


def test_zero_width_characters_are_removed() -> None:
    assert AmharicNormalizer()(f"ሰ{chr(0x200B)}ላም") == "ሰላም"


def test_whitespace_is_collapsed_and_trimmed() -> None:
    assert AmharicNormalizer()("  ሰላም   ዓለም  ") == "ሰላም ኣለም"


def test_geez_numerals_are_preserved() -> None:
    """Ge'ez numerals carry meaning and must not be stripped or rewritten."""
    assert AmharicNormalizer()("፲፪") == "፲፪"


def test_latin_and_oromo_text_passes_through_unchanged() -> None:
    """The Amharic normalizer must be safe to run on a mixed-script field."""
    assert AmharicNormalizer()("Waaqayyo gaarii dha") == "Waaqayyo gaarii dha"


def test_audit_trail_lists_every_rule_in_order() -> None:
    normalizer = AmharicNormalizer()
    result = normalizer.normalize("ሐ")
    assert [a.rule for a in result.applied] == [r.name for r in normalizer.rules]
    assert result.raw == "ሐ"


def test_double_wordspace_is_read_as_the_full_stop_it_stands_for() -> None:
    """፡፡ is how ። is typed without it; turning it into spaces ends no sentence."""
    w = ETHIOPIC_WORDSPACE
    reading = AmharicNormalizer(fold_homophones=False, wordspace_punctuation=True)
    result = reading.normalize(f"ሰላም ነው{w}{w} ደህና{w}{w}{w}")
    assert result.text == f"ሰላም ነው{ETHIOPIC_FULL_STOP} ደህና{ETHIOPIC_FULL_STOP}"
    assert result.edits_by_rule()["double_wordspace_to_full_stop"] == 2


def test_a_wordspace_between_digits_is_the_colon_of_a_time() -> None:
    reading = AmharicNormalizer(fold_homophones=False, wordspace_punctuation=True)
    assert reading(f"በ9{ETHIOPIC_WORDSPACE}30 ላይ") == "በ9:30 ላይ"
    assert reading(f"ሰላም{ETHIOPIC_WORDSPACE}ልጆች") == "ሰላም ልጆች", "between words it is a space"


def test_wordspace_punctuation_is_off_unless_asked_for() -> None:
    """Corpus building and the normalization study keep the rules they measured."""
    w = ETHIOPIC_WORDSPACE
    assert AmharicNormalizer(fold_homophones=False)(f"በ9{w}30 ነው{w}{w}") == "በ9 30 ነው"
    names = [rule.name for rule in AmharicNormalizer().rules]
    assert "double_wordspace_to_full_stop" not in names
