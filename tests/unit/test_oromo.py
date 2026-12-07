"""Afaan Oromoo Qubee normalization: the doubling invariant is the whole point."""

from __future__ import annotations

import pytest

from fidelqubee.normalization import OromoNormalizer
from fidelqubee.normalization.oromo import (
    QUBEE_DIGRAPHS,
    assert_preserves_letter_doubling,
    letter_doubling_profile,
)

# Minimal pairs that differ only in vowel length or gemination. The orthographic
# contrast is the verified part; the glosses are noted in
# docs/research/linguistic-analysis.md as awaiting native-speaker confirmation.
MINIMAL_PAIRS = [
    ("lafa", "laafaa"),
    ("bade", "baddee"),
    ("hara", "haaraa"),
    ("jala", "jaala"),
    ("barre", "baree"),
]


@pytest.mark.parametrize(("short", "long"), MINIMAL_PAIRS)
def test_minimal_pairs_stay_distinct_after_normalization(short: str, long: str) -> None:
    """Collapsing repeated letters would merge these into one token."""
    normalizer = OromoNormalizer()
    assert normalizer(short) != normalizer(long)


@pytest.mark.parametrize(("short", "long"), MINIMAL_PAIRS)
def test_normalization_is_the_identity_on_clean_qubee(short: str, long: str) -> None:
    normalizer = OromoNormalizer()
    assert normalizer(short) == short
    assert normalizer(long) == long


def test_long_vowels_and_geminates_survive_a_full_sentence() -> None:
    sentence = "Barnoonni hawaasa guddisuuf gargaara"
    assert OromoNormalizer()(sentence) == sentence
    assert ("o", 2) in letter_doubling_profile(sentence)
    assert ("n", 2) in letter_doubling_profile(sentence)


@pytest.mark.parametrize("digraph", QUBEE_DIGRAPHS)
def test_digraphs_are_left_intact(digraph: str) -> None:
    word = f"a{digraph}a"
    assert OromoNormalizer()(word) == word


@pytest.mark.parametrize("variant", ["’", "‘", "ʼ", "´", "`", "′"])
def test_hudhaa_variants_all_normalize_to_one_apostrophe(variant: str) -> None:
    assert OromoNormalizer()(f"Qu{variant}aana") == "Qu'aana"


def test_hudhaa_is_not_deleted() -> None:
    """The glottal stop is phonemic, so it must survive normalization."""
    assert OromoNormalizer()("hin'uu") == "hin'uu"


def test_case_is_preserved_by_default() -> None:
    """NLLB-200 is cased, so folding case would discard usable information."""
    assert OromoNormalizer()("Waaqayyo Addaamiin uume") == "Waaqayyo Addaamiin uume"


def test_lowercasing_is_opt_in() -> None:
    assert OromoNormalizer(lowercase=True)("Waaqayyo") == "waaqayyo"


def test_lowercasing_still_preserves_doubling() -> None:
    assert OromoNormalizer(lowercase=True)("WAAQAYYO") == "waaqayyo"


def test_zero_width_characters_are_removed() -> None:
    assert OromoNormalizer()(f"gaar{chr(0x200B)}ii") == "gaarii"


def test_whitespace_is_collapsed_and_trimmed() -> None:
    assert OromoNormalizer()("  gaarii   dha  ") == "gaarii dha"


def test_the_doubling_guard_rejects_a_collapsing_transformation() -> None:
    """Negative control: prove the guard fires when doubling really is lost."""
    with pytest.raises(ValueError, match="phonemic"):
        assert_preserves_letter_doubling("laafaa", "lafa")


def test_the_doubling_guard_accepts_a_safe_transformation() -> None:
    assert_preserves_letter_doubling("  laafaa  ", "laafaa")


def test_doubling_profile_reports_run_lengths() -> None:
    assert letter_doubling_profile("laafaa") == [("a", 2), ("a", 2)]
    assert letter_doubling_profile("guddisuuf") == [("d", 2), ("u", 2)]


def test_amharic_text_is_not_mangled_by_the_oromo_normalizer() -> None:
    assert OromoNormalizer()("ሰላም") == "ሰላም"


def test_audit_trail_records_the_hudhaa_rule() -> None:
    result = OromoNormalizer().normalize("Qu’aana")
    assert result.edits_by_rule()["normalize_hudhaa"] == 1
    assert result.raw == "Qu’aana"
