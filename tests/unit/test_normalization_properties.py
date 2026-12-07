"""Auditability, idempotence and reversibility are three different properties.

Round 01 documentation described homophone folding as "reversible by flag",
conflating a configurable decision with an invertible transformation. Folding is
many-to-one, so it is irreversible. These tests pin each property separately so
the distinction cannot be lost again.
"""

from __future__ import annotations

import pytest

from fidelqubee.normalization import AmharicNormalizer, OromoNormalizer
from fidelqubee.normalization.amharic import HOMOPHONE_MAP


class TestIrreversibility:
    """Folding destroys information. No function of the output can invert it."""

    def test_distinct_inputs_collide_on_one_output(self) -> None:
        normalizer = AmharicNormalizer()
        assert normalizer("ሐ") == normalizer("ሀ") == "ሀ"
        assert normalizer("ሠ") == normalizer("ሰ") == "ሰ"
        assert normalizer("ዐ") == normalizer("አ") == "አ"
        assert normalizer("ፀ") == normalizer("ጸ") == "ጸ"

    def test_every_mapped_family_is_many_to_one(self) -> None:
        """For each mapping, source and target normalize to the same string."""
        normalizer = AmharicNormalizer()
        for source, target in HOMOPHONE_MAP.items():
            assert normalizer(source) == normalizer(target), (source, target)

    def test_the_output_alone_cannot_identify_the_input(self) -> None:
        """A folded corpus loses the orthographic distinction entirely."""
        normalizer = AmharicNormalizer()
        folded = {normalizer(c) for c in ("ሀ", "ሐ", "ኀ")}
        assert len(folded) == 1, "three distinct inputs must fold to one output"

    def test_raw_is_the_only_route_back(self) -> None:
        result = AmharicNormalizer().normalize("ሐሠዐፀ")
        assert result.raw == "ሐሠዐፀ"
        assert result.text == "ሀሰአጸ"
        assert result.raw != result.text


class TestIdempotence:
    """Normalizing twice equals normalizing once. Distinct from reversibility."""

    @pytest.mark.parametrize(
        "text",
        [
            "ሐሠዐፀ ኀኃ",
            "ሰላም፡ዓለም።",
            "  ሐ   ሠ  ",
            "ሰላም።።።",
            "Waaqayyo gaarii dha",
            "",
        ],
    )
    def test_amharic_normalization_is_idempotent(self, text: str) -> None:
        normalizer = AmharicNormalizer()
        once = normalizer(text)
        assert normalizer(once) == once

    @pytest.mark.parametrize(
        "text",
        ["laafaa guddisuuf", "Qu’aana", "  gaarii   dha  ", "ሰላም", ""],
    )
    def test_oromo_normalization_is_idempotent(self, text: str) -> None:
        normalizer = OromoNormalizer()
        once = normalizer(text)
        assert normalizer(once) == once

    def test_idempotence_holds_with_velar_folding_enabled(self) -> None:
        normalizer = AmharicNormalizer(fold_velar_h=True)
        once = normalizer("ኸኹኺ ሐሠ")
        assert normalizer(once) == once


class TestAuditability:
    """What happened is recorded, even though it cannot be undone."""

    def test_raw_is_retained_verbatim(self) -> None:
        raw = f"ሐ{chr(0x200B)} ሠ  "
        assert AmharicNormalizer().normalize(raw).raw == raw

    def test_every_rule_reports_an_edit_count(self) -> None:
        normalizer = AmharicNormalizer()
        result = normalizer.normalize("ሐሠ")
        counts = result.edits_by_rule()
        assert set(counts) == {r.name for r in normalizer.rules}
        assert counts["fold_homophones"] == 2

    def test_edit_counts_localize_the_lossy_step(self) -> None:
        """The audit trail identifies folding as the destructive rule."""
        result = AmharicNormalizer().normalize(f"ሐ{chr(0x200B)}")
        counts = result.edits_by_rule()
        assert counts["fold_homophones"] == 1
        assert counts["strip_zero_width"] == 1

    def test_disabling_folding_leaves_no_lossy_rule(self) -> None:
        normalizer = AmharicNormalizer(fold_homophones=False)
        assert "fold_homophones" not in {r.name for r in normalizer.rules}
        assert normalizer("ሐ") == "ሐ"


class TestOromoIsLossless:
    """Qubee normalization makes no many-to-one letter mapping, by design."""

    def test_letters_survive_normalization_unchanged(self) -> None:
        for word in ("lafa", "laafaa", "bade", "baddee", "jaala", "barre"):
            assert OromoNormalizer()(word) == word

    def test_hudhaa_unification_is_many_to_one_but_not_letter_loss(self) -> None:
        """Apostrophe variants unify, which loses encoding, not phonemes."""
        normalizer = OromoNormalizer()
        assert normalizer("Qu’aana") == normalizer("Quʼaana") == "Qu'aana"
        assert normalizer("Qu'aana").count("'") == 1
