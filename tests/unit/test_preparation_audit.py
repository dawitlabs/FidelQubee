"""Preparation.audit: the record a page shows is the text the model was given."""

from __future__ import annotations

import pytest

from fidelqubee.inference.session import CONSERVATIVE, FOLDED, PUNCTUATED, RAW, Preparation
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ

PROBES = (
    ("ሠላም  ዓለም", AMHARIC),
    ("ሰላም፡ዓለም።።", AMHARIC),
    ("Qu’aana  laafaa", GAZ),
    ("Akkam jirtu?", GAZ),
)


@pytest.mark.parametrize("preparation", [RAW, CONSERVATIVE, FOLDED, PUNCTUATED])
@pytest.mark.parametrize(("text", "language"), PROBES)
def test_the_audit_text_is_exactly_what_prepare_returns(
    preparation: Preparation, text: str, language: str
) -> None:
    audit = preparation.audit(text, language)
    assert audit.text == preparation.prepare(text, language)
    assert audit.raw == text


def test_raw_preparation_runs_no_rules_and_changes_nothing() -> None:
    audit = RAW.audit("Qu’aana  laafaa", GAZ)
    assert audit.applied == ()
    assert not audit.changed
    assert RAW.rules(GAZ) == ()


def test_the_audit_names_each_rule_that_changed_the_text() -> None:
    audit = CONSERVATIVE.audit("Qu’aana  laafaa", GAZ)
    assert audit.text == "Qu'aana laafaa"
    changed = {rule: edits for rule, edits in audit.edits_by_rule().items() if edits}
    assert changed == {"normalize_hudhaa": 1, "collapse_whitespace": 1}


def test_the_rules_listed_are_the_rules_the_audit_ran() -> None:
    for preparation in (CONSERVATIVE, FOLDED):
        for language in (AMHARIC, GAZ):
            names = [rule.name for rule in preparation.rules(language)]
            ran = [step.rule for step in preparation.audit("x", language).applied]
            assert names == ran


def test_homophones_are_folded_only_by_the_folded_preparation() -> None:
    assert CONSERVATIVE.audit("ሠላም", AMHARIC).text == "ሠላም"
    assert FOLDED.audit("ሠላም", AMHARIC).text == "ሰላም"
    assert "fold_homophones" not in [rule.name for rule in CONSERVATIVE.rules(AMHARIC)]


def test_the_translator_reads_wordspace_punctuation_and_the_benchmark_does_not() -> None:
    text = "ስብሰባው በ9፡30 ይጀምራል፡፡"
    assert PUNCTUATED.prepare(text, AMHARIC) == "ስብሰባው በ9:30 ይጀምራል።"
    assert CONSERVATIVE.prepare(text, AMHARIC) == "ስብሰባው በ9 30 ይጀምራል"
    assert PUNCTUATED.prepare("Sa'aatii 9:30", GAZ) == CONSERVATIVE.prepare("Sa'aatii 9:30", GAZ)


def test_only_the_new_preparation_names_the_new_rules_in_its_record() -> None:
    """The configuration hash reads describe(): the older three must not change."""
    assert PUNCTUATED.describe()["reads_wordspace_punctuation"] is True
    for preparation in (RAW, CONSERVATIVE, FOLDED):
        assert "reads_wordspace_punctuation" not in preparation.describe()
