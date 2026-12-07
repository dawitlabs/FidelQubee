"""The audit trail is the contract: raw text is preserved and edits are counted."""

from __future__ import annotations

from fidelqubee.normalization.rules import Rule, apply_rules


def _upper() -> Rule:
    return Rule("upper", "Uppercase", lambda t: (t.upper(), int(t != t.upper())))


def _drop_x() -> Rule:
    return Rule("drop_x", "Remove x", lambda t: (t.replace("x", ""), t.count("x")))


def test_raw_text_is_preserved_alongside_the_result() -> None:
    result = apply_rules("axbx", [_drop_x()])
    assert result.raw == "axbx"
    assert result.text == "ab"
    assert result.changed


def test_rules_run_in_order_and_each_reports_its_own_edits() -> None:
    result = apply_rules("axbx", [_drop_x(), _upper()])
    assert result.text == "AB"
    assert result.edits_by_rule() == {"drop_x": 2, "upper": 1}
    assert result.total_edits == 3


def test_rules_that_make_no_change_are_still_recorded() -> None:
    result = apply_rules("ab", [_drop_x()])
    assert not result.changed
    assert result.edits_by_rule() == {"drop_x": 0}


def test_empty_rule_sequence_is_an_identity() -> None:
    result = apply_rules("ሰላም", [])
    assert result.text == "ሰላም"
    assert result.applied == ()
