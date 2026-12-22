"""Tests for the usage-rights registry and the governance gate.

The gate exists to stop data entering a training split on the strength of being
downloadable. Each test here plants one way that could happen and asserts the
gate refuses: an unassessed source, a source whose only backer is an aggregator,
an unresolved right, and an approval nobody signed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fidelqubee.governance import licensing
from fidelqubee.governance.licensing import (
    AGGREGATOR_ROLE,
    DecisionStatus,
    LicenceEvidence,
    Permission,
    RightsDecision,
    RightsError,
    RightsRecord,
    SourceRights,
    UsageRight,
)
from fidelqubee.governance.registry import MODEL_RIGHTS, REGISTRY

RESEARCH = UsageRight.ACADEMIC_RESEARCH


def _holder(party: str, permission: Permission, *, right: UsageRight = RESEARCH) -> RightsRecord:
    return RightsRecord(
        party=party,
        role="rights_holder",
        licence_label="test",
        permissions={right: permission},
    )


def test_resolve_takes_the_most_restrictive_answer() -> None:
    stack = (_holder("lenient", Permission.PERMITTED), _holder("strict", Permission.PROHIBITED))
    assert licensing.resolve(stack)[RESEARCH] is Permission.PROHIBITED


def test_unknown_outranks_conditional_so_silence_is_not_consent() -> None:
    stack = (
        _holder("compiler", Permission.CONDITIONAL),
        _holder("rights holder", Permission.UNKNOWN),
    )
    assert licensing.resolve(stack)[RESEARCH] is Permission.UNKNOWN


def test_an_empty_stack_grants_nothing() -> None:
    resolved = licensing.resolve(())
    assert set(resolved.values()) == {Permission.UNKNOWN}


def test_an_aggregator_neither_grants_nor_withholds() -> None:
    aggregator = RightsRecord(
        party="OPUS",
        role=AGGREGATOR_ROLE,
        licence_label="aggregator",
        permissions={RESEARCH: Permission.PROHIBITED},
    )
    stack = (aggregator, _holder("real holder", Permission.PERMITTED))
    assert licensing.resolve(stack)[RESEARCH] is Permission.PERMITTED


def test_a_stack_of_only_aggregators_resolves_to_unknown() -> None:
    aggregator = RightsRecord(
        party="OPUS",
        role=AGGREGATOR_ROLE,
        licence_label="aggregator",
        permissions={RESEARCH: Permission.PERMITTED},
    )
    source = SourceRights(dataset_id="d", stack=(aggregator,))
    assert source.resolved[RESEARCH] is Permission.UNKNOWN
    assert source.binding_party(RESEARCH) == "nobody with standing has stated a position"


def test_binding_party_names_whoever_imposed_the_restriction() -> None:
    source = SourceRights(
        dataset_id="d",
        stack=(
            _holder("compiler", Permission.CONDITIONAL),
            _holder("underlying owner", Permission.PROHIBITED),
        ),
    )
    assert source.binding_party(RESEARCH) == "underlying owner"


def test_a_right_absent_from_the_mapping_is_unknown() -> None:
    record = RightsRecord(party="p", role="rights_holder", licence_label="l", permissions={})
    assert record.permission(UsageRight.COMMERCIAL_USE) is Permission.UNKNOWN


def test_quarantine_reason_forces_quarantine_even_when_research_is_permitted() -> None:
    source = SourceRights(
        dataset_id="d",
        stack=(_holder("holder", Permission.PERMITTED),),
        quarantine_reason="provenance cannot be established per sentence",
    )
    assert source.usable_for_research
    assert source.quarantined


def _registry_of(*sources: SourceRights) -> dict[str, SourceRights]:
    return {s.dataset_id: s for s in sources}


def test_gate_refuses_a_dataset_with_no_rights_record() -> None:
    with pytest.raises(RightsError, match="no rights record"):
        licensing.assert_training_rights(["mystery_corpus"], {})


def test_gate_refuses_a_dataset_whose_research_right_is_unknown() -> None:
    registry = _registry_of(SourceRights("d", (_holder("holder", Permission.UNKNOWN),)))
    with pytest.raises(RightsError, match="without an academic"):
        licensing.assert_training_rights(["d"], registry)


def test_gate_refuses_a_quarantined_dataset() -> None:
    registry = _registry_of(
        SourceRights("d", (_holder("holder", Permission.PERMITTED),), quarantine_reason="mined")
    )
    with pytest.raises(RightsError, match="without an academic"):
        licensing.assert_training_rights(["d"], registry)


def test_gate_passes_a_fully_permitted_dataset() -> None:
    registry = _registry_of(SourceRights("d", (_holder("holder", Permission.PERMITTED),)))
    licensing.assert_training_rights(["d"], registry)


def test_an_approved_decision_clears_an_unresolved_right() -> None:
    registry = _registry_of(SourceRights("d", (_holder("holder", Permission.UNKNOWN),)))
    approved = RightsDecision(
        dataset_id="d",
        right=RESEARCH,
        status=DecisionStatus.APPROVED,
        basis="institutional text-and-data-mining exception",
        decided_by="project owner",
        decided_at="2026-12-07",
    )
    licensing.assert_training_rights(["d"], registry, (approved,))


def test_a_pending_decision_does_not_clear_anything() -> None:
    registry = _registry_of(SourceRights("d", (_holder("holder", Permission.UNKNOWN),)))
    pending = RightsDecision(
        dataset_id="d",
        right=RESEARCH,
        status=DecisionStatus.PENDING,
        basis="",
        question="Does the university accept a research exception as the basis?",
    )
    with pytest.raises(RightsError, match="without an academic"):
        licensing.assert_training_rights(["d"], registry, (pending,))


def test_a_decision_for_a_different_right_does_not_clear_research_use() -> None:
    registry = _registry_of(SourceRights("d", (_holder("holder", Permission.UNKNOWN),)))
    elsewhere = RightsDecision(
        dataset_id="d",
        right=UsageRight.MODEL_WEIGHT_PUBLICATION,
        status=DecisionStatus.APPROVED,
        basis="local demonstration only",
        decided_by="project owner",
        decided_at="2026-12-07",
    )
    with pytest.raises(RightsError, match="without an academic"):
        licensing.assert_training_rights(["d"], registry, (elsewhere,))


def test_an_approval_must_name_who_signed_it() -> None:
    with pytest.raises(ValueError, match="who decided it"):
        RightsDecision(
            dataset_id="d",
            right=RESEARCH,
            status=DecisionStatus.APPROVED,
            basis="someone said it was fine",
        )


def test_a_pending_decision_must_state_its_question() -> None:
    with pytest.raises(ValueError, match="state the question"):
        RightsDecision(dataset_id="d", right=RESEARCH, status=DecisionStatus.PENDING, basis="")


def test_parse_decisions_rejects_a_non_list() -> None:
    with pytest.raises(ValueError, match="JSON list"):
        licensing.parse_decisions({"dataset_id": "d"})


def test_parse_decisions_rejects_a_non_object_entry() -> None:
    with pytest.raises(ValueError, match="must be an object"):
        licensing.parse_decisions(["aau_jw_bible"])


def test_parse_decisions_rejects_an_unknown_right() -> None:
    with pytest.raises(ValueError):
        licensing.parse_decisions(
            [{"dataset_id": "d", "right": "world_domination", "status": "pending"}]
        )


def test_shipped_decisions_file_parses_and_is_all_pending() -> None:
    payload = json.loads(Path("data/configs/rights-decisions.json").read_text(encoding="utf-8"))
    decisions = licensing.parse_decisions(payload)
    assert decisions
    assert all(d.status is DecisionStatus.PENDING for d in decisions), (
        "no rights decision has been approved by a human; an approved entry in "
        "this file must be signed and dated by the owner"
    )


def test_the_jehovahs_witnesses_corpora_are_bound_by_the_underlying_rights_holder() -> None:
    """Pins Round 03's central governance finding so it cannot be edited away."""
    for dataset in ("aau_jw_bible", "aau_jw_daily"):
        source = REGISTRY[dataset]
        assert source.resolved[RESEARCH] is Permission.UNKNOWN
        assert source.resolved[UsageRight.COMMERCIAL_USE] is Permission.PROHIBITED
        assert source.resolved[UsageRight.DATASET_REDISTRIBUTION] is Permission.PROHIBITED
        assert "Watch Tower" in source.binding_party(UsageRight.DATASET_REDISTRIBUTION)


def test_the_compiler_is_recorded_as_not_being_the_rights_holder() -> None:
    parties = {r.party: r.role for r in REGISTRY["aau_jw_bible"].stack}
    assert parties["Addis Ababa University (AAUThematic4LT repository)"] == "redistributor"
    assert parties["Watch Tower Bible and Tract Society of Pennsylvania"] == "rights_holder"


def test_only_tico19_has_every_right_granted() -> None:
    fully_open = {
        key
        for key, source in REGISTRY.items()
        if set(source.resolved.values()) == {Permission.PERMITTED}
    }
    assert fully_open == {"tico19"}


def test_every_crawl_derived_source_is_quarantined() -> None:
    for key in ("opus_nllb", "opus_multiccaligned", "opus_xlent"):
        assert REGISTRY[key].quarantined
        assert "crawl" in REGISTRY[key].quarantine_reason.lower()


def test_every_registry_entry_cites_evidence_or_states_why_it_cannot() -> None:
    for key, source in REGISTRY.items():
        grantors = [r for r in source.stack if r.role != AGGREGATOR_ROLE]
        assert grantors, f"{key} has no party with standing in its stack"
        for record in grantors:
            assert record.evidence or record.note, (
                f"{key}: {record.party} carries neither a quote nor a note "
                "explaining why none could be read"
            )


def test_nllb_is_recorded_as_noncommercial_and_mbart_as_permissive() -> None:
    nllb = MODEL_RIGHTS["nllb-200-distilled-600M"]
    mbart = MODEL_RIGHTS["mbart-large-50"]
    assert nllb.permission(UsageRight.COMMERCIAL_USE) is Permission.PROHIBITED
    assert mbart.permission(UsageRight.COMMERCIAL_USE) is Permission.PERMITTED


def test_evidence_carries_a_retrieval_date() -> None:
    quotes = [e for source in REGISTRY.values() for record in source.stack for e in record.evidence]
    assert quotes
    assert all(e.retrieved and e.url for e in quotes)


def test_inventory_counts_every_source_once_per_right() -> None:
    report = licensing.inventory(REGISTRY)
    totals = report["permission_totals"]
    assert isinstance(totals, dict)
    for right, counts in totals.items():
        assert sum(counts.values()) == len(REGISTRY), right


def test_licence_evidence_round_trips_its_fields() -> None:
    evidence = LicenceEvidence(quote="q", url="u", retrieved="2026-12-07")
    assert evidence.describe() == {"quote": "q", "url": "u", "retrieved": "2026-12-07"}
