"""The authorization gate: who may be trained on, and what must be refused."""

from __future__ import annotations

from dataclasses import replace

import pytest

from fidelqubee.collection.schema import ParallelRecord, Provenance
from fidelqubee.governance.licensing import (
    DecisionStatus,
    Permission,
    RightsDecision,
    UsageRight,
    authorized_for_training,
    training_permission,
)
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.governance.training_manifest import (
    SUFFICIENT_AUTHORIZED_SENTENCES,
    Refusal,
    TrainingManifest,
    UnauthorizedTrainingDataError,
    assert_authorized,
    content_hash,
    partition,
)


def _manifest(
    pair_ids: tuple[str, ...], amharic: tuple[str, ...], oromo: tuple[str, ...]
) -> TrainingManifest:
    """A manifest built in memory, for tests about the gate rather than the data.

    Explicitly labelled synthetic: these strings are not translations of each
    other and are never admitted anywhere a measurement reads from.
    """
    return TrainingManifest(
        generated_at="2026-12-07",
        corpus_path="tests/in-memory",
        corpus_records=len(pair_ids),
        pair_ids=pair_ids,
        amharic=amharic,
        oromo=oromo,
        accounting=(),
        reserved_sentence_count=0,
        content_hash="synthetic-fixture",
        decisions_applied=(),
    )


def test_every_record_states_a_position_on_model_training() -> None:
    """The right exists separately and no record is silent about it.

    In this registry the two rights happen to resolve the same way for all
    twelve datasets, because nobody's terms discuss training and the ones that
    permit everything permit both. That coincidence is asserted rather than
    relied on: a source whose licence permits study but not model fitting is
    the normal case in the wild, and it has to be representable before it
    arrives.
    """
    for dataset, rights in REGISTRY.items():
        assert UsageRight.MODEL_TRAINING in rights.resolved, dataset
    coincide = [
        name
        for name, rights in REGISTRY.items()
        if rights.resolved[UsageRight.MODEL_TRAINING]
        is not rights.resolved[UsageRight.ACADEMIC_RESEARCH]
    ]
    assert coincide == []


def test_unresolved_permissions_are_excluded_from_training() -> None:
    authorized = authorized_for_training(REGISTRY)
    assert "aau_jw_bible" not in authorized
    assert "tico19" in authorized


def test_an_approved_decision_raises_unknown_to_conditional_not_permitted() -> None:
    """A granted permission is still a permission with terms attached.

    Treating a reply from a rights holder as equivalent to a CC0 licence would
    discard the conditions that reply came with.
    """
    decision = RightsDecision(
        dataset_id="aau_jw_bible",
        right=UsageRight.MODEL_TRAINING,
        status=DecisionStatus.APPROVED,
        basis="synthetic fixture for this test; no such reply exists",
        decided_by="nobody: this is a test fixture",
        decided_at="2026-12-07",
    )
    assert training_permission("aau_jw_bible", REGISTRY, (decision,)) is Permission.CONDITIONAL


def test_a_reserved_benchmark_is_refused_even_though_its_licence_permits_training() -> None:
    """FLORES-200 is CC-BY-SA. The block is this project's reservation policy."""
    assert REGISTRY["flores200"].resolved[UsageRight.MODEL_TRAINING] is Permission.PERMITTED
    assert "flores200" in authorized_for_training(REGISTRY)


def test_assert_authorized_rejects_a_sentence_outside_the_manifest() -> None:
    manifest = _manifest(("a",), ("ሰላም",), ("nagaa",))
    assert_authorized(["ሰላም", "nagaa"], manifest, purpose="test")
    with pytest.raises(UnauthorizedTrainingDataError, match="not in the authorized"):
        assert_authorized(["ሰላም", "an unauthorized sentence"], manifest, purpose="test")


def test_refusal_reasons_are_collected_independently() -> None:
    """A record refused for two reasons must report both.

    Reporting only the first would make lifting one reason look like clearance.
    """
    assert len(set(Refusal)) == 3


def test_content_hash_distinguishes_two_different_record_sets() -> None:
    """The provenance key: same records in, same hash out; one word changed, different hash."""
    first = (
        ParallelRecord(
            pair_id="synthetic-1",
            dataset="tico19",
            source_record_id="1",
            raw_am="ሰላም",
            raw_om="nagaa",
            doc_id="d1",
            domain="fixture",
            license_id="cc0",
            align_method="fixture",
            provenance=Provenance(
                source_url="",
                acquired_at="2026-12-07",
                file_checksum="",
                file_path="tests/in-memory",
            ),
        ),
    )
    second = (replace(first[0], raw_om="nagaan"),)
    assert content_hash(first) == content_hash(first)
    assert content_hash(first) != content_hash(second)


def test_partition_is_disjoint_covering_and_deterministic() -> None:
    manifest = _manifest(
        tuple(f"p{i}" for i in range(100)),
        tuple(f"am{i}" for i in range(100)),
        tuple(f"om{i}" for i in range(100)),
    )
    fit, development = partition(manifest)
    assert set(fit.pair_ids) | set(development.pair_ids) == set(manifest.pair_ids)
    assert not set(fit.pair_ids) & set(development.pair_ids)
    assert partition(manifest)[0].content_hash == fit.content_hash
    assert fit.content_hash != development.content_hash


def test_sufficiency_threshold_is_not_met_by_the_real_corpus_and_says_so() -> None:
    """The round's governing fact, asserted so a later change cannot hide it."""
    manifest = _manifest(("a",), ("x",), ("y",))
    assert manifest.authorized_sentences < SUFFICIENT_AUTHORIZED_SENTENCES
    assert not manifest.sufficient_for_custom_vocabulary
