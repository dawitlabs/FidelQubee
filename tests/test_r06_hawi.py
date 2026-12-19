"""Round 06 trace and split regressions for Hawi's assigned workflow.

These tests connect corpus authorization, bidirectional example construction,
encoding, and pair-level dataset splitting.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from fidelqubee.collection.schema import ParallelRecord, Split
from fidelqubee.governance import training_manifest
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.governance.training_manifest import (
    TrainingManifest,
    UnauthorizedTrainingDataError,
)
from fidelqubee.inference.session import AMH_TO_GAZ, CONSERVATIVE, GAZ_TO_AMH
from fidelqubee.tokenization.pretrained import NLLB_DIR, load_nllb
from fidelqubee.training.authorization import (
    assert_disjoint_from_benchmark,
    assert_examples_authorized,
)
from fidelqubee.training.encoding import EncodingError, by_direction, encode, verify
from fidelqubee.training.examples import (
    build_examples,
    clean_target,
    content_hash,
    direction_counts,
    pair_ids,
    reverse_leakage,
    split_by_pair,
)
from tests.factories import build_record

AMHARIC_TEXT = "ይህ የአማርኛ ዓረፍተ ነገር ነው"
OROMO_TEXT = "Kun hima afaan Oromoo ti"

needs_tokenizer = pytest.mark.skipif(
    not (NLLB_DIR / "tokenizer.json").exists(),
    reason=f"{NLLB_DIR}/tokenizer.json not acquired; tokenizer artifacts are never committed",
)


def records(count: int) -> list[ParallelRecord]:
    """Create deterministic, authorized-source records for the trace tests."""
    return [
        build_record(
            f"{AMHARIC_TEXT} {index}",
            f"{OROMO_TEXT} {index}",
            dataset="tico19",
            split=Split.TRAIN,
        )
        for index in range(count)
    ]


def manifest_for(records_to_authorize: list[ParallelRecord]) -> TrainingManifest:
    return training_manifest.build(
        records_to_authorize,
        REGISTRY,
        (),
        generated_at="2026-12-08T00:00:00+00:00",
        corpus_path="tests/test_r06_hawi.py",
    )


def test_authorization_to_pair_split_trace_keeps_both_directions_together() -> None:
    authorized_records = records(20)
    manifest = manifest_for(authorized_records)
    examples = build_examples(authorized_records)
    lookup = {record.pair_id: record for record in authorized_records}

    assert_examples_authorized(examples, lookup, manifest, purpose="round-06 hawi trace")
    train, development = split_by_pair(examples, development_fraction=0.25, seed=19)

    assert reverse_leakage(train, development) == ()
    assert {example.direction.name for example in train} <= {
        AMH_TO_GAZ.name,
        GAZ_TO_AMH.name,
    }


def test_a_pair_outside_the_authorized_manifest_is_refused() -> None:
    authorized_records = records(3)
    manifest = manifest_for(authorized_records)

    intruder = build_record(
        "ሌላ ዓረፍተ ነገር",
        "Hima biraa",
        dataset="tico19",
        split=Split.TRAIN,
    )
    examples = build_examples([*authorized_records, intruder])
    lookup = {record.pair_id: record for record in [*authorized_records, intruder]}

    with pytest.raises(UnauthorizedTrainingDataError, match="outside the authorized"):
        assert_examples_authorized(examples, lookup, manifest, purpose="round-06 hawi trace")


def test_an_authorized_id_with_substituted_text_is_refused() -> None:
    authorized_records = records(3)
    manifest = manifest_for(authorized_records)
    swapped = replace(
        authorized_records[0],
        raw_am="ጽሑፍ ተቀይሯል",
        norm_am="ጽሑፍ ተቀይሯል",
    )
    lookup = {swapped.pair_id: swapped}
    lookup.update({record.pair_id: record for record in authorized_records[1:]})
    examples = build_examples(authorized_records)

    with pytest.raises(UnauthorizedTrainingDataError, match="not in the authorized"):
        assert_examples_authorized(examples, lookup, manifest, purpose="round-06 hawi trace")


def test_an_unresolved_dataset_license_keeps_records_out_of_the_manifest() -> None:
    source_records = records(2)
    unresolved = [
        build_record(
            f"{AMHARIC_TEXT} unresolved {index}",
            f"{OROMO_TEXT} unresolved {index}",
            dataset="aau_jw_bible",
            split=Split.TRAIN,
        )
        for index in range(2)
    ]
    manifest = manifest_for([*source_records[:2], *unresolved])

    assert manifest.authorized_pairs == 2
    assert manifest.refusal_totals()["training_permission_unresolved"] == 2


def test_a_held_out_record_is_not_authorized_for_training() -> None:
    held_out = [
        build_record(
            f"{AMHARIC_TEXT} held {index}",
            f"{OROMO_TEXT} held {index}",
            dataset="tico19",
            split=Split.TEST,
        )
        for index in range(2)
    ]
    manifest = manifest_for(held_out)

    assert manifest.authorized_pairs == 0
    assert manifest.refusal_totals()["held_out_split"] == 2


def test_a_training_sentence_shared_with_a_reserved_benchmark_is_refused() -> None:
    examples = build_examples(records(2))
    reserved = (examples[0].raw_target,)

    with pytest.raises(UnauthorizedTrainingDataError, match="reserved benchmark"):
        assert_disjoint_from_benchmark(examples, reserved, purpose="round-06 hawi trace")


def test_benchmark_disjointness_is_case_and_whitespace_insensitive() -> None:
    examples = build_examples(records(1))
    reserved = ("  " + examples[0].raw_target.upper() + "  ",)

    with pytest.raises(UnauthorizedTrainingDataError):
        assert_disjoint_from_benchmark(examples, reserved, purpose="round-06 hawi trace")


def test_an_empty_training_set_is_refused() -> None:
    manifest = manifest_for(records(2))

    with pytest.raises(UnauthorizedTrainingDataError, match="no examples"):
        assert_examples_authorized((), {}, manifest, purpose="round-06 hawi trace")


def test_an_authorized_example_without_a_corpus_record_is_refused() -> None:
    authorized_records = records(2)
    manifest = manifest_for(authorized_records)
    examples = build_examples(authorized_records)

    with pytest.raises(UnauthorizedTrainingDataError, match="have no corpus record"):
        assert_examples_authorized(examples, {}, manifest, purpose="round-06 hawi trace")


def test_pair_split_is_stable_across_example_order() -> None:
    examples = build_examples(records(30))
    first = split_by_pair(examples, development_fraction=0.2, seed=11)
    reversed_order = split_by_pair(tuple(reversed(examples)), development_fraction=0.2, seed=11)

    assert pair_ids(first[1]) == pair_ids(reversed_order[1])


def test_example_content_hash_is_order_invariant() -> None:
    examples = build_examples(records(4))

    assert content_hash(examples) == content_hash(tuple(reversed(examples)))


def test_source_preparation_and_target_cleaning_keep_distinct_roles() -> None:
    record = build_record(
        f"\u1240{chr(0x200B)}\u1275  \u1290\u12cd",
        "ba\u2019uu",
        dataset="tico19",
        split=Split.TRAIN,
    )
    examples = build_examples([record], preparation=CONSERVATIVE)
    forward = next(example for example in examples if example.direction.name == AMH_TO_GAZ.name)

    assert forward.source != forward.raw_source
    assert forward.target == forward.raw_target
    assert clean_target(f"ba{chr(0x200B)}'uu  nagaa") == "ba'uu nagaa"


@needs_tokenizer
def test_encoding_preserves_source_and_target_language_conditioning() -> None:
    tokenizer, _ = load_nllb()
    encoded = encode(
        build_examples(records(2)),
        tokenizer,
        max_source_tokens=64,
        max_target_tokens=64,
    )

    forward = [item for item in encoded if item.direction_name == AMH_TO_GAZ.name]
    backward = [item for item in encoded if item.direction_name == GAZ_TO_AMH.name]
    assert all(item.input_ids[0] == item.source_language_id for item in forward)
    assert all(item.labels[0] == item.target_language_id for item in forward)
    assert all(item.input_ids[0] == item.source_language_id for item in backward)
    assert all(item.labels[0] == item.target_language_id for item in backward)


@needs_tokenizer
def test_a_wrong_source_language_token_is_caught() -> None:
    tokenizer, _ = load_nllb()
    encoded = encode(
        build_examples(records(1)),
        tokenizer,
        max_source_tokens=64,
        max_target_tokens=64,
    )
    broken = replace(encoded[0], input_ids=(256_010, *encoded[0].input_ids[1:]))

    with pytest.raises(EncodingError, match="expected source language id"):
        verify((broken,), tokenizer)


@needs_tokenizer
def test_a_wrong_target_language_token_is_caught() -> None:
    tokenizer, _ = load_nllb()
    encoded = encode(
        build_examples(records(1)),
        tokenizer,
        max_source_tokens=64,
        max_target_tokens=64,
    )
    forward = next(item for item in encoded if item.direction_name == AMH_TO_GAZ.name)
    broken = replace(forward, labels=(256_136, *forward.labels[1:]))

    with pytest.raises(EncodingError, match="expected target language id"):
        verify((broken,), tokenizer)


def test_generation_groups_examples_by_direction() -> None:
    examples = build_examples(records(3))
    groups = by_direction(examples)

    assert [direction.name for direction, _ in groups] == [AMH_TO_GAZ.name, GAZ_TO_AMH.name]
    assert all(len(group) == 3 for _, group in groups)


def test_invalid_split_fraction_is_refused() -> None:
    examples = build_examples(records(4))

    with pytest.raises(ValueError, match="must lie in"):
        split_by_pair(examples, development_fraction=1.0, seed=1)


def test_reverse_leakage_reports_a_pair_shared_by_both_sides() -> None:
    examples = build_examples(records(4))

    assert reverse_leakage(examples[:2], examples[:2]) == (examples[0].pair_id,)


def test_reversed_examples_never_cross_the_pair_split_boundary() -> None:
    examples = build_examples(records(50))
    train, development = split_by_pair(examples, development_fraction=0.2, seed=7)

    assert reverse_leakage(train, development) == ()
    for portion in (train, development):
        for pair in pair_ids(portion):
            directions = [example.direction.name for example in portion if example.pair_id == pair]
            assert len(directions) == 2


def test_one_authorized_pair_becomes_two_directional_examples() -> None:
    examples = build_examples(records(1))

    assert len(examples) == 2
    assert len(pair_ids(examples)) == 1
    assert direction_counts(examples) == {AMH_TO_GAZ.name: 1, GAZ_TO_AMH.name: 1}
