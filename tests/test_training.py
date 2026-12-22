"""Gates over the Round 06 training path, each with a negative control.

Every test here exists because the failure it describes is silent. A wrong
language token, a label padded with the tokenizer's pad id, a frozen parameter
that moved under weight decay, an adapter attached to the wrong base checkpoint,
a resumed run under an edited configuration: none of them raises anything, none
of them makes a loss curve look unusual, and each produces a model that
translates badly for a reason no artifact would record.

Tests needing the pinned tokenizer are skipped when it has not been acquired,
following :mod:`tests.test_published_language_ids`. Tests needing the 2.46 GB
checkpoint are marked ``integration`` and deselected in CI.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import NllbTokenizer

from fidelqubee.collection.schema import ParallelRecord, Split
from fidelqubee.evaluation import comparison
from fidelqubee.evaluation.metrics import MetricError
from fidelqubee.evaluation.runner import load_benchmark
from fidelqubee.governance import training_manifest
from fidelqubee.governance.licensing import (
    TRANSFERABLE_TO_REMOTE,
    Permission,
    UsageRight,
    resolve,
)
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.governance.training_manifest import (
    TrainingManifest,
    UnauthorizedTrainingDataError,
)
from fidelqubee.inference.artifacts import ArtifactFile, ModelArtifacts
from fidelqubee.inference.session import AMH_TO_GAZ, CONSERVATIVE, GAZ_TO_AMH, RAW
from fidelqubee.models.parameter_efficient import tiny_model
from fidelqubee.tokenization.pretrained import NLLB_DIR, load_nllb
from fidelqubee.training import loop
from fidelqubee.training.adapter import AdapterCard, AdapterError, assert_compatible
from fidelqubee.training.authorization import (
    assert_disjoint_from_benchmark,
    assert_examples_authorized,
)
from fidelqubee.training.config import ConfigError, ExperimentConfig
from fidelqubee.training.dataset import TranslationDataset
from fidelqubee.training.encoding import (
    LABEL_PAD,
    EncodingError,
    by_direction,
    encode,
    frozen_parameter_fingerprint,
    truncation_report,
    verify,
)
from fidelqubee.training.examples import (
    ExampleError,
    build_examples,
    clean_target,
    content_hash,
    direction_counts,
    pair_ids,
    reverse_leakage,
    split_by_pair,
)
from fidelqubee.training.selection import (
    PRETRAINED,
    REGRESSION_TOLERANCE,
    Candidate,
    SelectionError,
    candidate_from_evaluation,
    select,
)
from tests.factories import build_record

needs_tokenizer = pytest.mark.skipif(
    not (NLLB_DIR / "tokenizer.json").exists(),
    reason=f"{NLLB_DIR}/tokenizer.json not acquired; tokenizer artifacts are never committed",
)

AMHARIC_TEXT = "ይህ የአማርኛ ዓረፍተ ነገር ነው"
OROMO_TEXT = "Kun hima afaan Oromoo ti"


@pytest.fixture(scope="module")
def tokenizer() -> NllbTokenizer:
    loaded, _ = load_nllb()
    return loaded


def _records(
    count: int, *, dataset: str = "tico19", split: Split = Split.TRAIN
) -> list[ParallelRecord]:
    return [
        build_record(
            f"{AMHARIC_TEXT} {index}",
            f"{OROMO_TEXT} {index}",
            dataset=dataset,
            split=split,
        )
        for index in range(count)
    ]


def _manifest(records: list[ParallelRecord], reserved: tuple[str, ...] = ()) -> TrainingManifest:
    return training_manifest.build(
        records,
        REGISTRY,
        reserved,
        generated_at="2026-12-08T00:00:00+00:00",
        corpus_path="tests",
    )


# --- bidirectional example construction -------------------------------------


def test_one_pair_becomes_two_examples_not_two_pairs() -> None:
    examples = build_examples(_records(3))
    assert len(examples) == 6
    assert len(pair_ids(examples)) == 3
    assert direction_counts(examples) == {AMH_TO_GAZ.name: 3, GAZ_TO_AMH.name: 3}


def test_both_directions_of_a_pair_share_its_identifier() -> None:
    examples = build_examples(_records(1))
    assert {e.pair_id for e in examples} == {examples[0].pair_id}
    assert {e.example_id for e in examples} == {
        f"{examples[0].pair_id}:{AMH_TO_GAZ.name}",
        f"{examples[0].pair_id}:{GAZ_TO_AMH.name}",
    }


def test_source_is_prepared_and_target_is_not_normalized() -> None:
    # The conservative preparation strips invisible characters, collapses
    # whitespace, and rewrites the Oromo typographic apostrophe to the ASCII
    # one. It does not fold Fidel homophones; `folded` does that, and no
    # reported baseline uses it.
    record = build_record(
        f"\u1240{chr(0x200B)}\u1275  \u1290\u12cd",
        "ba\u2019uu",
        dataset="tico19",
        split=Split.TRAIN,
    )
    forward = next(
        e
        for e in build_examples([record], preparation=CONSERVATIVE)
        if e.direction.name == AMH_TO_GAZ.name
    )
    backward = next(
        e
        for e in build_examples([record], preparation=CONSERVATIVE)
        if e.direction.name == GAZ_TO_AMH.name
    )
    assert forward.source == "\u1240\u1275 \u1290\u12cd"
    assert forward.source != forward.raw_source
    # The Oromo side is prepared when it is the source, so its apostrophe folds.
    assert backward.source == "ba'uu"
    # As a target it is not: references are never normalized at scoring time, so
    # a model trained on rewritten targets would be taught to disagree with the
    # benchmark it is scored against.
    assert forward.target == "ba\u2019uu"
    assert forward.target == forward.raw_target


def test_training_targets_keep_phonemic_length_and_gemination() -> None:
    # Vowel length and gemination are phonemic in Afaan Oromoo. A target-side
    # transformation that collapsed either would teach the model to produce a
    # different word, so the only target cleaning is invisible-character
    # stripping and whitespace collapsing.
    record = build_record(
        "\u12eb\u1205 \u1290\u12cd", "Baalli dheeraa jiraachuu", dataset="tico19", split=Split.TRAIN
    )
    forward = next(e for e in build_examples([record]) if e.direction.name == AMH_TO_GAZ.name)
    assert forward.target == "Baalli dheeraa jiraachuu"
    assert clean_target("Baalli dheeraa jiraachuu") == "Baalli dheeraa jiraachuu"


def test_clean_target_strips_invisibles_without_folding() -> None:
    assert clean_target(f"ba{chr(0x200B)}'uu  nagaa") == "ba'uu nagaa"


def test_a_record_missing_a_side_is_refused() -> None:
    record = replace(build_record(dataset="tico19", split=Split.TRAIN), raw_om="   ")
    with pytest.raises(ExampleError, match="no usable 'raw_om'"):
        build_examples([record])


def test_example_content_hash_is_order_invariant_and_edit_sensitive() -> None:
    examples = build_examples(_records(4))
    assert content_hash(examples) == content_hash(tuple(reversed(examples)))
    edited = (replace(examples[0], target=examples[0].target + "!"), *examples[1:])
    assert content_hash(edited) != content_hash(examples)


def test_preparation_changes_the_example_hash() -> None:
    # Text the preparation actually transforms: a zero-width space on the
    # Amharic side and a typographic apostrophe on the Oromo one. On text it
    # leaves alone the two hashes agree, which is correct and would make this a
    # vacuous test.
    records = [
        build_record(
            f"\u12eb\u1205{chr(0x200B)} \u1290\u12cd {index}",
            f"ba\u2019uu {index}",
            dataset="tico19",
            split=Split.TRAIN,
        )
        for index in range(3)
    ]
    raw = build_examples(records, preparation=RAW)
    conservative = build_examples(records, preparation=CONSERVATIVE)
    assert content_hash(raw) != content_hash(conservative)


# --- splits and reverse-direction leakage -----------------------------------


def test_split_by_pair_never_separates_a_pair_from_its_reverse() -> None:
    examples = build_examples(_records(50))
    train, development = split_by_pair(examples, development_fraction=0.2, seed=7)
    assert reverse_leakage(train, development) == ()
    assert len(pair_ids(train)) + len(pair_ids(development)) == 50
    for portion in (train, development):
        for pair in pair_ids(portion):
            assert sum(1 for e in portion if e.pair_id == pair) == 2


def test_split_by_pair_is_a_function_of_the_seed_alone() -> None:
    examples = build_examples(_records(30))
    first = split_by_pair(examples, development_fraction=0.2, seed=11)
    again = split_by_pair(tuple(reversed(examples)), development_fraction=0.2, seed=11)
    assert pair_ids(first[1]) == pair_ids(again[1])
    other = split_by_pair(examples, development_fraction=0.2, seed=12)
    assert pair_ids(first[1]) != pair_ids(other[1])


def test_a_split_leaving_one_side_empty_is_refused() -> None:
    examples = build_examples(_records(4))
    with pytest.raises(ValueError, match="non-empty"):
        split_by_pair(examples, development_fraction=0.01, seed=1)
    with pytest.raises(ValueError, match="must lie in"):
        split_by_pair(examples, development_fraction=1.0, seed=1)


def test_reverse_leakage_reports_a_pair_on_both_sides() -> None:
    examples = build_examples(_records(4))
    leaked = reverse_leakage(examples[:2], examples[:2])
    assert leaked == (examples[0].pair_id,)


# --- authorization ----------------------------------------------------------


def test_an_unauthorized_pair_id_is_refused() -> None:
    authorized = _records(3)
    manifest = _manifest(authorized)
    intruder = build_record("ሌላ ዓረፍተ ነገር", "Hima biraa", dataset="tico19", split=Split.TRAIN)
    examples = build_examples([*authorized, intruder])
    lookup = {r.pair_id: r for r in [*authorized, intruder]}
    with pytest.raises(UnauthorizedTrainingDataError, match="outside the authorized"):
        assert_examples_authorized(examples, lookup, manifest, purpose="test")


def test_an_authorized_id_carrying_substituted_text_is_refused() -> None:
    authorized = _records(3)
    manifest = _manifest(authorized)
    swapped = {
        r.pair_id: (replace(r, norm_am="ጽሑፍ ተቀይሯል", raw_am="ጽሑፍ ተቀይሯል") if index == 0 else r)
        for index, r in enumerate(authorized)
    }
    examples = build_examples(authorized)
    with pytest.raises(UnauthorizedTrainingDataError, match="not in the authorized"):
        assert_examples_authorized(examples, swapped, manifest, purpose="test")


def test_an_unresolved_licence_keeps_a_record_out_of_the_manifest() -> None:
    records = [
        *_records(2, dataset="tico19"),
        *_records(2, dataset="aau_jw_bible"),
    ]
    manifest = _manifest(records)
    assert manifest.authorized_pairs == 2
    assert manifest.refusal_totals()["training_permission_unresolved"] == 2


def test_a_training_sentence_shared_with_a_benchmark_is_refused() -> None:
    records = _records(2)
    examples = build_examples(records)
    reserved = (examples[0].raw_target,)
    with pytest.raises(UnauthorizedTrainingDataError, match="reserved benchmark"):
        assert_disjoint_from_benchmark(examples, reserved, purpose="test")


def test_benchmark_disjointness_ignores_case_and_whitespace() -> None:
    records = _records(1)
    examples = build_examples(records)
    reserved = ("  " + examples[0].raw_target.upper() + "  ",)
    with pytest.raises(UnauthorizedTrainingDataError):
        assert_disjoint_from_benchmark(examples, reserved, purpose="test")


def test_an_empty_training_set_is_refused_rather_than_passed() -> None:
    manifest = _manifest(_records(2))
    with pytest.raises(UnauthorizedTrainingDataError, match="no examples"):
        assert_examples_authorized((), {}, manifest, purpose="test")


# --- encoding and conditioning ---------------------------------------------


@needs_tokenizer
def test_encoded_source_and_labels_carry_their_own_direction(tokenizer: NllbTokenizer) -> None:
    examples = build_examples(_records(2))
    encoded = encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64)
    assert len(encoded) == 4
    for item in encoded:
        assert item.input_ids[0] == item.source_language_id
        assert item.labels[0] == item.target_language_id
    forward = [i for i in encoded if i.direction_name == AMH_TO_GAZ.name]
    backward = [i for i in encoded if i.direction_name == GAZ_TO_AMH.name]
    assert {i.source_language_id for i in forward} == {256_009}
    assert {i.target_language_id for i in forward} == {256_135}
    assert {i.source_language_id for i in backward} == {256_135}
    assert {i.target_language_id for i in backward} == {256_009}


@needs_tokenizer
def test_a_wrong_source_language_token_is_caught(tokenizer: NllbTokenizer) -> None:
    examples = build_examples(_records(1))
    encoded = encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64)
    # 256010 is apc_Arab, North Levantine Arabic: a real id for another language,
    # which is exactly the defect ADR-008 records. Validity is not correctness.
    broken = replace(encoded[0], input_ids=(256_010, *encoded[0].input_ids[1:]))
    with pytest.raises(EncodingError, match="expected source language id 256009"):
        verify((broken,), tokenizer)


@needs_tokenizer
def test_a_wrong_target_language_token_is_caught(tokenizer: NllbTokenizer) -> None:
    examples = build_examples(_records(1))
    encoded = encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64)
    forward = next(i for i in encoded if i.direction_name == AMH_TO_GAZ.name)
    # 256136 is ory_Orya, Odia: Round 04's id for gaz_Latn.
    broken = replace(forward, labels=(256_136, *forward.labels[1:]))
    with pytest.raises(EncodingError, match="expected target language id 256135"):
        verify((broken,), tokenizer)


@needs_tokenizer
def test_labels_holding_the_ignore_id_before_collation_are_caught(tokenizer: NllbTokenizer) -> None:
    examples = build_examples(_records(1))
    encoded = encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64)
    # Placed before the final EOS, so the ignore-id check is what fires rather
    # than the missing-EOS check that an appended -100 would trip first.
    labels = encoded[0].labels
    broken = replace(encoded[0], labels=(*labels[:-1], LABEL_PAD, labels[-1]))
    with pytest.raises(EncodingError, match="already contain -100"):
        verify((broken,), tokenizer)


@needs_tokenizer
def test_a_mask_that_disagrees_with_the_ids_is_caught(tokenizer: NllbTokenizer) -> None:
    examples = build_examples(_records(1))
    encoded = encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64)
    with pytest.raises(EncodingError, match="mask of"):
        verify((replace(encoded[0], attention_mask=(1, 1)),), tokenizer)
    with pytest.raises(EncodingError, match="zero in its mask"):
        verify(
            (replace(encoded[0], attention_mask=(0,) * len(encoded[0].input_ids)),),
            tokenizer,
        )


@needs_tokenizer
def test_truncation_is_measured_and_not_inferred_from_the_limit(tokenizer: NllbTokenizer) -> None:
    long_amharic = " ".join([AMHARIC_TEXT] * 20)
    record = build_record(long_amharic, OROMO_TEXT, dataset="tico19", split=Split.TRAIN)
    encoded = encode(
        build_examples([record]),
        tokenizer,
        max_source_tokens=16,
        max_target_tokens=16,
    )
    forward = next(i for i in encoded if i.direction_name == AMH_TO_GAZ.name)
    assert forward.source_truncated
    assert forward.source_tokens == 16
    assert forward.source_tokens_untruncated > 16
    report = truncation_report(encoded, max_source_tokens=16, max_target_tokens=16)
    assert report["source_truncated"] == 1
    assert report["examples"] == 2


@needs_tokenizer
def test_an_example_exactly_at_the_limit_is_not_reported_as_truncated(
    tokenizer: NllbTokenizer,
) -> None:
    examples = build_examples(_records(1))
    natural = encode(examples, tokenizer, max_source_tokens=512, max_target_tokens=512)
    exact = natural[0].source_tokens
    encoded = encode(examples, tokenizer, max_source_tokens=exact, max_target_tokens=512)
    assert encoded[0].source_tokens == exact
    assert not encoded[0].source_truncated


@needs_tokenizer
def test_encoding_an_empty_sequence_is_refused(tokenizer: NllbTokenizer) -> None:
    with pytest.raises(EncodingError, match="nothing to encode"):
        encode((), tokenizer, max_source_tokens=64, max_target_tokens=64)


def test_generation_batches_are_grouped_by_direction() -> None:
    examples = build_examples(_records(3))
    groups = by_direction(examples)
    assert [direction.name for direction, _ in groups] == [AMH_TO_GAZ.name, GAZ_TO_AMH.name]
    for direction, group in groups:
        assert {example.direction.name for example in group} == {direction.name}
        assert len(group) == 3


@needs_tokenizer
def test_the_dataset_yields_mappings_so_length_grouping_can_read_them(
    tokenizer: NllbTokenizer,
) -> None:
    # Transformers' LengthGroupedSampler infers lengths by iterating the dataset
    # and indexing each item as a mapping. A dataset whose iteration yields
    # anything else disables length grouping with a TypeError deep in the
    # sampler, which is why this is a test and not a comment.
    examples = build_examples(_records(3))
    dataset = TranslationDataset(
        encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64)
    )
    lengths = [len(feature["input_ids"]) for feature in dataset]
    assert len(lengths) == 6
    assert all(length > 0 for length in lengths)


# --- decoder construction ---------------------------------------------------


def test_the_model_builds_decoder_inputs_as_eos_then_target_language() -> None:
    # The collator does not emit decoder_input_ids, because
    # M2M100ForConditionalGeneration exposes no
    # prepare_decoder_input_ids_from_labels in Transformers 5.26. The model's
    # forward does it instead. If a later version reinstates the method this
    # test still describes what must come out.
    from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right  # noqa: PLC0415

    labels = torch.tensor([[256_135, 111, 222, 3], [256_009, 333, 3, LABEL_PAD]])
    shifted = shift_tokens_right(labels, 1, 2)
    assert shifted[0].tolist() == [2, 256_135, 111, 222]
    assert shifted[1].tolist() == [2, 256_009, 333, 3]
    # A trailing ignore id that shifts into range becomes the pad id, never -100.
    deeper = shift_tokens_right(torch.tensor([[256_009, 3, LABEL_PAD, LABEL_PAD]]), 1, 2)
    assert LABEL_PAD not in deeper[0].tolist()
    assert deeper[0].tolist() == [2, 256_009, 3, 1]


def test_the_training_loss_scores_logits_against_the_same_position_labels() -> None:
    # The decoder input is shift_tokens_right(labels), so logits[t] must be
    # scored against labels[t]. A loss that shifted the labels a second time
    # would train against targets one position out, and the symptom is a high,
    # flat training loss on a model whose generation is healthy -- which is
    # exactly what the Round 06 pilot's first twenty steps looked like, so this
    # alignment was measured rather than assumed.
    from torch.nn.functional import cross_entropy  # noqa: PLC0415
    from transformers import M2M100Config, M2M100ForConditionalGeneration  # noqa: PLC0415

    torch.manual_seed(0)
    vocabulary = 64
    model = M2M100ForConditionalGeneration(
        M2M100Config(
            vocab_size=vocabulary,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=16,
            decoder_ffn_dim=16,
            max_position_embeddings=64,
            pad_token_id=1,
            eos_token_id=2,
            bos_token_id=0,
            decoder_start_token_id=2,
        )
    ).eval()
    labels = torch.tensor([[40, 11, 12, 2], [41, 13, 2, LABEL_PAD]])
    with torch.no_grad():
        output = model(
            input_ids=torch.tensor([[30, 31, 32, 2], [33, 34, 2, 1]]),
            attention_mask=torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
            labels=labels,
        )
    aligned = cross_entropy(
        output.logits.reshape(-1, vocabulary), labels.reshape(-1), ignore_index=LABEL_PAD
    )
    off_by_one = cross_entropy(
        output.logits[:, :-1].reshape(-1, vocabulary),
        labels[:, 1:].reshape(-1),
        ignore_index=LABEL_PAD,
    )
    assert float(output.loss) == pytest.approx(float(aligned), abs=1e-5)
    assert float(output.loss) != pytest.approx(float(off_by_one), abs=1e-5)


# --- parameters, gradients and the frozen base ------------------------------


def _tiny_peft() -> PeftModel:
    model = tiny_model(60, model_dimension=16)
    return get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]
        ),
    )


def test_adapter_placement_is_classified_into_the_three_attentions() -> None:
    counts = loop.inventory(_tiny_peft())
    assert counts.by_role() == {
        "encoder_self_attention": 2,
        "decoder_self_attention": 2,
        "decoder_cross_attention": 2,
    }
    assert counts.trainable_parameters < counts.total_parameters
    assert 0 < counts.trainable_percent < 100


def test_an_unrecognized_module_path_raises_instead_of_being_filed_as_other() -> None:
    with pytest.raises(loop.TrainingError, match="cannot classify"):
        loop.classify("base_model.model.model.adapter.0.mystery_proj")


def test_gradients_reach_every_adapter_tensor_and_no_base_tensor() -> None:
    model = _tiny_peft()
    batch = {
        "input_ids": torch.tensor([[10, 11, 12, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[20, 21, 2]]),
    }
    evidence = loop.gradient_evidence(model, batch, learning_rate=0.1)
    assert evidence.demonstrates_adaptation
    assert evidence.adapter_tensors_without_gradient == 0
    assert evidence.base_tensors_with_gradient == 0
    assert evidence.adapter_gradient_norm > 0
    assert evidence.smallest_adapter_tensor_peak_gradient > 0
    assert evidence.base_fingerprint_unchanged


def test_a_model_with_no_trainable_parameters_is_refused() -> None:
    model = _tiny_peft()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with pytest.raises(loop.TrainingError, match="no trainable parameters"):
        loop.gradient_evidence(
            model,
            {
                "input_ids": torch.tensor([[10, 11, 2]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
                "labels": torch.tensor([[20, 2]]),
            },
            learning_rate=0.1,
        )


def test_the_frozen_fingerprint_notices_a_change_a_zero_gradient_would_hide() -> None:
    model = _tiny_peft()
    before = frozen_parameter_fingerprint(model)
    assert frozen_parameter_fingerprint(model) == before
    frozen = next(p for p in model.parameters() if not p.requires_grad)
    with torch.no_grad():
        frozen.add_(1e-6)
    assert frozen_parameter_fingerprint(model) != before


def test_the_fingerprint_ignores_the_trainable_parameters() -> None:
    model = _tiny_peft()
    before = frozen_parameter_fingerprint(model)
    trainable = next(p for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        trainable.add_(0.5)
    assert frozen_parameter_fingerprint(model) == before


def _tiny_trainer(batch: int, accumulation: int, scale: bool, out: Path) -> tuple[object, float]:
    """A real Seq2SeqTrainer over a tiny model, trained for one epoch."""
    from torch.utils.data import Dataset  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        DataCollatorForSeq2Seq,
        M2M100Config,
        M2M100ForConditionalGeneration,
        NllbTokenizer,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    torch.manual_seed(0)
    model = M2M100ForConditionalGeneration(
        M2M100Config(
            vocab_size=64,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=16,
            decoder_ffn_dim=16,
            max_position_embeddings=64,
            pad_token_id=1,
            eos_token_id=2,
            bos_token_id=0,
            decoder_start_token_id=2,
        )
    )
    features = [
        {
            "input_ids": [20 + index, 21, 22, 2],
            "attention_mask": [1, 1, 1, 1],
            "labels": [30 + index, 31, 2],
        }
        for index in range(8)
    ]

    class _Rows(Dataset[dict[str, list[int]]]):
        def __len__(self) -> int:
            return len(features)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return features[index]

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(out),
            num_train_epochs=1.0,
            per_device_train_batch_size=batch,
            gradient_accumulation_steps=accumulation,
            learning_rate=0.0,
            logging_strategy="no",
            save_strategy="no",
            eval_strategy="no",
            report_to=[],
            seed=0,
            use_cpu=True,
            disable_tqdm=True,
            remove_unused_columns=False,
        ),
        train_dataset=_Rows(),
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=NllbTokenizer.from_pretrained(NLLB_DIR), model=model, label_pad_token_id=-100
        ),
    )
    if scale:
        loop.scale_loss_for_accumulation(trainer)
    return trainer, float(trainer.train().training_loss)


@needs_tokenizer
def test_the_training_loss_is_invariant_to_the_accumulation_split(tmp_path: Path) -> None:
    # The learning rate is zero, so every configuration below sees the same
    # model on the same eight examples and the only thing that can move the
    # number is the loss arithmetic. At a fixed effective batch of 8 the logged
    # loss must not depend on how that batch is split between micro-batches and
    # accumulation steps.
    #
    # Measured on the real checkpoint before the fix: 3.7421 at accumulation 1
    # and 7.6645 at accumulation 2. The factor rides on the gradient as well as
    # the log, so the effective learning rate was the registered one times the
    # accumulation steps, and the first Round 06 pilot diverged.
    _, one = _tiny_trainer(8, 1, scale=True, out=tmp_path / "a")
    _, two = _tiny_trainer(4, 2, scale=True, out=tmp_path / "b")
    _, four = _tiny_trainer(2, 4, scale=True, out=tmp_path / "c")
    # Within 1%, not exactly: `num_items_in_batch` is counted per micro-batch,
    # so the padding each split produces differs slightly. The defect this
    # guards against is a whole factor of the accumulation steps, which is
    # 100% and 300% here.
    assert two == pytest.approx(one, rel=1e-2)
    assert four == pytest.approx(one, rel=1e-2)


def test_resuming_under_an_edited_configuration_is_refused(tmp_path: Path) -> None:
    started = ExperimentConfig(run_id="resume-probe", learning_rate=1e-4)
    loop.record_configuration(tmp_path, started)
    # The control: the same configuration resumes without complaint, so the
    # gate is refusing the edit and not refusing everything.
    loop.assert_resumable(tmp_path, started)

    edited = started.variant("resume-probe", learning_rate=3e-4)
    with pytest.raises(loop.TrainingError, match="different configuration"):
        loop.assert_resumable(tmp_path, edited)

    # And a run from before the record existed is restarted, never resumed:
    # trainer.train would restore the step counter and the scheduler from the
    # checkpoint and then run under arguments nothing has compared.
    with pytest.raises(loop.TrainingError, match="is absent"):
        loop.assert_resumable(tmp_path / "elsewhere", started)


def test_the_remote_trainer_carries_the_accumulation_fix_too() -> None:
    # pipeline/06_export/remote_train.py is standalone on purpose: it runs in a Kaggle or
    # Colab session with no repository, so it cannot import the fix and holds
    # its own copy of the line. A duplicated line needs a gate, or the next
    # person updates one of them and the remote run diverges on GPU time.
    source = Path("pipeline/06_export/remote_train.py").read_text(encoding="utf-8")
    assert "trainer.loss_is_scaled_for_ga = False" in source


@needs_tokenizer
def test_build_trainer_applies_the_accumulation_fix(
    tokenizer: NllbTokenizer, tmp_path: Path
) -> None:
    # The two tests above prove the mechanism works; this one proves the
    # training path uses it, which is a different claim. The mutation campaign
    # found the difference: deleting the call from build_trainer left both of
    # them green, because they reach into the helper themselves.
    examples = build_examples(_records(2))
    trainer, _ = loop.build_trainer(
        ExperimentConfig(run_id="call-site", gradient_accumulation_steps=4),
        _tiny_peft(),
        tokenizer,
        train=encode(examples, tokenizer, max_source_tokens=64, max_target_tokens=64),
        development=(),
        development_examples=(),
        output_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        history_path=tmp_path / "development.json",
    )
    assert trainer.loss_is_scaled_for_ga is False
    # The Trainer's own inference, recorded so that the reason the override is
    # needed is visible beside the override.
    assert trainer.model_accepts_loss_kwargs is True


@needs_tokenizer
def test_without_the_fix_the_loss_carries_the_accumulation_factor(tmp_path: Path) -> None:
    # The negative control. If a later Transformers release repairs the
    # assumption at trainer.py:2152, this test goes red and
    # scale_loss_for_accumulation becomes a double division that must be
    # removed. That is the failure worth being told about.
    _, one = _tiny_trainer(8, 1, scale=False, out=tmp_path / "a")
    _, two = _tiny_trainer(4, 2, scale=False, out=tmp_path / "b")
    assert two == pytest.approx(2 * one, rel=1e-2)


# --- configuration ----------------------------------------------------------


def test_the_configuration_hash_covers_every_field() -> None:
    config = ExperimentConfig(run_id="a")
    assert config.content_hash() != config.variant("a", lora_rank=16).content_hash()
    assert config.content_hash() != config.variant("a", learning_rate=2e-4).content_hash()
    assert config.content_hash() != config.variant("b").content_hash()
    assert config.content_hash() == ExperimentConfig(run_id="a").content_hash()


def test_a_hand_edited_configuration_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    ExperimentConfig(run_id="a").write(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["learning_rate"] = 0.5
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="edited by hand"):
        ExperimentConfig.read(path)


def test_a_configuration_file_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    original = ExperimentConfig(run_id="a", lora_rank=16, epochs=2.0)
    original.write(path)
    assert ExperimentConfig.read(path) == original


def test_an_unknown_configuration_field_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    config = ExperimentConfig(run_id="a")
    payload = config.describe()
    payload["invented_field"] = 1
    payload["content_hash"] = config.content_hash()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown configuration fields"):
        ExperimentConfig.read(path)


def test_a_run_id_that_is_not_path_safe_is_refused() -> None:
    # Not in the table below, because variant() takes the run id positionally.
    with pytest.raises(ConfigError, match="path-safe"):
        ExperimentConfig(run_id="with space")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"lora_rank": 0}, "must be positive"),
        ({"target_modules": ()}, "nothing would be trained"),
        ({"learning_rate": 0.0}, "learning_rate must be positive"),
        ({"epochs": 9.0}, "registered budget"),
        ({"direction_balance": "eng_Latn->amh_Ethi"}, "unknown direction_balance"),
        ({"selection_rule": "whatever"}, "unknown selection_rule"),
        ({"fp16": True}, "mixed precision"),
    ],
)
def test_an_invalid_configuration_is_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        ExperimentConfig(run_id="a").variant("a", **changes)


def test_a_variant_records_exactly_what_changed() -> None:
    base = ExperimentConfig(run_id="a")
    variant = base.variant("b", lora_rank=16)
    assert base.differences(variant) == {"run_id": ["a", "b"], "lora_rank": [8, 16]}


def test_the_effective_batch_size_is_the_product() -> None:
    config = ExperimentConfig(
        run_id="a", per_device_train_batch_size=4, gradient_accumulation_steps=4
    )
    assert config.effective_batch_size == 16


# --- model selection --------------------------------------------------------


def _candidate(name: str, forward: float, backward: float, step: int = 1) -> Candidate:
    return Candidate(
        name=name,
        step=step,
        epoch=float(step),
        chrf_plus={AMH_TO_GAZ.name: forward, GAZ_TO_AMH.name: backward},
    )


def test_a_direction_balanced_rule_rejects_a_mean_improving_regression() -> None:
    baseline = _candidate(PRETRAINED, 30.0, 22.0, step=0)
    # +4 forward, -5 backward: the mean improves, one direction collapses.
    hidden = _candidate("checkpoint-1", 34.0, 17.0)
    selection = select(baseline, (hidden,))
    assert selection.selected == PRETRAINED
    assert not selection.adapted_was_selected
    assert "checkpoint-1" in selection.rejected


def test_a_checkpoint_improving_both_directions_is_selected() -> None:
    baseline = _candidate(PRETRAINED, 30.0, 22.0, step=0)
    better = _candidate("checkpoint-1", 31.0, 23.0)
    selection = select(baseline, (better,))
    assert selection.selected == "checkpoint-1"
    assert selection.adapted_was_selected
    assert selection.deltas()["checkpoint-1"] == {AMH_TO_GAZ.name: 1.0, GAZ_TO_AMH.name: 1.0}


def test_a_regression_inside_the_tolerance_stays_admissible() -> None:
    baseline = _candidate(PRETRAINED, 30.0, 22.0, step=0)
    inside = _candidate("checkpoint-1", 30.0, 22.0 - REGRESSION_TOLERANCE / 2)
    selection = select(baseline, (inside,))
    assert selection.admissible == ("checkpoint-1",)
    # Admissible but no better, so the pretrained checkpoint stays recommended.
    assert selection.selected == PRETRAINED


def test_the_pretrained_checkpoint_wins_when_nothing_improves() -> None:
    baseline = _candidate(PRETRAINED, 30.0, 22.0, step=0)
    selection = select(baseline, (_candidate("checkpoint-1", 20.0, 10.0),))
    assert selection.selected == PRETRAINED
    assert "regressed beyond tolerance" in selection.rejected["checkpoint-1"]


def test_selection_with_no_candidates_returns_the_pretrained_checkpoint() -> None:
    selection = select(_candidate(PRETRAINED, 30.0, 22.0, step=0), ())
    assert selection.selected == PRETRAINED
    assert "no adapted checkpoint" in selection.reason


def test_a_candidate_scored_on_different_directions_is_refused() -> None:
    baseline = _candidate(PRETRAINED, 30.0, 22.0, step=0)
    lopsided = Candidate("checkpoint-1", 1, 1.0, {AMH_TO_GAZ.name: 31.0})
    with pytest.raises(SelectionError, match="but the baseline scores"):
        select(baseline, (lopsided,))


def test_an_evaluation_missing_a_direction_score_is_refused() -> None:
    with pytest.raises(SelectionError, match="no chrF"):
        candidate_from_evaluation({"step": 1, "per_direction": {AMH_TO_GAZ.name: {"BLEU": 1.0}}})
    with pytest.raises(SelectionError, match="no per_direction"):
        candidate_from_evaluation({"step": 1, "per_direction": {}})


def test_selection_records_that_no_final_test_score_was_consulted() -> None:
    selection = select(_candidate(PRETRAINED, 30.0, 22.0, step=0), (_candidate("c", 31.0, 23.0),))
    described = selection.describe()
    assert described["selection_data"] == ("development only; no final-test score was consulted")


# --- adapter artifacts ------------------------------------------------------


def _card() -> AdapterCard:
    return AdapterCard(
        run_id="r",
        base_model="facebook/nllb-200-distilled-600M",
        base_revision="f8d333a098d19b4fd9a8b18f94170487ad3f821d",
        base_weight_sha256="c" * 64,
        tokenizer_sha256="e" * 64,
        adapter_sha256="a" * 64,
        adapter_config={},
        training_manifest_hash="m",
        training_examples_hash="t",
        development_examples_hash="d",
        experiment_config_hash="x",
        seed=1,
        checkpoint="checkpoint-1",
        trainable_parameters=1,
        total_parameters=100,
        base_parameters_unchanged=True,
    )


def _artifacts(repo: str, revision: str, digest: str) -> ModelArtifacts:
    """A real ModelArtifacts, built rather than faked.

    ``assert_compatible`` reads the repository, the revision and the weight
    file's digest. A stand-in object with those three attributes would pass the
    function and prove nothing about the type it is called with in production.
    """
    return ModelArtifacts(
        repo_id=repo,
        revision=revision,
        snapshot=Path("/nonexistent"),
        files=(
            ArtifactFile(
                name="pytorch_model.bin",
                size=2_460_354_418,
                sha256=digest,
                git_blob_sha1="0" * 40,
                verified_against="sha256",
            ),
        ),
        weights_present=True,
        config_sha256="f" * 64,
        architecture="M2M100ForConditionalGeneration",
        vocabulary_size=256_206,
        library_versions={},
    )


def test_a_matching_adapter_and_base_are_compatible() -> None:
    assert_compatible(
        _card(),
        _artifacts(
            "facebook/nllb-200-distilled-600M",
            "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
            "c" * 64,
        ),
    )


@pytest.mark.parametrize(
    ("repo", "revision", "digest", "message"),
    [
        (
            "facebook/nllb-200-1.3B",
            "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
            "c" * 64,
            "repository",
        ),
        ("facebook/nllb-200-distilled-600M", "0" * 40, "c" * 64, "revision"),
        (
            "facebook/nllb-200-distilled-600M",
            "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
            "d" * 64,
            "weight sha256",
        ),
    ],
)
def test_an_adapter_on_the_wrong_base_is_refused(
    repo: str, revision: str, digest: str, message: str
) -> None:
    with pytest.raises(AdapterError, match=message):
        assert_compatible(_card(), _artifacts(repo, revision, digest))


def test_an_adapter_directory_without_a_card_is_refused(tmp_path: Path) -> None:
    with pytest.raises(AdapterError, match=r"has no fidelqubee-adapter\.json"):
        AdapterCard.read(tmp_path)


def test_a_card_round_trips_through_its_file(tmp_path: Path) -> None:
    card = _card()
    card.write(tmp_path)
    assert AdapterCard.read(tmp_path) == card


def test_a_card_states_that_publication_needs_approval() -> None:
    described = _card().describe()
    assert "approval" in str(described["publication"])
    assert described["trainable_percent"] == 1.0


# --- paired comparison ------------------------------------------------------


def test_a_paired_comparison_of_a_system_with_itself_finds_no_difference() -> None:
    hypotheses = ["Kun hima tokko", "Nagaa bulii", "Galatoomi jedhe"]
    references = ["Kun hima tokko dha", "Nagaa bulii", "Galatoomi naan jedhe"]
    result = comparison.compare(hypotheses, hypotheses, references, resamples=50, trials=50)
    assert result.difference == 0.0
    assert result.p_value == 1.0
    assert result.wins == 0
    assert result.losses == 0
    assert result.ties == 3


def test_a_paired_comparison_detects_a_system_that_matches_the_reference() -> None:
    # Twelve sentences, not three: under approximate randomization the smallest
    # p-value reachable with n items is 2 ** -n, so a three-sentence comparison
    # cannot produce p below 0.125 however large the difference is. A test that
    # asserted significance on three sentences would be asserting a property of
    # the sample size.
    references = [
        "Kun hima tokko dha",
        "Nagaa bulii jedhe",
        "Galatoomi naan jedhe",
        "Manni kun guddaa dha",
        "Barattoonni ni dhufan",
        "Dubartiin sun deemte",
        "Namni kun hojii qaba",
        "Bishaan dhugaa barbaada",
        "Gaafa kaleessa dhufe",
        "Hojiin isaa xumurame",
        "Daa'imni ni taphate",
        "Jaarsi sun dubbate",
    ]
    worse = ["xyz"] * len(references)
    result = comparison.compare(worse, references, references, resamples=200, trials=200)
    assert result.difference > 50
    assert result.candidate_score == pytest.approx(100.0)
    assert result.interval_excludes_zero
    assert result.p_value < 0.05
    assert result.wins == len(references)


def test_a_paired_comparison_needs_one_reference_per_output() -> None:
    with pytest.raises(MetricError, match="one reference per system output"):
        comparison.compare(["a", "b"], ["a"], ["a", "b"], resamples=10, trials=10)
    with pytest.raises(MetricError, match="outputs are empty"):
        comparison.compare([], [], [], resamples=10, trials=10)


def test_an_unsupported_metric_has_no_paired_comparison() -> None:
    with pytest.raises(MetricError, match="no paired comparison implemented"):
        comparison.compare(["a"], ["b"], ["c"], metric_name="spBLEU", resamples=5, trials=5)


# --- benchmark isolation ----------------------------------------------------


BENCHMARK = Path("data/benchmarks/flores200.jsonl")
needs_benchmark = pytest.mark.skipif(
    not BENCHMARK.exists(), reason="benchmarks are never committed"
)


@needs_benchmark
def test_the_inspected_subset_and_its_complement_are_disjoint() -> None:
    first = load_benchmark(BENCHMARK, direction=AMH_TO_GAZ, split="devtest", limit=40)
    rest = load_benchmark(BENCHMARK, direction=AMH_TO_GAZ, split="devtest", offset=40)
    whole = load_benchmark(BENCHMARK, direction=AMH_TO_GAZ, split="devtest")
    inspected = {e.example_id for e in first.examples}
    uninspected = {e.example_id for e in rest.examples}
    assert inspected & uninspected == set()
    assert inspected | uninspected == {e.example_id for e in whole.examples}
    assert len(first.examples) == 40
    assert len(rest.examples) == len(whole.examples) - 40
    assert first.content_sha256 != rest.content_sha256 != whole.content_sha256


@needs_benchmark
def test_the_two_official_splits_stay_distinct() -> None:
    dev = load_benchmark(BENCHMARK, direction=AMH_TO_GAZ, split="dev")
    devtest = load_benchmark(BENCHMARK, direction=AMH_TO_GAZ, split="devtest")
    assert {e.example_id for e in dev.examples} & {e.example_id for e in devtest.examples} == set()
    assert dev.content_sha256 != devtest.content_sha256


# --- remote transfer -------------------------------------------------------


def test_only_permitted_and_conditional_data_may_leave_the_repository() -> None:
    # The export script's own rule, stated as a test rather than trusted from a
    # printed line. `unknown` is refused as firmly as `prohibited`: an
    # unresolved licence is not permission, and the registry holds real examples
    # of both, so this gate has cases that make it fire.
    assert Permission.PROHIBITED not in TRANSFERABLE_TO_REMOTE
    assert Permission.UNKNOWN not in TRANSFERABLE_TO_REMOTE
    assert {Permission.PERMITTED, Permission.CONDITIONAL} == TRANSFERABLE_TO_REMOTE

    rights = {
        name: resolve(REGISTRY[name].stack)[UsageRight.DATASET_REDISTRIBUTION] for name in REGISTRY
    }
    refused = sorted(name for name, right in rights.items() if right not in TRANSFERABLE_TO_REMOTE)
    cleared = sorted(name for name, right in rights.items() if right in TRANSFERABLE_TO_REMOTE)
    assert "aau_jw_bible" in refused
    assert "tico19" in cleared
    assert "opus_wikimedia" in cleared
    assert refused, "a transfer gate with nothing to refuse is not a gate"


def test_the_two_datasets_in_the_training_set_permit_model_training() -> None:
    for name in ("tico19", "opus_wikimedia"):
        assert resolve(REGISTRY[name].stack)[UsageRight.MODEL_TRAINING] is Permission.PERMITTED
