"""Inference behaviour, on a tiny randomly initialized model.

**Why a tiny model and what it cannot show.** These tests exercise conditioning,
direction handling, language-state hygiene, truncation reporting and metadata.
They say nothing about translation quality, because the weights are random: a
tiny model produces tokens, not translations. Real-checkpoint behaviour is
marked ``integration`` and lives elsewhere, and no count from this file is ever
reported as evidence that the baseline works.

The tiny model carries the checkpoint's real vocabulary size so that the real
tokenizer's language ids index real embedding rows. Everything else is as small
as ``M2M100Config`` allows.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import M2M100Config, M2M100ForConditionalGeneration

from fidelqubee.inference import artifacts as art
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    GAZ_TO_AMH,
    INT8,
    LENGTH_MARGIN,
    MAX_INPUT_TOKENS,
    RAW,
    Direction,
    DirectionError,
    GenerationSettings,
    LanguageStateError,
    TranslationSession,
    _check_against_model_vocabulary,
    _check_source_language,
    direction,
    quantize_weights,
)
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ, NLLB_DIR, load_nllb

pytestmark = pytest.mark.skipif(
    not (NLLB_DIR / "tokenizer.json").exists(),
    reason=f"{NLLB_DIR}/tokenizer.json not acquired; tokenizer artifacts are never committed",
)

VOCABULARY = 256_206
"""The checkpoint's configured embedding rows, two more than the tokenizer names."""

AMHARIC_PROBES = ("ሰላም ነህ?", "በጣም ጥሩ ነው።", "ሦስት ልጆች አሉት")
OROMO_PROBES = ("Nagaa jirtaa?", "Baay'ee gaarii dha.", "Ijoollee sadii qaba")


@pytest.fixture(scope="module")
def tiny_model() -> M2M100ForConditionalGeneration:
    torch.manual_seed(0)
    config = M2M100Config(
        vocab_size=VOCABULARY,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=1,
        decoder_attention_heads=1,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        max_position_embeddings=64,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
    )
    model = M2M100ForConditionalGeneration(config)
    model.eval()
    return model


@pytest.fixture(scope="module")
def inventory() -> art.ModelArtifacts:
    """A stand-in inventory: the real one would verify digests the tiny model fails."""
    return art.ModelArtifacts(
        repo_id="tiny/for-tests",
        revision="0" * 40,
        snapshot=Path("/nonexistent"),
        files=(),
        weights_present=True,
        config_sha256="0" * 64,
        architecture="M2M100ForConditionalGeneration",
        vocabulary_size=VOCABULARY,
        library_versions=art.library_versions(),
    )


@pytest.fixture(scope="module")
def session(
    tiny_model: M2M100ForConditionalGeneration, inventory: art.ModelArtifacts
) -> TranslationSession:
    tokenizer, _ = load_nllb()
    return TranslationSession(
        model=tiny_model,
        tokenizer=tokenizer,
        artifacts=inventory,
        preparation=CONSERVATIVE,
        settings=GenerationSettings(num_beams=1, max_new_tokens=8),
    )


def test_exactly_two_directions_exist_and_english_is_not_one() -> None:
    assert direction("amh_Ethi->gaz_Latn") is AMH_TO_GAZ
    assert direction("gaz_Latn->amh_Ethi") is GAZ_TO_AMH
    for rejected in ("amh_Ethi->eng_Latn", "eng_Latn->gaz_Latn", "gaz_Latn->gaz_Latn", "am->om"):
        with pytest.raises(DirectionError, match="not a supported direction"):
            direction(rejected)


def test_the_forced_target_token_is_the_target_language(session: TranslationSession) -> None:
    forward = session.translate(AMHARIC_PROBES[:1], AMH_TO_GAZ)[0]
    backward = session.translate(OROMO_PROBES[:1], GAZ_TO_AMH)[0]

    assert forward.forced_bos_token_id == session.language_id(GAZ) == 256_135
    assert forward.source_language_id == session.language_id(AMHARIC) == 256_009
    assert backward.forced_bos_token_id == 256_009
    assert backward.source_language_id == 256_135
    assert forward.forced_bos_token_id != backward.forced_bos_token_id


def test_the_encoded_batch_begins_with_the_source_language(session: TranslationSession) -> None:
    """The conditioning is read off the tensor, not off the tokenizer attribute."""
    result = session.translate(AMHARIC_PROBES, AMH_TO_GAZ)
    for translation in result:
        assert translation.input_ids[0] == 256_009
        assert translation.generated_ids[0] == session.tokenizer.eos_token_id
        assert translation.generated_ids[1] == 256_135


def test_alternating_directions_do_not_leak_language_state(session: TranslationSession) -> None:
    """Twelve switches in one session, every one checked on the tensor.

    A tokenizer whose ``src_lang`` went stale would show up here as an input
    sequence beginning with the previous direction's language id.
    """
    expected = {AMH_TO_GAZ: 256_009, GAZ_TO_AMH: 256_135}
    probes = {AMH_TO_GAZ: AMHARIC_PROBES[:1], GAZ_TO_AMH: OROMO_PROBES[:1]}
    for index in range(12):
        target = AMH_TO_GAZ if index % 2 == 0 else GAZ_TO_AMH
        translation = session.translate(probes[target], target)[0]
        assert translation.input_ids[0] == expected[target]
        assert (
            translation.forced_bos_token_id
            == expected[GAZ_TO_AMH if target is AMH_TO_GAZ else AMH_TO_GAZ]
        )


def test_a_stale_language_attribute_is_caught_rather_than_trusted() -> None:
    """The negative control for the leakage check, on the check itself.

    A tokenizer that ignored ``src_lang`` would encode a Oromo batch with
    Amharic's id in column zero. Fed straight to the check rather than produced
    by monkeypatching a Transformers class attribute, because the check is what
    has to fire and a descriptor swap tests Transformers instead.
    """
    stale = torch.tensor([[256_009, 10, 11, 2]])
    mask = torch.ones_like(stale)
    with pytest.raises(LanguageStateError, match="language state did not take effect"):
        _check_source_language(stale, mask, 256_135, GAZ_TO_AMH)

    correct = torch.tensor([[256_135, 10, 11, 2]])
    _check_source_language(correct, torch.ones_like(correct), 256_135, GAZ_TO_AMH)


def test_a_mixed_language_batch_is_caught() -> None:
    """Two rows conditioned differently is a worse failure than two wrong rows."""
    mixed = torch.tensor([[256_009, 10, 2], [256_135, 11, 2]])
    with pytest.raises(LanguageStateError, match=r"found \[256009, 256135\]"):
        _check_source_language(mixed, torch.ones_like(mixed), 256_009, AMH_TO_GAZ)


def test_a_fully_masked_batch_is_caught() -> None:
    ids = torch.tensor([[256_009, 10, 2]])
    with pytest.raises(LanguageStateError, match="every position is masked out"):
        _check_source_language(ids, torch.zeros_like(ids), 256_009, AMH_TO_GAZ)


def test_one_generation_call_per_batch(session: TranslationSession) -> None:
    before = session.timings.generation_calls
    session.translate(AMHARIC_PROBES, AMH_TO_GAZ)
    assert session.timings.generation_calls == before + 1


def test_empty_and_blank_input_is_refused(session: TranslationSession) -> None:
    with pytest.raises(ValueError, match="batch is empty"):
        session.translate([], AMH_TO_GAZ)
    with pytest.raises(ValueError, match="empty or whitespace"):
        session.translate(["ሰላም", "   "], AMH_TO_GAZ)
    with pytest.raises(ValueError, match="empty or whitespace"):
        session.translate([""], AMH_TO_GAZ)


def test_example_ids_must_match_the_batch(session: TranslationSession) -> None:
    with pytest.raises(ValueError, match="2 example ids for 3 sentences"):
        session.translate(AMHARIC_PROBES, AMH_TO_GAZ, example_ids=["a", "b"])


def test_example_ids_are_carried_through(session: TranslationSession) -> None:
    result = session.translate(AMHARIC_PROBES, AMH_TO_GAZ, example_ids=["x", "y", "z"])
    assert [t.example_id for t in result] == ["x", "y", "z"]


def test_truncation_is_reported_rather_than_silent(session: TranslationSession) -> None:
    long = " ".join(["ሰላም"] * (MAX_INPUT_TOKENS + 200))
    translation = session.translate([long], AMH_TO_GAZ)[0]
    assert translation.truncated
    assert translation.input_tokens == MAX_INPUT_TOKENS
    assert not session.translate(AMHARIC_PROBES[:1], AMH_TO_GAZ)[0].truncated


def test_counted_tokens_match_what_translation_reads(session: TranslationSession) -> None:
    for text, way in ((AMHARIC_PROBES[0], AMH_TO_GAZ), (OROMO_PROBES[1], GAZ_TO_AMH)):
        counted = session.count_tokens(text, way.source)
        assert counted == session.translate([text], way)[0].input_tokens
    long = " ".join(["ሰላም"] * (MAX_INPUT_TOKENS + 200))
    assert session.count_tokens(long, AMH_TO_GAZ.source) > MAX_INPUT_TOKENS


def test_switching_the_adapter_off_is_the_published_model(session: TranslationSession) -> None:
    published = [t.text for t in session.translate(AMHARIC_PROBES, AMH_TO_GAZ)]
    with pytest.raises(ValueError, match="already runs the published checkpoint"):
        session.translate_with_base(AMHARIC_PROBES, AMH_TO_GAZ)

    config = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights="gaussian")
    adapted = replace(session, model=get_peft_model(copy.deepcopy(session.model), config))
    for name, weight in adapted.model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(weight, 5.0)
    adapted.model.eval()
    changed = [t.text for t in adapted.translate(AMHARIC_PROBES, AMH_TO_GAZ)]
    assert changed != published
    base = adapted.translate_with_base(AMHARIC_PROBES, AMH_TO_GAZ)
    assert [t.text for t in base] == published
    assert [t.text for t in adapted.translate(AMHARIC_PROBES, AMH_TO_GAZ)] == changed


def test_subwords_leave_out_the_language_code_and_end_token(session: TranslationSession) -> None:
    pieces = session.subwords(session.translate(OROMO_PROBES[:1], GAZ_TO_AMH)[0])
    assert "".join(pieces).replace("\u2581", " ").strip() == OROMO_PROBES[0]


def test_raw_preparation_leaves_the_source_alone(
    tiny_model: M2M100ForConditionalGeneration, inventory: art.ModelArtifacts
) -> None:
    tokenizer, _ = load_nllb()
    raw = TranslationSession(
        model=tiny_model,
        tokenizer=tokenizer,
        artifacts=inventory,
        preparation=RAW,
        settings=GenerationSettings(num_beams=1, max_new_tokens=4),
    )
    curly = "Ja’a mana"
    assert raw.translate([curly], GAZ_TO_AMH)[0].prepared_source == curly
    assert not raw.translate([curly], GAZ_TO_AMH)[0].normalization_changed_input


def test_conservative_preparation_folds_the_hudhaa_and_says_so(
    session: TranslationSession,
) -> None:
    translation = session.translate(["Ja’a mana"], GAZ_TO_AMH)[0]
    assert translation.prepared_source == "Ja'a mana"
    assert translation.normalization_changed_input
    assert translation.source == "Ja’a mana"


def test_conservative_preparation_preserves_oromo_doubling(
    session: TranslationSession,
) -> None:
    """Vowel length and gemination are phonemic and normalization never touches them."""
    for probe in ("Baay'ee gaarii dha", "jaalalli hinaaffaa", "dhuguma waggaa"):
        assert session.translate([probe], GAZ_TO_AMH)[0].prepared_source == probe


def test_tokens_include_the_language_code_and_end_token_that_subwords_drop(
    session: TranslationSession,
) -> None:
    translation = session.translate(["Akkam jirtu?"], GAZ_TO_AMH)[0]
    tokens = session.tokens(translation.input_ids)
    assert tokens[0] == "gaz_Latn"
    assert tokens[-1] == "</s>"
    assert tokens[1:-1] == session.subwords(translation)


def test_the_vocabulary_size_counts_every_piece_the_tokenizer_knows(
    session: TranslationSession,
) -> None:
    assert session.vocabulary_size == len(session.tokenizer)
    assert session.vocabulary_size > session.language_id("gaz_Latn")


def test_no_sampling_is_expressible() -> None:
    kwargs = GenerationSettings().to_kwargs()
    assert kwargs["do_sample"] is False
    assert not hasattr(GenerationSettings(), "do_sample")


def test_greedy_and_beam_are_distinguishable_in_the_record() -> None:
    assert GenerationSettings(num_beams=1).strategy == "greedy"
    assert GenerationSettings(num_beams=4).strategy == "beam4"
    assert GenerationSettings(num_beams=1).to_kwargs()["early_stopping"] is False


def test_the_session_record_is_json_serializable(session: TranslationSession) -> None:
    payload = json.loads(json.dumps(session.describe()))
    assert payload["language_ids"] == {AMHARIC: 256_009, GAZ: 256_135}
    assert payload["max_input_tokens"] == MAX_INPUT_TOKENS
    assert payload["generation"]["do_sample"] is False
    assert payload["model"]["license"] == "CC-BY-NC-4.0"


def test_a_translation_record_is_json_serializable(session: TranslationSession) -> None:
    payload = json.loads(
        json.dumps(session.translate(AMHARIC_PROBES[:1], AMH_TO_GAZ)[0].describe())
    )
    assert payload["direction"] == "amh_Ethi->gaz_Latn"
    assert payload["forced_bos_token_id"] == 256_135
    assert payload["input_tokens"] > 0


def test_identical_language_ids_are_refused_at_load(inventory: art.ModelArtifacts) -> None:
    """A model-tokenizer pairing that cannot express two directions."""
    with pytest.raises(LanguageStateError, match="would be identical"):
        _check_against_model_vocabulary(_SameId(), inventory)  # type: ignore[arg-type]


def test_an_id_outside_the_embedding_is_refused(inventory: art.ModelArtifacts) -> None:
    tokenizer, _ = load_nllb()
    tiny_vocabulary = replace(inventory, vocabulary_size=1_000)
    with pytest.raises(LanguageStateError, match="outside the checkpoint's 1000 embedding rows"):
        _check_against_model_vocabulary(tokenizer, tiny_vocabulary)


class _SameId:
    """A tokenizer that maps both project languages to one id."""

    unk_token_id = 3

    def convert_tokens_to_ids(self, token: str) -> int:
        return 256_009 if token in {AMHARIC, GAZ} else 3


def test_direction_names_round_trip() -> None:
    for candidate in (AMH_TO_GAZ, GAZ_TO_AMH):
        assert direction(candidate.name) is candidate
        assert candidate.reversed_name == Direction(candidate.target, candidate.source).name


def _float_linear_layers(model: torch.nn.Module) -> list[str]:
    return [name for name, module in model.named_modules() if type(module) is torch.nn.Linear]


def _once_per_sentence(name: str) -> bool:
    """The encoder and the cached cross-attention keys and values: kept in 32 bits."""
    name = name.removesuffix(".base_layer")
    return ".encoder." in name or name.endswith(("encoder_attn.k_proj", "encoder_attn.v_proj"))


def test_quantized_weights_still_translate_in_the_requested_direction(
    session: TranslationSession,
) -> None:
    quantized = replace(session, model=quantize_weights(copy.deepcopy(session.model)), weights=INT8)
    kept = _float_linear_layers(quantized.model)
    assert kept, "the encoder stays in full precision"
    assert all(_once_per_sentence(name) for name in kept), kept
    assert "lm_head" not in kept, "the output projection runs for every token"
    assert len(_float_linear_layers(session.model)) > len(kept), "the original is left alone"
    for probes, way in ((AMHARIC_PROBES, AMH_TO_GAZ), (OROMO_PROBES, GAZ_TO_AMH)):
        for result in quantized.translate(probes, way):
            assert result.input_ids[0] == quantized.language_id(way.source)
            assert result.generated_ids[1] == quantized.language_id(way.target)
    assert quantized.describe()["weights"] == INT8


def test_a_quantized_adapter_can_still_be_switched_off(session: TranslationSession) -> None:
    config = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights="gaussian")
    peft_model = get_peft_model(copy.deepcopy(session.model), config)
    for name, weight in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(weight, 5.0)
    peft_model.eval()
    adapted = replace(session, model=quantize_weights(peft_model))
    # PEFT reads the adapter matrices' weight tensors, so those stay float.
    kept = _float_linear_layers(adapted.model)
    assert any(".lora_" in name for name in kept)
    assert all(".lora_" in name or _once_per_sentence(name) for name in kept), kept

    base = replace(session, model=quantize_weights(copy.deepcopy(session.model)))
    published = [t.text for t in base.translate(AMHARIC_PROBES, AMH_TO_GAZ)]
    assert [t.text for t in adapted.translate(AMHARIC_PROBES, AMH_TO_GAZ)] != published
    assert [t.text for t in adapted.translate_with_base(AMHARIC_PROBES, AMH_TO_GAZ)] == published


def test_the_length_limit_follows_the_longest_input_only_when_asked() -> None:
    fixed = GenerationSettings(max_new_tokens=200)
    assert fixed.new_token_limit(10) == 200
    scaled = GenerationSettings(max_new_tokens=200, length_ratio=2.0)
    assert scaled.new_token_limit(10) == 20 + LENGTH_MARGIN
    assert scaled.new_token_limit(500) == 200, "never above the fixed limit"
    # Named only when set, so stored benchmark configurations keep their hash.
    assert "length_ratio" not in fixed.describe()
    assert scaled.describe()["length_ratio"] == 2.0
    assert "length_ratio" not in scaled.to_kwargs(), "generate() does not take it"


def test_each_translation_records_the_limit_it_was_given(session: TranslationSession) -> None:
    capped = replace(
        session, settings=GenerationSettings(num_beams=1, max_new_tokens=200, length_ratio=0.5)
    )
    results = capped.translate(AMHARIC_PROBES, AMH_TO_GAZ)
    longest = max(t.input_tokens for t in results)
    limit = capped.settings.new_token_limit(longest)
    assert limit < 200
    for result in results:
        assert result.new_token_limit == limit
        assert result.generated_tokens <= limit + 1  # plus the decoder's start token
    assert results[0].reached_limit(fallback=999) == (results[0].generated_tokens >= limit)


def test_warming_up_is_timed_apart_from_the_users_translations(
    session: TranslationSession,
) -> None:
    warmed = replace(session, timings=replace(session.timings))
    calls, sentences = warmed.timings.generation_calls, warmed.timings.sentences
    warmed.warm()
    assert (warmed.timings.generation_calls, warmed.timings.sentences) == (calls, sentences)
    assert warmed.timings.warm_seconds > 0
