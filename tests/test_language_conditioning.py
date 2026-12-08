"""Language conditioning, vocabulary extension and gradient flow.

Loads the pinned local tokenizer artifacts, which is offline but not instant:
constructing the NLLB tokenizer takes about 14 seconds, so it is a session
fixture and every test that needs it shares one instance. Sharing is also the
point of the leakage test.
"""

from __future__ import annotations

import pytest
import torch
from sentencepiece import sentencepiece_model_pb2 as model_pb2
from transformers import PreTrainedTokenizerBase

from fidelqubee.models import parameter_efficient as pe
from fidelqubee.tokenization import conditioning, extension, merge, pretrained

AMHARIC_SENTENCES = ["ሰላም ነህ", "ፀሐይ ወጣች።", "ተማሪዎች ትምህርት ቤት ሄዱ"]
OROMO_SENTENCES = ["Akkam jirta", "Mana kana keessatti", "Barsiisaan dhufe"]


@pytest.fixture(scope="session")
def nllb() -> PreTrainedTokenizerBase:
    tokenizer, _ = pretrained.load_nllb()
    return tokenizer


@pytest.fixture(scope="session")
def mbart() -> PreTrainedTokenizerBase:
    tokenizer, _ = pretrained.load_mbart()
    return tokenizer


def test_nllb_loads_with_all_202_language_codes(nllb: PreTrainedTokenizerBase) -> None:
    """The defect this guards is silent: from_pretrained drops them.

    tokenizer_config.json pins additional_special_tokens to null, which
    overrides special_tokens_map.json. Without the reinstatement, len() is
    256002, amh_Ethi resolves to <unk>, and the encoder sequence starts with
    <unk> where the source language token belongs.
    """
    assert len(nllb) == pretrained.EXPECTED_NLLB_LENGTH
    assert pretrained.token_id(nllb, pretrained.AMHARIC) != nllb.unk_token_id
    assert pretrained.token_id(nllb, pretrained.GAZ) != nllb.unk_token_id


def test_encoding_without_a_language_raises(nllb: PreTrainedTokenizerBase) -> None:
    """Both tokenizers otherwise default to English and succeed."""
    with pytest.raises(pretrained.UnspecifiedLanguageError):
        pretrained.conditioned(nllb, source="")


@pytest.mark.parametrize(("source", "target"), conditioning.DIRECTIONS)
def test_the_batch_contract_holds_in_both_directions(
    nllb: PreTrainedTokenizerBase, source: str, target: str
) -> None:
    first, second = (
        (AMHARIC_SENTENCES, OROMO_SENTENCES)
        if source == pretrained.AMHARIC
        else (OROMO_SENTENCES, AMHARIC_SENTENCES)
    )
    contract = conditioning.check_batch(nllb, first, second, source=source, target=target)
    assert contract.holds, contract.describe()
    assert contract.labels_pad_with_ignore_index
    assert contract.no_label_padded_with_pad_token


def test_alternating_directions_do_not_leak_language_state(
    nllb: PreTrainedTokenizerBase,
) -> None:
    """src_lang is a mutable attribute, so a shared instance could leak it.

    The failure this catches produces a model that translates one direction well
    for a reason no loss curve shows.
    """
    report = conditioning.alternating_directions(
        nllb, AMHARIC_SENTENCES, OROMO_SENTENCES, switches=8
    )
    assert report.leak_free, report.describe()
    assert report.mismatches == 0


def test_nllb_loses_the_hudhaa_written_as_u2019(nllb: PreTrainedTokenizerBase) -> None:
    """The round's main linguistic finding, asserted so it cannot regress quietly.

    U+2019 is how the raw corpus writes the Afaan Oromoo glottal stop, 1,115
    times. NLLB-200 has no piece for it, so the consonant becomes <unk>. The
    ASCII form it folds onto survives, which is what makes OromoNormalizer's
    apostrophe fold a correctness requirement rather than tidying.
    """
    pretrained.conditioned(nllb, source=pretrained.GAZ)
    curly = nllb("qal’aan", add_special_tokens=False)["input_ids"]
    ascii_form = nllb("qal'aan", add_special_tokens=False)["input_ids"]
    assert nllb.unk_token_id in curly
    assert nllb.unk_token_id not in ascii_form
    assert nllb.decode(ascii_form) == "qal'aan"


def test_mbart_declares_neither_project_language(mbart: PreTrainedTokenizerBase) -> None:
    assert not pretrained.has_language(mbart, pretrained.AMHARIC)
    assert not pretrained.has_language(mbart, pretrained.GAZ)


def test_adding_language_codes_to_mbart_preserves_every_existing_id(
    mbart: PreTrainedTokenizerBase,
) -> None:
    audit = extension.extend_tokenizer(
        mbart, [pretrained.AMHARIC, pretrained.GAZ], name="mbart", as_special=True
    )
    assert audit.holds, audit.describe()
    assert audit.length_after == audit.length_before + 2
    assert audit.round_trip_preserved


def test_added_tokens_match_as_substrings_unless_told_not_to() -> None:
    """The defect that destroyed Oromo vowel length and gemination.

    A plain string becomes an AddedToken with single_word=False, so the matcher
    fires anywhere. ``f`` stands alone as a token in this corpus, which made
    ``lafa`` decode as ``'laf a'``.
    """
    tokenizer, _ = pretrained.load_nllb()
    broken = extension.extend_tokenizer(
        tokenizer, ["f", "a"], name="substring", as_special=False, whole_word=False
    )
    assert not broken.round_trip_preserved
    assert broken.first_round_trip_failure

    fixed, _ = pretrained.load_nllb()
    whole = extension.extend_tokenizer(
        fixed, ["f", "a"], name="whole word", as_special=False, whole_word=True
    )
    assert whole.round_trip_preserved


def test_revision_match_is_directional() -> None:
    """NLLB's real pairing looks like a mismatch and is safe.

    256,206 model rows against a 256,204-entry tokenizer is the published state:
    the table is padded. Rejecting it would make the check useless.
    """
    assert extension.revision_match(256_204, 256_206)["safe"]
    assert not extension.revision_match(256_204, 256_000)["safe"]


def test_the_normal_piece_constant_matches_the_generated_protobuf() -> None:
    """merge writes the enum's value because the generated module has no stubs."""
    assert merge._NORMAL_PIECE == model_pb2.ModelProto.SentencePiece.NORMAL


def test_resizing_embeddings_leaves_the_pretrained_rows_untouched() -> None:
    """A resize that reinitialized them would look identical by every other check."""
    model = pe.tiny_model(vocabulary_size=64, model_dimension=8)
    resize = extension.resize_embeddings(model, 72)
    assert resize.sound, resize.describe()
    assert resize.pretrained_rows_bit_identical
    assert resize.embeddings_tied_after == resize.embeddings_tied_before


def test_lora_alone_gives_the_new_embedding_rows_no_gradient() -> None:
    """The configuration a reader reaches for first, and it silently does nothing."""
    rows = torch.tensor([[60, 61, 62, 2]])
    verdict = pe.verify_lora_only(lambda: pe.tiny_model(64), 60, rows, rows)
    assert not verdict.usable
    assert verdict.new_rows_gradient_norm is None


def test_modules_to_save_unties_the_embeddings() -> None:
    """peft's ModulesToSaveWrapper makes independent copies.

    One tied tensor becomes three, and a model whose weights were tied in
    pretraining is silently no longer tied.

    peft warns about this itself, and the warning is asserted rather than
    silenced: it is the library agreeing with the finding, and a future version
    that stops warning should fail this test so the behaviour gets re-measured.
    """
    rows = torch.tensor([[60, 61, 62, 2]])
    with pytest.warns(UserWarning, match="tied layer is part of the adapter"):
        verdict = pe.verify_lora_with_modules_to_save(
            lambda: pe.tiny_model(64), 60, rows, rows
        )
    assert not verdict.usable
    assert verdict.distinct_embedding_tensors > 1


def test_the_masked_tied_embedding_trains_only_the_new_rows() -> None:
    rows = torch.tensor([[60, 61, 62, 2]])
    verdict = pe.verify_lora_with_masked_embedding(lambda: pe.tiny_model(64), 60, rows, rows)
    assert verdict.usable, verdict.describe()
    assert verdict.new_rows_gradient_norm is not None
    assert verdict.new_rows_gradient_norm > 0
    assert verdict.pretrained_rows_gradient_norm == 0.0
    assert verdict.pretrained_rows_bit_identical_after_step
    assert verdict.input_output_embeddings_are_one_tensor
