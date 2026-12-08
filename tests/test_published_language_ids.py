"""The gate that would have caught a uniformly shifted language vocabulary.

Round 04 shipped a tokenizer whose language codes were every one of them off by
one, and passed 774 tests doing it. Those tests checked ``len()``, checked that
no code resolved to ``<unk>``, checked that the ids were stable across loads and
across a save/reload, and checked that an encoded batch began with the id the
tokenizer had declared. A uniform shift satisfies all four.

What none of them did was compare an id against the published checkpoint. These
tests do only that, and the negative control is the real historical defect
rather than an invented one.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from fidelqubee.tokenization.pretrained import (
    AMHARIC,
    EXPECTED_NLLB_LENGTH,
    GAZ,
    NLLB_DIR,
    PUBLISHED_LANGUAGE_IDS,
    REQUIRED_NLLB_FILES,
    IncompleteArtifactSetError,
    LanguageIdMismatchError,
    load_nllb,
    reconstruct_without_tokenizer_json,
    token_id,
    verify_language_ids,
)

pytestmark = pytest.mark.skipif(
    not (NLLB_DIR / "tokenizer.json").exists(),
    reason=f"{NLLB_DIR}/tokenizer.json not acquired; tokenizer artifacts are never committed",
)

RECONSTRUCTED_IDS = {
    AMHARIC: 256_010,
    GAZ: 256_136,
    "eng_Latn": 256_048,
    "<mask>": 256_001,
}
"""What Round 04's repair assigned. ``amh_Ethi`` 256010 is ``apc_Arab``, North
Levantine Arabic; ``gaz_Latn`` 256136 is ``ory_Orya``, Odia."""


def test_the_published_ids_are_what_the_checkpoint_assigns() -> None:
    tokenizer, _ = load_nllb()
    assert token_id(tokenizer, AMHARIC) == 256_009
    assert token_id(tokenizer, GAZ) == 256_135
    assert verify_language_ids(tokenizer) == PUBLISHED_LANGUAGE_IDS


def test_the_two_project_language_ids_are_distinct_and_in_vocabulary() -> None:
    tokenizer, _ = load_nllb()
    amharic, oromo = token_id(tokenizer, AMHARIC), token_id(tokenizer, GAZ)
    assert amharic != oromo
    assert amharic != tokenizer.unk_token_id
    assert oromo != tokenizer.unk_token_id
    assert 0 <= amharic < EXPECTED_NLLB_LENGTH
    assert 0 <= oromo < EXPECTED_NLLB_LENGTH


def test_no_repair_is_needed_or_performed() -> None:
    """``codes_reinstated`` is 0 now. Non-zero means the shift is back."""
    _, diagnostic = load_nllb()
    assert diagnostic.codes_reinstated == 0
    assert diagnostic.is_fast
    assert diagnostic.length == EXPECTED_NLLB_LENGTH


def _partial_artifacts(tmp_path: Path) -> Path:
    """Round 02's artifact set: everything except ``tokenizer.json``."""
    for name in REQUIRED_NLLB_FILES:
        if name == "tokenizer.json":
            continue
        shutil.copy(NLLB_DIR / name, tmp_path / name)
    return tmp_path


def test_an_incomplete_artifact_set_is_refused_rather_than_reconstructed(
    tmp_path: Path,
) -> None:
    with pytest.raises(IncompleteArtifactSetError, match=r"tokenizer\.json"):
        load_nllb(_partial_artifacts(tmp_path))


def test_round_04s_repair_shifts_every_code_and_is_rejected(tmp_path: Path) -> None:
    """The negative control, and it is the historical defect itself.

    Reinstating the codes from ``special_tokens_map.json`` produces a tokenizer
    that reports the right length, resolves every code, and is wrong about all
    of them.
    """
    tokenizer, ids = reconstruct_without_tokenizer_json(_partial_artifacts(tmp_path))

    assert len(tokenizer) == EXPECTED_NLLB_LENGTH
    assert token_id(tokenizer, AMHARIC) != tokenizer.unk_token_id
    assert token_id(tokenizer, GAZ) != tokenizer.unk_token_id
    assert ids == RECONSTRUCTED_IDS

    with pytest.raises(LanguageIdMismatchError, match="away from the published checkpoint"):
        verify_language_ids(tokenizer)


def test_the_shift_is_exactly_one_for_every_language_code(tmp_path: Path) -> None:
    """The language codes move together, which is why no single check caught it."""
    _, ids = reconstruct_without_tokenizer_json(_partial_artifacts(tmp_path))
    language_codes = [t for t in PUBLISHED_LANGUAGE_IDS if t != "<mask>"]
    shifts = {ids[t] - PUBLISHED_LANGUAGE_IDS[t] for t in language_codes}
    assert shifts == {1}


def test_the_reconstruction_helper_refuses_a_complete_directory() -> None:
    """Pointed at real artifacts it would measure the correct path and report a defect."""
    with pytest.raises(ValueError, match="nothing to"):
        reconstruct_without_tokenizer_json(NLLB_DIR)


def test_the_error_names_the_expected_id_without_asking_the_broken_tokenizer(
    tmp_path: Path,
) -> None:
    """A shifted vocabulary cannot be trusted to say what its own ids mean."""
    tokenizer, _ = reconstruct_without_tokenizer_json(_partial_artifacts(tmp_path))
    with pytest.raises(LanguageIdMismatchError) as error:
        verify_language_ids(tokenizer)
    message = str(error.value)
    assert "amh_Ethi is 256010 and should be 256009" in message
    assert "gaz_Latn is 256136 and should be 256135" in message
    assert "is really" not in message


def test_content_pieces_are_unaffected_by_the_shift(tmp_path: Path) -> None:
    """Why every tokenizer measurement in Round 04 survives the correction.

    The two tokenizers share one SentencePiece model, so they segment text
    identically. Only the language token differs, which is the token that
    conditions the translation and the one no measurement looked at.
    """
    published, _ = load_nllb()
    shifted, _ = reconstruct_without_tokenizer_json(_partial_artifacts(tmp_path))
    for probe in ("ሰላም ነህ", "Nagaa jirtaa", "ja'a mana", "በጣም ጥሩ ነው"):
        assert (
            published(probe, add_special_tokens=False)["input_ids"]
            == shifted(probe, add_special_tokens=False)["input_ids"]
        )
