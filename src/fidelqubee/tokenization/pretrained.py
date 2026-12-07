"""Load and audit the pretrained tokenizer artifacts, correctly.

**Two defects in the obvious way of doing this**, both found by probing the
installed Transformers (5.26.0) rather than reading documentation for another
version. Both are silent, and both would have produced plausible-looking numbers.

1. ``NllbTokenizer.from_pretrained("data/raw/tokenizers/nllb200")`` loads a
   tokenizer with **no language tokens at all**. The pinned
   ``tokenizer_config.json`` carries ``"additional_special_tokens": null``,
   which overrides the 202 codes listed in ``special_tokens_map.json``, and
   Transformers 5 no longer hard-codes the fairseq code list inside the class
   the way 4.x did. The result has ``len(tokenizer) == 256002`` instead of
   256204, ``convert_tokens_to_ids("amh_Ethi")`` returns 3 (``<unk>``), and an
   encoded sequence begins with ``<unk>`` where the source language token
   belongs. Nothing raises. :func:`load_nllb` reinstates the codes from
   ``special_tokens_map.json`` and :class:`LoadDiagnostic` records that it had
   to. ``MBart50Tokenizer`` does not share the defect: it still carries its 52
   codes in the class, so the two models behave differently for the same reason
   the codes went missing from one of them.

2. Both tokenizers default ``src_lang`` to English: ``eng_Latn`` for NLLB,
   ``en_XX`` for mBART-50. Encoding Amharic without setting a language succeeds
   and tags the sequence as English. :func:`conditioned` refuses to encode
   unless a language is named, because a default that is wrong for every
   sentence in this project is worse than an error.

**Why the local ``.bpe.model`` and not the hub.** The artifacts were acquired and
checksummed in Round 02. Transformers converts the SentencePiece model to the
fast format at load time, which needs ``protobuf`` and no network, so CI stays
offline-capable and the vocabulary is traceable to a file this repository
records a hash for. No model weights are downloaded by anything in this module.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from transformers import MBart50Tokenizer, NllbTokenizer, PreTrainedTokenizerBase

from fidelqubee.tokenization.requirements import ETHIOPIC_BLOCKS

AMHARIC = "amh_Ethi"
GAZ = "gaz_Latn"

NLLB_DIR = Path("data/raw/tokenizers/nllb200")
MBART_DIR = Path("data/raw/tokenizers/mbart50")

NLLB_NAME = "facebook/nllb-200-distilled-600M"
MBART_NAME = "facebook/mbart-large-50"

EXPECTED_NLLB_LENGTH = 256_204
"""What a correctly loaded NLLB tokenizer reports for ``len()``.

256,000 SentencePiece pieces, 4 special tokens and 202 language codes minus the
two the special tokens already cover. Asserted rather than trusted:
:func:`load_nllb` raises if the count is wrong, which is what turns defect 1
above from a silent 202-token hole into a failure.
"""

EXPECTED_NLLB_CODES = 202
EXPECTED_MBART_CODES = 52


@dataclass(frozen=True, slots=True)
class LoadDiagnostic:
    """What had to be repaired to load a tokenizer, and what it reports.

    :param codes_reinstated: how many language codes the pinned configuration
        would have dropped. Non-zero is the normal, correct outcome for NLLB
        here, and it is reported in every artifact so the repair never becomes
        invisible.
    :param default_source_language: the language the tokenizer would have used
        had nobody set one. Recorded because it is English in both cases.
    """

    name: str
    directory: str
    tokenizer_class: str
    is_fast: bool
    length: int
    sentencepiece_vocabulary_size: int
    declared_codes: int
    codes_reinstated: int
    default_source_language: str
    amharic_token_id: int | None
    oromo_token_id: int | None
    model_file_sha256: str
    special_token_ids: Mapping[str, int | None]

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "directory": self.directory,
            "tokenizer_class": self.tokenizer_class,
            "is_fast": self.is_fast,
            "len_tokenizer": self.length,
            "sentencepiece_vocabulary_size": self.sentencepiece_vocabulary_size,
            "declared_language_codes": self.declared_codes,
            "language_codes_reinstated_from_special_tokens_map": self.codes_reinstated,
            "default_source_language_if_unset": self.default_source_language,
            "amharic_token_id": self.amharic_token_id,
            "oromo_token_id": self.oromo_token_id,
            "model_file_sha256": self.model_file_sha256,
            "special_token_ids": dict(self.special_token_ids),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _declared_codes(directory: Path) -> tuple[str, ...]:
    """The language codes the artifact set lists, from either config file.

    Read from ``special_tokens_map.json`` because that is where NLLB's 202 codes
    actually live. ``tokenizer_config.json`` is checked too, and when it holds
    ``null`` for the same key that is the defect this function exists to route
    around.
    """
    for filename in ("special_tokens_map.json", "tokenizer_config.json"):
        path = directory / filename
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = payload.get("additional_special_tokens")
        if isinstance(value, list) and value:
            return tuple(str(v) for v in value if isinstance(v, str))
    return ()


def _special_ids(tokenizer: PreTrainedTokenizerBase) -> dict[str, int | None]:
    return {
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id,
        "unk": tokenizer.unk_token_id,
        "mask": tokenizer.mask_token_id,
    }


def load_nllb(
    directory: Path = NLLB_DIR,
    *,
    legacy_behaviour: bool = False,
) -> tuple[NllbTokenizer, LoadDiagnostic]:
    """Load NLLB-200's tokenizer with its 202 language codes actually present.

    :param legacy_behaviour: selects the pre-1.0 fairseq token arrangement. See
        :func:`fidelqubee.tokenization.conditioning.arrangement` for what
        changes; both are measured in Phase H rather than assumed equivalent.
    :raises RuntimeError: if the loaded tokenizer does not report
        :data:`EXPECTED_NLLB_LENGTH`, or if either project language is missing.
        A tokenizer that silently lost its language tokens must not be returned.
    """
    codes = _declared_codes(directory)
    if len(codes) != EXPECTED_NLLB_CODES:
        raise RuntimeError(
            f"{directory}: expected {EXPECTED_NLLB_CODES} language codes in the "
            f"artifact configuration, read {len(codes)}. The audit cannot run "
            "against a tokenizer whose language set is unknown."
        )
    tokenizer = NllbTokenizer.from_pretrained(
        str(directory),
        local_files_only=True,
        additional_special_tokens=list(codes),
        legacy_behaviour=legacy_behaviour,
    )
    naive_length = len(NllbTokenizer.from_pretrained(str(directory), local_files_only=True))
    if len(tokenizer) != EXPECTED_NLLB_LENGTH:
        raise RuntimeError(
            f"{directory}: loaded NLLB tokenizer reports len={len(tokenizer)}, "
            f"expected {EXPECTED_NLLB_LENGTH}."
        )
    for code in (AMHARIC, GAZ):
        if token_id(tokenizer, code) == tokenizer.unk_token_id:
            raise RuntimeError(
                f"{directory}: {code} resolves to the unknown token, so language "
                "conditioning would be silently wrong."
            )
    diagnostic = LoadDiagnostic(
        name=NLLB_NAME,
        directory=str(directory),
        tokenizer_class=type(tokenizer).__name__,
        is_fast=bool(tokenizer.is_fast),
        length=len(tokenizer),
        sentencepiece_vocabulary_size=int(tokenizer.vocab_size),
        declared_codes=len(codes),
        codes_reinstated=len(tokenizer) - naive_length,
        default_source_language=str(tokenizer.src_lang),
        amharic_token_id=_id_or_none(tokenizer, AMHARIC),
        oromo_token_id=_id_or_none(tokenizer, GAZ),
        model_file_sha256=_sha256(directory / "sentencepiece.bpe.model"),
        special_token_ids=_special_ids(tokenizer),
    )
    return tokenizer, diagnostic


def load_mbart(directory: Path = MBART_DIR) -> tuple[MBart50Tokenizer, LoadDiagnostic]:
    """Load mBART-50's tokenizer and report that neither project language is in it.

    No repair is needed or attempted: the 52 codes load correctly and neither
    ``amh_Ethi`` nor anything for Oromo is among them. That absence is the
    finding, and :mod:`fidelqubee.tokenization.extension` measures what adding
    them costs.
    """
    tokenizer = MBart50Tokenizer.from_pretrained(str(directory), local_files_only=True)
    codes = tuple(sorted(getattr(tokenizer, "lang_code_to_id", {})))
    if len(codes) != EXPECTED_MBART_CODES:
        raise RuntimeError(
            f"{directory}: expected {EXPECTED_MBART_CODES} mBART-50 language "
            f"codes, found {len(codes)}."
        )
    diagnostic = LoadDiagnostic(
        name=MBART_NAME,
        directory=str(directory),
        tokenizer_class=type(tokenizer).__name__,
        is_fast=bool(tokenizer.is_fast),
        length=len(tokenizer),
        sentencepiece_vocabulary_size=int(tokenizer.vocab_size),
        declared_codes=len(codes),
        codes_reinstated=0,
        default_source_language=str(tokenizer.src_lang),
        amharic_token_id=_id_or_none(tokenizer, AMHARIC),
        oromo_token_id=_id_or_none(tokenizer, GAZ),
        model_file_sha256=_sha256(directory / "sentencepiece.bpe.model"),
        special_token_ids=_special_ids(tokenizer),
    )
    return tokenizer, diagnostic


def token_id(tokenizer: PreTrainedTokenizerBase, token: str) -> int:
    """One token's id, narrowed to ``int``.

    ``convert_tokens_to_ids`` is annotated as returning ``int | list[int]``
    because it accepts either a token or a list of them. Narrowing once here
    keeps every caller from repeating the check, and raises rather than
    comparing a list to an int if the overload ever changes.
    """
    found = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(found, int):
        raise TypeError(f"convert_tokens_to_ids({token!r}) returned {type(found).__name__}")
    return found


def _id_or_none(tokenizer: PreTrainedTokenizerBase, token: str) -> int | None:
    """The token's id, or ``None`` where it is not in the vocabulary.

    ``convert_tokens_to_ids`` returns the unknown id for an absent token, which
    reads as a real id in a report. Returning ``None`` makes the absence
    survive serialization.
    """
    found = token_id(tokenizer, token)
    return None if found == tokenizer.unk_token_id else found


class UnspecifiedLanguageError(RuntimeError):
    """A tokenizer was asked to encode without an explicitly named language."""


def conditioned(
    tokenizer: PreTrainedTokenizerBase,
    *,
    source: str,
    target: str | None = None,
) -> PreTrainedTokenizerBase:
    """Set the language pair explicitly, refusing any code the tokenizer lacks.

    The guard against the second defect above. Both tokenizers carry an English
    default, so any code path that forgets to set a language produces
    English-tagged Amharic and no error; routing every encode through here makes
    that a raise instead.

    :raises UnspecifiedLanguageError: if a named code is not in the vocabulary. A
        language token that resolves to ``<unk>`` conditions the model on
        nothing, which is the failure this whole module is built around.
    """
    for code in (source, target):
        if code is None:
            continue
        if not code:
            raise UnspecifiedLanguageError("an empty language code is not a language")
        if _id_or_none(tokenizer, code) is None:
            raise UnspecifiedLanguageError(
                f"{code} is not in this tokenizer's vocabulary, so conditioning "
                f"on it would be conditioning on the unknown token. Available "
                f"project codes: {_available_project_codes(tokenizer)}"
            )
    tokenizer.src_lang = source
    if target is not None:
        tokenizer.tgt_lang = target
    return tokenizer


def has_language(tokenizer: PreTrainedTokenizerBase, code: str) -> bool:
    """Whether a tokenizer can condition on ``code`` at all.

    The public form of the ``<unk>``-id check. Callers need it to decide whether
    building a conditioned candidate is possible before trying, and reaching
    into a private helper to find out is how a report ends up measuring a
    tokenizer that silently refused to condition.
    """
    return _id_or_none(tokenizer, code) is not None


def _available_project_codes(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    return [code for code in (AMHARIC, GAZ) if _id_or_none(tokenizer, code) is not None]


@dataclass(frozen=True, slots=True)
class VocabularyProfile:
    """How much of a vocabulary carries each script, and how much is reachable.

    :param utilization: the fraction of the vocabulary that any piece of the
        measured text actually used. Low utilization in a 256k multilingual
        vocabulary is expected and is the honest argument for a smaller custom
        one: the embedding table is paid for in full and used in part.
    """

    name: str
    vocabulary_size: int
    pieces_with_ethiopic: int
    pieces_with_latin: int
    pieces_all_other: int
    pieces_used: int
    utilization: float

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "vocabulary_size": self.vocabulary_size,
            "pieces_containing_ethiopic": self.pieces_with_ethiopic,
            "pieces_containing_latin": self.pieces_with_latin,
            "pieces_containing_neither": self.pieces_all_other,
            "pieces_used_by_measured_text": self.pieces_used,
            "vocabulary_utilization": self.utilization,
        }


def _has_ethiopic(text: str) -> bool:
    return any(any(lo <= ord(c) <= hi for lo, hi, _ in ETHIOPIC_BLOCKS) for c in text)


def _has_latin(text: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in text)


def vocabulary_profile(
    name: str,
    pieces: Sequence[str],
    used_ids: Sequence[int] | set[int],
) -> VocabularyProfile:
    """Classify every vocabulary piece by script and report what was reached."""
    ethiopic = sum(1 for p in pieces if _has_ethiopic(p))
    latin = sum(1 for p in pieces if _has_latin(p))
    neither = sum(1 for p in pieces if not _has_ethiopic(p) and not _has_latin(p))
    used = len(set(used_ids))
    return VocabularyProfile(
        name=name,
        vocabulary_size=len(pieces),
        pieces_with_ethiopic=ethiopic,
        pieces_with_latin=latin,
        pieces_all_other=neither,
        pieces_used=used,
        utilization=round(used / len(pieces), 6) if pieces else 0.0,
    )
