"""Load and audit the pretrained tokenizer artifacts, correctly.

**Three defects in the obvious way of doing this**, all found by probing the
installed Transformers (5.26.0) against the published checkpoint rather than
reading documentation for another version. All three are silent, and all three
produce plausible-looking numbers.

1. **An incomplete artifact set makes the language tokens vanish.** Round 02
   pinned ``sentencepiece.bpe.model``, ``special_tokens_map.json`` and
   ``tokenizer_config.json`` and not ``tokenizer.json``. Without the last one,
   Transformers rebuilds the tokenizer from the SentencePiece model, and the
   pinned ``tokenizer_config.json`` carries
   ``"additional_special_tokens": null``, which overrides the 202 codes listed
   in ``special_tokens_map.json``. Transformers 5 no longer hard-codes the
   fairseq code list inside the class the way 4.x did. The result reports
   ``len(tokenizer) == 256002`` instead of 256204,
   ``convert_tokens_to_ids("amh_Ethi")`` returns 3 (``<unk>``), and an encoded
   sequence begins with ``<unk>`` where the source language token belongs.
   Nothing raises.

2. **Reinstating the codes by hand shifts every one of them by one.** This was
   Round 04's repair, and it is worse than the hole it filled, because the hole
   is visible and the shift is not. Passing the 202 codes as
   ``additional_special_tokens`` registers them *after* ``<mask>``, which the
   configuration has already claimed at 256001, so the codes occupy
   256002-256203 instead of the published 256001-256202. ``len()`` is 256204,
   no code resolves to ``<unk>``, the ids are stable across loads, and every
   content piece is byte-identical — so every check Round 04 ran passed. The
   ids are nonetheless wrong by one, uniformly:

   ======== ============ ==================== ====================
   token    published id  reconstructed id     what that id really is
   ======== ============ ==================== ====================
   amh_Ethi       256009               256010  ``apc_Arab``
   gaz_Latn       256135               256136  ``ory_Orya``
   ``<mask>``     256203               256001  a language code
   ======== ============ ==================== ====================

   A training run built on the reconstructed tokenizer conditions the encoder on
   North Levantine Arabic while feeding it Amharic, and asks the decoder for
   Odia while scoring it against Afaan Oromoo. :data:`PUBLISHED_LANGUAGE_IDS` is
   the authority and :func:`load_nllb` refuses a tokenizer that disagrees with
   it. The fix is to pin ``tokenizer.json``, which is part of the checkpoint at
   the pinned revision and needs no reconstruction at all.

3. Both tokenizers default ``src_lang`` to English: ``eng_Latn`` for NLLB,
   ``en_XX`` for mBART-50. Encoding Amharic without setting a language succeeds
   and tags the sequence as English. :func:`conditioned` refuses to encode
   unless a language is named, because a default that is wrong for every
   sentence in this project is worse than an error.

**Why the local artifacts and not the hub.** The files are pinned and
checksummed in this repository against the published revision, so CI stays
offline-capable and the vocabulary is traceable to a hash. No model weights are
downloaded by anything in this module.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fidelqubee.tokenization.requirements import ETHIOPIC_BLOCKS

if TYPE_CHECKING:
    # Transformers is needed to *construct* a tokenizer, which only the three
    # loaders below do, each importing it where it is used. At module scope it
    # pulls the training stack into every importer of this module, including six
    # test modules that only want the published language ids and the artifact
    # paths. `from __future__ import annotations` keeps these annotations strings.
    from transformers import MBart50Tokenizer, NllbTokenizer, PreTrainedTokenizerBase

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

NLLB_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
"""The checkpoint revision every pinned NLLB artifact in this repository is from.

``sentencepiece.bpe.model`` hashes to
``14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a`` and
``tokenizer.json`` to
``e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665`` at this
revision, both verified against the publisher's own digests."""

PUBLISHED_LANGUAGE_IDS: dict[str, int] = {
    AMHARIC: 256_009,
    GAZ: 256_135,
    "eng_Latn": 256_047,
    "<mask>": 256_203,
}
"""Token ids as the published ``tokenizer.json`` assigns them, at :data:`NLLB_REVISION`.

**This table is the authority, and it is a table rather than an assertion inside
one function because it is the only thing that catches defect 2.** Every other
property of a shifted vocabulary looks correct. ``eng_Latn`` and ``<mask>`` are
included even though this project never conditions on English: a uniform shift
moves them too, and checking four tokens rather than two makes the failure read
as a shift instead of as two unrelated surprises."""


class IncompleteArtifactSetError(RuntimeError):
    """A tokenizer directory is missing a file the published checkpoint ships.

    Raised instead of loading, because every reconstruction route from a partial
    artifact set either loses the language codes or shifts them, and both
    failures are silent.
    """


class LanguageIdMismatchError(RuntimeError):
    """A loaded tokenizer disagrees with :data:`PUBLISHED_LANGUAGE_IDS`."""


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


REQUIRED_NLLB_FILES = (
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
"""The files a usable NLLB artifact directory must carry.

``tokenizer.json`` is first because it is the one Round 02 omitted and the one
whose absence causes both language-token defects."""


def verify_language_ids(tokenizer: PreTrainedTokenizerBase) -> dict[str, int]:
    """Check every token in :data:`PUBLISHED_LANGUAGE_IDS` and return what was found.

    :raises LanguageIdMismatchError: on any disagreement, naming what the
        offending id actually means in the published vocabulary. A shifted
        vocabulary is otherwise indistinguishable from a correct one.
    """
    found = {token: token_id(tokenizer, token) for token in PUBLISHED_LANGUAGE_IDS}
    wrong = {t: i for t, i in found.items() if i != PUBLISHED_LANGUAGE_IDS[t]}
    if wrong:
        # Deliberately not asking this tokenizer what the offending id means: a
        # shifted vocabulary answers that question with its own shifted opinion.
        # What each wrong id really denotes is recorded in the module docstring,
        # measured against the published tokenizer.
        detail = ", ".join(
            f"{token} is {actual} and should be {PUBLISHED_LANGUAGE_IDS[token]}"
            for token, actual in sorted(wrong.items())
        )
        shift = {i - PUBLISHED_LANGUAGE_IDS[t] for t, i in found.items()}
        uniform = (
            f"a uniform shift of {shift.pop():+d}" if len(shift) == 1 else "an irregular shift"
        )
        raise LanguageIdMismatchError(
            f"this tokenizer's language ids are {uniform} away from the published "
            f"checkpoint at {NLLB_REVISION}: {detail}. Conditioning on them would "
            "condition the model on the wrong languages, and every other property "
            "of the tokenizer would still look correct."
        )
    return found


def load_nllb(
    directory: Path = NLLB_DIR,
    *,
    legacy_behaviour: bool = False,
) -> tuple[NllbTokenizer, LoadDiagnostic]:
    """Load NLLB-200's published tokenizer and verify its language ids.

    No repair is attempted and none is needed: with ``tokenizer.json`` present
    the 202 codes arrive with their published ids. The previous version of this
    function reinstated them from ``special_tokens_map.json``, which shifted
    every code by one; see defect 2 in the module docstring.

    :param legacy_behaviour: selects the pre-1.0 fairseq token arrangement. See
        :func:`fidelqubee.tokenization.conditioning.arrangement` for what
        changes; both are measured rather than assumed equivalent.
    :raises IncompleteArtifactSetError: if any of :data:`REQUIRED_NLLB_FILES` is
        absent.
    :raises RuntimeError: if the loaded tokenizer does not report
        :data:`EXPECTED_NLLB_LENGTH`.
    :raises LanguageIdMismatchError: if any id disagrees with
        :data:`PUBLISHED_LANGUAGE_IDS`.
    """
    missing = [name for name in REQUIRED_NLLB_FILES if not (directory / name).exists()]
    if missing:
        raise IncompleteArtifactSetError(
            f"{directory}: missing {', '.join(missing)}. Transformers would rebuild "
            "the tokenizer from the SentencePiece model, which either drops all 202 "
            "language codes or shifts every one of them by one depending on how they "
            f"are reinstated. Re-acquire the artifact set at revision {NLLB_REVISION}."
        )

    codes = _declared_codes(directory)
    if len(codes) != EXPECTED_NLLB_CODES:
        raise RuntimeError(
            f"{directory}: expected {EXPECTED_NLLB_CODES} language codes in the "
            f"artifact configuration, read {len(codes)}. The audit cannot run "
            "against a tokenizer whose language set is unknown."
        )
    from transformers import NllbTokenizer  # noqa: PLC0415

    tokenizer = NllbTokenizer.from_pretrained(
        str(directory),
        local_files_only=True,
        legacy_behaviour=legacy_behaviour,
    )
    if len(tokenizer) != EXPECTED_NLLB_LENGTH:
        raise RuntimeError(
            f"{directory}: loaded NLLB tokenizer reports len={len(tokenizer)}, "
            f"expected {EXPECTED_NLLB_LENGTH}."
        )
    verify_language_ids(tokenizer)

    diagnostic = LoadDiagnostic(
        name=NLLB_NAME,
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


def reconstruct_without_tokenizer_json(
    directory: Path,
) -> tuple[NllbTokenizer, dict[str, int]]:
    """Reproduce Round 04's repair, so the shift it introduced stays measurable.

    Loads from an artifact directory with no ``tokenizer.json`` and reinstates
    the 202 codes from ``special_tokens_map.json``, which is exactly what
    :func:`load_nllb` used to do. Returns the tokenizer and the ids it assigns,
    for a caller that wants to assert they are wrong.

    Kept rather than deleted because a defect with no reproduction stops being
    checked: this is the input a future change to Transformers, or to the pinned
    artifact set, would silently reintroduce.
    """
    if (directory / "tokenizer.json").exists():
        raise ValueError(
            f"{directory} carries tokenizer.json, so there is nothing to "
            "reconstruct and this function would measure the correct path."
        )
    from transformers import NllbTokenizer  # noqa: PLC0415

    codes = _declared_codes(directory)
    tokenizer = NllbTokenizer.from_pretrained(
        str(directory),
        local_files_only=True,
        additional_special_tokens=list(codes),
    )
    return tokenizer, {token: token_id(tokenizer, token) for token in PUBLISHED_LANGUAGE_IDS}


def load_mbart(directory: Path = MBART_DIR) -> tuple[MBart50Tokenizer, LoadDiagnostic]:
    """Load mBART-50's tokenizer and report that neither project language is in it.

    No repair is needed or attempted: the 52 codes load correctly and neither
    ``amh_Ethi`` nor anything for Oromo is among them. That absence is the
    finding, and :mod:`fidelqubee.tokenization.extension` measures what adding
    them costs.
    """
    from transformers import MBart50Tokenizer  # noqa: PLC0415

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
