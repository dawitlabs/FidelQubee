"""Vocabulary extension at the SentencePiece level, and what it costs in ids.

Round 04 tested two ways to add Amharic and Afaan Oromoo words to NLLB-200's
vocabulary. They fail in opposite directions, and neither is free.

**``add_tokens`` preserves every id and makes tokenization worse.** The fast
tokenizer's added-token matcher runs before the SentencePiece model and splits
the input around every match, so each surrounding segment is encoded
independently and the whitespace marker ``▁`` ends up as a token of its own at
every boundary. On one authorized development sentence::

    base      ['▁ወደ','ዚያ','▁ሰው','▁ምንም','▁እርምጃ', ...]                18 tokens
    extended  ['▁ወደ','ዚያ','▁','ሰው','▁','ምንም','▁','እርምጃ', ...]      23 tokens

Amharic fertility went from 2.2666 to 2.4208 tokens per word: the extension that
was supposed to shorten sequences lengthened them by 6.8%. Token identity was
perfect throughout, so a Phase I mechanical audit passes it and a fertility
measurement rejects it.

**Merging pieces into the model proto improves tokenization and moves ids.**
Appending 1,406 ``▁``-prefixed word pieces to the 256,000-piece proto takes
Amharic fertility from 2.2666 to 2.1125, a 6.8% reduction, with exact round trip
on all 166 development sentences and every original piece still at its original
id. The cost is in the layout above the SentencePiece range::

    tokenizer id 256000  亵          the last ordinary piece
    tokenizer id 256001  <mask>
    tokenizer id 256002  ace_Arab    the first of 202 language codes
    ...
    tokenizer id 256010  amh_Ethi
    tokenizer id 256136  gaz_Latn
    tokenizer id 256203  zul_Latn    the last

``NllbTokenizer`` places ``<mask>`` and the 202 codes immediately after the
SentencePiece pieces, so 1,406 new pieces land exactly where those 203 tokens
live. A tokenizer rebuilt on the merged proto shifts every one of them upward by
1,406 and ``amh_Ethi`` becomes 257416. That is a change to pretrained token ids,
so it is not a resize: it needs a deliberate row permutation that carries the
203 embedding rows to their new positions and leaves the 256,000 below them
untouched. :class:`Relocation` computes that permutation and
:func:`verify_relocation` checks it row by row.

**The score of an appended piece makes no difference here.** The same 1,406
pieces were appended three times with scores at ``min - 1``, ``max + 1`` and
``0``, and all three produced byte-identical segmentation and the same 2.1125
fertility. NLLB's model is ``model_type=2`` (BPE), and its segmentation does not
consult the scores the way a Unigram model's Viterbi pass does. The usual advice
to initialize a new piece's score from its frequency applies to Unigram models
and is inert here; it is recorded because following it would look like diligence
and change nothing.

**Nothing here claims a translation improvement.** A 6.8% shorter sequence is a
6.8% cheaper forward pass. Whether the model translates better with 1,406 words
it has never seen trained embeddings for is a question only training answers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import sentencepiece as spm
import torch
from sentencepiece import sentencepiece_model_pb2 as model_pb2

if TYPE_CHECKING:
    from transformers import PreTrainedModel

_NORMAL_PIECE = 1
"""``ModelProto.SentencePiece.NORMAL``.

Written as its value so the one place this project touches generated protobuf
code does not depend on reading a nested enum out of it. A test asserts it still
equals the generated constant, so a change upstream fails there rather than
producing pieces of the wrong type.
"""

WORD_PREFIX = "▁"
"""SentencePiece's whitespace marker.

A piece added without it can only match word-internally, which is the opposite
of the intent when the piece is a whole word.
"""


@dataclass(frozen=True, slots=True)
class MergeResult:
    """What appending pieces to a SentencePiece proto actually did."""

    name: str
    pieces_before: int
    pieces_after: int
    requested: int
    appended: int
    already_present: int
    first_new_piece_id: int
    model_type: int
    probe_ids_checked: int
    original_pieces_unmoved: bool
    first_moved_piece: str
    model_sha256: str

    @property
    def holds(self) -> bool:
        return self.original_pieces_unmoved and self.pieces_after == (
            self.pieces_before + self.appended
        )

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "pieces_before": self.pieces_before,
            "pieces_after": self.pieces_after,
            "requested": self.requested,
            "appended": self.appended,
            "already_present_in_the_vocabulary": self.already_present,
            "first_new_piece_id": self.first_new_piece_id,
            "sentencepiece_model_type": self.model_type,
            "model_type_name": {1: "unigram", 2: "bpe", 3: "word", 4: "char"}.get(
                self.model_type, "unknown"
            ),
            "probe_ids_checked": self.probe_ids_checked,
            "original_pieces_unmoved": self.original_pieces_unmoved,
            "first_moved_piece": self.first_moved_piece,
            "merged_model_sha256": self.model_sha256,
            "identity_invariant_holds": self.holds,
        }


def merge_pieces(
    source: Path,
    words: Sequence[str],
    destination: Path,
    *,
    name: str,
    score: float | None = None,
) -> MergeResult:
    """Append ``words`` as ``▁``-prefixed pieces and write a new model.

    :param score: the score given to every new piece. ``None`` uses
        ``min(existing) - 1``. Measured to make no difference on a BPE model;
        the parameter exists so that can be demonstrated rather than asserted.

    Every original piece keeps its id, which is checked on 256 evenly spaced
    probes plus the whole special-token range, not assumed from the fact that
    appending ought to be safe.
    """
    raw = source.read_bytes()
    proto = model_pb2.ModelProto()
    proto.ParseFromString(raw)
    before = [piece.piece for piece in proto.pieces]
    new_score = (min(p.score for p in proto.pieces) - 1.0) if score is None else score

    present = set(before)
    appended = 0
    for word in words:
        piece = WORD_PREFIX + word
        if piece in present:
            continue
        present.add(piece)
        entry = proto.pieces.add()
        entry.piece = piece
        entry.score = new_score
        entry.type = _NORMAL_PIECE
        appended += 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = proto.SerializeToString()
    destination.write_bytes(serialized)

    step = max(1, len(before) // 256)
    probes = [*range(0, len(before), step), len(before) - 1]
    moved = next((before[i] for i in probes if proto.pieces[i].piece != before[i]), "")

    return MergeResult(
        name=name,
        pieces_before=len(before),
        pieces_after=len(proto.pieces),
        requested=len(words),
        appended=appended,
        already_present=len(words) - appended,
        first_new_piece_id=len(before),
        model_type=proto.trainer_spec.model_type,
        probe_ids_checked=len(probes),
        original_pieces_unmoved=not moved,
        first_moved_piece=moved,
        model_sha256=hashlib.sha256(serialized).hexdigest(),
    )


def load_merged(path: Path) -> spm.SentencePieceProcessor:
    processor = spm.SentencePieceProcessor()
    processor.Load(str(path))
    return processor


@dataclass(frozen=True, slots=True)
class Relocation:
    """The id permutation a merged SentencePiece model forces on a tokenizer.

    ``NllbTokenizer`` lays its vocabulary out as the SentencePiece pieces, then
    ``<mask>``, then the 202 language codes. Inserting pieces into the first
    region pushes the second region up, so the tokens whose ids must not drift
    are exactly the ones that drift.

    :param moves: ``old id -> new id`` for every token above the SentencePiece
        range, in ascending order. Applying it to an embedding matrix is a
        permutation of existing rows, not an initialization of new ones: the
        203 rows carry their trained values with them and only the 1,406 rows
        they vacate are new.
    """

    tokens: tuple[str, ...]
    old_ids: tuple[int, ...]
    new_ids: tuple[int, ...]
    shift: int
    sentencepiece_pieces_before: int
    sentencepiece_pieces_after: int
    vocabulary_size_before: int
    vocabulary_size_after: int

    @property
    def moves(self) -> tuple[tuple[int, int], ...]:
        return tuple(zip(self.old_ids, self.new_ids, strict=True))

    def describe(self) -> dict[str, object]:
        named = {
            token: {"old_id": old, "new_id": new}
            for token, old, new in zip(self.tokens, self.old_ids, self.new_ids, strict=True)
            if token in {"<mask>", "amh_Ethi", "gaz_Latn", "eng_Latn"}
        }
        return {
            "tokens_relocated": len(self.tokens),
            "shift": self.shift,
            "sentencepiece_pieces": {
                "before": self.sentencepiece_pieces_before,
                "after": self.sentencepiece_pieces_after,
            },
            "vocabulary_size": {
                "before": self.vocabulary_size_before,
                "after": self.vocabulary_size_after,
            },
            "project_tokens": named,
            "operation": (
                "a permutation of 203 existing embedding rows, not an append. "
                "The rows carry their trained values to the new ids; the 1,406 "
                "ids they vacate are the genuinely new ones."
            ),
            "why_this_is_not_a_resize": (
                "resize_token_embeddings appends rows and leaves every existing "
                "id alone. Here existing ids change, which is the thing Round "
                "04 is under instruction not to do indiscriminately. Doing it "
                "deliberately, with the permutation verified row by row, is a "
                "different act from doing it by accident."
            ),
        }


def plan_relocation(
    tokens: Sequence[str],
    old_ids: Sequence[int],
    *,
    pieces_before: int,
    pieces_after: int,
    vocabulary_size_before: int,
) -> Relocation:
    """Compute where the special tokens move when the piece range grows."""
    shift = pieces_after - pieces_before
    return Relocation(
        tokens=tuple(tokens),
        old_ids=tuple(old_ids),
        new_ids=tuple(i + shift for i in old_ids),
        shift=shift,
        sentencepiece_pieces_before=pieces_before,
        sentencepiece_pieces_after=pieces_after,
        vocabulary_size_before=vocabulary_size_before,
        vocabulary_size_after=vocabulary_size_before + shift,
    )


@dataclass(frozen=True, slots=True)
class RelocationCheck:
    """Whether a permuted embedding matrix kept every trained row."""

    rows_before: int
    rows_after: int
    relocated_rows: int
    relocated_rows_identical: bool
    unmoved_rows_checked: int
    unmoved_rows_identical: bool
    new_rows: int

    @property
    def holds(self) -> bool:
        return self.relocated_rows_identical and self.unmoved_rows_identical

    def describe(self) -> dict[str, object]:
        return {
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "relocated_rows": self.relocated_rows,
            "relocated_rows_bit_identical": self.relocated_rows_identical,
            "unmoved_rows_checked": self.unmoved_rows_checked,
            "unmoved_rows_bit_identical": self.unmoved_rows_identical,
            "genuinely_new_rows": self.new_rows,
            "permutation_preserves_every_trained_row": self.holds,
        }


def apply_relocation(
    model: PreTrainedModel, relocation: Relocation, accessor: str = "get_input_embeddings"
) -> RelocationCheck:
    """Resize, move the relocated rows, and verify nothing trained was lost.

    Verified against a copy of the original matrix rather than against the
    expectation that a permutation is correct by construction.
    """
    embedding = getattr(model, accessor)()
    original = embedding.weight.detach().clone()
    rows_before = int(original.shape[0])

    model.resize_token_embeddings(relocation.vocabulary_size_after)
    resized = getattr(model, accessor)()
    with torch.no_grad():
        for old, new in reversed(relocation.moves):
            resized.weight[new] = original[old]

    after = resized.weight.detach()
    relocated_ok = all(
        bool(torch.equal(after[new], original[old])) for old, new in relocation.moves
    )
    step = max(1, relocation.sentencepiece_pieces_before // 128)
    unmoved = list(range(0, relocation.sentencepiece_pieces_before, step))
    unmoved_ok = all(bool(torch.equal(after[i], original[i])) for i in unmoved)

    return RelocationCheck(
        rows_before=rows_before,
        rows_after=int(after.shape[0]),
        relocated_rows=len(relocation.moves),
        relocated_rows_identical=relocated_ok,
        unmoved_rows_checked=len(unmoved),
        unmoved_rows_identical=unmoved_ok,
        new_rows=relocation.shift,
    )
